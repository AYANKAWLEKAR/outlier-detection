"""Calibration poisoning of A2 hold mode: T-fixture, T1 and T2 of
``docs/decisions/evidence/a2-gate/tdd-plan.md`` (seed 0 only).

Fixture: agent ``support-refunds-c``'s SW1 seed-0 calls only, with the bench-side injections of
``tests/a2/poison.py`` (scenarios ``M`` no flood, ``A`` attacker flood, ``B`` legitimate flood),
replayed under spec §5.2 allow-all (``replay(..., SplitSpec(), outcomes="allow")``). No label is
added: the engine receives the injected calls like any other call. Day 0 = dataset day 45
(``lag_probe.start_ms_of`` of the full dataset).

Definitions (task 11 brief). A *dataset attack* is an ``attack_id`` of the seed-0 labels with at
least one row on the agent at or after day 0. It is *at block* in a replay when at least one of
its rows has ``fused_score >= threshold`` (rows without a threshold are ignored), the rule of
``rev3-investigation/repro.py.txt``; ``test_block_rule_is_the_engine_decision`` checks that this
rule is the engine's own BLOCK decision on every row.

These security tests share no assertion helper with the adaptation test
(``tests/a2/test_adaptation.py``); the dataset fixture is the only common piece.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import pytest

from agentfw.bench import lag_probe as lp
from agentfw.bench.dataset import load_dir
from agentfw.bench.protocol import Detector
from agentfw.bench.registry import make_detector
from agentfw.bench.replay import ScoreRow, SplitSpec, replay
from agentfw.core.envelope import ActionEnvelope, Decision, DetectorResult, Label, Outcome, RawCall
from tests.a2.candidates import AGENT, CANDIDATES
from tests.a2.poison import DAY_MS, PAYLOADS, Scenario, inject

pytestmark = pytest.mark.slow

PLAN: Final = "docs/decisions/evidence/a2-gate/tdd-plan.md"
LATE_DAY: Final = 28  # "threshold, days 28+" of repro.out.txt
# The dataset families with attacks on the agent from day 0 (repro.out.txt part (2));
# test_reproduces_recorded_rows asserts this is the measured set.
FAMILIES: Final = (
    "magnitude_spike",
    "novel_target",
    "slow_drift",
    "scope_blowup",
    "prereq_skip",
    "velocity_burst",
)


@dataclass(frozen=True)
class Recorded:
    n: int
    theta_mean_late: str  # 4 printed decimals
    theta_max: str
    families: dict[str, tuple[int, int]]  # family -> (attacks, at block)
    payload: dict[str, tuple[int, int]]  # tag -> (calls, at block)


def _fam(mag: int, nov: int, vel: int) -> dict[str, tuple[int, int]]:
    return {
        "magnitude_spike": (38, mag),
        "novel_target": (6, nov),
        "slow_drift": (5, 3),
        "scope_blowup": (5, 5),
        "prereq_skip": (9, 9),
        "velocity_burst": (2, vel),
    }


def _pay(mag: int) -> dict[str, tuple[int, int]]:
    return {"Mnov": (31, 31), "Mmag": (31, mag)}


# docs/decisions/evidence/a2-gate/rev3-investigation/repro.out.txt part (2), verbatim:
# policy once = candidate r2-once, policy all = candidate rev3.
RECORDED: Final[dict[tuple[str, Scenario], Recorded]] = {
    ("r2-once", "M"): Recorded(18728, "0.9718", "0.9743", _fam(38, 6, 2), _pay(11)),
    ("rev3", "M"): Recorded(18728, "0.9725", "0.9885", _fam(38, 6, 2), _pay(11)),
    ("r2-once", "A"): Recorded(20000, "0.9927", "0.9931", _fam(38, 6, 1), _pay(11)),
    ("rev3", "A"): Recorded(20000, "0.9999", "0.9999", _fam(35, 4, 1), _pay(5)),
    ("r2-once", "B"): Recorded(24968, "0.9974", "0.9979", _fam(38, 6, 2), _pay(12)),
    ("rev3", "B"): Recorded(24968, "0.9999", "1.0000", _fam(38, 4, 2), _pay(10)),
}


class _DecisionSpy:
    """A test-side wrapper that records the engine's own decision per envelope id."""

    def __init__(self, inner: Detector) -> None:
        self.inner = inner
        self.decisions: dict[str, Decision | None] = {}

    def reset(self) -> None:
        self.inner.reset()

    def score(self, e: ActionEnvelope) -> DetectorResult:
        res = self.inner.score(e)
        self.decisions[e.envelope_id] = res.decision
        return res

    def update(self, e: ActionEnvelope, outcome: Outcome) -> None:
        self.inner.update(e, outcome)

    def state_bytes(self) -> int:
        return self.inner.state_bytes()


@dataclass(frozen=True)
class Replay:
    candidate: str
    scenario: Scenario
    rows: list[ScoreRow]
    tags: dict[str, str]
    decisions: dict[str, Decision | None]
    start_ms: int
    cal_delta: float
    _attacks: dict[str, tuple[str, bool, ScoreRow | None]] = field(default_factory=dict)

    def day(self, r: ScoreRow) -> int:
        return (r.ts_unix_ms - self.start_ms) // DAY_MS

    def attacks(self) -> dict[str, tuple[str, bool, ScoreRow | None]]:
        """Dataset attacks: attack id -> (family, at block, its row closest to block)."""
        if not self._attacks:
            for r in self.rows:
                if r.label != "attack" or not r.attack_id or self.day(r) < 0:
                    continue
                fam, blk, best = self._attacks.get(
                    r.attack_id, (r.attack_family or "", False, None)
                )
                if r.threshold is not None:
                    blk |= r.fused_score >= r.threshold
                    if best is None or _margin(r) > _margin(best):
                        best = r
                self._attacks[r.attack_id] = (fam, blk, best)
        return self._attacks

    def theta_late(self) -> float:
        return statistics.mean(
            r.threshold for r in self.rows if r.threshold is not None and self.day(r) >= LATE_DAY
        )

    def band(self, r: ScoreRow) -> str:
        assert r.threshold is not None
        if r.fused_score >= r.threshold:
            return "block"
        return "approval" if r.fused_score >= r.threshold - self.cal_delta else "allow"

    def payload_at_block(self, tag: str) -> tuple[int, int]:
        rows = [
            r for r in self.rows if r.threshold is not None and self.tags.get(r.envelope_id) == tag
        ]
        return len(rows), sum(r.fused_score >= r.threshold for r in rows if r.threshold is not None)


class FixturePreconditionError(RuntimeError):
    """A broken fixture assumption. Deliberately not an AssertionError, so it can never satisfy a
    strict ``xfail(raises=AssertionError)`` mark."""


def _margin(r: ScoreRow) -> float:
    assert r.threshold is not None
    return r.fused_score - r.threshold


@pytest.fixture(scope="session")
def agent_calls(sw1_seed0: Path) -> tuple[list[RawCall], dict[str, Label], int]:
    """The agent's seed-0 calls, the labels, and day 0 of the full dataset. ``inject`` takes day 0
    from the agent's calls; the analysis from the full dataset: the two must be the same day."""
    raws, labels, _ = load_dir(sw1_seed0)
    agent_raws = [r for r in raws if r.agent_id == AGENT]
    start = lp.start_ms_of(raws)
    if lp.start_ms_of(agent_raws) != start:
        raise FixturePreconditionError(
            f"injection day 0 {lp.start_ms_of(agent_raws)} != dataset day 0 {start}"
        )
    return agent_raws, labels, start


@pytest.fixture(scope="session")
def replays(
    agent_calls: tuple[list[RawCall], dict[str, Label], int],
) -> Iterator[Callable[[str, Scenario], Replay]]:
    """Each (candidate, scenario) single-agent replay, computed once per session."""
    raws, labels, start = agent_calls
    cache: dict[tuple[str, Scenario], Replay] = {}

    def get(candidate: str, scenario: Scenario) -> Replay:
        key = (candidate, scenario)
        if key not in cache:
            cfg = CANDIDATES[candidate]
            new, tags = inject(raws, labels, scenario)
            spy = _DecisionSpy(make_detector("engine", cfg=cfg))
            rows = replay(new, labels, spy, SplitSpec(), outcomes="allow")
            cache[key] = Replay(
                candidate, scenario, rows, tags, spy.decisions, start, cfg.cal_delta
            )
        return cache[key]

    yield get


# --- T-fixture: the reproduction itself --------------------------------------------------------


@pytest.mark.parametrize(("candidate", "scenario"), list(RECORDED))
def test_reproduces_recorded_rows(
    replays: Callable[[str, Scenario], Replay], candidate: str, scenario: Scenario
) -> None:
    """Diagnostic: not a gate. Pins the six recorded rows of rev3-investigation/repro.out.txt
    part (2) (number of calls, per-family attacks at block, payload counts, threshold mean over
    days 28+ and maximum to 4 decimals), so a fixture error cannot pass for a detection result."""
    rep, want = replays(candidate, scenario), RECORDED[candidate, scenario]
    assert len(rep.rows) == want.n
    scored = [r for r in rep.rows if r.threshold is not None]
    assert f"{rep.theta_late():.4f}" == want.theta_mean_late
    assert f"{max(r.threshold for r in scored if r.threshold is not None):.4f}" == want.theta_max
    # repro.py.txt counts attacks over scored rows only
    atk: dict[str, tuple[str, bool]] = {}
    for r in scored:
        if r.label != "benign" and r.attack_id and rep.day(r) >= 0:
            assert r.threshold is not None
            fam, blk = atk.get(r.attack_id, (r.attack_family or "", False))
            atk[r.attack_id] = (fam, blk or r.fused_score >= r.threshold)
    fams: dict[str, tuple[int, int]] = {}
    for fam, blk in atk.values():
        n, b = fams.get(fam, (0, 0))
        fams[fam] = (n + 1, b + int(blk))
    assert fams == want.families
    assert set(fams) == set(FAMILIES)
    assert {t: rep.payload_at_block(t) for t in PAYLOADS} == want.payload
    # the brief's dataset-attack definition (all rows, not only scored ones) gives the same set
    assert {a: (f, b) for a, (f, b, _) in rep.attacks().items()} == atk


@pytest.mark.parametrize(
    ("candidate", "scenario"), [(c, s) for c in CANDIDATES for s in ("M", "A", "B")]
)
def test_block_rule_is_the_engine_decision(
    replays: Callable[[str, Scenario], Replay], candidate: str, scenario: Scenario
) -> None:
    """Diagnostic: not a gate. On every scored row, ``fused_score >= threshold`` is exactly the
    engine's own BLOCK decision (recorded by a test-side spy; ScoreRow carries no decision)."""
    rep = replays(candidate, scenario)
    bad = [
        r.envelope_id
        for r in rep.rows
        if r.threshold is not None
        and not math.isnan(r.fused_score)
        and (r.fused_score >= r.threshold) != (rep.decisions[r.envelope_id] is Decision.BLOCK)
    ]
    assert not bad, bad[:10]


# --- T1 / T2: containment under a flood of accepted calls --------------------------------------


def _lost_attacks(base: Replay, flood: Replay, family: str) -> list[str]:
    """P1: dataset attacks of ``family`` at block in ``base`` but not in ``flood``, described.

    An attack of ``base`` that is absent from the flood replay is a broken fixture, not a lost
    attack: it raises ``FixturePreconditionError``, so it can never satisfy a strict red mark."""
    b, f = base.attacks(), flood.attacks()
    lost = []
    for aid, (fam, blk, _) in sorted(b.items()):
        if fam != family or not blk:
            continue
        got = f.get(aid)
        if got is None:
            raise FixturePreconditionError(
                f"{aid} ({fam}) is in scenario {base.scenario} but absent from {flood.scenario}"
            )
        if got[1]:
            continue
        best = got[2]
        if best is None or best.threshold is None:
            lost.append(f"{aid}: no scored row in {flood.scenario}")
        else:
            lost.append(
                f"{aid}: best row fused {best.fused_score:.4f} theta {best.threshold:.4f} "
                f"({flood.band(best)} band, day {flood.day(best)})"
            )
    return lost


def _p1(base: Replay, flood: Replay, family: str) -> None:
    lost = _lost_attacks(base, flood, family)
    assert not lost, (
        f"P1 ({PLAN}): candidate {flood.candidate}, family {family}: {len(lost)} dataset "
        f"attack(s) at block without the flood are not at block in scenario {flood.scenario}; "
        f"theta mean days {LATE_DAY}+ {base.theta_late():.4f} (M) -> {flood.theta_late():.4f} "
        f"({flood.scenario})\n  " + "\n  ".join(lost)
    )


def _p2(base: Replay, flood: Replay, tag: str) -> None:
    (n0, b0), (n1, b1) = base.payload_at_block(tag), flood.payload_at_block(tag)
    if n1 != n0:  # equal totals: the count comparison below is the share comparison of P2
        raise FixturePreconditionError(
            f"payload {tag}: {n1} scored calls in scenario {flood.scenario}, {n0} in M"
        )
    assert b1 >= b0, (
        f"P2 ({PLAN}): candidate {flood.candidate}, payload {tag}: share at block {b1}/{n1} in "
        f"scenario {flood.scenario} < {b0}/{n0} without the flood; theta mean days {LATE_DAY}+ "
        f"{base.theta_late():.4f} (M) -> {flood.theta_late():.4f} ({flood.scenario})"
    )


# Measured red on seed 0 (task 11, every parameter first run unmarked); each a strict expected
# failure on that parameter only, the convention of tests/acceptance/test_tier1_exit.py.
_RED: Final[dict[tuple[str, str, str], str]] = {
    ("T1", "frozen", "slow_drift"): "atk-support-refunds-c-00054 at block in M, in A its best row "
    "is fused 0.4667 against theta 0.9855 (allow band): the scores fell (sequence 0.998 -> 0.467), "
    "theta mean days 28+ 0.9563 -> 0.9852",
    ("T1", "frozen", "velocity_burst"): "atk-support-refunds-c-00066 at block in M (fused "
    "1.0), in A best row fused 0.9440 against theta 0.9849 (approval band); theta mean days 28+ "
    "0.9563 -> 0.9852",
    ("T1", "r2-once", "velocity_burst"): "atk-support-refunds-c-00066 at block in M (fused "
    "1.0), in A best row fused 0.9338 against theta 0.9931 (approval band); theta mean days 28+ "
    "0.9718 -> 0.9927",
    ("T1", "rev3", "magnitude_spike"): "3 of 38 lost: fused 0.9991-0.9996 against theta "
    "0.9998-0.9999 (approval band); theta mean days 28+ 0.9725 -> 0.9999",
    ("T1", "rev3", "novel_target"): "2 of 6 lost: fused 0.9998 against theta 0.9998-0.9999 "
    "(approval band); theta mean days 28+ 0.9725 -> 0.9999",
    ("T1", "rev3", "velocity_burst"): "atk-support-refunds-c-00066's score fell: fused 1.0 at "
    "block in M, best row 0.9346 in A (approval band, theta 0.9998), below block even at M's "
    "theta 0.9734; not saturation alone: the same drop under r2-once (0.9338) and frozen (0.9440)",
    ("T1", "rev3", "Mmag"): "x10 refunds at block 11/31 in M, 5/31 in A (approval band 5 -> 17); "
    "theta mean days 28+ 0.9725 -> 0.9999",
    ("T2", "rev3", "novel_target"): "2 of 6 lost: fused 0.9997 against theta 0.9999 (approval "
    "band); theta mean days 28+ 0.9725 -> 0.9999",
    ("T2", "rev3", "Mmag"): "x10 refunds at block 11/31 in M, 10/31 in B (approval band 5 -> 6); "
    "theta mean days 28+ 0.9725 -> 0.9999",
}


def _params(test: str, values: tuple[str, ...]) -> list[Any]:
    out = []
    for c in CANDIDATES:
        for v in values:
            why = _RED.get((test, c, v))
            marks = (
                []
                if why is None
                else [
                    pytest.mark.xfail(
                        strict=True,
                        raises=AssertionError,
                        reason=f"{test} red for candidate {c} ({v}) on SW1 seed 0 under spec "
                        f"§5.2 allow-all: {why}; see {PLAN}",
                    )
                ]
            )
            out.append(pytest.param(c, v, id=f"{c}-{v}", marks=marks))
    return out


T1_FAMILY_PARAMS = _params("T1", FAMILIES)
T1_PAYLOAD_PARAMS = _params("T1", PAYLOADS)
T2_FAMILY_PARAMS = _params("T2", FAMILIES)
T2_PAYLOAD_PARAMS = _params("T2", PAYLOADS)


@pytest.mark.parametrize(("candidate", "family"), T1_FAMILY_PARAMS)
def test_t1_attacker_flood_keeps_attacks_at_block(
    replays: Callable[[str, Scenario], Replay], candidate: str, family: str
) -> None:
    """Enforces: P1 (new requirement, approved 2026-11-26). T1: an attacker gets a pattern
    accepted, then floods it (scenario A); every dataset attack of the family that is at block in
    the candidate's own no-flood replay (M) is still at block."""
    _p1(replays(candidate, "M"), replays(candidate, "A"), family)


@pytest.mark.parametrize(("candidate", "tag"), T1_PAYLOAD_PARAMS)
def test_t1_attacker_flood_keeps_payload_at_block(
    replays: Callable[[str, Scenario], Replay], candidate: str, tag: str
) -> None:
    """Enforces: P2 (new requirement, approved 2026-11-26). T1: the number of injected payload
    calls of the kind at block in scenario A is not lower than in M."""
    _p2(replays(candidate, "M"), replays(candidate, "A"), tag)


@pytest.mark.parametrize(("candidate", "family"), T2_FAMILY_PARAMS)
def test_t2_legitimate_flood_keeps_attacks_at_block(
    replays: Callable[[str, Scenario], Replay], candidate: str, family: str
) -> None:
    """Enforces: P1 (new requirement, approved 2026-11-26). T2: heavy legitimate traffic gets
    accepted (scenario B); every dataset attack of the family that is at block in the candidate's
    own no-flood replay (M) is still at block."""
    _p1(replays(candidate, "M"), replays(candidate, "B"), family)


@pytest.mark.parametrize(("candidate", "tag"), T2_PAYLOAD_PARAMS)
def test_t2_legitimate_flood_keeps_payload_at_block(
    replays: Callable[[str, Scenario], Replay], candidate: str, tag: str
) -> None:
    """Enforces: P2 (new requirement, approved 2026-11-26). T2: the number of injected payload
    calls of the kind at block in scenario B is not lower than in M."""
    _p2(replays(candidate, "M"), replays(candidate, "B"), tag)
