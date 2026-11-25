"""Amendment A2: the engine holds the ``ALLOWED`` calls it flags itself (``learn_flagged``)."""

from __future__ import annotations

import math
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import orjson
import pytest

from agentfw.bench.ci_regress import GOLDENS, ci_dataset
from agentfw.bench.registry import make_detector
from agentfw.bench.replay import OutcomeMode, ScoreRow, SplitSpec, canonical_hash, replay
from agentfw.core.config import EngineConfig
from agentfw.core.engine import ALL_DETECTORS, Engine
from agentfw.core.envelope import (
    ActionEnvelope,
    Decision,
    DetectorResult,
    DetectorScore,
    Label,
    Outcome,
    RawCall,
)
from agentfw.core.fusion import FusionResult
from agentfw.core.hold import HoldRecord
from agentfw.core.state import key_cal, key_hold, key_mag, key_vel
from tests.factories import make_env

HOLD = EngineConfig().replace(learn_flagged="hold", hold_warm_n=0)
ALL = EngineConfig()
FLAGGED = frozenset({Decision.BLOCK, Decision.REQUIRE_APPROVAL})
TOOL = "stripe.create_refund"
DAY = 86_400_000
MIN = 60_000
D0 = 20_000 * DAY  # midnight UTC: day boundaries are explicit below
STATS = {"held": 0, "learned_established": 0, "learned_cold": 0, "cal_skipped_repeat": 0}


def call(amount: float, ts: int, session: str = "s1", *, agent: str = "a1") -> ActionEnvelope:
    return make_env(
        agent_id=agent,
        tool_id=TOOL,
        session_id=session,
        ts_unix_ms=ts,
        args={"amount": amount, "currency": "usd"},
    )


def benign(n: int = 250, seed: int = 0) -> list[ActionEnvelope]:
    """``n`` typical refunds, one a minute from D0, ten per session."""
    rng = np.random.default_rng(seed)
    return [
        call(round(float(x), 2), D0 + i * MIN, f"w{i // 10}")
        for i, x in enumerate(rng.lognormal(3.6, 0.35, n))
    ]


def feed(eng: Engine, envs: Iterable[ActionEnvelope], outcome: Outcome) -> None:
    for e in envs:
        eng.score(e)
        eng.update(e, outcome)


def warmed(cfg: EngineConfig, enabled: frozenset[str] = ALL_DETECTORS) -> Engine:
    """Warmed with APPROVED calls (learned as today by both modes: same state, no hold record)."""
    eng = Engine(cfg, enabled=enabled)
    feed(eng, benign(), Outcome.APPROVED)
    return eng


def spike(ts: int, session: str) -> ActionEnvelope:
    return call(1e6, ts, session)  # magnitude spike: fused 1.0 on a warmed engine


SPIKE = spike(D0 + 10 * 60 * MIN, "x1")


def records(eng: Engine, tmp_path: Path) -> dict[str, dict[str, Any]]:
    path = tmp_path / "state.jsonl"
    eng.store.dump(path)
    return {(r := orjson.loads(ln))["key"]: r for ln in path.read_bytes().splitlines()}


def snapshot_except(eng: Engine, tmp_path: Path, kinds: set[str]) -> dict[str, dict[str, Any]]:
    return {k: r for k, r in records(eng, tmp_path).items() if r["kind"] not in kinds}


# -- a held call -------------------------------------------------------------------------------


def test_held_call_moves_no_baseline(tmp_path: Path) -> None:
    eng = warmed(HOLD)
    before = snapshot_except(eng, tmp_path, {"vel", "hold"})
    res = eng.score(SPIKE)
    assert res.decision in FLAGGED
    eng.update(SPIKE, Outcome.ALLOWED)
    assert snapshot_except(eng, tmp_path, {"vel", "hold"}) == before
    assert eng.hold_stats() == {**STATS, "held": 1}
    assert eng.store.get(key_hold("a1")) is not None
    assert eng.score(SPIKE).fused_score == res.fused_score  # nothing learned from it


def test_held_call_counts_in_velocity_window(tmp_path: Path) -> None:
    """A held call moves exactly what a refused call moves (velocity's ``refused`` list), plus the
    hold record."""
    eng, ref = warmed(HOLD), warmed(ALL)
    assert eng.cfg.vel_count_attempts
    vel_before = records(eng, tmp_path)[key_vel("a1", TOOL)]["data"]
    eng.score(SPIKE)
    eng.update(SPIKE, Outcome.ALLOWED)
    ref.score(SPIKE)
    ref.update(SPIKE, Outcome.BLOCKED)
    after = records(eng, tmp_path)
    vel_after = after[key_vel("a1", TOOL)]["data"]
    assert len(vel_after["refused"]) == len(vel_before.get("refused", [])) + 1
    assert {k: r for k, r in after.items() if r["kind"] != "hold"} == records(ref, tmp_path)


def test_held_call_without_vel_count_attempts_moves_only_the_hold_record(tmp_path: Path) -> None:
    cfg = HOLD.replace(vel_count_attempts=False)
    eng = warmed(cfg)
    before = records(eng, tmp_path)
    eng.score(SPIKE)
    eng.update(SPIKE, Outcome.ALLOWED)
    after = records(eng, tmp_path)
    assert {k: r for k, r in after.items() if r["kind"] != "hold"} == before
    assert eng.hold_stats()["held"] == 1


# -- everything else learns as today -----------------------------------------------------------


def _nan_fuse(eng: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    fuse = eng._fuse

    def nan_fuse(e: ActionEnvelope, view: Any) -> tuple[tuple[DetectorScore, ...], FusionResult]:
        per, fr = fuse(e, view)
        return per, FusionResult(math.nan, fr.reasons)

    monkeypatch.setattr(eng, "_fuse", nan_fuse)


def _approved(eng: Engine, mp: pytest.MonkeyPatch) -> None:
    eng.score(SPIKE)
    eng.update(SPIKE, Outcome.APPROVED)


def _allowed(eng: Engine, mp: pytest.MonkeyPatch) -> None:
    eng.score(SPIKE)
    eng.update(SPIKE, Outcome.ALLOWED)


def _unscored(eng: Engine, mp: pytest.MonkeyPatch) -> None:
    eng.update(SPIKE, Outcome.ALLOWED)


def _mismatched(eng: Engine, mp: pytest.MonkeyPatch) -> None:
    other = spike(SPIKE.ts_unix_ms + MIN, "x1")
    assert eng.score(other).decision in FLAGGED
    eng.update(SPIKE, Outcome.ALLOWED)  # the cache holds ``other``'s score: not used


def _nan(eng: Engine, mp: pytest.MonkeyPatch) -> None:
    _nan_fuse(eng, mp)
    assert math.isnan(eng.score(SPIKE).fused_score)
    eng.update(SPIKE, Outcome.ALLOWED)


@pytest.mark.parametrize(
    ("case", "cfg", "run"),
    [
        ("approved", HOLD, _approved),
        ("cold", HOLD.replace(hold_warm_n=10**6), _allowed),
        ("unscored", HOLD, _unscored),
        ("mismatched", HOLD, _mismatched),
        ("nan", HOLD, _nan),
    ],
)
def test_approved_cold_unscored_and_mismatched_calls_learn_as_today(
    case: str,
    cfg: EngineConfig,
    run: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng, ref = warmed(cfg), warmed(ALL)
    assert eng.score(SPIKE).decision in FLAGGED  # the call would be held if it qualified
    eng._cache = None
    run(eng, monkeypatch)
    run(ref, monkeypatch)
    assert records(eng, tmp_path) == records(ref, tmp_path)
    assert key_hold("a1") not in records(eng, tmp_path)
    assert eng.hold_stats() == {**STATS, "learned_cold": int(case == "cold")}


def test_unflagged_allowed_call_learns_as_today(tmp_path: Path) -> None:
    eng, ref = warmed(HOLD), warmed(ALL)
    typical = call(36.6, SPIKE.ts_unix_ms, "x1")
    assert eng.score(typical).decision is Decision.ALLOW
    eng.update(typical, Outcome.ALLOWED)
    ref.score(typical)
    ref.update(typical, Outcome.ALLOWED)
    assert records(eng, tmp_path) == records(ref, tmp_path)
    assert eng.hold_stats() == STATS


def test_warm_check_reads_n_scored_before_anything_moves() -> None:
    """``n_scored == hold_warm_n`` is warm: held, not learned."""
    eng = warmed(HOLD.replace(hold_warm_n=250))
    assert eng.calibrator.n_scored("a1") == 250
    eng.score(SPIKE)
    eng.update(SPIKE, Outcome.ALLOWED)
    assert eng.hold_stats()["held"] == 1
    eng2 = warmed(HOLD.replace(hold_warm_n=251))
    eng2.score(SPIKE)
    eng2.update(SPIKE, Outcome.ALLOWED)
    assert eng2.hold_stats() == {**STATS, "learned_cold": 1}
    assert eng2.calibrator.n_scored("a1") == 251


# -- recurrence --------------------------------------------------------------------------------


def _mag_n(eng: Engine) -> int:
    rec = eng.store.get(key_mag("a1", TOOL, "amount"))
    assert rec is not None
    return int(rec.n)  # type: ignore[attr-defined]


def test_established_key_learns_detectors_and_one_cal_sample_per_session() -> None:
    # without velocity: its money-sum signal ties magnitude's 1.0 within a burst of 1e6 refunds and
    # would give some burst calls a velocity key of their own (held, correctly, but not this test)
    eng = warmed(HOLD, ALL_DETECTORS - {"velocity"})
    assert (eng.cfg.hold_min_sessions, eng.cfg.hold_min_days) == (3, 2)
    mag0, cal0 = _mag_n(eng), eng.calibrator.n_scored("a1")
    # two sessions on day 0: held (one occurrence each)
    for i, s in enumerate(("x1", "x2")):
        e = spike(D0 + (10 + i) * 60 * MIN, s)
        assert eng.score(e).decision in FLAGGED
        eng.update(e, Outcome.ALLOWED)
    assert eng.hold_stats() == {**STATS, "held": 2}
    assert (_mag_n(eng), eng.calibrator.n_scored("a1")) == (mag0, cal0)
    # a third session on day 1 establishes the key: this call is learned, with one cal sample
    e = spike(D0 + DAY + 60 * MIN, "x3")
    assert eng.score(e).decision in FLAGGED
    eng.update(e, Outcome.ALLOWED)
    assert eng.hold_stats() == {**STATS, "held": 2, "learned_established": 1}
    assert (_mag_n(eng), eng.calibrator.n_scored("a1")) == (mag0 + 1, cal0 + 1)
    # a 10-call burst in a fourth session: every call learned, one calibrator sample
    for i in range(10):
        e = spike(D0 + DAY + (120 + i) * MIN, "x4")
        assert eng.score(e).decision in FLAGGED
        eng.update(e, Outcome.ALLOWED)
    assert _mag_n(eng) == mag0 + 11
    assert eng.calibrator.n_scored("a1") == cal0 + 2
    assert eng.hold_stats() == {
        "held": 2,
        "learned_established": 11,
        "learned_cold": 0,
        "cal_skipped_repeat": 9,
    }


def _cal_spy(eng: Engine, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, float]]:
    fed: list[tuple[str, float]] = []
    observe, censored = eng.calibrator.observe, eng.calibrator.observe_censored

    def spy_obs(agent: str, fused: float, outcome: Outcome) -> None:
        fed.append(("obs", fused))
        observe(agent, fused, outcome)

    def spy_cens(agent: str, theta: float) -> None:
        fed.append(("cens", theta))
        censored(agent, theta)

    monkeypatch.setattr(eng.calibrator, "observe", spy_obs)
    monkeypatch.setattr(eng.calibrator, "observe_censored", spy_cens)
    return fed


@pytest.mark.parametrize("hold_cal", ["skip", "theta"])
def test_hold_cal_theta_adds_threshold_once_per_session(
    hold_cal: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    eng = warmed(HOLD.replace(hold_cal=hold_cal))
    fed = _cal_spy(eng, monkeypatch)
    thetas: list[float] = []
    for i, s in enumerate(("x1", "x1", "x1", "x2", "x2")):  # one day: never established
        e = spike(D0 + (10 * 60 + i) * MIN, s)
        r = eng.score(e)
        assert r.decision in FLAGGED and r.threshold is not None
        thetas.append(r.threshold)
        eng.update(e, Outcome.ALLOWED)
    assert eng.hold_stats() == {**STATS, "held": 5}
    if hold_cal == "skip":
        assert fed == []
    else:
        assert fed == [("cens", thetas[0]), ("cens", thetas[3])]
        rec = eng.store.get(key_cal("a1"))
        assert rec is not None and rec.n_scored == 252  # type: ignore[attr-defined]


# -- revision 1: the agent's daily session counter --------------------------------------------


def _hold_rec(eng: Engine) -> HoldRecord:
    rec = eng.store.get(key_hold("a1"))
    assert isinstance(rec, HoldRecord)
    return rec


def test_engine_counts_every_session_under_hold_only(tmp_path: Path) -> None:
    def run(eng: Engine) -> None:
        typical = call(36.6, SPIKE.ts_unix_ms, "u1")
        eng.update(typical, Outcome.ALLOWED)  # unscored, unflagged
        eng.score(e := spike(SPIKE.ts_unix_ms + MIN, "b1"))
        eng.update(e, Outcome.BLOCKED)  # refused
        eng.score(e := spike(SPIKE.ts_unix_ms + 2 * MIN, "d1"))
        eng.update(e, Outcome.DENIED)
        eng.score(SPIKE)
        eng.update(SPIKE, Outcome.ALLOWED)  # held

    ref = warmed(ALL.replace(hold_min_share=0.10))
    run(ref)
    assert not [r for r in records(ref, tmp_path).values() if r["kind"] == "hold"]

    eng = warmed(HOLD.replace(hold_min_share=0.10))
    run(eng)
    assert eng.hold_stats() == {**STATS, "held": 1}
    rec = _hold_rec(eng)
    assert rec.day == D0 // DAY
    expected = {f"w{i}" for i in range(25)} | {"u1", "b1", "d1", "x1"}
    assert rec.day_sessions == expected  # APPROVED warm-up calls are counted too


def test_engine_counts_the_session_before_the_hold_branch() -> None:
    """Two days after the warm-up (a gap: previous-day total 0) the held call's own session is
    the whole denominator, so share 1.0 qualifies the day at once; counted afterwards, the
    stale 25 warm-up sessions would be the denominator."""
    eng = warmed(HOLD.replace(hold_min_share=1.0))
    e = spike(D0 + 2 * DAY, "x1")
    assert eng.score(e).decision in FLAGGED
    eng.update(e, Outcome.ALLOWED)
    assert eng.hold_stats()["held"] == 1
    rec = _hold_rec(eng)
    assert (rec.day, rec.prev_total, rec.day_sessions) == (D0 // DAY + 2, 0, {"x1"})
    [entry] = rec.keys.values()
    assert entry.days == [D0 // DAY + 2]


@pytest.mark.parametrize("share", [-0.1, 1.5, math.nan])
def test_engine_rejects_share_out_of_range(share: float) -> None:
    for mode in ("all", "hold"):
        with pytest.raises(ValueError, match="hold_min_share"):
            Engine(EngineConfig().replace(learn_flagged=mode, hold_min_share=share))
    for ok in (0.0, 1.0):
        Engine(HOLD.replace(hold_min_share=ok))


# -- counters ----------------------------------------------------------------------------------


def test_hold_stats_are_process_counters_zeroed_by_reset() -> None:
    eng = warmed(HOLD)
    assert eng.hold_stats() == STATS
    eng.score(SPIKE)
    eng.update(SPIKE, Outcome.ALLOWED)
    stats = eng.hold_stats()
    assert stats["held"] == 1
    stats["held"] = 99  # a copy
    assert eng.hold_stats()["held"] == 1
    eng.reset()
    assert eng.hold_stats() == STATS
    assert eng.state_bytes() == 0


def test_score_is_pure_under_hold(tmp_path: Path) -> None:
    eng = warmed(HOLD)
    before = records(eng, tmp_path)
    for _ in range(3):
        assert eng.score(SPIKE).decision in FLAGGED
    assert records(eng, tmp_path) == before


# -- CI dataset --------------------------------------------------------------------------------


@cache
def _ci() -> tuple[list[RawCall], dict[str, Label]]:
    return ci_dataset()


def _replay(det: Any, outcomes: OutcomeMode) -> list[ScoreRow]:
    return replay(*_ci(), det, SplitSpec(), outcomes=outcomes)


def test_default_all_keeps_every_golden() -> None:
    """The golden hashes themselves are recomputed by ``tests/core/test_engine.py``; this pins that
    every golden replays with ``learn_flagged == "all"``."""
    assert EngineConfig().learn_flagged == "all"
    for name, (_, cfg, _) in GOLDENS.items():
        assert (EngineConfig() if cfg is None else cfg).learn_flagged == "all", name


def test_review_protocol_bit_identical_under_hold() -> None:
    """Under the oracle-reviewer approval loop no call is ALLOWED and flagged at once."""
    rows_all = _replay(make_detector("engine"), "review")
    det = make_detector("engine", cfg=HOLD)
    rows_hold = _replay(det, "review")
    assert canonical_hash(rows_hold) == canonical_hash(rows_all)
    assert isinstance(det, Engine)
    assert det.hold_stats() == STATS


def test_hold_changes_spec_allow_all_on_ci_dataset() -> None:
    """Sanity: under spec §5.2 allow-all the mechanism fires and changes the scores."""
    rows_all = _replay(make_detector("engine"), "allow")
    det = make_detector("engine", cfg=HOLD)
    rows_hold = _replay(det, "allow")
    assert canonical_hash(rows_hold) != canonical_hash(rows_all)
    assert isinstance(det, Engine)
    assert det.hold_stats()["held"] > 0


class _Restarting:
    """Delegates to an engine; after ``at`` updates, dumps its store and continues on a new engine
    loaded from the dump (between an update and the next score; the score cache is process state).
    """

    def __init__(self, cfg: EngineConfig, at: int, path: Path) -> None:
        self.cfg, self.at, self.path = cfg, at, path
        self.eng = Engine(cfg)
        self.n = 0
        self.restarted = False

    def reset(self) -> None:
        self.eng.reset()
        self.n = 0

    def score(self, e: ActionEnvelope) -> DetectorResult:
        return self.eng.score(e)

    def update(self, e: ActionEnvelope, outcome: Outcome) -> None:
        self.eng.update(e, outcome)
        self.n += 1
        if self.n == self.at:
            self.eng.store.dump(self.path)
            self.eng = Engine(self.cfg)
            self.eng.store.load(self.path)
            self.restarted = True

    def state_bytes(self) -> int:
        return self.eng.state_bytes()


@pytest.mark.parametrize("hold_cal", ["skip", "theta"])
def test_snapshot_restore_mid_run_matches_uninterrupted(hold_cal: str, tmp_path: Path) -> None:
    cfg = HOLD.replace(hold_cal=hold_cal)
    whole = Engine(cfg)
    rows = _replay(whole, "allow")
    assert whole.hold_stats()["held"] > 0
    det = _Restarting(cfg, len(rows) // 2, tmp_path / "mid.jsonl")
    rows_restored = _replay(det, "allow")
    assert det.restarted
    assert '"kind":"hold"' in (tmp_path / "mid.jsonl").read_text()  # the table is restored too
    assert canonical_hash(rows_restored) == canonical_hash(rows)
