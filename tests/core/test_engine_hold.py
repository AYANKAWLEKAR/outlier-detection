"""Amendment A2: the engine holds the ``ALLOWED`` calls it flags itself (``learn_flagged``)."""

from __future__ import annotations

import math
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import Any, Final

import numpy as np
import orjson
import pytest

from agentfw.bench.ci_regress import GOLDENS, ci_dataset
from agentfw.bench.registry import make_detector
from agentfw.bench.replay import OutcomeMode, ScoreRow, SplitSpec, canonical_hash, replay
from agentfw.core.config import BR_MODES, EngineConfig
from agentfw.core.detectors.novelty import NoveltyRecord
from agentfw.core.engine import ALL_DETECTORS, Engine
from agentfw.core.envelope import (
    ActionEnvelope,
    Decision,
    DetectorResult,
    DetectorScore,
    FieldType,
    Label,
    Outcome,
    RawCall,
)
from agentfw.core.fusion import FusionResult
from agentfw.core.hold import HoldRecord
from agentfw.core.state import key_cal, key_hold, key_mag, key_nov, key_vel
from tests.factories import make_env

# These tests were written against the pre-freeze hold_* defaults; pin them so each keeps testing
# the mechanism it names (the frozen grid point is EngineConfig()'s default, see test_config).
HOLD = EngineConfig().replace(
    learn_flagged="hold",
    hold_warm_n=0,
    hold_cal="skip",
    hold_min_days=2,
    hold_min_share=0.0,
    hold_nov_count="off",
    hold_cal_est="once",
)
ALL = EngineConfig()
# The frozen candidate (EngineConfig()'s hold_* defaults) with the warm-up off, so that hold can
# fire on the CI dataset, where no agent reaches hold_warm_n = 500 scores.
FROZEN_W0 = EngineConfig().replace(learn_flagged="hold", hold_warm_n=0)
FLAGGED = frozenset({Decision.BLOCK, Decision.REQUIRE_APPROVAL})
TOOL = "stripe.create_refund"
DAY = 86_400_000
MIN = 60_000
D0 = 20_000 * DAY  # midnight UTC: day boundaries are explicit below
STATS = {
    "held": 0,
    "learned_established": 0,
    "learned_cold": 0,
    "learned_unscored": 0,
    "cal_skipped_repeat": 0,
    "nov_counted": 0,
}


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
    assert eng.hold_stats() == {
        **STATS,
        "learned_cold": int(case == "cold"),
        "learned_unscored": int(case in ("unscored", "mismatched")),
    }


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
        **STATS,
        "held": 2,
        "learned_established": 11,
        "cal_skipped_repeat": 9,
    }


def test_back_dated_flagged_calls_count_toward_the_agents_current_day() -> None:
    """Through the engine (the session is counted before the touch): nine flagged sessions on one
    day, their calls dated back across three earlier days, are one qualifying day. All nine are
    held and the key is not accepted."""
    eng = warmed(FROZEN_W0, ALL_DETECTORS - {"velocity"})  # 25 sessions on day 0
    first = call(36.6, D0 + DAY, "n0")  # opens day 1 in order: the previous-day total is 25
    assert eng.score(first).decision is Decision.ALLOW
    eng.update(first, Outcome.ALLOWED)
    rec = eng.store.get(key_hold("a1"))
    assert isinstance(rec, HoldRecord) and (rec.day, rec.prev_total) == (20_001, 25)
    for i in range(9):  # 3 sessions (the share of 25) dated on each of days -3, -2 and -1
        e = spike(D0 + (i // 3 - 3) * DAY + i * MIN, f"b{i}")
        assert eng.score(e).decision in FLAGGED
        eng.update(e, Outcome.ALLOWED)
    assert eng.hold_stats() == {**STATS, "held": 9}
    assert [list(v.days) for v in rec.keys.values()] == [[20_001]]
    assert rec.day == 20_001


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


# -- revision 2: a held first sighting counts in the field's new-value rate ---------------------

NOV_TOOL = "crm.update_ticket"
NOV = frozenset({"novelty"})  # novelty alone: its hits are the top hits below
KNOWN = [f"cus_known{i:04d}" for i in range(5)]


def nov_call(
    x_id: str, ts: int, session: str, *, kind: str = "refund", flag: object = True
) -> ActionEnvelope:
    return make_env(
        agent_id="a1",
        tool_id=NOV_TOOL,
        session_id=session,
        ts_unix_ms=ts,
        args={"x_id": x_id, "kind": kind, "flag": flag},
    )


def nov_engine(mode: str, **kw: Any) -> Engine:
    """Warmed with APPROVED calls over 5 ids and 2 kinds: the first ``type_min_obs`` type the
    paths, the next ``novelty_full_n`` fill each novelty record with no singletons and a full
    ramp, so an unseen ``x_id`` or ``kind`` scores 1.0."""
    eng = Engine(HOLD.replace(hold_nov_count=mode, **kw), enabled=NOV)
    n = eng.cfg.type_min_obs + eng.cfg.novelty_full_n
    feed(
        eng,
        (
            nov_call(KNOWN[i % 5], D0 + i * MIN, f"w{i // 10}", kind=("refund", "charge")[i % 2])
            for i in range(n)
        ),
        Outcome.APPROVED,
    )
    return eng


def _nov_rec(eng: Engine, path: str) -> NoveltyRecord:
    rec = eng.store.get(key_nov("a1", NOV_TOOL, path))
    assert isinstance(rec, NoveltyRecord)
    return rec


def _counts(eng: Engine, path: str) -> tuple[int, int, int]:
    rec = _nov_rec(eng, path)
    return rec.n_total, rec.n_singletons, rec.n_distinct


def _top(r: DetectorResult) -> DetectorScore:
    return max(r.per_detector, key=lambda s: s.score)


def _held(eng: Engine, e: ActionEnvelope) -> DetectorResult:
    r = eng.score(e)
    assert r.decision in FLAGGED
    eng.update(e, Outcome.ALLOWED)
    return r


T1 = D0 + 10 * 60 * MIN


def test_nov_count_fixture_types() -> None:
    r = nov_engine("id").score(nov_call(KNOWN[0], T1, "x1"))
    assert r.field_types is not None
    assert r.field_types["x_id"] is FieldType.ID
    assert r.field_types["kind"] is FieldType.CATEGORICAL
    assert r.field_types["flag"] is FieldType.BOOL
    assert r.decision is Decision.ALLOW


def test_held_first_sighting_of_an_id_counts_once() -> None:
    eng = nov_engine("id")
    before = _counts(eng, "x_id")
    e = nov_call("cus_fresh0000", T1, "x1")
    r = _held(eng, e)
    assert (_top(r).detector, _top(r).field) == ("novelty", "x_id")
    assert _counts(eng, "x_id") == tuple(c + 1 for c in before)
    assert "cus_fresh0000" not in _nov_rec(eng, "x_id").seen  # still unseen: still held
    assert eng.hold_stats() == {**STATS, "held": 1, "nov_counted": 1}
    _held(eng, nov_call("cus_fresh0000", T1 + MIN, "x2"))  # same key: not new
    assert _counts(eng, "x_id") == tuple(c + 1 for c in before)
    assert eng.hold_stats() == {**STATS, "held": 2, "nov_counted": 1}


@pytest.mark.parametrize(("mode", "counted"), [("id", 0), ("all", 1)])
def test_categorical_path_counts_only_under_all(mode: str, counted: int) -> None:
    eng = nov_engine(mode)
    before = _counts(eng, "kind")
    r = _held(eng, nov_call(KNOWN[0], T1, "x1", kind="chargeback"))
    assert (_top(r).detector, _top(r).field) == ("novelty", "kind")
    assert _counts(eng, "kind") == tuple(c + counted for c in before)
    assert eng.hold_stats() == {**STATS, "held": 1, "nov_counted": counted}


def test_bool_type_violation_never_counts() -> None:
    eng = nov_engine("all")
    before = _counts(eng, "flag")
    r = _held(eng, nov_call(KNOWN[0], T1, "x1", flag=7))
    assert (_top(r).field, _top(r).evidence.get("type_violation")) == ("flag", "bool")
    assert _counts(eng, "flag") == before
    assert eng.hold_stats() == {**STATS, "held": 1}


def test_off_counts_nothing(tmp_path: Path) -> None:
    eng = nov_engine("off")
    before = snapshot_except(eng, tmp_path, {"hold"})
    _held(eng, nov_call("cus_fresh0000", T1, "x1"))
    assert snapshot_except(eng, tmp_path, {"hold"}) == before
    assert eng.hold_stats() == {**STATS, "held": 1}


@pytest.mark.parametrize(
    ("kw", "outcome"),
    [
        ({"hold_warm_n": 10**6}, Outcome.ALLOWED),  # learned: calibrator cold
        ({}, Outcome.BLOCKED),
        ({}, Outcome.DENIED),
        ({}, Outcome.APPROVED),
    ],
)
def test_calls_not_held_count_nothing(kw: dict[str, Any], outcome: Outcome, tmp_path: Path) -> None:
    eng, ref = nov_engine("id", **kw), nov_engine("off", **kw)
    e = nov_call("cus_fresh0000", T1, "x1")
    for x in (eng, ref):
        assert x.score(e).decision in FLAGGED
        x.update(e, outcome)
    assert records(eng, tmp_path) == records(ref, tmp_path)
    assert eng.hold_stats() == ref.hold_stats()
    assert eng.hold_stats()["nov_counted"] == 0


def test_learned_established_call_counts_nothing_more() -> None:
    """Stated approximation (2): the held first sighting counted once, and the learned call
    pushes the value as the first sighting of the record."""
    eng = nov_engine("id", hold_min_sessions=2, hold_min_days=1)
    before = _counts(eng, "x_id")
    _held(eng, nov_call("cus_fresh0000", T1, "x1"))
    e = nov_call("cus_fresh0000", T1 + MIN, "x2")
    assert eng.score(e).decision in FLAGGED
    eng.update(e, Outcome.ALLOWED)  # established: learned
    assert eng.hold_stats() == {**STATS, "held": 1, "learned_established": 1, "nov_counted": 1}
    assert _counts(eng, "x_id") == (before[0] + 2, before[1] + 2, before[2] + 2)
    assert _nov_rec(eng, "x_id").seen["cus_fresh0000"] == 1


def _fresh_id_scores(mode: str) -> tuple[Engine, list[float]]:
    """``novelty_full_n + 2`` fresh ids, one per session. Under counting the k-th fresh id scores
    n / (n + k) (n = novelty_full_n warm-up sightings, k earlier fresh singletons), so the last
    one, k = n + 1, is below 0.5."""
    eng = nov_engine(mode)
    out: list[float] = []
    for k in range(eng.cfg.novelty_full_n + 2):
        e = nov_call(f"cus_fresh{k:04d}", T1 + k * MIN, f"x{k}")
        r = eng.score(e)
        [s] = [s for s in r.per_detector if s.field == "x_id"]
        out.append(s.score)
        eng.update(e, Outcome.ALLOWED)
    return eng, out


def test_fresh_ids_lower_the_unseen_score_only_when_counted() -> None:
    eng, counted = _fresh_id_scores("id")
    n = eng.cfg.novelty_full_n
    assert counted == [pytest.approx(n / (n + k)) for k in range(len(counted))]
    assert counted[-1] < counted[0] and counted[-1] < 0.5
    assert eng.hold_stats() == {**STATS, "held": len(counted), "nov_counted": len(counted)}
    off, flat = _fresh_id_scores("off")
    assert flat == [pytest.approx(1.0)] * len(flat)
    assert off.hold_stats() == {**STATS, "held": len(flat)}


def test_engine_rejects_unknown_hold_nov_count() -> None:
    for mode in ("all", "hold"):
        with pytest.raises(ValueError, match="hold_nov_count.*off.*id.*all"):
            Engine(EngineConfig().replace(learn_flagged=mode, hold_nov_count="bogus"))
    for ok in ("off", "id", "all"):
        Engine(HOLD.replace(hold_nov_count=ok))


# -- revision 3: an established key's calls all feed the calibrator ----------------------------


def _established_burst(eng: Engine) -> None:
    """Establish the spike key: two sessions on day 0, a third on day 1."""
    for ts, s in ((D0 + 600 * MIN, "x1"), (D0 + 601 * MIN, "x2"), (D0 + DAY + 60 * MIN, "x3")):
        e = spike(ts, s)
        assert eng.score(e).decision in FLAGGED
        eng.update(e, Outcome.ALLOWED)


def _two_repeats(eng: Engine) -> int:
    n0 = eng.calibrator.n_scored("a1")
    for i in range(2):
        e = spike(D0 + DAY + (120 + i) * MIN, "x4")
        assert eng.score(e).decision in FLAGGED
        eng.update(e, Outcome.ALLOWED)
    return eng.calibrator.n_scored("a1") - n0


def test_cal_est_all_feeds_every_established_call() -> None:
    eng = warmed(HOLD.replace(hold_cal_est="all"), ALL_DETECTORS - {"velocity"})
    _established_burst(eng)
    assert _two_repeats(eng) == 2
    assert eng.hold_stats()["cal_skipped_repeat"] == 0


def test_cal_est_once_feeds_an_established_key_once_per_session() -> None:
    eng = warmed(HOLD, ALL_DETECTORS - {"velocity"})
    assert eng.cfg.hold_cal_est == "once"
    _established_burst(eng)
    assert _two_repeats(eng) == 1
    assert eng.hold_stats()["cal_skipped_repeat"] == 1


@pytest.mark.parametrize("hold_cal", ["skip", "theta"])
def test_cal_est_all_leaves_held_calls_to_hold_cal(
    hold_cal: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    eng = warmed(HOLD.replace(hold_cal=hold_cal, hold_cal_est="all"))
    fed = _cal_spy(eng, monkeypatch)
    for i, s in enumerate(("x1", "x1", "x1", "x2", "x2")):  # one day: never established
        e = spike(D0 + (10 * 60 + i) * MIN, s)
        assert eng.score(e).decision in FLAGGED
        eng.update(e, Outcome.ALLOWED)
    assert eng.hold_stats() == {**STATS, "held": 5}
    assert [kind for kind, _ in fed] == ([] if hold_cal == "skip" else ["cens", "cens"])


def test_engine_rejects_unknown_hold_cal_est() -> None:
    for mode in ("all", "hold"):
        with pytest.raises(ValueError, match="hold_cal_est.*once.*all"):
            Engine(EngineConfig().replace(learn_flagged=mode, hold_cal_est="bogus"))
    for ok in ("once", "all"):
        Engine(HOLD.replace(hold_cal_est=ok))


def test_counts_survive_snapshot_restore(tmp_path: Path) -> None:
    eng = nov_engine("id")
    _held(eng, nov_call("cus_fresh0000", T1, "x1"))
    path = tmp_path / "snap.jsonl"
    eng.store.dump(path)
    back = Engine(eng.cfg, enabled=NOV)
    back.store.load(path)
    assert _counts(back, "x_id") == _counts(eng, "x_id")
    assert records(back, tmp_path) == records(eng, tmp_path)
    nxt = nov_call("cus_fresh0001", T1 + MIN, "x2")
    assert back.score(nxt).fused_score == eng.score(nxt).fused_score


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


def test_second_update_of_a_held_call_is_counted_as_learned_unscored() -> None:
    """The first ``update`` holds the call and uses up its score; a second ``update`` of the same
    call finds none, learns it in full (decision 011, open failure 13) and counts it."""
    eng = warmed(HOLD)
    mag0 = _mag_n(eng)
    assert eng.score(SPIKE).decision in FLAGGED
    eng.update(SPIKE, Outcome.ALLOWED)
    assert (eng.hold_stats(), _mag_n(eng)) == ({**STATS, "held": 1}, mag0)
    eng.update(SPIKE, Outcome.ALLOWED)
    assert eng.hold_stats() == {**STATS, "held": 1, "learned_unscored": 1}
    assert _mag_n(eng) == mag0 + 1


def test_known_limit_011_learned_unscored_misses_a_call_whose_fresh_score_is_not_flagged() -> None:
    """Known limit (decision 011, open failure 13): the count asks the fresh score at ``update``.
    A call its own score flagged, then left without that score while 400 overlapping calls of
    the same size were approved and learned, is no longer flagged when its ``update`` arrives:
    it is learned in full and not counted. The count is not a bound on missed holds."""
    eng = warmed(HOLD)
    a = call(300.0, D0 + 10 * 60 * MIN, "x1")
    assert eng.score(a).decision in FLAGGED
    for i in range(400):
        b = call(300.0 + (i % 7) * 0.5, a.ts_unix_ms + i * MIN, f"o{i // 10}")
        eng.score(b)  # the one-slot cache now holds b's score, not a's
        eng.update(b, Outcome.APPROVED)
    mag0 = _mag_n(eng)
    eng.update(a, Outcome.ALLOWED)
    assert _mag_n(eng) == mag0 + 1  # learned in full
    assert eng.hold_stats() == STATS  # neither held nor counted


def test_learned_unscored_counts_a_cold_agents_call_too() -> None:
    """The count does not ask whether the call would have been held: a cold agent's flagged call
    without its own score is counted here, and not as ``learned_cold``."""
    eng = warmed(HOLD.replace(hold_warm_n=10**6))
    assert eng.score(SPIKE).decision in FLAGGED
    eng._cache = None
    eng.update(SPIKE, Outcome.ALLOWED)
    assert eng.hold_stats() == {**STATS, "learned_unscored": 1}


@pytest.mark.parametrize("outcome", [Outcome.APPROVED, Outcome.BLOCKED, Outcome.DENIED])
def test_learned_unscored_counts_allowed_calls_only(outcome: Outcome) -> None:
    eng = warmed(HOLD)
    assert eng.score(SPIKE).decision in FLAGGED
    eng._cache = None
    eng.update(SPIKE, outcome)
    assert eng.hold_stats() == STATS


def test_unflagged_call_without_its_own_score_is_not_counted() -> None:
    eng = warmed(HOLD)
    typical = call(36.6, SPIKE.ts_unix_ms, "x1")
    assert eng.score(typical).decision is Decision.ALLOW
    eng._cache = None
    eng.update(typical, Outcome.ALLOWED)
    assert eng.hold_stats() == STATS


def test_learned_unscored_stays_zero_with_the_switch_off() -> None:
    eng = warmed(ALL)
    assert eng.score(SPIKE).decision in FLAGGED
    eng._cache = None
    eng.update(SPIKE, Outcome.ALLOWED)
    assert eng.hold_stats() == STATS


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


@pytest.mark.parametrize("cfg", [HOLD, FROZEN_W0], ids=["pre-freeze", "frozen-warm0"])
def test_review_protocol_bit_identical_under_hold(cfg: EngineConfig) -> None:
    """Under the oracle-reviewer approval loop no call is ALLOWED and flagged at once. B7 at the
    frozen settings: ``frozen-warm0`` is the frozen candidate with ``hold_warm_n=0``, so a flagged
    allowed call would be held from the first score (the daily session counter is written but no
    score moves)."""
    rows_all = _replay(make_detector("engine"), "review")
    det = make_detector("engine", cfg=cfg)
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


# Recorded by running this test once at the commit that added it (no other source): a later change
# to hold.py or to the hold branch of the engine that moves a score must update it knowingly.
FROZEN_W0_ALLOW_HASH = "4f216f5c9de957e227cbb9dec866a8a9e3c4248c873c985e2c99f12a3488112f"
FROZEN_W0_ALLOW_STATS = {
    "held": 157,
    "learned_established": 4,
    "learned_cold": 0,
    "learned_unscored": 0,
    "cal_skipped_repeat": 0,
    "nov_counted": 23,
}


def test_frozen_hold_pins_its_scores_under_spec_allow_all_on_ci_dataset() -> None:
    """Bit-level pin of hold mode: the score hash of the frozen candidate with ``hold_warm_n=0``
    replayed under spec §5.2 allow-all on the CI dataset, and its hold counters."""
    det = make_detector("engine", cfg=FROZEN_W0)
    rows = _replay(det, "allow")
    assert isinstance(det, Engine)
    assert det.hold_stats() == FROZEN_W0_ALLOW_STATS
    assert canonical_hash(rows) == FROZEN_W0_ALLOW_HASH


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


# --- Hold mode and the trajectory features (docs/decisions/014-hold-with-trajectory.md) -----------
# Hold mode runs with the three trajectory switches that change neither a decision nor what is
# learned: ``br_mode="score"``, ``escalate`` (with no judge) and ``sessions`` (shadow). Every other
# value of a trajectory switch that is not off and an injected judge
# (``tests/core/test_engine_hold_trajectory.py``) are refused at start-up, each for the reason
# decision 014 gives: a stage that can change a call's decision (what hold does with such a call
# is not built), a switch that moves scores (a different scoring candidate), and a judge (its
# allow is not a reviewer's label). The ``vital`` detector was refused until T-30 was decided and
# runs with hold since (``docs/decisions/015-vital-loop-run.md``).

#: The (switch, value) pairs hold mode runs with; equal to the engine's ``_HOLD_LIFTED``.
HOLD_LIFTED: Final[frozenset[tuple[str, object]]] = frozenset(
    {("br_mode", "score"), ("escalate", True), ("sessions", True)}
)
#: Every other value of a trajectory switch that is not off: refused under hold.
HOLD_REFUSED: Final[frozenset[tuple[str, object]]] = frozenset(
    {
        ("seq_age_discount", True),
        ("flow_ledger", True),
        ("br_mode", "modulate"),
        ("session_enforce", True),
        ("provisional", True),
        ("gate", True),
        ("authority", True),
    }
)
#: The values of each trajectory switch that is a mode, not a bool (``config.BR_MODES``).
TRAJECTORY_MODES: Final[dict[str, tuple[str, ...]]] = {"br_mode": BR_MODES}


def _pairs(pairs: frozenset[tuple[str, object]]) -> list[tuple[str, object]]:
    return sorted(pairs, key=repr)


@pytest.mark.parametrize(("name", "value"), _pairs(HOLD_REFUSED))
def test_hold_refuses_each_trajectory_switch(name: str, value: object) -> None:
    cfg = EngineConfig().replace(learn_flagged="hold", **{name: value})
    with pytest.raises(ValueError, match=rf"learn_flagged='hold'.*\b{name}\b"):
        Engine(cfg)


@pytest.mark.parametrize("name", sorted(n for n, v in HOLD_REFUSED if v is True))
def test_hold_refuses_a_truthy_value_of_a_refused_bool_switch(name: str) -> None:
    """The stages test truthiness, so the refusal does too: the string ``"off"`` is the off value
    of a mode switch only. On a bool switch it turns the stage on, and hold refuses it."""
    cfg = EngineConfig().replace(learn_flagged="hold", **{name: "off"})
    with pytest.raises(ValueError, match=rf"learn_flagged='hold'.*\b{name}\b"):
        Engine(cfg)


def test_hold_runs_with_the_lifted_switches() -> None:
    for name, value in _pairs(HOLD_LIFTED):
        Engine(EngineConfig().replace(learn_flagged="hold", **{name: value}))
    Engine(EngineConfig().replace(learn_flagged="hold", **dict(HOLD_LIFTED)))


@pytest.mark.parametrize(("name", "value"), _pairs(HOLD_REFUSED))
def test_hold_refuses_a_refused_switch_next_to_the_lifted_ones(name: str, value: object) -> None:
    """One refused switch refuses the configuration; the message names it and no lifted one."""
    on = {**dict(HOLD_LIFTED), name: value}  # ``br_mode="modulate"`` replaces ``"score"``
    with pytest.raises(ValueError, match=rf"learn_flagged='hold'.*\b{name}\b") as err:
        Engine(EngineConfig().replace(learn_flagged="hold", **on))
    for lifted in {n for n, _ in HOLD_LIFTED} - {name}:
        assert lifted not in str(err.value)


def test_hold_runs_with_the_vital_detector() -> None:
    """Decision 015: ``vital`` is not a refused item, alone or next to the lifted switches. A
    refused switch next to it still refuses the configuration, and the message does not name
    ``vital``. What the combination scores and learns is in
    ``tests/core/test_engine_hold_trajectory.py``."""
    with_vital = ALL_DETECTORS | {"vital"}
    hold = EngineConfig().replace(learn_flagged="hold")
    Engine(hold, enabled=with_vital)
    Engine(hold.replace(**dict(HOLD_LIFTED)), enabled=with_vital)
    with pytest.raises(ValueError, match=r"learn_flagged='hold'.*\bgate\b") as err:
        Engine(hold.replace(gate=True), enabled=with_vital)
    assert "vital" not in str(err.value)


def test_hold_refusal_names_every_switch_that_is_on() -> None:
    cfg = EngineConfig().replace(learn_flagged="hold", br_mode="modulate", provisional=True)
    with pytest.raises(ValueError) as err:
        Engine(cfg)
    assert "br_mode" in str(err.value) and "provisional" in str(err.value)
    assert "gate" not in str(err.value)


@pytest.mark.parametrize(("name", "value"), _pairs(HOLD_LIFTED | HOLD_REFUSED))
def test_trajectory_switches_still_work_with_hold_off(name: str, value: object) -> None:
    """The refusal is tied to hold mode: with the default ``learn_flagged`` every switch builds."""
    Engine(EngineConfig().replace(**{name: value}))
    Engine(EngineConfig(), enabled=ALL_DETECTORS | {"vital"})


#: Every on/off or mode field of ``EngineConfig`` that is not a trajectory switch (the detector
#: options that predate both features, ``cal_censor`` with its own refusal, and hold mode's own
#: modes). A new bool or mode field must be put here or in the engine's ``_TRAJECTORY_SWITCHES``.
NOT_TRAJECTORY: Final = frozenset(
    {
        "mag_direction_default",
        "mag_resp_signal",
        "mag_score",
        "mag_bool_numeric",
        "priors_mode",
        "vel_sum_signal",
        "vel_count_attempts",
        "vel_count_stat",
        "seq_prereq_graded",
        "cal_censor",
        "learn_flagged",
        "hold_cal",
        "hold_nov_count",
        "hold_cal_est",
    }
)


def test_every_switch_of_the_config_is_trajectory_or_listed_as_not() -> None:
    """A bool or mode switch added later cannot run with hold mode by oversight. Every such field
    of ``EngineConfig``, wherever it is declared and whatever its default, is a trajectory switch
    of the engine (``_TRAJECTORY_SWITCHES``, the bench's "every trajectory switch on":
    ``registry.TRAJ_SWITCHES``) or named in :data:`NOT_TRAJECTORY`. Every value of a trajectory
    switch other than off (``True`` for a bool, every other mode of a mode field) is listed here as
    lifted (:data:`HOLD_LIFTED`, the engine's ``_HOLD_LIFTED``) or refused (:data:`HOLD_REFUSED`),
    never both, and the engine agrees: a lifted pair builds under hold, a refused one raises. So a
    switch or a mode value added later fails here until it is classified. ``vital``, which runs
    with hold (decision 015), is the only detector beyond the v1 four, so a detector added later
    fails here until it is decided too. A switch of another kind (a
    count or a rate where 0 is off) is not seen here: every trajectory switch so far is a bool or
    a mode."""
    import dataclasses

    from agentfw.bench.registry import TRAJ_SWITCHES
    from agentfw.core import engine as engine_mod

    opt_in = engine_mod.KNOWN_DETECTORS - engine_mod.ALL_DETECTORS
    assert opt_in == {engine_mod.VITAL}

    default = EngineConfig()
    switches = {
        f.name
        for f in dataclasses.fields(EngineConfig)
        if isinstance(getattr(default, f.name), bool | str)
    }
    trajectory = set(engine_mod._TRAJECTORY_SWITCHES)
    assert trajectory == set(TRAJ_SWITCHES)
    assert not trajectory & NOT_TRAJECTORY
    assert switches == trajectory | NOT_TRAJECTORY

    on: set[tuple[str, object]] = set()  # every value of a trajectory switch other than off
    for name in trajectory:
        off = getattr(default, name)
        # the engine reads "off" as False or "off": every switch starts there
        assert off in (False, "off"), name
        if isinstance(off, bool):
            on.add((name, True))
        else:  # a mode switch without its modes listed above fails here
            assert "off" in TRAJECTORY_MODES[name], name
            on |= {(name, mode) for mode in TRAJECTORY_MODES[name] if mode != "off"}
    assert set(TRAJECTORY_MODES) <= trajectory
    assert not HOLD_LIFTED & HOLD_REFUSED
    assert on == HOLD_LIFTED | HOLD_REFUSED
    assert HOLD_LIFTED == engine_mod._HOLD_LIFTED

    hold = EngineConfig().replace(learn_flagged="hold")
    for name, value in HOLD_LIFTED:
        Engine(hold.replace(**{name: value}))
    for name, value in HOLD_REFUSED:
        with pytest.raises(ValueError, match="learn_flagged='hold'"):
            Engine(hold.replace(**{name: value}))
