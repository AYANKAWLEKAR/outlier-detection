"""Hold mode (Amendment A2) with the three trajectory switches it runs with
(``docs/decisions/014-hold-with-trajectory.md``): ``br_mode="score"``, ``escalate`` with no judge
and ``sessions`` in shadow, and with the ``vital`` detector
(``docs/decisions/015-vital-loop-run.md``). None of them changes a score, a threshold, a decision
or what is learned, so every test here compares the combined engine with hold alone, or with the
same switches and hold off. The start-up refusals of every other switch are in
``tests/core/test_engine_hold.py``.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

import orjson
import pytest

from agentfw.bench.registry import make_detector
from agentfw.bench.replay import ScoreRow, canonical_hash
from agentfw.core.config import EngineConfig
from agentfw.core.detectors.vital import LOOP
from agentfw.core.engine import ALL_DETECTORS, KNOWN_DETECTORS, VITAL, Engine
from agentfw.core.envelope import (
    ActionEnvelope,
    Decision,
    DetectorResult,
    DetectorScore,
    Outcome,
    RawCall,
    Reason,
    ResponseMeta,
    TrajectoryInfo,
)
from agentfw.core.hints import ToolHint
from agentfw.core.hold import top_hit
from agentfw.core.normalize import SessionTracker, normalize
from agentfw.core.state import key_hold, key_sess
from agentfw.core.trajectory.flags import Flag
from agentfw.core.trajectory.session import SessionRecord, SessionVerdict
from tests.core.test_engine_hold import (
    FLAGGED,
    FROZEN_W0,
    FROZEN_W0_ALLOW_HASH,
    FROZEN_W0_ALLOW_STATS,
    MIN,
    SPIKE,
    STATS,
    _ci,
    _replay,
    _Restarting,
    call,
    records,
    spike,
    warmed,
)
from tests.core.test_engine_hold import HOLD as PRE_FREEZE
from tests.core.test_gate import HINTS, Clock, charge, lookup, refund
from tests.factories import make_raw, run_session

LIFTED: dict[str, object] = {"br_mode": "score", "escalate": True, "sessions": True}
HOLD = EngineConfig().replace(learn_flagged="hold")
HOLD_LIFTED = HOLD.replace(**LIFTED)
#: The pre-freeze hold settings of ``test_engine_hold`` (no warm-up, no share rule: a flagged
#: ``ALLOWED`` call is held at once and an unflagged stream writes no hold record).
PRE_SESSIONS = PRE_FREEZE.replace(sessions=True)
PRE_LIFTED = PRE_FREEZE.replace(**LIFTED)
#: The frozen candidate with the warm-up off (``test_engine_hold.FROZEN_W0``) and the three
#: lifted switches on.
W0_LIFTED = FROZEN_W0.replace(**LIFTED)


def traj(r: DetectorResult) -> TrajectoryInfo:
    assert r.trajectory is not None
    return r.trajectory


def same(a: float | None, b: float | None) -> bool:
    """Equal, with NaN equal to NaN."""
    if a is None or b is None:
        return a is b
    return a == b or (math.isnan(a) and math.isnan(b))


def without_sessions(eng: Engine, tmp_path: Path) -> dict[str, dict[str, Any]]:
    """Every store record but the session records (``sess:`` keys)."""
    return {k: r for k, r in records(eng, tmp_path).items() if r["kind"] != "sess"}


def session(eng: Engine, session_id: str) -> SessionRecord:
    rec = eng.store.get(key_sess(session_id))
    assert isinstance(rec, SessionRecord)
    return rec


def judge(e: ActionEnvelope, reasons: Sequence[Reason]) -> float | None:
    return None  # abstains: even a judge that never changes a decision is refused under hold


# -- the judge ---------------------------------------------------------------------------------


@pytest.mark.parametrize("cfg", [HOLD, HOLD_LIFTED, HOLD.replace(escalate=True)])
def test_hold_refuses_a_judge(cfg: EngineConfig) -> None:
    """Whatever ``escalate`` says, at construction and when assigned later; ``None`` is always
    assignable, and with hold off a judge works as before."""
    with pytest.raises(ValueError, match=r"learn_flagged='hold'.*\bjudge\b"):
        Engine(cfg, judge=judge)
    eng = Engine(cfg)
    assert eng.judge is None
    with pytest.raises(ValueError, match=r"learn_flagged='hold'.*\bjudge\b"):
        eng.judge = judge
    assert eng.judge is None
    eng.judge = None

    off = cfg.replace(learn_flagged="all")
    assert Engine(off, judge=judge).judge is judge
    late = Engine(off)
    late.judge = judge
    assert late.judge is judge
    late.judge = None
    assert late.judge is None


def test_hold_refusal_names_the_judge_and_the_refused_switch_only() -> None:
    with pytest.raises(ValueError) as err:
        Engine(HOLD_LIFTED.replace(gate=True), judge=judge)
    msg = str(err.value)
    assert msg.startswith("learn_flagged='hold'")
    assert "judge" in msg and "gate" in msg
    for lifted in LIFTED:
        assert lifted not in msg


# -- the learned_unscored counter with the session gate open -------------------------------------


def _unscored(eng: Engine) -> None:
    eng.update(SPIKE, Outcome.ALLOWED)


def _mismatched(eng: Engine) -> None:
    other = spike(SPIKE.ts_unix_ms + MIN, "x1")
    assert eng.score(other).decision in FLAGGED
    eng.update(SPIKE, Outcome.ALLOWED)  # the cache holds ``other``'s score: not used


@pytest.mark.parametrize("cfg", [PRE_SESSIONS, PRE_LIFTED], ids=["sessions", "lifted"])
@pytest.mark.parametrize("run", [_unscored, _mismatched])
def test_learned_unscored_counts_with_the_session_gate_open(
    cfg: EngineConfig, run: Any, tmp_path: Path
) -> None:
    """With the session gate open ``update`` evaluates a call it has no score of afresh, for the
    session record. The call is still one that was never offered to the hold table: it is counted
    once and learned exactly as by the twin engine with hold off (same switches, same history)."""
    eng, ref = warmed(cfg), warmed(cfg.replace(learn_flagged="all"))
    assert records(eng, tmp_path) == records(ref, tmp_path)  # like with like
    assert eng.score(SPIKE).decision in FLAGGED  # the call would be held if it had its score
    eng._cache = None
    run(eng)
    run(ref)
    after = records(eng, tmp_path)
    assert after == records(ref, tmp_path)
    assert key_hold("a1") not in after and key_sess("x1") in after
    assert eng.hold_stats() == {**STATS, "learned_unscored": 1}
    assert ref.hold_stats() == STATS


def test_a_call_with_its_own_score_is_held_not_counted_with_the_session_gate_open() -> None:
    eng = warmed(PRE_LIFTED)
    assert eng.score(SPIKE).decision in FLAGGED
    eng.update(SPIKE, Outcome.ALLOWED)
    assert eng.hold_stats() == {**STATS, "held": 1}


# -- isolation: hold with the lifted switches scores and learns as hold alone --------------------


def test_hold_with_lifted_switches_scores_and_learns_as_hold_alone_on_ci_dataset(
    tmp_path: Path,
) -> None:
    """The CI dataset under spec §5.2 allow-all, the frozen candidate with the warm-up off: with
    the three lifted switches on, every row has the score, the threshold and the decision of hold
    alone, the hold counters and every store record but the session records are the same, and
    the pins of ``test_frozen_hold_pins_its_scores_under_spec_allow_all_on_ci_dataset`` hold."""
    alone, both = make_detector("engine", cfg=FROZEN_W0), make_detector("engine", cfg=W0_LIFTED)
    rows_alone, rows_both = _replay(alone, "allow"), _replay(both, "allow")
    assert isinstance(alone, Engine) and isinstance(both, Engine)
    for a, b in zip(rows_alone, rows_both, strict=True):
        assert a.envelope_id == b.envelope_id
        assert same(a.fused_score, b.fused_score), a.envelope_id
        assert same(a.threshold, b.threshold), a.envelope_id
        assert a.decision == b.decision, a.envelope_id
        assert a.per_detector_json == b.per_detector_json, a.envelope_id
        assert same(b.threshold_eff, b.threshold), a.envelope_id  # no modulation
    assert both.hold_stats() == alone.hold_stats() == FROZEN_W0_ALLOW_STATS
    assert canonical_hash(rows_both) == canonical_hash(rows_alone) == FROZEN_W0_ALLOW_HASH
    assert without_sessions(both, tmp_path) == records(alone, tmp_path)
    # non-vacuous: calls were held, sessions were recorded, and rows carry a density above 0, an
    # escalation (the dataset has irreversible flagged calls) and a verdict other than ok
    assert both.hold_stats()["held"] > 0
    assert sum(r["kind"] == "sess" for r in records(both, tmp_path).values()) > 0
    assert not [r for r in records(alone, tmp_path).values() if r["kind"] == "sess"]
    assert all(r.density is not None for r in rows_both)
    assert any(r.density for r in rows_both)
    assert any(r.escalated for r in rows_both) and not any(r.escalated for r in rows_alone)
    assert any(r.session_verdict == SessionVerdict.WARN.value for r in rows_both)


@cache
def _toy_raws() -> tuple[tuple[RawCall, ...], tuple[RawCall, ...]]:
    """The gate tests' refund world (``tests/core/test_gate.py``: the refund tool is annotated
    destructive, so every refund is irreversible). 40 warm-up sessions (look a charge up, refund
    it), then one session, ``big``: a lookup, an absurd refund, a typical one, three absurd
    ones, a lookup and a typical refund."""
    clock = Clock()
    warm: list[RawCall] = []
    for i in range(40):
        sid, ch = f"w{i:03d}", charge(i)
        warm += [
            lookup(clock, sid, 0, ch, task_ids=(ch,)),
            refund(clock, sid, 1, ch, 20.0 + (i % 7) * 3.5),
        ]
    ch = charge(777)
    amounts = (9e6, 27.0, 8e6, 9e6, 9.5e6)
    big = [lookup(clock, "big", 0, ch, task_ids=(ch,))]
    big += [refund(clock, "big", 1 + k, ch, amount) for k, amount in enumerate(amounts)]
    big += [lookup(clock, "big", 6, charge(778)), refund(clock, "big", 7, ch, 30.0)]
    return tuple(warm), tuple(big)


def _toy(cfg: EngineConfig) -> tuple[Engine, list[DetectorResult]]:
    """The toy stream on a new engine: the warm-up ``APPROVED`` (learned as with hold off), then
    session ``big`` ``ALLOWED``; the results of ``big``."""
    warm, big = _toy_raws()
    eng, tracker = Engine(cfg, hints=HINTS), SessionTracker()
    run_session(eng, warm, tracker, Outcome.APPROVED)
    return eng, run_session(eng, big, tracker)


def test_hold_with_lifted_switches_is_hold_alone_on_a_toy_stream(tmp_path: Path) -> None:
    """One session with irreversible calls that are flagged, escalated and held, and that halts in
    shadow: scores, thresholds, decisions, hold counters and every record but the session
    records are those of hold alone."""
    alone, res_alone = _toy(FROZEN_W0)
    both, res_both = _toy(W0_LIFTED)
    for a, b in zip(res_alone, res_both, strict=True):
        assert same(a.fused_score, b.fused_score)
        assert (a.threshold, a.decision) == (b.threshold, b.decision)
        assert a.per_detector == b.per_detector and a.field_types == b.field_types
    assert both.hold_stats() == alone.hold_stats()
    assert without_sessions(both, tmp_path) == records(alone, tmp_path)
    # non-vacuous: the four absurd refunds are flagged, escalated (irreversible) and held ...
    absurd = [res_both[i] for i in (1, 3, 4, 5)]
    assert all(r.decision in FLAGGED and traj(r).escalated for r in absurd)
    assert all(traj(r).irreversible and traj(r).blast_radius is not None for r in absurd)
    assert not any(traj(r).escalated for r in res_alone)
    assert both.hold_stats()["held"] == 4
    # ... inside one session, whose record counts them like every other call ...
    rec = session(both, "big")
    assert rec.n_calls == 8
    assert rec.window == [
        (i, sorted(f.value for f in traj(res_both[i]).flags)) for i in range(2, 8)
    ]
    assert sum("BLOCK" in names for _, names in rec.window) == 3
    # ... and which they halt, in shadow: the calls after the halt are decided by the band
    assert [traj(r).session_verdict for r in res_both[5:]] == [SessionVerdict.HALT] * 3
    assert rec.halted
    assert [r.decision for r in res_both[6:]] == [Decision.ALLOW] * 2


SUBSETS = [
    dict(c) for n in range(1, len(LIFTED) + 1) for c in itertools.combinations(LIFTED.items(), n)
]


@pytest.mark.parametrize("on", SUBSETS, ids=["+".join(sorted(s)) for s in SUBSETS])
def test_hold_with_any_subset_of_the_lifted_switches_is_hold_alone_on_a_toy_stream(
    on: dict[str, Any], tmp_path: Path
) -> None:
    """Each switch alone and every pair take engine paths of their own (no session book; a blast
    radius without an escalation): scores, thresholds, decisions, hold counters and every record
    but the session records are those of hold alone for each of them."""
    alone, res_alone = _toy(FROZEN_W0)
    both, res_both = _toy(FROZEN_W0.replace(**on))
    for a, b in zip(res_alone, res_both, strict=True):
        assert same(a.fused_score, b.fused_score)
        assert (a.threshold, a.decision) == (b.threshold, b.decision)
        assert a.per_detector == b.per_detector and a.field_types == b.field_types
    assert both.hold_stats() == alone.hold_stats() and both.hold_stats()["held"] == 4
    assert without_sessions(both, tmp_path) == records(alone, tmp_path)
    # non-vacuous, per switch that is on
    absurd = [res_both[i] for i in (1, 3, 4, 5)]
    assert all(traj(r).blast_radius is not None for r in absurd) is ("br_mode" in on)
    assert all(traj(r).irreversible for r in absurd)  # each of the three derives it
    assert all(traj(r).escalated for r in absurd) is bool(on.get("escalate"))
    sessions = sum(isinstance(r, SessionRecord) for _, r in both.store.items())
    assert (sessions > 0) is bool(on.get("sessions"))
    assert (traj(res_both[-1]).density is not None) is bool(on.get("sessions"))


def _scored_on_arrival(eng: Engine, raws: Sequence[RawCall], outcome: Outcome) -> list[Any]:
    """Run ``raws`` in replay order; per call, what ``score`` returned next to what the
    calibrator says of the same fused score at that moment (before the call's ``update``)."""
    tracker = SessionTracker()
    out = []
    for raw in sorted(raws, key=lambda r: (r.ts_unix_ms, r.session_id, r.seq_no)):
        e = normalize(raw, tracker)
        res = eng.score(e)
        band = eng.calibrator.decide(e.agent_id, res.fused_score)
        out.append((res, band, eng.calibrator.threshold(e.agent_id)))
        eng.update(e, outcome)
        tracker.observe(e)
    return out


@pytest.mark.parametrize("world", ["ci", "toy"])
def test_hold_decision_is_the_band_of_the_agents_threshold_with_lifted_switches(world: str) -> None:
    """Hold decides which calls are flagged from the §6.8 band on the agent's own θ. With the
    three lifted switches on, every call's decision is still ``Calibrator.decide`` of its fused
    score, and the threshold the decision used is the agent's."""
    if world == "ci":
        scored = _scored_on_arrival(Engine(W0_LIFTED), _ci()[0], Outcome.ALLOWED)
    else:
        warm, big = _toy_raws()
        eng = Engine(W0_LIFTED, hints=HINTS)
        scored = _scored_on_arrival(eng, warm, Outcome.APPROVED)
        scored += _scored_on_arrival(eng, big, Outcome.ALLOWED)
    for res, band, theta in scored:
        assert res.decision is band
        assert traj(res).threshold_eff == res.threshold == theta
    results = [res for res, _, _ in scored]
    # non-vacuous: flagged calls (both bands on the CI dataset), escalated calls, a blast radius
    # on every call, sessions with a verdict other than ok
    decisions = {r.decision for r in results}
    assert Decision.BLOCK in decisions
    assert world != "ci" or Decision.REQUIRE_APPROVAL in decisions
    assert any(traj(r).escalated for r in results)
    assert all(traj(r).blast_radius is not None for r in results)
    assert any(traj(r).session_verdict is not SessionVerdict.OK for r in results)


@pytest.mark.parametrize("cfg", [PRE_FREEZE, FROZEN_W0], ids=["pre-freeze", "frozen-warm0"])
def test_review_protocol_bit_identical_under_hold_with_lifted_switches(cfg: EngineConfig) -> None:
    """As ``test_review_protocol_bit_identical_under_hold``, with the three lifted switches on
    both sides. Protocol:
    oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic).
    No call is ALLOWED and flagged at once, so hold changes no score and holds nothing. The hash
    is also the one with every switch off: the lifted switches move no score either."""
    rows_all = _replay(make_detector("engine", cfg=EngineConfig().replace(**LIFTED)), "review")
    det = make_detector("engine", cfg=cfg.replace(**LIFTED))
    rows_hold = _replay(det, "review")
    assert canonical_hash(rows_hold) == canonical_hash(rows_all)
    assert canonical_hash(rows_all) == canonical_hash(_replay(make_detector("engine"), "review"))
    assert isinstance(det, Engine)
    assert det.hold_stats() == STATS
    assert any(r.escalated for r in rows_hold) and any(r.density for r in rows_hold)


# -- a held call in its session record ---------------------------------------------------------


def test_held_call_is_recorded_in_its_session_window(tmp_path: Path) -> None:
    """A held call is a step of its session like every executed call: it enters the flag window
    with the flags its own ``score`` reported and counts in ``n_calls`` and in the fused mass,
    while no detector baseline moves (``vel_count_attempts`` off: with it a held call also counts
    in velocity's refused window, as with every switch off)."""
    eng = warmed(PRE_SESSIONS.replace(vel_count_attempts=False))
    typical = call(36.6, SPIKE.ts_unix_ms - MIN, "x1")
    first = eng.score(typical)
    assert first.decision is Decision.ALLOW
    eng.update(typical, Outcome.ALLOWED)
    before = records(eng, tmp_path)
    res = eng.score(SPIKE)
    assert res.decision in FLAGGED and Flag.BLOCK in traj(res).flags
    eng.update(SPIKE, Outcome.ALLOWED)
    assert eng.hold_stats() == {**STATS, "held": 1}
    rec = session(eng, "x1")
    assert rec.window == [
        (typical.seq_no, sorted(f.value for f in traj(first).flags)),
        (SPIKE.seq_no, sorted(f.value for f in traj(res).flags)),
    ]
    assert rec.n_calls == 2 and rec.last_ts == SPIKE.ts_unix_ms
    assert rec.fused_mass == first.fused_score + res.fused_score == traj(res).session_mass
    assert traj(res).session_verdict is SessionVerdict.OK and rec.verdict == SessionVerdict.OK.value
    after = records(eng, tmp_path)
    moved = {k for k in after.keys() | before.keys() if after.get(k) != before.get(k)}
    assert moved == {key_sess("x1"), key_hold("a1")}  # no baseline, prior, type or calibrator
    # the next call of the session sees the held call in its density
    nxt = eng.score(call(36.6, SPIKE.ts_unix_ms + MIN, "x1"))
    assert traj(nxt).density == pytest.approx(1 / eng.cfg.session_window)


# -- purity and snapshots ----------------------------------------------------------------------


def test_score_is_pure_under_hold_with_lifted_switches(tmp_path: Path) -> None:
    """``score`` moves no store record: neither on a flagged, escalated call that would be held
    nor in a session that already holds held calls."""
    eng, _ = _toy(W0_LIFTED)
    assert eng.hold_stats()["held"] == 4 and session(eng, "big").halted
    again = normalize(_toy_raws()[1][1], SessionTracker())  # the first absurd refund
    before, stats = records(eng, tmp_path), eng.hold_stats()
    results = [dataclasses.replace(eng.score(again), latency_us=0.0) for _ in range(3)]
    assert results[0].decision in FLAGGED and traj(results[0]).escalated
    assert repr(results[0]) == repr(results[1]) == repr(results[2])
    assert records(eng, tmp_path) == before and eng.hold_stats() == stats


def _columns(rows: Sequence[ScoreRow]) -> list[tuple[object, ...]]:
    return [
        (
            r.envelope_id,
            None if math.isnan(r.fused_score) else r.fused_score,
            r.threshold,
            r.decision,
            r.flags,
            r.density,
            r.escalated,
            r.session_verdict,
        )
        for r in rows
    ]


def test_snapshot_restore_mid_run_matches_uninterrupted_with_lifted_switches(
    tmp_path: Path,
) -> None:
    """A store that holds hold records and session records, dumped and loaded into a new engine
    mid-run: scoring continues as if uninterrupted (scores, decisions, flags, densities and
    session verdicts), and a second dump of the loaded store is byte-identical."""
    whole = Engine(W0_LIFTED)
    rows = _replay(whole, "allow")
    assert whole.hold_stats()["held"] > 0
    mid = tmp_path / "mid.jsonl"
    det = _Restarting(W0_LIFTED, len(rows) // 2, mid)
    rows_restored = _replay(det, "allow")
    assert det.restarted
    kinds = {r["kind"] for r in records(det.eng, tmp_path).values()}
    assert {"hold", "sess"} <= kinds
    assert '"kind":"hold"' in mid.read_text() and '"kind":"sess"' in mid.read_text()
    assert _columns(rows_restored) == _columns(rows)
    assert records(det.eng, tmp_path) == records(whole, tmp_path)
    back = Engine(W0_LIFTED)
    back.store.load(mid)
    again = tmp_path / "again.jsonl"
    back.store.dump(again)
    assert again.read_bytes() == mid.read_bytes()


def test_session_stats_reports_halted_records_and_zeroes_with_the_gate_shut() -> None:
    """``Engine.session_stats`` (T-51, decision 014 item 11): the halted records stored and
    evicted, for reports; zeros while no feature opens the session gate, whatever the store
    holds."""
    halted = SessionRecord(last_ts=1, n_calls=1, verdict=SessionVerdict.HALT.value, halted=True)
    shut = Engine(EngineConfig())
    shut.store.put(key_sess("s:halted"), halted)  # e.g. loaded from a run with sessions on
    assert shut.session_stats() == {"halted_stored": 0, "halted_evicted": 0}
    cfg = EngineConfig().replace(learn_flagged="hold", sessions=True, sess_sweep_every=1)
    eng = Engine(cfg)
    assert eng.session_stats() == {"halted_stored": 0, "halted_evicted": 0}
    eng.store.put(key_sess("s:halted"), halted)
    assert eng.session_stats() == {"halted_stored": 1, "halted_evicted": 0}
    # one call of another session, dated past the halted record's limit, sweeps it out
    late = make_raw(session_id="s:late", ts_unix_ms=1 + cfg.sess_halted_idle_ms + 1)
    e = normalize(late, SessionTracker())
    eng.score(e)
    eng.update(e, Outcome.ALLOWED)
    assert eng.session_stats() == {"halted_stored": 0, "halted_evicted": 1}
    eng.reset()
    assert eng.session_stats() == {"halted_stored": 0, "halted_evicted": 0}


# --- The vital detector under hold (docs/decisions/015-vital-loop-run.md) ------------------------
# ``vital`` is never fused and keeps no state, and ``hold.top_hit`` reads the four fused detectors
# only. So hold with ``vital`` scores, decides and learns as hold without it: the vital scores are
# added to ``per_detector`` and, with ``sessions`` on, to the shadow session flags.


def _no_vital(per: Sequence[DetectorScore]) -> list[DetectorScore]:
    return [s for s in per if s.detector != VITAL]


def _vital_of(r: DetectorResult, field: str) -> float:
    (s,) = [s for s in r.per_detector if s.detector == VITAL and s.field == field]
    return s.score


@cache
def _loop_raws() -> tuple[tuple[RawCall, ...], tuple[RawCall, ...]]:
    """The warm-up of :func:`_toy_raws`, then one session, ``loop``: a lookup and the same refund
    four times. The refund is a little above what the agent learned (flagged for approval, top
    fused hit 0.527 on a warmed engine), so the third and fourth, a full loop (1.0), carry a
    vital score above every fused detector's."""
    clock = Clock()
    warm: list[RawCall] = []
    for i in range(40):
        sid, ch = f"w{i:03d}", charge(i)
        warm += [
            lookup(clock, sid, 0, ch, task_ids=(ch,)),
            refund(clock, sid, 1, ch, 20.0 + (i % 7) * 3.5),
        ]
    ch = charge(777)
    loop = [lookup(clock, "loop", 0, ch, task_ids=(ch,))]
    loop += [refund(clock, "loop", 1 + k, ch, 60.0) for k in range(4)]
    return tuple(warm), tuple(loop)


def _loop(cfg: EngineConfig, enabled: frozenset[str]) -> tuple[Engine, list[DetectorResult]]:
    warm, loop = _loop_raws()
    eng, tracker = Engine(cfg, hints=HINTS, enabled=enabled), SessionTracker()
    run_session(eng, warm, tracker, Outcome.APPROVED)
    return eng, run_session(eng, loop, tracker)


VITAL_ON = [{}, *SUBSETS]


@pytest.mark.parametrize("on", VITAL_ON, ids=["+".join(sorted(s)) or "alone" for s in VITAL_ON])
def test_hold_with_vital_is_hold_alone_when_a_vital_score_tops_a_held_call(
    on: dict[str, Any], tmp_path: Path
) -> None:
    """A held call whose loop score is above each of its fused scores: its pattern key, the hold
    counters and every record but the session records are those of hold alone, with ``vital``
    alone and next to every subset of the lifted switches."""
    alone, res_alone = _loop(FROZEN_W0, ALL_DETECTORS)
    both, res_both = _loop(FROZEN_W0.replace(**on), KNOWN_DETECTORS)
    for a, b in zip(res_alone, res_both, strict=True):
        assert same(a.fused_score, b.fused_score)
        assert (a.threshold, a.decision) == (b.threshold, b.decision)
        assert list(a.per_detector) == _no_vital(b.per_detector)
        assert a.field_types == b.field_types
    assert both.hold_stats() == alone.hold_stats() and both.hold_stats()["held"] == 4
    assert without_sessions(both, tmp_path) == records(alone, tmp_path)
    assert {k for k in records(both, tmp_path) if k.startswith("hold:")} == {
        k for k in records(alone, tmp_path) if k.startswith("hold:")
    }
    # non-vacuous: the four refunds are flagged and held, the last two are a full loop, and that
    # score is above the top fused hit, which is what the pattern key is built from
    refunds = res_both[1:]
    assert all(r.decision is Decision.REQUIRE_APPROVAL for r in refunds)
    assert [_vital_of(r, LOOP) for r in refunds] == [0.0, 0.7, 1.0, 1.0]
    for r in refunds[2:]:
        top = top_hit(r.per_detector)
        assert top is not None and top.detector == "magnitude" and top.score < 1.0
        assert max(s.score for s in r.per_detector) == 1.0
    if on.get("sessions"):  # the loop reaches the shadow session flags; the tool is not polling
        assert [Flag.LOOP in traj(r).flags for r in refunds] == [False, False, True, True]


def test_hold_with_vital_scores_and_learns_as_hold_alone_on_ci_dataset(tmp_path: Path) -> None:
    """The CI dataset under spec §5.2 allow-all, the frozen candidate with the warm-up off: with
    ``vital`` on, alone and with the three lifted switches, every row has the score, threshold
    and decision of hold alone, and the hold counters, the score hash and every record but the
    session records are the same."""
    alone = make_detector("engine", cfg=FROZEN_W0)
    rows_alone = _replay(alone, "allow")
    assert isinstance(alone, Engine)
    for cfg in (FROZEN_W0, W0_LIFTED):
        both = make_detector("engine-vital", cfg=cfg)
        rows_both = _replay(both, "allow")
        assert isinstance(both, Engine) and VITAL in both.enabled
        for a, b in zip(rows_alone, rows_both, strict=True):
            assert a.envelope_id == b.envelope_id
            assert same(a.fused_score, b.fused_score), a.envelope_id
            assert same(a.threshold, b.threshold), a.envelope_id
            assert a.decision == b.decision, a.envelope_id
        assert both.hold_stats() == alone.hold_stats() == FROZEN_W0_ALLOW_STATS
        assert canonical_hash(rows_both) == canonical_hash(rows_alone) == FROZEN_W0_ALLOW_HASH
        assert without_sessions(both, tmp_path) == records(alone, tmp_path)
        # non-vacuous: vital scored above 0 on some row
        assert any('"detector":"vital"' in r.per_detector_json for r in rows_both)
        assert any(
            d["detector"] == VITAL and d["score"] > 0
            for r in rows_both
            for d in orjson.loads(r.per_detector_json)
        )


# --- Tool kinds that are learned, not declared (decision 014, item 18; spec A2.4) ---------------


def _kind_stream() -> list[tuple[RawCall, Outcome]]:
    """A read tool, ``stripe.list_refunds``, whose warm-up responses carry no item count. Its
    list-shaped responses arrive only on three anomalous calls that end their session. Then the
    probe: a typical call of the tool on a charge its session has not seen."""
    look, lst = "stripe.retrieve_charge", "stripe.list_refunds"
    out: list[tuple[RawCall, Outcome]] = []
    ts = 20_000 * 86_400_000

    def add(
        sid: str, seq: int, tool: str, args: dict[str, Any], rm: ResponseMeta, o: Outcome
    ) -> None:
        nonlocal ts
        ts += 600_000
        raw = make_raw(
            session_id=sid, seq_no=seq, ts_unix_ms=ts, tool_id=tool, args=args, response_meta=rm
        )
        out.append((raw, o))

    for i in range(40):
        ch = f"ch_{i:06d}abcd"
        add(f"w{i:03d}", 0, look, {"charge_id": ch}, ResponseMeta(ids=(ch,)), Outcome.APPROVED)
        add(f"w{i:03d}", 1, lst, {"charge_id": ch, "limit": 10}, ResponseMeta(), Outcome.APPROVED)
    for i in range(3):
        ch = f"ch_{500 + i:06d}abcd"
        add(f"x{i}", 0, look, {"charge_id": ch}, ResponseMeta(ids=(ch,)), Outcome.ALLOWED)
        big = {"charge_id": ch, "limit": 10**7}
        add(f"x{i}", 1, lst, big, ResponseMeta(item_count=5), Outcome.ALLOWED)
    seen = "ch_700000abcd"
    add("probe", 0, look, {"charge_id": seen}, ResponseMeta(ids=(seen,)), Outcome.ALLOWED)
    unseen = {"charge_id": "ch_700001abcd", "limit": 10}
    add("probe", 1, lst, unseen, ResponseMeta(item_count=5), Outcome.ALLOWED)
    return out


def _kind_probe(cfg: EngineConfig, hints: dict[str, ToolHint]) -> tuple[Engine, DetectorResult]:
    eng, tracker = Engine(cfg, hints=hints), SessionTracker()
    res = None
    for raw, outcome in _kind_stream():
        e = normalize(raw, tracker)
        res = eng.score(e)
        eng.update(e, outcome)
        tracker.observe(e)
    assert res is not None
    return eng, res


def test_a_learned_tool_kind_that_held_calls_starve_adds_session_flags_declared_kinds_do_not() -> (
    None
):
    """A recorded limit, not a guarantee (decision 014, item 18; spec A2.4). The tool's kind is
    learned from two records, and a held call that ends its session never teaches the response
    item count that marks a read. So under hold the read tool still looks like a write, its next
    call on an unseen identifier scores as an identifier-flow violation, and with ``sessions`` on
    that call enters its session window with severe flags. With the kinds declared, or with hold
    off on the same stream, the call is quiet. The fused score and the decision are hold alone's:
    the switches add the session flags, nothing else."""
    hold = EngineConfig().replace(learn_flagged="hold", hold_warm_n=0)
    lifted = hold.replace(**LIFTED)
    declared = {t: ToolHint(kind="read") for t in ("stripe.retrieve_charge", "stripe.list_refunds")}
    eng, starved = _kind_probe(lifted, {})
    _, alone = _kind_probe(hold, {})
    _, with_kinds = _kind_probe(lifted, declared)
    _, learn_all = _kind_probe(lifted.replace(learn_flagged="all"), {})
    assert eng.hold_stats()["held"] > 0
    assert same(starved.fused_score, alone.fused_score) and starved.decision == alone.decision
    assert starved.decision is Decision.BLOCK
    assert {Flag.BLOCK, Flag.ID_FLOW_VIOLATION} <= traj(starved).flags
    assert (traj(starved).density or 0.0) > 0.0
    for quiet in (with_kinds, learn_all):
        assert quiet.decision is Decision.ALLOW
        assert not traj(quiet).flags & {Flag.BLOCK, Flag.ID_FLOW_VIOLATION}
        assert traj(quiet).density == 0.0
