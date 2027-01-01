"""``rule_block``: a clear break of the read or the lookup rule turns an approval into a block
(``docs/superpowers/specs/2026-12-26-rule-block-design.md``)."""

from __future__ import annotations

import copy
import dataclasses
import math
import random
from collections import Counter
from typing import Any, Final

import pytest

from agentfw.bench.replay import OutcomeMode, SplitSpec, replay
from agentfw.core.config import EngineConfig, profile_config
from agentfw.core.engine import Engine
from agentfw.core.envelope import (
    ActionEnvelope,
    Decision,
    DetectorScore,
    Outcome,
    RawCall,
    Reason,
    ResponseMeta,
    TrajectoryInfo,
)
from agentfw.core.hints import ToolAnnotations, ToolHint
from agentfw.core.render import render_reason
from agentfw.core.trajectory.decide import decide
from agentfw.core.trajectory.flags import Flag
from agentfw.core.trajectory.rule_block import broken_rule, rule_reason
from tests.core.test_sequence_read import PR, READ, WRITE, Args, Session, target
from tests.factories import make_raw

HOLD: Final = EngineConfig(learn_flagged="hold", seq_read_index=True)
ON: Final = HOLD.replace(rule_block=True)
HINTS: Final = {READ: ToolHint(kind="read"), WRITE: ToolHint(kind="write")}
DESTRUCTIVE: Final = HINTS | {
    WRITE: ToolHint(kind="write", annotations=ToolAnnotations(destructive=True))
}
FLAGGED: Final = (Decision.BLOCK, Decision.REQUIRE_APPROVAL)
QUIET: Final[dict[str, object]] = {
    "fired": "trans",
    "prereq_missing": None,
    "missing_id_path": None,
    "r_flow": 0.0,
    "n": 0,
    "unread_path": None,
}


def seq(score: float = 0.95, **evidence: object) -> DetectorScore:
    return DetectorScore("sequence", None, score, QUIET | evidence)


def charge(i: int) -> str:
    return f"ch_3Nq{i:05d}aBcDeFgH{i:05d}"


# -- the rule itself -------------------------------------------------------------------------------


def test_each_rule_is_seen_whatever_is_on_top() -> None:
    top = DetectorScore("velocity", None, 0.99, {})
    for fired in ("trans", "prereq", "flow", "read"):
        read = seq(fired=fired, unread_path="path")
        lookup = seq(fired=fired, missing_id_path="charge", r_flow=0.95, n=40)
        assert broken_rule((top, read), ON) == "read"
        assert broken_rule((lookup, top), ON) == "lookup"
    both = seq(unread_path="path", missing_id_path="charge", r_flow=0.95)
    assert broken_rule((both,), ON) == "read"


def test_what_is_not_a_clear_break() -> None:
    assert broken_rule((), ON) is None
    assert broken_rule((seq(),), ON) is None
    # the required-step rule alone never blocks
    assert broken_rule((seq(fired="prereq", prereq_missing="crm.get"),), ON) is None
    assert broken_rule((seq(missing_id_path="charge", r_flow=0.8999),), ON) is None
    assert broken_rule((seq(missing_id_path="charge", r_flow=0.90),), ON) == "lookup"
    # another detector's evidence is not the rule's
    assert broken_rule((DetectorScore("vital", None, 1.0, {"unread_path": "p"}),), ON) is None


def test_a_missing_read_in_a_partly_known_session_is_not_a_clear_break() -> None:
    """Past the bounds of the read index, or after a restart from an older dump, a value that was
    read can look unread: a person is asked, and nothing blocks on that evidence alone."""
    unread = seq(unread_path="path", index_truncated=True)
    missing = seq(missing_id_path="charge", r_flow=0.95, index_truncated=True)
    assert broken_rule((unread,), ON) is None
    # every id of the session is known, whatever the index lost ...
    assert broken_rule((missing,), ON) == "lookup"
    # ... but which calls named it is not, and ``strict_rules`` asks for that
    assert broken_rule((missing,), ON.replace(strict_rules=True)) is None


# -- the decision ----------------------------------------------------------------------------------


def info(theta: float) -> TrajectoryInfo:
    return TrajectoryInfo("history_only", None, False, theta)


def test_only_an_approval_becomes_a_block() -> None:
    d, traj = decide(0.95, info(0.98), ON, rule="read")
    assert (d, traj.rule_block) == (Decision.BLOCK, "read")
    d, traj = decide(0.95, info(0.98), ON, rule=None)
    assert (d, traj.rule_block) == (Decision.REQUIRE_APPROVAL, None)
    d, traj = decide(0.99, info(0.98), ON, rule="read")  # a block already: not this stage's
    assert (d, traj.rule_block) == (Decision.BLOCK, None)
    for fused in (0.5, math.nan):  # allowed stays allowed
        d, traj = decide(fused, info(0.98), ON, rule="lookup")
        assert (d, traj.rule_block) == (Decision.ALLOW, None)


def test_a_narrow_band_never_turns_an_allow_into_a_block() -> None:
    d, traj = decide(0.90, info(1.0), ON.replace(cal_delta=0.05), rule="read")
    assert (d, traj.rule_block) == (Decision.ALLOW, None)


# -- start-up --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "over",
    [
        {"learn_flagged": "all"},
        {"gate_flow_rate": 0.0},
        {"gate_flow_rate": 1.01},
        {"gate_flow_rate": math.nan},
        {"gate": True},
        {"provisional": True},
        {"authority": True},
        {"session_enforce": True},
        {"br_mode": "modulate"},
        {"cal_censor": "winsorize"},
    ],
)
def test_refused_at_start_up(over: dict[str, Any]) -> None:
    Engine(ON)
    (name,) = over
    with pytest.raises(ValueError, match=name):
        Engine(ON.replace(**over))


def test_a_judge_is_refused_and_a_bad_rate_is_ignored_when_off() -> None:
    with pytest.raises(ValueError, match="judge"):
        Engine(ON, judge=lambda e, reasons: 0.0)
    Engine(EngineConfig(gate_flow_rate=0.0))


# -- the reason ------------------------------------------------------------------------------------


def test_the_reason_names_what_was_broken() -> None:
    s = seq(fired="prereq", prereq_missing="crm.get", unread_path="path", missing_id_path="charge")
    read, lookup = rule_reason((s,), "read"), rule_reason((s,), "lookup")
    assert (read.unread_path, read.missing_id_path) == ("path", None)
    assert (lookup.unread_path, lookup.missing_id_path) == (None, "charge")
    i = dataclasses.replace(info(0.98), maturity="mature")
    say = (
        'blocked (mature); no completed look-up of "{}" is on record in this session (history_only)'
    )
    assert render_reason(read, i, decision=Decision.BLOCK) == say.format("path")
    assert render_reason(lookup, i, decision=Decision.BLOCK) == say.format("charge")


def test_new_fields_stay_out_of_repr() -> None:
    r = Reason("sequence", None, None, None, None, None, None)
    assert "missing_id_path" not in repr(r) and r.missing_id_path is None
    assert "rule_block" not in repr(info(0.9)) and info(0.9).rule_block is None


# -- through the engine ----------------------------------------------------------------------------


def warm(*cfgs: EngineConfig, ids: bool, n: int = 100, broken: int = 3) -> list[Engine]:
    """Engines fed the same ``n`` approved writes; all but the last ``broken`` read their target."""
    engines = [Engine(cfg, hints=HINTS) for cfg in cfgs]
    for i in range(n):
        s = Session()
        arg: Args = {"charge": charge(i)} if ids else target(i)
        other: Args = {"charge": charge(i + 5000)} if ids else target(i + 1)
        for tool, a in ((READ, other if i >= n - broken else arg), (WRITE, arg)):
            e = s.env(tool, a)
            for eng in engines:
                eng.score(e)
                eng.update(e, Outcome.APPROVED)
            s.tr.observe(e)
    return engines


def unread_write(*, ids: bool) -> ActionEnvelope:
    s = Session()
    read: Args = {"charge": charge(9001)} if ids else target(20)
    s.observe(READ, read)
    return s.env(WRITE, {"charge": charge(9002)} if ids else target(30))


def at(eng: Engine, theta: float, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(eng.calibrator, "threshold", lambda agent: theta)


@pytest.mark.parametrize(
    ("ids", "index", "rule"), [(False, True, "read"), (True, False, "lookup"), (True, True, "read")]
)
def test_a_break_under_the_threshold_blocks(
    ids: bool, index: bool, rule: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = HOLD.replace(seq_read_index=index)
    engines = warm(base, base.replace(rule_block=True), ids=ids)
    e = unread_write(ids=ids)
    for eng in engines:
        at(eng, 0.999, monkeypatch)
    off, res = (eng.score(e) for eng in engines)
    assert off.decision is Decision.REQUIRE_APPROVAL and res.decision is Decision.BLOCK
    assert (res.fused_score, res.threshold) == (off.fused_score, off.threshold)
    assert res.per_detector == off.per_detector
    assert off.trajectory is not None and res.trajectory is not None
    assert (off.trajectory.rule_block, res.trajectory.rule_block) == (None, rule)
    assert res.trajectory.flags == off.trajectory.flags | {Flag.BLOCK}
    first = res.reasons[0]
    path = "charge" if ids else PR
    named = first.unread_path if rule == "read" else first.missing_id_path
    assert first.detector == "sequence" and named == path
    assert first.maturity == res.trajectory.maturity and first.regime == res.trajectory.regime
    assert sum(r.detector == "sequence" for r in res.reasons) == 1
    assert {r.detector for r in res.reasons} == {r.detector for r in off.reasons}


@pytest.mark.parametrize("ids", [False, True])
@pytest.mark.parametrize("velocity", [0.93, None])
def test_the_rule_comes_first_when_another_detector_is_on_top_or_ties(
    ids: bool, velocity: float | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Needs ``fusion_bonus=0``: with the default bonus a second high score lifts the call to 1.0,
    which the threshold already blocks."""
    base = HOLD.replace(seq_read_index=not ids, fusion_bonus=0.0)
    engines = warm(base, base.replace(rule_block=True), ids=ids, broken=9)
    e = unread_write(ids=ids)
    for eng in engines:
        at(eng, 0.999, monkeypatch)
    (rate,) = [s.score for s in engines[0].score(e).per_detector if s.detector == "sequence"]
    assert 0.90 <= rate < 0.93
    top = DetectorScore("velocity", None, rate if velocity is None else velocity, {})
    for eng in engines:
        monkeypatch.setattr(eng._velocity, "score", lambda *a: [top])
    off, on = (eng.score(e) for eng in engines)
    assert off.decision is Decision.REQUIRE_APPROVAL and on.decision is Decision.BLOCK
    if velocity is not None:
        assert [r.detector for r in off.reasons] == ["velocity", "sequence"]
    assert [r.detector for r in on.reasons] == ["sequence", "velocity"]
    assert on.trajectory is not None
    text = render_reason(on.reasons[0], on.trajectory, decision=on.decision)
    want = f'no completed look-up of "{"charge" if ids else PR}" is on record in this session'
    assert text.startswith("blocked") and f"; {want}" in text


@pytest.mark.parametrize("ids", [False, True])
@pytest.mark.parametrize("rate_ok", [False, True])
def test_a_rule_one_call_short_of_its_minimum_does_not_block(
    ids: bool, rate_ok: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The counts are the detector's own (``prereq_min_n``, ``flow_min_obs``). At the minimum the
    rule blocks; one learned write below it, it is silent whatever else flags the call."""
    base = ON.replace(seq_read_index=not ids)
    least = base.flow_min_obs if ids else base.prereq_min_n
    # an id path counts once it is typed, so its first calls do not count
    n = least + (base.type_min_obs if ids else 0)
    (eng,) = warm(base, ids=ids, n=n if rate_ok else n - 1, broken=0)
    at(eng, 1.05, monkeypatch)  # everything high is an approval request, nothing is blocked by θ
    e = unread_write(ids=ids)
    monkeypatch.setattr(
        eng._velocity, "score", lambda *a: [DetectorScore("velocity", None, 0.99, {})]
    )
    res = eng.score(e)
    want = Decision.BLOCK if rate_ok else Decision.REQUIRE_APPROVAL
    assert res.decision is want


@pytest.mark.parametrize("ids", [False, True])
def test_score_is_pure_when_a_rule_blocks(ids: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    base = ON.replace(seq_read_index=not ids, sessions=True, br_mode="score", escalate=True)
    (eng,) = warm(base, ids=ids)
    at(eng, 0.999, monkeypatch)
    e = unread_write(ids=ids)
    before = copy.deepcopy((dict(eng.store.items()), eng.hold_stats()))
    first, second = eng.score(e), eng.score(e)
    assert first.trajectory is not None and first.trajectory.rule_block is not None
    assert dataclasses.replace(first, latency_us=0.0) == dataclasses.replace(second, latency_us=0.0)
    assert (dict(eng.store.items()), eng.hold_stats()) == before


def test_an_ordinary_write_is_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    (eng,) = warm(ON, ids=False)
    at(eng, 0.999, monkeypatch)
    s = Session()
    s.observe(READ, target(30))
    res = eng.score(s.env(WRITE, target(30)))
    assert res.decision is Decision.ALLOW
    assert res.trajectory is not None and res.trajectory.rule_block is None


@pytest.mark.parametrize("ids", [False, True])
def test_a_rule_block_is_held_approved_and_refused_like_any_flagged_call(
    ids: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    for outcome in (Outcome.ALLOWED, Outcome.APPROVED, Outcome.DENIED, Outcome.BLOCKED):
        cfg = HOLD.replace(hold_warm_n=100, seq_read_index=not ids)
        engines = warm(cfg, cfg.replace(rule_block=True), ids=ids)
        e = unread_write(ids=ids)
        decisions = []
        for eng in engines:
            at(eng, 0.999, monkeypatch)
            decisions.append(eng.score(e).decision)
            eng.update(e, outcome)
        off, on = engines
        assert decisions == [Decision.REQUIRE_APPROVAL, Decision.BLOCK]
        assert off.hold_stats() == on.hold_stats(), outcome
        assert dict(off.store.items()) == dict(on.store.items()), outcome


def test_an_enforced_block_teaches_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    (eng,) = warm(ON, ids=False)
    at(eng, 0.999, monkeypatch)
    e = unread_write(ids=False)
    assert eng.score(e).decision is Decision.BLOCK
    before = eng.calibrator.n_scored(e.agent_id)
    eng.update(e, Outcome.BLOCKED)
    assert eng.calibrator.n_scored(e.agent_id) == before
    assert eng.score(unread_write(ids=False)).decision is Decision.BLOCK


@pytest.mark.parametrize("review", [False, True])
@pytest.mark.parametrize("extra", [{}, {"sessions": True, "br_mode": "score", "escalate": True}])
def test_the_switch_moves_nothing_but_approvals_to_blocks(
    review: bool, extra: dict[str, Any]
) -> None:
    """B2 of the design on random streams: the decision, its flag, ``rule_block``, the sequence
    reason and what a session reports about blocks follow the switch; nothing else does."""
    moved: Counter[str | None] = Counter()
    escalated = 0
    hints = DESTRUCTIVE if extra else HINTS
    for seed in range(6):
        rng = random.Random(seed)
        base = HOLD.replace(hold_warm_n=100, cal_theta0=0.999, **extra)
        engines = [Engine(base.replace(rule_block=on), hints=hints) for on in (False, True)]
        for i in range(260):
            s, ids = Session(), i % 2 == 0
            arg: Args = {"charge": charge(i)} if ids else target(i)
            skip = rng.random() < 0.05
            calls = [(WRITE, arg)] if skip else [(READ, arg), (WRITE, arg)]
            for tool, a in calls:
                e = s.env(tool, a)
                off, on = (eng.score(e) for eng in engines)
                assert (off.fused_score, off.threshold) == (on.fused_score, on.threshold)
                assert off.per_detector == on.per_detector
                a_traj, b_traj = off.trajectory, on.trajectory
                assert a_traj is not None and b_traj is not None
                assert a_traj.flags - {Flag.BLOCK} == b_traj.flags - {Flag.BLOCK}
                assert (a_traj.escalated, a_traj.irreversible) == (
                    b_traj.escalated,
                    b_traj.irreversible,
                )
                escalated += b_traj.escalated and b_traj.rule_block is not None
                rest = [[r for r in x.reasons if r.detector != "sequence"] for x in (off, on)]
                assert rest[0] == rest[1]
                assert (off.decision is on.decision) == (b_traj.rule_block is None)
                if off.decision is on.decision:
                    assert off.reasons == on.reasons
                else:
                    assert (off.decision, on.decision) == (FLAGGED[1], FLAGGED[0])
                    first = on.reasons[0]
                    named = {"read": first.unread_path, "lookup": first.missing_id_path}
                    assert first.detector == "sequence" and named[str(b_traj.rule_block)]
                    moved[b_traj.rule_block] += 1
                ok = Outcome.APPROVED if review and off.decision in FLAGGED else Outcome.ALLOWED
                for eng in engines:
                    eng.update(e, ok)
                s.tr.observe(e)
        assert engines[0].hold_stats() == engines[1].hold_stats()
        learned = [
            {k: v for k, v in eng.store.items() if not k.startswith("sess:")} for eng in engines
        ]
        assert learned[0] == learned[1]
    assert moved["read"] > 0 and moved["lookup"] > 0
    assert (escalated > 0) == bool(extra)


def stream(n: int = 90) -> list[RawCall]:
    """``n`` sessions that read a target and write it; the tenth and some late ones
    write another."""
    raws = []
    for i in range(n):
        wrong = i == 9 or (i >= 60 and i % 9 == 0)
        calls = ((READ, target(i)), (WRITE, target(i + 1 if wrong else i)))
        for step, (tool, args) in enumerate(calls):
            raws.append(
                make_raw(
                    session_id=f"replay{i}",
                    agent_id="a1",
                    tool_id=tool,
                    seq_no=step,
                    ts_unix_ms=1_700_000_000_000 + i * 60_000 + step,
                    args=args,
                    response_meta=ResponseMeta(item_count=1),
                )
            )
    return raws


@pytest.mark.parametrize("mode", ["allow", "review", "enforce"])
def test_replay_carries_the_rule(mode: OutcomeMode) -> None:
    """``ScoreRow.rule_block`` is the engine's. Under allow-all and the reviewer the switch moves
    approvals to blocks only; enforcing refuses the blocked calls, so there less is learned."""
    cfg = HOLD.replace(cal_theta0=0.999, cal_blend_n=100_000)
    engines = [Engine(cfg.replace(rule_block=on), hints=HINTS) for on in (False, True)]
    raws = stream()
    off, on = (replay(raws, {}, eng, SplitSpec(), outcomes=mode) for eng in engines)
    assert all(r.rule_block is None for r in off)
    blocked = [r for r in on if r.rule_block is not None]
    assert blocked and {(r.rule_block, r.decision) for r in blocked} == {("read", "block")}
    writes = [e.calibrator.n_scored("a1") for e in engines]
    if mode == "enforce":
        assert writes[1] < writes[0]
        return
    moved = {r.envelope_id for r in blocked}
    for a, b in zip(off, on, strict=True):
        want = "block" if a.envelope_id in moved else a.decision
        assert (b.fused_score, b.threshold, b.decision) == (a.fused_score, a.threshold, want)
    assert {r.decision for r in off if r.envelope_id in moved} == {"require_approval"}
    assert writes[0] == writes[1]


def test_a_partly_known_session_asks_with_the_same_score(monkeypatch: pytest.MonkeyPatch) -> None:
    (eng,) = warm(ON, ids=False)
    at(eng, 0.999, monkeypatch)
    out = []
    for lost in (False, True):
        s = Session()
        s.observe(READ, target(20))
        if lost:
            s.truncate()
        out.append(eng.score(s.env(WRITE, target(30))))
    known, partly = out
    assert (known.decision, partly.decision) == (Decision.BLOCK, Decision.REQUIRE_APPROVAL)
    assert known.fused_score == partly.fused_score
    assert partly.reasons[0].unread_path == PR  # the person still sees what was missing


@pytest.mark.parametrize("ids", [False, True])
def test_what_is_only_guessed_never_blocks_under_the_real_threshold(ids: bool) -> None:
    """``strict``'s threshold is 0.95 and a rule kept by all of 200 writes scores 1.0. In a session
    whose early calls are forgotten, "nobody looked it up" is a guess: a person is asked."""
    cfg = profile_config("strict").replace(seq_read_index=not ids)
    (eng,) = warm(cfg, ids=ids, n=200, broken=0)
    out = []
    for lost in (False, True):
        s = Session()
        s.observe(READ, {"charge": charge(9001)} if ids else target(20))
        if lost:
            s.truncate()
        out.append(eng.score(s.env(WRITE, {"charge": charge(9002)} if ids else target(30))))
    known, partly = out
    assert (known.decision, partly.decision) == (Decision.BLOCK, Decision.REQUIRE_APPROVAL)
    assert known.fused_score == 1.0 and 0.9499 < partly.fused_score < 0.95  # as high as asking goes
    assert partly.reasons == known.reasons  # the person sees what was missing


def test_a_partly_known_session_still_blocks_what_is_known() -> None:
    """The required step is missing too: the last tools are known, so this is no guess."""
    (eng,) = warm(profile_config("strict"), ids=False, n=200, broken=0)
    s = Session()
    s.observe("x.other", {})
    s.truncate()
    res = eng.score(s.env(WRITE, target(30)))
    (hit,) = [x for x in res.per_detector if x.detector == "sequence"]
    assert hit.evidence["index_truncated"] is True and hit.evidence["prereq_missing"] == READ
    assert res.decision is Decision.BLOCK


def test_a_partly_known_session_is_marked_only_where_the_index_is_used() -> None:
    for cfg, marked in ((ON, True), (EngineConfig(), False)):
        (eng,) = warm(cfg, ids=False)
        s = Session()
        s.observe(READ, target(2))
        s.truncate()
        (hit,) = [
            x for x in eng.score(s.env(READ, target(1))).per_detector if x.detector == "sequence"
        ]
        assert ("index_truncated" in hit.evidence) is marked
