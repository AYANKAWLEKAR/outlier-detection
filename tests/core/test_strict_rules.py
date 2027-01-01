"""``strict_rules``: an allowed call that breaks a proven read or lookup rule never teaches the
engine (``docs/superpowers/specs/2026-12-27-strict-rules-design.md``). What counts as looked up is
in ``test_strict_targets.py``; ending a check on a person's word is in ``test_accept_order.py``."""

from __future__ import annotations

import copy
import dataclasses
import math
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import pytest

from agentfw.bench.replay import OutcomeMode, SplitSpec, replay
from agentfw.core.config import EngineConfig, profile_config
from agentfw.core.detectors.sequence import FlowRecord, ReadRecord
from agentfw.core.engine import Engine
from agentfw.core.envelope import (
    ActionEnvelope,
    Decision,
    Outcome,
    RawCall,
    ResponseMeta,
    RuleBlock,
)
from agentfw.core.hold import pattern_key
from agentfw.core.state import Record, key_flow, key_hold, key_lookup, key_read
from agentfw.core.trajectory.rule_block import broken_rule
from tests.core.test_rule_block import HINTS, charge, unread_write, warm
from tests.core.test_sequence_read import AGENT, PR, READ, WRITE, Args, Session, target
from tests.factories import make_raw

HOLD: Final = EngineConfig(
    learn_flagged="hold", seq_read_index=True, rule_block=True, hold_warm_n=100
)
ON: Final = HOLD.replace(strict_rules=True)
DAY: Final = 86_400_000
FLAGGED: Final = (Decision.BLOCK, Decision.REQUIRE_APPROVAL)
#: What a held call may move: its pattern, the velocity window of refused attempts, the calibrator.
BOOKKEEPING: Final = ("hold:", "v:", "c:")


def rule_of(ids: bool) -> tuple[RuleBlock, str]:
    return ("lookup", "charge") if ids else ("read", PR)


def cfg_of(cfg: EngineConfig, ids: bool, **over: Any) -> EngineConfig:
    """The lookup rule alone (``ids``) or with the read rule."""
    return cfg.replace(seq_read_index=not ids, **over)


def learned(eng: Engine) -> dict[str, dict[str, object]]:
    """Every record a baseline is made of, by value."""
    return {
        k: copy.deepcopy(r.to_dict()) for k, r in eng.store.items() if not k.startswith(BOOKKEEPING)
    }


def velocity_baseline(eng: Engine) -> dict[str, dict[str, object]]:
    """The velocity records without their window of refused attempts."""
    return {
        k: {f: v for f, v in copy.deepcopy(r.to_dict()).items() if f != "refused"}
        for k, r in eng.store.items()
        if k.startswith("v:")
    }


def counts(
    eng: Engine, ids: bool, key: Callable[[str, str, str], str] | None = None
) -> tuple[int, int]:
    """How often the rule was kept, of how many. ``strict_rules`` counts look-ups by themselves."""
    if key is None:
        key = key_read if not ids else key_lookup if eng.cfg.strict_rules else key_flow
    rec = eng.store.get(key(AGENT, WRITE, "charge" if ids else PR))
    assert isinstance(rec, FlowRecord | ReadRecord)
    return rec.present, rec.total


def contents(eng: Engine) -> dict[str, Record]:
    """The store, with the look-up counts under one name whether ``strict_rules`` is on or not."""
    return {"f:" + k[2:] if k.startswith("l:") else k: r for k, r in eng.store.items()}


def on_day(e: ActionEnvelope, day: int) -> ActionEnvelope:
    return dataclasses.replace(e, ts_unix_ms=e.ts_unix_ms + day * DAY)


def spy(eng: Engine, monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Every sample the calibrator takes from here on."""
    seen: list[float] = []
    push = eng.calibrator._push

    def record(agent: str, value: float) -> None:
        seen.append(value)
        push(agent, value)

    monkeypatch.setattr(eng.calibrator, "_push", record)
    return seen


# -- start-up --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "over",
    [
        {"learn_flagged": "all"},
        {"gate_flow_rate": 0.0},
        {"gate_flow_rate": 1.01},
        {"gate_flow_rate": math.nan},
    ],
)
def test_refused_at_start_up(over: dict[str, Any]) -> None:
    alone = ON.replace(rule_block=False)  # it needs hold, not the rule block
    Engine(alone)
    with pytest.raises(ValueError, match="strict_rules"):
        Engine(alone.replace(**over))


@pytest.mark.parametrize(
    ("over", "line"),
    [
        ({"cal_delta": 0.05}, "0.95"),
        ({"cal_fixed": 0.95, "gate_flow_rate": 0.84}, "0.85"),
        ({"cal_fixed": 0.95, "prereq_rate": 0.84}, "0.85"),
    ],
)
def test_a_rule_whose_break_nobody_would_see_is_refused(over: dict[str, Any], line: str) -> None:
    """A break scores how often the rule is kept. Under the line for an approval it would run
    without a question and still never be learned."""
    with pytest.raises(ValueError, match=f"strict_rules.*{line}"):
        Engine(ON.replace(**over))
    Engine(ON.replace(cal_fixed=0.95, gate_flow_rate=0.85, prereq_rate=0.85))
    Engine(EngineConfig().replace(learn_flagged="hold", rule_block=True, **over))


def test_the_rules_need_the_detector_that_knows_them() -> None:
    with pytest.raises(ValueError, match="strict_rules needs the sequence detector"):
        Engine(ON, enabled=frozenset({"magnitude", "novelty", "velocity"}))


def test_off_by_default() -> None:
    assert EngineConfig().strict_rules is False


# -- an allowed break teaches nothing --------------------------------------------------------------


@pytest.mark.parametrize("ids", [False, True])
@pytest.mark.parametrize("cold", [False, True])
@pytest.mark.parametrize("scored", [False, True])
@pytest.mark.parametrize("sessions", [False, True])
def test_an_allowed_break_moves_no_baseline(
    ids: bool, cold: bool, scored: bool, sessions: bool
) -> None:
    """Warm or cold, scored before ``update`` or not, with the session book or without it."""
    over = {"hold_warm_n": 10_000 if cold else 100, "sessions": sessions}
    on, off = warm(cfg_of(ON, ids, **over), cfg_of(HOLD, ids, **over), ids=ids)

    def baselines(eng: Engine) -> object:
        rest = {k: v for k, v in learned(eng).items() if not k.startswith("sess:")}
        return rest, velocity_baseline(eng)

    before = [baselines(eng) for eng in (on, off)]
    for _ in range(4):
        e = unread_write(ids=ids)
        for eng in (on, off):
            if scored:
                assert eng.score(e).decision in FLAGGED
            eng.update(e, Outcome.ALLOWED)
    assert baselines(on) == before[0]
    assert (on.rule_held, on.hold_stats()["held"]) == (4, 4)
    assert on.hold_stats()["learned_cold"] == on.hold_stats()["learned_unscored"] == 0
    if cold or not scored:  # today's hold learns these in full
        assert baselines(off) != before[1]
    assert off.rule_held == 0


@pytest.mark.parametrize("ids", [False, True])
def test_a_break_that_keeps_recurring_is_still_never_learned(ids: bool) -> None:
    """Today the pattern is accepted after 3 days and the breaks then wear the rule out."""
    on, off = warm(cfg_of(ON, ids), cfg_of(HOLD, ids), ids=ids)
    start = counts(on, ids)
    assert start == counts(off, ids)
    for day in range(1, 9):
        for _ in range(4):
            e = on_day(unread_write(ids=ids), day)
            for eng in (on, off):
                eng.score(e)
                eng.update(e, Outcome.ALLOWED)
    assert counts(on, ids) == start and on.rule_held == 32
    assert broken_rule(on.score(on_day(unread_write(ids=ids), 9)).per_detector, ON) is not None
    if not ids:  # every unread write is one pattern; each unknown id is a pattern of its own
        assert off.hold_stats()["learned_established"] > 0
        present, total = counts(off, ids)
        assert present / total < start[0] / start[1]


@pytest.mark.parametrize("ids", [False, True])
def test_an_approved_break_is_learned_as_today(ids: bool) -> None:
    on, off = warm(cfg_of(ON, ids), cfg_of(HOLD, ids), ids=ids)
    present, total = counts(on, ids)
    e = unread_write(ids=ids)
    for eng in (on, off):
        eng.score(e)
        eng.update(e, Outcome.APPROVED)
    assert counts(on, ids) == (present, total + 1)
    assert contents(on) == contents(off)
    assert on.rule_held == 0


@pytest.mark.parametrize("outcome", [Outcome.DENIED, Outcome.BLOCKED])
def test_a_refused_break_is_what_it_was(outcome: Outcome) -> None:
    on, off = warm(ON, HOLD, ids=False)
    e = unread_write(ids=False)
    for eng in (on, off):
        eng.score(e)
        eng.update(e, outcome)
    assert contents(on) == contents(off)
    assert on.hold_stats() == off.hold_stats() and on.rule_held == 0


def test_a_call_that_keeps_the_rule_is_untouched() -> None:
    on, off = warm(ON, HOLD, ids=False)
    s = Session()
    s.observe(READ, target(30))
    e = s.env(WRITE, target(30))
    for eng in (on, off):
        assert eng.score(e).decision is Decision.ALLOW
        eng.update(e, Outcome.ALLOWED)
    assert contents(on) == contents(off)


# -- what a held break does move -------------------------------------------------------------------


def test_the_calibrator_takes_the_score_while_cold_and_the_threshold_once_a_session_later(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ceiling = 0.92
    (cold,) = warm(ON.replace(hold_warm_n=10_000, cal_warm_ceiling=ceiling), ids=False)
    seen = spy(cold, monkeypatch)
    e = unread_write(ids=False)
    fused = cold.score(e).fused_score
    assert fused > ceiling
    cold.update(e, Outcome.ALLOWED)
    assert seen == [ceiling] and cold.warm_capped == 1

    (eng,) = warm(ON, ids=False)
    seen = spy(eng, monkeypatch)
    s = Session()
    s.observe(READ, target(20))
    want = []
    for i in range(3):  # one session, one pattern: one sample
        e = s.env(WRITE, target(30 + i))
        theta = eng.score(e).threshold
        want.append(theta)
        eng.update(e, Outcome.ALLOWED)
        s.tr.observe(e)
    assert seen == want[:1]
    e = unread_write(ids=False)
    theta = eng.score(e).threshold
    eng.update(e, Outcome.ALLOWED)
    assert seen == [want[0], theta]


def test_a_held_break_counts_as_an_attempt_for_the_rate() -> None:
    """Nothing learns it, but a burst of breaks is still a burst."""
    (eng,) = warm(ON, ids=False)

    def attempts() -> int:
        recs = [r.to_dict() for k, r in eng.store.items() if k.startswith("v:")]
        return sum(len(x) for r in recs if isinstance(x := r.get("refused"), list))

    s = Session()
    s.observe(READ, target(20))
    before = attempts()
    for i in range(3):
        e = s.env(WRITE, target(30 + i))
        eng.score(e)
        eng.update(e, Outcome.ALLOWED)
        s.tr.observe(e)
    assert eng.rule_held == 3 and attempts() >= before + 3


def test_hold_cal_skip_gives_the_calibrator_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    (eng,) = warm(ON.replace(hold_cal="skip"), ids=False)
    seen = spy(eng, monkeypatch)
    eng.update(unread_write(ids=False), Outcome.ALLOWED)
    assert seen == [] and eng.rule_held == 1


@pytest.mark.parametrize("ids", [False, True])
def test_an_accepted_pattern_does_not_let_a_break_in(ids: bool) -> None:
    """Hold learns a flagged call once its pattern has recurred. Whatever made the pattern
    recur, a call that breaks the rule stays out."""
    day_rule: dict[str, Any] = {"hold_min_share": 0.0}  # any day counts, however few sessions
    on, off = warm(cfg_of(ON, ids, **day_rule), cfg_of(HOLD, ids, **day_rule), ids=ids)
    present, total = counts(on, ids)
    e = on_day(unread_write(ids=ids), 4)
    for eng in (on, off):
        key = pattern_key(e, eng.score(e).per_detector, eng.cfg)
        assert eng._hold is not None
        for day in range(3):
            for i in range(3):
                t = eng._hold.touch(AGENT, key, f"d{day}s{i}", e.ts_unix_ms - (3 - day) * DAY)
        assert t.established
        eng.update(e, Outcome.ALLOWED)
    assert counts(off, ids) == (present, total + 1)
    assert counts(on, ids) == (present, total) and on.rule_held == 1


# -- the two protocols -----------------------------------------------------------------------------


@pytest.mark.parametrize("review", [False, True])
def test_random_streams(review: bool) -> None:
    """Under the reviewer the switch changes nothing at all. Under allow-all no allowed break
    ever lowers a proven rule."""
    broke = 0
    for seed in range(6):
        rng = random.Random(seed)
        base = HOLD.replace(cal_theta0=0.999)
        off, on = (Engine(base.replace(strict_rules=x), hints=HINTS) for x in (False, True))
        for i in range(260):
            s, ids = Session(), i % 2 == 0
            arg: Args = {"charge": charge(i)} if ids else target(i)
            calls = [(WRITE, arg)] if rng.random() < 0.06 else [(READ, arg), (WRITE, arg)]
            for tool, a in calls:
                e = on_day(s.env(tool, a), i // 20)
                res = on.score(e)
                flagged = res.decision in FLAGGED
                ok = Outcome.APPROVED if review and flagged else Outcome.ALLOWED
                if review:
                    was = off.score(e)
                    assert (was.fused_score, was.threshold, was.decision) == (
                        res.fused_score,
                        res.threshold,
                        res.decision,
                    )
                    off.update(e, ok)
                rule = broken_rule(res.per_detector, on.cfg)
                before = learned(on)
                on.update(e, ok)
                if rule is not None and ok is Outcome.ALLOWED:
                    broke += 1
                    assert learned(on) == before
                s.tr.observe(e)
        if review:
            assert contents(off) == contents(on)
            assert off.hold_stats() == on.hold_stats() and on.rule_held == 0
    assert (broke > 0) == (not review)


def campaign() -> list[RawCall]:
    """Ten sessions a day that read a target and write it. From day 8 on, three more a day write a
    target nobody read: enough to bring the rule under 0.90 if they were learned."""
    raws = []
    for day in range(30):
        for i in range(13 if day >= 8 else 10):
            n = 100 * day + i
            calls = [(WRITE, target(50_000 + n))]
            if i < 10:
                calls = [(READ, target(n)), (WRITE, target(n))]
            for step, (tool, args) in enumerate(calls):
                raws.append(
                    make_raw(
                        session_id=f"campaign{n}",
                        agent_id=AGENT,
                        tool_id=tool,
                        seq_no=step,
                        ts_unix_ms=1_700_000_000_000 + day * DAY + i * 600_000 + step,
                        args=args,
                        response_meta=ResponseMeta(item_count=1),
                    )
                )
    return raws


@pytest.mark.parametrize("mode", ["allow", "review", "enforce"])
def test_a_patient_attacker_cannot_wear_the_rule_out(mode: OutcomeMode) -> None:
    raws = campaign()
    unread = {r.envelope_id for r in raws if r.args[PR] >= 50_000}  # type: ignore[operator]
    engines = [Engine(HOLD.replace(strict_rules=x), hints=HINTS) for x in (False, True)]
    off, on = (replay(raws, {}, eng, SplitSpec(), outcomes=mode) for eng in engines)
    stopped = [sum(r.decision == "block" for r in rows if r.envelope_id in unread)
               for rows in (off, on)]  # fmt: skip
    if mode == "allow":
        assert len(unread) == 66 == stopped[1] > stopped[0] + 20
        # and no ordinary call pays for it
        assert all(r.decision == "allow" for r in on if r.envelope_id not in unread)
    elif mode == "enforce":  # a refused call never taught anything
        assert stopped[0] == stopped[1] == 66
        assert contents(engines[0]) == contents(engines[1])
    else:  # unlabelled is benign: the reviewer approves, so the rule fades either way
        assert off == [dataclasses.replace(a, latency_us=b.latency_us)
                       for a, b in zip(on, off, strict=True)]  # fmt: skip


def test_a_restart_in_the_middle_changes_nothing(tmp_path: Path) -> None:
    whole, first = (Engine(ON, hints=HINTS) for _ in range(2))
    raws = campaign()
    half = [r for r in raws if r.ts_unix_ms < 1_700_000_000_000 + 14 * DAY]
    rows = replay(raws, {}, whole, SplitSpec(), outcomes="allow")
    replay(half, {}, first, SplitSpec(), outcomes="allow")
    first.store.dump(tmp_path / "mid.jsonl")
    second = Engine(ON, hints=HINTS)
    second.store.load(tmp_path / "mid.jsonl")
    assert counts(second, False) == counts(first, False)
    key = key_hold(AGENT)
    a, b = second.store.get(key), first.store.get(key)
    assert a is not None and b is not None and a.to_dict() == b.to_dict()
    assert whole.rule_held == 66 and sum(r.decision == "block" for r in rows) == 66


def test_the_counter_is_zeroed_by_reset() -> None:
    (eng,) = warm(ON, ids=False)
    eng.update(unread_write(ids=False), Outcome.ALLOWED)
    assert eng.rule_held == 1
    eng.reset()
    assert eng.rule_held == 0


# -- what the person reads -------------------------------------------------------------------------


@pytest.mark.parametrize("ids", [False, True])
@pytest.mark.parametrize("strict", [True, False])
def test_every_stopped_call_names_the_argument_that_broke_the_rule(ids: bool, strict: bool) -> None:
    """Also one that is over the threshold by its own score, where the rule adds nothing. With
    ``rule_block`` alone the reasons stay as they are published."""
    cfg = cfg_of(ON if strict else HOLD, ids, cal_fixed=0.95)
    (eng,) = warm(cfg, ids=ids, n=200)
    res = eng.score(unread_write(ids=ids))
    assert res.trajectory is not None and res.decision is Decision.BLOCK
    assert res.trajectory.rule_block is None  # its score alone
    rule, path = rule_of(ids)
    first = res.reasons[0]
    named = first.missing_id_path if rule == "lookup" else first.unread_path
    assert (named == path) is (strict or not ids)  # an unread path was always named
    assert len([r for r in res.reasons if r.detector == "sequence"]) == 1


@pytest.mark.parametrize("named", [True, False])
def test_the_simple_profile_names_the_id_nobody_looked_up(named: bool) -> None:
    """It has no rule block, and a call stopped for its id is stopped by its score."""
    (eng,) = warm(profile_config("hold-fixed").replace(forget_refused=named), ids=True, n=200)
    res = eng.score(unread_write(ids=True))
    assert res.decision is Decision.BLOCK and res.trajectory is not None
    assert res.trajectory.rule_block is None
    (hit,) = [r for r in res.reasons if r.detector == "sequence"]
    assert hit.missing_id_path == (rule_of(True)[1] if named else None)


def test_a_call_that_runs_says_nothing_of_a_rule() -> None:
    (eng,) = warm(cfg_of(ON, True, cal_fixed=0.95), ids=True, n=200)
    s = Session()
    s.observe(READ, {"charge": charge(1)})
    res = eng.score(s.env(WRITE, {"charge": charge(1)}))
    assert res.decision is Decision.ALLOW and res.reasons == ()
