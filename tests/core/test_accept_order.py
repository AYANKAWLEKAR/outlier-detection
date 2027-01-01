"""``Engine.accept_order``: a person says of a stopped call that this is how the agent works now,
and every order check that call failed is switched off for calls like it: the lookup, the read, the
required step and the previous tool (``docs/superpowers/specs/2026-12-27-strict-rules-design.md``).
"""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
from typing import Any, Final

import pytest

from agentfw.core.config import EngineConfig, profile_config
from agentfw.core.detectors.sequence import OrderCheck
from agentfw.core.engine import Engine
from agentfw.core.envelope import ActionEnvelope, Decision, Outcome, ResponseMeta
from agentfw.core.trajectory.rule_block import broken_rule
from tests.core.test_names_nothing_looked_up import FIND as FIND_CHARGE
from tests.core.test_names_nothing_looked_up import HINTS as REFUND_HINTS
from tests.core.test_names_nothing_looked_up import REFUND, asked, found, intent, refunder
from tests.core.test_rule_block import HINTS, charge, unread_write, warm
from tests.core.test_sequence_read import AGENT, READ, WRITE, Args, Session, target
from tests.core.test_strict_context import step
from tests.core.test_strict_rules import FLAGGED, ON, cfg_of, rule_of

STRICT: Final = ON


def state(eng: Engine) -> dict[str, object]:
    return {k: copy.deepcopy(r.to_dict()) for k, r in eng.store.items()}


def parts(eng: Engine, e: ActionEnvelope) -> dict[str, float]:
    """The score of each order check."""
    return {name: s for name, s, _ in eng._sequence._parts(e, eng._view(e))}


def straight_write(i: int, *, ids: bool) -> ActionEnvelope:
    """The write as the first call of its session: nothing looked up, no step before it. A PR
    number stays among the learned ones, so that only the order of the calls is unusual."""
    return Session().env(WRITE, {"charge": charge(i)} if ids else target(i % 150))


@pytest.mark.parametrize("ids", [False, True])
def test_one_word_covers_every_check_the_call_failed(ids: bool) -> None:
    (eng,) = warm(cfg_of(STRICT, ids), ids=ids, n=200)
    e = straight_write(9001, ids=ids)
    before = parts(eng, e)
    line = eng.calibrator.threshold(AGENT) - eng.cfg.cal_delta
    failed = {name for name, s in before.items() if s >= line}
    assert {"flow" if ids else "read", "prereq"} <= failed
    assert eng.score(e).decision is Decision.BLOCK

    got = eng.accept_order(e)
    assert {c.check for c in got} == failed and eng.orders_accepted == len(got)
    rule, path = rule_of(ids)
    names = {c.check: c for c in got}
    assert names["flow" if rule == "lookup" else "read"].name == path
    assert names["prereq"].name == READ
    assert all(c.agent_id == AGENT and c.tool_id == WRITE and c.n > 0 for c in got)
    assert {c.check: c.score for c in got} == {k: before[k] for k in failed}

    later = straight_write(9100, ids=ids)  # another target, another session
    res = eng.score(later)
    assert res.decision is Decision.ALLOW and broken_rule(res.per_detector, eng.cfg) is None
    assert eng.accept_order(later) == ()  # nothing left to accept


@pytest.mark.parametrize("ids", [False, True])
def test_what_is_only_a_guess_is_not_ended(ids: bool) -> None:
    """Where the session's record has lost values, nobody knows whether the target was looked up.
    The word of a person ends what is certain, the missing step, and not the rule for good."""
    (eng,) = warm(cfg_of(STRICT, ids), ids=ids, n=200)
    s = Session()
    s.observe(READ, {"charge": charge(1)} if ids else target(1))
    s.truncate()
    e = s.env(WRITE, {"charge": charge(9001)} if ids else target(9001))
    assert e.index_truncated and parts(eng, e)["flow" if ids else "read"] > 0.9
    assert eng.accept_order(e) == () and eng.orders_accepted == 0
    assert eng.score(unread_write(ids=ids)).decision is Decision.BLOCK

    s = Session()
    s.tr.observe(s.env("gh.search", {}))
    s.truncate()
    got = eng.accept_order(s.env(WRITE, {"charge": charge(9001)} if ids else target(9001)))
    assert "prereq" in {c.check for c in got} <= {"prereq", "trans"}


def test_without_strict_rules_a_missing_look_up_is_no_guess() -> None:
    """There the look-up rule goes by the ids the session saw, and those are never lost."""
    (eng,) = warm(EngineConfig(learn_flagged="hold", rule_block=True), ids=True, n=200)
    s = Session()
    s.observe(READ, {"charge": charge(1)})
    s.truncate()
    e = s.env(WRITE, {"charge": charge(9001)})
    assert e.index_truncated and [c.check for c in eng.accept_order(e)] == ["flow"]


def test_nothing_else_moves() -> None:
    (eng,) = warm(cfg_of(STRICT, True), ids=True, n=200)
    e = straight_write(9001, ids=True)
    before = state(eng)
    eng.accept_order(e)
    after = state(eng)
    new = after.keys() - before.keys()
    assert len(new) == 1 and {k: after[k] for k in before} == before


def test_only_calls_like_it() -> None:
    """Another agent, another tool, another argument and another way of breaking the order are
    judged as before."""
    (eng,) = warm(cfg_of(STRICT, True), ids=True, n=200)
    e = unread_write(ids=True)  # a step before it, but not for this target
    got = eng.accept_order(e)
    assert [(c.check, c.name) for c in got] == [("flow", "charge")]
    assert eng.score(unread_write(ids=True)).decision is Decision.ALLOW
    res = eng.score(straight_write(9001, ids=True))  # without the step: another check
    assert res.decision is Decision.BLOCK
    (hit,) = [s for s in res.per_detector if s.detector == "sequence"]
    assert hit.evidence["fired"] == "prereq" and hit.evidence["prereq_missing"] == READ


def test_a_call_in_order_changes_nothing() -> None:
    (eng,) = warm(cfg_of(STRICT, True), ids=True, n=200)
    s = Session()
    s.observe(READ, {"charge": charge(1)})
    before = state(eng)
    assert eng.accept_order(s.env(WRITE, {"charge": charge(1)})) == ()
    assert eng.accept_order(Session().env(READ, {"charge": charge(1)})) == ()
    assert state(eng) == before and eng.orders_accepted == 0


def test_a_tool_after_an_unusual_one_is_accepted_for_that_pair() -> None:
    """The previous-tool check: a new tool straight after the read. After another tool, and at the
    start of a session, it is still judged."""
    (eng,) = warm(cfg_of(STRICT, True), ids=True, n=200)

    def after(*tools: str) -> ActionEnvelope:
        s = Session()
        for t in tools:
            s.observe(t, {"charge": charge(1)})
        return s.env("gh.new_tool", {})

    (got,) = eng.accept_order(after(READ))
    assert (got.check, got.name) == ("trans", READ)
    assert parts(eng, after(READ))["trans"] == 0.0
    assert parts(eng, after(READ, WRITE))["trans"] > 0.0
    assert parts(eng, after())["trans"] > 0.0


@pytest.mark.parametrize("n", [20, 25, 30, 35, 59])
@pytest.mark.parametrize("name", ["hold-fixed", "strict"])
def test_one_word_is_enough_while_the_tool_is_new(name: Any, n: int) -> None:
    """The lower line of a new tool applies to every check the call failed, also when the usual
    line stopped it: or the next call like it would be stopped for the check in between."""
    eng = Engine(profile_config(name), hints=HINTS)
    for i in range(n):
        s = Session()
        for tool in (READ, WRITE):
            e = s.env(tool, {"charge": charge(i)}, ResponseMeta(item_count=1))
            eng.score(e)
            eng.update(e, Outcome.APPROVED)
            s.tr.observe(e)
    assert eng.score(straight_write(9001, ids=True)).decision in FLAGGED
    assert eng.accept_order(straight_write(9001, ids=True)) != ()
    assert eng.score(straight_write(9002, ids=True)).decision is Decision.ALLOW


def test_the_word_on_a_call_stopped_for_its_amount_ends_no_check() -> None:
    """Seven refunds in ten were looked up: under the line, once the tool is no longer new."""
    eng = Engine(profile_config("hold-fixed"), hints=REFUND_HINTS)
    for i in range(200):
        s = Session()
        step(eng, s, FIND_CHARGE, {"customer": f"case {i % 7}"}, found(i), Outcome.APPROVED)
        args: Args = {"amount": 40 + i % 9, "charge": charge(i if i % 10 < 7 else 5000 + i)}
        step(eng, s, REFUND, args, ResponseMeta(), Outcome.APPROVED)
    s = Session()
    s.tr.observe(s.env(FIND_CHARGE, {"customer": "case 1"}, found(7000)))
    e = s.env(REFUND, {"amount": 90_000, "charge": charge(9000)})
    assert eng.score(e).decision is Decision.BLOCK and eng.accept_order(e) == ()


def test_the_word_covers_what_a_refused_look_up_left_open() -> None:
    (eng,) = warm(cfg_of(STRICT, True), ids=True, n=200)
    s = Session()
    s.tr.observe(s.env(READ, {"charge": charge(9001)}, None), Outcome.BLOCKED)
    e = s.env(WRITE, {"charge": charge(9001)})
    assert eng.score(e).decision is Decision.BLOCK
    assert {c.check for c in eng.accept_order(e)} >= {"prereq", "flow"}
    assert eng.score(e).decision is Decision.ALLOW


def test_it_can_be_taken_back() -> None:
    (eng,) = warm(cfg_of(STRICT, True), ids=True, n=200)
    e = straight_write(9001, ids=True)
    before, was = state(eng), eng.score(e)
    got = eng.accept_order(e)
    for c in got:
        assert eng.withdraw_order(c)
        assert not eng.withdraw_order(c)  # already back
    now = eng.score(e)
    assert (now.fused_score, now.decision) == (was.fused_score, was.decision)
    assert state(eng) == before  # nothing left behind
    assert not eng.withdraw_order(dataclasses.replace(got[0], agent_id="nobody"))


@pytest.mark.parametrize("ids", [False, True])
@pytest.mark.parametrize("acyclic", [False, True])
def test_taken_back_after_a_while_it_protects_as_before(ids: bool, acyclic: bool) -> None:
    """A check that is off learns nothing: a hundred calls that broke it are no reason to drop it,
    nor to say that the step never came first. What the calls showed besides is learned."""
    (eng,) = warm(cfg_of(STRICT, ids, seq_prereq_acyclic=acyclic), ids=ids, n=200)
    e = straight_write(9001, ids=ids)
    before = parts(eng, e)
    got = eng.accept_order(e)
    for i in range(100):
        later = straight_write(9200 + i, ids=ids)
        assert eng.score(later).decision is Decision.ALLOW
        eng.update(later, Outcome.ALLOWED)
    assert eng._sequence.n_tool(AGENT, WRITE) == 300
    for c in got:
        assert eng.withdraw_order(c)
    after = parts(eng, e)
    assert all(after[c.check] >= before[c.check] - 0.01 for c in got)
    assert eng.score(e).decision is Decision.BLOCK


def test_the_question_about_a_target_comes_back_too() -> None:
    """The one that asks about a write which names nothing that was looked up."""
    eng = refunder(profile_config("strict"), 80)

    def nameless(i: int) -> ActionEnvelope:
        s = Session()
        s.tr.observe(s.env(FIND_CHARGE, {"customer": "case 1"}, found(i)))
        return s.env(REFUND, {"amount": 40, "payment_intent": intent(9000 + i)})

    e = nameless(0)
    assert asked(eng.score(e)) == ["lookup"]
    (got,) = [c for c in eng.accept_order(e) if c.check == "sought"]
    for i in range(1, 60):
        later = nameless(i)
        assert asked(eng.score(later)) == []
        eng.update(later, Outcome.ALLOWED)
    assert eng.withdraw_order(got)
    assert asked(eng.score(e)) == ["lookup"]


def test_accepted_calls_are_learned_like_any_other() -> None:
    (eng,) = warm(cfg_of(STRICT, True), ids=True, n=200)
    eng.accept_order(straight_write(9001, ids=True))
    held = eng.hold_stats()["held"]
    for i in range(5):
        e = straight_write(9200 + i, ids=True)
        assert eng.score(e).decision is Decision.ALLOW
        eng.update(e, Outcome.ALLOWED)
    assert eng.hold_stats()["held"] == held and eng.rule_held == 0


def test_a_stopped_call_is_no_longer_held_once_accepted() -> None:
    """Accepted between its score and its outcome, as a console does it."""
    (eng,) = warm(cfg_of(STRICT, True), ids=True, n=200)
    e = straight_write(9001, ids=True)
    assert eng.score(e).decision in FLAGGED
    eng.accept_order(e)
    eng.update(e, Outcome.ALLOWED)
    assert eng.rule_held == 0 and eng.hold_stats()["held"] == 0


def refund(i: int, amount: int) -> ActionEnvelope:
    """A write without its look-up, for this amount."""
    return Session().env(WRITE, {"charge": charge(i), "amount": amount})


def used_to_amounts() -> Engine:
    """Knows that the agent looks first and writes amounts of 40 to 99."""
    eng = Engine(cfg_of(STRICT, True), hints=HINTS)
    for i in range(200):
        s = Session()
        args: Args = {"charge": charge(i), "amount": 40 + i % 60}
        for tool in (READ, WRITE):
            e = s.env(tool, args if tool == WRITE else {"charge": charge(i)})
            eng.score(e)
            eng.update(e, Outcome.APPROVED)
            s.tr.observe(e)
    return eng


def amounts(eng: Engine) -> dict[str, object]:
    return {k: v for k, v in state(eng).items() if k.startswith("m:")}


def test_an_accepted_order_is_no_word_on_the_amount() -> None:
    """The same call is also far too large. The person said that the order is fine: the amount is
    held back like any other flagged one."""
    eng = used_to_amounts()
    e = refund(9001, 50_000)
    assert eng.score(e).decision is Decision.BLOCK
    before = amounts(eng)
    assert {c.check for c in eng.accept_order(e)} >= {"flow", "prereq"}
    eng.update(e, Outcome.ALLOWED)
    assert amounts(eng) == before
    assert eng.hold_stats()["held"] == 1 and eng.hold_stats()["learned_unscored"] == 0


def test_a_waiting_call_of_somebody_else_keeps_its_own_judgement() -> None:
    """One agent's large refund waits for its outcome while another agent's order is accepted."""
    eng = used_to_amounts()
    s = Session()
    s.observe(READ, {"charge": charge(9001)})
    large = s.env(WRITE, {"charge": charge(9001), "amount": 50_000})
    for agent, tool in (("a2", WRITE), (AGENT, "gh.other")):
        other = dataclasses.replace(refund(9002, 50), agent_id=agent, tool_id=tool)
        assert eng.score(large).decision in FLAGGED
        before, held = amounts(eng), eng.hold_stats()["held"]
        eng.accept_order(other)
        eng.withdraw_order(OrderCheck(agent, tool, "trans", READ, 1.0, 1))
        eng.update(large, Outcome.ALLOWED)
        assert amounts(eng) == before and eng.hold_stats()["held"] == held + 1


def test_a_call_allowed_before_a_check_came_back_is_judged_again() -> None:
    (eng,) = warm(cfg_of(STRICT, True), ids=True, n=200)
    got = eng.accept_order(straight_write(9001, ids=True))
    e = straight_write(9100, ids=True)
    assert eng.score(e).decision is Decision.ALLOW
    assert all(eng.withdraw_order(c) for c in got)
    eng.update(e, Outcome.ALLOWED)
    assert eng.rule_held == 1


def test_it_uses_the_threshold_the_decision_used() -> None:
    """With ``br_mode="modulate"`` the band starts lower for a call that can do more harm."""
    cfg = EngineConfig(br_mode="modulate", cal_fixed=1.0)
    (eng,) = warm(cfg, ids=True, n=200, broken=30)  # the look-up is a habit of 0.84
    e = unread_write(ids=True)
    res = eng.score(e)
    plain = res.threshold
    assert plain is not None and res.fused_score < plain - cfg.cal_delta
    assert res.decision in FLAGGED
    assert eng.accept_order(e) != ()
    assert eng.score(e).decision is Decision.ALLOW


def test_a_first_step_and_a_tool_name_with_separators_are_kept_apart(tmp_path: Path) -> None:
    """The record is keyed by three separate words and survives a restart."""
    hints = HINTS | {"a|b:c": HINTS[WRITE]}
    (eng,) = warm(cfg_of(STRICT, True), ids=True, n=200)
    eng.hints = eng._sequence._hints = hints
    e = straight_write(9001, ids=True)
    got = eng.accept_order(e)
    eng.store.dump(tmp_path / "s.jsonl")
    again = Engine(eng.cfg, hints=hints)
    again.store.load(tmp_path / "s.jsonl")
    assert again.score(e).fused_score == eng.score(e).fused_score
    assert all(again.withdraw_order(c) for c in got)


@pytest.mark.parametrize("over", [{}, {"learn_flagged": "hold"}])
def test_it_works_without_strict_rules(over: dict[str, Any]) -> None:
    """The order checks exist in every configuration; so does the way to switch one off."""
    (eng,) = warm(EngineConfig(**over), ids=True, n=200)
    e = straight_write(9001, ids=True)
    assert eng.score(e).decision in FLAGGED
    assert eng.accept_order(e) != ()
    assert eng.score(straight_write(9002, ids=True)).decision is Decision.ALLOW


def test_without_the_sequence_detector_there_is_nothing_to_accept() -> None:
    eng = Engine(EngineConfig(), hints=HINTS, enabled=frozenset({"magnitude", "novelty"}))
    assert eng.accept_order(straight_write(1, ids=True)) == ()


def test_the_counter_is_zeroed_by_reset() -> None:
    (eng,) = warm(cfg_of(STRICT, True), ids=True, n=200)
    eng.accept_order(straight_write(9001, ids=True))
    assert eng.orders_accepted > 0
    eng.reset()
    assert eng.orders_accepted == 0


def test_what_was_accepted_can_be_shown() -> None:
    c = OrderCheck(AGENT, WRITE, "flow", "charge", 0.98, 190)
    assert dataclasses.asdict(c) == {
        "agent_id": AGENT,
        "tool_id": WRITE,
        "check": "flow",
        "name": "charge",
        "score": 0.98,
        "n": 190,
    }
