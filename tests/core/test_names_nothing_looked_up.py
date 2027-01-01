"""``strict_rules`` with ``ask_first_time``: a person is asked about a write that names nothing that
was looked up, when this agent's calls of that tool nearly always do. The look-up rule judges one
argument; this is what is left when the target is named by another one, or by none
(``docs/decisions/020-opt-in-profiles.md``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import pytest

from agentfw.core.config import EngineConfig, profile_config
from agentfw.core.detectors.first_time import NameCounts
from agentfw.core.detectors.sequence import OrderCheck
from agentfw.core.engine import Engine
from agentfw.core.envelope import (
    ActionEnvelope,
    Decision,
    DetectorResult,
    DetectorScore,
    Outcome,
    ResponseMeta,
)
from agentfw.core.hints import ToolHint
from agentfw.core.render import render_reason
from agentfw.core.state import key_args
from agentfw.core.trajectory.rule_block import teaches_nothing
from tests.core.test_rule_block import charge
from tests.core.test_sequence_read import AGENT, Args, Session
from tests.core.test_strict_context import step
from tests.core.test_strict_rules import learned, on_day

FIND: Final = "pay.list_charges"
REFUND: Final = "pay.refund"
HINTS: Final = {FIND: ToolHint(kind="read"), REFUND: ToolHint(kind="write")}
OFF: Final = EngineConfig(
    learn_flagged="hold", cal_fixed=0.95, hold_from_start=True, ask_first_time=True
)
ON: Final = OFF.replace(strict_rules=True)
ASK: Final = Decision.REQUIRE_APPROVAL
Kinds = list[object]


def intent(i: int) -> str:
    return charge(i).replace("ch_", "pi_")


def found(i: int) -> ResponseMeta:
    """What a look-up returns: a charge and the payment it belongs to."""
    return ResponseMeta(item_count=1, ids=(charge(i), intent(i)))


def refund(eng: Engine, args: Args, o: Outcome = Outcome.ALLOWED, *, i: int = 7000, day: int = 0
           ) -> DetectorResult:  # fmt: skip
    """A session: the look-up of charge ``i``, then this refund."""
    s = Session()
    look = s.env(FIND, {"customer": f"case {i % 7}"}, found(i))
    s.tr.observe(look)
    e = on_day(s.env(REFUND, {"amount": 40, **args}, ResponseMeta()), day)
    res = eng.score(e)
    eng.update(e, o)
    return res


def refunder(cfg: EngineConfig = ON, n: int = 60, *, others: int = 6, none: int = 0) -> Engine:
    """``n`` approved refunds of a charge that was looked up. The first ``others`` name the payment
    instead, which was looked up as well, and the next ``none`` name neither."""
    eng = Engine(cfg, hints=HINTS)
    for i in range(n):
        s = Session()
        step(eng, s, FIND, {"customer": f"case {i % 7}"}, found(i), Outcome.APPROVED)
        by: Args = {"payment_intent": intent(i)} if i < others else {"charge": charge(i)}
        if others <= i < others + none:
            by = {}
        step(eng, s, REFUND, {"amount": 40 + i % 9, **by}, ResponseMeta(), Outcome.APPROVED)
    return eng


def asked(res: DetectorResult) -> Kinds:
    return [p.evidence["asks"] for p in res.per_detector if "asks" in p.evidence]


FOREIGN: Final[dict[str, tuple[Args, Kinds]]] = {
    "by the payment it belongs to": ({"payment_intent": intent(9000)}, ["lookup"]),
    "by nothing": ({}, ["lookup"]),
    "inside a dict": ({"charge": {"id": charge(9000)}}, ["lookup", "argument"]),
    "as JSON text": ({"target": json.dumps({"charge": charge(9000)})}, ["lookup", "argument"]),
}


@pytest.mark.parametrize("name", FOREIGN)
def test_a_target_nobody_looked_up_is_asked_about_however_it_is_named(name: str) -> None:
    args, kinds = FOREIGN[name]
    res = refund(refunder(), args)
    assert (res.decision, asked(res)) == (ASK, kinds)
    assert "lookup" not in asked(refund(refunder(OFF), args))


def test_without_it_the_payment_passed() -> None:
    args = FOREIGN["by the payment it belongs to"][0]
    assert refund(refunder(OFF), args).decision is Decision.ALLOW


def test_a_target_that_was_looked_up_is_not() -> None:
    eng = refunder()
    for name, value in (("charge", charge(7000)), ("payment_intent", intent(7000))):
        res = refund(eng, {name: value})
        assert (res.decision, asked(res)) == (Decision.ALLOW, [])


def test_nor_is_a_number_that_was() -> None:
    eng = refunder()
    for seen, kinds in ((4711, []), (4712, ["lookup"])):
        s = Session()
        s.observe(FIND, {"customer": "case 1", "charge": seen})
        assert asked(eng.score(s.env(REFUND, {"amount": 40, "charge": 4711}))) == kinds


def test_the_lookup_rule_itself_blocks_as_before() -> None:
    on, off = (refund(refunder(cfg), {"charge": charge(9000)}) for cfg in (ON, OFF))
    assert on.decision is off.decision is Decision.BLOCK
    assert on.reasons[0].asks is None


def test_a_read_is_never_asked() -> None:
    eng = refunder()
    for _ in range(3):
        res = eng.score(Session().env(FIND, {"customer": "case 1"}))
        assert (res.decision, asked(res)) == (Decision.ALLOW, [])


@pytest.mark.parametrize(
    ("n", "none", "asks"),
    [
        (19, 0, False),
        (20, 0, True),
        (20, 2, True),
        (20, 3, False),
        (100, 10, True),
        (100, 11, False),
    ],
)
def test_it_needs_twenty_calls_of_which_nine_in_ten_named_one(
    n: int, none: int, asks: bool
) -> None:
    """``flow_min_obs`` and ``gate_flow_rate``, as the look-up rule."""
    assert ("lookup" in asked(refund(refunder(n=n, others=0, none=none), {}))) is asks


# -- what it teaches -------------------------------------------------------------------------------


def test_let_through_it_teaches_nothing_however_often() -> None:
    """Otherwise an attacker who is only watched would make it ordinary."""
    eng = refunder()
    before = learned(eng)
    for day in range(1, 11):
        for _ in range(3):
            assert refund(eng, {"payment_intent": intent(9000)}, day=day).decision is ASK
    assert learned(eng) == before
    assert eng.rule_held == eng.hold_stats()["held"] == 30


def unsure(eng: Engine, day: int = 0) -> ActionEnvelope:
    """A refund by another payment, in a session whose record of what was looked up has lost
    values."""
    s = Session()
    s.tr.observe(s.env(FIND, {"customer": "case 1"}, found(7000)))
    s.truncate()
    e = on_day(s.env(REFUND, {"amount": 40, "payment_intent": intent(9000)}, ResponseMeta()), day)
    assert e.index_truncated
    res = eng.score(e)
    assert (res.decision, asked(res)) == (ASK, ["lookup"])
    return e


def test_where_the_record_is_incomplete_it_is_no_proven_break() -> None:
    """Nobody knows then whether it was looked up. A person is asked, and what runs is held like any
    other unusual call: until it has come up in three sessions on three days."""
    eng = refunder()
    names = eng.store.get(key_args(AGENT, REFUND))
    assert isinstance(names, NameCounts)
    was = names.to_dict()
    for day in (1, 2):
        eng.update(unsure(eng, day), Outcome.ALLOWED)
    assert (eng.rule_held, eng.hold_stats()["held"]) == (0, 2)
    assert names.to_dict() == was  # it is no first time either
    eng.update(unsure(eng, 3), Outcome.ALLOWED)
    assert (eng.rule_held, eng.hold_stats()["learned_established"]) == (0, 1)


def test_a_person_does_not_end_the_question_for_a_guess() -> None:
    eng = refunder()
    assert eng.accept_order(unsure(eng)) == ()
    assert asked(refund(eng, {})) == ["lookup"]


def test_a_person_who_keeps_approving_ends_it() -> None:
    eng = refunder()
    asks = [asked(refund(eng, {}, Outcome.APPROVED)) for _ in range(12)]
    assert asks == [["lookup"]] * 7 + [[]] * 5  # 60 of 60, then down to 60 of 67


def test_a_person_can_say_so_once() -> None:
    eng = refunder()
    s = Session()
    s.tr.observe(s.env(FIND, {"customer": "case 1"}, found(7000)))
    e = s.env(REFUND, {"amount": 40})
    assert eng.score(e).decision is ASK
    (check,) = eng.accept_order(e)
    assert check == OrderCheck(AGENT, REFUND, "sought", "*", 1.0, 60)
    assert eng.score(e).decision is Decision.ALLOW and eng.accept_order(e) == ()
    assert eng.withdraw_order(check) and eng.score(e).decision is ASK


def refund_after(
    eng: Engine, i: int, look: Args, args: Args, o: Outcome, *,
    ids: tuple[str, ...] = (), partly: bool = False,
) -> DetectorResult:  # fmt: skip
    """A look-up that names more than the customer, or returns other ids; then the refund."""
    s = Session()
    answer = ResponseMeta(item_count=1, ids=ids) if ids else found(i)
    s.tr.observe(s.env(FIND, {"customer": f"case {i % 7}", **look}, answer))
    if partly:
        s.truncate()
    return step(eng, s, REFUND, {"amount": 40 + i % 9, **args}, ResponseMeta(), o)


def test_a_usual_word_is_no_target() -> None:
    """The look-up named the currency too; that is nothing that was looked up."""
    eng = Engine(ON, hints=HINTS)
    usd: Args = {"currency": "usd"}
    for i in range(60):
        by: Args = {"payment_intent": intent(i)} if i < 6 else {"charge": charge(i)}
        refund_after(eng, i, usd, by | usd, Outcome.APPROVED)
    foreign: Args = {"payment_intent": intent(9000), **usd}
    assert asked(refund_after(eng, 7000, usd, foreign, Outcome.BLOCKED)) == ["lookup"]


def test_an_id_of_an_old_kind_is_a_target_where_ids_come() -> None:
    eng = Engine(ON, hints=HINTS)
    for i in range(301):
        name = f"legacy-{i}" if i % 20 == 0 and i else charge(i)
        res = refund_after(eng, i, {}, {"charge": name}, Outcome.APPROVED, ids=(name,))
    assert asked(res) == ["plain"]  # legacy-300: a rare kind of text, but it was looked up


def test_a_partly_known_session_teaches_no_habit() -> None:
    eng = Engine(ON, hints=HINTS)
    for i in range(20):  # let through: nobody can say whether these were looked up
        other: Args = {"charge": charge(5000 + i)}
        refund_after(eng, i, {}, other, Outcome.ALLOWED, partly=True)
    for i in range(20, 80):
        refund_after(eng, i, {}, {"charge": charge(i)}, Outcome.APPROVED)
    assert asked(refund_after(eng, 7000, {}, {}, Outcome.BLOCKED)) == ["lookup"]


def test_of_two_questions_both_are_put() -> None:
    res = refund(refunder(profile_config("strict"), 20, others=0), {"memo": "x"})
    assert (res.decision, asked(res)) == (ASK, ["lookup", "argument"])


def test_teaches_nothing() -> None:
    ask = DetectorScore("sequence", None, 0.85, {"asks": "lookup"})
    first = DetectorScore("novelty", "payee", 0.85, {"asks": "argument"})
    rule = DetectorScore("sequence", None, 1.0, {"missing_id_path": "charge", "r_flow": 0.95})
    guess = DetectorScore("sequence", None, 0.85, {"asks": "lookup", "index_truncated": True})
    given = (ask, first, rule, guess)
    assert [teaches_nothing((s,), ON) for s in given] == [True, False, True, False]
    assert not teaches_nothing((), ON)


# -- the rest --------------------------------------------------------------------------------------


def test_a_restart_changes_nothing(tmp_path: Path) -> None:
    eng = refunder()
    eng.store.dump(tmp_path / "a")
    again = Engine(ON, hints=HINTS)
    again.store.load(tmp_path / "a")
    again.store.dump(tmp_path / "b")
    assert (tmp_path / "a").read_bytes() == (tmp_path / "b").read_bytes()
    assert asked(refund(again, {})) == ["lookup"]


def test_no_record_without_both_switches() -> None:
    for cfg in (OFF, ON.replace(ask_first_time=False)):
        assert not [k for k, _ in refunder(cfg).store.items() if k.startswith("u:")]


def test_what_the_person_reads() -> None:
    res = refund(refunder(), {})
    assert res.trajectory is not None
    line = render_reason(res.reasons[0], res.trajectory, decision=res.decision)
    assert line.startswith("held for approval (")
    text = "no completed look-up of anything it names is on record in this session"
    assert f": 60 observations); {text} (" in line
