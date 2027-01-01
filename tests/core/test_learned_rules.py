"""``Engine.learned_rules``: the order each agent keeps, as a report can tell it. A rule is listed
exactly while a call that breaks it is flagged for it, if it is kept in at least half of the
cases."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Iterable
from typing import Final

import pytest

from agentfw.core.config import EngineConfig, profile_config
from agentfw.core.detectors.sequence import LearnedRule, PrereqRecord
from agentfw.core.engine import Engine
from agentfw.core.envelope import ActionEnvelope, Decision, JsonValue, Outcome, ResponseMeta
from agentfw.core.hints import ToolHint
from agentfw.core.state import key_prereq
from tests.core.test_required_steps import (
    APPROVE,
    KINDS,
    LOOK,
    NOTE,
    ON,
    OTHERS,
    PAY,
    RING,
    TASKS,
    began_with_a_payment,
    paid,
    taught,
)
from tests.core.test_rule_block import charge
from tests.core.test_sequence_read import AGENT, PR, READ, WRITE, Args, Session, target
from tests.core.test_strict_context import step

HOLD: Final = profile_config("hold-fixed")
STRICT: Final = profile_config("strict")


def worked(cfg: EngineConfig, n: int, straight: int, hints: dict[str, ToolHint]) -> Engine:
    """``n`` approved sessions of a read and a write of the same charge and PR, then ``straight``
    writes with nothing before them."""
    eng = Engine(cfg, hints=hints)
    for i in range(n + straight):
        s = Session()
        args: Args = {"charge": charge(i), **target(i)}
        if i < n:
            step(eng, s, READ, args, ResponseMeta(ids=(charge(i),)), Outcome.APPROVED)
        step(eng, s, WRITE, args, ResponseMeta(), Outcome.APPROVED)
    return eng


def rule(check: str, name: str, kept: int, n: int) -> LearnedRule:
    return LearnedRule(AGENT, WRITE, check, name, kept / n, n)


def test_nothing_is_a_rule_before_it_is_proven() -> None:
    assert Engine(STRICT).learned_rules() == ()
    assert worked(STRICT, 19, 0, KINDS).learned_rules() == ()
    got = worked(STRICT, 40, 0, KINDS).learned_rules()  # the step: of a session's first call only
    assert [(r.check, r.score) for r in got] == [("flow", 1.0), ("prereq", 0.0), ("sought", 1.0)]
    assert worked(STRICT, 60, 20, KINDS).learned_rules() == ()  # kept in 60 of 80


@pytest.mark.parametrize("cfg", [EngineConfig(), HOLD])
def test_a_step_and_a_look_up(cfg: EngineConfig) -> None:
    # that an argument holds ids takes ten calls to see, so the first ten do not count
    want = (rule("flow", "charge", 90, 95), rule("prereq", READ, 100, 105))
    assert worked(cfg, 100, 5, KINDS).learned_rules() == want


def test_strict_also_counts_what_was_read() -> None:
    got = worked(STRICT, 100, 5, KINDS).learned_rules()
    assert [(r.check, r.name) for r in got] == [
        ("flow", "charge"),
        ("prereq", READ),
        ("read", "charge"),
        ("read", PR),
        ("sought", "*"),
    ]
    assert got[3:] == (rule("read", PR, 100, 105), rule("sought", "*", 100, 105))


def look_up(of: JsonValue) -> tuple[Args, ResponseMeta]:
    """A call of the read for this charge, and its answer, which names it."""
    return {"charge": of}, ResponseMeta(item_count=1, ids=(str(of),))


def after_look_ups(eng: Engine, sessions: Iterable[tuple[JsonValue, Args]]) -> Engine:
    """``eng`` after approved sessions that look up a charge and then write what stands beside
    it."""
    for charge_, args in sessions:
        s = Session()
        step(eng, s, READ, *look_up(charge_), Outcome.APPROVED)
        step(eng, s, WRITE, args, ResponseMeta(), Outcome.APPROVED)
    return eng


def flagged(eng: Engine, charge_: JsonValue, args: Args) -> bool:
    """Is a write of ``args`` stopped, or a person asked, after this look-up?"""
    s = Session()
    s.tr.observe(s.env(READ, *look_up(charge_)))
    return eng.score(s.env(WRITE, args)).decision is not Decision.ALLOW


def spread(kept: int, n: int) -> list[bool]:
    """In which of ``n`` sessions a rule is kept that is kept in ``kept`` of them, evenly."""
    return [(i + 1) * kept // n > i * kept // n for i in range(n)]


def looked_up_in(cfg: EngineConfig, kept: int, n: int) -> Engine:
    """The other sessions look up another charge than the one they write."""
    kept_in = enumerate(spread(kept, n))
    return after_look_ups(
        Engine(cfg), ((charge(i if yes else 5000 + i), {"charge": charge(i)}) for i, yes in kept_in)
    )


def listed(eng: Engine, check: str) -> list[LearnedRule]:
    return [r for r in eng.learned_rules() if r.check == check]


SOME, OTHER = charge(9000), charge(9001)


@pytest.mark.parametrize("cfg", [EngineConfig(), HOLD, STRICT])
@pytest.mark.parametrize(
    ("kept", "n"),
    [(100, 100), (93, 100), (88, 100), (84, 100), (60, 100), (24, 40), (12, 40), (25, 25)],
)
def test_a_look_up_is_listed_exactly_while_a_call_without_it_is_flagged(
    cfg: EngineConfig, kept: int, n: int
) -> None:
    """From which share on that is depends on the profile, and in the two named ones on whether the
    tool is still new to the agent."""
    eng = looked_up_in(cfg, kept, n)
    assert not flagged(eng, SOME, {"charge": SOME})
    got = listed(eng, "flow")
    assert bool(got) == flagged(eng, OTHER, {"charge": SOME})
    counted = spread(kept, n)[10:]
    assert got in ([], [rule("flow", "charge", sum(counted), len(counted))])


def test_what_is_looked_up_in_less_than_half_of_the_cases_is_no_rule() -> None:
    """The default engine learns its line from the agent. Where a look-up is often left out it is so
    low that the next such call is flagged as well."""
    eng = looked_up_in(EngineConfig(), 45, 100)
    assert flagged(eng, OTHER, {"charge": SOME}) and not listed(eng, "flow")


@pytest.mark.parametrize("cfg", [EngineConfig(), HOLD, STRICT])
def test_a_look_up_ends_when_the_argument_holds_no_ids_any_more(cfg: EngineConfig) -> None:
    """Of what kind an argument is, its last hundred values say. No look-up is asked for of a plain
    number, however often the ids before were looked up."""
    eng = looked_up_in(cfg, 60, 60)
    assert listed(eng, "flow")
    after_look_ups(eng, ((i, {"charge": i}) for i in range(70_000, 70_120)))
    assert not flagged(eng, 70_050, {"charge": 70_060}) and not listed(eng, "flow")


@pytest.mark.parametrize("cfg", [EngineConfig(), HOLD, STRICT])
@pytest.mark.parametrize(("kept", "n"), [(100, 100), (93, 100), (88, 100), (20, 20), (19, 19)])
def test_that_a_write_names_something_looked_up_is_listed_exactly_while_one_without_is_asked_about(
    cfg: EngineConfig, kept: int, n: int
) -> None:
    """Counted from the first call on where the tool is declared a write."""
    named = enumerate(spread(kept, n))
    eng = after_look_ups(
        Engine(cfg, hints={WRITE: ToolHint(kind="write")}),
        ((charge(i), {"charge": charge(i)} if yes else {}) for i, yes in named),
    )
    got = listed(eng, "sought")
    assert bool(got) == flagged(eng, SOME, {})
    assert got in ([], [rule("sought", "*", kept, n)])


@pytest.mark.parametrize("cfg", [EngineConfig(), HOLD, STRICT])
@pytest.mark.parametrize(
    ("written", "unknown"),
    [
        (SOME, False),
        (OTHER, False),  # this one was looked up
        ("CHARGE 9000", True),
        (4711, True),
        (123456789012345678, True),  # a text of these digits would have the form of an id
        (["CHARGE 9000", OTHER], True),
        (["CHARGE 9000", SOME], False),
    ],
)
def test_whether_a_missing_id_has_a_form_that_is_remembered(
    cfg: EngineConfig, written: JsonValue, unknown: bool
) -> None:
    """Where it has none, nobody can say that it was not looked up."""
    eng = looked_up_in(cfg, 20, 20)
    s = Session()
    s.tr.observe(s.env(READ, *look_up(OTHER)))
    path = "charge[]" if isinstance(written, list) else "charge"
    assert eng.unknown_form(s.env(WRITE, {"charge": written}), path) == unknown


def test_only_what_the_engine_would_hold_against_a_call() -> None:
    """Steps that need each other, and the order of a declared read, stop nothing."""
    long = tuple(RING) * 60
    assert len(taught(EngineConfig(), long, hints={}).learned_rules()) == 9
    assert taught(HOLD, long, hints={}).learned_rules() == ()
    before = [(WRITE, READ)] * 60
    assert [r.name for r in taught(HOLD, *before, hints={}).learned_rules()] == [WRITE]
    assert taught(HOLD, *before, hints=KINDS).learned_rules() == ()


def without(eng: Engine, step: str | None, tool: str, *before: str) -> tuple[float, object, object]:
    """What ``tool`` scores after ``before`` and everything that ever came before it but ``step``,
    the steps mined for it last; the step that is then named and, where a first call can be held to
    another share than the later ones, how often it comes first."""
    rec = eng.store.get(key_prereq(AGENT, tool))
    assert isinstance(rec, PrereqRecord)
    near = eng._sequence.prerequisites(AGENT, tool) - {tool}
    s = Session()
    for x in (*before, *sorted(rec.first.keys() - near - {step}), *sorted(near - {step})):
        s.observe(x, {})
    score, ev = eng._sequence._s_prereq(s.env(tool, {}))
    return score, ev["prereq_missing"], ev.get("r_prereq", 0.0)


def later(tool: str) -> tuple[str, ...]:
    """A first call of ``tool``, and enough others that none of the last four was that one."""
    return (tool, *OTHERS[:4])


ROUND: Final = (APPROVE, PAY) * 9
LENIENT: Final = ON.replace(lenient_reads=True)


@pytest.mark.parametrize("began", [0, 1, 3, 4, 10, 20])
@pytest.mark.parametrize("cfg", [ON, HOLD, ON.replace(seq_prereq_graded=False)])
def test_a_step_says_what_a_later_call_and_a_first_one_score_without_it(
    cfg: EngineConfig, began: int
) -> None:
    """Of twenty sessions so many begin with a payment that nobody approved. Every later one was
    approved, so a session's first payment is held to less than the others, or to nothing."""
    eng = began_with_a_payment(cfg, began)
    (r,) = (r for r in eng.learned_rules() if (r.tool_id, r.name) == (PAY, APPROVE))
    assert (r.check, r.score, r.n) == ("prereq", 180 / (180 + began), 180 + began)
    assert (r.first is None) == (began == 0)
    first = r.score if r.first is None else r.first
    graded = cfg.seq_prereq_graded  # else a step is required, by 1.0, or not
    a_later_one = (r.score if graded else 1.0, APPROVE, r.score)
    assert without(eng, APPROVE, PAY, *later(PAY)) == a_later_one
    a_first_one = (first if graded else 1.0, APPROVE, first) if first else (0.0, None, 0.0)
    assert without(eng, APPROVE, PAY) == a_first_one


@pytest.mark.parametrize("cfg", [EngineConfig(), HOLD])
def test_a_first_call_that_is_judged_like_the_others_is_not_told_apart(cfg: EngineConfig) -> None:
    """Nine sessions are too few to say how one begins, and without the switch nobody asks."""
    few = [(PAY, *(TASKS * 7))] * 9
    many = few * 3 if not cfg.seq_prereq_acyclic else few
    assert all(r.first is None for r in taught(cfg, *many, hints={}).learned_rules())


@pytest.mark.parametrize(
    ("cfg", "hints", "sessions"),
    [
        (ON, {}, [(PAY, *ROUND)] * began + [ROUND] * (20 - began)) for began in (0, 1, 2, 3, 10, 20)
    ]
    + [
        (ON, {}, [TASKS * 20] * 12),
        (ON, {}, [TASKS * 20] * 9),
        (ON.replace(seq_prereq_graded=False), {}, [(PAY, *ROUND)] * 3 + [ROUND] * 17),
        (LENIENT, KINDS, [(READ, WRITE) * 20] * 12),
        (LENIENT, KINDS, [(WRITE, *(READ, WRITE) * 20)] * 12),
        (EngineConfig(), {}, [TASKS * 20] * 9),
    ],
)  # fmt: skip
def test_a_step_is_listed_exactly_while_a_call_without_it_scores(
    cfg: EngineConfig, hints: dict[str, ToolHint], sessions: list[tuple[str, ...]]
) -> None:
    """Tools in turn: each has the others behind it, and how the sessions began says which of them
    really comes first."""
    eng = taught(cfg, *sessions, hints=hints)
    listed = {(r.tool_id, r.name) for r in eng.learned_rules()}
    scored = {
        (tool, step)
        for tool in {t for x in sessions for t in x}
        for step in eng._sequence.prerequisites(AGENT, tool)
        if without(eng, step, tool, *later(tool))[0] > 0.0 and not eng._sequence._any_order(tool)
    }
    assert listed == scored


@pytest.mark.parametrize("k", [3, 10])
def test_a_step_that_only_a_first_call_is_held_to_is_told_apart(k: int) -> None:
    """One approval for many payments: a later one without it scores nothing, and what counts is
    how many sessions began with it. A note comes before every payment."""
    eng = taught(HOLD, *[paid(k)] * 38, *[paid(k, approved=False)] * 2, hints={})
    got = [r for r in eng.learned_rules() if r.tool_id == PAY]
    assert got == [
        LearnedRule(AGENT, PAY, "prereq", APPROVE, 0.0, 40, first=0.95),
        LearnedRule(AGENT, PAY, "prereq", NOTE, 1.0, 40 * k),
    ]
    assert without(eng, APPROVE, PAY, *later(PAY))[0] == 0.0
    assert without(eng, APPROVE, PAY) == (0.95, APPROVE, 0.95)


def test_a_first_call_can_be_held_to_more_than_a_later_one() -> None:
    """Every session looks before its first payment, and nineteen of twenty later ones have a look
    right before them."""
    sessions = [(LOOK, *OTHERS[:4], PAY, *(LOOK, PAY) * 19)] * 20
    eng = taught(HOLD, *sessions, hints={})
    (r,) = (r for r in eng.learned_rules() if (r.tool_id, r.name) == (PAY, LOOK))
    assert (r.score, r.n, r.first) == (0.95, 400, 1.0)
    assert without(eng, LOOK, PAY) == (1.0, LOOK, 1.0)
    assert without(eng, LOOK, PAY, *later(PAY)) == (0.95, LOOK, 0.95)


@pytest.mark.parametrize("k", [1, 3, 10])
def test_what_a_first_call_is_held_to_is_listed_exactly_while_it_scores(k: int) -> None:
    """For every tool and every step that a session can have left out."""
    sessions = [paid(k)] * 38 + [paid(k, approved=False)] * 2
    eng = taught(HOLD, *sessions, hints={})
    listed = {
        (r.tool_id, r.name): r.score if r.first is None else r.first for r in eng.learned_rules()
    }
    tools = (APPROVE, NOTE, PAY)
    for tool in tools:
        for step_ in tools:
            s = Session()
            for x in tools:
                if x not in (tool, step_):
                    s.observe(x, {})
            score, ev = eng._sequence._s_prereq(s.env(tool, {}))
            assert score == pytest.approx(listed.get((tool, step_), 0.0))
            assert ev["prereq_missing"] == (step_ if score else None)


def test_every_agent_has_its_own() -> None:
    """Two agents use the same tools in opposite orders."""
    eng = Engine(EngineConfig())
    for _ in range(60):
        for agent, tools in (("first", (READ, WRITE)), ("second", (WRITE, READ))):
            s = Session()
            for tool in tools:
                e = dataclasses.replace(s.env(tool, {}), agent_id=agent)
                eng.score(e)
                eng.update(e, Outcome.APPROVED)
                s.tr.observe(e)
    assert [(r.agent_id, r.tool_id, r.name) for r in eng.learned_rules()] == [
        ("first", WRITE, READ),
        ("second", READ, WRITE),
    ]


def broken(check: str, args: Args) -> ActionEnvelope:
    """A write that breaks this rule and, as far as that can be, no other."""
    s = Session()
    if check != "prereq":
        s.observe(READ, {"charge": charge(9000), **target(9000)} | args)
    return s.env(WRITE, {"charge": charge(9000), **target(9000)})


@pytest.mark.parametrize("cfg", [HOLD, STRICT])
def test_a_call_that_breaks_a_listed_rule_scores_what_the_rule_says(cfg: EngineConfig) -> None:
    eng = worked(cfg, 100, 5, KINDS)
    other: dict[str, Args] = {"charge": {"charge": charge(1)}, PR: target(1)}
    for r in (r for r in eng.learned_rules() if r.check != "sought"):  # that one only asks
        e = broken(r.check, other.get(r.name, {}))
        parts = {name: (s, ev) for name, s, ev in eng._sequence._parts(e, eng._view(e))}
        score, evidence = parts[r.check]
        assert score == r.score and r.name in evidence.values() and r.n in evidence.values()


@pytest.mark.parametrize("cfg", [HOLD, STRICT])
def test_a_rule_a_person_ended_is_not_listed_until_it_is_back(cfg: EngineConfig) -> None:
    eng = worked(cfg, 100, 5, KINDS)
    rules = eng.learned_rules()
    ended = eng.accept_order(broken("prereq", {}))
    assert {(c.check, c.name) for c in ended} >= {(r.check, r.name) for r in rules}
    assert eng.learned_rules() == ()
    for c in ended:
        eng.withdraw_order(c)
    assert eng.learned_rules() == rules


def test_reading_them_moves_nothing() -> None:
    eng = worked(STRICT, 60, 0, KINDS)
    before = {k: copy.deepcopy(r.to_dict()) for k, r in eng.store.items()}
    eng.learned_rules()
    assert {k: r.to_dict() for k, r in eng.store.items()} == before
