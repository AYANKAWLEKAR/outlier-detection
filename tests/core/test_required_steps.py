"""Which steps an agent's calls really require (``seq_prereq_acyclic``,
``docs/decisions/020-opt-in-profiles.md``)."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import pytest

from agentfw.core.config import EngineConfig, profile_config
from agentfw.core.detectors.sequence import PrereqRecord
from agentfw.core.engine import Engine
from agentfw.core.envelope import ActionEnvelope, Decision, Outcome, ResponseMeta
from agentfw.core.hints import ToolHint
from agentfw.core.normalize import SessionTracker
from agentfw.core.state import key_prereq
from tests.core.test_sequence_read import AGENT, READ, WRITE, Session
from tests.core.test_strict_context import LIST, part, step

OFF: Final = EngineConfig(learn_flagged="hold", cal_fixed=0.95)
ON: Final = OFF.replace(seq_prereq_acyclic=True)
RING: Final = ("crm.update_status", "crm.add_comment", "crm.set_owner")
KINDS: Final = {LIST: ToolHint(kind="read"), READ: ToolHint(kind="read"), WRITE: ToolHint("write")}


def taught(cfg: EngineConfig, *sessions: Sequence[str], hints: dict[str, ToolHint]) -> Engine:
    """An engine that learned these sessions; a call is its tool and nothing else."""
    eng = Engine(cfg, hints=hints)
    for tools in sessions:
        s = Session()
        for tool in tools:
            step(eng, s, tool, {}, ResponseMeta(), Outcome.APPROVED)
    return eng


def missing_first(eng: Engine, tool: str) -> object:
    """The step the engine says is missing when a session begins with ``tool``."""
    return part(eng.score(Session().env(tool, {})), "prereq_missing")


# -- steps that require each other -----------------------------------------------------------------


def test_off_by_default() -> None:
    assert EngineConfig().seq_prereq_acyclic is False


@pytest.mark.parametrize("n", [1, 2, 3])
def test_steps_that_need_each_other_are_no_requirement(n: int) -> None:
    """In long sessions each tool of a round has the others behind it. As requirements they would
    let no session begin: every one of them waits for another."""
    ring = RING[:n]
    long = tuple(ring) * 60
    for tool in ring:
        assert missing_first(taught(OFF, long, hints={}), tool) in ring
        assert missing_first(taught(ON, long, hints={}), tool) is None


def test_a_step_that_can_come_first_stays_required() -> None:
    for cfg in (OFF, ON):
        eng = taught(cfg, *[(READ, WRITE)] * 60, hints={})
        assert missing_first(eng, WRITE) == READ and missing_first(eng, READ) is None


def test_who_needs_a_round_without_being_in_it_goes_on_needing_it() -> None:
    a, b = RING[:2]
    eng = taught(ON, *[(*(a, b) * 10, WRITE), (*(b, a) * 10, WRITE)] * 30, hints={})
    assert [missing_first(eng, t) for t in (a, b)] == [None, None]
    assert missing_first(eng, WRITE) == RING[1]  # by name, the first of the two


@pytest.mark.parametrize("free", [False, True])
def test_a_round_through_a_declared_read(free: bool) -> None:
    """A read that comes after a write as often as before it. Where the order of a read stops
    nothing, a session can begin with the read, so the write goes on needing it."""
    eng = taught(ON.replace(lenient_reads=free), (READ, WRITE) * 60, hints=KINDS)
    assert missing_first(eng, WRITE) == (READ if free else None)


def test_a_round_of_six_steps_can_begin_anywhere() -> None:
    """A step has only the four before it behind it: the round closes through other steps."""
    steps = tuple(f"crm.step{i}" for i in range(6))
    eng = taught(ON, steps * 60, hints={})
    assert [missing_first(eng, t) for t in steps] == [None] * 6


# -- which of them really comes first --------------------------------------------------------------

LOOK, APPROVE, PAY = "bank.look", "bank.approve", "bank.pay"
TASKS: Final = (LOOK, APPROVE, PAY)


@pytest.mark.parametrize("tasks", [1, 10, 20, 60])
def test_many_tasks_in_a_session_do_not_hide_what_comes_first(tasks: int) -> None:
    """From the second task on each step has the others behind it. The first use in each session
    shows that the approval comes before the payment, and not the other way round."""
    eng = taught(ON, *[TASKS * tasks] * max(10, 60 // tasks), hints={})
    assert missing_first(eng, PAY) == APPROVE
    assert missing_first(eng, APPROVE) == LOOK
    assert missing_first(eng, LOOK) is None


@pytest.mark.parametrize("tasks", [2, 10, 20, 40])
def test_a_session_can_begin_a_round_that_has_a_read_in_it(tasks: int) -> None:
    """From the second task on an approval has the last task's look and payment behind it. The look
    itself needs nothing first (``lenient_reads``), so it is not the round that shows it: that no
    session's first approval has them does."""
    kinds = {LOOK: ToolHint("read"), APPROVE: ToolHint("write"), PAY: ToolHint("write")}
    eng = taught(ON.replace(lenient_reads=True), *[(APPROVE, LOOK, PAY) * tasks] * 40, hints=kinds)
    assert missing_first(eng, APPROVE) is None
    s = Session()
    step(eng, s, LOOK, {}, ResponseMeta(), Outcome.APPROVED)
    assert part(eng.score(s.env(PAY, {})), "prereq_missing") == APPROVE  # not to be left out


def test_only_the_first_use_in_a_session_goes_by_the_first_uses() -> None:
    """Most sessions begin with a merge that nothing was read for. Later merges have a read behind
    them, and one without it is stopped as before."""
    eng = taught(ON.replace(lenient_reads=True), *[(WRITE, *(READ, WRITE) * 20)] * 12, hints=KINDS)
    s = Session()
    assert part(eng.score(s.env(WRITE, {})), "prereq_missing") is None
    for tool in (WRITE, *("x.a", "x.b", "x.c", "x.d")):
        step(eng, s, tool, {}, ResponseMeta(), Outcome.DENIED)
    assert part(eng.score(s.env(WRITE, {})), "prereq_missing") is None  # none has run yet
    for tool in (WRITE, *("x.a", "x.b", "x.c", "x.d")):
        step(eng, s, tool, {}, ResponseMeta(), Outcome.APPROVED)
    assert part(eng.score(s.env(WRITE, {})), "prereq_missing") == READ


def test_a_call_that_may_not_be_the_first_is_stopped_as_before() -> None:
    """What the session ran before is not known: it was continued from an older dump, or somebody
    built the call by hand."""
    eng = taught(ON.replace(lenient_reads=True), *[(WRITE, *(READ, WRITE) * 20)] * 12, hints=KINDS)
    e = Session().env(WRITE, {})
    assert e.executed is not None
    for executed in (dataclasses.replace(e.executed, used=None), None):
        res = eng.score(dataclasses.replace(e, executed=executed))
        assert part(res, "prereq_missing") == READ


OTHERS = tuple(f"x.{c}" for c in "abcdefgh")


def nine_tasks(*steps: str) -> tuple[str, ...]:
    """``steps`` nine times, each with other work before it, so that they are in no round."""
    return tuple(t for i in range(9) for t in (*OTHERS[i:], *OTHERS[:i], *steps))


def began_with_a_payment(cfg: EngineConfig, k: int) -> Engine:
    """Of twenty sessions ``k`` began with a payment that nobody had approved. The nine payments
    that follow in each have an approval behind them."""
    rest = nine_tasks(APPROVE, PAY)
    return taught(cfg, *[(PAY, *rest)] * k, *[rest] * (20 - k), hints={})


@pytest.mark.parametrize(
    ("began", "share", "decision"),
    [
        (0, 1.0, Decision.BLOCK),
        (1, 0.95, Decision.BLOCK),
        (3, 0.85, Decision.REQUIRE_APPROVAL),
        (4, 0.8, Decision.ALLOW),
        (10, 0.5, Decision.ALLOW),
        (20, 0.0, Decision.ALLOW),
    ],
)
def test_a_first_use_goes_by_how_the_sessions_began(
    began: int, share: float, decision: Decision
) -> None:
    """The approval that all the later payments have says nothing about a session's first one. It
    is as unusual as few sessions began without: stopped at one of twenty, a question at three."""
    eng = began_with_a_payment(ON, began)
    e = Session().env(PAY, {})
    s, ev = eng._sequence._s_prereq(e)
    assert s == pytest.approx(share) and ev["prereq_missing"] == (APPROVE if share else None)
    assert eng.score(e).decision is decision
    off = began_with_a_payment(OFF, began)._sequence._s_prereq(e)[0]
    assert off == pytest.approx(180 / (180 + began))  # as rare as among all payments


@pytest.mark.parametrize(("began", "needed"), [(1, True), (2, True), (3, False), (10, False)])
def test_in_a_round_only_what_nearly_all_sessions_had_first_is_required(
    began: int, needed: bool
) -> None:
    """Approvals and payments in turn: each has the other behind it, and only how the sessions
    began says which of the two comes first."""
    rest = (APPROVE, PAY) * 9
    eng = taught(ON, *[(PAY, *rest)] * began, *[rest] * (20 - began), hints={})
    assert missing_first(eng, PAY) == (APPROVE if needed else None)


def test_a_later_use_goes_by_all_uses() -> None:
    eng, s = began_with_a_payment(ON, 1), Session()
    for tool in (PAY, *OTHERS):
        step(eng, s, tool, {}, ResponseMeta(), Outcome.APPROVED)
    rec = eng.store.get(key_prereq(AGENT, PAY))
    assert isinstance(rec, PrereqRecord)
    score, ev = eng._sequence._s_prereq(s.env(PAY, {}))
    assert (score, ev["prereq_missing"]) == (rec.cnt[APPROVE] / rec.n_y, APPROVE)
    assert score > 0.98


def test_a_first_use_is_never_judged_harder_than_the_others() -> None:
    """Every session looks first, but not always shortly before its first payment."""
    eng = taught(ON, *[(LOOK, *OTHERS, PAY, *(LOOK, PAY) * 14)] * 12, hints={})
    assert eng._sequence._s_prereq(Session().env(PAY, {}))[0] == pytest.approx(14 / 15)


def test_the_step_that_counts_is_the_one_named() -> None:
    """Half of the sessions began without the one, one in twenty without the other."""
    for usual, rare in ((APPROVE, LOOK), (LOOK, APPROVE)):
        rest = nine_tasks(usual, rare, PAY)
        first = [(usual, PAY)] * 9 + [(PAY,)] + [(usual, rare, PAY)] * 10
        eng = taught(ON, *[(*x, *rest) for x in first], hints={})
        for ran, named, share in (((), usual, 0.95), ((usual,), rare, 0.5)):
            s = Session()
            for tool in ran:
                s.observe(tool, {})
            score, ev = eng._sequence._s_prereq(s.env(PAY, {}))
            assert ev["prereq_missing"] == named and score == pytest.approx(share)


@pytest.mark.parametrize(("began", "score"), [(1, 1.0), (2, 1.0), (3, 0.0)])
def test_without_shares_a_step_is_required_or_not(began: int, score: float) -> None:
    """``seq_prereq_graded`` off (the first form of the rule): 1.0 for any step that
    ``prereq_rate`` of the uses had before them, of a session's first use among the first ones."""
    eng = began_with_a_payment(ON.replace(seq_prereq_graded=False), began)
    assert eng._sequence._s_prereq(Session().env(PAY, {}))[0] == score


def test_a_new_way_to_begin_is_learned() -> None:
    """From one day on three of ten sessions begin with a payment. Every later payment still has an
    approval behind it, so by the share of all payments they would be stopped for ever."""
    stopped, rest = {}, nine_tasks(APPROVE, PAY)
    for cfg in (ON, OFF):
        eng = taught(cfg, *[rest] * 40, hints={})
        days = []
        for _ in range(12):
            flagged = 0
            for i in range(10):
                s = Session()
                if i < 3:
                    res = step(eng, s, PAY, {}, ResponseMeta(), Outcome.APPROVED)
                    flagged += res.decision is not Decision.ALLOW
                for tool in rest:
                    step(eng, s, tool, {}, ResponseMeta(), Outcome.APPROVED)
            days.append(flagged)
        stopped[cfg] = days
    assert stopped[OFF] == [3] * 12
    assert stopped[ON][0] == 3 and stopped[ON][-7:] == [0] * 7


def test_it_takes_ten_sessions_to_show() -> None:
    """Fewer can begin the same way by chance."""
    for n, first in ((9, None), (10, APPROVE)):
        assert missing_first(taught(ON, *[TASKS * 20] * n, hints={}), PAY) == first


def test_rounds_that_begin_anywhere_stay_free() -> None:
    rounds = [(RING[i % 3 :] + RING[: i % 3]) * 20 for i in range(30)]
    eng = taught(ON, *rounds, hints={})
    assert [missing_first(eng, t) for t in RING] == [None] * 3


def test_only_what_ran_shows_what_comes_first() -> None:
    """A payment that was refused is not the session's first one."""
    eng = Engine(ON, hints={})
    for _ in range(12):
        s = Session()
        step(eng, s, PAY, {}, None, Outcome.BLOCKED)
        for tool in TASKS * 20:
            step(eng, s, tool, {}, ResponseMeta(), Outcome.APPROVED)
    rec = eng.store.get(key_prereq(AGENT, PAY))
    assert isinstance(rec, PrereqRecord)
    assert (rec.first_n, rec.first) == (12, {LOOK: 12, APPROVE: 12})


def test_what_ran_in_a_session_survives_a_restart(tmp_path: Path) -> None:
    s = Session()
    for tool in ("x.a", "x.b", "x.c", "x.d", "x.e", "x.f"):  # more than the last four
        s.observe(tool, {})
    s.tr.observe(s.env("x.refused", {}, None), Outcome.DENIED)
    s.tr.dump(tmp_path / "t.jsonl")
    s.tr = SessionTracker.load(tmp_path / "t.jsonl")
    ran = s.env(PAY, {}).executed
    assert ran is not None and ran.used == frozenset(f"x.{c}" for c in "abcdef")


def test_a_session_whose_beginning_is_unknown_shows_nothing() -> None:
    """Continued from an older dump: which tools it ran before the last four was not written."""
    eng = Engine(ON, hints={})
    s = Session()
    e = s.env(PAY, {})
    assert e.executed is not None
    eng.update(
        dataclasses.replace(e, executed=dataclasses.replace(e.executed, used=None)),
        Outcome.APPROVED,
    )
    rec = eng.store.get(key_prereq(AGENT, PAY))
    assert isinstance(rec, PrereqRecord) and (rec.n_y, rec.first_n) == (1, 0)


def test_the_record_says_nothing_of_it_while_the_switch_is_off(tmp_path: Path) -> None:
    kept = {}
    for cfg in (OFF, ON):
        eng = taught(cfg, *[TASKS * 20] * 12, hints={})
        eng.store.dump(tmp_path / "s")
        again = Engine(cfg)
        again.store.load(tmp_path / "s")
        assert missing_first(again, PAY) == missing_first(eng, PAY) != None  # noqa: E711
        rec = eng.store.get(key_prereq(AGENT, PAY))
        assert isinstance(rec, PrereqRecord)
        kept[cfg] = rec.to_dict().keys() & {"first_n", "first"}
    assert kept == {OFF: set(), ON: {"first_n", "first"}}


# -- what every session does once before it uses a tool --------------------------------------------

HOLD: Final = profile_config("hold-fixed")
NOTE: Final = "bank.note"


def paid(k: int, *, approved: bool = True) -> tuple[str, ...]:
    """A session with ``k`` payments, each with a note before it, and one approval or none."""
    return (NOTE, *[APPROVE] * approved, PAY, *(NOTE, PAY) * (k - 1))


def first_payment(*before: str) -> ActionEnvelope:
    """The first payment of a session, after these calls."""
    s = Session()
    for tool in before:
        s.observe(tool, {})
    return s.env(PAY, {})


def held_to(eng: Engine, *before: str) -> tuple[float, object]:
    """What a session's first payment scores after these calls, and the step it lacks."""
    seq = eng._sequence
    score, ev = seq._s_prereq(first_payment(*before), seq._off(AGENT))
    return score, ev["prereq_missing"]


@pytest.mark.parametrize("k", [1, 3, 5, 10, 20])
@pytest.mark.parametrize("cfg", [HOLD, profile_config("strict")])
def test_one_approval_for_many_payments_is_required(cfg: EngineConfig, k: int) -> None:
    """Most payments have no approval among the four calls before them. That every session had one
    before its first payment says all the same that it comes first."""
    eng = taught(cfg, *[paid(k)] * 30, hints={})
    assert held_to(eng, NOTE) == (1.0, APPROVE)
    assert eng.score(first_payment(NOTE)).decision is Decision.BLOCK
    assert held_to(eng, APPROVE, NOTE) == (0.0, None)


@pytest.mark.parametrize(
    ("n", "without", "score"),
    [(19, 0, 0.0), (20, 0, 1.0), (20, 1, 0.95), (20, 2, 0.0), (40, 2, 0.95), (40, 3, 0.0)],
)
def test_it_takes_twenty_sessions_and_nearly_all_of_them(
    n: int, without: int, score: float
) -> None:
    """As many as a look-up takes, and the share from which on a call is stopped."""
    sessions = [paid(10, approved=i >= without) for i in range(n)]
    assert held_to(taught(HOLD, *sessions, hints={}), NOTE)[0] == pytest.approx(score)


def test_it_may_have_run_long_before() -> None:
    eng = taught(HOLD, *[paid(10)] * 30, hints={})
    assert held_to(eng, APPROVE, *OTHERS, NOTE) == (0.0, None)


@pytest.mark.parametrize("ran", [False, True])
def test_only_a_first_payment_is_held_to_it(ran: bool) -> None:
    """In most sessions the later ones have no approval right before them either. One that was
    refused was no payment."""
    eng, s = taught(HOLD, *[paid(10)] * 30, hints={}), Session()
    s.observe(NOTE, {})
    s.tr.observe(s.env(PAY, {}), Outcome.ALLOWED if ran else Outcome.BLOCKED)
    s.observe(NOTE, {})
    missing = eng._sequence._s_prereq(eng._judged(s.env(PAY, {})))[1]["prereq_missing"]
    assert missing == (None if ran else APPROVE)


def test_an_approval_that_was_refused_is_none() -> None:
    eng, s = taught(HOLD, *[paid(10)] * 30, hints={}), Session()
    s.tr.observe(s.env(APPROVE, {}), Outcome.DENIED)
    s.observe(NOTE, {})
    assert eng._sequence._s_prereq(s.env(PAY, {}))[1]["prereq_missing"] == APPROVE


@pytest.mark.parametrize(("known", "takes"), [(30, 2), (100, 6), (400, 22)])
def test_so_many_approved_payments_end_it(known: int, takes: int) -> None:
    """One in twenty of all sessions: a person who approves a new way of working can also end the
    check at once (``Engine.accept_order``)."""
    eng = taught(HOLD, *[paid(10)] * known, hints={})
    n = 0
    while held_to(eng, NOTE)[0] > 0.0:
        s = Session()
        for tool in paid(10, approved=False):
            step(eng, s, tool, {}, ResponseMeta(), Outcome.APPROVED)
        n += 1
    assert n == takes


def test_a_person_can_end_it_and_bring_it_back() -> None:
    """Meanwhile it learns nothing: brought back, it protects as before."""
    eng = taught(HOLD, *[paid(10)] * 30, hints={})
    (check,) = eng.accept_order(first_payment(NOTE))
    assert (check.check, check.name, check.score) == ("prereq", APPROVE, 1.0)
    assert held_to(eng, NOTE) == (0.0, None)
    for _ in range(10):
        s = Session()
        for tool in paid(10, approved=False):
            res = step(eng, s, tool, {}, ResponseMeta(), Outcome.ALLOWED)
            assert res.decision is Decision.ALLOW
    eng.withdraw_order(check)
    assert held_to(eng, NOTE) == (1.0, APPROVE)


def test_of_two_steps_the_first_by_name_is_named() -> None:
    """One is among the last four calls of nearly every payment, the other is not."""
    for far, near in ((LOOK, NOTE), (NOTE, LOOK)):
        eng = taught(HOLD, *[(far, *(near, PAY) * 10)] * 30, hints={})
        assert held_to(eng) == (1.0, LOOK)
        assert held_to(eng, LOOK) == (1.0, NOTE)


def test_a_first_read_without_it_only_adds_to_a_burst() -> None:
    """The order of a declared read stops nothing (``lenient_reads``)."""
    hints = {PAY: ToolHint(kind="read")}
    eng = taught(HOLD, *[paid(10)] * 30, hints=hints)
    res = eng.score(first_payment(NOTE))
    assert part(res, "prereq_missing") == APPROVE and res.decision is Decision.ALLOW


@pytest.mark.parametrize(
    "off",
    [
        ON,
        HOLD.replace(learn_per_call=False),
        HOLD.replace(seq_prereq_acyclic=False),
        ON.replace(cal_fixed=None, learn_per_call=True),
    ],
)
def test_the_profiles_ask_for_it_and_nobody_else(off: EngineConfig) -> None:
    assert held_to(taught(off, *[paid(10)] * 30, hints={}), NOTE)[1] != APPROVE


def test_of_a_session_from_before_it_is_not_known_what_it_did() -> None:
    eng = taught(HOLD, *[paid(10)] * 30, hints={})
    e = first_payment(NOTE)
    assert e.executed is not None
    e = dataclasses.replace(e, executed=dataclasses.replace(e.executed, used=None))
    assert eng._sequence._s_prereq(e)[0] == 0.0


def test_without_shares_it_is_required_by_one() -> None:
    graded = HOLD.replace(seq_prereq_graded=False)
    sessions = [paid(10, approved=i > 0) for i in range(20)]
    assert held_to(taught(graded, *sessions, hints={}), NOTE) == (1.0, APPROVE)
