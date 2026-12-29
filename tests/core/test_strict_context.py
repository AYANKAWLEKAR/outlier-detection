"""``strict_rules`` and ``forget_refused``: a refused call leaves the session where it was. The next
call is judged by what the calls that ran left behind (their tools, the last answer), so sending a
stopped call again, or putting a refused call in front of it, changes nothing
(``docs/superpowers/specs/2026-12-27-strict-rules-design.md``)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Final

import orjson
import pytest

from agentfw.core.config import EngineConfig, profile_config
from agentfw.core.detectors.sequence import PrereqRecord
from agentfw.core.engine import Engine
from agentfw.core.envelope import (
    ActionEnvelope,
    Decision,
    DetectorResult,
    Executed,
    IdSnapshot,
    Outcome,
    PrevResponse,
    ResponseMeta,
)
from agentfw.core.hints import ToolHint
from agentfw.core.normalize import SessionTracker
from agentfw.core.render import render_reason
from agentfw.core.state import key_prereq
from tests.core.test_rule_block import HINTS, charge, warm
from tests.core.test_sequence_read import AGENT, READ, WRITE, Args, Session
from tests.core.test_strict_rules import HOLD, ON, cfg_of, on_day

LIST: Final = "gh.list_pull_requests"
FAILED: Final = ResponseMeta(error=True)
FLAGGED: Final = (Decision.BLOCK, Decision.REQUIRE_APPROVAL)
STRICT: Final = cfg_of(ON, True)
LOOSE: Final = cfg_of(HOLD, True)
FORGET: Final = LOOSE.replace(forget_refused=True)
PROFILES: Final = [profile_config("hold-fixed"), profile_config("strict")]
NO_IDS: Final = IdSnapshot(frozenset(), None)
NOTHING_RAN: Final = Executed((), None, NO_IDS, NO_IDS, frozenset())


def executed(s: Session) -> Executed:
    e = s.env(WRITE, {})
    assert e.executed is not None
    return e.executed


def step(
    eng: Engine, s: Session, tool: str, args: Args, rm: ResponseMeta | None, o: Outcome
) -> DetectorResult:
    """Score, teach and record one call."""
    e = s.env(tool, args, rm)
    res = eng.score(e)
    eng.update(e, o)
    s.tr.observe(e, o)
    return res


def part(res: DetectorResult, name: str) -> object:
    (hit,) = [x for x in res.per_detector if x.detector == "sequence"]
    return hit.evidence[name]


# -- what the session remembers --------------------------------------------------------------------


def test_a_refused_call_does_not_move_it() -> None:
    s = Session()
    s.tr.observe(s.env(LIST, {}, ResponseMeta(item_count=7)))
    was = executed(s)
    assert (was.tools, was.prev) == ((LIST,), PrevResponse(LIST, 7))
    for o in (Outcome.BLOCKED, Outcome.DENIED) * 4:  # more than the session's window of tools holds
        s.tr.observe(s.env(READ, {}, None), o)
    left = PrevResponse(LIST, 7, judged=True)  # a call was refused after it
    assert executed(s) == dataclasses.replace(was, prev=left)
    e = s.env(WRITE, {})  # what the other switches read is unchanged
    assert e.prior_tools == (READ,) * 4 and e.prev_response == PrevResponse(READ, None)


@pytest.mark.parametrize("rm", [None, FAILED, ResponseMeta(item_count=3)])
@pytest.mark.parametrize("o", [Outcome.ALLOWED, Outcome.APPROVED])
def test_a_call_that_ran_moves_it(rm: ResponseMeta | None, o: Outcome) -> None:
    """Also one that failed, or whose answer was not recorded: a log may hold no answers at all."""
    s = Session()
    s.tr.observe(s.env(LIST, {}, ResponseMeta(item_count=7)))
    s.tr.observe(s.env(READ, {}, rm), o)
    count = None if rm is None else rm.item_count
    assert executed(s).tools == (LIST, READ) and executed(s).prev == PrevResponse(READ, count)


def test_an_answer_recorded_for_a_refused_call_is_not_used() -> None:
    """A replay of a log that has the answer of a call the replay refuses."""
    s = Session()
    s.tr.observe(s.env(LIST, {}, ResponseMeta(item_count=7, ids=(charge(1),))), Outcome.DENIED)
    assert executed(s) == NOTHING_RAN


def test_a_refused_look_up_names_nothing() -> None:
    """A recorded stream can hold an answer for a call that was refused: nobody got it."""
    s = Session()
    args: Args = {"charge": charge(1)}
    for outcome, tools in (
        (Outcome.BLOCKED, set()),
        (Outcome.DENIED, set()),
        (Outcome.ALLOWED, {READ}),
    ):
        s.tr.observe(s.env(READ, args, ResponseMeta(item_count=1)), outcome)
        assert s.env(WRITE, args).named_by["charge"] == (frozenset(tools),)


def test_a_dump_keeps_it(tmp_path: Path) -> None:
    s = Session()
    s.tr.observe(s.env(LIST, {}, ResponseMeta(item_count=7, ids=(charge(1),))))
    s.tr.observe(s.env(READ, {}, None), Outcome.BLOCKED)
    was = executed(s)
    s.tr.dump(tmp_path / "t.jsonl")
    s.tr = SessionTracker.load(tmp_path / "t.jsonl")
    assert executed(s) == was and was.prev == PrevResponse(LIST, 7, judged=True)
    rec = orjson.loads((tmp_path / "t.jsonl").read_bytes())
    del rec["executed"]  # written before this was recorded: judged as it was then
    (tmp_path / "old.jsonl").write_bytes(orjson.dumps(rec))
    s.tr = SessionTracker.load(tmp_path / "old.jsonl")
    assert s.env(WRITE, {}).executed is None
    s.tr.observe(s.env(READ, {}, ResponseMeta(item_count=1)))
    assert s.env(WRITE, {}).executed is None  # and stays so for the rest of the session


def test_without_refused_calls_nothing_differs() -> None:
    s = Session()
    for tool, rm in ((LIST, None), (READ, FAILED), (READ, ResponseMeta(item_count=2))):
        s.tr.observe(s.env(tool, {"charge": charge(1)}, rm))
    e = s.env(WRITE, {"charge": charge(1)})
    assert e.executed is not None
    assert (e.executed.tools, e.executed.prev) == (e.prior_tools, e.prev_response)
    for cfg in (STRICT, FORGET):
        assert Engine(cfg, hints=HINTS)._judged(e) is e  # no copy is made


# -- the same call again ---------------------------------------------------------------------------


def lister(cfg: EngineConfig) -> Engine:
    """An agent that lists a few items and then writes."""
    eng = Engine(cfg, hints=HINTS)
    for i in range(150):
        s = Session()
        rows = ResponseMeta(item_count=8 + i % 5, ids=(charge(i),))
        step(eng, s, LIST, {}, rows, Outcome.APPROVED)
        step(eng, s, WRITE, {"charge": charge(i)}, ResponseMeta(), Outcome.APPROVED)
    return eng


@pytest.mark.parametrize(("cfg", "again"), [(STRICT, True), (FORGET, True), (LOOSE, False)])
def test_the_write_after_a_bulk_read_is_stopped_every_time(cfg: EngineConfig, again: bool) -> None:
    """The pattern of a data theft. The size of the read is judged on the call after it; without
    the switch the first try uses that up and the second one passes."""
    eng, s = lister(cfg), Session()
    bulk = ResponseMeta(item_count=5000, ids=(charge(9000),))
    step(eng, s, LIST, {}, bulk, Outcome.ALLOWED)
    write: Args = {"charge": charge(9000)}
    first, *more = (step(eng, s, WRITE, write, None, Outcome.BLOCKED) for _ in range(4))
    assert first.decision is Decision.BLOCK
    assert [r.decision in FLAGGED for r in more] == [again] * 3
    assert not any(map(asked, more))  # without a fixed threshold there is no line to ask at


def test_an_approved_call_moves_on() -> None:
    eng, s = lister(STRICT), Session()
    bulk = ResponseMeta(item_count=5000, ids=(charge(9000),))
    step(eng, s, LIST, {}, bulk, Outcome.ALLOWED)
    write: Args = {"charge": charge(9000)}
    assert step(eng, s, WRITE, write, None, Outcome.BLOCKED).decision in FLAGGED
    assert step(eng, s, WRITE, write, ResponseMeta(), Outcome.APPROVED).decision in FLAGGED
    assert executed(s).prev == PrevResponse(WRITE, None)


@pytest.mark.parametrize(("cfg", "same"), [(STRICT, True), (FORGET, True), (LOOSE, False)])
def test_a_refused_call_is_not_the_step_before_the_next(cfg: EngineConfig, same: bool) -> None:
    (eng,) = warm(cfg, ids=True, n=200)
    s = Session()
    s.observe(READ, {"charge": charge(1)})
    tries = [step(eng, s, "gh.new_tool", {}, None, Outcome.BLOCKED) for _ in range(3)]
    probs = [part(r, "p") for r in tries]
    assert (probs[1:] == probs[:1] * 2) is same


def test_a_refused_step_does_not_count_as_done() -> None:
    """The required step: writes always come after a read here."""
    for cfg, missing in ((STRICT, READ), (FORGET, READ), (LOOSE, None)):
        (eng,) = warm(cfg, ids=True, n=200)
        s = Session()
        step(eng, s, READ, {"charge": charge(1)}, None, Outcome.BLOCKED)
        res = step(eng, s, WRITE, {"charge": charge(1)}, None, Outcome.BLOCKED)
        assert part(res, "prereq_missing") == missing


def test_it_learns_from_the_same_context() -> None:
    """An approved write after a refused read teaches that the write came first."""
    for cfg, more in ((STRICT, 0), (FORGET, 0), (LOOSE, 1)):
        (eng,) = warm(cfg, ids=True, n=200)
        rec = eng.store.get(key_prereq(AGENT, WRITE))
        assert isinstance(rec, PrereqRecord)
        reads = rec.cnt[READ]
        s = Session()
        step(eng, s, READ, {"charge": charge(1)}, None, Outcome.BLOCKED)
        step(eng, s, WRITE, {"charge": charge(1)}, ResponseMeta(), Outcome.APPROVED)
        assert rec.cnt[READ] == reads + more


def test_a_hand_built_envelope_is_judged_as_before() -> None:
    e: ActionEnvelope = Session().env(WRITE, {})
    assert e.executed == NOTHING_RAN
    eng = Engine(STRICT, hints=HINTS)
    bare = dataclasses.replace(e, executed=None)
    assert eng._judged(bare) is bare


# -- one large answer ------------------------------------------------------------------------------

ROWS: Final = "crm.list"


def pager(cfg: EngineConfig) -> Engine:
    """Lists of 20 to 24 rows, five in a session."""
    eng = Engine(cfg, hints={ROWS: ToolHint(kind="read")})
    for i in range(60):
        s = Session()
        for _ in range(5):
            meta = ResponseMeta(item_count=20 + i % 5)
            step(eng, s, ROWS, {"page": 1}, meta, Outcome.APPROVED)
    return eng


def asked(res: DetectorResult) -> list[object]:
    return [p.evidence["asks"] for p in res.per_detector if "asks" in p.evidence]


def after_answers(*counts: int) -> Session:
    s = Session()
    for n in counts:
        s.tr.observe(s.env(ROWS, {"page": 1}, ResponseMeta(item_count=n)))
    return s


@pytest.mark.parametrize("cfg", PROFILES)
def test_one_large_answer_stops_a_call_and_then_only_asks(cfg: EngineConfig) -> None:
    """A refused call leaves the session where it was, with the large answer the last one. It would
    stop every call from then on, and nobody could say a word to it."""
    eng = pager(cfg)
    s, got = after_answers(22, 22, 22, 90_000), []
    for o in (Outcome.BLOCKED, Outcome.DENIED, Outcome.APPROVED, Outcome.ALLOWED):
        meta = None if o in (Outcome.BLOCKED, Outcome.DENIED) else ResponseMeta(item_count=22)
        res = step(eng, s, ROWS, {"page": 1}, meta, o)
        got.append((res.decision, asked(res)))
    ask = (Decision.REQUIRE_APPROVAL, ["answer"])
    assert got == [(Decision.BLOCK, []), ask, ask, (Decision.ALLOW, [])]


@pytest.mark.parametrize("on_record", [None, 22, 90_000])
def test_what_a_log_holds_for_a_refused_call_does_not_matter(on_record: int | None) -> None:
    """A log replayed with real blocks has answers of calls the engine refuses, and a page is often
    as long as the one before it."""
    eng, s = pager(profile_config("strict")), after_answers(22, 22, 22, 90_000)
    rm, got = None if on_record is None else ResponseMeta(item_count=on_record), []
    for _ in range(3):
        res = step(eng, s, ROWS, {"page": 1}, rm, Outcome.BLOCKED)
        got.append((res.decision, asked(res)))
    ask = (Decision.REQUIRE_APPROVAL, ["answer"])
    assert got == [(Decision.BLOCK, []), ask, ask]


def test_a_refused_call_does_not_hide_the_answer_before_it() -> None:
    """Nor does it make an ordinary answer worth a question."""
    eng = pager(profile_config("strict"))
    for n, refused, expected in (
        (90_000, False, Decision.BLOCK),
        (90_000, True, Decision.REQUIRE_APPROVAL),
        (22, True, Decision.ALLOW),
    ):
        s = after_answers(22, 22, 22, n)
        if refused:
            s.tr.observe(s.env(ROWS, {"page": 1}, None), Outcome.BLOCKED)
        assert eng.score(s.env(ROWS, {"page": 1}, None)).decision is expected


def test_an_answer_that_came_after_a_refused_call_is_judged_in_full() -> None:
    """What was refused before it has not been stopped by it."""
    eng, s = pager(profile_config("strict")), after_answers(22, 22, 22)
    s.tr.observe(s.env("crm.other", {}, None), Outcome.BLOCKED)
    s.tr.observe(s.env(ROWS, {"page": 1}, ResponseMeta(item_count=90_000)))
    res = eng.score(s.env(ROWS, {"page": 1}, None))
    assert (res.decision, asked(res)) == (Decision.BLOCK, [])


def test_large_answers_become_ordinary_in_a_share_of_the_days_sessions() -> None:
    """Three sessions on three days would be all that an attacker needs."""
    learned = []
    for large in (1, 12):
        eng = pager(profile_config("strict"))
        for day in range(1, 5):
            for i in range(20 + large):
                s = after_answers(22, 22, 22, 22 if i < 20 else 90_000)
                if i >= 20:
                    s.tr.observe(s.env(ROWS, {"page": 1}, None), Outcome.BLOCKED)
                e = on_day(s.env(ROWS, {"page": 1}, ResponseMeta(item_count=22)), day)
                assert asked(eng.score(e)) == (["answer"] if i >= 20 else [])
                eng.update(e, Outcome.ALLOWED)
        learned.append(eng.hold_stats()["learned_established"])
    assert learned[0] == 0 < learned[1]


def test_the_question_says_how_large_the_answer_was() -> None:
    eng = pager(profile_config("strict"))
    s = after_answers(22, 22, 22, 90_000)
    s.tr.observe(s.env(ROWS, {"page": 1}, None), Outcome.BLOCKED)
    res = eng.score(s.env(ROWS, {"page": 1}, None))
    assert res.trajectory is not None
    text = render_reason(res.reasons[0], res.trajectory, decision=res.decision)
    assert "the last answer held 90000 items, far more than usual" in text


def test_with_neither_switch_a_refused_call_is_the_last_one() -> None:
    eng = pager(profile_config("hold-fixed").replace(forget_refused=False))
    s = after_answers(22, 22, 22, 90_000)
    s.tr.observe(s.env(ROWS, {"page": 1}, None), Outcome.BLOCKED)
    assert asked(eng.score(s.env(ROWS, {"page": 1}, None))) == []
