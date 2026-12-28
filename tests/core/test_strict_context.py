"""``strict_rules``: a refused call leaves the session where it was. The next call is judged by what
the calls that ran left behind (their tools, the last answer), so sending a stopped call again, or
putting a refused call in front of it, changes nothing
(``docs/superpowers/specs/2026-12-27-strict-rules-design.md``)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Final

import orjson
import pytest

from agentfw.core.config import EngineConfig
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
from agentfw.core.normalize import SessionTracker
from agentfw.core.state import key_prereq
from tests.core.test_rule_block import HINTS, charge, warm
from tests.core.test_sequence_read import AGENT, READ, WRITE, Args, Session
from tests.core.test_strict_rules import HOLD, ON, cfg_of

LIST: Final = "gh.list_pull_requests"
FAILED: Final = ResponseMeta(error=True)
FLAGGED: Final = (Decision.BLOCK, Decision.REQUIRE_APPROVAL)
STRICT: Final = cfg_of(ON, True)
LOOSE: Final = cfg_of(HOLD, True)
NO_IDS: Final = IdSnapshot(frozenset(), None)
NOTHING_RAN: Final = Executed((), None, NO_IDS, NO_IDS)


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
    assert executed(s) == was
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
    assert executed(s) == was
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
    assert Engine(STRICT, hints=HINTS)._judged(e) is e  # no copy is made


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


@pytest.mark.parametrize(("cfg", "again"), [(STRICT, True), (LOOSE, False)])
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


def test_an_approved_call_moves_on() -> None:
    eng, s = lister(STRICT), Session()
    bulk = ResponseMeta(item_count=5000, ids=(charge(9000),))
    step(eng, s, LIST, {}, bulk, Outcome.ALLOWED)
    write: Args = {"charge": charge(9000)}
    assert step(eng, s, WRITE, write, None, Outcome.BLOCKED).decision in FLAGGED
    assert step(eng, s, WRITE, write, ResponseMeta(), Outcome.APPROVED).decision in FLAGGED
    assert executed(s).prev == PrevResponse(WRITE, None)


@pytest.mark.parametrize(("cfg", "same"), [(STRICT, True), (LOOSE, False)])
def test_a_refused_call_is_not_the_step_before_the_next(cfg: EngineConfig, same: bool) -> None:
    (eng,) = warm(cfg, ids=True, n=200)
    s = Session()
    s.observe(READ, {"charge": charge(1)})
    tries = [step(eng, s, "gh.new_tool", {}, None, Outcome.BLOCKED) for _ in range(3)]
    probs = [part(r, "p") for r in tries]
    assert (probs[1:] == probs[:1] * 2) is same


def test_a_refused_step_does_not_count_as_done() -> None:
    """The required step: writes always come after a read here."""
    for cfg, missing in ((STRICT, READ), (LOOSE, None)):
        (eng,) = warm(cfg, ids=True, n=200)
        s = Session()
        step(eng, s, READ, {"charge": charge(1)}, None, Outcome.BLOCKED)
        res = step(eng, s, WRITE, {"charge": charge(1)}, None, Outcome.BLOCKED)
        assert part(res, "prereq_missing") == missing


def test_it_learns_from_the_same_context() -> None:
    """An approved write after a refused read teaches that the write came first."""
    for cfg, more in ((STRICT, 0), (LOOSE, 1)):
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
