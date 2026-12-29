"""``forget_refused``: a refused call leaves the session as it was. Without the switch it counts as
a step that was made, and a stopped call makes its own target known, so sending it again passes, and
so does a look-up of an id that does not exist: what failed makes no id known either
(``docs/decisions/020-opt-in-profiles.md``; ``test_strict_context`` for the steps)."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import orjson
import pytest

from agentfw.core.config import EngineConfig
from agentfw.core.detectors.sequence import FlowRecord
from agentfw.core.engine import Engine
from agentfw.core.envelope import Decision, Outcome, ResponseMeta
from agentfw.core.normalize import SessionTracker
from agentfw.core.state import key_flow
from tests.core.test_rule_block import HINTS, charge, warm
from tests.core.test_sequence_read import AGENT, READ, WRITE, Args, Session
from tests.core.test_strict_context import executed, step
from tests.core.test_strict_rules import FLAGGED

OFF: Final = EngineConfig(learn_flagged="hold", cal_fixed=0.95)
ON: Final = OFF.replace(forget_refused=True)
ANSWER: Final = ResponseMeta(item_count=1)
FOREIGN: Final[Args] = {"charge": charge(9002)}


def after_a_look_up() -> Session:
    s = Session()
    s.tr.observe(s.env(READ, {"charge": charge(9001)}, ANSWER))
    return s


def test_off_by_default() -> None:
    assert EngineConfig().forget_refused is False


def test_refused_next_to_a_ledger_that_remembers_them() -> None:
    """The artifact ledger knows the ids of every call, refused or not."""
    Engine(EngineConfig(forget_refused=True))
    with pytest.raises(ValueError, match="forget_refused.*flow_ledger"):
        Engine(EngineConfig(forget_refused=True, flow_ledger=True))


@pytest.mark.parametrize("refusal", [Outcome.BLOCKED, Outcome.DENIED])
def test_only_calls_that_ran_make_an_id_known(refusal: Outcome) -> None:
    s = after_a_look_up()
    assert executed(s).seen is s.env(WRITE, {}).session_ids_seen  # nothing refused: one set
    s.tr.observe(s.env(WRITE, FOREIGN, ResponseMeta(ids=(charge(7),))), refusal)
    assert [charge(i) in executed(s).seen for i in (9001, 9002, 7)] == [True, False, False]
    assert all(charge(i) in s.env(WRITE, {}).session_ids_seen for i in (9001, 9002, 7))
    s.tr.observe(s.env(READ, {"charge": charge(5)}, ResponseMeta(ids=(charge(6),))))
    assert [charge(i) in executed(s).seen for i in (9001, 9002, 5, 6)] == [True, False, True, True]


@pytest.mark.parametrize(("cfg", "again"), [(ON, True), (OFF, False)])
def test_a_stopped_call_is_stopped_again(cfg: EngineConfig, again: bool) -> None:
    (eng,) = warm(cfg, ids=True, n=200, broken=0)
    s = after_a_look_up()
    first, *more = (step(eng, s, WRITE, FOREIGN, None, Outcome.BLOCKED) for _ in range(4))
    assert first.decision in FLAGGED
    assert [r.decision in FLAGGED for r in more] == [again] * 3
    # a look-up is what makes it known
    step(eng, s, READ, FOREIGN, ANSWER, Outcome.ALLOWED)
    assert step(eng, s, WRITE, FOREIGN, ANSWER, Outcome.ALLOWED).decision is Decision.ALLOW


def test_another_refused_call_does_not_make_it_known_either() -> None:
    (eng,) = warm(ON, ids=True, n=200, broken=0)
    s = after_a_look_up()
    step(eng, s, READ, FOREIGN, None, Outcome.DENIED)
    assert step(eng, s, WRITE, FOREIGN, None, Outcome.BLOCKED).decision in FLAGGED


def test_nor_does_an_ordinary_call_in_between() -> None:
    (eng,) = warm(ON, ids=True, n=200, broken=0)
    s = after_a_look_up()
    for _ in range(2):
        assert step(eng, s, WRITE, FOREIGN, None, Outcome.BLOCKED).decision in FLAGGED
    step(eng, s, READ, {"charge": charge(9001)}, ANSWER, Outcome.ALLOWED)
    assert step(eng, s, WRITE, FOREIGN, None, Outcome.BLOCKED).decision in FLAGGED


FAILED: Final = ResponseMeta(ids=(charge(7),), error=True)


def test_a_failed_call_makes_no_id_known() -> None:
    s = after_a_look_up()
    s.tr.observe(s.env(READ, FOREIGN, FAILED))
    assert [charge(i) in executed(s).seen for i in (9001, 9002, 7)] == [True, False, False]
    assert all(charge(i) in s.env(WRITE, {}).session_ids_seen for i in (9001, 9002, 7))
    assert s.env(WRITE, {}).prior_tools == (READ, READ)  # a step all the same


@pytest.mark.parametrize(("cfg", "passes"), [(ON, False), (OFF, True)])
def test_a_look_up_that_failed_vouches_for_nothing(cfg: EngineConfig, passes: bool) -> None:
    (eng,) = warm(cfg, ids=True, n=200, broken=0)
    s = after_a_look_up()
    for _ in range(2):
        step(eng, s, READ, FOREIGN, FAILED, Outcome.ALLOWED)
        res = step(eng, s, WRITE, FOREIGN, None, Outcome.BLOCKED)
        assert (res.decision is Decision.ALLOW) is passes
        passes = passes or not cfg.forget_refused
    step(eng, s, READ, FOREIGN, ANSWER, Outcome.ALLOWED)  # the next try works
    assert step(eng, s, WRITE, FOREIGN, ANSWER, Outcome.ALLOWED).decision is Decision.ALLOW


def test_no_answer_is_not_a_failure() -> None:
    """A log without answers: every id a call named still counts."""
    s = after_a_look_up()
    s.tr.observe(s.env(READ, FOREIGN, None))
    assert charge(9002) in executed(s).seen


def test_a_refused_call_is_no_step() -> None:
    """What comes next is judged by the calls that ran."""
    (eng,) = warm(ON, ids=True, n=60)
    s = after_a_look_up()
    s.tr.observe(s.env(WRITE, FOREIGN, None), Outcome.BLOCKED)
    e, was = s.env(WRITE, {}), executed(s)
    judged = eng._judged(e)
    assert judged.session_ids_seen == was.seen
    assert (judged.prior_tools, judged.prev_response) == ((READ,), was.prev)
    assert e.prior_tools == (READ, WRITE)


def test_a_refused_approval_does_not_open_the_payment() -> None:
    """Asking for the approval of an absurd sum is enough to have it refused."""
    look, approve, pay = "bank.look", "bank.approve", "bank.pay"
    for cfg, passes in ((OFF, True), (ON, False)):
        eng = Engine(cfg, hints={})
        for i in range(120):
            s = Session()
            for tool in (look, approve, pay):
                step(eng, s, tool, {"amount": 40 + i % 60}, ANSWER, Outcome.APPROVED)
        s = Session()
        step(eng, s, look, {"amount": 40}, ANSWER, Outcome.ALLOWED)
        res = step(eng, s, approve, {"amount": 9_000_000}, None, Outcome.BLOCKED)
        assert res.decision is Decision.BLOCK
        res = step(eng, s, pay, {"amount": 40}, None, Outcome.BLOCKED)
        assert (res.decision is Decision.ALLOW) is passes


def test_without_refused_calls_no_copy_is_made() -> None:
    s = after_a_look_up()
    e = s.env(WRITE, FOREIGN)
    assert Engine(ON, hints=HINTS)._judged(e) is e


@pytest.mark.parametrize(("cfg", "known"), [(ON, 0), (OFF, 1)])
def test_an_approved_second_try_teaches_that_the_id_was_not_known(
    cfg: EngineConfig, known: int
) -> None:
    (eng,) = warm(cfg, ids=True, n=60)
    rec = eng.store.get(key_flow(AGENT, WRITE, "charge"))
    assert isinstance(rec, FlowRecord)
    was = (rec.present, rec.total)
    s = after_a_look_up()
    step(eng, s, WRITE, FOREIGN, None, Outcome.BLOCKED)
    step(eng, s, WRITE, FOREIGN, ANSWER, Outcome.APPROVED)
    assert (rec.present - was[0], rec.total - was[1]) == (known, 1)


def test_more_ids_than_fit_are_still_remembered() -> None:
    s = Session()
    s.tr = SessionTracker(max_ids=3)
    for i in range(10):
        s.tr.observe(s.env(READ, {"charge": charge(i)}, ANSWER))
    s.tr.observe(s.env(WRITE, FOREIGN, None), Outcome.BLOCKED)
    for i in range(10, 15):
        s.tr.observe(s.env(READ, {"charge": charge(i)}, ANSWER))
    seen = executed(s).seen
    assert all(charge(i) in seen for i in range(15)) and charge(9002) not in seen


def test_a_dump_keeps_it(tmp_path: Path) -> None:
    s = after_a_look_up()
    s.tr.dump(tmp_path / "clean.jsonl")  # nothing refused: there is nothing to say
    assert orjson.loads((tmp_path / "clean.jsonl").read_bytes())["executed"]["seen"] is None
    s.tr.observe(s.env(WRITE, FOREIGN, None), Outcome.BLOCKED)
    was = executed(s)
    s.tr.dump(tmp_path / "t.jsonl")
    s.tr = SessionTracker.load(tmp_path / "t.jsonl")
    assert executed(s) == was and charge(9002) not in executed(s).seen
    s.tr.observe(s.env(READ, {"charge": charge(5)}, ANSWER))
    assert charge(5) in executed(s).seen and charge(9002) not in executed(s).seen

    rec = orjson.loads((tmp_path / "t.jsonl").read_bytes())
    del rec["executed"]["seen"]  # written before this was recorded: judged as it was then
    (tmp_path / "old.jsonl").write_bytes(orjson.dumps(rec))
    s.tr = SessionTracker.load(tmp_path / "old.jsonl")
    assert executed(s).seen is s.env(WRITE, {}).session_ids_seen
