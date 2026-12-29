"""``strict_rules``: a call cannot vouch for its own target. An id counts as looked up when a
completed call returned it without having been given it, or when a completed call of another tool,
not a declared write, named it. Sending a refused call again therefore breaks the lookup rule
again (``docs/superpowers/specs/2026-12-27-strict-rules-design.md``)."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from pathlib import Path
from typing import Final

import orjson
import pytest

from agentfw.core.config import EngineConfig
from agentfw.core.detectors.sequence import SequenceDetector, ToolKindRecord
from agentfw.core.engine import ALL_DETECTORS, KNOWN_DETECTORS, Engine
from agentfw.core.envelope import ActionEnvelope, Decision, Outcome, ResponseMeta
from agentfw.core.hints import ToolHint
from agentfw.core.normalize import SessionTracker
from agentfw.core.state import key_flow, key_kind
from agentfw.core.trajectory.rule_block import broken_rule
from tests.core.test_rule_block import HINTS, charge, warm
from tests.core.test_sequence_read import AGENT, READ, WRITE, Args, Session
from tests.core.test_strict_rules import HOLD, ON, cfg_of, counts

OTHER: Final = "gh.close_pull_request"  # a second write
LIST: Final = "gh.list_pull_requests"
A: Final = charge(9002)
B: Final = charge(9003)
TARGET: Final[Args] = {"charge": A}
ECHO: Final = ResponseMeta(ids=(A,))
KINDS: Final = HINTS | {OTHER: ToolHint(kind="write"), LIST: ToolHint(kind="read")}
STRICT: Final = cfg_of(ON, True)  # the lookup rule alone
LOOSE: Final = cfg_of(HOLD, True)


def run(eng: Engine, s: Session, tool: str, args: Args, rm: ResponseMeta | None, o: Outcome) -> str:
    """Score, teach and record one call; the rule it broke, or ``""``."""
    e = s.env(tool, args, rm)
    res = eng.score(e)
    eng.update(e, o)
    s.tr.observe(e)
    return broken_rule(res.per_detector, eng.cfg) or ""


def ready(cfg: EngineConfig, hints: dict[str, ToolHint] = KINDS) -> Engine:
    (eng,) = warm(cfg, ids=True)
    eng.hints = eng._sequence._hints = hints  # the same history, more tools declared
    return eng


def test_vital_signs_change_no_decision_in_a_partly_known_session() -> None:
    """They are reported and never fused, here neither: the same call sent again and again."""
    got = []
    for enabled in (ALL_DETECTORS, KNOWN_DETECTORS):
        eng = Engine(cfg_of(ON, True, cal_fixed=0.95), hints=KINDS, enabled=enabled)
        for i in range(200):
            s = Session()
            for tool in (READ, WRITE):
                run(eng, s, tool, {"charge": charge(i)}, ResponseMeta(), Outcome.APPROVED)
        s = Session()
        s.observe(READ, {"charge": charge(5)})
        s.truncate()
        row = []
        for _ in range(5):
            e = s.env(WRITE, TARGET)
            res = eng.score(e)
            row.append((res.decision, res.fused_score))
            eng.update(e, Outcome.BLOCKED)
            s.tr.observe(e, Outcome.BLOCKED)
        got.append(row)
    assert got[0] == got[1] and got[0][0][0] is Decision.REQUIRE_APPROVAL


# -- what the session remembers --------------------------------------------------------------------


def test_a_call_that_is_let_through_is_not_said_to_break_a_rule() -> None:
    """Where a session's record has lost ids, that nobody looked this one up is a guess. Without
    room for a question it stops nothing."""
    cfg = STRICT.replace(cal_fixed=0.95, gate_flow_rate=0.95, prereq_rate=0.95)
    for room, decision, name in (
        (0.1, Decision.REQUIRE_APPROVAL, "charge"),
        (0.0, Decision.ALLOW, None),
    ):
        eng = ready(cfg.replace(cal_delta=room))
        s = Session()
        s.observe(READ, {"charge": charge(5)})
        s.truncate()
        res = eng.score(s.env(WRITE, TARGET))
        assert res.decision is decision
        assert [r.missing_id_path for r in res.reasons if r.detector == "sequence"] == [name]


NUMBER: Final = 9912837465


def order(eng: Engine, e: ActionEnvelope) -> list[object]:
    (hit,) = (d for d in eng.score(e).per_detector if d.detector == "sequence")
    return [hit.score, hit.evidence["missing_id_path"]]


@pytest.mark.parametrize("cfg", [EngineConfig(), LOOSE, STRICT])
def test_a_target_sent_as_a_number_is_looked_up_like_any_other(cfg: EngineConfig) -> None:
    """An API that takes ``"destination": "9912837465"`` often takes the bare number as well."""
    eng = ready(cfg)
    s = Session()
    s.observe(READ, {"charge": charge(5)})
    forms: list[Args] = [{"charge": NUMBER}, {"charge": str(NUMBER)}, {"charge": float(NUMBER)}]
    for form in forms:
        assert order(eng, s.env(WRITE, form)) == [pytest.approx(87 / 90), "charge"]
    if cfg is not STRICT:
        return  # these two know only what looks like an id
    for named in forms:  # one call named it, in either form
        s = Session()
        s.observe(READ, named)
        for form in forms:
            assert order(eng, s.env(WRITE, form))[1] is None


def returned(s: Session) -> set[str]:
    e = s.env(WRITE, {})
    assert e.executed is not None
    return {v for v in (A, B) if v in e.executed.returned}


def test_an_id_the_call_was_given_is_not_one_it_returned() -> None:
    s = Session()
    s.tr.observe(s.env(WRITE, TARGET, ResponseMeta(ids=(A, B))))
    assert returned(s) == {B}
    assert A in s.env(WRITE, {}).session_ids_seen  # what the other switches read is unchanged
    s.tr.observe(s.env(LIST, {}, ResponseMeta(ids=(A,))))
    assert returned(s) == {A, B}


@pytest.mark.parametrize("own", ["4711", 4711, "ACME-WEST"])
def test_nor_one_it_was_given_in_any_other_form(own: str | int) -> None:
    """An answer can list ids that the normalizer does not take for ids in an argument."""
    s = Session()
    s.tr.observe(s.env(WRITE, {"account": own}, ResponseMeta(ids=(str(own), "4712"))))
    e = s.env(WRITE, {})
    assert e.executed is not None
    assert [x in e.executed.returned for x in (str(own), "4712")] == [False, True]


@pytest.mark.parametrize("rm", [None, ResponseMeta(ids=(A,), error=True)])
def test_a_call_without_a_good_answer_returns_nothing(rm: ResponseMeta | None) -> None:
    s = Session()
    s.tr.observe(s.env(LIST, {}, rm))
    assert returned(s) == set()


def test_more_ids_than_fit_are_still_remembered() -> None:
    s = Session()
    s.tr = SessionTracker(max_ids=50)
    for i in range(0, 200, 20):
        s.tr.observe(s.env(LIST, {}, ResponseMeta(ids=tuple(charge(j) for j in range(i, i + 20)))))
    e = s.env(WRITE, {})
    assert e.executed is not None and len(e.executed.returned.exact) == 50
    assert all(charge(j) in e.executed.returned for j in range(200))
    assert sum(charge(j) in e.executed.returned for j in range(10_000, 11_000)) < 50


def test_a_dump_keeps_the_ids_that_did_not_fit(tmp_path: Path) -> None:
    s = Session()
    s.tr = SessionTracker(max_ids=50)
    s.tr.observe(s.env(LIST, {}, ResponseMeta(ids=tuple(charge(j) for j in range(200)))))
    s.tr.dump(tmp_path / "t.jsonl")
    s.tr = SessionTracker.load(tmp_path / "t.jsonl")
    e = s.env(WRITE, {})
    assert e.executed is not None
    assert all(charge(j) in e.executed.returned for j in range(200))


def test_a_dump_keeps_what_was_returned(tmp_path: Path) -> None:
    s = Session()
    s.tr.observe(s.env(LIST, {}, ResponseMeta(ids=(A,))))
    s.tr.dump(tmp_path / "t.jsonl")
    s.tr = SessionTracker.load(tmp_path / "t.jsonl")
    assert returned(s) == {A}
    # written before this was recorded: unknown, so every id seen counts, as it did then
    rec = orjson.loads((tmp_path / "t.jsonl").read_bytes())
    del rec["executed"]
    (tmp_path / "old.jsonl").write_bytes(orjson.dumps(rec))
    s.tr = SessionTracker.load(tmp_path / "old.jsonl")
    assert s.env(WRITE, {}).executed is None


# -- the same call again ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("outcome", "rm"),
    [
        (Outcome.BLOCKED, None),
        (Outcome.DENIED, None),
        (Outcome.ALLOWED, ECHO),  # it ran, and its answer names what it was given
        (Outcome.ALLOWED, ResponseMeta(ids=(A,), error=True)),
    ],
)
def test_sending_the_call_again_breaks_the_rule_again(
    outcome: Outcome, rm: ResponseMeta | None
) -> None:
    strict, loose = ready(STRICT), ready(LOOSE)
    s, t = Session(), Session()
    before = counts(strict, True)
    assert [run(strict, s, WRITE, TARGET, rm, outcome) for _ in range(5)] == ["lookup"] * 5
    assert counts(strict, True) == before
    # without the switch the first try makes the target known: today's behaviour, unchanged
    assert [run(loose, t, WRITE, TARGET, rm, outcome) for _ in range(3)] == ["lookup", "", ""]


@pytest.mark.parametrize("outcome", [Outcome.BLOCKED, Outcome.ALLOWED])
def test_another_write_cannot_vouch_either(outcome: Outcome) -> None:
    eng, s = ready(STRICT), Session()
    run(eng, s, OTHER, TARGET, ECHO if outcome is Outcome.ALLOWED else None, outcome)
    assert run(eng, s, WRITE, TARGET, None, Outcome.BLOCKED) == "lookup"


def test_every_try_is_stopped_when_blocks_are_enforced() -> None:
    eng, s = ready(STRICT), Session()
    for _ in range(4):
        e = s.env(WRITE, TARGET, None)
        assert eng.score(e).decision is Decision.BLOCK
        eng.update(e, Outcome.BLOCKED)
        s.tr.observe(e)


# -- a real look-up counts, before or after a refusal ----------------------------------------------


@pytest.mark.parametrize(
    ("tool", "args", "rm"),
    [
        (READ, TARGET, ResponseMeta(item_count=1)),  # named it
        (READ, TARGET, ECHO),
        (LIST, {}, ECHO),  # returned it
        (WRITE, {"charge": B}, ECHO),  # an answer to a call that did not name it
        ("gh.undeclared", TARGET, ECHO),
    ],
)
def test_a_look_up_after_a_refusal_ends_the_break(tool: str, args: Args, rm: ResponseMeta) -> None:
    eng, s = ready(STRICT), Session()
    assert run(eng, s, WRITE, TARGET, None, Outcome.BLOCKED) == "lookup"
    run(eng, s, tool, args, rm, Outcome.APPROVED)
    assert run(eng, s, WRITE, TARGET, None, Outcome.BLOCKED) == ""


@pytest.mark.parametrize("rm", [None, ResponseMeta(ids=(A,), error=True)])
def test_a_refused_or_failed_look_up_is_none(rm: ResponseMeta | None) -> None:
    eng, s = ready(STRICT), Session()
    run(eng, s, READ, TARGET, rm, Outcome.BLOCKED if rm is None else Outcome.ALLOWED)
    assert run(eng, s, WRITE, TARGET, None, Outcome.BLOCKED) == "lookup"


def test_without_declared_kinds_a_tool_still_cannot_vouch_for_itself() -> None:
    """The learned guess takes a read that never listed anything for a write, so an undeclared
    tool counts as a look-up for every other tool, and never for its own next call."""
    eng, s = ready(STRICT, {}), Session()
    for tool in (READ, WRITE):
        rec = eng.store.get(key_kind(AGENT, tool))
        assert isinstance(rec, ToolKindRecord) and rec.has_id_arg
        rec.has_item_count = False
        assert eng._sequence.is_write(AGENT, tool)
    assert [run(eng, s, WRITE, TARGET, ECHO, Outcome.ALLOWED) for _ in range(3)] == ["lookup"] * 3
    run(eng, s, READ, TARGET, ECHO, Outcome.ALLOWED)
    assert run(eng, s, WRITE, TARGET, None, Outcome.BLOCKED) == ""


# -- lists of ids ----------------------------------------------------------------------------------


def mailing(cfg: EngineConfig, hints: dict[str, ToolHint]) -> Engine:
    """Thirty sessions that look up a list of ids and then write to all of them."""
    eng = Engine(cfg, hints=hints)
    for i in range(30):
        s, args = Session(), ids_of(range(10 * i, 10 * i + 3))
        for tool in (READ, WRITE):
            run(eng, s, tool, args, ResponseMeta(item_count=3), Outcome.APPROVED)
    return eng


def ids_of(which: Iterable[int]) -> Args:
    return {"charges": [charge(i) for i in which]}


@pytest.mark.parametrize("hints", [KINDS, {}])
def test_one_id_that_was_looked_up_does_not_vouch_for_the_others(
    hints: dict[str, ToolHint],
) -> None:
    eng, s = mailing(STRICT, hints), Session()
    for tool in (READ, WRITE) if not hints else ():  # nothing declared: both have written ids
        rec = eng.store.get(key_kind(AGENT, tool))
        assert isinstance(rec, ToolKindRecord)
        rec.has_item_count = False
    run(eng, s, READ, ids_of([9002]), None, Outcome.BLOCKED)
    run(eng, s, READ, ids_of([9002]), ResponseMeta(item_count=1), Outcome.ALLOWED)
    assert run(eng, s, WRITE, ids_of([9002]), None, Outcome.BLOCKED) == ""
    assert run(eng, s, WRITE, ids_of([9002, 9003]), None, Outcome.BLOCKED) == "lookup"
    assert run(eng, s, WRITE, ids_of([9003, 9002]), None, Outcome.BLOCKED) == "lookup"


def test_a_long_list_is_gone_through_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Not once for every id in it: the time must grow with the list, not with its square."""
    eng, s = mailing(STRICT, KINDS), Session()
    many = ids_of(range(20_000, 20_400))
    s.observe(READ, many)
    looks: list[str] = []
    real = SequenceDetector._named_elsewhere

    def spy(self: SequenceDetector, e: ActionEnvelope, path: str) -> frozenset[int]:
        looks.append(path)
        return real(self, e, path)

    monkeypatch.setattr(SequenceDetector, "_named_elsewhere", spy)
    e = s.env(WRITE, many, None)
    assert broken_rule(eng.score(e).per_detector, eng.cfg) is None
    assert looks == ["charges[]"]
    eng.update(e, Outcome.APPROVED)
    assert looks == ["charges[]"] * 2


# -- a history counted under the other meaning -----------------------------------------------------


def test_what_was_counted_without_the_switch_makes_no_rule(tmp_path: Path) -> None:
    """An agent that never looks its target up: the id comes with the task and two writes use it.
    Without the switch the first write makes it known to the second, every time. That is no habit
    of looking it up, so an engine started on this history must not hold it to one."""
    loose = Engine(LOOSE, hints=KINDS)

    def day(eng: Engine, i: int) -> str:
        s = Session()
        args: Args = {"charge": charge(i)}
        run(eng, s, OTHER, args, None, Outcome.ALLOWED)
        return run(eng, s, WRITE, args, None, Outcome.ALLOWED)

    for i in range(30):
        day(loose, i)
    present, total = counts(loose, True)
    assert present == total >= loose.cfg.flow_min_obs
    loose.store.dump(tmp_path / "s.jsonl")
    strict = Engine(STRICT, hints=KINDS)
    strict.store.load(tmp_path / "s.jsonl")
    assert [day(strict, 100 + i) for i in range(40)] == [""] * 40
    # and back: the counts of the other meaning are where they were
    assert counts(strict, True, key=key_flow) == (present, total)


# -- learning uses the same words ------------------------------------------------------------------


def test_a_repeat_nobody_looked_up_is_learned_as_unknown() -> None:
    """Approved calls: the second write to an id nobody looked up is not counted as looked up."""
    for cfg, known in ((STRICT, 0), (LOOSE, 1)):
        eng, s = ready(cfg), Session()
        present, total = counts(eng, True)
        for _ in range(2):
            run(eng, s, WRITE, TARGET, ECHO, Outcome.APPROVED)
        assert counts(eng, True) == (present + known, total + 2)


def test_an_envelope_that_does_not_know_is_read_as_before() -> None:
    """Built by hand or loaded from an old dump: every id seen counts."""
    eng, s = ready(STRICT), Session()
    s.tr.observe(s.env(WRITE, TARGET, None))
    e: ActionEnvelope = dataclasses.replace(s.env(WRITE, TARGET, None), executed=None)
    assert broken_rule(eng.score(e).per_detector, eng.cfg) is None


def test_a_partly_known_session_teaches_the_lookup_rule_nothing_unless_approved() -> None:
    eng, s = ready(STRICT), Session()
    s.observe(READ, {"charge": B})
    s.truncate()
    before = counts(eng, True)
    for outcome, more in ((Outcome.ALLOWED, 0), (Outcome.APPROVED, 1)):
        e = s.env(WRITE, TARGET, None)
        assert e.index_truncated
        eng.update(e, outcome)
        assert counts(eng, True) == (before[0], before[1] + more)
