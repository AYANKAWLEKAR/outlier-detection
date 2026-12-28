"""``strict_rules``: a call cannot vouch for its own target. An id counts as looked up when a
completed call returned it without having been given it, or when a completed call of another tool,
not a declared write, named it. Sending a refused call again therefore breaks the lookup rule
again (``docs/superpowers/specs/2026-12-27-strict-rules-design.md``)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Final

import orjson
import pytest

from agentfw.core.config import EngineConfig
from agentfw.core.detectors.sequence import ToolKindRecord
from agentfw.core.engine import Engine
from agentfw.core.envelope import ActionEnvelope, Decision, Outcome, ResponseMeta
from agentfw.core.hints import ToolHint
from agentfw.core.normalize import SessionTracker
from agentfw.core.state import key_kind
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


# -- what the session remembers --------------------------------------------------------------------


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
