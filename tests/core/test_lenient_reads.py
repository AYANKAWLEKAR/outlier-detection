"""``lenient_reads``: a tool declared a read is not stopped for its place in the order of calls, nor
for a record it names for the first time (``docs/decisions/020-opt-in-profiles.md``)."""

from __future__ import annotations

from typing import Final

import pytest

from agentfw.core.config import EngineConfig
from agentfw.core.engine import Engine
from agentfw.core.envelope import Decision, DetectorScore, Outcome
from agentfw.core.hints import ToolHint
from agentfw.core.trajectory.rule_block import backed_up
from tests.core.test_required_steps import KINDS, OFF, taught
from tests.core.test_rule_block import charge, seq, warm
from tests.core.test_sequence_read import READ, WRITE, Args, Session, target
from tests.core.test_strict_context import LIST, part, step
from tests.core.test_strict_rules import FLAGGED
from tests.core.test_strict_rules import ON as STRICT

FREE: Final = OFF.replace(lenient_reads=True)


# -- its place in the order ------------------------------------------------------------------------


def lister(cfg: EngineConfig, hints: dict[str, ToolHint] = KINDS) -> Engine:
    """An agent that lists, then opens, then writes, every time."""
    return taught(cfg, *[(LIST, READ, WRITE)] * 120, hints=hints)


def test_off_by_default() -> None:
    assert EngineConfig().lenient_reads is False


@pytest.mark.parametrize("base", [OFF, STRICT])
def test_a_read_is_never_stopped_for_its_place_in_the_order(base: EngineConfig) -> None:
    """What is stopped for a missing look-up must be able to look up, and a new way of reading
    does no harm by its order."""
    e = Session().env(READ, {})
    bound, free = (lister(base.replace(lenient_reads=on)) for on in (False, True))
    was, res = bound.score(e), free.score(e)
    assert was.decision in FLAGGED and part(was, "prereq_missing") == LIST
    assert (res.decision, res.fused_score, res.reasons) == (Decision.ALLOW, 0.0, ())
    assert free.accept_order(e) == ()  # there is nothing to accept
    assert [c.name for c in bound.accept_order(e)] != []


def test_only_a_declared_read_is_free() -> None:
    e = Session().env(READ, {})
    assert lister(FREE, hints={WRITE: ToolHint(kind="write")}).score(e).decision in FLAGGED
    assert lister(FREE).score(Session().env(WRITE, {})).decision in FLAGGED


@pytest.mark.parametrize(("burst", "more"), [(0.5, 0.0), (0.51, 0.15)])
def test_the_order_of_a_read_counts_next_to_a_burst(
    burst: float, more: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Many reads out of order are how data is carried off: there it makes a block of the burst."""
    eng = lister(FREE)
    assert eng._velocity is not None
    hit = DetectorScore("velocity", None, burst, {})
    monkeypatch.setattr(eng._velocity, "score", lambda e, types: [hit])
    assert eng.score(Session().env(READ, {})).fused_score == pytest.approx(burst + more)


def test_what_only_backs_up_another_reason_needs_one() -> None:
    order = seq(0.6, supports="velocity")
    record = DetectorScore("novelty", "id", 0.6, {"supports": "any"})
    fast, slow = (DetectorScore("velocity", None, v, {}) for v in (0.9, 0.5))
    new = DetectorScore("novelty", "branch", 0.9, {})
    for per, counts in (
        ((order, fast), (0.6, 0.9)),
        ((order, slow), (0.0, 0.5)),
        ((order, new), (0.0, 0.9)),  # the order asks for a burst
        ((record, fast), (0.6, 0.9)),
        ((record, new), (0.6, 0.9)),
        ((record, slow), (0.0, 0.5)),
        ((order, record), (0.0, 0.0)),  # neither is a reason to back up
        ((order, record, fast), (0.6, 0.6, 0.9)),
        ((seq(0.6), slow), (0.6, 0.5)),  # a score of its own
    ):
        assert tuple(s.score for s in backed_up(per, FREE)) == counts


def test_an_unread_target_is_still_found_after_a_free_read() -> None:
    (eng,) = warm(STRICT.replace(lenient_reads=True), ids=False, n=100, broken=0)
    s = Session()
    assert step(eng, s, READ, target(20), None, Outcome.ALLOWED).decision is Decision.ALLOW
    assert step(eng, s, WRITE, target(30), None, Outcome.BLOCKED).decision is Decision.BLOCK


# -- the record it names ---------------------------------------------------------------------------

NEW: Final[Args] = {"charge": charge(500), "view": "full"}


def reader(cfg: EngineConfig, hints: dict[str, ToolHint] = KINDS) -> Engine:
    """An agent that keeps going back to the same 30 records, so that a new one is rare."""
    eng = Engine(cfg, hints=hints)
    for i in range(300):
        args: Args = {"charge": charge(i % 30), "view": "full"}
        step(eng, Session(), READ, args, None, Outcome.APPROVED)
    return eng


@pytest.mark.parametrize("base", [OFF, STRICT])
def test_a_record_never_read_before_does_not_stop_a_read(base: EngineConfig) -> None:
    """An agent that looks up customers looks up new ones, and the next time it is not new."""
    bound, free = (reader(base.replace(lenient_reads=on)) for on in (False, True))
    e = Session().env(READ, NEW)
    assert bound.score(e).decision is Decision.BLOCK
    res = free.score(e)
    assert (res.decision, res.fused_score, res.reasons) == (Decision.ALLOW, 0.0, ())
    free.update(e, Outcome.ALLOWED)
    (hit,) = [d for d in free.score(Session().env(READ, NEW)).per_detector if d.field == "charge"]
    assert "supports" not in hit.evidence and hit.score == 0.0


@pytest.mark.parametrize("hints", [{READ: ToolHint(kind="write")}, {}])
def test_a_new_record_stops_any_other_call(hints: dict[str, ToolHint]) -> None:
    assert reader(FREE, hints).score(Session().env(READ, NEW)).decision is Decision.BLOCK


@pytest.mark.parametrize("new", [{"charge": "cus_Q9d00001aBcDeFgH00001"}, {"view": "raw"}])
def test_any_other_new_value_stops_a_read(new: Args) -> None:
    """A kind of record it never read, or a way it never read one."""
    known: Args = {"charge": charge(1), "view": "full"}
    assert reader(FREE).score(Session().env(READ, known)).decision is Decision.ALLOW
    assert reader(FREE).score(Session().env(READ, known | new)).decision is Decision.BLOCK


@pytest.mark.parametrize(("record", "fused"), [(1, 0.8), (500, 0.95)])
def test_a_new_record_is_a_second_reason(
    record: int, fused: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    eng = reader(FREE)
    assert eng._velocity is not None
    hit = DetectorScore("velocity", None, 0.8, {})
    monkeypatch.setattr(eng._velocity, "score", lambda e, types: [hit])
    res = eng.score(Session().env(READ, {"charge": charge(record), "view": "full"}))
    assert res.fused_score == pytest.approx(fused)
