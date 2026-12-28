"""Which steps an agent's calls really require (``seq_prereq_acyclic``,
``docs/decisions/020-opt-in-profiles.md``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import pytest

from agentfw.core.config import EngineConfig
from agentfw.core.engine import Engine
from agentfw.core.envelope import Outcome, ResponseMeta
from agentfw.core.hints import ToolHint
from tests.core.test_sequence_read import READ, WRITE, Session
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
    eng = taught(ON, *[(*RING[:2] * 10, WRITE)] * 60, hints={})
    assert [missing_first(eng, t) for t in RING[:2]] == [None, None]
    assert missing_first(eng, WRITE) == RING[1]  # by name, the first of the two


@pytest.mark.parametrize("free", [False, True])
def test_a_round_through_a_declared_read(free: bool) -> None:
    """A read that comes after a write as often as before it. Where the order of a read stops
    nothing, a session can begin with the read, so the write goes on needing it."""
    eng = taught(ON.replace(lenient_reads=free), (READ, WRITE) * 60, hints=KINDS)
    assert missing_first(eng, WRITE) == (READ if free else None)
