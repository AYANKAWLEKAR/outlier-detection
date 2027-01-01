"""What a tool is declared to be, and what the settings that go by it do when nothing is."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from agentfw.core.config import EngineConfig, profile_config
from agentfw.core.detectors.sequence import SequenceDetector
from agentfw.core.engine import Engine
from agentfw.core.envelope import Decision, Outcome, ResponseMeta
from agentfw.core.hints import ToolAnnotations, ToolHint, declared
from agentfw.core.state import DictStore
from tests.core.test_rule_block import charge
from tests.core.test_sequence_read import AGENT, READ, WRITE, Args, Session
from tests.core.test_strict_context import step


def says(read_only: bool | None) -> ToolHint:
    """What a server lists of a tool: its annotations and no kind."""
    return ToolHint(annotations=ToolAnnotations(read_only=read_only), has_schema=True)


KINDS = {READ: ToolHint(kind="read"), WRITE: ToolHint(kind="write")}
LISTED = {READ: says(True), WRITE: says(False)}


@pytest.mark.parametrize(
    ("hint", "kinds"),
    [
        (says(True), {"read"}),
        (says(False), {"write"}),
        (says(None), set()),
        (ToolHint(), set()),
        (ToolHint(kind="write", annotations=ToolAnnotations(read_only=True)), {"write"}),
        (ToolHint(kind="read", annotations=ToolAnnotations(read_only=False)), {"read"}),
    ],
)
def test_the_kind_comes_first_and_then_the_annotation(hint: ToolHint, kinds: set[str]) -> None:
    assert {k for k in ("read", "write") if declared({"t": hint}, "t", k)} == kinds
    assert not declared({}, "t", "read")


def judged(cfg: EngineConfig, hints: dict[str, ToolHint]) -> list[tuple[Decision | None, float]]:
    """An agent that works on the same thirty records; then it reads others, and writes to some
    without having looked."""
    eng, out = Engine(cfg, hints=hints), []
    for i in range(220):
        s = Session()
        for tool in (READ, WRITE) if i < 200 or i % 2 else (WRITE,):
            args: Args = {"charge": charge(i % 30 if i < 200 else i)}
            res = step(eng, s, tool, args, ResponseMeta(), Outcome.APPROVED)
            out.append((res.decision, res.fused_score))
    return out


@pytest.mark.parametrize("name", ["hold-fixed", "strict"])
def test_a_profile_goes_by_the_annotations_too(name: Any) -> None:
    cfg = profile_config(name)
    assert judged(cfg, LISTED) == judged(cfg, KINDS)
    assert judged(cfg, {READ: says(None), WRITE: says(None)}) != judged(cfg, KINDS)


def test_id_flow_still_learns_what_is_a_write() -> None:
    """The default engine takes no kind from an annotation: its results are published."""
    seq = SequenceDetector(DictStore(), EngineConfig(), LISTED)
    assert not seq.is_write(AGENT, WRITE)
    assert judged(EngineConfig(), LISTED) == judged(EngineConfig(), {})


@pytest.mark.parametrize(
    ("over", "warns"),
    [
        ({}, False),
        ({"seq_read_index": True}, True),
        ({"strict_rules": True}, True),
        ({"lenient_reads": True}, True),
    ],
)
def test_nothing_declared_is_said_at_start_up(
    over: dict[str, Any], warns: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """The settings that go by it would be off without anybody noticing."""
    cfg = EngineConfig(learn_flagged="hold", cal_fixed=0.95, **over)
    with caplog.at_level(logging.WARNING, logger="agentfw.core.engine"):
        for hints in ({}, {READ: says(None)}):
            caplog.clear()
            Engine(cfg, hints=hints)
            assert [next(iter(over)) in r.getMessage() for r in caplog.records] == [True] * warns
        caplog.clear()
        for hints in (KINDS, LISTED, {READ: says(True), "x": ToolHint()}):
            Engine(cfg, hints=hints)
        assert caplog.records == []
