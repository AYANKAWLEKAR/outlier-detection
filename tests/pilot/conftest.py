"""Pilot test helpers."""

from __future__ import annotations

from typing import Any

import pytest

from agentfw.pilot.agent import ModelConfig, ModelTurn, ToolUse


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def text_turn(text: str, stop: str = "end_turn") -> ModelTurn:
    block = {"type": "text", "text": text}
    return ModelTurn([block], [block], [], stop, "test-model", {"input_tokens": 1})


def tool_turn(*calls: tuple[str, Any]) -> ModelTurn:
    blocks = [
        {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": args}
        for i, (name, args) in enumerate(calls)
    ]
    uses = [ToolUse(b["id"], b["name"], b["input"]) for b in blocks]
    return ModelTurn(blocks, blocks, uses, "tool_use", "test-model", {"input_tokens": 1})


class ListModel:
    """Replays ``turns``; records every request it was sent."""

    config = ModelConfig(model="test-model", provider="scripted")

    def __init__(self, turns: list[ModelTurn | Exception]) -> None:
        self.turns = list(turns)
        self.requests: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]] = []

    async def create(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        self.requests.append((system, [dict(m) for m in messages], list(tools)))
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn
