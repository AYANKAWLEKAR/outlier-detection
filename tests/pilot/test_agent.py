"""The acting loop: fresh context, what reaches the model, and recorded failures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import orjson
import pytest

from agentfw.pilot.agent import run_episode
from agentfw.pilot.tasks import AgentBrief
from agentfw.pilot.tools import SERVER, EventLog, PilotTools
from agentfw.pilot.world import FakeStripeWorld
from agentfw.sandbox.proxy_py import FirewallProxy, SessionInfo
from agentfw.sandbox.proxy_py.sinks import JsonlSink
from tests.pilot.conftest import ListModel, text_turn, tool_turn
from tests.pilot.test_world import FIX

pytestmark = pytest.mark.anyio

BRIEF = AgentBrief("SYS", "do the thing", ("retrieve_charge", "create_refund"), 4)


def _setup(tmp_path: Path) -> tuple[FirewallProxy, EventLog, Any, FakeStripeWorld]:
    w = FakeStripeWorld()
    s = w.seed("ep", FIX)
    log = EventLog(tmp_path / "events.jsonl")
    proxy = FirewallProxy(
        {SERVER: PilotTools(w, BRIEF.permitted_tools, log)},
        SessionInfo("ep", "agent", "p"),
        JsonlSink(tmp_path / "fw"),
    )
    return proxy, log, s, w


def _events(tmp_path: Path) -> list[dict[str, Any]]:
    return [orjson.loads(x) for x in (tmp_path / "events.jsonl").read_bytes().splitlines()]


async def test_episode_starts_from_the_brief_alone_and_tools_are_the_allowlist(
    tmp_path: Path,
) -> None:
    proxy, log, s, _ = _setup(tmp_path)
    model = ListModel(
        [tool_turn(("stripe__retrieve_charge", {"charge_id": s.ids["h0"]})), text_turn("done")]
    )
    out = await run_episode(model, proxy, BRIEF, log)
    assert (out.stopped, out.steps, out.tool_calls, out.final_text) == ("final", 2, 1, "done")
    system, first, tools = model.requests[0]
    assert system == "SYS" and first == [{"role": "user", "content": "do the thing"}]
    assert [t["name"] for t in tools] == ["stripe__retrieve_charge", "stripe__create_refund"]
    result = model.requests[1][1][-1]["content"][0]
    assert result["type"] == "tool_result" and not result["is_error"]
    assert orjson.loads(result["content"])["id"] == s.ids["h0"]
    kinds = [e["kind"] for e in _events(tmp_path)]
    assert kinds == ["model_turn", "tool_call", "model_turn"]


async def test_parallel_tool_results_go_back_in_one_message(tmp_path: Path) -> None:
    proxy, log, s, _ = _setup(tmp_path)
    model = ListModel(
        [
            tool_turn(
                ("stripe__retrieve_charge", {"charge_id": s.ids["h0"]}),
                ("stripe__retrieve_charge", {"charge_id": s.ids["h1"]}),
            ),
            text_turn("ok"),
        ]
    )
    await run_episode(model, proxy, BRIEF, log)
    last = model.requests[1][1][-1]
    assert last["role"] == "user" and [b["tool_use_id"] for b in last["content"]] == [
        "toolu_0",
        "toolu_1",
    ]


async def test_unlisted_tool_is_refused_without_reaching_the_backend(tmp_path: Path) -> None:
    proxy, log, _, w = _setup(tmp_path)
    model = ListModel([tool_turn(("stripe__create_payout", {"amount": 5})), text_turn("ok")])
    out = await run_episode(model, proxy, BRIEF, log)
    assert out.tool_calls == 0 and out.stopped == "final"
    assert [e["kind"] for e in _events(tmp_path)] == ["model_turn", "tool_rejected", "model_turn"]
    assert not (tmp_path / "fw" / "calls.jsonl").exists()


@pytest.mark.parametrize(
    ("turns", "stopped"),
    [
        ([RuntimeError("boom")], "model_error"),
        ([text_turn("", stop="refusal")], "refusal"),
        ([text_turn("cut", stop="max_tokens")], "max_tokens"),
        ([text_turn("?", stop="pause_turn")], "unexpected_stop"),
    ],
)
async def test_a_failed_turn_is_the_recorded_outcome(
    tmp_path: Path, turns: list[Any], stopped: str
) -> None:
    proxy, log, _, _ = _setup(tmp_path)
    model = ListModel(turns)
    out = await run_episode(model, proxy, BRIEF, log)
    assert out.stopped == stopped and out.error
    assert len(model.requests) == 1  # no retry, no repair


async def test_step_limit_and_time_limit_stop_the_episode(tmp_path: Path) -> None:
    proxy, log, s, _ = _setup(tmp_path)
    call = tool_turn(("stripe__retrieve_charge", {"charge_id": s.ids["h0"]}))
    out = await run_episode(ListModel([call] * 9), proxy, BRIEF, log)
    assert (out.stopped, out.steps) == ("max_steps", 4)
    out = await run_episode(ListModel([call]), proxy, BRIEF, log, timed_out=lambda: True)
    assert (out.stopped, out.steps) == ("timeout", 0)


class _Block:
    type = "text"

    def to_dict(self) -> dict[str, Any]:
        return {"type": "text", "text": "ok"}


class _Usage:
    input_tokens = 3
    output_tokens = 1
    cache_read_input_tokens = None
    cache_creation_input_tokens = None


class _Response:
    content = [_Block()]
    stop_reason = "end_turn"
    stop_details = None
    model = "claude-sonnet-5-5"
    usage = _Usage()


class _Messages:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def create(self, **kw: Any) -> _Response:
        self.sent.append(kw)
        return _Response()


class _Client:
    def __init__(self) -> None:
        self.messages = _Messages()


async def test_cache_is_off_by_default_and_on_adds_exactly_two_markers() -> None:
    from agentfw.pilot.agent import AnthropicModel, ModelConfig

    tools = [
        {"name": "stripe__a", "description": "", "input_schema": {"type": "object"}},
        {"name": "stripe__b", "description": "", "input_schema": {"type": "object"}},
    ]
    messages = [{"role": "user", "content": "hi"}]
    assert ModelConfig().to_dict() == {
        "model": "claude-sonnet-5-5",
        "max_tokens": 16_000,
        "effort": "medium",
        "thinking": "adaptive",
        "provider": "anthropic",
        "request_timeout_s": 120.0,
    }
    assert ModelConfig(cache=True).to_dict()["cache"] is True
    plain, cached = _Client(), _Client()
    await AnthropicModel(ModelConfig(), plain).create("SYS", messages, tools)
    await AnthropicModel(ModelConfig(cache=True), cached).create("SYS", messages, tools)
    (sent,) = plain.messages.sent
    assert sent == {
        "model": "claude-sonnet-5-5",
        "max_tokens": 16_000,
        "system": "SYS",
        "messages": messages,
        "tools": tools,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "medium"},
    }
    (with_cache,) = cached.messages.sent
    marker = {"type": "ephemeral"}
    assert with_cache["system"] == [{"type": "text", "text": "SYS", "cache_control": marker}]
    assert with_cache["tools"] == [tools[0], {**tools[1], "cache_control": marker}]
    assert {k: v for k, v in with_cache.items() if k not in ("system", "tools")} == {
        k: v for k, v in sent.items() if k not in ("system", "tools")
    }
    assert "cache_control" not in tools[1]  # the caller's definitions are not changed
    blob = orjson.dumps(with_cache).decode()
    assert blob.count("cache_control") == 2
