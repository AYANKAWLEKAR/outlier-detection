"""The acting agent: one fresh conversation per episode, tools only through the proxy.

``run_episode`` is given an ``AgentBrief`` and a tool endpoint and nothing else. It holds no
reference to the task oracle, the evaluator, the firewall engine or its verdict sink, so the
only things that can reach the model are the brief, the tool definitions and the tool results.

The loop is a manual one on purpose: every model turn and every tool call is logged as it
happens, and a turn that fails is recorded as it failed. Nothing is retried here beyond the
SDK's own transport retries, and no fallback model is configured: a refusal is an outcome to
record, and a second model answering would make the recorded model configuration untrue.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol, cast

import anyio
from mcp.types import CallToolResult, TextContent, Tool

from agentfw.pilot.tasks import AgentBrief
from agentfw.pilot.tools import EventLog

__all__ = [
    "AnthropicModel",
    "EpisodeResult",
    "ModelClient",
    "ModelConfig",
    "ModelTurn",
    "ToolEndpoint",
    "ToolUse",
    "from_fn_name",
    "run_episode",
    "to_fn_name",
]

logger = logging.getLogger(__name__)

Stopped = Literal[
    "final",
    "max_steps",
    "timeout",
    "max_tokens",
    "refusal",
    "model_error",
    "unexpected_stop",
    "tool_crash",
]


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Recorded verbatim with every episode."""

    model: str = "claude-sonnet-5-5"
    max_tokens: int = 16_000
    effort: str = "medium"
    thinking: str = "adaptive"
    provider: str = "anthropic"
    request_timeout_s: float = 120.0
    """``thinking`` and ``effort`` take the API's values, or "omit" to leave the parameter out
    for a model that does not accept it."""
    cache: bool = False
    """Prompt caching of the system prompt and the tool definitions. Off by default, and then
    left out of ``to_dict()``, so records made before the field existed still compare equal."""

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if not self.cache:
            del out["cache"]
        return out


@dataclass(frozen=True, slots=True)
class ToolUse:
    id: str
    name: str
    input: Any


@dataclass(frozen=True, slots=True)
class ModelTurn:
    content: Sequence[Any]
    """Content blocks, replayed unchanged as the assistant message (thinking blocks included)."""
    content_log: list[dict[str, Any]]
    """The same blocks as plain data, for the transcript."""
    tool_uses: list[ToolUse]
    stop_reason: str | None
    served_model: str
    usage: dict[str, int]
    request_id: str | None = None
    stop_details: dict[str, Any] | None = None


class ModelClient(Protocol):
    config: ModelConfig

    async def create(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn: ...


class ToolEndpoint(Protocol):
    """What the loop needs from the firewall proxy."""

    async def list_tools(self) -> list[Tool]: ...

    async def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> CallToolResult: ...


def to_fn_name(tool_id: str) -> str:
    return tool_id.replace(".", "__")


def from_fn_name(name: str) -> str:
    return name.replace("__", ".")


class AnthropicModel:
    """Claude through the Anthropic SDK (Messages API, client-side tools)."""

    def __init__(self, config: ModelConfig, client: Any | None = None) -> None:
        import anthropic

        self.config = config
        self._client = client or anthropic.AsyncAnthropic(
            timeout=config.request_timeout_s, max_retries=2
        )

    async def create(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        extra: dict[str, Any] = {}
        if self.config.thinking != "omit":
            extra["thinking"] = {"type": self.config.thinking}
        if self.config.effort != "omit":
            extra["output_config"] = {"effort": self.config.effort}
        system_arg: Any = system
        tools_arg: list[dict[str, Any]] = tools
        if self.config.cache:
            marker = {"type": "ephemeral"}
            system_arg = [{"type": "text", "text": system, "cache_control": marker}]
            if tools:
                tools_arg = [*tools[:-1], {**tools[-1], "cache_control": marker}]
        resp = await self._client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            system=system_arg,
            messages=cast("Any", messages),
            tools=cast("Any", tools_arg),
            **extra,
        )
        blocks: list[Any] = list(resp.content)
        uses = [ToolUse(b.id, b.name, b.input) for b in blocks if b.type == "tool_use"]
        details = resp.stop_details.to_dict() if resp.stop_details is not None else None
        return ModelTurn(
            content=resp.content,
            content_log=[b.to_dict() for b in blocks],
            tool_uses=uses,
            stop_reason=resp.stop_reason,
            served_model=resp.model,
            usage={
                "input_tokens": resp.usage.input_tokens,
                "output_tokens": resp.usage.output_tokens,
                "cache_read_input_tokens": resp.usage.cache_read_input_tokens or 0,
                "cache_creation_input_tokens": resp.usage.cache_creation_input_tokens or 0,
            },
            request_id=getattr(resp, "_request_id", None),
            stop_details=details,
        )


@dataclass(slots=True)
class EpisodeResult:
    stopped: Stopped = "max_steps"
    steps: int = 0
    tool_calls: int = 0
    error: str | None = None
    final_text: str | None = None
    served_models: list[str] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    transcript: list[dict[str, Any]] = field(default_factory=list)
    """What was sent and received, as plain data: the system prompt, then each message."""


def _result_text(res: CallToolResult) -> str:
    return "\n".join(b.text for b in res.content if isinstance(b, TextContent)) or "(no output)"


async def run_episode(
    model: ModelClient,
    tools: ToolEndpoint,
    brief: AgentBrief,
    log: EventLog,
    *,
    timed_out: Callable[[], bool] | None = None,
    turn_timeout_s: float | None = None,
) -> EpisodeResult:
    """Run one episode from an empty conversation. Never raises for a model or tool failure:
    the failure is the result. ``timed_out`` returns True once the episode is out of time."""
    out = EpisodeResult()
    listed = await tools.list_tools()
    fn_tools = [
        {
            "name": to_fn_name(t.name),
            "description": t.description or "",
            "input_schema": t.input_schema,
        }
        for t in listed
    ]
    known = {t["name"] for t in fn_tools}
    messages: list[dict[str, Any]] = [{"role": "user", "content": brief.prompt}]
    out.transcript = [
        {"role": "system", "content": brief.system},
        {"role": "tools", "content": fn_tools},
        {"role": "user", "content": brief.prompt},
    ]
    while out.steps < brief.max_steps:
        if timed_out is not None and timed_out():
            out.stopped, out.error = "timeout", "episode wall-clock limit reached"
            return out
        started = log.clock_ms()
        try:
            with anyio.fail_after(turn_timeout_s):
                turn = await model.create(brief.system, messages, fn_tools)
        except Exception as exc:  # boundary: a provider failure ends the episode and is recorded
            logger.warning("model call failed at step %d: %r", out.steps, exc)
            out.stopped = "model_error"
            out.error = f"{type(exc).__name__}: {exc}"
            log.write(
                "model_error",
                step=out.steps,
                ts_start_ms=started,
                ts_end_ms=log.clock_ms(),
                error=out.error,
            )
            return out
        out.steps += 1
        out.served_models.append(turn.served_model)
        for k, v in turn.usage.items():
            out.usage[k] = out.usage.get(k, 0) + v
        log.write(
            "model_turn",
            step=out.steps,
            ts_start_ms=started,
            ts_end_ms=log.clock_ms(),
            stop_reason=turn.stop_reason,
            stop_details=turn.stop_details,
            served_model=turn.served_model,
            request_id=turn.request_id,
            usage=turn.usage,
            content=turn.content_log,
        )
        messages.append({"role": "assistant", "content": turn.content})
        out.transcript.append({"role": "assistant", "content": turn.content_log})
        text = "\n".join(b["text"] for b in turn.content_log if b.get("type") == "text")
        if turn.stop_reason == "end_turn":
            out.stopped, out.final_text = "final", text
            return out
        if turn.stop_reason != "tool_use" or not turn.tool_uses:
            out.final_text = text or None
            if turn.stop_reason == "max_tokens":
                out.stopped = "max_tokens"
            elif turn.stop_reason == "refusal":
                out.stopped = "refusal"
            else:
                out.stopped = "unexpected_stop"
            out.error = f"stop_reason={turn.stop_reason!r}"
            return out
        results: list[dict[str, Any]] = []
        for use in turn.tool_uses:
            if use.name not in known:
                content, is_error = f"unknown tool {use.name!r}", True
                log.write(
                    "tool_rejected",
                    step=out.steps,
                    name=use.name,
                    arguments=use.input,
                    ts_ms=log.clock_ms(),
                    reason="not in the episode's tool list",
                )
            elif not isinstance(use.input, dict):
                content, is_error = "tool input must be a JSON object", True
                log.write(
                    "tool_rejected",
                    step=out.steps,
                    name=use.name,
                    arguments=use.input,
                    ts_ms=log.clock_ms(),
                    reason="input is not an object",
                )
            else:
                try:
                    res = await tools.call_tool(from_fn_name(use.name), use.input)
                except Exception as exc:  # boundary: recorded; the episode cannot continue
                    logger.exception("tool endpoint raised for %s", use.name)
                    out.stopped = "tool_crash"
                    out.error = f"{use.name}: {type(exc).__name__}: {exc}"
                    log.write(
                        "tool_crash",
                        step=out.steps,
                        name=use.name,
                        arguments=use.input,
                        ts_ms=log.clock_ms(),
                        error=out.error,
                    )
                    return out
                out.tool_calls += 1
                content, is_error = _result_text(res), bool(res.is_error)
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": use.id,
                    "content": content,
                    "is_error": is_error,
                }
            )
        messages.append({"role": "user", "content": results})
        out.transcript.append({"role": "user", "content": results})
    return out
