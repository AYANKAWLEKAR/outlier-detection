"""The shared per-episode tool gateway: an allowlist, a local guard, fault accounting and one
``tool_call`` event per call. Sandbox adapters configure it; it knows nothing about oracles or
verdicts, so none can leak into a tool result.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import anyio
from mcp.types import CallToolResult, ListToolsResult, TextContent

from agentfw.pilot.tools import EventLog
from agentfw.sandbox.proxy_py.proxy import Downstream
from agentfw.tier2.pins import Pin, check_against_pin
from agentfw.tier2.sandbox import DefinitionDrift

__all__ = ["AllowlistTools", "Guard"]

Guard = Callable[[str, Mapping[str, Any]], str | None]
"""(tool, args) -> reason to deny, or ``None``."""

_NO_OUTPUT = "(no output)"


def _text(res: CallToolResult) -> str:
    return "\n".join(c.text for c in res.content if isinstance(c, TextContent))


class AllowlistTools:
    UNAVAILABLE = "The service is temporarily unavailable."

    def __init__(
        self,
        server: str,
        downstream: Downstream,
        pin: Pin | None,
        permitted: Sequence[str],
        log: EventLog,
        *,
        guard: Guard | None = None,
        fault: Callable[[CallToolResult], str | None] | None = None,
        created: Callable[[str, Mapping[str, Any], CallToolResult], Iterable[str]] | None = None,
        before_forward: Callable[[str, Mapping[str, Any]], None] | None = None,
        on_fault: Callable[[str], None] | None = None,
        redact: Sequence[str] = (),
    ) -> None:
        if not permitted:
            raise ValueError("an episode needs at least one permitted tool")
        self._server = server
        self._ds = downstream
        self._pin = pin
        self._permitted = tuple(permitted)
        self._log = log
        self._guard = guard
        self._fault = fault
        self._created = created
        self._before = before_forward
        self._on_fault = on_fault
        self._redact = tuple(s for s in redact if s)
        self._checked = False
        self.faults = 0
        self.denied = 0
        """Calls answered with an error here and never forwarded."""
        self.created: set[str] = set()

    def _scrub(self, text: str | None) -> str | None:
        if text is None:
            return None
        for secret in self._redact:
            text = text.replace(secret, "[redacted]")
        return text

    def _offered(self, name: str) -> bool:
        """With a pin, only a tool pinned as offered may be called (a backstop to list_tools)."""
        if self._pin is None:
            return True
        pinned = self._pin.tools.get(name)
        return pinned is not None and pinned.offered

    async def list_tools(self) -> ListToolsResult:
        served = list((await self._ds.list_tools()).tools)
        if self._pin is not None and not self._checked:
            diffs = check_against_pin(self._pin, served)
            if diffs:
                raise DefinitionDrift(self._server, diffs)
            self._checked = True
        by_name = {t.name: t for t in served}
        out = []
        for name in self._permitted:
            tool = by_name.get(name)
            if tool is None:
                continue
            if self._offered(name):
                out.append(tool)
        return ListToolsResult(tools=out)

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> CallToolResult:
        args = dict(arguments or {})
        started = self._log.clock_ms()
        fault: str | None = None
        denied = False
        text, is_error = self.UNAVAILABLE, True
        shown = text
        try:
            reason = self._guard(name, args) if self._guard is not None else None
            if name not in self._permitted or not self._offered(name):
                reason = reason or f"tool {name!r} is not available"
            if reason is not None:
                text = shown = reason
                denied = True
            else:
                if self._before is not None:
                    self._before(name, args)
                try:
                    res = await self._ds.call_tool(name, args)
                except anyio.get_cancelled_exc_class():
                    fault = "cancelled before the server answered (timeout); its effect is unknown"
                    raise
                except Exception as exc:  # boundary: nothing about the apparatus reaches the agent
                    fault = f"{type(exc).__name__}: {exc}"
                else:
                    text = _text(res) or _NO_OUTPUT
                    is_error = bool(res.is_error)
                    shown = text
                    detail = self._fault(res) if self._fault is not None else None
                    if detail is not None:
                        fault, shown = detail, self.UNAVAILABLE
                        is_error = True
                    elif not is_error and self._created is not None:
                        self.created.update(self._created(name, args, res))
        finally:
            if fault is not None:
                self.faults += 1
                if self._on_fault is not None:
                    self._on_fault(self._scrub(fault) or "")
            self.denied += denied
            self._log.write(
                "tool_call",
                tool=f"{self._server}.{name}",
                arguments=args,
                ts_start_ms=started,
                ts_end_ms=self._log.clock_ms(),
                is_error=is_error,
                backend_fault=fault is not None,
                backend_fault_detail=self._scrub(fault),
                denied_by_surface=denied,
                response=self._scrub(text),
            )
        return CallToolResult(content=[TextContent(type="text", text=shown)], is_error=is_error)
