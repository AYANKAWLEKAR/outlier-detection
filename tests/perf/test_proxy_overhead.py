"""Python-proxy overhead of the shadow engine (diagnostic).

A ``FirewallProxy`` over an in-memory downstream that returns a fixed 2 kB result, timed per
``call_tool`` with ``perf_counter_ns``: once with ``shadow=None`` and once with the hold-stream
engine wrapped in ``ObservedEngine``. The sink only counts rows, so no disk write is measured.
The spec's 2 ms bound belongs to the Tier-4 Go proxy, not to this Python proxy; nothing here is
compared with it. The only assertions are that the run completes and that the shadow arm is not
faster than the bare arm at p50.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any

import anyio
import numpy as np
import pytest
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool

from agentfw.core.envelope import DetectorResult, JsonValue, Label, RawCall
from agentfw.pilot.firewall import ObservedEngine, build_engine
from agentfw.sandbox.proxy_py import FirewallProxy, SessionInfo

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("AFW_SKIP_PERF") == "1", reason="AFW_SKIP_PERF=1 set"),
]

N_CALLS = 2_000
PASSES = 5
PAYLOAD_BYTES = 2_048
SESSION = SessionInfo(session_id="s-overhead", agent_id="a-overhead", principal_id="p-overhead")


class FixedDownstream:
    """One read tool; every call returns the same 2,048-byte JSON text."""

    def __init__(self) -> None:
        pad = "x" * (PAYLOAD_BYTES - len('{"id": "obj", "pad": ""}'))
        self.text = '{"id": "obj", "pad": "' + pad + '"}'
        assert len(self.text.encode()) == PAYLOAD_BYTES
        self.calls = 0

    async def list_tools(self) -> ListToolsResult:
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
        }
        return ListToolsResult(tools=[Tool(name="get", input_schema=schema)])

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> CallToolResult:
        self.calls += 1
        return CallToolResult(content=[TextContent(type="text", text=self.text)], is_error=False)


@dataclass
class CountingSink:
    calls: int = 0
    verdicts: int = 0

    def write_call(self, raw: RawCall) -> None:
        self.calls += 1

    def write_labels(self, labels: Sequence[Label]) -> None:
        pass

    def write_verdict(self, envelope_id: str, result: DetectorResult) -> None:
        self.verdicts += 1

    def write_schema(self, row: dict[str, JsonValue]) -> None:
        pass


async def _run(shadow: ObservedEngine | None) -> tuple[np.ndarray[Any, np.dtype[np.float64]], int]:
    """Per-call microseconds of ``N_CALLS`` calls through a fresh proxy, and verdicts written."""
    down, sink = FixedDownstream(), CountingSink()
    proxy = FirewallProxy({"srv": down}, SESSION, sink, shadow=shadow, rng=np.random.default_rng(0))
    await proxy.list_tools()
    lat = np.empty(N_CALLS)
    for i in range(N_CALLS):
        args = {"id": f"obj_{i % 40:03d}"}
        t0 = perf_counter_ns()
        res = await proxy.call_tool("srv.get", args)
        lat[i] = (perf_counter_ns() - t0) / 1_000.0
        assert not res.is_error
    assert down.calls == N_CALLS and sink.calls == N_CALLS
    return lat, sink.verdicts


def _pcts(lat: np.ndarray[Any, np.dtype[np.float64]]) -> tuple[float, float]:
    p50, p99 = np.percentile(lat, [50, 99])
    return float(p50), float(p99)


def test_shadow_overhead_over_bare_proxy() -> None:
    bare_p: list[tuple[float, float]] = []
    shadow_p: list[tuple[float, float]] = []
    for _ in range(PASSES):
        bare, bare_verdicts = anyio.run(_run, None)
        engine = ObservedEngine(build_engine("hold-stream"))
        shadowed, verdicts = anyio.run(_run, engine)
        assert bare_verdicts == 0 and verdicts == N_CALLS and engine.errors == []
        bare_p.append(_pcts(bare))
        shadow_p.append(_pcts(shadowed))

    lines = ["proxy overhead (Python, shadow; diagnostic, not the Tier-4 Go proxy's 2 ms bound)"]
    lines.append(f"{N_CALLS} calls x {PASSES} passes, {PAYLOAD_BYTES} B result, hold-stream engine")
    lines.append("pass | bare p50 / p99 | shadow p50 / p99 | with-without p50 / p99   (us)")
    for i, ((b50, b99), (s50, s99)) in enumerate(zip(bare_p, shadow_p, strict=True)):
        row = f"{i} | {b50:.1f} / {b99:.1f} | {s50:.1f} / {s99:.1f}"
        lines.append(f"{row} | {s50 - b50:.1f} / {s99 - b99:.1f}")
    d50 = [s[0] - b[0] for b, s in zip(bare_p, shadow_p, strict=True)]
    d99 = [s[1] - b[1] for b, s in zip(bare_p, shadow_p, strict=True)]
    lines.append(
        f"median over passes of (with - without): p50 {float(np.median(d50)):.1f} us, "
        f"p99 {float(np.median(d99)):.1f} us; load1 {os.getloadavg()[0]:.2f}"
    )
    print("\n".join(lines))

    assert float(np.median([s[0] for s in shadow_p])) >= float(np.median([b[0] for b in bare_p]))
