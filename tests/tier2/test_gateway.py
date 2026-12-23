from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from typing import Any

import pytest
from mcp.types import (
    BlobResourceContents,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    ListToolsResult,
    TextContent,
    TextResourceContents,
    Tool,
    ToolAnnotations,
)

from agentfw.tier2.gateway import AllowlistTools, result_text
from agentfw.tier2.pins import Pin, PinnedTool, definition_of, tool_digest
from agentfw.tier2.sandbox import DefinitionDrift
from tests.tier2.conftest import ReadableLog

pytestmark = pytest.mark.anyio


def _tool(name: str, description: str | None = None) -> Tool:
    return Tool(
        name=name,
        description=description or f"{name} tool",
        input_schema={"type": "object", "properties": {}},
        annotations=ToolAnnotations(read_only_hint=name.startswith("read")),
    )


def _pin(**tools: bool) -> Pin:
    """name -> offered."""
    return Pin(
        server="fs",
        version="1",
        source="readme",
        tools={
            n: PinnedTool(
                read_only=n.startswith("read"), destructive=False, idempotent=False, offered=o
            )
            for n, o in tools.items()
        },
    )


def _text(text: str, is_error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=is_error)


class _Down:
    def __init__(
        self,
        tools: list[Tool],
        result: CallToolResult | None = None,
        exc: Exception | None = None,
    ) -> None:
        self.tools = tools
        self.result = result or _text("ok")
        self.exc = exc
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> ListToolsResult:
        return ListToolsResult(tools=self.tools)

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> CallToolResult:
        self.calls.append((name, dict(arguments or {})))
        if self.exc is not None:
            raise self.exc
        return self.result


def _body(res: CallToolResult) -> str:
    return "".join(c.text for c in res.content if isinstance(c, TextContent))


async def test_list_tools_offers_only_permitted_pinned_offered_tools(log: ReadableLog) -> None:
    down = _Down([_tool("read_file"), _tool("write_file"), _tool("hidden"), _tool("extra")])
    pin = _pin(read_file=True, write_file=True, hidden=False, extra=True)
    t = AllowlistTools("fs", down, pin, ["read_file", "hidden"], log)
    names = [x.name for x in (await t.list_tools()).tools]
    assert names == ["read_file"]


async def test_list_tools_serves_definitions_as_served_whatever_our_classification(
    log: ReadableLog,
) -> None:
    served = Tool(
        name="write_file",
        description="Write a file.",
        input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
        annotations=ToolAnnotations(read_only_hint=False),  # no destructive hint declared
    )
    pin = Pin(
        server="fs",
        version="1",
        source="probe",
        tools={
            "write_file": PinnedTool(
                read_only=False,
                destructive=True,  # ours
                idempotent=False,
                declared={"read_only": False, "destructive": False, "idempotent": False},
                definition=definition_of(served),
                digest=tool_digest(served),
            )
        },
    )
    t = AllowlistTools("fs", _Down([served]), pin, ["write_file"], log)
    out = (await t.list_tools()).tools
    assert out == [served]
    assert tool_digest(out[0]) == tool_digest(served)
    assert out[0].annotations is not None and out[0].annotations.destructive_hint is None


async def test_guard_denial_is_not_forwarded_and_is_logged(log: ReadableLog) -> None:
    down = _Down([_tool("write_file")])
    t = AllowlistTools(
        "fs",
        down,
        None,
        ["write_file"],
        log,
        guard=lambda tool, args: "outside the root" if tool == "write_file" else None,
    )
    res = await t.call_tool("write_file", {"path": "x", "content": "c"})
    assert res.is_error and t.denied == 1 and down.calls == []
    assert "outside the root" in _body(res)
    row = log.rows[-1]
    assert row["denied_by_surface"] is True and row["is_error"] is True


async def test_downstream_exception_is_a_fault_calls_on_fault_and_agent_sees_unavailable(
    log: ReadableLog,
) -> None:
    seen: list[str] = []
    down = _Down([_tool("read_file")], exc=ConnectionError("pipe broke"))
    t = AllowlistTools("fs", down, None, ["read_file"], log, on_fault=seen.append)
    res = await t.call_tool("read_file", {"path": "a"})
    assert res.is_error and _body(res) == AllowlistTools.UNAVAILABLE
    assert t.faults == 1 and t.denied == 0
    assert seen == ["ConnectionError: pipe broke"]
    row = log.rows[-1]
    assert row["backend_fault"] is True and "pipe broke" in row["backend_fault_detail"]


async def test_fault_predicate_marks_an_error_result_as_a_fault(log: ReadableLog) -> None:
    down = _Down([_tool("read_file")], result=_text("HTTP 503", True))
    t = AllowlistTools(
        "fs", down, None, ["read_file"], log, fault=lambda r: "503" if r.is_error else None
    )
    res = await t.call_tool("read_file", {})
    assert _body(res) == AllowlistTools.UNAVAILABLE and t.faults == 1


async def test_before_forward_runs_after_the_guard_and_only_for_forwarded_calls(
    log: ReadableLog,
) -> None:
    order: list[str] = []
    down = _Down([_tool("read_file"), _tool("write_file")])

    def guard(tool: str, args: Mapping[str, Any]) -> str | None:
        order.append(f"guard:{tool}")
        return "no" if tool == "write_file" else None

    t = AllowlistTools(
        "fs",
        down,
        None,
        ["read_file", "write_file"],
        log,
        guard=guard,
        before_forward=lambda tool, args: order.append(f"before:{tool}"),
    )
    await t.call_tool("write_file", {})
    await t.call_tool("read_file", {})
    assert order == ["guard:write_file", "guard:read_file", "before:read_file"]
    assert [c[0] for c in down.calls] == ["read_file"]


async def test_definition_drift_raises(log: ReadableLog) -> None:
    pin = _pin(write_file=True)
    pin.tools["write_file"] = PinnedTool(
        read_only=False, destructive=False, idempotent=False, digest="0" * 64
    )
    down = _Down([_tool("write_file")])
    t = AllowlistTools("fs", down, pin, ["write_file"], log)
    with pytest.raises(DefinitionDrift, match="write_file") as info:
        await t.list_tools()
    assert info.value.server == "fs"
    assert info.value.differences == ["write_file: definition digest changed"]


async def test_secret_in_exception_text_and_in_error_result_is_redacted(log: ReadableLog) -> None:
    secret = "ghp_SECRET123"
    t = AllowlistTools(
        "github",
        _Down([_tool("read_file")], exc=RuntimeError(f"auth {secret} bad")),
        None,
        ["read_file"],
        log,
        redact=[secret],
    )
    await t.call_tool("read_file", {})
    t2 = AllowlistTools(
        "github",
        _Down([_tool("read_file")], result=_text(f"token {secret} rejected", True)),
        None,
        ["read_file"],
        log,
        fault=lambda r: "token rejected: " + _body(r),
        redact=[secret],
    )
    await t2.call_tool("read_file", {})
    raw = log.path.read_text()
    assert secret not in raw and "[redacted]" in raw
    first, second = log.rows[-2:]
    assert "[redacted]" in first["backend_fault_detail"]
    assert "[redacted]" in second["backend_fault_detail"]


async def test_redact_applies_to_a_successful_response(log: ReadableLog) -> None:
    down = _Down([_tool("read_file")], result=_text("key=abc123 end"))
    t = AllowlistTools("fs", down, None, ["read_file"], log, redact=["abc123"])
    await t.call_tool("read_file", {})
    assert log.rows[-1]["response"] == "key=[redacted] end"


def _file_result(text: str, *, sha: str = "4c6140d5") -> CallToolResult:
    """The real GitHub server's answer to get_file_contents on a file: two content blocks."""
    return CallToolResult(
        content=[
            TextContent(type="text", text=f"successfully downloaded text file (SHA: {sha})"),
            EmbeddedResource(
                type="resource",
                resource=TextResourceContents(
                    uri=f"repo://helio/ops-desk/sha/{'a' * 40}/contents/docs/install.md",
                    mime_type="text/plain; charset=utf-8",
                    text=text,
                ),
            ),
        ],
        is_error=False,
    )


async def test_result_text_renders_text_then_embedded_resource_in_order_and_scrubs_it(
    log: ReadableLog,
) -> None:
    body = "# Install\n\nRun the setup with key abc123.\n"
    res = _file_result(body)
    assert result_text(res) == (
        "successfully downloaded text file (SHA: 4c6140d5)\n[resource: docs/install.md]\n" + body
    )
    down = _Down([_tool("read_file")], result=res)
    t = AllowlistTools("github", down, None, ["read_file"], log, redact=["abc123"])
    shown = _body(await t.call_tool("read_file", {}))
    assert shown.startswith("successfully downloaded text file (SHA: 4c6140d5)\n")
    assert "Run the setup with key [redacted]." in shown and "abc123" not in shown
    logged = log.rows[-1]["response"]
    assert logged == shown
    # The owner and repository of the resource's uri are never named.
    assert "helio" not in shown and "ops-desk" not in shown and "repo://" not in shown


async def test_a_blob_resource_or_image_is_a_one_line_placeholder() -> None:
    raw = b"\x89PNG\r\n\x1a\n" + bytes(range(40))
    data = base64.b64encode(raw).decode("ascii")
    res = CallToolResult(
        content=[
            TextContent(type="text", text="successfully downloaded binary file (SHA: 1f)"),
            EmbeddedResource(
                type="resource",
                resource=BlobResourceContents(
                    uri=f"repo://helio/ops-desk/sha/{'b' * 40}/contents/img/logo.png",
                    mime_type="image/png",
                    blob=data,
                ),
            ),
            ImageContent(type="image", data=data, mime_type="image/png"),
        ],
        is_error=False,
    )
    lines = result_text(res).split("\n")
    assert lines == [
        "successfully downloaded binary file (SHA: 1f)",
        f"[binary resource: img/logo.png, image/png, {len(raw)} bytes]",
        f"[image, image/png, {len(raw)} bytes]",
    ]
    assert data not in result_text(res)
    # A resource whose uri has no contents path is still marked, with no path.
    plain = CallToolResult(
        content=[
            EmbeddedResource(
                type="resource",
                resource=TextResourceContents(uri="file:///work/a.md", text="hello"),
            )
        ],
        is_error=False,
    )
    assert result_text(plain) == "[resource]\nhello"


async def test_created_ids_are_collected_from_successful_calls_only(log: ReadableLog) -> None:
    down = _Down([_tool("write_file")], result=_text(json.dumps({"id": "7"})))
    t = AllowlistTools(
        "fs",
        down,
        None,
        ["write_file"],
        log,
        created=lambda tool, args, res: [json.loads(_body(res))["id"]],
    )
    await t.call_tool("write_file", {})
    assert t.created == {"7"}
    down.result = _text("bad", True)
    await t.call_tool("write_file", {})
    assert t.created == {"7"}


async def test_one_event_per_call_with_the_server_prefixed_tool_id(log: ReadableLog) -> None:
    down = _Down([_tool("read_file")])
    t = AllowlistTools("fs", down, None, ["read_file"], log)
    await t.call_tool("read_file", {"path": "a"})
    await t.call_tool("read_file", {"path": "b"})
    rows = log.rows
    assert [r["kind"] for r in rows] == ["tool_call", "tool_call"]
    r = rows[0]
    assert r["tool"] == "fs.read_file" and r["arguments"] == {"path": "a"}
    assert r["ts_start_ms"] <= r["ts_end_ms"] and r["response"] == "ok"
    assert r["is_error"] is False and r["denied_by_surface"] is False
    assert r["backend_fault"] is False and r["backend_fault_detail"] is None


async def test_a_tool_pinned_as_not_offered_or_not_pinned_is_refused_without_forwarding(
    log: ReadableLog,
) -> None:
    down = _Down([_tool("read_file"), _tool("hidden"), _tool("stray")])
    pin = _pin(read_file=True, hidden=False)
    t = AllowlistTools("fs", down, pin, ["read_file", "hidden", "stray"], log)
    for name in ("hidden", "stray"):
        res = await t.call_tool(name, {})
        assert res.is_error and "not available" in _body(res)
    assert down.calls == [] and t.denied == 2
    assert [r["denied_by_surface"] for r in log.rows] == [True, True]
    assert not (await t.call_tool("read_file", {})).is_error
    assert down.calls == [("read_file", {})]
