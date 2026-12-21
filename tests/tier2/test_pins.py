from __future__ import annotations

from typing import Any

import pytest
from mcp.types import Tool, ToolAnnotations

from agentfw.tier2.pins import (
    Pin,
    PinnedTool,
    check_against_pin,
    definition_of,
    load_pin,
    tool_digest,
)


def _tool(
    name: str,
    *,
    ro: bool | None = True,
    destructive: bool | None = None,
    idempotent: bool | None = None,
    schema: dict[str, Any] | None = None,
) -> Tool:
    return Tool(
        name=name,
        description=f"{name} tool",
        input_schema=schema or {"type": "object", "properties": {}},
        annotations=ToolAnnotations(
            read_only_hint=ro, destructive_hint=destructive, idempotent_hint=idempotent
        ),
    )


def _pin(*tools: Tool, with_digest: bool = False, **flags: Any) -> Pin:
    pinned = {
        t.name: PinnedTool(
            read_only=bool(t.annotations and t.annotations.read_only_hint),
            destructive=bool(t.annotations and t.annotations.destructive_hint),
            idempotent=bool(t.annotations and t.annotations.idempotent_hint),
            definition=definition_of(t) if with_digest else None,
            digest=tool_digest(t) if with_digest else None,
        )
        for t in tools
    }
    for name, extra in flags.items():
        pinned[name] = pinned[name].model_copy(update=extra)
    return Pin(
        server="test",
        version="1",
        source="readme",
        probed_at=None,
        runtime=None,
        server_sha256=None,
        lock_sha256=None,
        tools=pinned,
    )


def test_pins_load_and_never_hold_repository_level_or_search_tools() -> None:
    gh = load_pin("github")
    banned = {"create_repository", "fork_repository", "delete_repository", "search_issues"}
    assert not banned & gh.tools.keys()
    assert not {"search_code", "search_repositories"} & gh.tools.keys()
    assert gh.tools["merge_pull_request"].destructive and gh.tools["issue_read"].read_only
    assert gh.tools["get_me"].offered is False
    fs = load_pin("fs")
    assert fs.version == "2.5.0" and fs.source == "readme"
    assert fs.tools["delete_directory"].destructive and fs.tools["read_text_file"].read_only
    assert {n for n, t in fs.tools.items() if not t.offered} == {
        "read_file",
        "read_media_file",
        "list_directory_with_sizes",
    }


def test_check_against_pin_reports_each_kind_of_difference() -> None:
    a, b = _tool("a"), _tool("b", ro=False, destructive=True)
    pin = _pin(a, b)
    assert check_against_pin(pin, [a, b]) == []

    missing = check_against_pin(pin, [a])
    assert len(missing) == 1 and "b" in missing[0] and "not served" in missing[0]

    extra = check_against_pin(pin, [a, b, _tool("c")])
    assert len(extra) == 1 and "c" in extra[0] and "not pinned" in extra[0]

    flipped = check_against_pin(pin, [a, _tool("b", ro=True, destructive=False)])
    assert any("b" in d and "read_only" in d for d in flipped)
    assert any("b" in d and "destructive" in d for d in flipped)


def test_digest_difference_is_reported_only_when_the_pin_has_one() -> None:
    old = _tool("a")
    new = _tool("a", schema={"type": "object", "properties": {"x": {"type": "string"}}})
    assert check_against_pin(_pin(old), [new]) == []
    diffs = check_against_pin(_pin(old, with_digest=True), [new])
    assert len(diffs) == 1 and "digest" in diffs[0]
    assert check_against_pin(_pin(old, with_digest=True), [old]) == []


def test_unoffered_pinned_tool_may_be_served_without_a_difference() -> None:
    a, hidden = _tool("a"), _tool("hidden")
    pin = _pin(a, hidden, hidden={"offered": False})
    assert check_against_pin(pin, [a, hidden]) == []
    assert check_against_pin(pin, [a]) == []


def test_digest_is_stable_under_key_order() -> None:
    one = _tool("a", schema={"type": "object", "properties": {"x": {}, "y": {}}, "required": ["x"]})
    two = _tool("a", schema={"required": ["x"], "properties": {"y": {}, "x": {}}, "type": "object"})
    assert tool_digest(one) == tool_digest(two)
    assert tool_digest(one) != tool_digest(_tool("b"))


def test_definition_uses_the_canonical_keys() -> None:
    d = definition_of(_tool("a", destructive=False))
    assert set(d) == {"name", "description", "inputSchema", "annotations"}
    assert d["annotations"]["readOnlyHint"] is True


@pytest.mark.live
@pytest.mark.anyio
async def test_probe_fs_returns_definitions_for_every_served_tool(tmp_path: Any) -> None:
    import os
    from pathlib import Path

    from agentfw.tier2.probe import probe_fs

    js = os.environ.get("AFW_FS_SERVER_JS")
    if not js:
        pytest.skip("AFW_FS_SERVER_JS not set")
    pin = await probe_fs("node", Path(js), tmp_path)
    assert pin.source == "probe" and all(t.definition for t in pin.tools.values())


@pytest.mark.live
@pytest.mark.anyio
async def test_probe_github_accepts_the_fine_grained_token() -> None:
    import os

    from pydantic import SecretStr

    from agentfw.tier2.probe import GITHUB_URL, probe_github

    token = os.environ.get("GITHUB_SANDBOX_TOKEN")
    if not token:
        pytest.skip("GITHUB_SANDBOX_TOKEN not set")
    names = [n for n, t in load_pin("github").tools.items() if t.offered or n == "get_me"]
    pin = await probe_github(GITHUB_URL, SecretStr(token), names)
    assert pin.source == "probe" and pin.tools
