"""Read a Tier-2 tool server's own tool list and write it down as a pin.

``probe_github`` calls only ``list_tools`` and ``get_me`` (the answer is discarded);
``probe_fs`` calls only ``list_tools`` and ``list_allowed_directories``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client
from mcp.types import Tool
from pydantic import SecretStr

from agentfw.tier2.pins import PINS_DIR, Pin, PinnedTool, definition_of, load_pin, tool_digest

GITHUB_URL = "https://api.githubcopilot.com/mcp/"


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def pin_from_tools(
    old: Pin,
    tools: Sequence[Tool],
    *,
    probed_at: str,
    runtime: str | None = None,
    server_sha256: str | None = None,
    lock_sha256: str | None = None,
) -> Pin:
    """A ``source="probe"`` pin holding every served tool's definition.

    ``offered`` is kept from the old pin; a tool the old pin did not know is not offered.
    """
    pinned: dict[str, PinnedTool] = {}
    for tool in tools:
        a = tool.annotations
        before = old.tools.get(tool.name)
        pinned[tool.name] = PinnedTool(
            read_only=bool(a and a.read_only_hint),
            destructive=bool(a and a.destructive_hint),
            idempotent=bool(a and a.idempotent_hint),
            offered=before.offered if before else False,
            definition=definition_of(tool),
            digest=tool_digest(tool),
        )
    return Pin(
        server=old.server,
        version=old.version,
        source="probe",
        probed_at=probed_at,
        runtime=runtime,
        server_sha256=server_sha256,
        lock_sha256=lock_sha256,
        tools=pinned,
    )


def write_pin(pin: Pin, path: Path) -> None:
    path.write_text(json.dumps(pin.model_dump(), indent=2, sort_keys=True) + "\n")


def fs_server_parameters(node: str, server_js: Path, root: Path) -> StdioServerParameters:
    """No ``env``: the server does not inherit the parent environment."""
    return StdioServerParameters(
        command=node, args=[str(server_js), "--allow-unconfirmed-delete", str(root)]
    )


def _require_ok(result: Any, name: str) -> None:
    """A tool failure is a result with ``is_error``, not an exception. The content is not echoed."""
    if getattr(result, "is_error", False):
        raise RuntimeError(f"probe call {name} returned an error result")


async def probe_github(url: str, token: SecretStr, tools: Sequence[str]) -> Pin:
    headers = {
        "Authorization": f"Bearer {token.get_secret_value()}",
        "X-MCP-Tools": ",".join(tools),
    }
    http = create_mcp_http_client(headers=headers)
    async with http, Client(streamable_http_client(url, http_client=http)) as client:
        served = list((await client.list_tools()).tools)
        _require_ok(await client.call_tool("get_me", {}), "get_me")  # proves the token works
    return pin_from_tools(load_pin("github"), served, probed_at=_now())


def _node_version(node: str) -> str | None:
    try:
        out = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


async def probe_fs(node: str, server_js: Path, root: Path) -> Pin:
    params = fs_server_parameters(node, server_js, root)
    async with Client(params) as client:
        served = list((await client.list_tools()).tools)
        _require_ok(
            await client.call_tool("list_allowed_directories", {}), "list_allowed_directories"
        )
    return pin_from_tools(
        load_pin("fs"),
        served,
        probed_at=_now(),
        runtime=_node_version(node),
        server_sha256=file_sha256(server_js),
        lock_sha256=file_sha256(PINS_DIR / "fs-package-lock.json"),
    )
