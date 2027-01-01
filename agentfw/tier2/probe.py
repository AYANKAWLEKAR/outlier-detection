"""Read a Tier-2 tool server's own tool list and write it down as a pin.

``probe_github`` calls only ``list_tools`` and ``get_me`` (the answer is discarded);
``probe_fs`` calls only ``list_tools`` and ``list_allowed_directories``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from mcp import Client, StdioServerParameters
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client
from mcp.types import Tool
from pydantic import SecretStr

from agentfw.tier2.pins import (
    PINS_DIR,
    Pin,
    PinnedTool,
    declared_of,
    definition_of,
    load_pin,
    tool_digest,
)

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

    ``declared`` is set from the served annotations (an unstated hint is ``None``). A tool the
    old pin knew keeps the old pin's classification (``read_only`` / ``destructive`` /
    ``idempotent``) and ``offered``: our judgement, not the server's. A tool it did not know is
    not offered and is classified as declared (an unstated hint counts as not stated true),
    except that one not declared read-only is ``destructive`` (fail closed).
    """
    pinned: dict[str, PinnedTool] = {}
    for tool in tools:
        declared = declared_of(tool)
        before = old.tools.get(tool.name)
        if before is not None:
            ours = {
                "read_only": before.read_only,
                "destructive": before.destructive,
                "idempotent": before.idempotent,
                "offered": before.offered,
            }
        else:
            read_only = declared["read_only"] is True
            ours = {
                "read_only": read_only,
                # fail closed: destructive unless stated read-only and not stated destructive
                "destructive": declared["destructive"] is True or not read_only,
                "idempotent": declared["idempotent"] is True,
                "offered": False,
            }
        pinned[tool.name] = PinnedTool(
            **ours,
            declared=declared,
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


FS_ENV: Final[Mapping[str, str]] = {
    "HOME": "/srv/helio",
    "USER": "helio",
    "LOGNAME": "helio",
    "SHELL": "/bin/sh",
    "TERM": "dumb",
}
"""Over what the mcp stdio client passes on by default (these names and ``PATH``, which stays so
that node starts). The server expands ``~`` to ``HOME`` and names the result in its refusals, so
``HOME`` is ``fs_surface.VIRTUAL_ROOT``, never the operator's."""


def fs_server_parameters(node: str, server_js: Path, root: Path) -> StdioServerParameters:
    """Launch parameters with the neutral ``FS_ENV``."""
    return StdioServerParameters(
        command=node,
        args=[str(server_js), "--allow-unconfirmed-delete", str(root)],
        env=dict(FS_ENV),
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
