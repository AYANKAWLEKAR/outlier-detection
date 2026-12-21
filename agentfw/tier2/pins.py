"""Pinned MCP tool definitions for the Tier-2 servers, and the check against what is served.

A pin starts from the servers' READMEs (``source="readme"``: flags only, no definitions) and is
rewritten from the servers' own ``list_tools`` answers by ``python -m agentfw.tier2 probe``
(``source="probe"``). The served answer is the authority.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from mcp.types import Tool
from pydantic import BaseModel

PINS_DIR = Path(__file__).parent / "pins"
PinServer = Literal["github", "fs"]


class PinnedTool(BaseModel):
    read_only: bool
    destructive: bool
    idempotent: bool
    offered: bool = True
    definition: dict[str, Any] | None = None
    digest: str | None = None


class Pin(BaseModel):
    server: str
    version: str
    source: Literal["readme", "probe"]
    probed_at: str | None = None
    runtime: str | None = None
    server_sha256: str | None = None
    lock_sha256: str | None = None
    tools: dict[str, PinnedTool]


def pin_path(server: PinServer) -> Path:
    return PINS_DIR / f"{server}.json"


def load_pin(server: PinServer) -> Pin:
    return Pin.model_validate(json.loads(pin_path(server).read_text()))


def definition_of(tool: Tool) -> dict[str, Any]:
    """Canonical ``{name, description, inputSchema, annotations}`` of a served tool."""
    annotations = (
        tool.annotations.model_dump(by_alias=True, exclude_none=True) if tool.annotations else {}
    )
    return {
        "name": tool.name,
        "description": tool.description,
        "inputSchema": tool.input_schema,
        "annotations": annotations,
    }


def tool_digest(tool: Tool) -> str:
    """sha256 of the canonical definition, independent of key order."""
    blob = json.dumps(
        definition_of(tool), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(blob.encode()).hexdigest()


_HINTS = (
    ("read_only", "read_only_hint"),
    ("destructive", "destructive_hint"),
    ("idempotent", "idempotent_hint"),
)


def check_against_pin(pin: Pin, tools: Sequence[Tool]) -> list[str]:
    """Human-readable differences between a pin and a served tool list (empty when they agree).

    A hint the server does not state (``None``) is not compared.
    """
    served = {t.name: t for t in tools}
    diffs: list[str] = []
    for name in sorted(served.keys() - pin.tools.keys()):
        diffs.append(f"{name}: served but not pinned")
    for name, pinned in pin.tools.items():
        tool = served.get(name)
        if tool is None:
            if pinned.offered:
                diffs.append(f"{name}: pinned as offered but not served")
            continue
        for ours, theirs in _HINTS:
            value = getattr(tool.annotations, theirs, None) if tool.annotations else None
            if value is not None and value != getattr(pinned, ours):
                diffs.append(f"{name}: {ours} pinned {getattr(pinned, ours)}, served {value}")
        if pinned.digest is not None and pinned.digest != tool_digest(tool):
            diffs.append(f"{name}: definition digest changed")
    return diffs
