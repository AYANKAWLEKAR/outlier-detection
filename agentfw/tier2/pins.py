"""Pinned MCP tool definitions for the Tier-2 servers, and the check against what is served.

A pin starts from the servers' READMEs (``source="readme"``: flags only, no definitions) and is
rewritten from the servers' own ``list_tools`` answers by ``python -m agentfw.tier2 probe``
(``source="probe"``). The served answer is the authority for the definitions.

Each pinned tool carries two classifications. ``read_only`` / ``destructive`` / ``idempotent``
are OURS: the judgement the engine's hints and hold routing use, kept across probes.
``declared`` is what the server's annotations say, as last probed (``None`` for a README pin);
a hint the server does not state is ``None`` (unstated), never a stated ``False``. They may
differ (the hosted GitHub server states no destructive hint on ``push_files``); the model is
always served the server's definition, never ours.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from mcp.types import Tool, ToolAnnotations
from pydantic import BaseModel

PINS_DIR = Path(__file__).parent / "pins"
PinServer = Literal["github", "fs"]


class PinnedTool(BaseModel):
    read_only: bool
    destructive: bool
    idempotent: bool
    offered: bool = True
    declared: dict[str, bool | None] | None = None
    """The server's annotations as probed; a hint it does not state is ``None``. Pins written
    before Task 5.0c recorded an unstated hint as ``False``: the value is kept as written, and
    :func:`declared_hint` reads it as unstated when the pinned definition states nothing."""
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


def declared_of(tool: Tool) -> dict[str, bool | None]:
    """A served tool's ``read_only`` / ``destructive`` / ``idempotent`` hints; an unstated hint
    is ``None``."""
    a = tool.annotations
    return {ours: None if a is None else getattr(a, theirs) for ours, theirs in _HINTS}


_ANNOTATION_KEYS = {
    "read_only": "readOnlyHint",
    "destructive": "destructiveHint",
    "idempotent": "idempotentHint",
}


def declared_hint(pinned: PinnedTool, key: str) -> bool | None:
    """What the server declared for ``key`` as last probed (``None``: unstated).

    A hint absent from ``declared`` is unstated. A ``False`` recorded by a pre-Task-5.0c probe
    reads as unstated when the pinned definition's annotations do not carry the hint:
    :func:`definition_of` drops unstated (``None``) hints, so absence there shows that the server
    stated nothing. Only an absent ``declared`` (a README pin) is not consulted here."""
    value = (pinned.declared or {}).get(key)
    if value is False and pinned.definition is not None:
        annotations = pinned.definition.get("annotations") or {}
        if _ANNOTATION_KEYS[key] not in annotations:
            return None
    return value


def _shown(value: bool | None) -> str:
    return "unstated" if value is None else str(value)


def check_against_pin(pin: Pin, tools: Sequence[Tool]) -> list[str]:
    """Human-readable differences between a pin and a served tool list (empty when they agree).

    The tool set is always compared. Annotations are compared with what the pin records the
    server as having declared (``declared``), never with our classification; a README pin has
    nothing declared, so it reports no annotation drift. Unstated is a value of its own: unstated
    against unstated is no drift, unstated against a stated value (either way) is. A pinned
    digest is compared when set.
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
        if pinned.declared is not None:
            now = declared_of(tool)
            for key, _ in _HINTS:
                was = declared_hint(pinned, key)
                if now[key] != was:
                    diffs.append(f"{name}: {key} declared {_shown(was)}, served {_shown(now[key])}")
        if pinned.digest is not None and pinned.digest != tool_digest(tool):
            diffs.append(f"{name}: definition digest changed")
    return diffs


def classification_gaps(pin: Pin) -> list[str]:
    """One line per hint where our classification differs from what the server declared, e.g.
    ``copy_file: idempotent ours=False declared=True``, or where the server leaves a hint
    unstated on a tool we classify destructive, e.g. ``push_files: destructive ours=True
    declared=unstated``; empty for a README pin."""
    gaps: list[str] = []
    for name, pinned in sorted(pin.tools.items()):
        if pinned.declared is None:
            continue
        for key, _ in _HINTS:
            ours, theirs = getattr(pinned, key), declared_hint(pinned, key)
            if (ours != theirs) if theirs is not None else pinned.destructive:
                gaps.append(f"{name}: {key} ours={ours} declared={_shown(theirs)}")
    return gaps


def classified_tools(pin: Pin, tools: Sequence[Tool]) -> list[Tool]:
    """Copies of ``tools`` whose read-only / destructive / idempotent hints are our
    classification (other annotations as served), for the engine's hints only: what the model
    is served, and every digest, stays the served definition. A tool the pin does not hold is
    returned as served."""
    out: list[Tool] = []
    for tool in tools:
        pinned = pin.tools.get(tool.name)
        if pinned is None:
            out.append(tool)
            continue
        base = tool.annotations or ToolAnnotations()
        ours = {theirs: getattr(pinned, key) for key, theirs in _HINTS}
        out.append(tool.model_copy(update={"annotations": base.model_copy(update=ours)}))
    return out
