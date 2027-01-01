"""Per-tool adapter hints (the Tier 3 adapter seam)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

__all__ = ["FieldHint", "ToolAnnotations", "ToolHint", "ToolKind", "declared"]

FieldHint = Literal["money", "count"]
ToolKind = Literal["read", "write"]


@dataclass(frozen=True, slots=True)
class ToolAnnotations:
    """A tool's MCP behaviour annotations (``readOnlyHint``, ``destructiveHint``,
    ``idempotentHint``, ``openWorldHint``); ``None`` = not declared. Plain data: core never
    imports ``mcp``."""

    read_only: bool | None = None
    destructive: bool | None = None
    idempotent: bool | None = None
    open_world: bool | None = None


@dataclass(frozen=True, slots=True)
class ToolHint:
    """``kind`` marks a tool read/write; ``field_hints`` maps flat paths to money/count;
    ``annotations`` carries the tool's declared MCP annotations, if any; ``has_schema`` says a
    captured schema (``core.schemas``) stands behind them (the "schemas" half of the regime, T-06).

    ``field_hints`` is copied into a read-only mapping, so a hint cannot change after
    construction (nor through the caller's original dict).
    """

    kind: ToolKind | None = None
    field_hints: Mapping[str, FieldHint] = field(default_factory=dict)
    annotations: ToolAnnotations | None = None
    has_schema: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "field_hints", MappingProxyType(dict(self.field_hints)))

    @property
    def declares(self) -> ToolKind | None:
        """What the tool is declared to be: ``kind``, or else what its own read-only annotation
        says. A server that lists its tools gives the annotation and no kind."""
        if self.kind is not None:
            return self.kind
        read_only = None if self.annotations is None else self.annotations.read_only
        return None if read_only is None else "read" if read_only else "write"

    def __reduce__(self) -> tuple[type[ToolHint], tuple[object, ...]]:
        # A mappingproxy does not pickle; rebuild through __init__ (process-pool workers).
        return (ToolHint, (self.kind, dict(self.field_hints), self.annotations, self.has_schema))


def declared(hints: Mapping[str, ToolHint], tool: str, kind: ToolKind) -> bool:
    """Is the tool declared to be of this kind? A tool that declares nothing is of none."""
    hint = hints.get(tool)
    return hint is not None and hint.declares == kind
