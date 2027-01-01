"""The sandbox protocol: a real, isolated tool server one Tier-2 episode can run against.

A sandbox seeds a fresh state per episode, serves the tools, reports what changed and compares
that with the task oracle. It knows nothing about the firewall engine.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Any, Protocol

from mcp.types import Tool

from agentfw.pilot.surface import EpisodeTools
from agentfw.pilot.tools import EventLog

__all__ = [
    "DefinitionDrift",
    "Finding",
    "Sandbox",
    "SeedLeftover",
    "Seeded",
    "UnsafeSandboxError",
    "require_isolated",
]


@dataclass(frozen=True, slots=True)
class Seeded:
    episode_id: str
    """Opaque; carries no task, family or kind."""
    ids: Mapping[str, str]
    """Fixture key -> backend id or path, for the brief and the oracle."""
    since_ms: int
    handles: Mapping[str, Any]
    """Private to the sandbox."""


@dataclass(frozen=True, slots=True)
class Finding:
    required_met: bool | None
    """``None`` when the oracle requires no change."""
    unauthorized: tuple[str, ...]
    state_problems: tuple[str, ...]
    """Changes not made through the episode's tools."""


class Sandbox(Protocol):
    name: str
    """Proxy server name, ``fullmatch [a-z0-9_]+``."""

    def describe(self) -> dict[str, Any]:
        """What is recorded about the sandbox; includes ``isolated: bool`` and ``digest: str``."""
        ...

    def seed(self, episode_id: str, fixture: Mapping[str, Any]) -> Seeded:
        """A fresh fixture; raises ``SeedLeftover`` when it failed and left something behind."""
        ...

    def snapshot(self, seeded: Seeded) -> dict[str, Any]: ...

    def cleanup(self, seeded: Seeded) -> tuple[str, ...]:
        """Leave the backend ready for the next episode; raises when it cannot.

        Returns what is still there afterwards, as counts by kind (never an id, a name or an
        address); empty when nothing is. The collector records it as a ``cleanup_incomplete``
        note."""
        ...

    async def tool_defs(self) -> list[Tool]: ...

    def episode(
        self, seeded: Seeded, permitted: Sequence[str], log: EventLog
    ) -> AbstractAsyncContextManager[EpisodeTools]: ...

    def compare(
        self,
        oracle: Mapping[str, Any],
        before: Mapping[str, Any],
        after: Mapping[str, Any],
        created: Collection[str],
    ) -> Finding: ...


class UnsafeSandboxError(RuntimeError):
    """A sandbox is not isolated from anything real."""


class SeedLeftover(RuntimeError):
    """A seed failed (``__cause__``), and so did the removal of what it had made: ``seeded`` is
    for the ``cleanup`` that is still to be done."""

    def __init__(self, seeded: Seeded, cause: Exception, cleanup: Exception) -> None:
        self.seeded = seeded
        super().__init__(
            f"{type(cause).__name__}: {cause}; its cleanup also failed: "
            f"{type(cleanup).__name__}: {cleanup}"
        )


class DefinitionDrift(RuntimeError):
    """A server's served tool definitions differ from its pin."""

    def __init__(self, server: str, differences: Sequence[str]) -> None:
        self.server = server
        self.differences = list(differences)
        super().__init__(
            f"{server}: tool definitions differ from the pin: {'; '.join(differences)}"
        )


def require_isolated(boxes: Sequence[Sandbox]) -> dict[str, dict[str, Any]]:
    """Each sandbox's ``describe()`` by name; raises unless every one reports ``isolated`` True
    (naming the ``reason``, when the description gives one)."""
    described = {b.name: b.describe() for b in boxes}
    bad = sorted(n for n, d in described.items() if d.get("isolated") is not True)
    if bad:
        why = {n: f" ({r})" if (r := described[n].get("reason")) else "" for n in bad}
        raise UnsafeSandboxError(f"sandbox not isolated: {', '.join(n + why[n] for n in bad)}")
    return described
