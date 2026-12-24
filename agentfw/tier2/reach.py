"""Waiting for the hosts an episode needs, before it starts.

A probe is a plain ``HEAD`` without credentials: any HTTP answer, an error status included, means
the host is reachable; a failed lookup or connection, or a timeout, means it is not.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import anyio
import httpx2

from agentfw.pilot.surface import MCP_URL as STRIPE_MCP_URL
from agentfw.pilot.tools import wall_ms
from agentfw.tier2.gh_rest import API as GITHUB_API
from agentfw.tier2.gh_surface import GITHUB_MCP_URL

__all__ = ["MODEL", "SANDBOX_URLS", "HostGate", "answers", "origin"]

logger = logging.getLogger(__name__)

MODEL = "model"
"""Key of the acting model's API host in ``HostGate.urls``; the other keys are sandbox names."""
SANDBOX_URLS: Mapping[str, tuple[str, ...]] = {
    "stripe": ("https://api.stripe.com/", STRIPE_MCP_URL),
    # /rate_limit is the one endpoint that does not count against GitHub's anonymous limit
    "github": (f"{GITHUB_API}/rate_limit", GITHUB_MCP_URL),
}
PROBE_TIMEOUT_S = 10.0


def origin(url: str) -> str:
    """Scheme, host and port of ``url`` alone: no user info, path or query."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    host = f"[{host}]" if ":" in host else host
    return f"{parts.scheme}://{host}{f':{parts.port}' if parts.port else ''}/"


async def answers(url: str, transport: httpx2.AsyncBaseTransport | None = None) -> bool:
    try:
        async with httpx2.AsyncClient(timeout=PROBE_TIMEOUT_S, transport=transport) as client:
            await client.head(url)
    except httpx2.HTTPError:
        return False
    return True


@dataclass(frozen=True, slots=True)
class HostGate:
    urls: Mapping[str, Sequence[str]]
    """What to probe, by ``MODEL`` or sandbox name; a name left out (a fake) needs no host."""
    probe: Callable[[str], Awaitable[bool]] = answers
    poll_s: float = 30.0
    max_wait_s: float = 3600.0
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], Awaitable[None]] = anyio.sleep

    async def wait(self, names: Sequence[str]) -> dict[str, Any] | None:
        """Return once every host of ``names`` answers, or after ``max_wait_s``.

        ``None`` when all answered at once, else a record of the wait (``reachable`` is false
        when the time was used up)."""
        urls = [u for name in names for u in self.urls.get(name, ())]
        start, started_ms = self.clock(), wall_ms()
        polls = 0
        seen_down: set[str] = set()
        while True:
            down = [u for u in urls if not await self.probe(u)]
            polls += 1
            if not down and polls == 1:
                return None
            hosts = {urlsplit(u).netloc for u in down}
            if hosts - seen_down:
                logger.warning("waiting for %s", ", ".join(sorted(hosts)))
            seen_down |= hosts
            waited = self.clock() - start
            if not down or waited >= self.max_wait_s:
                return {
                    "hosts": sorted(seen_down),
                    "unreachable": sorted(hosts),
                    "reachable": not down,
                    "started_ms": started_ms,
                    "ended_ms": wall_ms(),
                    "waited_s": round(waited, 3),
                    "polls": polls,
                }
            await self.sleep(min(self.poll_s, self.max_wait_s - waited))
