"""Counting by session (``learn_per_call``).

How usual something is shows in how many sessions do it. What one session does twenty times over it
says once; else one long session outweighs twenty short ones, and a single one with fifty odd
targets ends a check that all the others kept to. So the records behind such a share remember the
latest ``SESSIONS_MAX`` sessions, each by a hash of its name, with what it did.

A session that goes on for days counts once a day (UTC, ``session_day``). An agent may have three
that go on for months; counted once for good, each would say as much by one exception as by all that
it does every day, and three exceptions would end a check.

While one session alone has counted, on one day, there is nothing to compare it with, and what it
does again is all there is to go by.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Final, Self

import xxhash

__all__ = [
    "DAY_MS",
    "SESSIONS_MAX",
    "SESSIONS_MIN",
    "Kept",
    "drop_oldest",
    "session_day",
    "session_hash",
]

SESSIONS_MAX: Final = 64
SESSIONS_MIN: Final = 10  # what fewer bring says only that the agent is young
DAY_MS: Final = 86_400_000


@lru_cache(maxsize=4096)
def session_hash(name: str) -> str:
    return xxhash.xxh32_hexdigest(name.encode("utf-8", "surrogatepass"))


def session_day(name: str, ts_unix_ms: int) -> str:
    """What a session counts under on the day of that time. Begins with its hash."""
    return _on_day(name, ts_unix_ms // DAY_MS)


@lru_cache(maxsize=4096)
def _on_day(name: str, day: int) -> str:
    return f"{session_hash(name)}.{day}"


def drop_oldest(sessions: dict[str, Any]) -> None:
    """Forget the sessions that came first, beyond ``SESSIONS_MAX``."""
    while len(sessions) > SESSIONS_MAX:
        del sessions[next(iter(sessions))]


@dataclass(slots=True)
class Kept:
    """How many sessions kept to a habit, and how many broke it. A session counts once for either,
    whatever it does again; one that did both counts for both. (One that goes on for days is given
    another name every day: ``session_day``.)"""

    kept: int = 0
    broke: int = 0
    latest: dict[str, int] = field(default_factory=dict)  # 1: kept to it, 2: broke it, 3: both

    def add(self, session: str, kept: bool) -> None:
        who, what = session_hash(session), 1 if kept else 2
        did = self.latest.get(who, 0)
        if did & what:
            return
        self.latest[who] = did | what
        self.kept += kept
        self.broke += not kept
        drop_oldest(self.latest)

    def share(self) -> float | None:
        """How many of them kept to it; ``None`` while one session alone has counted."""
        return self.kept / (self.kept + self.broke) if len(self.latest) > 1 else None

    def to_list(self) -> list[object]:
        return [self.kept, self.broke, [[who, did] for who, did in self.latest.items()]]

    @classmethod
    def from_list(cls, d: Sequence[Any]) -> Self:
        kept, broke, latest = d
        return cls(int(kept), int(broke), {str(who): int(did) for who, did in latest})
