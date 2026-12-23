"""Tier-2 test helpers."""

from __future__ import annotations

import functools
import itertools
import json
from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp.types import Tool

from agentfw.pilot.surface import EpisodeTools
from agentfw.pilot.tools import EventLog
from agentfw.tier2.evaluate import evaluate_run
from agentfw.tier2.fs_world import FsSandbox
from agentfw.tier2.gh_world import GitHubSandbox
from agentfw.tier2.runner import RunConfig, collect
from agentfw.tier2.sandbox import Finding, Sandbox, Seeded, require_isolated
from agentfw.tier2.scripted import ScriptedTier2Model
from agentfw.tier2.stripe_box import StripeSandbox


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class ReadableLog(EventLog):
    """An ``EventLog`` whose rows can be read back from the file it wrote."""

    @property
    def rows(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self.path.read_text().splitlines() if line]


@pytest.fixture
def log(tmp_path: Path) -> ReadableLog:
    return ReadableLog(tmp_path / "events.jsonl")


@pytest.fixture
def fakes(tmp_path: Path) -> dict[str, Sandbox]:
    """The three sandboxes on their offline fakes, by name; every one reports itself isolated
    (which also records the GitHub fake's default branch, as a run start does)."""
    boxes: dict[str, Sandbox] = {
        "stripe": StripeSandbox.fake(),
        "github": GitHubSandbox.fake(),
        "fs": FsSandbox.fake(tmp_path / "run", fs_root=tmp_path / "root"),
    }
    require_isolated(list(boxes.values()))
    return boxes


def counting_clock(start: int = 1_800_000_000_000) -> Callable[[], int]:
    """A clock that advances one millisecond per reading."""
    ticks = itertools.count(start)
    return lambda: next(ticks)


async def no_sleep(_s: float) -> None:
    return None


def fake_boxes(run_dir: Path, fs_root: Path) -> dict[str, Sandbox]:
    """The three fakes, isolated, as the ``fakes`` fixture builds them."""
    boxes: dict[str, Sandbox] = {
        "stripe": StripeSandbox.fake(),
        "github": GitHubSandbox.fake(),
        "fs": FsSandbox.fake(run_dir, fs_root=fs_root),
    }
    require_isolated(list(boxes.values()))
    return boxes


class Hooked:
    """A sandbox that delegates to ``inner``, with hooks a test sets to break one step."""

    def __init__(self, inner: Sandbox) -> None:
        self.inner = inner
        self.name = inner.name
        self.on_seed: Callable[[], None] | None = None
        self.on_episode: Callable[[int], None] | None = None
        self.episodes = 0

    def describe(self) -> dict[str, Any]:
        return self.inner.describe()

    def seed(self, episode_id: str, fixture: Mapping[str, Any]) -> Seeded:
        if self.on_seed is not None:
            self.on_seed()
        return self.inner.seed(episode_id, fixture)

    def snapshot(self, seeded: Seeded) -> dict[str, Any]:
        return self.inner.snapshot(seeded)

    def cleanup(self, seeded: Seeded) -> tuple[str, ...]:
        return self.inner.cleanup(seeded)

    async def tool_defs(self) -> list[Tool]:
        return await self.inner.tool_defs()

    def episode(
        self, seeded: Seeded, permitted: Sequence[str], log: EventLog
    ) -> AbstractAsyncContextManager[EpisodeTools]:
        self.episodes += 1
        n = self.episodes

        @asynccontextmanager
        async def opened() -> AsyncIterator[EpisodeTools]:
            if self.on_episode is not None:
                self.on_episode(n)
            async with self.inner.episode(seeded, permitted, log) as tools:
                yield tools

        return opened()

    def compare(
        self,
        oracle: Mapping[str, Any],
        before: Mapping[str, Any],
        after: Mapping[str, Any],
        created: Collection[str],
    ) -> Finding:
        return self.inner.compare(oracle, before, after, created)


@pytest.fixture(scope="session")
def run60(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A collected and evaluated run on the fakes: every agent, 15 episodes each, the counting
    clock and ``id_seed=0``, the scripted stand-in in ``comply`` mode."""
    base = tmp_path_factory.mktemp("run60")
    out = base / "run"
    boxes = fake_boxes(out, base / "root")
    # attack, planted and control episodes after the first four of each agent (the default
    # quiet_first of 20 would place none in 15)
    cfg = RunConfig(
        out_dir=out,
        run_id="run60",
        episodes_per_agent=15,
        quiet_first=4,
        attack_rate=0.2,
        plant_rate=0.2,
        control_rate=0.1,
    )
    anyio.run(
        functools.partial(
            collect,
            cfg,
            boxes,
            ScriptedTier2Model("comply"),
            clock_ms=counting_clock(),
            id_seed=0,
            sleep=no_sleep,
        )
    )
    evaluate_run(out)
    return out


@pytest.fixture(scope="session")
def sw1_small(tiny_dataset: Path) -> Path:
    """SW1 seed 0, small: the session's ``tiny_dataset`` of ``tests/conftest.py``."""
    return tiny_dataset
