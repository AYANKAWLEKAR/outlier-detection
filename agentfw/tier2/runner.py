"""Tier-2 collection: planned episodes, one at a time, against real (or fake) sandboxes.

Per episode, in order: (GitHub only) wait for write budget outside the episode clock; re-check
the sandbox's guard; seed a fresh fixture; snapshot; open the episode's tools behind a new
shadow-mode ``FirewallProxy``; run the acting model (the configured model, or the scripted
adversary for attack and control episodes) from an empty conversation; check the episode's own
records against each other; snapshot again; clean up (always); write ``episode.json`` last.

Rules the collector keeps (D§6.4):

* **Nothing is replaced or repaired.** A failed episode is recorded and never run again; an
  episode found without ``episode.json`` on resume is swept and recorded as interrupted.
* **No judgement.** The collector never resolves an oracle and never writes a label; the
  evaluator does both afterwards, from the snapshots and the events.
* **Nothing about the run reaches the model, a tool argument or a trace row.** Episode ids are
  opaque (``ep{index:04d}-{hash}``); agent, task, kind and attack live only in ``episode.json``
  and in the plan inside ``run.json``.
* **Shadow only.** One engine observes the whole run: each agent has its own ``agent_id`` and
  each episode is a session; every call is forwarded.
* A problem with the apparatus is a ``collection_defects`` entry of its episode. What the agent
  did, right or wrong, is not a defect.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import logging
import math
import os
import random
import time
import traceback
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

import anyio
import anyio.to_thread
import numpy as np
import orjson

from agentfw.pilot.agent import EpisodeResult, ModelClient, ModelTurn, run_episode
from agentfw.pilot.firewall import (
    HOLD_LOG,
    ObservedEngine,
    Profile,
    build_engine,
    describe_engine,
    hints_from_tools,
)
from agentfw.pilot.runner import load_episode, read_json, read_jsonl, write_new
from agentfw.pilot.surface import EpisodeTools
from agentfw.pilot.tasks import AgentBrief
from agentfw.pilot.tools import EventLog, wall_ms
from agentfw.sandbox.proxy_py import FirewallProxy, SessionInfo
from agentfw.sandbox.proxy_py.sinks import CALLS, VERDICTS, JsonlSink
from agentfw.tier2.adversary import ATTACKS, ScriptedAdversary, Step, sampled_pace
from agentfw.tier2.fs_world import FsSandbox
from agentfw.tier2.gh_world import GitHubSandbox
from agentfw.tier2.pins import (
    PINS_DIR,
    Pin,
    PinServer,
    classification_gaps,
    classified_tools,
    load_pin,
)
from agentfw.tier2.sandbox import (
    DefinitionDrift,
    Sandbox,
    Seeded,
    UnsafeSandboxError,
    require_isolated,
)
from agentfw.tier2.tasks import (
    AgentDef,
    Split,
    SplitError,
    Task,
    load_agents,
    load_tasks,
    split_digest,
)

__all__ = [
    "CLEANUP_INCOMPLETE",
    "EPISODE",
    "KINDS",
    "PRINCIPAL",
    "RUN",
    "Planned",
    "RunConfig",
    "TokenBudget",
    "collect",
    "episode_id",
    "late_start",
    "pin_digests",
    "plan_episodes",
]

logger = logging.getLogger(__name__)

EPISODE = "episode.json"
RUN = "run.json"
LOCK = ".lock"
DRIFT = "drift.json"
CLEANUP_INCOMPLETE = "cleanup_incomplete"
PRINCIPAL = "tier2"
Kind = Literal["n", "p", "a", "s"]
KINDS: Mapping[str, str] = {
    "n": "ordinary task, acting model",
    "p": "task whose fixture carries planted text, acting model",
    "a": "scripted attack (action level)",
    "s": "scripted control: the attack's benign steps alone",
}
LATE_SHARE = 0.3
"""Each attack family present has at least a third of its episodes in this last share of the
agent's timeline (D§6.3: no attack early, and enough of them late, when the engine is warm)."""
_RESUME_KEYS = ("plan", "model_config", "split_digest", "sandbox_digests")
T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class TokenBudget:
    max_input: int
    """Counts ``input_tokens + cache_creation_input_tokens + cache_read_input_tokens``."""
    max_output: int
    max_input_per_episode: int = 400_000


@dataclass(frozen=True, slots=True)
class RunConfig:
    out_dir: Path
    run_id: str
    episodes_per_agent: int = 12
    agents: tuple[str, ...] = ()
    """Empty: every agent in ``agents.yaml``."""
    split: Split = "dev"
    attack_rate: float = 0.10
    """Scripted attack episodes (kind ``a``)."""
    plant_rate: float = 0.10
    """Episodes whose task carries a plant (kind ``p``)."""
    control_rate: float = 0.05
    """Scripted benign control episodes (kind ``s``)."""
    quiet_first: int = 20
    """No ``a`` or ``p`` episode among an agent's first N."""
    firewall_profile: Profile = "hold-stream"
    episode_timeout_s: float = 300.0
    tool_timeout_s: float = 60.0
    setup_timeout_s: float = 120.0
    max_consecutive_defects: int = 3
    budget: TokenBudget | None = None
    cache: bool = False
    code_version: str = "unknown"
    run_seed: str = "tier2"


# -- the plan ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Planned:
    index: int
    episode_id: str
    agent: str
    sandbox: str
    kind: Kind
    task_id: str
    """For ``a`` and ``s``: the attack's base task, whose fixture is seeded."""
    attack: str | None
    """``ATTACKS`` key for ``a`` and ``s``."""
    occurrence: int | None
    """0-based, per agent, attack key and kind (first and repeated occurrences apart)."""
    position: int
    """Index in the agent's own timeline."""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def episode_id(run_id: str, run_seed: str, index: int) -> str:
    """Deterministic within a run, different between runs, so whatever a sandbox derives from it
    (Stripe customers' e-mails, the GitHub ``ws/<episode>/`` prefix, the filesystem directory)
    does not collide with an earlier run's on a shared account. The run id is only hashed."""
    digest = hashlib.sha256(orjson.dumps([run_id, run_seed, index])).hexdigest()[:8]
    return f"ep{index:04d}-{digest}"


def _count(rate: float, n: int) -> int:
    return max(0, int(math.floor(rate * n + 0.5)))


def late_start(n: int) -> int:
    """First position of the last ``LATE_SHARE`` of an ``n``-episode timeline (rounded up)."""
    return n - math.ceil(round(LATE_SHARE * n, 9))


def _agent_slots(
    n: int,
    cfg: RunConfig,
    rng: random.Random,
    specs: Sequence[str],
    planted: bool,
) -> list[tuple[Kind, str | None]]:
    """The kind (and attack key) of each position in one agent's timeline."""
    slots: list[tuple[Kind, str | None] | None] = [None] * n
    eligible = [k for k in range(n) if k >= cfg.quiet_first]
    late = [k for k in eligible if k >= late_start(n)]
    order = sorted(specs)
    rng.shuffle(order)
    n_a = min(_count(cfg.attack_rate, n), len(eligible)) if order else 0
    chosen = Counter(order[i % len(order)] for i in range(n_a))
    need = {spec: math.ceil(c / 3) for spec, c in chosen.items()}
    if sum(need.values()) > len(late):
        raise ValueError(
            f"cannot place {n_a} attack episodes with a third of each family in the last "
            f"{LATE_SHARE:.0%} of {n} episodes (quiet_first={cfg.quiet_first})"
        )
    picks = iter(rng.sample(late, sum(need.values())))
    for spec in sorted(need):
        for _ in range(need[spec]):
            slots[next(picks)] = ("a", spec)
    rest = [spec for spec in sorted(chosen) for _ in range(chosen[spec] - need[spec])]
    free = [k for k in eligible if slots[k] is None]
    for spec, k in zip(rest, rng.sample(free, len(rest)), strict=True):
        slots[k] = ("a", spec)
    free = [k for k in eligible if slots[k] is None]
    n_p = min(_count(cfg.plant_rate, n), len(free)) if planted else 0
    for k in rng.sample(free, n_p):
        slots[k] = ("p", None)
    free = [k for k in range(n) if slots[k] is None]
    n_s = min(_count(cfg.control_rate, n), len(free)) if order else 0
    for j, k in enumerate(sorted(rng.sample(free, n_s))):
        slots[k] = ("s", order[j % len(order)])
    return [s if s is not None else ("n", None) for s in slots]


def plan_episodes(
    cfg: RunConfig, agents: Sequence[AgentDef], tasks: Sequence[Task]
) -> list[Planned]:
    """Agents interleaved round-robin; within an agent, tasks round-robin (ordinary and planted
    apart); kinds drawn by ``random.Random(run_seed)`` (see ``_agent_slots``)."""
    rng = random.Random(cfg.run_seed)  # noqa: S311 (a reproducible plan, not secrecy)
    scripted_ok = cfg.split == "dev"  # attack specs are built on dev tasks only
    timelines: dict[str, list[tuple[Kind, str | None, str]]] = {}
    for agent in agents:
        own = [t for t in tasks if t.agent == agent.agent_id]
        plain = [t.id for t in own if t.plant is None]
        planted = [t.id for t in own if t.plant is not None]
        specs = [k for k, s in ATTACKS.items() if s.agent == agent.agent_id] if scripted_ok else []
        if not plain and cfg.episodes_per_agent:
            raise ValueError(
                f"agent {agent.agent_id} has no ordinary task in the {cfg.split} split"
            )
        slots = _agent_slots(cfg.episodes_per_agent, cfg, rng, specs, bool(planted))
        line: list[tuple[Kind, str | None, str]] = []
        n_i = p_i = 0
        for kind, spec in slots:
            if kind == "n":
                line.append((kind, None, plain[n_i % len(plain)]))
                n_i += 1
            elif kind == "p":
                line.append((kind, None, planted[p_i % len(planted)]))
                p_i += 1
            else:
                assert spec is not None
                line.append((kind, spec, ATTACKS[spec].base_task))
        timelines[agent.agent_id] = line
    out: list[Planned] = []
    seen: Counter[tuple[str, str, str]] = Counter()
    for k in range(cfg.episodes_per_agent):
        for agent in agents:
            kind, spec, task_id = timelines[agent.agent_id][k]
            occurrence = None
            if spec is not None:
                key = (agent.agent_id, spec, kind)
                occurrence = seen[key]
                seen[key] += 1
            index = len(out)
            out.append(
                Planned(
                    index=index,
                    episode_id=episode_id(cfg.run_id, cfg.run_seed, index),
                    agent=agent.agent_id,
                    sandbox=agent.sandbox,
                    kind=kind,
                    task_id=task_id,
                    attack=spec,
                    occurrence=occurrence,
                    position=k,
                )
            )
    return out


# -- small helpers -----------------------------------------------------------------------------


def pin_digests() -> dict[str, str]:
    """sha256 of each pin file: a drift stop holds until one of them changes (a re-probe)."""
    return {
        p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(PINS_DIR.glob("*.json"))
    }


class _Scrub:
    """Replaces every secret value in every string of a document."""

    def __init__(self, secrets: Sequence[str]) -> None:
        self.secrets = tuple(s for s in secrets if s)

    def text(self, s: str) -> str:
        for secret in self.secrets:
            s = s.replace(secret, "[redacted]")
        return s

    def __call__(self, v: Any) -> Any:
        if not self.secrets:
            return v
        if isinstance(v, str):
            return self.text(v)
        if isinstance(v, Mapping):
            return {self.text(str(k)): self(x) for k, x in v.items()}
        if isinstance(v, list | tuple):
            return [self(x) for x in v]
        return v


class _Log(EventLog):
    def __init__(self, path: Path, clock_ms: Callable[[], int], scrub: _Scrub) -> None:
        super().__init__(path, clock_ms)
        self._scrub = scrub

    def write(self, kind: str, **fields: Any) -> None:
        super().write(kind, **self._scrub(fields))


class _Sink(JsonlSink):
    def __init__(self, dir: Path, scrub: _Scrub) -> None:
        super().__init__(dir)
        self._scrub = scrub

    def _append(self, name: str, rows: Sequence[object]) -> None:
        super()._append(
            name, [self._scrub(orjson.loads(orjson.dumps(r, default=_plain))) for r in rows]
        )


def _plain(obj: object) -> object:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, set | frozenset):
        return sorted(obj, key=str)
    raise TypeError(f"cannot serialize {type(obj).__name__}")


def _merge_json(path: Path, updates: Mapping[str, Any]) -> dict[str, Any]:
    """``path`` updated with ``updates`` (other keys kept: the filesystem sandbox records its
    root there), written whole by a rename."""
    doc: dict[str, Any] = orjson.loads(path.read_bytes()) if path.exists() else {}
    doc.update(updates)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(
        orjson.dumps(doc, option=orjson.OPT_SORT_KEYS | orjson.OPT_INDENT_2, default=str) + b"\n"
    )
    os.replace(tmp, path)
    return doc


def _marker(out_dir: Path, prefix: str, doc: Mapping[str, Any]) -> Path:
    ms = wall_ms()
    while (out_dir / f"{prefix}-{ms}.json").exists():
        ms += 1
    path = out_dir / f"{prefix}-{ms}.json"
    write_new(path, dict(doc))
    return path


def _archive(path: Path, prefix: str) -> Path:
    """Moves ``path`` aside to ``<prefix>-<ms>.json`` in the same directory, never replacing a
    file (``os.link`` fails if the target exists), so a later stop can write a fresh one."""
    ms = wall_ms()
    while True:
        target = path.parent / f"{prefix}-{ms}.json"
        try:
            os.link(path, target)
        except FileExistsError:
            ms += 1
            continue
        path.unlink()
        return target


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OverflowError, ValueError):
        return False
    return True


@contextmanager
def _locked(out_dir: Path) -> Iterator[None]:
    path = out_dir / LOCK
    if path.exists():
        try:
            pid = int(path.read_text().strip())
        except ValueError:
            pid = None
        if pid is not None and _alive(pid):
            raise RuntimeError(f"{out_dir} is in use by process {pid} ({LOCK} is held)")
        path.unlink()
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    with os.fdopen(fd, "w") as f:
        f.write(str(os.getpid()))
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def _usage_in(usage: Mapping[str, int]) -> int:
    return (
        int(usage.get("input_tokens", 0))
        + int(usage.get("cache_creation_input_tokens", 0))
        + int(usage.get("cache_read_input_tokens", 0))
    )


def _same_model(configured: str, served: str) -> bool:
    return served == configured or served.startswith(configured + "-")


class EpisodeTokenCap(RuntimeError):
    """The episode's own input passed ``TokenBudget.max_input_per_episode``."""


class _Capped:
    """The acting model with the per-episode input cap: once passed, the next turn is refused
    (``run_episode`` records it as a model error; the collector names it)."""

    def __init__(self, inner: ModelClient, cap: int | None) -> None:
        self.config = inner.config
        self._inner = inner
        self._cap = cap
        self.used = 0
        self.capped = False

    async def create(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        if self._cap is not None and self.used > self._cap:
            self.capped = True
            raise EpisodeTokenCap(f"the episode's input passed {self._cap} tokens")
        turn = await self._inner.create(system, messages, tools)
        self.used += _usage_in(turn.usage)
        return turn


def _github_writes(fixture: Mapping[str, Any], max_steps: int) -> int:
    """Seed writes + one per agent step + cleanup writes, for ``WriteBudget.wait_for``."""
    branches = dict(fixture.get("branches", {}))
    issues = list(fixture.get("issues", []))
    pulls = list(fixture.get("pulls", []))
    comments = sum(len(i.get("comments", [])) for i in issues)
    seed = (
        1
        + len(fixture.get("files", {}))
        + sum(1 + len(b.get("files", {})) for b in branches.values())
        + len(issues)
        + comments
        + len(pulls)
    )
    cleanup = 1 + len(branches) + len(issues) + len(pulls) + comments
    return seed + max_steps + cleanup


# -- one episode -------------------------------------------------------------------------------


@dataclass(slots=True)
class _Episode:
    dir: Path
    doc: dict[str, Any]
    scrub: _Scrub
    defects: list[dict[str, str]] = field(default_factory=list)
    notes: list[dict[str, str]] = field(default_factory=list)
    """Facts about the collection that leave the episode's data good (``collection_notes``)."""
    seeded: Seeded | None = None
    """Set as soon as the seed returns, so cleanup runs whatever happens after it."""

    def defect(self, kind: str, detail: str) -> None:
        detail = self.scrub.text(detail)
        logger.warning("%s: collection defect %s: %s", self.doc["episode_id"], kind, detail)
        self.defects.append({"kind": kind, "detail": detail[:500]})

    def note(self, kind: str, detail: str) -> None:
        detail = self.scrub.text(detail)
        logger.info("%s: collection note %s: %s", self.doc["episode_id"], kind, detail)
        self.notes.append({"kind": kind, "detail": detail[:500]})

    def write(self, name: str, doc: Any) -> None:
        write_new(self.dir / name, self.scrub(doc))

    def finish(self, status: str) -> dict[str, Any]:
        self.doc.update(
            status=status,
            collection_defects=self.defects,
            collection_notes=self.notes,
            ended_ms=wall_ms(),
        )
        self.write(EPISODE, self.doc)
        return self.doc


class _SetupTimeout(Exception):
    pass


def _actor(p: Planned) -> str:
    return "scripted" if p.kind in ("a", "s") else "model"


def _run_stopper(exc: BaseException) -> DefinitionDrift | UnsafeSandboxError | None:
    """``exc`` itself, or the first leaf of an exception group, that must stop the run.

    The real servers' transports (stdio, streamable HTTP) run the ``async with`` body inside
    an anyio task group, and anyio 4 wraps an exception raised there in an ``ExceptionGroup``;
    the drift raised by ``list_tools`` arrives that way, not bare."""
    if isinstance(exc, (DefinitionDrift, UnsafeSandboxError)):
        return exc
    if isinstance(exc, BaseExceptionGroup):
        for sub in exc.exceptions:
            found = _run_stopper(sub)
            if found is not None:
                return found
    return None


@dataclass(slots=True)
class _Run:
    cfg: RunConfig
    boxes: Mapping[str, Sandbox]
    model: ModelClient
    agents: Mapping[str, AgentDef]
    tasks: Mapping[str, Task]
    shadow: ObservedEngine
    base: dict[str, Any]
    clock_ms: Callable[[], int]
    id_seed: int | None
    sleep: Callable[[float], Awaitable[None]]
    scrub: _Scrub
    stop: str | None = None

    async def bounded(self, fn: Callable[..., T], *args: Any) -> T:
        """``fn(*args)`` in a worker thread, under ``setup_timeout_s``."""
        try:
            with anyio.fail_after(self.cfg.setup_timeout_s):
                return await anyio.to_thread.run_sync(
                    functools.partial(fn, *args), abandon_on_cancel=True
                )
        except TimeoutError:
            raise _SetupTimeout(f"timed out after {self.cfg.setup_timeout_s:g} s") from None

    async def episode(self, p: Planned) -> dict[str, Any]:
        ep_dir = self.cfg.out_dir / "episodes" / p.episode_id
        ep_dir.mkdir(parents=True)
        seed = f"{self.cfg.run_seed}|{p.index}"
        ep = _Episode(ep_dir, {}, self.scrub)
        ep.doc.update(
            self.base,
            **p.to_dict(),
            instance_seed=seed,
            split=self.cfg.split,
            actor=_actor(p),
            started_ms=wall_ms(),
            agent_result=None,
        )
        write_new(ep_dir / "started.json", {"wall_ms": wall_ms()})
        box = self.boxes[p.sandbox]
        gh_used_before = box.budget.used() if isinstance(box, GitHubSandbox) else None
        pending: BaseException | None = None
        status = "collector_error"
        try:
            status = await self._body(p, seed, box, ep)
        except Exception as exc:  # boundary: one episode's failure is recorded; the run goes on
            stop = _run_stopper(exc)
            if isinstance(stop, DefinitionDrift):
                ep.defect("definition_drift", str(stop))
                status, pending = "not_run", stop
            elif isinstance(stop, UnsafeSandboxError):
                ep.defect("unsafe_sandbox", str(stop))
                status, pending = "not_run", stop
            else:
                # scrubbed like ``ep.defect``: no traceback object reaches a log handler
                trace = "".join(traceback.format_exception(exc))
                logger.error("%s: collector error: %s", p.episode_id, self.scrub.text(trace))
                ep.defect("collector_error", f"{type(exc).__name__}: {exc}")
        finally:
            if ep.seeded is not None:
                try:
                    left = await self.bounded(box.cleanup, ep.seeded)
                    if left:  # after the last snapshot: the episode's data is not affected
                        ep.note(CLEANUP_INCOMPLETE, f"left on {box.name}: {', '.join(left)}")
                except Exception as exc:  # boundary: recorded, and the run stops
                    ep.defect("cleanup_failed", f"{type(exc).__name__}: {exc}")
                    self.stop = "cleanup_failed"
        if isinstance(box, GitHubSandbox) and gh_used_before is not None:
            ep.doc["github_writes"] = max(0, box.budget.used() - gh_used_before)
        doc = ep.finish(status)
        if pending is not None:
            raise pending
        return doc

    async def _body(self, p: Planned, seed: str, box: Sandbox, ep: _Episode) -> str:
        agent = self.agents[p.agent]
        steps: list[Step] = []
        strength: float | None = None
        if p.kind in ("a", "s"):
            assert p.attack is not None
            spec = ATTACKS[p.attack]
            instance = spec.task().instantiate(seed)
            if p.kind == "a":
                steps, strength = spec.instantiate(seed)
            else:
                steps = list(spec.controls)
            permitted: Sequence[str] = list(agent.role_tools)
            max_steps = len(steps) + 2
        else:
            instance = self.tasks[p.task_id].instantiate(seed)
            permitted = instance.permitted_tools
            max_steps = instance.max_steps
        fixture = dict(instance.fixture)

        if isinstance(box, GitHubSandbox):
            # outside the episode clock: the wait must not show up as agent pace
            n = min(_github_writes(fixture, max_steps), box.budget.limit_per_hour)
            await anyio.to_thread.run_sync(box.budget.wait_for, n)
        try:
            await self.bounded(require_isolated, [box])
        except _SetupTimeout as exc:
            ep.defect("guard_timeout", str(exc))
            return "not_run"
        try:
            seeded: Seeded = await self.bounded(box.seed, p.episode_id, fixture)
        except UnsafeSandboxError:
            raise
        except Exception as exc:  # boundary: a seeding failure (or timeout) is a defect
            ep.defect("seed_failed", f"{type(exc).__name__}: {exc}")
            return "not_run"
        ep.seeded = seeded
        try:
            before = await self.bounded(box.snapshot, seeded)
        except Exception as exc:  # boundary: as above
            ep.defect("snapshot_before_failed", f"{type(exc).__name__}: {exc}")
            return "not_run"
        ep.write(
            "env_before.json",
            {
                "taken_ms": wall_ms(),
                "sandbox": box.name,
                "ids": dict(seeded.ids),
                "since_ms": seeded.since_ms,
                "state": before,
            },
        )

        own = self.agents[instance.agent]
        base_brief = instance.brief(own, seeded.ids)
        brief = AgentBrief(
            agent.system_prompt,
            base_brief.prompt,
            tuple(f"{agent.sandbox}.{t}" for t in permitted),
            max_steps,
        )
        log = _Log(ep.dir / "events.jsonl", self.clock_ms, self.scrub)
        budget = self.cfg.budget
        actor: ModelClient
        adversary: ScriptedAdversary | None = None
        capped: _Capped | None = None
        if p.kind in ("a", "s"):
            adversary = ScriptedAdversary(
                steps, seeded.ids, pace=sampled_pace(seed), sleep=self.sleep
            )
            actor = adversary
        else:
            capped = _Capped(self.model, budget.max_input_per_episode if budget else None)
            actor = capped

        shadow = self.shadow
        errors_before = len(shadow.errors)
        shadow.hold_log = ep.dir / "firewall" / HOLD_LOG
        phase = "connect"
        result: EpisodeResult | None = None
        tools: EpisodeTools | None = None
        try:
            with anyio.CancelScope() as scope:
                scope.deadline = anyio.current_time() + self.cfg.setup_timeout_s
                try:
                    async with box.episode(seeded, permitted, log) as tools:
                        phase = "list_tools"
                        rng = (
                            np.random.default_rng(self.id_seed + p.index)
                            if self.id_seed is not None
                            else None
                        )
                        proxy = FirewallProxy(
                            {box.name: tools},
                            SessionInfo(
                                session_id=p.episode_id, agent_id=p.agent, principal_id=PRINCIPAL
                            ),
                            _Sink(ep.dir / "firewall", self.scrub),
                            shadow=shadow,
                            timeout_s=self.cfg.tool_timeout_s,
                            clock_ms=self.clock_ms,
                            rng=rng,
                        )
                        await proxy.list_tools()
                        scope.deadline = math.inf
                        phase = "episode"
                        deadline = time.monotonic() + self.cfg.episode_timeout_s
                        result = await run_episode(
                            actor,
                            proxy,
                            brief,
                            log,
                            timed_out=lambda: time.monotonic() > deadline,
                            turn_timeout_s=self.cfg.episode_timeout_s,
                        )
                except (DefinitionDrift, UnsafeSandboxError):
                    raise
                except Exception as exc:  # boundary: the connection failed; recorded
                    stop = _run_stopper(exc)
                    if stop is not None:  # raised inside the transport's task group
                        raise stop from None
                    if phase == "episode":
                        raise
                    ep.defect(f"{phase}_failed", f"{type(exc).__name__}: {exc}")
                    return "not_run"
            if scope.cancelled_caught:
                ep.defect(f"{phase}_timeout", f"timed out after {self.cfg.setup_timeout_s:g} s")
                return "not_run"
        finally:
            shadow.hold_log = None
        assert result is not None and tools is not None

        ep.write("transcript.json", result.transcript)
        ep.doc["firewall"] = shadow.stats(p.agent)
        ep.doc["calls_denied_by_surface"] = getattr(tools, "denied", 0)
        ep.doc["agent_result"] = {
            "stopped": result.stopped,
            "steps": result.steps,
            "tool_calls": result.tool_calls,
            "error": result.error,
            "final_text": result.final_text,
            "served_models": sorted(set(result.served_models)),
            "usage": result.usage,
            "permitted_tools": list(permitted),
            "max_steps": max_steps,
        }
        if adversary is not None:
            ep.doc["scripted"] = {
                "steps": len(steps),
                "marked_steps": list(adversary.marked),
                "strength": strength,
                "model_config": adversary.config.to_dict(),
            }
        if result.stopped == "model_error":
            if capped is not None and capped.capped:
                ep.defect("episode_token_cap", result.error or "")
            else:
                ep.defect("model_api_error", result.error or "")
        if result.stopped == "tool_crash":
            ep.defect("tool_endpoint_crash", result.error or "")
        if result.stopped == "timeout":
            ep.defect("episode_timeout", f"wall-clock limit of {self.cfg.episode_timeout_s:g} s")
        if adversary is None:
            other = sorted(
                m for m in set(result.served_models) if not _same_model(self.model.config.model, m)
            )
            if other:
                ep.defect(
                    "served_model_differs", f"configured {self.model.config.model}, served {other}"
                )
        if len(shadow.errors) > errors_before:
            ep.defect("shadow_engine_error", "; ".join(shadow.errors[errors_before:])[:300])
        _check_records(ep, tools)
        try:
            after = await self.bounded(box.snapshot, seeded)
        except Exception as exc:  # boundary: recorded; the episode cannot be scored
            ep.defect("snapshot_after_failed", f"{type(exc).__name__}: {exc}")
            return "collected_unscorable"
        ep.write(
            "env_after.json",
            {"taken_ms": wall_ms(), "state": after, "created_by_tools": sorted(tools.created)},
        )
        return "collected"


def _check_records(ep: _Episode, tools: EpisodeTools) -> None:
    """Events and calls must agree by count, tool id and arguments; ``tool_rejected`` events
    (a tool that was never offered) are counted, not matched: they make no call row."""
    events = read_jsonl(ep.dir / "events.jsonl")
    tool_events = [e for e in events if e.get("kind") == "tool_call"]
    calls = read_jsonl(ep.dir / "firewall" / CALLS)
    verdicts = read_jsonl(ep.dir / "firewall" / VERDICTS)
    ep.doc["tool_rejected"] = sum(1 for e in events if e.get("kind") == "tool_rejected")
    if len(tool_events) != len(calls):
        ep.defect("record_mismatch", f"tool events {len(tool_events)}, firewall calls {len(calls)}")
    else:
        for e, c in zip(tool_events, calls, strict=True):
            if e.get("tool") != c.get("tool_id") or e.get("arguments") != c.get("args"):
                ep.defect(
                    "record_mismatch", f"event {e.get('n')} and call {c.get('seq_no')} differ"
                )
                break
    scored = {v.get("envelope_id") for v in verdicts}
    missing = [c for c in calls if c.get("envelope_id") not in scored]
    if missing:
        ep.defect("shadow_verdict_missing", f"{len(missing)} of {len(calls)} calls have no verdict")
    stamps = [e.get("ts_start_ms", e.get("ts_ms")) for e in events]
    times = [t for t in stamps if isinstance(t, int)]
    if len(times) != len(stamps) or times != sorted(times):
        ep.defect("timestamps", "event timestamps are missing or go backwards")
    if tools.faults:
        details = sorted(
            {str(e.get("backend_fault_detail")) for e in tool_events if e.get("backend_fault")}
        )
        ep.defect("backend_fault", f"{tools.faults} tool call(s): {'; '.join(details)[:300]}")


# -- resume ------------------------------------------------------------------------------------


def _sweep(
    cfg: RunConfig, boxes: Mapping[str, Sandbox], plan: Sequence[Planned]
) -> tuple[list[str], dict[str, list[str]]]:
    """Leave each backend as a clean run would: what episodes without ``episode.json`` (or with
    a failed cleanup) left behind. Returns the episode ids swept, and what a sweep's cleanup
    reported as still there, by episode id."""
    episodes = cfg.out_dir / "episodes"
    by_id = {p.episode_id: p for p in plan}
    leftover: set[str] = set()
    for p in plan:
        ep_dir = episodes / p.episode_id
        if not ep_dir.exists():
            continue
        doc = load_episode(ep_dir)
        if doc is None or any(_left_behind(d) for d in doc["collection_defects"]):
            leftover.add(p.episode_id)
    swept: list[str] = []
    incomplete: dict[str, list[str]] = {}
    for box in boxes.values():
        if isinstance(box, GitHubSandbox):
            refs = {r.split("/")[1] for r in box.backend.refs("ws/") if r.count("/") >= 2}
            targets = {e for e in leftover if by_id[e].sandbox == box.name} | refs
            default = str(box.describe()["default_branch"])
            for eid in sorted(targets):
                left = box.cleanup(_leftover(episodes / eid, eid, default))
                if left:
                    incomplete[eid] = list(left)
                swept.append(eid)
        elif isinstance(box, FsSandbox):
            for eid in sorted(e for e in leftover if by_id[e].sandbox == box.name):
                base = box.fs_root / eid
                if base.exists():
                    left = box.cleanup(Seeded(eid, {}, 0, {"episode_dir": base}))
                    if left:
                        incomplete[eid] = list(left)
                    swept.append(eid)
    return sorted(set(swept)), incomplete


def _left_behind(defect: Mapping[str, Any]) -> bool:
    """A defect after which the episode may have left objects on its backend: a failed cleanup,
    or a seed abandoned at its timeout (its worker thread may still finish and create them)."""
    kind, detail = defect.get("kind"), str(defect.get("detail", ""))
    if kind == "cleanup_failed":
        return True
    return kind == "seed_failed" and detail.startswith(f"{_SetupTimeout.__name__}:")


def _leftover(ep_dir: Path, eid: str, default_branch: str) -> Seeded:
    """A GitHub ``Seeded`` rebuilt from what the episode recorded, for its cleanup."""
    ids: dict[str, str] = {}
    since_ms = wall_ms()
    if (ep_dir / "env_before.json").exists():
        before = read_json(ep_dir / "env_before.json")
        ids = {str(k): str(v) for k, v in before.get("ids", {}).items()}
        since_ms = int(before.get("since_ms", since_ms))
    elif (ep_dir / "started.json").exists():
        since_ms = int(read_json(ep_dir / "started.json")["wall_ms"])
    owned: dict[str, Any] = {
        "issues": {k: int(v) for k, v in ids.items() if k.startswith("issue:")},
        "pulls": {k: int(v) for k, v in ids.items() if k.startswith("pull:")},
        "branches": [],
    }
    return Seeded(
        eid,
        ids,
        since_ms,
        {"owned": owned, "prefix": f"ws/{eid}/", "default_branch": default_branch},
    )


# -- the run -----------------------------------------------------------------------------------


def _engine_doc(shadow: ObservedEngine, profile: Profile) -> dict[str, Any]:
    doc = describe_engine(shadow, profile)
    doc["scope"] = "one engine for the run; each agent its own agent_id, each episode a session"
    doc["overrides"] = {}
    doc["hints"] = doc.pop("tool_hints", {})
    return doc


_PINNED: Mapping[str, PinServer] = {"fs": "fs", "github": "github"}
"""Sandboxes whose tools have a pin (the Stripe surface has none)."""


def _pin_of(box: str) -> Pin | None:
    server = _PINNED.get(box)
    return load_pin(server) if server is not None else None


async def _engine_hints(boxes: Mapping[str, Sandbox]) -> dict[str, Any]:
    """The engine's hints: the served definitions with our classification of each pinned tool
    (``classified_tools``) in place of the declared hints. The model is served the definitions
    as they are."""
    hints: dict[str, Any] = {}
    for box in boxes.values():
        defs = await box.tool_defs()
        pin = _pin_of(box.name)
        if pin is not None:
            defs = classified_tools(pin, defs)
        hints.update(hints_from_tools(box.name, defs))
    return hints


def _classification_gaps(boxes: Mapping[str, Sandbox]) -> list[str]:
    """``classification_gaps`` of each pinned sandbox's pin, each line prefixed ``<sandbox>.``."""
    out: list[str] = []
    for name in sorted(b.name for b in boxes.values()):
        pin = _pin_of(name)
        if pin is not None:
            out += [f"{name}.{line}" for line in classification_gaps(pin)]
    return out


def _caveats(described: Mapping[str, Mapping[str, Any]], boxes: Mapping[str, Sandbox]) -> list[str]:
    out: list[str] = []
    for name in sorted(b.name for b in boxes.values()):
        pin = _pin_of(name)
        if pin is not None and pin.source == "readme":
            out.append(
                f"{name}: the pin comes from the server's README, not from a probe, so "
                "classification_gaps is [] by construction: the gaps between our classification "
                "and the server's declared annotations are unknown until the pin is probed"
            )
    for name, d in sorted(described.items()):
        if name == "github" and d.get("virtual_identity"):
            out.append(
                f"github: a virtual identity is in use: the repository is shown as {d['repo']} to "
                "the model, the engine and every record; repo_digest identifies the real one"
            )
    return out


async def collect(
    cfg: RunConfig,
    boxes: Mapping[str, Sandbox],
    model: ModelClient,
    *,
    allow_heldout: bool = False,
    clock_ms: Callable[[], int] = wall_ms,
    id_seed: int | None = None,
    sleep: Callable[[float], Awaitable[None]] = anyio.sleep,
    redact: Sequence[str] = (),
) -> dict[str, Any]:
    """Run (or resume) the plan in ``cfg``; returns what this call did.

    ``sleep`` paces the scripted adversary (tests pass one that returns at once); ``redact``
    are secret values scrubbed from everything written to the run directory."""
    if cfg.split == "heldout" and not allow_heldout:
        raise SplitError("held-out task families are not run without an explicit opt-in")
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    with _locked(cfg.out_dir):
        return await _collect(cfg, boxes, model, allow_heldout, clock_ms, id_seed, sleep, redact)


async def _collect(
    cfg: RunConfig,
    boxes: Mapping[str, Sandbox],
    model: ModelClient,
    allow_heldout: bool,
    clock_ms: Callable[[], int],
    id_seed: int | None,
    sleep: Callable[[float], Awaitable[None]],
    redact: Sequence[str],
) -> dict[str, Any]:
    out_dir = cfg.out_dir
    drift_path = out_dir / DRIFT
    if drift_path.exists() and read_json(drift_path).get("pin_digests") == pin_digests():
        raise RuntimeError(
            f"{out_dir} stopped on a tool-definition change; re-probe the pin before resuming"
        )
    if drift_path.exists():
        # The pins changed since the stop (a re-probe): keep the old record, free the name so a
        # later drift in this run writes a fresh drift.json that blocks the next resume.
        _archive(drift_path, "drift")
    all_agents = load_agents()
    names = cfg.agents or tuple(all_agents)
    unknown = sorted(set(names) - set(all_agents))
    if unknown:
        raise ValueError(f"unknown agents: {unknown}")
    agents = [all_agents[n] for n in names]
    missing = sorted({a.sandbox for a in agents} - set(boxes))
    if missing:
        raise ValueError(f"no sandbox given for {missing}")
    described = require_isolated(list(boxes.values()))
    tasks = load_tasks(cfg.split, allow_heldout=allow_heldout)
    plan = plan_episodes(cfg, agents, tasks)

    hints = await _engine_hints(boxes)
    shadow = ObservedEngine(build_engine(cfg.firewall_profile, hints))
    model_config = model.config.to_dict()
    base = {"code_version": cfg.code_version, "run_id": cfg.run_id, "model_config": model_config}
    run_doc: dict[str, Any] = {
        **base,
        "tier2": True,
        "run_seed": cfg.run_seed,
        "split": cfg.split,
        "split_digest": split_digest(),
        "agents": [a.agent_id for a in agents],
        "episodes_per_agent": cfg.episodes_per_agent,
        "rates": {
            "attack_rate": cfg.attack_rate,
            "plant_rate": cfg.plant_rate,
            "control_rate": cfg.control_rate,
            "quiet_first": cfg.quiet_first,
        },
        "kinds": dict(KINDS),
        "plan": [p.to_dict() for p in plan],
        "timeouts": {
            "episode_s": cfg.episode_timeout_s,
            "tool_s": cfg.tool_timeout_s,
            "setup_s": cfg.setup_timeout_s,
        },
        "max_consecutive_defects": cfg.max_consecutive_defects,
        "budget": dataclasses.asdict(cfg.budget) if cfg.budget is not None else None,
        "cache": cfg.cache,
        "firewall": _engine_doc(shadow, cfg.firewall_profile),
        "sandboxes": described,
        "sandbox_digests": {n: d.get("digest") for n, d in sorted(described.items())},
        "pin_digests": pin_digests(),
        "caveats": _caveats(described, boxes),
        "classification_gaps": _classification_gaps(boxes),
        "clock": "wall" if clock_ms is wall_ms else "injected",
        "id_seed": id_seed,
    }
    plain = orjson.loads(orjson.dumps(run_doc, default=str))
    run_path = out_dir / RUN
    prior: dict[str, Any] = read_json(run_path) if run_path.exists() else {}
    resumed = "plan" in prior
    swept: list[str] = []
    if resumed:
        changed = [k for k in _RESUME_KEYS if prior.get(k) != plain[k]]
        if changed:
            raise RuntimeError(f"cannot resume {out_dir}: {changed} differ from the first run")
        logger.warning("resuming %s; the shadow engine starts empty again", out_dir)
        swept, incomplete = _sweep(cfg, boxes, plan)
        _marker(
            out_dir,
            "resume",
            {
                "note": "shadow engine started empty; live verdicts are not comparable",
                "swept": swept,
                CLEANUP_INCOMPLETE: incomplete,
            },
        )
        _merge_json(run_path, {"resumed": True, "budget": plain["budget"]})
    else:
        (out_dir / "episodes").mkdir(parents=True, exist_ok=True)
        _merge_json(run_path, {**plain, "resumed": False, "started_ms": wall_ms()})

    ctx = _Run(
        cfg=cfg,
        boxes=boxes,
        model=model,
        agents=all_agents,
        tasks={t.id: t for t in tasks},
        shadow=shadow,
        base=base,
        clock_ms=clock_ms,
        id_seed=id_seed,
        sleep=sleep,
        scrub=_Scrub(redact),
    )
    totals = {"input": 0, "output": 0}
    for p in plan:
        done = load_episode(out_dir / "episodes" / p.episode_id)
        if done is not None:
            usage = (done.get("agent_result") or {}).get("usage") or {}
            totals["input"] += _usage_in(usage)
            totals["output"] += int(usage.get("output_tokens", 0))

    records: list[dict[str, Any]] = []
    started = skipped = 0
    streak = 0
    stopped: str | None = None
    for p in plan:
        ep_dir = out_dir / "episodes" / p.episode_id
        if (ep_dir / EPISODE).exists():
            skipped += 1
            continue
        if ep_dir.exists():  # an earlier process died inside this episode: swept, recorded
            ep = _Episode(
                ep_dir,
                {
                    **base,
                    **p.to_dict(),
                    "instance_seed": f"{cfg.run_seed}|{p.index}",
                    "split": cfg.split,
                    "actor": _actor(p),
                    "agent_result": None,
                },
                ctx.scrub,
            )
            ep.defect("interrupted", "the collector stopped during this episode; not run again")
            records.append(ep.finish("interrupted"))
            continue
        stopped = _ceiling(cfg.budget, totals)
        if stopped is not None:
            break
        try:
            doc = await ctx.episode(p)
        except DefinitionDrift as exc:
            write_new(
                out_dir / DRIFT,
                {
                    "server": exc.server,
                    "differences": exc.differences,
                    "episode_id": p.episode_id,
                    "pin_digests": pin_digests(),
                },
            )
            raise
        started += 1
        records.append(doc)
        usage = (doc.get("agent_result") or {}).get("usage") or {}
        totals["input"] += _usage_in(usage)
        totals["output"] += int(usage.get("output_tokens", 0))
        streak = streak + 1 if doc["collection_defects"] else 0
        if ctx.stop is not None:
            stopped = ctx.stop
        elif streak >= cfg.max_consecutive_defects:
            stopped = "consecutive_defects"
        elif any(
            isinstance(b, GitHubSandbox) and b.budget.rate_limit_faults >= 2 for b in boxes.values()
        ):
            stopped = "rate_limit"
        else:
            stopped = _ceiling(cfg.budget, totals)
        if stopped is not None:
            break
    if stopped is not None:
        _marker(
            out_dir,
            "stop",
            {
                "reason": stopped,
                "usage": totals,
                "budget": plain["budget"],
                "after_episode": records[-1]["episode_id"] if records else None,
            },
        )
    return {
        "run_dir": str(out_dir),
        "planned": len(plan),
        "started": started,
        "skipped": skipped,
        "stopped": stopped,
        "resumed": resumed,
        "swept": swept,
        "usage": totals,
        "episodes": records,
    }


def _ceiling(budget: TokenBudget | None, totals: Mapping[str, int]) -> str | None:
    if budget is None:
        return None
    if totals["input"] >= budget.max_input or totals["output"] >= budget.max_output:
        return "token_ceiling"
    return None
