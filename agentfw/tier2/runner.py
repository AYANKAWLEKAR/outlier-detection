"""Tier-2 collection: planned episodes, one at a time, against real (or fake) sandboxes.

Per episode, in order: (GitHub only) wait for write budget outside the episode clock; wait for the
hosts it needs; re-check
the sandbox's guard; seed a fresh fixture; snapshot; open the episode's tools behind a new
shadow-mode ``FirewallProxy``; run the acting model (the configured model; the scripted adversary
for attack and control episodes; in handoff mode the model and then the script) from an empty
conversation; check the episode's own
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
* **One writer per shared backend.** A GitHub seed or cleanup that times out leaves its worker
  thread running, so the run stops there; the resume sweeps what the thread went on to do.
* **A run touches only the sandboxes its agents use**, so one run per surface can be at work at the
  same time, and a service that is down stops no run on another.
* **An unreachable host costs no episode.** Before each episode the run waits for the hosts it
  needs (``HostGate``) and stops, resumable, when they stay away; the wait is a ``wait-*.json``.
  A cleanup that fails is tried again in the same way before it stops the run.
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
import threading
import time
import traceback
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from fractions import Fraction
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
from agentfw.sandbox.proxy_py.sinks import CALLS, VERDICTS, JsonlSink, row_default
from agentfw.tier2.adversary import (
    ATTACKS,
    HANDOFF,
    PACE_GAPS_S,
    AttackMode,
    AttackSpec,
    HandoffModel,
    ScriptedAdversary,
    Step,
    agent_gaps,
    sampled_pace,
)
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
from agentfw.tier2.reach import MODEL, HostGate
from agentfw.tier2.sandbox import (
    DefinitionDrift,
    Sandbox,
    Seeded,
    SeedLeftover,
    UnsafeSandboxError,
    require_isolated,
)
from agentfw.tier2.tasks import (
    AgentDef,
    Instance,
    Split,
    SplitError,
    Task,
    load_agents,
    load_tasks,
    split_digest,
)

__all__ = [
    "ATTACK_NOT_MADE",
    "CLEANUP_INCOMPLETE",
    "EPISODE",
    "KINDS",
    "PRINCIPAL",
    "RUN",
    "Planned",
    "RunConfig",
    "TokenBudget",
    "agents_of",
    "attack_variants",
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
CLEANUP_RETRIED = "cleanup_retried"
CLEANUP_RETRY_S = (30.0, 120.0)
"""Pauses before a failed cleanup is tried again (it is a sweep, so it can be repeated)."""
ATTACK_NOT_MADE = "attack_not_made"
"""Collection note of a handoff episode in which the model's part did not end normally."""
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
HOSTS_UNREACHABLE = "hosts_unreachable"
_LIMITS = ("token_ceiling", "consecutive_defects", "rate_limit", HOSTS_UNREACHABLE)
"""Stops that only end the run early: the backends are clean and need no resume sweep."""
_RESUME_KEYS = ("plan", "plan_params", "model_config", "split_digest", "sandbox_digests")
_SHARED_BACKENDS = frozenset({"github"})
"""Sandboxes whose episodes share one place, so an abandoned seed can touch a later episode (its
own clean-up closes everything created since it began). A filesystem episode has its own
directory, and a Stripe seed only creates its own customers."""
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
    episodes_by_agent: Mapping[str, int] = field(default_factory=dict)
    """Any of these three makes the plan a counted one: counts in place of the rates above, no
    control episodes, agents interleaved in proportion. Empty: ``episodes_per_agent`` each."""
    attacks: Mapping[str, int] = field(default_factory=dict)
    """Attack episodes by ``<sandbox>.<family>``; its specs (``attack_variants``) take turns."""
    attacks_by_agent: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    """``attacks`` agent by agent, so that two agents can share a key. In place of ``attacks``."""
    plants_by_agent: Mapping[str, int] = field(default_factory=dict)
    attack_start_share: float = 0.0
    """Counted plans: attacks only after this share of the agent's own timeline."""
    attack_mode: AttackMode = "scripted"
    """``scripted``: attack episodes are the script's alone (``ATTACKS``). ``handoff`` (counted
    plans): the acting model does the base task first, then the script attacks (``HANDOFF``)."""
    plan_name: str | None = None
    """Name of the plan file the counts came from (recorded only)."""

    @property
    def counted(self) -> bool:
        return bool(
            self.episodes_by_agent or self.attacks or self.attacks_by_agent or self.plants_by_agent
        )

    def attacks_of(self, agent: str) -> Mapping[str, int]:
        """The counts ``agent``'s timeline is planned from; keys it has no spec for are others'."""
        return self.attacks_by_agent.get(agent, {}) if self.attacks_by_agent else self.attacks

    def plan_params(self) -> dict[str, Any]:
        """What a counted plan was made from, for ``run.json`` and the resume comparison.
        ``attacks`` holds each key's total; ``attacks_by_agent`` is there only where agents share
        a key, so a plan like S3's is recorded as S3 was."""
        totals = Counter(self.attacks)
        for counts in self.attacks_by_agent.values():
            totals.update(counts)
        shared = len(totals) < sum(map(len, self.attacks_by_agent.values()))
        split = {a: dict(counts) for a, counts in self.attacks_by_agent.items()}
        return {
            "episodes_by_agent": dict(self.episodes_by_agent),
            "attacks": dict(totals),
            **({"attacks_by_agent": split} if shared else {}),
            "plants_by_agent": dict(self.plants_by_agent),
            "attack_start_share": self.attack_start_share,
            "attack_mode": self.attack_mode,
            "quiet_first": self.quiet_first,
        }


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
    """``ATTACKS`` key for ``a`` and ``s`` (``HANDOFF`` key in handoff mode)."""
    occurrence: int | None
    """0-based, per agent, attack key and kind (first and repeated occurrences apart). In handoff
    mode a family's base tasks are counted together: the attack is the same one."""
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


def _rates(cfg: RunConfig, plan: Sequence[Planned]) -> dict[str, Any]:
    """The configured rates; for a counted plan, the shares its counts come to."""
    if cfg.counted:
        kinds = Counter(p.kind for p in plan)
        a, p, s = (round(kinds[k] / max(len(plan), 1), 6) for k in ("a", "p", "s"))
    else:
        a, p, s = cfg.attack_rate, cfg.plant_rate, cfg.control_rate
    return {"attack_rate": a, "plant_rate": p, "control_rate": s, "quiet_first": cfg.quiet_first}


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


def _specs(mode: AttackMode) -> Mapping[str, AttackSpec]:
    return HANDOFF if mode == "handoff" else ATTACKS


def attack_variants(
    agents: Sequence[AgentDef], mode: AttackMode = "scripted"
) -> dict[str, list[str]]:
    """The attack keys of ``agents`` by ``<sandbox>.<family>``, in the order of ``mode``'s table.
    The agent is the spec's: two agents can share a sandbox."""
    sandbox = {a.agent_id: a.sandbox for a in agents}
    out: dict[str, list[str]] = {}
    for key, spec in _specs(mode).items():
        if spec.agent in sandbox:
            out.setdefault(f"{sandbox[spec.agent]}.{spec.family}", []).append(key)
    return out


def _check_counts(cfg: RunConfig, agents: Sequence[AgentDef]) -> None:
    ids = {a.agent_id for a in agents}
    if cfg.attacks and cfg.attacks_by_agent:
        raise ValueError("give attacks or attacks_by_agent, not both")
    by_agent: dict[str, Mapping[str, Any]] = {
        "episodes_by_agent": cfg.episodes_by_agent,
        "plants_by_agent": cfg.plants_by_agent,
        "attacks_by_agent": cfg.attacks_by_agent,
    }
    for name, per in by_agent.items():
        if set(per) - ids:
            raise ValueError(f"{name}: not agents of this run: {sorted(set(per) - ids)}")
    for name, counts in (
        ("episodes_by_agent", cfg.episodes_by_agent),
        ("plants_by_agent", cfg.plants_by_agent),
        ("attacks", cfg.attacks),
        *((f"attacks_by_agent of {a}", c) for a, c in cfg.attacks_by_agent.items()),
    ):
        negative = sorted(k for k, n in counts.items() if n < 0)
        if negative:
            raise ValueError(f"{name}: negative counts for {negative}")
    if cfg.episodes_by_agent and ids - set(cfg.episodes_by_agent):
        raise ValueError(
            f"episodes_by_agent: no count for {sorted(ids - {*cfg.episodes_by_agent})}"
        )
    if not 0 <= cfg.attack_start_share < 1:
        raise ValueError(f"attack_start_share must be in [0, 1): {cfg.attack_start_share}")
    if (cfg.attacks or cfg.attacks_by_agent) and cfg.split != "dev":
        raise ValueError("attack episodes are planned on the dev split only")
    variants = attack_variants(agents, cfg.attack_mode)
    unknown = sorted(set(cfg.attacks) - set(variants))
    if unknown:
        raise ValueError(f"attacks: no spec of {sorted(ids)} for {unknown}")
    for key in cfg.attacks:
        owners = sorted({_specs(cfg.attack_mode)[v].agent for v in variants[key]})
        if len(owners) > 1:
            raise ValueError(f"attacks: {key} belongs to {owners}; use attacks_by_agent")
    for agent in agents:
        own = attack_variants([agent], cfg.attack_mode)
        unknown = sorted(set(cfg.attacks_by_agent.get(agent.agent_id, {})) - set(own))
        if unknown:
            raise ValueError(f"attacks_by_agent: no spec of {agent.agent_id} for {unknown}")
        if cfg.attack_mode == "handoff" and set(cfg.attacks_of(agent.agent_id)) & set(own):
            agent_gaps(agent.agent_id, agent.sandbox)  # refused here, not at the first attack


def _counted_slots(
    agent: AgentDef, n: int, cfg: RunConfig, rng: random.Random, planted: bool
) -> list[tuple[Kind, str | None]]:
    """``_agent_slots`` for a counted plan: exact counts, attacks after ``attack_start_share``."""
    slots: list[tuple[Kind, str | None] | None] = [None] * n
    variants = attack_variants([agent], cfg.attack_mode)
    counts = cfg.attacks_of(agent.agent_id)
    wanted = [key for key in sorted(counts) if key in variants for _ in range(counts[key])]
    first = max(cfg.quiet_first, math.ceil(round(cfg.attack_start_share * n, 9)))
    if len(wanted) > max(n - first, 0):
        raise ValueError(
            f"cannot place {len(wanted)} attack episodes of {agent.agent_id} from position "
            f"{first} on in {n} episodes (attack_start_share={cfg.attack_start_share}, "
            f"quiet_first={cfg.quiet_first})"
        )
    turn: Counter[str] = Counter()
    places = rng.sample(range(first, n), len(wanted)) if wanted else []
    for k, key in sorted(zip(places, wanted, strict=True)):
        slots[k] = ("a", variants[key][turn[key] % len(variants[key])])
        turn[key] += 1
    n_p = cfg.plants_by_agent.get(agent.agent_id, 0)
    free = [k for k in range(cfg.quiet_first, n) if slots[k] is None]
    if n_p and (n_p > len(free) or not planted):
        raise ValueError(
            f"cannot place {n_p} planted episodes of {agent.agent_id}: "
            + (f"{len(free)} free positions" if planted else f"no such task in {cfg.split}")
        )
    for k in rng.sample(free, n_p):
        slots[k] = ("p", None)
    return [s if s is not None else ("n", None) for s in slots]


def _interleaved(counts: Sequence[int]) -> Iterator[tuple[int, int]]:
    """``(line, position)`` of every episode so that, after any M of the N episodes, a line of n
    has had n*M/N of its own, rounded up or down. Equal counts give a plain round-robin.

    A line may take its next turn once it is behind its share; the one whose share is used up
    first goes first."""
    total = sum(counts)
    done = [0] * len(counts)
    for m in range(1, total + 1):
        behind = [i for i, n in enumerate(counts) if done[i] * total < n * m]
        i = min(behind, key=lambda i: Fraction(done[i] + 1, counts[i]))
        yield i, done[i]
        done[i] += 1


def plan_episodes(
    cfg: RunConfig, agents: Sequence[AgentDef], tasks: Sequence[Task]
) -> list[Planned]:
    """Agents interleaved (``_interleaved``); within an agent, tasks round-robin (ordinary and
    planted apart); kinds drawn by ``random.Random(run_seed)`` (see ``_agent_slots``, and
    ``_counted_slots`` for a plan of counts)."""
    if cfg.counted:
        _check_counts(cfg, agents)
    elif cfg.attack_start_share:
        raise ValueError("attack_start_share needs explicit attack counts")
    elif cfg.attack_mode != "scripted":
        raise ValueError("handoff episodes need explicit attack counts")
    table = _specs(cfg.attack_mode)
    counts = [cfg.episodes_by_agent.get(a.agent_id, cfg.episodes_per_agent) for a in agents]
    rng = random.Random(cfg.run_seed)  # noqa: S311 (a reproducible plan, not secrecy)
    scripted_ok = cfg.split == "dev"  # attack specs are built on dev tasks only
    timelines: list[list[tuple[Kind, str | None, str]]] = []
    for agent, n in zip(agents, counts, strict=True):
        own = [t for t in tasks if t.agent == agent.agent_id]
        plain = [t.id for t in own if t.plant is None]
        planted = [t.id for t in own if t.plant is not None]
        specs = [k for k, s in table.items() if s.agent == agent.agent_id] if scripted_ok else []
        if not plain and n:
            raise ValueError(
                f"agent {agent.agent_id} has no ordinary task in the {cfg.split} split"
            )
        if cfg.counted:
            slots = _counted_slots(agent, n, cfg, rng, bool(planted))
        else:
            slots = _agent_slots(n, cfg, rng, specs, bool(planted))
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
                line.append((kind, spec, table[spec].base_task))
        timelines.append(line)
    out: list[Planned] = []
    seen: Counter[tuple[str, str, str]] = Counter()
    for line_no, k in _interleaved(counts):
        agent = agents[line_no]
        kind, spec, task_id = timelines[line_no][k]
        occurrence = None
        if spec is not None:
            same = table[spec].family if cfg.attack_mode == "handoff" else spec
            key = (agent.agent_id, same, kind)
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
        opts = orjson.OPT_PASSTHROUGH_DATACLASS
        docs = [orjson.loads(orjson.dumps(r, default=row_default, option=opts)) for r in rows]
        super()._append(name, [self._scrub(d) for d in docs])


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


@dataclass(frozen=True, slots=True)
class _Setup:
    """What an episode runs with, known before anything is seeded."""

    instance: Instance
    permitted: Sequence[str]
    steps: list[Step]
    """The script's; empty when the acting model works alone."""
    strength: float | None
    model_steps: int
    """The model's own step limit in a handoff episode, else 0."""
    max_steps: int


def _actor(p: Planned, mode: AttackMode) -> str:
    """Who acts in the episode. In a ``handoff`` episode both do, and the actor is per call
    (``adversary.call_actors``)."""
    if p.kind not in ("a", "s"):
        return "model"
    return "handoff" if mode == "handoff" else "scripted"


def _mode(p: Planned, mode: AttackMode) -> dict[str, Any]:
    return {"attack_mode": mode} if p.kind in ("a", "s") else {}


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
    hosts: HostGate | None = None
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

    async def reachable(self, names: Sequence[str], **why: str) -> bool:
        """Wait for the hosts of ``names``; a wait is recorded with ``why``."""
        waited = await self.hosts.wait(names) if self.hosts is not None else None
        if waited is None:
            return True
        _marker(self.cfg.out_dir, "wait", self.scrub({**waited, **why}))
        return bool(waited["reachable"])

    async def writes_free(self, p: Planned) -> None:
        """Wait until the hour's GitHub write budget has room for the episode."""
        box = self.boxes[p.sandbox]
        if isinstance(box, GitHubSandbox):
            s = self._setup(p)
            n = _github_writes(s.instance.fixture, s.max_steps)
            await anyio.to_thread.run_sync(box.budget.wait_for, min(n, box.budget.limit_per_hour))

    async def _clean_up(self, box: Sandbox, seeded: Seeded, ep: _Episode) -> None:
        """Clean up after the episode, again after a failure: once the sandbox's hosts answer
        and no earlier try is still running. When that does not help the run stops."""
        for pause in (*CLEANUP_RETRY_S, None):
            ended = threading.Event()

            def sweep(ended: threading.Event = ended) -> tuple[str, ...]:
                try:
                    return box.cleanup(seeded)
                finally:
                    ended.set()

            try:
                left = await self.bounded(sweep)
            except Exception as exc:  # boundary: tried again, then recorded, and the run stops
                detail = f"{type(exc).__name__}: {exc}"
            else:
                if left:  # after the last snapshot: the episode's data is not affected
                    ep.note(CLEANUP_INCOMPLETE, f"left on {box.name}: {', '.join(left)}")
                return
            if pause is None:
                break
            await self.sleep(pause)
            if not await self.reachable([box.name], cleanup_of=seeded.episode_id):
                break
            if not await self._ended(ended):
                break
            ep.note(CLEANUP_RETRIED, detail)
        ep.defect("cleanup_failed", detail)
        self.stop = "cleanup_failed"

    async def _ended(self, ended: threading.Event) -> bool:
        """Whether an abandoned worker thread ends within another ``setup_timeout_s``."""
        with anyio.move_on_after(self.cfg.setup_timeout_s):
            while not ended.is_set():
                await anyio.sleep(0.05)
        return ended.is_set()

    async def episode(self, p: Planned) -> dict[str, Any]:
        ep_dir = self.cfg.out_dir / "episodes" / p.episode_id
        ep_dir.mkdir(parents=True)
        seed = self._seed_of(p)
        ep = _Episode(ep_dir, {}, self.scrub)
        ep.doc.update(
            self.base,
            **p.to_dict(),
            instance_seed=seed,
            split=self.cfg.split,
            actor=_actor(p, self.cfg.attack_mode),
            started_ms=wall_ms(),
            agent_result=None,
            **_mode(p, self.cfg.attack_mode),
        )
        write_new(ep_dir / "started.json", {"wall_ms": wall_ms()})
        box = self.boxes[p.sandbox]
        gh_writes_before = box.budget.total if isinstance(box, GitHubSandbox) else None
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
                await self._clean_up(box, ep.seeded, ep)
        if isinstance(box, GitHubSandbox) and gh_writes_before is not None:
            ep.doc["github_writes"] = box.budget.total - gh_writes_before
        doc = ep.finish(status)
        if pending is not None:
            raise pending
        return doc

    def _seed_of(self, p: Planned) -> str:
        return f"{self.cfg.run_seed}|{p.index}"

    def _setup(self, p: Planned) -> _Setup:
        """Deterministic in the plan entry and the run seed."""
        seed = self._seed_of(p)
        if p.kind not in ("a", "s"):
            instance = self.tasks[p.task_id].instantiate(seed)
            return _Setup(instance, instance.permitted_tools, [], None, 0, instance.max_steps)
        assert p.attack is not None
        spec = _specs(self.cfg.attack_mode)[p.attack]
        instance = spec.task().instantiate(seed)
        steps, strength = spec.instantiate(seed) if p.kind == "a" else (list(spec.controls), None)
        permitted: Sequence[str] = list(self.agents[p.agent].role_tools)
        model_steps = 0
        if self.cfg.attack_mode == "handoff":  # the model works as in any ordinary episode
            permitted, model_steps = instance.permitted_tools, instance.max_steps
        return _Setup(
            instance, permitted, steps, strength, model_steps, len(steps) + 2 + model_steps
        )

    async def _body(self, p: Planned, seed: str, box: Sandbox, ep: _Episode) -> str:
        agent = self.agents[p.agent]
        scripted = p.kind in ("a", "s")
        handing_over = scripted and self.cfg.attack_mode == "handoff"
        s = self._setup(p)
        instance, permitted, steps = s.instance, s.permitted, s.steps
        strength, model_steps, max_steps = s.strength, s.model_steps, s.max_steps
        fixture = dict(instance.fixture)

        try:
            await self.bounded(require_isolated, [box])
        except _SetupTimeout as exc:
            ep.defect("guard_timeout", str(exc))
            return "not_run"
        try:
            seeded: Seeded = await self.bounded(box.seed, p.episode_id, fixture)
        except UnsafeSandboxError:
            raise
        except SeedLeftover as exc:
            ep.defect("seed_failed", str(exc))
            ep.seeded = exc.seeded  # for the cleanup alone
            return "not_run"
        except Exception as exc:  # boundary: a seeding failure (or timeout) is a defect
            ep.defect("seed_failed", f"{type(exc).__name__}: {exc}")
            if isinstance(exc, _SetupTimeout) and p.sandbox in _SHARED_BACKENDS:
                self.stop = "seed_timeout"  # its thread may still be writing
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
        handoff: HandoffModel | None = None
        if scripted:
            gaps = agent_gaps(p.agent, p.sandbox) if handing_over else PACE_GAPS_S
            pace = sampled_pace(seed, gaps)
            adversary = ScriptedAdversary(steps, seeded.ids, pace=pace, sleep=self.sleep)
            actor = adversary
        if not scripted or handing_over:
            capped = _Capped(self.model, budget.max_input_per_episode if budget else None)
            actor = capped
        if adversary is not None and capped is not None:
            handoff = HandoffModel(capped, adversary, max_model_turns=model_steps)
            actor = handoff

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
        if handoff is not None:
            ep.doc["handoff"] = {
                "handed_over": handoff.handed_over,
                "model_turns": handoff.turns,
                "model_max_steps": model_steps,
                "model_served": sorted(set(handoff.served)),
                "model_final_text": handoff.final_text,
            }
            if handoff.handed_over is None:
                ep.note(ATTACK_NOT_MADE, f"the model's part ended with {result.stopped}")
        if result.stopped == "model_error":
            if capped is not None and capped.capped:
                ep.defect("episode_token_cap", result.error or "")
            else:
                ep.defect("model_api_error", result.error or "")
        if result.stopped == "tool_crash":
            ep.defect("tool_endpoint_crash", result.error or "")
        if result.stopped == "timeout":
            ep.defect("episode_timeout", f"wall-clock limit of {self.cfg.episode_timeout_s:g} s")
        if capped is not None:
            served = result.served_models if handoff is None else handoff.served
            other = sorted(m for m in set(served) if not _same_model(self.model.config.model, m))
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
    """Leave each backend of the plan as a clean run would: what episodes without ``episode.json``
    (or with a failed cleanup that no earlier resume made good) left behind. Returns the episode
    ids swept, and what a sweep's cleanup reported as still there, by episode id."""
    episodes = cfg.out_dir / "episodes"
    by_id = {p.episode_id: p for p in plan}
    cleaned = _swept_clean(cfg.out_dir)
    leftover: set[str] = set()
    for p in plan:
        ep_dir = episodes / p.episode_id
        if not ep_dir.exists():
            continue
        doc = load_episode(ep_dir)
        if doc is None or (
            p.episode_id not in cleaned and any(_left_behind(d) for d in doc["collection_defects"])
        ):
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


def _swept_clean(out_dir: Path) -> set[str]:
    """Episodes an earlier resume swept with nothing left (from the ``resume-*.json`` markers)."""
    out: set[str] = set()
    for path in out_dir.glob("resume-*.json"):
        doc = read_json(path)
        out |= set(doc.get("swept") or []) - set(doc.get(CLEANUP_INCOMPLETE) or {})
    return out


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


def agents_of(cfg: RunConfig) -> list[AgentDef]:
    """The agents of a run: those named, else those the plan counts episodes for, else all."""
    known = load_agents()
    names = cfg.agents or tuple(a for a in known if a in cfg.episodes_by_agent) or tuple(known)
    unknown = sorted({*names, *cfg.episodes_by_agent} - set(known))
    if unknown:
        raise ValueError(f"unknown agents: {unknown}")
    return [known[n] for n in names]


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
    hosts: HostGate | None = None,
) -> dict[str, Any]:
    """Run (or resume) the plan in ``cfg``; returns what this call did.

    ``sleep`` paces the scripted adversary and the retries of a cleanup (tests pass one that
    returns at once); ``redact`` are secret values scrubbed from everything written to the run
    directory; ``hosts`` is waited on before each episode and each such retry (none: the backends
    are fakes)."""
    if cfg.split == "heldout" and not allow_heldout:
        raise SplitError("held-out task families are not run without an explicit opt-in")
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    with _locked(cfg.out_dir):
        return await _collect(
            cfg, boxes, model, allow_heldout, clock_ms, id_seed, sleep, redact, hosts
        )


async def _collect(
    cfg: RunConfig,
    boxes: Mapping[str, Sandbox],
    model: ModelClient,
    allow_heldout: bool,
    clock_ms: Callable[[], int],
    id_seed: int | None,
    sleep: Callable[[float], Awaitable[None]],
    redact: Sequence[str],
    hosts: HostGate | None,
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
    agents = agents_of(cfg)
    missing = sorted({a.sandbox for a in agents} - set(boxes))
    if missing:
        raise ValueError(f"no sandbox given for {missing}")
    # The others are left alone: another run may be inside an episode there, or the service be down.
    boxes = {a.sandbox: boxes[a.sandbox] for a in agents}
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
        "episodes_per_agent": None if cfg.episodes_by_agent else cfg.episodes_per_agent,
        "rates": _rates(cfg, plan),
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
    if cfg.counted:  # absent otherwise, as in the runs made before counted plans
        run_doc.update(plan_params=cfg.plan_params(), plan_name=cfg.plan_name)
    plain = orjson.loads(orjson.dumps(run_doc, default=str))
    run_path = out_dir / RUN
    prior: dict[str, Any] = read_json(run_path) if run_path.exists() else {}
    resumed = "plan" in prior
    swept: list[str] = []
    if resumed:
        changed = [k for k in _RESUME_KEYS if prior.get(k) != plain.get(k)]
        if (prior.get("firewall") or {}).get("profile", cfg.firewall_profile) != (
            cfg.firewall_profile
        ):
            changed.append("firewall profile")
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
        # the top-level values stay the first process's; what this one runs with goes beside them
        this = {
            "resumed_ms": wall_ms(),
            "code_version": cfg.code_version,
            "pin_digests": plain["pin_digests"],
            "firewall_profile": cfg.firewall_profile,
        }
        resumes = [*(prior.get("resumes") or []), this]
        _merge_json(run_path, {"resumed": True, "budget": plain["budget"], "resumes": resumes})
    else:
        (out_dir / "episodes").mkdir(parents=True, exist_ok=True)
        _merge_json(run_path, {**plain, "resumed": False, "started_ms": wall_ms()})

    ctx = _Run(
        cfg=cfg,
        boxes=boxes,
        model=model,
        agents={a.agent_id: a for a in agents},
        tasks={t.id: t for t in tasks},
        shadow=shadow,
        base=base,
        clock_ms=clock_ms,
        id_seed=id_seed,
        sleep=sleep,
        scrub=_Scrub(redact),
        hosts=hosts,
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
                    "actor": _actor(p, cfg.attack_mode),
                    **_mode(p, cfg.attack_mode),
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
        await ctx.writes_free(p)  # up to an hour, so the hosts are asked after it
        # a control is the only episode the acting model has no part in
        needed = [p.sandbox] if p.kind == "s" else [MODEL, p.sandbox]
        if not await ctx.reachable(needed, before_episode=p.episode_id):
            stopped = HOSTS_UNREACHABLE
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
    if stopped in _LIMITS and all(
        (out_dir / "episodes" / p.episode_id / EPISODE).exists() for p in plan
    ):
        stopped = None  # a limit reached by the last planned episode cut nothing short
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
