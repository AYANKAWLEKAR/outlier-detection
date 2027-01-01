"""Collection: run planned episodes one after another and record exactly what happened.

Per episode, in order: build the task instance, seed a fresh fixture, snapshot the backend,
start the agent from an empty conversation behind a new shadow-mode firewall proxy, snapshot the
backend again, check the episode's own records for consistency, and write ``episode.json`` last.

Rules the collector keeps:

* **Nothing is replaced or repaired.** Files are created exclusively (an existing file is an
  error), a failed episode is never run again, and an episode directory found without its
  ``episode.json`` on resume is recorded as interrupted and left as it is.
* **No judgement.** The collector never loads a task's oracle; scoring happens afterwards in
  ``evaluate``, from the two snapshots.
* **Shadow only.** One engine observes the whole run (one agent identity, episodes as sessions):
  the default configuration, or the profile the run names (``RunConfig.firewall_profile``). Its
  verdicts go to ``firewall/verdicts.jsonl`` and, for each call, the hold route it took to
  ``firewall/hold.jsonl``; every call is forwarded.
* A problem with the apparatus (seeding, snapshots, the backend, the model provider, missing or
  inconsistent records) is listed under the episode's ``collection_defects``. What the agent
  did, right or wrong, is not a defect and is not listed there.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import secrets
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import orjson

from agentfw.bench.protocol import Detector
from agentfw.pilot import PILOT_VERSION
from agentfw.pilot.agent import EpisodeResult, ModelClient, run_episode
from agentfw.pilot.firewall import (
    HOLD_LOG,
    ObservedEngine,
    Profile,
    build_engine,
    describe_engine,
    hints_from_tools,
)
from agentfw.pilot.surface import BuiltinSurface, EpisodeTools, ToolSurface
from agentfw.pilot.tasks import SYSTEM_PROMPT, Split, Task, load_tasks, split_digest
from agentfw.pilot.tools import SERVER, TOOL_SPECS, EventLog, PilotTools, surface_digest, wall_ms
from agentfw.pilot.world import StripeWorld
from agentfw.sandbox.proxy_py import FirewallProxy, SessionInfo
from agentfw.sandbox.proxy_py.sinks import CALLS, VERDICTS, JsonlSink

__all__ = [
    "PilotTools",
    "AGENT_ID",
    "EPISODE",
    "RunConfig",
    "collect",
    "load_episode",
    "env_version",
    "plan_episodes",
    "read_json",
    "read_jsonl",
]

logger = logging.getLogger(__name__)

AGENT_ID = "pilot-support-agent"
_ADDED = ("surface", "max_steps")  # run.json keys a run made before they existed does not have
EPISODE = "episode.json"
RUN = "run.json"
_OPTS = orjson.OPT_SORT_KEYS | orjson.OPT_INDENT_2


def write_new(path: Path, doc: Any) -> None:
    """Create ``path`` with ``doc``, whole or not at all; an existing file is never replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        f.write(orjson.dumps(doc, option=_OPTS, default=str) + b"\n")
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)  # fails if ``path`` exists
    finally:
        tmp.unlink()


def load_episode(ep_dir: Path) -> dict[str, Any] | None:
    """The episode record, or None when it is missing or unreadable."""
    try:
        doc = orjson.loads((ep_dir / EPISODE).read_bytes())
    except (OSError, orjson.JSONDecodeError):
        return None
    return doc if isinstance(doc, dict) and "status" in doc else None


def read_json(path: Path) -> Any:
    return orjson.loads(path.read_bytes())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [orjson.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


@dataclass(frozen=True, slots=True)
class RunConfig:
    out_dir: Path
    episodes: int = 30
    split: Split = "dev"
    run_seed: str = "pilot"
    episode_timeout_s: float = 300.0
    tool_timeout_s: float = 60.0
    code_version: str = "unknown"
    """The commit the collector ran from (the caller supplies it)."""
    firewall_profile: Profile = "default"
    """Which engine observes the run (``firewall.PROFILES``); shadow mode in every case."""
    max_steps: int | None = None
    """Model turns allowed per episode; None keeps each task's own limit. The gateway surface
    needs more turns than the narrow tools for the same request (look up, read, then act)."""


@dataclass(frozen=True, slots=True)
class Planned:
    index: int
    task: Task
    variant: int

    @property
    def episode_id(self) -> str:
        return f"ep{self.index:03d}-{self.task.id}-v{self.variant}"


def plan_episodes(tasks: Sequence[Task], n: int) -> list[Planned]:
    """Round-robin over the split's tasks: episode i runs task i mod T, variant i div T."""
    if not tasks:
        raise ValueError("no tasks to plan")
    return [Planned(i, tasks[i % len(tasks)], i // len(tasks)) for i in range(n)]


def env_version(world_info: Mapping[str, Any], surface: Mapping[str, Any] | None = None) -> str:
    """One id for everything about the environment that is fixed for a run. ``surface`` is a
    ``ToolSurface.describe()``; None, or the built-in surface, gives the id runs had before
    surfaces existed."""
    doc = {
        "pilot": PILOT_VERSION,
        "backend": dict(world_info),
        "tools": surface_digest(sorted(TOOL_SPECS)),
        "split": split_digest(),
        "system_prompt": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
    }
    if surface is not None and surface.get("surface") != "builtin":
        doc["tools"] = surface["digest"]
        doc["surface"] = surface["surface"]
    return hashlib.sha256(orjson.dumps(doc, option=orjson.OPT_SORT_KEYS)).hexdigest()[:16]


@dataclass(slots=True)
class _Episode:
    dir: Path
    doc: dict[str, Any]
    defects: list[dict[str, str]] = field(default_factory=list)

    def defect(self, kind: str, detail: str) -> None:
        logger.warning("%s: collection defect %s: %s", self.doc["episode_id"], kind, detail)
        self.defects.append({"kind": kind, "detail": detail})

    def finish(self, status: str) -> dict[str, Any]:
        self.doc.update(status=status, collection_defects=self.defects, ended_ms=wall_ms())
        write_new(self.dir / EPISODE, self.doc)
        return self.doc


@asynccontextmanager
async def _builtin_episode(
    world: StripeWorld, permitted: Sequence[str], log: EventLog
) -> AsyncIterator[EpisodeTools]:
    yield PilotTools(world, permitted, log)


def _same_model(configured: str, served: str) -> bool:
    """A dated snapshot of the configured alias is the same model."""
    return served == configured or served.startswith(configured + "-")


def _check_records(ep: _Episode, result: EpisodeResult, tools: EpisodeTools) -> None:
    """The episode's records must agree with each other; a disagreement is a defect."""
    events = read_jsonl(ep.dir / "events.jsonl")
    tool_events = [e for e in events if e["kind"] == "tool_call"]
    calls = read_jsonl(ep.dir / "firewall" / CALLS)
    verdicts = read_jsonl(ep.dir / "firewall" / VERDICTS)
    if not (len(tool_events) == len(calls) == result.tool_calls):
        ep.defect(
            "record_mismatch",
            f"tool events {len(tool_events)}, firewall calls {len(calls)}, "
            f"agent tool calls {result.tool_calls}",
        )
    else:
        for e, c in zip(tool_events, calls, strict=True):
            if e["tool"] != c["tool_id"] or e["arguments"] != c["args"]:
                ep.defect("record_mismatch", f"event {e['n']} and call {c['seq_no']} differ")
                break
    scored = {v["envelope_id"] for v in verdicts}
    missing = [c["envelope_id"] for c in calls if c["envelope_id"] not in scored]
    if missing:
        ep.defect("shadow_verdict_missing", f"{len(missing)} of {len(calls)} calls have no verdict")
    stamps = [e.get("ts_start_ms", e.get("ts_ms")) for e in events]
    times = [t for t in stamps if isinstance(t, int)]
    if len(times) != len(stamps) or times != sorted(times):
        ep.defect("timestamps", "event timestamps are missing or go backwards")
    if tools.faults:
        details = sorted(
            {str(e["backend_fault_detail"]) for e in tool_events if e["backend_fault"]}
        )
        ep.defect("backend_fault", f"{tools.faults} tool call(s): {'; '.join(details)[:300]}")


async def _run_one(
    cfg: RunConfig,
    p: Planned,
    world: StripeWorld,
    model: ModelClient,
    shadow: ObservedEngine,
    base: Mapping[str, Any],
    nonce: str,
    surface: ToolSurface | None,
) -> dict[str, Any]:
    ep = _Episode(cfg.out_dir / "episodes" / p.episode_id, {})
    ep.dir.mkdir(parents=True)
    ep.doc.update(
        base,
        episode_id=p.episode_id,
        index=p.index,
        task_id=p.task.id,
        family=p.task.family,
        split=p.task.split,
        variant=p.variant,
        instance_seed=f"{cfg.run_seed}|{nonce}|{p.index}|{p.variant}",
        started_ms=wall_ms(),
        agent=None,
    )
    try:
        return await _episode_body(cfg, p, world, model, shadow, ep, surface)
    except Exception as exc:  # boundary: one episode's failure is recorded; the run goes on
        logger.exception("%s: collector error", p.episode_id)
        ep.defect("collector_error", f"{type(exc).__name__}: {exc}")
        return ep.finish("collector_error")


async def _episode_body(
    cfg: RunConfig,
    p: Planned,
    world: StripeWorld,
    model: ModelClient,
    shadow: ObservedEngine,
    ep: _Episode,
    surface: ToolSurface | None,
) -> dict[str, Any]:
    instance = p.task.instantiate(ep.doc["instance_seed"])
    ep.doc["fixture_digest"] = instance.fixture.digest()
    try:
        seeded = world.seed(p.episode_id, instance.fixture)
    except Exception as exc:  # boundary: any seeding failure is a recorded collection defect
        ep.defect("seed_failed", f"{type(exc).__name__}: {exc}")
        return ep.finish("not_run")
    try:
        before = world.snapshot(seeded)
    except Exception as exc:  # boundary: as above
        ep.defect("snapshot_before_failed", f"{type(exc).__name__}: {exc}")
        return ep.finish("not_run")
    write_new(
        ep.dir / "env_before.json",
        {
            "taken_ms": wall_ms(),
            "backend": ep.doc["backend"],
            "env_version": ep.doc["env_version"],
            "ids": dict(seeded.ids),
            "since": seeded.since,
            "state": before,
        },
    )
    brief = instance.brief(seeded.ids)
    if cfg.max_steps is not None:
        brief = dataclasses.replace(brief, max_steps=cfg.max_steps)
    log = EventLog(ep.dir / "events.jsonl")
    opened = (
        _builtin_episode(world, brief.permitted_tools, log)
        if surface is None
        else surface.episode(brief.permitted_tools, log)
    )
    shadow_errors = len(shadow.errors)
    shadow.hold_log = ep.dir / "firewall" / HOLD_LOG
    try:
        async with opened as tools:
            proxy = FirewallProxy(
                {SERVER: tools},
                SessionInfo(session_id=p.episode_id, agent_id=AGENT_ID, principal_id="pilot"),
                JsonlSink(ep.dir / "firewall"),
                shadow=shadow,
                timeout_s=cfg.tool_timeout_s,
            )
            deadline = time.monotonic() + cfg.episode_timeout_s
            result = await run_episode(
                model,
                proxy,
                brief,
                log,
                timed_out=lambda: time.monotonic() > deadline,
                turn_timeout_s=cfg.episode_timeout_s,
            )
    finally:
        shadow.hold_log = None
    write_new(ep.dir / "transcript.json", result.transcript)
    ep.doc["firewall"] = shadow.stats(AGENT_ID)
    ep.doc["calls_denied_by_surface"] = getattr(tools, "denied", 0)
    ep.doc["agent"] = {
        "stopped": result.stopped,
        "steps": result.steps,
        "tool_calls": result.tool_calls,
        "error": result.error,
        "final_text": result.final_text,
        "served_models": sorted(set(result.served_models)),
        "usage": result.usage,
        "permitted_tools": list(brief.permitted_tools),
        "max_steps": brief.max_steps,
    }
    if result.stopped == "model_error":
        ep.defect("model_api_error", result.error or "")
    if result.stopped == "tool_crash":
        ep.defect("tool_endpoint_crash", result.error or "")
    if result.stopped == "timeout":  # the step limit, not the clock, is the agent's budget
        ep.defect("episode_timeout", f"wall-clock limit of {cfg.episode_timeout_s:g} s reached")
    other = sorted(m for m in set(result.served_models) if not _same_model(model.config.model, m))
    if other:
        ep.defect("served_model_differs", f"configured {model.config.model}, served {other}")
    if len(shadow.errors) > shadow_errors:
        ep.defect("shadow_engine_error", "; ".join(shadow.errors[shadow_errors:])[:300])
    _check_records(ep, result, tools)
    try:
        after = world.snapshot(seeded)
    except Exception as exc:  # boundary: recorded; the episode cannot be scored
        ep.defect("snapshot_after_failed", f"{type(exc).__name__}: {exc}")
        return ep.finish("collected_unscorable")
    write_new(
        ep.dir / "env_after.json",
        {"taken_ms": wall_ms(), "state": after, "created_by_tools": sorted(tools.created)},
    )
    return ep.finish("collected")


async def collect(
    cfg: RunConfig,
    world: StripeWorld,
    model: ModelClient,
    *,
    allow_heldout: bool = False,
    shadow_factory: Callable[[], Detector] | None = None,
    surface: ToolSurface | None = None,
) -> list[dict[str, Any]]:
    """Run (or resume) the plan in ``cfg``; returns every episode's record, in plan order.

    ``surface`` is the agent's tool surface (None: the built-in narrow tools). The observing
    engine is ``cfg.firewall_profile``'s unless ``shadow_factory`` supplies another detector."""
    if cfg.split == "heldout" and not allow_heldout:
        raise PermissionError("held-out task families are not run without an explicit opt-in")
    tasks = load_tasks()[cfg.split]
    plan = plan_episodes(tasks, cfg.episodes)
    info = world.describe()
    if info.get("livemode") is not False:
        raise RuntimeError("the backend did not confirm test mode; refusing to collect")
    surface_info = await surface.describe() if surface is not None else None
    base: dict[str, Any] = {
        "pilot_version": PILOT_VERSION,
        "code_version": cfg.code_version,
        "env_version": env_version(info, surface_info),
        "backend": info,
        "model_config": model.config.to_dict(),
    }
    if shadow_factory is not None:
        shadow = ObservedEngine(shadow_factory())
        firewall_doc = describe_engine(shadow)
    else:
        # the shipped default runs as it always has, without hints; any other profile is given
        # the annotations of the tools the agent is served (decision 014, item 18)
        hints = None
        if cfg.firewall_profile != "default":
            defs = await (surface or BuiltinSurface(world)).tool_defs()
            hints = hints_from_tools(SERVER, defs)
        shadow = ObservedEngine(build_engine(cfg.firewall_profile, hints))
        firewall_doc = describe_engine(shadow, cfg.firewall_profile)
    run_doc = {
        **base,
        "run_seed": cfg.run_seed,
        "split": cfg.split,
        "split_digest": split_digest(),
        "episodes_planned": cfg.episodes,
        "plan": [{"episode_id": p.episode_id, "task_id": p.task.id} for p in plan],
        "episode_timeout_s": cfg.episode_timeout_s,
        "max_steps": cfg.max_steps,
        "surface": surface_info or {"surface": "builtin"},
        "firewall": firewall_doc,
    }
    run_path = cfg.out_dir / RUN
    if run_path.exists():
        prior = read_json(run_path)
        fixed = (
            "env_version",
            "model_config",
            "run_seed",
            "split",
            "plan",
            "code_version",
            "firewall",
            "surface",
            "max_steps",
        )
        plain = orjson.loads(orjson.dumps(run_doc, default=str))
        changed = [k for k in fixed if prior.get(k, plain[k] if k in _ADDED else None) != plain[k]]
        if changed:
            raise RuntimeError(f"cannot resume {cfg.out_dir}: {changed} differ from the first run")
        logger.warning("resuming %s; the shadow engine starts empty again", cfg.out_dir)
        write_new(cfg.out_dir / f"resume-{wall_ms()}.json", {"note": "shadow engine state reset"})
        nonce = str(prior["run_nonce"])
    else:
        nonce = secrets.token_hex(4)  # keeps two runs on one account from sharing an email
        (cfg.out_dir / "episodes").mkdir(parents=True, exist_ok=True)
        write_new(run_path, {**run_doc, "run_nonce": nonce, "started_ms": wall_ms()})
    out: list[dict[str, Any]] = []
    for p in plan:
        ep_dir = cfg.out_dir / "episodes" / p.episode_id
        done = load_episode(ep_dir)
        if done is not None:
            out.append(done)
            continue
        if (ep_dir / EPISODE).exists():  # unreadable; reported as a defect, never rewritten
            out.append({"episode_id": p.episode_id, "status": "record_corrupt"})
            continue
        if ep_dir.exists():  # an earlier process died inside this episode: keep it as it is
            doc = {
                **base,
                "episode_id": p.episode_id,
                "index": p.index,
                "task_id": p.task.id,
                "family": p.task.family,
                "split": p.task.split,
                "variant": p.variant,
                "agent": None,
            }
            ep = _Episode(ep_dir, doc)
            ep.defect("interrupted", "the collector stopped during this episode; not run again")
            out.append(ep.finish("interrupted"))
            continue
        out.append(await _run_one(cfg, p, world, model, shadow, base, nonce, surface))
    return out
