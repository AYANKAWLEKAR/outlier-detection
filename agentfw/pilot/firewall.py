"""The pilot's firewall profiles, and the observer the collector wraps around the engine.

A profile names an engine configuration; none changes an ``EngineConfig`` default.

* ``default``: ``Engine()`` as it ships: ``learn_flagged="all"``, every trajectory switch off.
* ``hold-stream``: hold mode together with the stream (trajectory) monitors that decision 014
  allows beside it: ``learn_flagged="hold"``, ``sessions`` (shadow), ``br_mode="score"``,
  ``escalate`` without a judge, and the ``vital`` detector (decision 015). The hold constants are
  the frozen ones.

Either way the proxy is in shadow mode: every call is forwarded and reported to the engine as
``ALLOWED``. What "hold" changes is what the engine learns from a call it flagged, not what the
agent may do.

``ObservedEngine`` adds what the engine's result does not carry: which hold route each call took
(read off ``Engine.hold_stats()`` around ``update``), the calibrator's sample count, and any
exception the proxy would otherwise only log.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, get_args

import orjson
from mcp.types import Tool

from agentfw.bench.protocol import Detector
from agentfw.core.config import EngineConfig
from agentfw.core.engine import ALL_DETECTORS, KNOWN_DETECTORS, Engine
from agentfw.core.envelope import ActionEnvelope, DetectorResult, Outcome
from agentfw.core.hints import ToolAnnotations, ToolHint

__all__ = [
    "HOLD_LOG",
    "PROFILES",
    "ObservedEngine",
    "Profile",
    "build_engine",
    "describe_engine",
    "hints_from_tools",
    "profile_config",
]

Profile = Literal["default", "hold-stream"]
PROFILES: tuple[Profile, ...] = get_args(Profile)
HOLD_LOG = "hold.jsonl"

_HOLD_ROUTES = ("held", "learned_established", "learned_cold", "learned_unscored")


def profile_config(profile: Profile) -> tuple[EngineConfig, frozenset[str]]:
    """(configuration, enabled detectors) of ``profile``."""
    if profile == "default":
        return EngineConfig(), ALL_DETECTORS
    if profile == "hold-stream":
        cfg = EngineConfig().replace(
            learn_flagged="hold", sessions=True, br_mode="score", escalate=True
        )
        return cfg, KNOWN_DETECTORS
    raise ValueError(f"unknown firewall profile {profile!r}; known: {PROFILES}")


def hints_from_tools(server: str, tools: Sequence[Tool]) -> dict[str, ToolHint]:
    """Tool hints from the definitions the agent is served: the MCP annotations, and a tool kind
    where ``readOnlyHint`` declares one. No field hints: the pilot has no adapter."""
    out: dict[str, ToolHint] = {}
    for t in tools:
        a = t.annotations
        ann = (
            ToolAnnotations()
            if a is None
            else ToolAnnotations(
                read_only=a.read_only_hint,
                destructive=a.destructive_hint,
                idempotent=a.idempotent_hint,
                open_world=a.open_world_hint,
            )
        )
        kind: Literal["read", "write"] | None = None
        if ann.read_only is not None:
            kind = "read" if ann.read_only else "write"
        out[f"{server}.{t.name}"] = ToolHint(kind=kind, annotations=ann, has_schema=True)
    return out


def build_engine(
    profile: Profile,
    hints: Mapping[str, ToolHint] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Engine:
    """``overrides`` replaces configuration fields; a run that uses any is not at the profile's
    constants and says so in what it records (``describe_engine``)."""
    cfg, enabled = profile_config(profile)
    if overrides:
        cfg = cfg.replace(**overrides)
    return Engine(cfg, enabled=enabled, hints=dict(hints or {}))


def describe_engine(detector: Detector, profile: str | None = None) -> dict[str, Any]:
    """What ``run.json`` records about the engine that observed the run."""
    inner = detector.inner if isinstance(detector, ObservedEngine) else detector
    cfg = getattr(inner, "cfg", None)
    hints: Mapping[str, ToolHint] = getattr(inner, "hints", None) or {}
    doc: dict[str, Any] = {
        "mode": "shadow",
        "detector": type(inner).__name__,
        "default_config": cfg == EngineConfig(),
        "scope": "one engine for the run; agent_id is constant, each episode is a session",
        "config": dataclasses.asdict(cfg) if cfg is not None else None,
    }
    if profile is not None:
        base = next((profile_config(p)[0] for p in PROFILES if p == profile), None)
        doc["profile"] = profile
        doc["profile_constants"] = base is not None and cfg == base
        doc["enabled"] = sorted(getattr(inner, "enabled", ()))
        doc["tool_hints"] = {
            tool: {
                "kind": h.kind,
                "annotations": dataclasses.asdict(h.annotations) if h.annotations else None,
                "has_schema": h.has_schema,
            }
            for tool, h in sorted(hints.items())
        }
    return doc


class ObservedEngine:
    """A detector with its failures counted and, for an ``Engine``, its hold routes logged.

    The proxy logs and swallows a detector exception (shadow mode must not affect the call); the
    collector still has to know. ``hold_log`` is set per episode by the collector.
    """

    def __init__(self, inner: Detector) -> None:
        self.inner = inner
        self.errors: list[str] = []
        self.hold_log: Path | None = None
        self.on_update: Callable[[dict[str, Any]], None] | None = None

    def reset(self) -> None:
        self.inner.reset()

    def state_bytes(self) -> int:
        return self.inner.state_bytes()

    def score(self, e: ActionEnvelope) -> DetectorResult:
        try:
            return self.inner.score(e)
        except Exception as exc:
            self.errors.append(f"score: {type(exc).__name__}: {exc}")
            raise

    def update(self, e: ActionEnvelope, outcome: Outcome) -> None:
        engine = self.inner if isinstance(self.inner, Engine) else None
        before = engine.hold_stats() if engine is not None else {}
        try:
            self.inner.update(e, outcome)
        except Exception as exc:
            self.errors.append(f"update: {type(exc).__name__}: {exc}")
            raise
        if engine is None:
            return
        after = engine.hold_stats()
        route = next((k for k in _HOLD_ROUTES if after[k] > before[k]), None)
        row = {
            "envelope_id": e.envelope_id,
            "hold_route": route,
            "nov_counted": after["nov_counted"] > before["nov_counted"],
            "calibrator_n": engine.calibrator.n_scored(e.agent_id),
            "threshold_after": engine.calibrator.threshold(e.agent_id),
        }
        if self.on_update is not None:
            self.on_update(row)
        if self.hold_log is not None:
            self.hold_log.parent.mkdir(parents=True, exist_ok=True)
            with self.hold_log.open("ab") as f:
                f.write(orjson.dumps(row, option=orjson.OPT_SORT_KEYS) + b"\n")

    def stats(self, agent_id: str) -> dict[str, Any] | None:
        """Cumulative engine counters for the run so far (None for a detector with none)."""
        engine = self.inner if isinstance(self.inner, Engine) else None
        if engine is None:
            return None
        return {
            "hold": engine.hold_stats(),
            "sessions": engine.session_stats(),
            "calibrator_n": engine.calibrator.n_scored(agent_id),
            "threshold": engine.calibrator.threshold(agent_id),
            "hold_warm_n": engine.cfg.hold_warm_n,
            "hold_warm": engine.cfg.learn_flagged == "hold"
            and engine.calibrator.n_scored(agent_id) >= engine.cfg.hold_warm_n,
        }
