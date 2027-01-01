"""Repeated-pass latency of ``Engine.score`` / ``Engine.update`` (diagnostic).

The spec §6.11 criterion is the single-pass tests in ``tests/perf/test_latency.py``; this tool
measures the spread around them. Each pass builds a fresh engine, warms it on the first
``n_warm`` pairs (score the first envelope of a pair, update with the second), then times only
the named call on the next ``n_timed`` pairs with ``perf_counter_ns``. GC stays on; a collection
that starts inside a timed call is counted through ``gc.callbacks``. Times are microseconds.

    python -m agentfw.bench.latency --profile {default,hold,hold-stream} \\
        (--synthetic | --traces DIR) [--what score|update] [--passes 5] --json OUT
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import math
import os
import statistics
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Literal, Protocol, get_args

import numpy as np
import orjson

from agentfw.bench.dataset import live_hints, load_dir
from agentfw.bench.replay import SCORE_VIEWS, ScoreView
from agentfw.core.config import EngineConfig
from agentfw.core.engine import Engine
from agentfw.core.envelope import (
    ActionEnvelope,
    DetectorResult,
    Outcome,
    RawCall,
    ResponseMeta,
)
from agentfw.core.hints import ToolAnnotations, ToolHint
from agentfw.core.ids import ulid_from
from agentfw.core.normalize import SessionTracker, normalize
from agentfw.pilot.firewall import build_engine
from agentfw.synth.dists import uniform

__all__ = [
    "DIAGNOSTIC_LINE",
    "IDLE_LOAD",
    "PROFILES",
    "SYNTH_HINTS",
    "WARM_MIN_OBS",
    "LatencyReport",
    "Pair",
    "PassStats",
    "engine_factory",
    "field_counts",
    "main",
    "measure",
    "pairs_from_dataset",
    "render",
    "synthetic_pairs",
]

#: A machine is idle when its 1-minute load average is at most this before measuring.
IDLE_LOAD = 2.0
#: A timed call is warm when its (agent, tool) key had at least this many prior observations.
WARM_MIN_OBS = 30
DIAGNOSTIC_LINE = (
    "diagnostic; the spec §6.11 criterion is the single-pass tests in tests/perf/test_latency.py"
)
DAY_MS = 86_400_000

What = Literal["score", "update"]
#: (envelope to score, envelope to update with).
Pair = tuple[ActionEnvelope, ActionEnvelope]
ProfileName = Literal["default", "hold", "hold-stream"]


class Scorable(Protocol):
    """What ``measure`` calls: ``Engine`` and the tests' stubs."""

    def score(self, e: ActionEnvelope) -> DetectorResult: ...

    def update(self, e: ActionEnvelope, outcome: Outcome) -> None: ...


@dataclass(frozen=True, slots=True)
class PassStats:
    p50: float
    p95: float
    p99: float
    max: float
    gc_in_timed: int


@dataclass(frozen=True, slots=True)
class LatencyReport:
    what: What
    config: str
    n_warm: int
    n_timed: int
    warm_share: float
    passes: tuple[PassStats, ...]
    pooled_p99: float
    median_p99: float
    min_p99: float
    max_p99: float
    load1_before: float
    load1_after: float
    idle: bool  # load1_before <= IDLE_LOAD


def engine_factory(
    profile: str, hints: Mapping[str, ToolHint] | None = None
) -> Callable[[], Engine]:
    """A fresh-engine factory for ``profile``, with ``hints`` (none: the profile as documented
    in :data:`PROFILES`)."""
    h = dict(hints or {})
    if profile == "default":
        return lambda: Engine(hints=h)
    if profile == "hold":
        return lambda: Engine(EngineConfig().replace(learn_flagged="hold"), hints=h)
    if profile == "hold-stream":
        return lambda: build_engine("hold-stream", h)
    raise ValueError(f"unknown latency profile {profile!r}; known: {get_args(ProfileName)}")


#: ``default`` = ``Engine()``; ``hold`` = ``Engine(EngineConfig().replace(learn_flagged="hold"))``;
#: ``hold-stream`` = ``agentfw.pilot.firewall.build_engine("hold-stream", hints)`` (no hints here;
#: :func:`engine_factory` adds them).
PROFILES: dict[str, Callable[[], Engine]] = {p: engine_factory(p) for p in get_args(ProfileName)}


def _stats(lat: np.ndarray[Any, np.dtype[np.float64]], n_gc: int) -> PassStats:
    p50, p95, p99 = np.percentile(lat, [50, 95, 99])
    return PassStats(float(p50), float(p95), float(p99), float(lat.max()), n_gc)


def measure(
    make_engine: Callable[[], Scorable],
    pairs: Sequence[Pair],
    *,
    n_warm: int,
    n_timed: int,
    passes: int = 5,
    what: What = "score",
    config: str = "",
) -> LatencyReport:
    if what not in get_args(What):
        raise ValueError(f"unknown what {what!r}; known: {get_args(What)}")
    if n_warm < 0 or n_timed < 1 or passes < 1:
        raise ValueError("need n_warm >= 0, n_timed >= 1 and passes >= 1")
    if len(pairs) < n_warm + n_timed:
        raise ValueError(f"{len(pairs)} pairs, need n_warm + n_timed = {n_warm + n_timed}")
    warm, timed = pairs[:n_warm], pairs[n_warm : n_warm + n_timed]

    obs: Counter[tuple[str, str]] = Counter((s.agent_id, s.tool_id) for s, _ in warm)
    n_warm_keys = 0
    for s, _ in timed:
        key = (s.agent_id, s.tool_id)
        n_warm_keys += obs[key] >= WARM_MIN_OBS
        obs[key] += 1

    in_timed = [False]
    n_gc = [0]

    def on_gc(phase: str, info: dict[str, int]) -> None:
        if phase == "start" and in_timed[0]:
            n_gc[0] += 1

    load_before = os.getloadavg()[0]
    out: list[PassStats] = []
    all_lat: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    gc.callbacks.append(on_gc)
    try:
        for _ in range(passes):
            eng = make_engine()
            for s, u in warm:
                eng.score(s)
                eng.update(u, Outcome.ALLOWED)
            lat = np.empty(n_timed)
            n_gc[0] = 0
            for j, (s, u) in enumerate(timed):
                if what == "score":
                    in_timed[0] = True
                    t0 = perf_counter_ns()
                    eng.score(s)
                    t1 = perf_counter_ns()
                    in_timed[0] = False
                    eng.update(u, Outcome.ALLOWED)
                else:
                    eng.score(s)
                    in_timed[0] = True
                    t0 = perf_counter_ns()
                    eng.update(u, Outcome.ALLOWED)
                    t1 = perf_counter_ns()
                    in_timed[0] = False
                lat[j] = (t1 - t0) / 1000.0
            out.append(_stats(lat, n_gc[0]))
            all_lat.append(lat)
    finally:
        in_timed[0] = False
        gc.callbacks.remove(on_gc)
    load_after = os.getloadavg()[0]

    p99s = [p.p99 for p in out]
    return LatencyReport(
        what=what,
        config=config,
        n_warm=n_warm,
        n_timed=n_timed,
        warm_share=n_warm_keys / n_timed,
        passes=tuple(out),
        pooled_p99=float(np.percentile(np.concatenate(all_lat), 99)),
        median_p99=float(statistics.median(p99s)),
        min_p99=min(p99s),
        max_p99=max(p99s),
        load1_before=load_before,
        load1_after=load_after,
        idle=load_before <= IDLE_LOAD,
    )


def render(r: LatencyReport) -> str:
    per = ", ".join(f"{p.p99:.1f}" for p in r.passes)
    gcs = sum(p.gc_in_timed for p in r.passes)
    return (
        f"Engine.{r.what} latency [{r.config or '-'}], {len(r.passes)} passes of {r.n_timed} timed "
        f"calls after {r.n_warm} warm (warm share {r.warm_share:.3f}): p99 pooled "
        f"{r.pooled_p99:.1f} us, median {r.median_p99:.1f} us, min {r.min_p99:.1f} us, max "
        f"{r.max_p99:.1f} us; per-pass p99 [{per}]; GCs in timed calls {gcs}; load1 "
        f"{r.load1_before:.2f} -> {r.load1_after:.2f} ({'idle' if r.idle else 'not idle'})\n"
        f"{DIAGNOSTIC_LINE}"
    )


# -- inputs ---------------------------------------------------------------------------------------


def _order(r: RawCall) -> tuple[int, str, int]:
    return (r.ts_unix_ms, r.session_id, r.seq_no)  # agentfw.bench.replay's replay order


def _tiles(raws: Sequence[RawCall], tile_to: int) -> list[RawCall]:
    """Whole copies of ``raws`` (replay order) until at least ``tile_to`` calls; copy ``k > 0``
    has fresh envelope and session ids and timestamps shifted by ``k`` whole spans of days, so
    each copy starts after the previous one ends."""
    ordered = sorted(raws, key=_order)
    if not ordered:
        raise ValueError("empty dataset")
    lo, hi = ordered[0].ts_unix_ms, ordered[-1].ts_unix_ms
    span = (hi - lo) // DAY_MS + 1  # whole days, strictly longer than the dataset
    n_tiles = max(1, math.ceil(tile_to / len(ordered)))
    out = list(ordered)
    for k in range(1, n_tiles):
        shift = k * span * DAY_MS
        for i, r in enumerate(ordered):
            ts = r.ts_unix_ms + shift
            out.append(
                r.model_copy(
                    update={
                        "envelope_id": ulid_from(ts, k * len(ordered) + i),
                        "session_id": f"{r.session_id}.t{k}",
                        "ts_unix_ms": ts,
                    }
                )
            )
    return out


def pairs_from_dataset(
    d: Path, *, score_view: ScoreView = "pre_response", tile_to: int = 15_000
) -> list[Pair]:
    """(scored, updated) pairs of the dataset at ``d``, normalized as
    :func:`agentfw.bench.replay.replay` does under ``score_view`` (``pre_response``: one tracker
    per session, the call scored without its response and updated and observed with it;
    ``full``: one tracker, the same envelope twice), tiled to at least ``tile_to`` pairs."""
    if score_view not in SCORE_VIEWS:
        raise ValueError(f"unknown score view {score_view!r}; known: {SCORE_VIEWS}")
    raws, _, _ = load_dir(d)
    out: list[Pair] = []
    tracker = SessionTracker()
    trackers: dict[str, SessionTracker] = {}
    for r in _tiles(raws, tile_to):
        if score_view == "pre_response":
            tr = trackers.setdefault(r.session_id, SessionTracker())
            s = normalize(r.model_copy(update={"response_meta": None}), tr)
            u = normalize(r, tr)
            tr.observe(u)
            out.append((s, u))
        else:
            e = normalize(r, tracker)
            tracker.observe(e)
            out.append((e, e))
    return out


# The synthetic stream of tests/perf/test_latency.py (``_stream``), reproduced so the CLI does not
# import the tests; tests/bench/test_latency_tool.py checks the two are equal (``discount_pct`` to
# the last bit: it is drawn with ``dists.uniform``, which can round one ulp away from
# ``Generator.uniform`` on macOS arm64). The perf tests themselves use ``_stream``.
_AGENTS = ("agent_a", "agent_b")
_TOOLS = ("stripe.create_refund", "zendesk.update_ticket")
_T0 = 1_700_000_000_000
SYNTH_N_WARM = 5_000
SYNTH_N_TIMED = 10_000
#: The synthetic stream's hints: its refund tool declared destructive (as ``HOLD_HINTS`` there).
SYNTH_HINTS: dict[str, ToolHint] = {
    _TOOLS[0]: ToolHint(annotations=ToolAnnotations(destructive=True))
}


def _synth_args(rng: np.random.Generator, i: int) -> dict[str, Any]:
    return {
        "amount": round(float(rng.lognormal(3.6, 0.4)), 2),
        "fee": round(float(rng.lognormal(1.0, 0.3)), 2),
        "quantity": int(rng.integers(1, 5)),
        "discount_pct": uniform(rng, 0.0, 20.0),  # dists.uniform: the repo's only uniform draw
        "tax": round(float(rng.lognormal(0.5, 0.2)), 2),
        "currency": ["usd", "eur", "gbp"][int(rng.integers(0, 3))],
        "status": ["open", "pending", "closed"][int(rng.integers(0, 3))],
        "priority": ["low", "normal", "high"][int(rng.integers(0, 3))],
        "channel": ["web", "email", "phone"][int(rng.integers(0, 3))],
        "reason": ["duplicate", "fraudulent", "requested_by_customer"][int(rng.integers(0, 3))],
        "region": ["us", "eu"][int(rng.integers(0, 2))],
        "customer_id": f"cus_{int(rng.integers(0, 200)):010d}",
        "charge_id": f"ch_{i:012d}",
        "email": f"user{int(rng.integers(0, 50))}@acme.example",
        "notify": bool(rng.integers(0, 2)),
        "lang": ["en", "de"][int(rng.integers(0, 2))],
        "source": ["agent", "api"][int(rng.integers(0, 2))],
    }


def synthetic_pairs(n: int, *, tracker: SessionTracker | None = None) -> list[Pair]:
    """The first ``n`` calls of the single-pass tests' synthetic stream (seed 0), as ``(e, e)``."""
    rng = np.random.default_rng(0)
    tr = tracker if tracker is not None else SessionTracker()
    out: list[Pair] = []
    for i in range(n):
        agent = _AGENTS[i % len(_AGENTS)]
        raw = RawCall(
            envelope_id=ulid_from(_T0 + i * 7_000, i),
            session_id=f"{agent}-s{i // 20}",
            agent_id=agent,
            principal_id="p1",
            seq_no=(i // len(_AGENTS)) % 10,
            ts_unix_ms=_T0 + i * 7_000,
            tool_id=_TOOLS[(i // len(_AGENTS)) % len(_TOOLS)],
            args=_synth_args(rng, i),
            response_meta=ResponseMeta(item_count=int(rng.integers(1, 10))),
        )
        e = normalize(raw, tr)
        tr.observe(e)
        out.append((e, e))
    return out


def field_counts(pairs: Sequence[Pair]) -> Counter[int]:
    """How many scored envelopes have each number of fields (``flat_args`` + ``derived``)."""
    return Counter(len(s.flat_args) + len(s.derived) for s, _ in pairs)


# -- CLI ------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m agentfw.bench.latency")
    p.add_argument("--profile", choices=get_args(ProfileName), required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--synthetic", action="store_true", help="tests/perf's synthetic stream")
    src.add_argument("--traces", type=Path, help="a dataset directory (live_hints, tiled)")
    p.add_argument("--what", choices=get_args(What), default="score")
    p.add_argument("--passes", type=int, default=5)
    p.add_argument("--score-view", choices=SCORE_VIEWS, default="pre_response")
    p.add_argument("--n-warm", type=int, default=SYNTH_N_WARM)
    p.add_argument("--n-timed", type=int, default=None, help="default: every pair after warm-up")
    p.add_argument("--tile-to", type=int, default=15_000)
    p.add_argument("--json", type=Path, required=True)
    a = p.parse_args(argv)

    if a.synthetic:
        n_timed = a.n_timed if a.n_timed is not None else SYNTH_N_TIMED
        pairs = synthetic_pairs(a.n_warm + n_timed)
        make = engine_factory(a.profile, SYNTH_HINTS)
        source: dict[str, Any] = {"source": "synthetic", "hints": "SYNTH_HINTS"}
    else:
        pairs = pairs_from_dataset(a.traces, score_view=a.score_view, tile_to=a.tile_to)
        n_timed = a.n_timed if a.n_timed is not None else len(pairs) - a.n_warm
        make = engine_factory(a.profile, live_hints(a.traces))
        source = {"source": str(a.traces), "hints": "live_hints", "score_view": a.score_view}
    try:
        rep = measure(
            make,
            pairs,
            n_warm=a.n_warm,
            n_timed=n_timed,
            passes=a.passes,
            what=a.what,
            config=a.profile,
        )
    except ValueError as exc:
        p.error(str(exc))
    a.json.parent.mkdir(parents=True, exist_ok=True)
    doc = dataclasses.asdict(rep) | source | {"pairs": len(pairs), "note": DIAGNOSTIC_LINE}
    a.json.write_bytes(orjson.dumps(doc, option=orjson.OPT_INDENT_2))
    print(f"{source['source']}: {len(pairs)} pairs")
    print(render(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
