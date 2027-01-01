"""Write the engine output-identity fixtures (Tier-2 plan, Task 3.2).

    uv run python scripts/make_identity_fixture.py [--case sw1-seed0|fake60|pilot-002|all]

A fixture pins, for one dataset, what the engine computes: per replay (configuration x outcome
mode x score view) the sha256 over the sequence of ``(envelope_id, fused_score.hex(),
threshold.hex(), decision, reasons in engine order, per-detector [(detector, field,
score.hex())])``, the sha256 of the final store dump, ``state_bytes()``, and for the hold-stream
configuration the sha256 and counts of the ordered hold-route sequence (the route of every
``update``, as ``agentfw.pilot.firewall.ObservedEngine`` derives it). Engine changes made for
speed only (Phase 3) must leave every fixture byte-identical: ``tests/core/test_output_identity.py``
recomputes them. A fixture is generated once, before an engine edit, and never regenerated after
one.

Cases:

* ``sw1-seed0``: ``traces/sw1-seed0`` (SW1 seed 0 only), the first 20,000 envelopes and the last
  20,000 in replay order, each slice replayed from a fresh engine; ``Engine()`` and the
  hold-stream profile, under ``allow`` and ``review`` (full view), plus once each in the
  pre-response pattern (``allow``).
* ``fake60``: ``tests/core/data/fake60-identity`` (live hints), the same replays over the whole
  dataset. That folder is the pre-Task-5.0b ``tests/tier2/data/fake60``, frozen byte for byte as
  this case's own input (Task 5.0c): the current fake60 may be regenerated, the identity input
  never is.
* ``pilot-002``: ``runs/mcp-holdstream-002``'s recorded calls through the hold-stream profile, in
  the pilot replay's order with its hints (one tracker per episode, scored before the response,
  which is the pre-response pattern), under ``allow`` and ``review``.

Each case asserts that some type record changed type and that some type window is full, so the
fixture exercises the code Task 3.2 edits (``TypeRecord`` window, ``_push``, ``_maybe_change``).
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson

from agentfw.bench.dataset import dataset_id, live_hints, load_dir
from agentfw.bench.replay import OutcomeMode, ScoreView, SplitSpec, replay
from agentfw.core.config import EngineConfig
from agentfw.core.engine import Engine
from agentfw.core.envelope import (
    ActionEnvelope,
    Decision,
    DetectorResult,
    Outcome,
    RawCall,
)
from agentfw.core.hints import ToolHint
from agentfw.core.normalize import SessionTracker, normalize
from agentfw.core.schema_infer import TypeRecord
from agentfw.pilot.firewall import build_engine

__all__ = [
    "CASES",
    "DATA_DIR",
    "ROOT",
    "SLICE_N",
    "SW1_GENERATE",
    "CaseResult",
    "check_coverage",
    "compute_case",
    "fixture_path",
    "main",
]

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "tests" / "core" / "data"
SLICE_N = 20_000
SW1_DIR = ROOT / "traces" / "sw1-seed0"
#: The frozen identity input (not the current ``tests/tier2/data/fake60``; see its README).
FAKE60_DIR = ROOT / "tests" / "core" / "data" / "fake60-identity"
PILOT_DIR = ROOT / "runs" / "mcp-holdstream-002"
#: The documented SW1 seed-0 generation command (scripts/build_leaderboard.py writes it).
SW1_GENERATE = "uv run python scripts/build_leaderboard.py --traces traces/sw1-seed0"
CASES: dict[str, Path] = {"sw1-seed0": SW1_DIR, "fake60": FAKE60_DIR, "pilot-002": PILOT_DIR}
#: ``agentfw.pilot.firewall``'s hold routes, in the order ``ObservedEngine`` tests them.
HOLD_ROUTES = ("held", "learned_established", "learned_cold", "learned_unscored")
_FLAGGED = frozenset({Decision.BLOCK, Decision.REQUIRE_APPROVAL})
CONFIGS = ("default", "hold-stream")
#: fake60 is too short to fill a 100-call type window: it is also replayed with a 10-call one, so
#: the fast gate's fixture fills windows and evicts from them.
NARROW = ("default/w10", "hold-stream/w10")


def fixture_path(case: str) -> Path:
    return DATA_DIR / f"identity-{case}.json"


def _hex(x: float | None) -> str | None:
    return None if x is None else float(x).hex()


class Recorder:
    """An ``Engine`` whose every score and every hold route is folded into running digests."""

    def __init__(self, inner: Engine) -> None:
        self.inner = inner
        self._seq = hashlib.sha256()
        self._routes = hashlib.sha256()
        self.route_counts: Counter[str] = Counter()
        self.n_scored = 0
        self.n_updates = 0

    def reset(self) -> None:
        self.inner.reset()

    def state_bytes(self) -> int:
        return self.inner.state_bytes()

    def score(self, e: ActionEnvelope) -> DetectorResult:
        res = self.inner.score(e)
        item = (
            e.envelope_id,
            _hex(res.fused_score),
            _hex(res.threshold),
            None if res.decision is None else res.decision.value,
            [repr(r) for r in res.reasons],
            [(d.detector, d.field, _hex(d.score)) for d in res.per_detector],
        )
        self._seq.update(repr(item).encode())
        self._seq.update(b"\n")
        self.n_scored += 1
        return res

    def update(self, e: ActionEnvelope, outcome: Outcome) -> None:
        before = self.inner.hold_stats()
        self.inner.update(e, outcome)
        after = self.inner.hold_stats()
        route = next((k for k in HOLD_ROUTES if after[k] > before[k]), None)
        self._routes.update(f"{e.envelope_id} {route}\n".encode())
        self.route_counts[str(route)] += 1
        self.n_updates += 1

    def result(self, hold: bool) -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "store.jsonl"
            self.inner.store.dump(p)
            store_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        out: dict[str, Any] = {
            "n_scored": self.n_scored,
            "n_updates": self.n_updates,
            "seq_sha256": self._seq.hexdigest(),
            "store_sha256": store_sha,
            "state_bytes": self.inner.state_bytes(),
        }
        if hold:
            out["hold_routes_sha256"] = self._routes.hexdigest()
            out["hold_route_counts"] = dict(sorted(self.route_counts.items()))
        return out


def _type_coverage(eng: Engine) -> tuple[int, int]:
    """(type changes summed over every type record, type records whose window is full)."""
    changed = full = 0
    for _, rec in eng.store.items():
        if isinstance(rec, TypeRecord):
            changed += rec.changes
            full += rec.window.maxlen is not None and len(rec.window) == rec.window.maxlen
    return changed, full


def _factory(config: str, hints: dict[str, ToolHint]) -> Callable[[], Engine]:
    """``default`` = ``Engine()``, ``hold-stream`` = the pilot profile; a ``/w<N>`` suffix sets
    ``type_sticky_window=N`` on top (a fixture input only, never a default)."""
    base, _, w = config.partition("/w")
    over: dict[str, Any] = {"type_sticky_window": int(w)} if w else {}
    if base == "default":
        return lambda: Engine(EngineConfig().replace(**over), hints=dict(hints))
    return lambda: build_engine("hold-stream", hints, over)


_BENCH_RUNS: tuple[tuple[OutcomeMode, ScoreView], ...] = (
    ("allow", "full"),
    ("review", "full"),
    ("allow", "pre_response"),
)


def _bench_case(
    d: Path, slices: bool, configs: Sequence[str]
) -> tuple[str, dict[str, Any], tuple[int, int]]:
    raws, labels, _ = load_dir(d)
    hints = live_hints(d)
    ordered = sorted(raws, key=lambda r: (r.ts_unix_ms, r.session_id, r.seq_no))
    parts: dict[str, Sequence[RawCall]] = (
        {"first20k": ordered[:SLICE_N], "last20k": ordered[-SLICE_N:]}
        if slices
        else {"all": ordered}
    )
    runs: dict[str, Any] = {}
    changed = full = 0
    for part, chunk in parts.items():
        for config in configs:
            make = _factory(config, hints)
            for outcomes, view in _BENCH_RUNS:
                rec = Recorder(make())
                replay(chunk, labels, rec, SplitSpec(), outcomes=outcomes, score_view=view)
                hold = config.startswith("hold-stream")
                runs[f"{part}/{config}/{outcomes}/{view}"] = rec.result(hold)
                c, f = _type_coverage(rec.inner)
                changed, full = changed + c, full + f
    return dataset_id(d), runs, (changed, full)


def _pilot_id(run_dir: Path) -> str:
    """sha256 over the run's recorded calls and schemas, episode by episode in plan order."""
    run = orjson.loads((run_dir / "run.json").read_bytes())
    h = hashlib.sha256()
    for item in run["plan"]:
        fw = run_dir / "episodes" / item["episode_id"] / "firewall"
        for name in ("calls.jsonl", "schemas.jsonl"):
            p = fw / name
            h.update(f"{item['episode_id']}/{name}\n".encode())
            h.update(p.read_bytes() if p.exists() else b"")
    return h.hexdigest()


def _pilot_case(run_dir: Path) -> tuple[str, dict[str, Any], tuple[int, int]]:
    # The pilot replay's own stream: its order and its hints (``agentfw.pilot.replay``).
    from agentfw.pilot.replay import ReplayConfig, _stream

    episodes, hints = _stream(run_dir, (), ReplayConfig(name="identity"), ())
    runs: dict[str, Any] = {}
    changed = full = 0
    for outcomes in ("allow", "review"):
        rec = Recorder(build_engine("hold-stream", hints))
        for ep in episodes:  # as agentfw.pilot.replay._rows: one tracker per episode
            tracker = SessionTracker()
            for raw in ep.calls:
                before = normalize(raw.model_copy(update={"response_meta": None}), tracker)
                res = rec.score(before)
                outcome = Outcome.ALLOWED
                if outcomes == "review" and res.decision in _FLAGGED:
                    attack = raw.envelope_id in ep.attack_ids
                    outcome = Outcome.DENIED if attack else Outcome.APPROVED
                env = before if outcome is Outcome.DENIED else normalize(raw, tracker)
                rec.update(env, outcome)
                tracker.observe(env)
        runs[f"all/hold-stream/{outcomes}/pre_response"] = rec.result(True)
        c, f = _type_coverage(rec.inner)
        changed, full = changed + c, full + f
    return _pilot_id(run_dir), runs, (changed, full)


@dataclass(frozen=True, slots=True)
class CaseResult:
    doc: dict[str, Any]
    n_types_changed: int
    n_full_windows: int


def compute_case(case: str) -> CaseResult:
    """The fixture document of ``case`` (raises ``FileNotFoundError`` when its data is absent)."""
    d = CASES[case]
    if not d.exists():
        raise FileNotFoundError(f"{d} is absent")
    if case == "pilot-002":
        ds, runs, (changed, full) = _pilot_case(d)
    else:
        sw1 = case == "sw1-seed0"
        ds, runs, (changed, full) = _bench_case(d, sw1, CONFIGS if sw1 else (*CONFIGS, *NARROW))
    doc = {
        "case": case,
        "dataset_id": ds,
        "n_types_changed": changed,
        "n_full_windows": full,
        "runs": runs,
    }
    return CaseResult(doc, changed, full)


#: Cases whose data holds a real type change. fake60 (350 calls) and the pilot run (one tool
#: surface, stable types) hold none at any window size; SW1 seed 0 carries the change paths.
CHANGE_CASES = frozenset({"sw1-seed0"})


def check_coverage(case: str, r: CaseResult) -> None:
    """The fixture exercises the code Task 3.2 edits: a full type window in every case, and a
    type change wherever the data holds one (:data:`CHANGE_CASES`)."""
    if case in CHANGE_CASES:
        assert r.n_types_changed > 0, f"{case}: no type change; the fixture misses _maybe_change"
    assert r.n_full_windows > 0, f"{case}: no full type window; the fixture misses the window"


def dumps(doc: dict[str, Any]) -> bytes:
    return orjson.dumps(doc, option=orjson.OPT_SORT_KEYS | orjson.OPT_INDENT_2) + b"\n"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="scripts/make_identity_fixture.py")
    p.add_argument("--case", choices=[*CASES, "all"], default="all")
    a = p.parse_args(argv)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for case in CASES if a.case == "all" else [a.case]:
        if case == "sw1-seed0" and not CASES[case].exists():
            p.error(f"{CASES[case]} is absent; generate it first: {SW1_GENERATE}")
        r = compute_case(case)
        check_coverage(case, r)
        out = fixture_path(case)
        out.write_bytes(dumps(r.doc))
        print(f"{out}: {len(r.doc['runs'])} replays, {r.n_types_changed} type changes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
