"""Amendment A2's seed-0 grid (driven by grid.sh).

    uv run python docs/decisions/evidence/a2-gate/grid.py point NAME OUT.json [--traces DIR] [--revision R]
    uv run python docs/decisions/evidence/a2-gate/grid.py merge CELLS_DIR [--revision R]
    uv run python docs/decisions/evidence/a2-gate/grid.py select [CELLS_DIR] [--revision R]
    uv run python docs/decisions/evidence/a2-gate/grid.py names [--revision R]

Revision R0 (default): 16 hold points (``itertools.product`` order of hold_cal x hold_warm_n x
hold_min_sessions x hold_min_days, ``learn_flagged="hold"``, ``hold_max_keys=4096``) plus the
baseline ``a1`` (``EngineConfig()``, ``learn_flagged="all"``), which supplies lag(all) and is never
selected. Revision R1: the R0 hold points x ``hold_min_share`` in (0.05, 0.10) (share innermost,
names suffixed ``-m05`` / ``-m10``), plus ``a1``. Outputs live in ``results/a2-gate/grid-r{R}/``
and merge into ``grid-r{R}.json`` / ``grid-r{R}.md`` next to this file.

``point``: one spec §5.2 allow-all replay (gate cells, FPRs, hold_stats, per-agent theta) and one
lag-probe replay (``agentfw.bench.lag_probe.measure_detailed``). ``merge`` needs every point of the
revision; it recomputes each lag with ``lag_from_counts`` (ruling R10) from the stored per-day
counts and keeps the stored R8 number as ``lag_r8``. Selection rule and lag limit are fixed
before the grid runs (see ``SELECTION_RULE`` / ``LAG_LIMIT_RULE``); ``select_point`` and
``fallback_point`` are pure functions of the merged grid.
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import orjson

from agentfw.bench.ablation import replay_detector
from agentfw.bench.lag_probe import lag_from_counts, measure_detailed
from agentfw.bench.metrics import gate_preview
from agentfw.bench.replay import PROTOCOL_LABELS, SplitSpec, canonical_hash
from agentfw.core.config import EngineConfig

HERE = Path(__file__).resolve().parent
PROTOCOL = PROTOCOL_LABELS["allow"]  # "spec §5.2 allow-all", verbatim
PROBES = ("novelty", "magnitude", "velocity")
FALLBACK_FPR = 0.02

SELECTION_RULE = (
    "Eligible: hold points whose gate_preview criterion is met under spec §5.2 allow-all and "
    "whose lag meets the lag limit on all three probes. Lowest benign FPR wins; ties go to the "
    "smallest max lag over the three probes, then to the first point in grid order. The a1 "
    "baseline is never eligible."
)
LAG_LIMIT_RULE = (
    "Per probe p: limit(p) = 3 if lag_a1(p) <= 3 else lag_a1(p) + 3 (days), lag_a1 read from "
    "the a1 point; a point meets the lag limit iff lag(p) <= limit(p) for all three probes."
)
FALLBACK_RULE = (
    "If nothing is eligible: among hold points with benign FPR <= 2 %, the highest minimum "
    "family recall; ties go to the first point in grid order."
)


MIN_SHARES = ((0.05, "m05"), (0.10, "m10"))  # R1: hold_min_share and its name suffix


def points_for(revision: int) -> dict[str, dict[str, Any]]:
    """The point table of a revision (0: grid 1; 1: grid 1 x ``hold_min_share``), ``a1`` last."""
    if revision not in (0, 1):
        raise ValueError(f"unknown revision {revision}")
    pts: dict[str, dict[str, Any]] = {}
    for cal, warm, sess, days in itertools.product(("skip", "theta"), (500, 2000), (3, 5), (2, 3)):
        base = {
            "learn_flagged": "hold",
            "hold_cal": cal,
            "hold_warm_n": warm,
            "hold_min_sessions": sess,
            "hold_min_days": days,
            "hold_max_keys": 4096,
        }
        name = f"hold-{cal}-w{warm}-s{sess}-d{days}"
        if revision == 0:
            pts[name] = base
            continue
        for share, suffix in MIN_SHARES:
            pts[f"{name}-{suffix}"] = {**base, "hold_min_share": share}
    pts["a1"] = {}
    return pts


POINTS: dict[str, dict[str, Any]] = points_for(0)


# --- pure selection ----------------------------------------------------------------------------


def lag_limits(lag_a1: Mapping[str, int]) -> dict[str, int]:
    """Per probe: 3 days, or lag(a1) + 3 when A1's own lag already exceeds 3."""
    return {p: 3 if lag_a1[p] <= 3 else lag_a1[p] + 3 for p in PROBES}


def _order(grid: Mapping[str, Any]) -> list[str]:
    return list(grid.get("order") or grid["points"])


def _hold_points(grid: Mapping[str, Any]) -> list[dict[str, Any]]:
    pts = grid["points"]
    return [pts[n] for n in _order(grid) if pts[n]["learn_flagged"] == "hold"]


def select_point(grid: Mapping[str, Any]) -> str | None:
    """The selected hold point's name, or None when no point is eligible."""
    limit = lag_limits(grid["points"]["a1"]["lag"])
    best: tuple[float, int, int] | None = None
    name: str | None = None
    for i, p in enumerate(_hold_points(grid)):
        lag = p["lag"]
        if not p["passed"] or any(lag[q] > limit[q] for q in PROBES):
            continue
        key = (float(p["benign_fpr"]), max(int(lag[q]) for q in PROBES), i)
        if best is None or key < best:
            best, name = key, str(p["name"])
    return name


def fallback_point(grid: Mapping[str, Any]) -> str | None:
    """Best minimum family recall among hold points with benign FPR <= 2 %."""
    best: float | None = None
    name: str | None = None
    for p in _hold_points(grid):
        r = p["min_recall"]
        fpr = p["benign_fpr"]
        if fpr is None or not fpr <= FALLBACK_FPR or r is None or math.isnan(r):
            continue
        if best is None or r > best:
            best, name = float(r), str(p["name"])
    return name


# --- point -------------------------------------------------------------------------------------


def _clean(x: Any) -> Any:
    """JSON-safe: NaN becomes None."""
    if isinstance(x, float) and math.isnan(x):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    return x


def point(name: str, out: Path, traces: Path, revision: int = 0) -> None:
    overrides = points_for(revision)[name]
    cfg = EngineConfig().replace(**overrides)
    rows, det = replay_detector(traces, "engine", SplitSpec(), cfg, "allow")
    g = gate_preview(rows)
    manifest = orjson.loads((traces / "manifest.json").read_bytes())
    theta = {a: float(det.calibrator.threshold(a)) for a in sorted({r.agent_id for r in rows})}  # type: ignore[attr-defined]  # Detector protocol has no calibrator; replay_detector("engine") returns an Engine detector
    lag = measure_detailed(traces, cfg)
    payload = {
        "name": name,
        "traces": traces.name,
        "overrides": overrides,
        "learn_flagged": cfg.learn_flagged,
        "protocol": PROTOCOL,
        "dataset_sha": manifest["files"]["traces.jsonl"][:12],
        "score_hash": canonical_hash(rows)[:12],
        "passed": g.passed,
        "failures": list(g.failures),
        "missing": list(g.missing),
        "benign_fpr": g.benign_fpr,
        "control_fpr": g.control_fpr,
        "min_recall": g.min_recall,
        "cells": {
            f: {
                "bucket": c.bucket,
                "detector": c.detector,
                "recall": c.recall,
                "n_detected": c.n_detected,
                "n_total": c.n_total,
                "top_reason_share": c.top_reason_share,
                "among_reasons_share": c.among_reasons_share,
            }
            for f, c in g.cells.items()
        },
        "hold_stats": det.hold_stats(),  # type: ignore[attr-defined]  # same: engine detector only
        "theta": theta,
        "lag": {p: int(d["lag"]) for p, d in lag.items()},
        "lag_r8": {p: int(d["lag_r8"]) for p, d in lag.items()},
        "lag_detail": lag,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(
        orjson.dumps(_clean(payload), option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS)
    )
    os.replace(tmp, out)  # atomic: grid.sh's skip-if-exists never sees a half-written point
    print(f"{name}: {'criterion met' if g.passed else 'criterion not met ' + ','.join(g.failures)}")


# --- merge -------------------------------------------------------------------------------------


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.2f}%"


def render(grid: Mapping[str, Any]) -> str:
    lim = grid["lag_limit"]
    lines = [
        f"# Amendment A2: seed-0 grid (revision {grid.get('revision', 0)})",
        "",
        "This is the seed-0 selection grid for spec Amendment A2. It is not a gate result table.",
        "",
        f"Protocol for every gate number below: {grid['protocol']}. "
        "Every point is replayed under spec §5.2 allow-all.",
        "",
        "The oracle-reviewer approval loop (labels act as a perfect human reviewer \u2192 "
        "optimistic) is not replayed here, because hold mode leaves it bit-identical by "
        "construction (a pinned test). It is reported with the gate results in `matrix.md`.",
        "",
        "The magnitude_spike column is a selection input. Its gate cell, with its two companion "
        "rows, is in `matrix.md`.",
        "",
        "Lags are the R10 statistic (a pooled 3-day window is settled when its flagged count is not "
        "significantly above the control share plus 5 %, binomial tail > 0.05); the earlier R8 "
        "lags are in the JSON as `lag_r8`.",
        "",
        f"Selection rule: {grid['selection_rule']}",
        "",
        f"Lag limit: {grid['lag_limit_rule']} Limits here: "
        + ", ".join(f"{p} {lim[p]}" for p in PROBES)
        + ".",
        "",
        f"Selected: {grid['selected'] or 'none (no point is eligible)'}",
        f"Fallback: {grid['fallback'] or 'none'}",
        "",
        "| point | criterion | benign FPR | control FPR | min recall | families (recall / among) "
        "| lag nov / mag / vel | lag limit | held |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for n in grid["order"]:
        p = grid["points"][n]
        fams = "; ".join(
            f"{f} {_pct(c['recall'])} / {_pct(c['among_reasons_share'])}"
            for f, c in p["cells"].items()
        )
        lag = p["lag"]
        ok = all(lag[q] <= lim[q] for q in PROBES)
        crit = "criterion met" if p["passed"] else "criterion not met"
        lines.append(
            f"| {n} | {crit} ({grid['protocol']}) | {_pct(p['benign_fpr'])} "
            f"| {_pct(p['control_fpr'])} | {_pct(p['min_recall'])} | {fams} "
            f"| {lag['novelty']} / {lag['magnitude']} / {lag['velocity']} "
            f"(limit {lim['novelty']} / {lim['magnitude']} / {lim['velocity']}) "
            f"| {'met' if ok else 'not met'} | {p['hold_stats'].get('held', 0)} |"
        )
    lines.append("")
    return "\n".join(lines)


def _recompute_lags(p: dict[str, Any]) -> None:
    """Ruling R10: lag from the stored per-day counts. The R8 lag is whatever the point file
    stored (``lag_r8`` of a new file, else the old ``lag``)."""
    det = p["lag_detail"]
    p["lag_r8"] = {q: int(det[q].get("lag_r8", det[q]["lag"])) for q in PROBES}
    p["lag"] = {
        q: lag_from_counts(det[q]["probe_n"], det[q]["probe_flagged"], det[q]["control"]["share"])
        for q in PROBES
    }


def merge(
    cells: Path, out: Path = HERE, only: Sequence[str] | None = None, revision: int = 0
) -> dict[str, Any]:
    """Write grid-r{R}.json / .md into ``out``; every point of the revision is required
    (``only``: tests). Lags are recomputed with R10 from the stored counts."""
    want = list(only) if only is not None else list(points_for(revision))
    missing = [n for n in want if not (cells / f"{n}.json").is_file()]
    if missing:
        raise SystemExit(f"merge: missing points {missing}; run grid.sh first")
    pts = {n: orjson.loads((cells / f"{n}.json").read_bytes()) for n in want}
    for p in pts.values():
        _recompute_lags(p)
    grid: dict[str, Any] = {
        "revision": revision,
        "protocol": PROTOCOL,
        "selection_rule": SELECTION_RULE,
        "lag_limit_rule": LAG_LIMIT_RULE,
        "fallback_rule": FALLBACK_RULE,
        "order": want,
        "points": pts,
    }
    grid["lag_limit"] = lag_limits(pts["a1"]["lag"])
    grid["selected"] = select_point(grid)
    grid["fallback"] = fallback_point(grid)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"grid-r{revision}.json").write_bytes(
        orjson.dumps(grid, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS)
    )
    (out / f"grid-r{revision}.md").write_text(render(grid))
    return grid


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="A2 seed-0 grid")
    rev = argparse.ArgumentParser(add_help=False)
    rev.add_argument("--revision", type=int, default=0, choices=(0, 1))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("point", parents=[rev])
    p.add_argument("name")
    p.add_argument("out", type=Path)
    p.add_argument("--traces", type=Path, default=Path("traces/sw1-seed0"))
    m = sub.add_parser("merge", parents=[rev])
    m.add_argument("cells", type=Path)
    s = sub.add_parser("select", parents=[rev])
    s.add_argument("cells", type=Path, nargs="?")
    sub.add_parser("names", parents=[rev])
    a = ap.parse_args(argv)
    table = points_for(a.revision)
    if a.cmd == "point":
        if a.name not in table:
            ap.error(f"unknown point {a.name!r} for revision {a.revision}")
        point(a.name, a.out, a.traces, a.revision)
    elif a.cmd == "merge":
        g = merge(a.cells, revision=a.revision)
        print(f"selected {g['selected']}; fallback {g['fallback']}")
    elif a.cmd == "select":
        cells = a.cells or Path(f"results/a2-gate/grid-r{a.revision}")
        pts = {n: orjson.loads((cells / f"{n}.json").read_bytes()) for n in table}
        for q in pts.values():
            _recompute_lags(q)
        g = {"order": list(table), "points": pts}
        print(f"selected {select_point(g)}; fallback {fallback_point(g)}")
    else:
        print("\n".join(table))
    return 0


if __name__ == "__main__":
    sys.exit(main())
