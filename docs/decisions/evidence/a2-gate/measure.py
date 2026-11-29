"""Amendment A2's evidence matrix: SW1 seeds 0-3 and the sensitivity dataset (run.sh).

The matrix was not produced, and seeds 1-3 are no longer held out (``run.sh`` refuses to start
without an explicit opt-in; see ``docs/decisions/011-a2-hold-flagged.md``, Departures).

    uv run python docs/decisions/evidence/a2-gate/measure.py gen SEED OUT_DIR [FAR_MULT]
    uv run python docs/decisions/evidence/a2-gate/measure.py cell TRACES_DIR ENGINE PROTOCOL OUT.json
    uv run python docs/decisions/evidence/a2-gate/measure.py lag TRACES_DIR PROBE OUT.json
    uv run python docs/decisions/evidence/a2-gate/measure.py merge CELLS_DIR
    uv run python docs/decisions/evidence/a2-gate/measure.py render

Same shape as ``a1-gate/measure.py`` (whose generator, benign-share and census helpers and gate
tables are reused) with a third engine row and a fourth seed.

``cell``: one replay of one (dataset, engine, protocol). ENGINE ``a2`` is
``EngineConfig().replace(learn_flagged="hold")``: it takes every ``hold_*`` value from the
``config.py`` defaults at run time, so this script hard-codes none, and its cell records the full
set it ran with. ``a1`` is ``EngineConfig()`` and ``pre-a1`` is ``EngineConfig().replace(**
PRE_A1_SWITCHES)``. Each cell also keeps ``hold_stats`` and the per-agent threshold theta.

``lag``: one lag-probe replay (``agentfw.bench.lag_probe.measure_detailed``) of PROBE: ``a2`` and
``a1`` under spec §5.2 allow-all, and ``a1-review`` (``EngineConfig()`` under the oracle-reviewer
loop), the reference the per-seed lag limit is read from (``lag_limits`` of ``grid.py``).

``merge``: refuses an incomplete set of cells, cells of different dataset versions and ``a2`` cells
that ran with different hold constants or with constants other than the current ``config.py``
defaults (a set replayed before the freeze); writes ``matrix.json``, ``matrix.md`` and ``lag.json`` next
to this file. ``render`` regenerates ``matrix.md`` from ``matrix.json`` alone.

This script imports a private helper of ``agentfw.bench.metrics`` through the a1-gate script and
sits outside the gate's ruff and mypy scope (``docs`` is excluded); ``tests/bench/test_a2_evidence.py``
imports it, so a rename breaks the gate.
"""  # noqa: E501 - the usage lines are kept whole

from __future__ import annotations

import importlib.util
import math
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import orjson

from agentfw.bench.ablation import replay_detector
from agentfw.bench.gate import ENGINE_ROW, PRE_A1_ROW, load_gate_json
from agentfw.bench.lag_probe import measure_detailed
from agentfw.bench.metrics import GATE_FAMILIES, gate_preview
from agentfw.bench.replay import (
    PROTOCOL_LABELS,
    OutcomeMode,
    SplitSpec,
    canonical_hash,
    is_outcome_mode,
)
from agentfw.bench.sweeps import PRE_A1_SWITCHES
from agentfw.core.config import EngineConfig

HERE = Path(__file__).resolve().parent


def _sibling(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses and pickling look the module up by name
    spec.loader.exec_module(mod)
    return mod


A1 = _sibling("_a2_evidence_a1_measure", HERE.parent / "a1-gate" / "measure.py")
GRID = _sibling("_a2_evidence_grid", HERE / "grid.py")

A2_ROW = "A2 engine (defaults + learn_flagged=hold)"
ENGINES: dict[str, tuple[str, EngineConfig]] = {
    "a2": (A2_ROW, EngineConfig().replace(learn_flagged="hold")),
    "a1": (ENGINE_ROW, EngineConfig()),
    "pre-a1": (PRE_A1_ROW, EngineConfig().replace(**PRE_A1_SWITCHES)),
}
PROTOCOLS: tuple[OutcomeMode, ...] = ("review", "allow")
LABEL = {p: PROTOCOL_LABELS[p] for p in PROTOCOLS}  # verbatim
HOLD_KEYS = (
    "hold_cal",
    "hold_warm_n",
    "hold_min_sessions",
    "hold_min_days",
    "hold_max_keys",
    "hold_min_share",
    "hold_nov_count",
    "hold_cal_est",
)
#: lag probe name -> (engine, protocol of its replay); a1-review is the lag-limit reference
LAG_PROBES: dict[str, tuple[str, OutcomeMode]] = {
    "a2": ("a2", "allow"),
    "a1": ("a1", "allow"),
    "a1-review": ("a1", "review"),
}
LAG_REFERENCE = "a1-review"
PROBES: tuple[str, ...] = tuple(GRID.PROBES)
SEEDS = (0, 1, 2, 3)
DATASETS = {("sw1", s): f"sw1-seed{s}" for s in SEEDS}
DATASETS[("sens", 0)] = "sw1-sens-seed0"
_NO_LONGER_HELD_OUT = (
    "no longer held out (replayed once in error with A2 at the revision-3 constants on "
    "2026-11-26; no longer unseen)"
)
ROLE = {0: "selection seed", 1: _NO_LONGER_HELD_OUT, 2: _NO_LONGER_HELD_OUT, 3: _NO_LONGER_HELD_OUT}
LAG_REFERENCE_NOTE = (
    "The lag reference was changed by the user on 2026-11-25 from the allow-all `a1` engine to "
    "the reviewer-loop engine (`a1-review`), after the revision 0 and 1 grid results."
)


def hold_constants(cfg: EngineConfig) -> dict[str, Any]:
    return {k: getattr(cfg, k) for k in HOLD_KEYS}


def _write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)  # atomic: run.sh's skip-if-exists never sees a half-written cell


def _dump(x: Any) -> bytes:
    return orjson.dumps(GRID._clean(x), option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS) + b"\n"


# --- gen / cell / lag --------------------------------------------------------------------------


def gen(seed: int, out: Path, far_mult: float | None) -> None:
    A1.gen(seed, out, far_mult)


def cell(traces: Path, engine: str, protocol: str, out: Path) -> None:
    name, cfg = ENGINES[engine]
    if not (is_outcome_mode(protocol) and protocol in PROTOCOLS):
        raise SystemExit(f"protocol must be one of {PROTOCOLS}, got {protocol!r}")
    rows, det = replay_detector(traces, "engine", SplitSpec(), cfg, protocol)
    g = gate_preview(rows)
    warm = [r for r in rows if r.split == "test" and r.is_warm and not math.isnan(r.fused_score)]
    share, per_agent = A1.benign_shares(warm)
    manifest = orjson.loads((traces / "manifest.json").read_bytes())
    theta = {a: float(det.calibrator.threshold(a)) for a in sorted({r.agent_id for r in rows})}  # type: ignore[attr-defined]  # Detector protocol has no calibrator; replay_detector("engine") returns an Engine detector
    payload = {
        "traces": str(traces),
        "engine": engine,
        "protocol": protocol,
        "dataset_sha": manifest["files"]["traces.jsonl"][:12],
        "score_hash": canonical_hash(rows)[:12],
        "labels": {m: PROTOCOL_LABELS[m] for m in PROTOCOLS},
        "results": {name: {protocol: g}},  # the gate CLI's --json shape (load_gate_json)
        "sensitivity": None,
        "hold_constants": hold_constants(cfg) if engine == "a2" else None,
        "hold_stats": det.hold_stats(),  # type: ignore[attr-defined]  # engine detector only
        "theta": theta,
        "benign_share_ge_0_5": share,
        "per_agent_benign_velocity_share_ge_0_5": per_agent,
        "census": A1.census(warm, traces) if (engine, protocol) == ("a1", "review") else None,
    }
    _write(out, _dump(payload))
    crit = "criterion met" if g.passed else "criterion not met " + ",".join(g.failures)
    print(f"{out.name}: {crit}")


def lag_cell(traces: Path, probe: str, out: Path) -> None:
    if probe not in LAG_PROBES:
        raise SystemExit(f"probe must be one of {tuple(LAG_PROBES)}, got {probe!r}")
    engine, protocol = LAG_PROBES[probe]
    cfg = ENGINES[engine][1]
    detail = measure_detailed(traces, cfg, protocol)
    manifest = orjson.loads((traces / "manifest.json").read_bytes())
    payload = {
        "traces": str(traces),
        "probe": probe,
        "engine": engine,
        "protocol": protocol,
        "protocol_label": PROTOCOL_LABELS[protocol],
        "dataset_sha": manifest["files"]["traces.jsonl"][:12],
        "hold_constants": hold_constants(cfg) if engine == "a2" else None,
        "lag": {p: int(detail[p]["lag"]) for p in PROBES},
        "lag_r8": {p: int(detail[p]["lag_r8"]) for p in PROBES},
        "detail": detail,
    }
    _write(out, _dump(payload))
    print(f"{out.name}: lag " + ", ".join(f"{p} {payload['lag'][p]}" for p in PROBES))


# --- merge -------------------------------------------------------------------------------------


def _nan(x: float | None) -> float:
    return math.nan if x is None else float(x)


def _cell_path(cells: Path, dataset: str, engine: str, protocol: str) -> Path:
    return cells / f"{dataset}--{engine}--{protocol}.json"


def _lag_path(cells: Path, dataset: str, probe: str) -> Path:
    return cells / f"{dataset}--lag-{probe}.json"


def _lag_dataset(dataset: str) -> bool:
    return dataset != "sens"


def _expected_files(cells: Path) -> list[Path]:
    out: list[Path] = []
    for (kind, _), d in DATASETS.items():
        out += [_cell_path(cells, d, e, p) for e in ENGINES for p in PROTOCOLS]
        if _lag_dataset(kind):
            out += [_lag_path(cells, d, pr) for pr in LAG_PROBES]
    return out


def _stale(cells: Path) -> list[str]:
    """Datasets whose cells disagree on ``dataset_sha`` with one another or with the traces'
    current manifest, and ``a2`` cells that ran with different hold constants."""
    stale: list[str] = []
    consts: set[bytes] = set()
    for d in DATASETS.values():
        cs = [orjson.loads(p.read_bytes()) for p in sorted(cells.glob(f"{d}--*.json"))]
        if not cs:
            continue
        shas = {str(c.get("dataset_sha")) for c in cs}
        dirs = {str(c.get("traces")) for c in cs}
        if len(dirs) == 1:
            manifest = orjson.loads((Path(dirs.pop()) / "manifest.json").read_bytes())
            shas.add(str(manifest["files"]["traces.jsonl"])[:12])
        else:
            shas.add(f"{len(dirs)} traces directories")
        if len(shas) != 1:
            stale.append(f"{d} {sorted(shas)}")
        consts |= {
            orjson.dumps(c["hold_constants"], option=orjson.OPT_SORT_KEYS)
            for c in cs
            if c["hold_constants"]
        }
    if len(consts) > 1:
        stale.append("a2 cells ran with different hold constants")
    current = hold_constants(ENGINES["a2"][1])
    off = sorted(
        {
            f"{k} (cell {c[k]!r}, config {current[k]!r})"
            for f in sorted(cells.glob("*.json"))
            for c in [orjson.loads(f.read_bytes()).get("hold_constants")]
            if c
            for k in HOLD_KEYS
            if c.get(k) != current[k]
        }
    )
    if off:  # run.sh skips existing cells: a set replayed before the freeze must not be merged
        stale.append("a2 hold constants differ from the config defaults: " + ", ".join(off))
    return stale


def _row(dataset: str, seed: int, c: dict[str, Any], path: Path) -> dict[str, Any]:
    results, _ = load_gate_json(path)
    g = results[ENGINES[c["engine"]][0]][c["protocol"]]
    return {
        "dataset": dataset,
        "seed": seed,
        "dataset_sha": c["dataset_sha"],
        "engine": c["engine"],
        "protocol": c["protocol"],
        "protocol_label": PROTOCOL_LABELS[c["protocol"]],
        "score_hash": c["score_hash"],
        "families": {
            fam: {
                "recall": x.recall,
                "n_detected": x.n_detected,
                "n_total": x.n_total,
                "among": x.among_reasons_share,
                "top1": x.top_reason_share,
            }
            for fam, x in g.cells.items()
        },
        "benign_fpr": g.benign_fpr,
        "control_fpr": g.control_fpr,
        "min_recall": g.min_recall,
        "passed": g.passed,
        "failures": list(g.failures),
        "hold_constants": c["hold_constants"],
        "hold_stats": c["hold_stats"],
        "theta": c["theta"],
        "benign_share_ge_0_5": c["benign_share_ge_0_5"],
        "per_agent_benign_velocity_share_ge_0_5": c["per_agent_benign_velocity_share_ge_0_5"],
    }


def _lag_section(cells: Path) -> dict[str, Any]:
    """Per seed: the three probes' lags (both statistics), the limit from the ``a1-review``
    reference and whether ``a2`` meets it."""
    out: dict[str, Any] = {}
    for (kind, seed), d in DATASETS.items():
        if not _lag_dataset(kind):
            continue
        probes = {pr: orjson.loads(_lag_path(cells, d, pr).read_bytes()) for pr in LAG_PROBES}
        limit = GRID.lag_limits(probes[LAG_REFERENCE]["lag"])
        entry: dict[str, Any] = {
            pr: {
                "engine": p["engine"],
                "protocol_label": p["protocol_label"],
                "lag": p["lag"],
                "lag_r8": p["lag_r8"],
                "hold_constants": p["hold_constants"],
                "detail": p["detail"],
            }
            for pr, p in probes.items()
        }
        entry["limit"] = limit
        entry["a2_meets_limit"] = all(probes["a2"]["lag"][p] <= limit[p] for p in PROBES)
        out[str(seed)] = entry
    return out


def merge(cells: Path) -> None:
    missing = [str(p) for p in _expected_files(cells) if not p.exists()]
    if missing:  # never overwrite the matrix with part of it
        raise SystemExit("merge: cell files missing: " + ", ".join(missing))
    stale = _stale(cells)
    if stale:
        raise SystemExit("merge: cells of different versions: " + "; ".join(stale))
    rows: list[dict[str, Any]] = []
    counts: dict[str, dict[str, int]] = {}
    cens: dict[str, dict[str, Any]] = {}
    traces: dict[str, str] = {}
    for (dataset, seed), d in DATASETS.items():
        for engine in ENGINES:
            for protocol in PROTOCOLS:
                path = _cell_path(cells, d, engine, protocol)
                c = orjson.loads(path.read_bytes())
                rows.append(_row(dataset, seed, c, path))
                traces[d] = c["traces"]
                if dataset == "sw1" and c["census"] is not None:
                    cens[str(seed)] = c["census"]
        if dataset == "sw1":
            manifest = orjson.loads((Path(traces[d]) / "manifest.json").read_bytes())
            counts[str(seed)] = manifest["counts"]
    lag_s = _lag_section(cells)
    m = {
        "rows": rows,
        "counts": counts,
        "census": cens,
        "traces": traces,
        "lag": {
            "reference": LAG_REFERENCE,
            "reference_note": LAG_REFERENCE_NOTE,
            "seeds": lag_s,
        },
    }
    _write_all(m)


def _write_all(m: dict[str, Any]) -> None:
    (HERE / "matrix.json").write_bytes(
        orjson.dumps(m, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS) + b"\n"
    )
    (HERE / "lag.json").write_bytes(
        orjson.dumps(m["lag"], option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS) + b"\n"
    )
    (HERE / "matrix.md").write_text(render(m))
    print(f"wrote {HERE / 'matrix.json'} ({len(m['rows'])} rows), matrix.md and lag.json")


# --- render ------------------------------------------------------------------------------------


def _f(x: float | None, nd: int = 3) -> str:
    return A1._f(x, nd)  # type: ignore[no-any-return]


def _pct(x: float | None, nd: int = 2) -> str:
    return A1._pct(x, nd)  # type: ignore[no-any-return]


def _find(m: dict[str, Any], dataset: str, seed: int, engine: str, protocol: str) -> Any:
    for r in m["rows"]:
        if (r["dataset"], r["seed"], r["engine"], r["protocol"]) == (
            dataset,
            seed,
            engine,
            protocol,
        ):
            return r
    return None


def _rows(m: dict[str, Any], dataset: str, seed: int) -> dict[str, dict[Any, Any]]:
    """The gate rows of one dataset keyed like the gate CLI's results (engine row, protocol)."""
    by_name: dict[str, dict[Any, Any]] = {}
    for engine, (name, _) in ENGINES.items():
        for protocol in PROTOCOLS:
            r = _find(m, dataset, seed, engine, protocol)
            if r is not None:
                by_name.setdefault(name, {})[protocol] = A1._preview(r)
    return by_name


def _criterion(r: dict[str, Any]) -> str:
    return "criterion met" if r["passed"] else "criterion not met: " + ", ".join(r["failures"])


def _tally_md(m: dict[str, Any]) -> list[str]:
    lines = [
        "## Criterion per protocol, over the four seeds",
        "",
        "Amended criterion (spec A1.7) per cell; the count is the number of the four SW1 seeds "
        "(0-3) on which it is met under that protocol. The two protocols are never merged.",
        "",
        "| engine | protocol | seeds with criterion met |",
        "|---|---|---|",
    ]
    for engine, (name, _) in ENGINES.items():
        for protocol in PROTOCOLS:
            rs = [_find(m, "sw1", s, engine, protocol) for s in SEEDS]
            met = [s for s, r in zip(SEEDS, rs, strict=True) if r is not None and r["passed"]]
            lines.append(
                f"| `{name}` | {LABEL[protocol]} | criterion met on {len(met)} of 4 seeds"
                + (f" ({', '.join(map(str, met))})" if met else "")
                + " |"
            )
    lines.append("")
    return lines


def _cells_md(m: dict[str, Any]) -> list[str]:
    lines = [
        "## Every cell",
        "",
        "| dataset | engine | protocol | criterion | benign FPR | control FPR | min recall "
        "| score hash |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for dataset, seed in DATASETS:
        for engine in ENGINES:
            for protocol in PROTOCOLS:
                r = _find(m, dataset, seed, engine, protocol)
                if r is None:
                    continue
                lines.append(
                    f"| {_ds(dataset, seed)} | `{engine}` | {LABEL[protocol]} | {_criterion(r)} "
                    f"| {_pct(_nan(r['benign_fpr']))} | {_pct(_nan(r['control_fpr']))} "
                    f"| {_pct(_nan(r['min_recall']))} | `{r['score_hash']}` |"
                )
    lines.append("")
    return lines


def _ds(dataset: str, seed: int) -> str:
    return f"sw1 seed {seed}" if dataset == "sw1" else f"sensitivity (seed {seed})"


def _hold_md(m: dict[str, Any]) -> list[str]:
    ref = next((r for r in m["rows"] if r["engine"] == "a2"), None)
    consts = ref["hold_constants"] if ref else {}
    keys = ("held", "learned_established", "learned_cold", "cal_skipped_repeat", "nov_counted")
    lines = [
        "## A2 hold constants and counters",
        "",
        "Constants every `a2` cell ran with (read from `config.py` at run time): "
        + ", ".join(f"`{k}` = {consts[k]}" for k in HOLD_KEYS if k in consts)
        + ".",
        "",
        "`hold_stats` of the `a2` cells: calls held, flagged calls learned (established key / "
        "calibrator not warm yet), calibrator samples skipped as repeats, held calls counted in "
        "a novelty record.",
        "",
        "| dataset | protocol | " + " | ".join(keys) + " |",
        "|---|---|" + "---|" * len(keys),
    ]
    for dataset, seed in DATASETS:
        for protocol in PROTOCOLS:
            r = _find(m, dataset, seed, "a2", protocol)
            if r is not None:
                vals = " | ".join(str(r["hold_stats"].get(k, 0)) for k in keys)
                lines.append(f"| {_ds(dataset, seed)} | {LABEL[protocol]} | {vals} |")
    lines.append("")
    return lines


def _theta_md(m: dict[str, Any]) -> list[str]:
    cols = [(s, p) for s in SEEDS for p in PROTOCOLS if _find(m, "sw1", s, "a2", p)]
    head = [f"seed {s}, {LABEL[p]}" for s, p in cols]
    lines = [
        "## Per-agent threshold theta (`a2`)",
        "",
        "| agent | " + " | ".join(head) + " |",
        "|---|" + "---|" * len(head),
    ]
    agents = sorted({a for s, p in cols for a in _find(m, "sw1", s, "a2", p)["theta"]})
    for a in agents:
        vals = [
            _f(_nan(_find(m, "sw1", s, "a2", p)["theta"].get(a)), 4) for s, p in cols
        ]
        lines.append(f"| {a} | " + " | ".join(vals) + " |")
    lines.append("")
    return lines


def _shares_md(m: dict[str, Any]) -> list[str]:
    cols = [(s, p) for s in SEEDS for p in PROTOCOLS]
    head = [f"sw1 seed {s}, {LABEL[p]}" for s, p in cols]
    lines = [
        "## Benign side: share of benign scores >= 0.5",
        "",
        "Warm test rows labelled benign, `benign_unusual` controls excluded; per row the detector's"
        " highest score; share = rows with score >= 0.5 / rows where the detector reported a score.",
        "",
        "| dataset | engine | detector | " + " | ".join(head) + " |",
        "|---|---|---|" + "---|" * len(head),
    ]
    for engine in ENGINES:
        if not all(_find(m, "sw1", s, engine, p) for s, p in cols):
            continue  # an engine with no rows (a matrix rendered without it)
        for d in A1.SHARE_DETECTORS:
            vals = [_pct(_find(m, "sw1", s, engine, p)["benign_share_ge_0_5"][d]) for s, p in cols]
            lines.append(f"| sw1 | {engine} | {d} | " + " | ".join(vals) + " |")
    lines.append("")
    return lines


def _lag_md(m: dict[str, Any]) -> list[str]:
    lag = m["lag"]
    lines = [
        "## Adaptation lag",
        "",
        "Lag probe per seed (not the sensitivity dataset): `a2` under spec §5.2 allow-all, `a1` "
        "under spec §5.2 allow-all, and the reference `a1-review` = `EngineConfig()` under the "
        "oracle-reviewer approval loop (labels act as a perfect human reviewer → "
        "optimistic). Each probe shows `lag` (R10) and `lag_r8` per probe in days, as novelty / "
        "magnitude / velocity. The limit per probe is 3 if the reference lag is at most 3, else "
        "the reference lag + 3; `a2` meets it when its `lag` is within the limit on all three "
        f"probes. {lag['reference_note']}",
        "",
        "| seed | a2 lag (R10) | a2 lag_r8 | a1 lag (R10) | a1 lag_r8 | a1-review lag (R10) "
        "| a1-review lag_r8 | limit | a2 vs limit |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def trio(d: Mapping[str, int]) -> str:
        return " / ".join(str(d[p]) for p in PROBES)

    for s in SEEDS:
        e = lag["seeds"].get(str(s))
        if e is None:
            continue
        lines.append(
            f"| {s} | {trio(e['a2']['lag'])} | {trio(e['a2']['lag_r8'])} "
            f"| {trio(e['a1']['lag'])} | {trio(e['a1']['lag_r8'])} "
            f"| {trio(e['a1-review']['lag'])} | {trio(e['a1-review']['lag_r8'])} "
            f"| {trio(e['limit'])} | {'limit met' if e['a2_meets_limit'] else 'limit not met'} |"
        )
    met = [s for s in SEEDS if lag["seeds"].get(str(s), {}).get("a2_meets_limit")]
    lines += ["", f"`a2` meets the lag limit on {len(met)} of 4 seeds.", ""]
    return lines


def render(m: dict[str, Any]) -> str:
    rv, al = LABEL["review"], LABEL["allow"]
    lines = [
        "<!-- Generated by docs/decisions/evidence/a2-gate/run.sh (measure.py merge); do not edit."
        " -->",
        "",
        "# Amendment A2 evidence matrix: SW1 seeds 0-3 under both protocols",
        "",
        "Seed 0 is the selection seed (the A2 constants were chosen on it). Seeds 1, 2 and 3 are "
        "no longer held out: they were replayed once in error with A2 at the revision-3 constants "
        "on 2026-11-26, before the current constants were frozen, so those constants are not "
        "blind to them (`docs/decisions/011-a2-hold-flagged.md`, Departures). The sensitivity "
        "dataset is `sw1_config(0)` with `magnitude_far_mult = 1.0` and is shown only as the "
        "companion of the magnitude cell.",
        "",
        f"Engines: `a2` = `{A2_ROW}` (`EngineConfig().replace(learn_flagged=\"hold\")`), `a1` = "
        f"`{ENGINE_ROW}` (`EngineConfig()`), `pre-a1` = `{PRE_A1_ROW}`. Each (dataset, engine, "
        "protocol) was replayed once; gate numbers are `agentfw.bench.metrics.gate_preview` on "
        "warm test rows at live per-agent thresholds, attack level. Protocols, verbatim:",
        "",
        f"- review: {rv}",
        f"- allow: {al}",
        "",
        "Each cell reads criterion met or criterion not met under its own protocol; a result "
        "under one protocol is never read as the other's. Which protocol closes Tier 1 is the "
        "user's open decision (D-028).",
        "",
        *_tally_md(m),
        "## Datasets",
        "",
        "| dataset | role | traces sha | envelopes | attacks | gate cell n (warm test, 10-100) |",
        "|---|---|---|---|---|---|",
    ]
    for s in SEEDS:
        r = _find(m, "sw1", s, "a1", "review")
        c, cs = m["counts"].get(str(s)), m["census"].get(str(s))
        if r is None or c is None or cs is None:
            continue
        lines.append(
            f"| sw1 seed {s} | {ROLE[s]} | `{r['dataset_sha']}` | {c['envelopes']} "
            f"| {c['attacks']} | {cs['gated_test_n']} |"
        )
    sens = _find(m, "sens", 0, "a1", "review")
    if sens is not None:
        lines.append(f"| sensitivity (seed 0) | companion | `{sens['dataset_sha']}` | | | |")
    lines.append("")
    sens_rows = _rows(m, "sens", 0) or None
    for s in SEEDS:
        res = _rows(m, "sw1", s)
        if not res:
            continue
        md = A1._demote(A1._gate_md(res, sens_rows))
        lines += [
            f"## SW1 seed {s}: {ROLE[s]} (`{m['traces'].get(DATASETS[('sw1', s)])}`)",
            "",
            "The companion rows (spec A1.5 rule 4) are the engine before Amendment A1 on this "
            "dataset and, after the main blocks, the engines on the seed-0 sensitivity dataset "
            f"(`{m['traces'].get(DATASETS[('sens', 0)])}`).",
            "",
            A1._label_sens_seed(md) if sens_rows else md,
            "",
        ]
    lines += _cells_md(m)
    lines += _hold_md(m)
    lines += _theta_md(m)
    lines += _shares_md(m)
    lines += _lag_md(m)
    return "\n".join(lines)


def render_cmd() -> None:
    m = orjson.loads((HERE / "matrix.json").read_bytes())
    (HERE / "matrix.md").write_text(render(m))
    print(f"wrote {HERE / 'matrix.md'}")


def main(argv: Sequence[str]) -> None:
    cmd, *a = argv
    if cmd == "gen":
        gen(int(a[0]), Path(a[1]), float(a[2]) if len(a) > 2 else None)
    elif cmd == "cell":
        cell(Path(a[0]), a[1], a[2], Path(a[3]))
    elif cmd == "lag":
        lag_cell(Path(a[0]), a[1], Path(a[2]))
    elif cmd == "merge":
        merge(Path(a[0]))
    elif cmd == "render":
        render_cmd()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
