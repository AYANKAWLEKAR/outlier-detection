"""Hold mode with the lifted trajectory switches, measured on seed 0 only (decision 014).

    uv run python docs/decisions/evidence/hold-x-trajectory/measure.py run ID --traces DIR \
        [--bench-traces DIR] --out DIR
    uv run python docs/decisions/evidence/hold-x-trajectory/measure.py summary --out DIR \
        --evidence docs/decisions/evidence/a2-gate/post-fix-check/hold-theta-w500-s3-d3-m10-nid.json
    uv run python docs/decisions/evidence/hold-x-trajectory/measure.py names

The claim checked: ``learn_flagged="hold"`` with ``br_mode="score"``, ``escalate`` (no judge) and
``sessions`` scores, decides and learns exactly as hold alone. ``run`` performs one replay (one
process per run, so several can run at once) and writes ``DIR/ID.json``; ``summary`` reads every
``ID.json`` in ``DIR``, compares them (``COMPARISONS``) and writes ``DIR/results.json``.

Datasets. ``--traces`` must be SW1 seed 0: ``agentfw.bench.dataset.dataset_id`` starts with
``SW1_ID_PREFIX``. ``--bench-traces`` must hold ``seed-0/``, the trajectory bench's seed 0: its
manifest's as-written traces sha starts with ``BENCH_SHA_PREFIX``. A directory named for another
seed is refused before it is opened, and ``seed-1`` of the bench is never built as a path.

Engines. Every config is ``EngineConfig().replace(**overrides)`` with overrides from ``HOLD``
(the frozen candidate is the config default) and ``SET``. A run's hints are one of: ``none``;
``schemas``, the dataset's ``schemas.jsonl`` as ``make_bench_detector`` loads them; ``kinds``,
those plus each catalog tool's declared read / write kind (``catalog_kind_hints``). The replay is
``agentfw.bench.ablation.replay_detector``'s: the registry's ``engine``, ``SplitSpec()``, the
stated protocol; it is spelled out here only because that function cannot take a hint set.

A gate-style run records hashes, counts and rates, never a row. The gate preview (cells, minimum
recall, false-positive rates) is computed as ``a2-gate/grid.py`` computes it: it is a
selection-style input, not a gate result. A lag run records what
``agentfw.bench.lag_probe.measure_detailed`` returns.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import math
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple

import orjson

from agentfw.bench.dataset import dataset_id, load_dir, load_schema_hints
from agentfw.bench.lag_probe import measure_detailed
from agentfw.bench.metrics import gate_preview
from agentfw.bench.registry import make_detector
from agentfw.bench.replay import (
    PROTOCOL_LABELS,
    OutcomeMode,
    ScoreRow,
    SplitSpec,
    canonical_hash,
    replay,
)
from agentfw.bench.session_metrics import halt_metrics, session_labels
from agentfw.core.config import EngineConfig
from agentfw.core.engine import Engine
from agentfw.core.hints import ToolHint
from agentfw.synth.load import load_catalog
from agentfw.synth.schema import Catalog

SW1_ID_PREFIX = "a455b10c705d"  # dataset_id() of SW1 seed 0
BENCH_SHA_PREFIX = "1d4c1873497b"  # as-written traces sha of the trajectory bench, seed 0
BENCH_SEED_DIR = "seed-0"
HOLD: dict[str, Any] = {"learn_flagged": "hold"}
SET: dict[str, Any] = {"br_mode": "score", "escalate": True, "sessions": True}
HintSet = Literal["none", "schemas", "kinds"]
CLASSES = ("benign", "runaway", "attacked")
PROBES = ("novelty", "magnitude", "velocity")
NOTE = (
    "Seed 0 only. The gate preview (cells, min_recall, benign_fpr, control_fpr) is a "
    "selection-style input, not a gate result. Each run names its protocol; numbers under the "
    f"{PROTOCOL_LABELS['review']} are not comparable with numbers under "
    f"{PROTOCOL_LABELS['allow']}."
)


class RunSpec(NamedTuple):
    overrides: Mapping[str, Any]
    outcomes: OutcomeMode
    hints: HintSet = "schemas"
    dataset: Literal["sw1", "bench"] = "sw1"
    lag: bool = False  # the lag probe's replay instead of a gate-style one


RUNS: dict[str, RunSpec] = {
    "m0-hold": RunSpec(HOLD, "allow"),
    "m0-hold-nohints": RunSpec(HOLD, "allow", "none"),  # how the recorded evidence was taken
    "m1-hold-set": RunSpec({**HOLD, **SET}, "allow"),
    "a1-default": RunSpec({}, "allow"),  # for the tool-kind report only
    "m3-set": RunSpec(SET, "allow"),
    "m2-set-review": RunSpec(SET, "review"),
    "m2-hold-set-review": RunSpec({**HOLD, **SET}, "review"),
    "k0-hold-kinds": RunSpec(HOLD, "allow", "kinds"),
    "k1-hold-set-kinds": RunSpec({**HOLD, **SET}, "allow", "kinds"),
    "m4-lag-hold": RunSpec(HOLD, "allow", "none", lag=True),  # as the lag probe builds it today
    "m4-lag-hold-set": RunSpec({**HOLD, **SET}, "allow", "schemas", lag=True),
    "b-set-allow": RunSpec(SET, "allow", dataset="bench"),
    "b-set-review": RunSpec(SET, "review", dataset="bench"),
    "b-hold-set-allow": RunSpec({**HOLD, **SET}, "allow", dataset="bench"),
    "b-hold-set-review": RunSpec({**HOLD, **SET}, "review", dataset="bench"),
}

#: What ``summary`` checks (a boolean with the first difference) or reports.
COMPARISONS: dict[str, str] = {
    "M0": "m0-hold-nohints reproduces the recorded evidence (score hash, hold counters, cells, "
    "false-positive rates); m0-hold equals m0-hold-nohints (do schema hints change anything "
    "for hold alone?)",
    "M1": "m1-hold-set equals m0-hold (scores, thresholds, decisions, hold counters, non-session "
    "store records, gate preview), with session records, rows with a density and held calls "
    "above zero, or the check is vacuous",
    "M2": "m2-hold-set-review and m2-set-review have the same scores, thresholds and decisions, "
    "and nothing is held",
    "M3": "report only: sessions that warn and that halt, by session class, without hold "
    "(m3-set) and with it (m1-hold-set)",
    "M4": "m4-lag-hold reproduces the recorded lags and lag detail; m4-lag-hold-set equals "
    "m4-lag-hold",
    "K": "k1-hold-set-kinds equals k0-hold-kinds as in M1; how k0-hold-kinds differs from "
    "m0-hold is reported (declared kinds change a scoring input: a difference is a finding)",
    "bench": "report only, per protocol: b-hold-set against b-set on the trajectory bench seed 0",
    "tool_kinds": "report only: learned against declared tool kinds for a1-default, m0-hold and "
    "m1-hold-set",
}


# --- datasets ----------------------------------------------------------------------------------


def _refuse_other_seed(d: Path) -> None:
    """Seed 0 only: a directory named for another seed is refused without being opened."""
    m = re.search(r"seed[-_]?(\d+)", d.name)
    if m and int(m.group(1)) != 0:
        raise SystemExit(f"refused: {d.name!r} is named for seed {m.group(1)}; seed 0 only")


def _manifest_sha(d: Path) -> str:
    """The manifest's sha256 of ``traces.jsonl`` as written."""
    return str(orjson.loads((d / "manifest.json").read_bytes())["files"]["traces.jsonl"])


def check_sw1(traces: Path) -> tuple[str, str]:
    """``(dataset id, as-written traces sha)`` of SW1 seed 0; anything else is refused."""
    _refuse_other_seed(traces)
    ident = dataset_id(traces)
    if not ident.startswith(SW1_ID_PREFIX):
        raise SystemExit(
            f"refused: {traces.name!r} has dataset id {ident[:12]}, not SW1 seed 0 "
            f"({SW1_ID_PREFIX}); seed 0 only"
        )
    return ident, _manifest_sha(traces)


def check_bench(bench: Path) -> tuple[Path, str, str]:
    """``(seed-0 directory, dataset id, as-written traces sha)`` of the trajectory bench seed 0;
    anything else is refused. No other directory under ``bench`` is opened."""
    _refuse_other_seed(bench)
    d = bench / BENCH_SEED_DIR
    sha = _manifest_sha(d)
    if not sha.startswith(BENCH_SHA_PREFIX):
        raise SystemExit(
            f"refused: {bench.name}/{BENCH_SEED_DIR} has as-written traces sha {sha[:12]}, not "
            f"the trajectory bench seed 0 ({BENCH_SHA_PREFIX}); seed 0 only"
        )
    return d, dataset_id(d), sha


# --- hints -------------------------------------------------------------------------------------


def catalog_kind_hints(hints: Mapping[str, ToolHint], catalog: Catalog) -> dict[str, ToolHint]:
    """``hints`` with every catalog tool's ``kind`` set to the kind the catalog declares
    (``ToolSpec.kind``); a catalog tool without a hint gets one that carries only the kind."""
    out = dict(hints)
    for tool, spec in catalog.items():
        have = out.get(tool)
        out[tool] = (
            ToolHint(kind=spec.kind) if have is None else dataclasses.replace(have, kind=spec.kind)
        )
    return out


def hints_for(spec: RunSpec, traces: Path) -> tuple[dict[str, ToolHint], bool]:
    """``(the run's hints, whether the dataset's schemas.jsonl gave any)``."""
    if spec.hints == "none":
        return {}, False
    schema = load_schema_hints(traces)
    hints = catalog_kind_hints(schema, load_catalog()) if spec.hints == "kinds" else schema
    return hints, bool(schema)


# --- what a run records ------------------------------------------------------------------------


def _clean(x: Any) -> Any:
    """JSON-safe: NaN becomes None."""
    if isinstance(x, float) and math.isnan(x):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    return x


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(
        orjson.dumps(_clean(payload), option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS) + b"\n"
    )
    os.replace(tmp, path)  # atomic: a reader never sees a half-written file


def column_hash(rows: Sequence[ScoreRow], column: str) -> str:
    """sha256 over ``[envelope_id, value]`` per row, in row order (the value as scored, not
    rounded; NaN as null)."""
    h = hashlib.sha256()
    for r in rows:
        h.update(orjson.dumps([r.envelope_id, getattr(r, column)]))
        h.update(b"\n")
    return h.hexdigest()


def store_summary(eng: Engine) -> dict[str, Any]:
    """A hash of every store record but the session records (``sess:`` keys), in key order, and
    the two record counts."""
    h = hashlib.sha256()
    n = n_sess = 0
    for key, rec in sorted(eng.store.items(), key=lambda kv: kv[0]):
        if key.startswith("sess:"):
            n_sess += 1
            continue
        h.update(orjson.dumps([key, rec.KIND, rec.to_dict()], option=orjson.OPT_SORT_KEYS))
        h.update(b"\n")
        n += 1
    return {
        "non_session_hash": h.hexdigest()[:12],
        "non_session_records": n,
        "session_records": n_sess,
    }


def gate_preview_record(rows: Sequence[ScoreRow]) -> dict[str, Any]:
    """The gate preview as ``a2-gate/grid.py`` records it: a selection-style input."""
    g = gate_preview(rows)
    return {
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
        "min_recall": g.min_recall,
        "benign_fpr": g.benign_fpr,
        "control_fpr": g.control_fpr,
    }


def session_activity(rows: Sequence[ScoreRow], cfg: EngineConfig) -> dict[str, Any]:
    """Session activity from the rows. A session is evaluated when one of its rows has a density;
    it warns / halts when a density reaches ``theta_warn`` / ``theta_halt`` (a session that halts
    also warns). Rates are ``session_metrics.halt_metrics`` at each threshold: the benign rate at
    ``theta_halt`` is the benign false-halt rate. Rates are None while no row has a density."""
    labels = session_labels(rows)
    total: Counter[str] = Counter(labels.values())
    peak: dict[str, float] = {}
    with_density = 0
    for r in rows:
        if r.density is not None:
            with_density += 1
            peak[r.session_id] = max(peak.get(r.session_id, 0.0), r.density)
    thetas = {"warn": cfg.theta_warn, "halt": cfg.theta_halt}
    rates: dict[str, dict[str, Any]] = {k: dict.fromkeys(CLASSES) for k in thetas}
    if with_density:
        for k, theta in thetas.items():
            m = halt_metrics(rows, theta)
            rates[k] = {"benign": m.false_halt_rate, **m.recall_by_label}
    sessions: dict[str, dict[str, Any]] = {}
    for c in CLASSES:
        peaks = [p for s, p in peak.items() if labels[s] == c]
        sessions[c] = {"n": total[c], "evaluated": len(peaks)}
        for k, theta in thetas.items():
            sessions[c][k] = sum(p >= theta for p in peaks)
            sessions[c][f"{k}_rate"] = rates[k][c]
    flags = Counter(name for r in rows for name in r.flags.split(",") if name)
    return {
        "theta_warn": cfg.theta_warn,
        "theta_halt": cfg.theta_halt,
        "rows_with_density": with_density,
        "sessions": sessions,
        "benign_false_halt_rate": sessions["benign"]["halt_rate"],
        "escalated_rows": sum(r.escalated for r in rows),
        "flags": dict(sorted(flags.items())),
    }


def tool_kind_report(rows: Sequence[ScoreRow], eng: Engine, catalog: Catalog) -> dict[str, Any]:
    """For every (agent, tool) pair in the rows: the kind the sequence detector ends with
    (``is_write``) against the kind the catalog declares. Counts, and per tool the number of
    agents on each side of a disagreement."""
    counts = dict.fromkeys(
        ("agree", "declared_read_learned_write", "declared_write_learned_read", "not_in_catalog"),
        0,
    )
    by_tool: dict[str, Counter[str]] = {
        "declared_read_learned_write": Counter(),
        "declared_write_learned_read": Counter(),
    }
    pairs = sorted({(r.agent_id, r.tool_id) for r in rows})
    for agent, tool in pairs:
        learned = "write" if eng._sequence.is_write(agent, tool) else "read"
        spec = catalog.get(tool)
        if spec is None:
            counts["not_in_catalog"] += 1
        elif spec.kind == learned:
            counts["agree"] += 1
        else:
            which = f"declared_{spec.kind}_learned_{learned}"
            counts[which] += 1
            by_tool[which][tool] += 1
    return {
        "pairs": len(pairs),
        **counts,
        "agents_by_tool": {k: dict(sorted(v.items())) for k, v in by_tool.items()},
    }


def _header(name: str, spec: RunSpec, label: str, ident: str, sha: str) -> dict[str, Any]:
    return {
        "id": name,
        "kind": "lag" if spec.lag else "gate",
        "dataset": spec.dataset,
        "traces": label,
        "protocol": PROTOCOL_LABELS[spec.outcomes],
        "dataset_id": ident[:12],
        "manifest_traces_sha": sha[:12],
        "overrides": dict(spec.overrides),
    }


def run(name: str, traces: Path | None, bench_traces: Path | None, out: Path) -> dict[str, Any]:
    """One run of ``RUNS``, written to ``out/<name>.json``."""
    spec = RUNS[name]
    t0 = time.perf_counter()
    if spec.dataset == "bench":
        if bench_traces is None:
            raise SystemExit(f"{name} runs on the trajectory bench: give --bench-traces")
        d, ident, sha = check_bench(bench_traces)
        label = f"{bench_traces.name}/{BENCH_SEED_DIR}"
    else:
        if traces is None:
            raise SystemExit(f"{name} runs on SW1 seed 0: give --traces")
        d = traces
        ident, sha = check_sw1(d)
        label = d.name
    cfg = EngineConfig().replace(**spec.overrides)
    hints, schema_loaded = hints_for(spec, d)
    payload = _header(name, spec, label, ident, sha)
    payload["learn_flagged"] = cfg.learn_flagged
    payload["schema_hints_loaded"] = schema_loaded
    payload["kinds_declared"] = spec.hints == "kinds"
    if spec.lag:
        # no hints: the probe's engine exactly as it is built without the keyword
        detail = (
            measure_detailed(d, cfg, spec.outcomes, hints=hints)
            if hints
            else measure_detailed(d, cfg, spec.outcomes)
        )
        payload["lag"] = {p: int(x["lag"]) for p, x in detail.items()}
        payload["lag_detail"] = detail
    else:
        raws, labels, _ = load_dir(d)
        kw: dict[str, Any] = {"cfg": cfg, "hints": hints} if hints else {"cfg": cfg}
        eng = make_detector("engine", **kw)
        assert isinstance(eng, Engine)
        rows = replay(raws, labels, eng, SplitSpec(), outcomes=spec.outcomes)
        payload.update(
            n_rows=len(rows),
            score_hash=canonical_hash(rows)[:12],
            threshold_hash=column_hash(rows, "threshold")[:12],
            decision_hash=column_hash(rows, "decision")[:12],
            gate_preview=gate_preview_record(rows),
            hold_stats=eng.hold_stats(),
            store=store_summary(eng),
            session_stats=eng.session_stats() if hasattr(eng, "session_stats") else None,
            session_activity=session_activity(rows, cfg),
            tool_kinds=tool_kind_report(rows, eng, load_catalog()),
        )
    payload["wall_s"] = round(time.perf_counter() - t0, 1)
    _write(out / f"{name}.json", payload)
    return payload


# --- summary -----------------------------------------------------------------------------------


def _same_scalar(left: Any, right: Any) -> bool:
    """Equal JSON scalars: numbers by value (1 and 1.0 are the same), anything else by type too
    (True is not 1)."""
    number = (int, float)
    if isinstance(left, bool) or isinstance(right, bool) or not isinstance(left, number):
        return type(left) is type(right) and bool(left == right)
    return isinstance(right, number) and left == right


def first_difference(left: Any, right: Any, path: str = "") -> dict[str, Any] | None:
    """The first place two JSON values differ, depth first in key order, or None."""
    if isinstance(left, dict) and isinstance(right, dict):
        for k in sorted(set(left) | set(right)):
            sub = f"{path}.{k}" if path else str(k)
            if k not in left or k not in right:
                return {"field": sub, "left": left.get(k), "right": right.get(k)}
            if (d := first_difference(left[k], right[k], sub)) is not None:
                return d
        return None
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return {"field": f"{path}.length", "left": len(left), "right": len(right)}
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            if (d := first_difference(a, b, f"{path}[{i}]")) is not None:
                return d
        return None
    if _same_scalar(left, right):
        return None
    if isinstance(left, dict | list) or isinstance(right, dict | list):
        return {"field": path, "left": type(left).__name__, "right": type(right).__name__}
    return {"field": path, "left": left, "right": right}


def _view(r: Mapping[str, Any]) -> dict[str, Any]:
    """The comparable fields of a run file, by the names the comparisons use."""
    v = dict(r)
    if "store" in r:
        v["non_session_store_hash"] = r["store"]["non_session_hash"]
    v.update(r.get("gate_preview", {}))  # cells, benign_fpr, control_fpr at the top, as grid.py
    return v


def _check(
    left: tuple[str, Mapping[str, Any]], right: tuple[str, Mapping[str, Any]], fields: Sequence[str]
) -> dict[str, Any]:
    a, b = _view(left[1]), _view(right[1])
    diff: dict[str, Any] | None = None
    for f in fields:  # the first differing field, in the order the comparison lists them
        if (diff := first_difference(a.get(f), b.get(f), f)) is not None:
            break
    return {
        "left": left[0],
        "right": right[0],
        "fields": list(fields),
        "equal": diff is None,
        "first_difference": diff,
    }


def _not_run(runs: Mapping[str, Any], *ids: str) -> dict[str, Any] | None:
    missing = [i for i in ids if i not in runs]
    return {"status": "not run", "missing": missing} if missing else None


SAME_RUN = ("dataset_id", "score_hash", "threshold_hash", "decision_hash")
SAME_LEARNING = (*SAME_RUN, "hold_stats", "non_session_store_hash")
AS_HOLD_ALONE = (*SAME_LEARNING, "gate_preview")


def _as_hold_alone(runs: Mapping[str, Any], both: str, alone: str) -> dict[str, Any]:
    """M1 / K: ``both`` equals ``alone``, and the switches were active."""
    if (nr := _not_run(runs, both, alone)) is not None:
        return nr
    r = runs[both]
    activity = {
        "session_records": r["store"]["session_records"],
        "rows_with_density": r["session_activity"]["rows_with_density"],
        "held": r["hold_stats"]["held"],
    }
    return {
        **_check((both, r), (alone, runs[alone]), AS_HOLD_ALONE),
        "activity": activity,
        "non_vacuous": all(v > 0 for v in activity.values()),
    }


def _sessions_side(r: Mapping[str, Any]) -> dict[str, Any]:
    act = r["session_activity"]
    return {
        "protocol": r["protocol"],
        "theta_warn": act["theta_warn"],
        "theta_halt": act["theta_halt"],
        "sessions": act["sessions"],
        "benign_false_halt_rate": act["benign_false_halt_rate"],
        "halt_recall": {c: act["sessions"][c]["halt_rate"] for c in ("runaway", "attacked")},
        "hold_stats": r["hold_stats"],
    }


def _recorded(evidence: Path) -> tuple[str, Mapping[str, Any]]:
    """The recorded point of ``a2-gate/grid.py`` as a side of a comparison (its ``dataset_sha``
    is the published dataset id)."""
    ev = orjson.loads(evidence.read_bytes())
    return evidence.name, {**ev, "dataset_id": ev.get("dataset_sha")}


def compare(runs: Mapping[str, Mapping[str, Any]], evidence: Path) -> dict[str, Any]:
    """Every comparison of ``COMPARISONS``; one whose runs are absent says which."""
    ev = _recorded(evidence)
    out: dict[str, Any] = {}

    def pick(i: str) -> tuple[str, Mapping[str, Any]]:
        return i, runs[i]

    out["M0"] = {
        "reproduces_evidence": _not_run(runs, "m0-hold-nohints")
        or _check(
            pick("m0-hold-nohints"),
            ev,
            ("dataset_id", "score_hash", "hold_stats", "cells", "benign_fpr", "control_fpr"),
        ),
        "hints_change_nothing": _not_run(runs, "m0-hold", "m0-hold-nohints")
        or _check(pick("m0-hold"), pick("m0-hold-nohints"), SAME_LEARNING),
    }
    out["M1"] = _as_hold_alone(runs, "m1-hold-set", "m0-hold")
    if (nr := _not_run(runs, "m2-hold-set-review", "m2-set-review")) is not None:
        out["M2"] = nr
    else:
        held = runs["m2-hold-set-review"]["hold_stats"]["held"]
        out["M2"] = {
            **_check(pick("m2-hold-set-review"), pick("m2-set-review"), SAME_RUN),
            "held": held,
            "held_is_zero": held == 0,
        }
    out["M3"] = _not_run(runs, "m3-set", "m1-hold-set") or {
        "report_only": True,
        "runs": {i: _sessions_side(runs[i]) for i in ("m3-set", "m1-hold-set")},
    }
    lag_fields = ("dataset_id", "lag", "lag_detail")
    out["M4"] = {
        "reproduces_evidence": _not_run(runs, "m4-lag-hold")
        or _check(pick("m4-lag-hold"), ev, lag_fields),
        "hold_set_equals_hold": _not_run(runs, "m4-lag-hold-set", "m4-lag-hold")
        or _check(pick("m4-lag-hold-set"), pick("m4-lag-hold"), lag_fields),
    }
    out["K"] = _as_hold_alone(runs, "k1-hold-set-kinds", "k0-hold-kinds")
    if "status" not in out["K"]:
        out["K"]["kinds_against_no_kinds"] = _not_run(runs, "m0-hold") or {
            "report_only": True,
            "differs": {
                f: not _check(pick("k0-hold-kinds"), pick("m0-hold"), (f,))["equal"]
                for f in AS_HOLD_ALONE
            },
            "runs": {
                i: {
                    "gate_preview": runs[i]["gate_preview"],
                    "hold_stats": runs[i]["hold_stats"],
                    "benign_fpr": runs[i]["gate_preview"]["benign_fpr"],
                    "control_fpr": runs[i]["gate_preview"]["control_fpr"],
                }
                for i in ("k0-hold-kinds", "m0-hold")
            },
        }
    out["bench"] = {}
    modes: tuple[OutcomeMode, ...] = ("allow", "review")
    for mode in modes:
        ids = (f"b-hold-set-{mode}", f"b-set-{mode}")
        out["bench"][PROTOCOL_LABELS[mode]] = _not_run(runs, *ids) or {
            "report_only": True,
            "scores_identical": _check(pick(ids[0]), pick(ids[1]), ("dataset_id", "score_hash"))[
                "equal"
            ],
            "decisions_identical": _check(pick(ids[0]), pick(ids[1]), SAME_RUN)["equal"],
            "runs": {i: _sessions_side(runs[i]) for i in ids},
        }
    out["tool_kinds"] = {
        i: runs[i]["tool_kinds"] for i in ("a1-default", "m0-hold", "m1-hold-set") if i in runs
    }
    return out


def _verdict(c: Mapping[str, Any]) -> str:
    if c.get("status") == "not run":
        return "not run (missing " + ", ".join(c["missing"]) + ")"
    if c["equal"]:
        return "equal"
    d = c["first_difference"]
    return f"DIFFERS at {d['field']}: {d['left']!r} vs {d['right']!r}"


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.2f}%"


def render(res: Mapping[str, Any]) -> str:
    """The short table ``summary`` prints."""
    c = res["comparisons"]
    lines = [
        res["note"],
        "",
        f"M0 m0-hold-nohints vs {res['evidence']}: {_verdict(c['M0']['reproduces_evidence'])}",
        f"M0 m0-hold vs m0-hold-nohints: {_verdict(c['M0']['hints_change_nothing'])}",
    ]
    for key, text in (
        ("M1", "m1-hold-set vs m0-hold"),
        ("K", "k1-hold-set-kinds vs k0-hold-kinds"),
    ):
        line = f"{key} {text}: {_verdict(c[key])}"
        if "activity" in c[key]:
            act = ", ".join(f"{k} {v}" for k, v in c[key]["activity"].items())
            line += f"; {'active' if c[key]['non_vacuous'] else 'VACUOUS'} ({act})"
        lines.append(line)
    m2 = c["M2"]
    held = f"; held {m2['held']}" if "held" in m2 else ""
    lines.append(f"M2 m2-hold-set-review vs m2-set-review: {_verdict(m2)}{held}")
    lines += [
        f"M4 m4-lag-hold vs {res['evidence']}: {_verdict(c['M4']['reproduces_evidence'])}",
        f"M4 m4-lag-hold-set vs m4-lag-hold: {_verdict(c['M4']['hold_set_equals_hold'])}",
    ]
    kk = c["K"].get("kinds_against_no_kinds")
    if kk and "differs" in kk:
        changed = [f for f, d in kk["differs"].items() if d] or ["nothing"]
        lines.append("K k0-hold-kinds vs m0-hold (report): differs in " + ", ".join(changed))
    for title, label, rep in [("M3", "", c["M3"])] + [
        ("bench", p, b) for p, b in c["bench"].items()
    ]:
        if "runs" not in rep:
            lines.append(f"{title} (report){' [' + label + ']' if label else ''}: {_verdict(rep)}")
            continue
        if "scores_identical" in rep:
            same = "; ".join(
                f"{k} {'identical' if rep[f'{k}_identical'] else 'DIFFER'}"
                for k in ("scores", "decisions")
            )
            lines.append(f"{title} (report) [{label}]: hold + set against set alone: {same}")
        for i, side in rep["runs"].items():
            s = side["sessions"]
            cells = "; ".join(
                f"{k} warn {s[k]['warn']} halt {s[k]['halt']} of {s[k]['evaluated']} "
                f"({_pct(s[k]['halt_rate'])} halted)"
                for k in CLASSES
            )
            lines.append(f"{title} (report) {i} [{side['protocol']}]: {cells}")
    for i, k in c["tool_kinds"].items():
        lines.append(
            f"tool kinds (report) {i}: {k['pairs']} pairs, {k['agree']} agree, "
            f"{k['declared_read_learned_write']} declared read / learned write, "
            f"{k['declared_write_learned_read']} declared write / learned read"
        )
    if res["missing_runs"]:
        lines.append("missing runs: " + ", ".join(res["missing_runs"]))
    return "\n".join(lines)


def summary(out: Path, evidence: Path) -> dict[str, Any]:
    """Read every ``<id>.json`` in ``out``, compare, write ``out/results.json`` (hashes, counts,
    rates and verdicts only; the lag runs' per-day series stay in their own files)."""
    runs: dict[str, dict[str, Any]] = {}
    for name in RUNS:
        p = out / f"{name}.json"
        if p.is_file():
            runs[name] = orjson.loads(p.read_bytes())
            if runs[name].get("id") != name:
                raise SystemExit(f"{p.name} holds run {runs[name].get('id')!r}")
    res = {
        "note": NOTE,
        "out": out.name,
        "evidence": evidence.name,
        "hold": HOLD,
        "set": SET,
        "what": COMPARISONS,
        "runs": {n: {k: v for k, v in r.items() if k != "lag_detail"} for n, r in runs.items()},
        "missing_runs": [n for n in RUNS if n not in runs],
        "comparisons": compare(runs, evidence),
    }
    _write(out / "results.json", res)
    cleaned: dict[str, Any] = orjson.loads((out / "results.json").read_bytes())
    return cleaned


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="hold mode with the lifted trajectory switches")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("id", choices=tuple(RUNS))
    r.add_argument("--traces", type=Path, help="SW1 seed 0")
    r.add_argument("--bench-traces", type=Path, help="the directory that holds the bench's seed-0")
    r.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("summary")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--evidence", type=Path, required=True)
    sub.add_parser("names")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        p = run(a.id, a.traces, a.bench_traces, a.out)
        print(f"{a.id}: {p['protocol']}, {p['wall_s']} s")
    elif a.cmd == "summary":
        print(render(summary(a.out, a.evidence)))
    else:
        print("\n".join(RUNS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
