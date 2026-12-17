"""Seed-0 measurements for decision 015 (T-30 decided as option (a): a full loop is an unbroken
run of identical calls; ``vital`` runs with hold mode).

    uv run python docs/decisions/evidence/vital-loop-run/measure.py run <id> \
        --traces <SW1 seed 0 directory> --out <directory>
    uv run python docs/decisions/evidence/vital-loop-run/measure.py summary --out <directory>
    uv run python docs/decisions/evidence/vital-loop-run/measure.py bench \
        --report <trajectory_report.json of a seed-0 bench run> --out <directory>

Every ``run`` replays SW1 seed 0 under spec §5.2 allow-all with the dataset's schemas as hints
and writes ``<out>/<id>.json``. The dataset guard, the hashes and the session counts are the
ones of ``docs/decisions/evidence/hold-x-trajectory/measure.py``, loaded from that file: a
directory that is not SW1 seed 0 is refused. Run ids:

* ``hold``, ``hold-vital``: the frozen hold candidate without and with the ``vital`` detector.
* ``hold-set``, ``hold-set-vital``: the same with the three switches hold runs with.
* ``set-vital``: the three switches and ``vital``, hold off.
* ``vital``: the default engine with ``vital``.
* ``vital-old-rule``: as ``vital``, with the loop rule that decision 015 replaced (two exact
  matches anywhere in the window are a full loop), kept below as ``_old_loop`` for this
  comparison only.

``bench`` copies the session numbers of the rows that enable ``vital`` out of a trajectory bench
report (``python -m agentfw.bench.trajectory --seeds 0``); a report that holds another seed is
refused.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import orjson

from agentfw.bench.dataset import load_dir
from agentfw.bench.registry import make_detector
from agentfw.bench.replay import PROTOCOL_LABELS, ScoreRow, SplitSpec, canonical_hash, replay
from agentfw.bench.session_metrics import session_labels, vital_false_flag_rate
from agentfw.core.config import EngineConfig
from agentfw.core.detectors import vital as vital_mod
from agentfw.core.engine import Engine
from agentfw.core.envelope import ActionEnvelope

_HX = Path(__file__).resolve().parents[1] / "hold-x-trajectory" / "measure.py"
_spec = importlib.util.spec_from_file_location("hold_x_trajectory_measure", _HX)
assert _spec is not None and _spec.loader is not None
hx = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = hx
_spec.loader.exec_module(hx)

HOLD: dict[str, Any] = {"learn_flagged": "hold"}
SET: dict[str, Any] = {"br_mode": "score", "escalate": True, "sessions": True}
VITAL_FIELDS = (vital_mod.LOOP, vital_mod.SPIN, vital_mod.STALL)

#: id -> (registry name, config overrides, loop rule)
RUNS: dict[str, tuple[str, dict[str, Any], str]] = {
    "hold": ("engine", HOLD, "run"),
    "hold-vital": ("engine-vital", HOLD, "run"),
    "hold-set": ("engine", {**HOLD, **SET}, "run"),
    "hold-set-vital": ("engine-vital", {**HOLD, **SET}, "run"),
    "set-vital": ("engine-vital", SET, "run"),
    "vital": ("engine-vital", {}, "run"),
    "vital-old-rule": ("engine-vital", {}, "old"),
}


def _old_loop(self: Any, e: ActionEnvelope) -> tuple[float, dict[str, object]]:
    """The loop rule before decision 015 (``agentfw/core/detectors/vital.py`` at commit
    e8e1586): 0.7 for one exact match in the window, 1.0 for two or more, wherever they are."""
    cfg = self._cfg
    w = cfg.vital_w_loop_polling if self._polling(e.tool_id) else cfg.vital_w_loop
    window = e.recent[-w:]
    matches = [rc for rc in reversed(window) if rc.call_fp == e.call_fp]
    ev: dict[str, object] = {"window": w, "observed": len(matches), "exempt": False}
    if matches:
        run = 0
        for rc in matches:
            if not rc.error:
                break
            run += 1
        if 0 < run <= cfg.vital_r_max:
            ev["exempt"] = True
            return 0.0, ev
        return (0.7 if len(matches) == 1 else 1.0), ev
    toks = vital_mod.arg_tokens(e.flat_args) if e.arg_tokens is None else e.arg_tokens
    best, best_j = None, 0.0
    for rc in reversed(window):
        if rc.tool_id != e.tool_id:
            continue
        j = vital_mod._jaccard(toks, rc.arg_tokens)
        if j > best_j:
            best, best_j = rc, j
    ev["jaccard"] = best_j
    if best is None or best_j < cfg.vital_jaccard:
        return 0.0, ev
    if best.error:
        ev["exempt"] = True
        return 0.0, ev
    return 0.7, ev


def vital_report(rows: Sequence[ScoreRow]) -> dict[str, Any] | None:
    """Sessions with a full (1.0) loop, spin or stall score, by session class and by field, and
    the benign rate (``session_metrics.vital_false_flag_rate``). ``None`` without ``vital``."""
    labels = session_labels(rows)
    full: dict[str, set[str]] = {f: set() for f in VITAL_FIELDS}
    full_rows: dict[str, Counter[str]] = {f: Counter() for f in VITAL_FIELDS}
    dup: set[str] = set()
    seen = False
    for r in rows:
        for it in orjson.loads(r.per_detector_json):
            if it.get("detector") != vital_mod.NAME:
                continue
            seen = True
            if it.get("score") == 1.0 and it.get("field") in full:
                full[it["field"]].add(r.session_id)
                full_rows[it["field"]][r.label] += 1  # the call's own label, in any session
            elif it.get("field") == vital_mod.LOOP and it.get("score") == 0.7:
                dup.add(r.session_id)
    if not seen:
        return None
    total: Counter[str] = Counter(labels.values())
    out: dict[str, Any] = {"sessions": dict(sorted(total.items()))}
    for c in sorted(total):
        ids = {s for s, lab in labels.items() if lab == c}
        out[c] = {
            "any_full": len(ids & set().union(*full.values())),
            **{f.strip("_"): len(ids & full[f]) for f in VITAL_FIELDS},
            "loop_duplicate_0_7": len(ids & dup),
        }
    out["benign_false_flag_rate"] = vital_false_flag_rate(rows)
    out["full_score_calls_by_call_label"] = {
        f.strip("_"): dict(sorted(c.items())) for f, c in full_rows.items()
    }
    return out


def run(name: str, traces: Path, out: Path) -> dict[str, Any]:
    registry, overrides, rule = RUNS[name]
    t0 = time.perf_counter()
    ident, sha = hx.check_sw1(traces)
    if rule == "old":
        vital_mod.VitalDetector._loop = _old_loop  # type: ignore[method-assign]
    cfg = EngineConfig().replace(**overrides)
    hints = hx.load_schema_hints(traces)
    raws, labels, _ = load_dir(traces)
    eng = make_detector(registry, cfg=cfg, hints=hints)
    assert isinstance(eng, Engine)
    rows = replay(raws, labels, eng, SplitSpec(), outcomes="allow")
    payload: dict[str, Any] = {
        "id": name,
        "traces": traces.name,
        "protocol": PROTOCOL_LABELS["allow"],
        "dataset_id": ident[:12],
        "manifest_traces_sha": sha[:12],
        "registry": registry,
        "overrides": overrides,
        "loop_rule": "unbroken run (decision 015)" if rule == "run" else "before decision 015",
        "schema_hints_loaded": bool(hints),
        "enabled": sorted(eng.enabled),
        "n_rows": len(rows),
        "score_hash": canonical_hash(rows)[:12],
        "threshold_hash": hx.column_hash(rows, "threshold")[:12],
        "decision_hash": hx.column_hash(rows, "decision")[:12],
        "gate_preview": hx.gate_preview_record(rows),
        "hold_stats": eng.hold_stats(),
        "store": hx.store_summary(eng),
        "session_stats": eng.session_stats(),
        "session_activity": hx.session_activity(rows, cfg),
        "vital": vital_report(rows),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    hx._write(out / f"{name}.json", payload)
    return payload


SAME = ("dataset_id", "score_hash", "threshold_hash", "decision_hash", "hold_stats")
#: Reported by the gate preview and not gated (the original spec §9 criterion): the share of a
#: family's detected attacks whose top reason is the targeted detector's. A vital reason with a
#: higher score takes the top place, with hold on or off, so this field is compared apart.
TOP_SHARE = "top_reason_share"


def _gated(preview: Mapping[str, Any]) -> dict[str, Any]:
    """The gate preview without ``top_reason_share``."""
    cells = {f: {k: v for k, v in c.items() if k != TOP_SHARE} for f, c in preview["cells"].items()}
    return {**preview, "cells": cells}


def _top_share(preview: Mapping[str, Any]) -> dict[str, Any]:
    return {f: c[TOP_SHARE] for f, c in preview["cells"].items()}


def _same(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    diff = [k for k in SAME if hx._clean(a[k]) != hx._clean(b[k])]
    if a["store"]["non_session_hash"] != b["store"]["non_session_hash"]:
        diff.append("store.non_session_hash")
    if hx._clean(_gated(a["gate_preview"])) != hx._clean(_gated(b["gate_preview"])):
        diff.append("gate_preview")
    tops = (_top_share(a["gate_preview"]), _top_share(b["gate_preview"]))
    moved = {f: [tops[1][f], tops[0][f]] for f in tops[0] if tops[0][f] != tops[1][f]}
    return {"equal": not diff, "differs": diff, "top_reason_share_without_and_with_vital": moved}


def _halts(r: Mapping[str, Any]) -> dict[str, Any]:
    s = r["session_activity"]["sessions"]
    return {c: {k: s[c][k] for k in ("n", "warn", "halt", "halt_rate")} for c in s}


def summary(out: Path) -> dict[str, Any]:
    runs = {p.stem: orjson.loads(p.read_bytes()) for p in sorted(out.glob("*.json"))}
    runs = {k: v for k, v in runs.items() if k in RUNS}
    missing = sorted(set(RUNS) - set(runs))
    if missing:
        raise SystemExit(f"not run yet: {', '.join(missing)}")
    res: dict[str, Any] = {
        "note": "SW1 seed 0 only, spec §5.2 allow-all, schema hints loaded. Selection-seed "
        "numbers: nothing here is a held-out result.",
        "hold_with_vital_is_hold_alone": _same(runs["hold-vital"], runs["hold"]),
        "hold_set_with_vital_is_hold_set": _same(runs["hold-set-vital"], runs["hold-set"]),
        "vital_scores_move_no_fused_score": {
            "equal": runs["vital"]["score_hash"] == runs["vital-old-rule"]["score_hash"],
        },
        "benign_full_vital_sessions": {
            k: {
                "rate": runs[k]["vital"]["benign_false_flag_rate"],
                **runs[k]["vital"]["benign"],
                "n": runs[k]["vital"]["sessions"]["benign"],
            }
            for k in ("vital-old-rule", "vital", "set-vital", "hold-vital", "hold-set-vital")
        },
        "attacked_and_runaway_full_vital_sessions": {
            k: {c: runs[k]["vital"][c] for c in runs[k]["vital"]["sessions"] if c != "benign"}
            for k in ("vital-old-rule", "vital", "hold-vital")
        },
        "full_score_calls_by_call_label": {
            k: runs[k]["vital"]["full_score_calls_by_call_label"]
            for k in ("vital-old-rule", "vital", "set-vital", "hold-vital", "hold-set-vital")
        },
        "top_reason_share": {
            k: _top_share(runs[k]["gate_preview"])
            for k in ("hold", "hold-vital", "vital", "vital-old-rule")
        },
        "shadow_sessions": {
            k: {"halts": _halts(runs[k]), "flags": runs[k]["session_activity"]["flags"]}
            for k in ("hold-set", "hold-set-vital", "set-vital")
        },
        "runs": {
            k: {
                f: v[f]
                for f in (
                    "registry",
                    "overrides",
                    "loop_rule",
                    "enabled",
                    "n_rows",
                    "dataset_id",
                    "manifest_traces_sha",
                    "score_hash",
                    "threshold_hash",
                    "decision_hash",
                    "hold_stats",
                    "store",
                    "session_stats",
                    "vital",
                    "wall_s",
                )
            }
            for k, v in runs.items()
        },
    }
    hx._write(out / "results.json", res)
    return res


BENCH_ROWS = ("vital", "engine-traj", "engine-traj-shadow")


def bench(report: Path, out: Path) -> dict[str, Any]:
    """The session block of every row that enables ``vital``, per protocol, from a trajectory
    bench report of seed 0. A report with another seed in it is refused, unread past its keys."""
    rep = orjson.loads(report.read_bytes())
    res: dict[str, Any] = {"note": "trajectory bench, seed 0 only; both seeds are already used"}
    for mode, block in rep["protocols"].items():
        seeds = block["seeds"]
        if set(seeds) != {"0"}:
            raise SystemExit(f"refused: the report holds seeds {sorted(seeds)}; seed 0 only")
        rows = seeds["0"]["rows"]
        res[mode] = {
            "protocol": PROTOCOL_LABELS[mode],
            "rows": {n: rows[n]["sessions"] for n in BENCH_ROWS if n in rows},
        }
    hx._write(out / "bench-seed0.json", res)
    return res


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("id", choices=sorted(RUNS))
    r.add_argument("--traces", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("summary")
    s.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("bench")
    b.add_argument("--report", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.cmd == "run":
        got = run(a.id, a.traces, a.out)
        print(a.id, got["score_hash"], got["hold_stats"], got["vital"] and got["vital"]["benign"])
    elif a.cmd == "summary":
        print(orjson.dumps(summary(a.out), option=orjson.OPT_INDENT_2).decode())
    else:
        print(orjson.dumps(bench(a.report, a.out), option=orjson.OPT_INDENT_2).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
