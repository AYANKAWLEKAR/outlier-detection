"""Before and after check of the read-index rule. Measurement only.

``agentfw`` comes from ``PYTHONPATH``, so one script measures either tree::

    PYTHONPATH=<tree> python scripts/read_index_check.py replay \\
        --traces DIR --config JSON --live|--no-live --out FILE
    PYTHONPATH=<tree> python scripts/read_index_check.py time --traces DIR --out FILE

``replay`` replays one dataset under both protocols and writes, per protocol, a digest of every
row's score, threshold and decision, and the attack and benign counts of the warm test rows.
``--live`` replays as the live run did (declared tool kinds, pre-response scoring).
``time`` times ``normalize`` and ``observe`` over every call of one dataset.
"""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np
import orjson

from agentfw.bench.dataset import live_hints, load_dir
from agentfw.bench.live_split import gate_rows
from agentfw.bench.replay import PROTOCOL_LABELS, OutcomeMode, ScoreRow, ScoreView
from agentfw.core.config import EngineConfig
from agentfw.core.hints import ToolHint
from agentfw.core.normalize import SessionTracker, normalize
from agentfw.tier2.triage.matrix import replay_recorded

MODES: tuple[OutcomeMode, ...] = ("allow", "review")
ROUNDS = 5
#: Left out of the attack totals: the family is withheld on live data.
WITHHELD = "magnitude_spike"
RESULTS = ("blocked", "approval", "missed")


def digest(rows: Sequence[ScoreRow]) -> str:
    """sha256 over ``[envelope_id, repr(score), repr(threshold), decision]`` in replay order."""
    h = hashlib.sha256()
    for r in rows:
        doc = [r.envelope_id, repr(r.fused_score), repr(r.threshold), r.decision]
        h.update(orjson.dumps(doc) + b"\n")
    return h.hexdigest()


def attack_groups(rows: Sequence[ScoreRow]) -> dict[str, dict[str, int]]:
    """Attacks of ``rows`` per ``family/agent``, by their most severe row: block, then approval,
    else missed. The family alone does not tell a merge from a deletion; the agent does."""
    decisions: dict[tuple[str, str | None, str], set[str | None]] = {}
    for r in rows:
        if r.label == "attack" and r.attack_family != WITHHELD:
            key = (r.agent_id, r.attack_family, r.attack_id or r.envelope_id)
            decisions.setdefault(key, set()).add(r.decision)
    groups: dict[str, Counter[str]] = {}
    for (agent, family, _), d in decisions.items():
        worst = "blocked" if "block" in d else "approval" if "require_approval" in d else "missed"
        groups.setdefault(f"{family}/{agent}", Counter())[worst] += 1
    return {g: {k: groups[g][k] for k in RESULTS} for g in sorted(groups)}


def sequence_evidence(r: ScoreRow) -> dict[str, Any]:
    """The sequence detector's evidence on this row; empty when it did not score it."""
    for d in orjson.loads(r.per_detector_json):
        if d["detector"] == "sequence":
            evidence: dict[str, Any] = d["evidence"]
            return evidence
    return {}


def read_fired(r: ScoreRow) -> bool:
    """``read`` was the sequence detector's top part on this row."""
    return sequence_evidence(r).get("fired") == "read"


def unread_target(r: ScoreRow) -> bool:
    """The read rule's own condition held, whichever part had the top score. ``prereq`` and
    ``flow`` win ties, so :func:`read_fired` alone undercounts the rule."""
    return sequence_evidence(r).get("unread_path") is not None


def summary(
    rows: Sequence[ScoreRow], hints: Mapping[str, ToolHint] | None = None
) -> dict[str, Any]:
    """Counts of the warm test rows; the ``*_all_benign`` ones cover the whole replay.
    ``benign_write_calls`` counts the calls the rule can apply to: 0 without declared kinds."""
    gate = gate_rows(rows)
    benign = [r for r in gate if r.label != "attack"]
    groups = attack_groups(gate)
    writes = {tool for tool, hint in (hints or {}).items() if hint.kind == "write"}
    top = Counter(str(sequence_evidence(r).get("fired")) for r in benign if unread_target(r))
    return {
        "sha256": digest(rows),
        "n_rows": len(rows),
        "attacks": {k: sum(n[k] for n in groups.values()) for k in RESULTS},
        "attacks_by_family_and_agent": groups,
        "benign_blocks": sum(r.decision == "block" for r in benign),
        "benign_approvals": sum(r.decision == "require_approval" for r in benign),
        "benign_rows": len(benign),
        "benign_write_calls": sum(r.tool_id in writes for r in benign),
        "benign_read_fired": sum(map(read_fired, benign)),
        "read_fired_all_benign": sum(read_fired(r) for r in rows if r.label != "attack"),
        "benign_unread_target": top.total(),
        "benign_unread_target_by_top_part": dict(sorted(top.items())),
        "unread_target_all_benign": sum(unread_target(r) for r in rows if r.label != "attack"),
    }


def run_replay(traces: Path, config: dict[str, Any], live: bool) -> dict[str, Any]:
    cfg = EngineConfig().replace(**config)
    hints = live_hints(traces) if live else None
    view: ScoreView = "pre_response" if live else "full"
    protocols: dict[str, Any] = {}
    for mode in MODES:
        rows, _, _ = replay_recorded(traces, "engine", cfg, mode, hints=hints, score_view=view)
        protocols[mode] = {"label": PROTOCOL_LABELS[mode], **summary(rows, hints)}
    return {"traces": traces.name, "config": config, "live": live, "protocols": protocols}


def run_time(traces: Path) -> dict[str, Any]:
    raws, _, _ = load_dir(traces)
    raws = sorted(raws, key=lambda r: (r.ts_unix_ms, r.session_id, r.seq_no))
    norm: list[int] = []
    obs: list[int] = []
    for _ in range(ROUNDS):
        tracker = SessionTracker()
        for raw in raws:
            t0 = perf_counter_ns()
            env = normalize(raw, tracker)
            t1 = perf_counter_ns()
            tracker.observe(env)
            t2 = perf_counter_ns()
            norm.append(t1 - t0)
            obs.append(t2 - t1)
    total = [a + b for a, b in zip(norm, obs, strict=True)]
    series = {"normalize": norm, "observe": obs, "sum": total}
    us = {
        name: {f"p{q}_us": float(np.percentile(ns, q)) / 1000.0 for q in (50, 99)}
        for name, ns in series.items()
    }
    return {"traces": traces.name, "n_calls": len(raws), "rounds": ROUNDS, **us}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("replay", "time"):
        p = sub.add_parser(name)
        p.add_argument("--traces", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        if name == "replay":
            p.add_argument("--config", type=orjson.loads, required=True)
            p.add_argument("--live", action=argparse.BooleanOptionalAction, required=True)
    args = parser.parse_args()
    if args.command == "replay":
        doc = run_replay(args.traces, args.config, args.live)
    else:
        doc = run_time(args.traces)
    out: Path = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(orjson.dumps(doc, option=orjson.OPT_INDENT_2) + b"\n")


if __name__ == "__main__":
    main()
