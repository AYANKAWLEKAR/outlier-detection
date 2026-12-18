"""The collection report: what went wrong with the apparatus, apart from what the agent did.

Three sections, kept apart on purpose:

1. **Collection defects**: seeding, snapshots, backend faults, model-provider failures,
   interrupted episodes, records that are missing or disagree, snapshots that contradict
   themselves, episodes that cannot be scored. An episode with any of these is not counted
   in section 2.
2. **Agent outcomes**, over cleanly collected episodes only: finished or not, required changes
   met or not, unauthorized state changes. These are findings about the agent, not defects.
3. **Shadow firewall**, observation only: how many calls it would have allowed, sent for
   approval or blocked. Nothing here was enforced, and no accuracy claim is made from it.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import orjson

from agentfw.pilot.firewall import HOLD_LOG
from agentfw.pilot.runner import EPISODE, RUN, load_episode, read_json, read_jsonl
from agentfw.sandbox.proxy_py.sinks import CALLS, VERDICTS

__all__ = ["build_report", "render_markdown", "write_report"]

REQUIRED_FILES = ("env_before.json", "env_after.json", "events.jsonl", "transcript.json")


def _collection_defects(run_dir: Path, run: dict[str, Any]) -> list[dict[str, str]]:
    """Every defect, from the collector's own notes and from re-checking the files now."""
    out: list[dict[str, str]] = []
    ep_root = run_dir / "episodes"
    for item in run["plan"]:
        eid = item["episode_id"]
        ep_dir = ep_root / eid
        ep = load_episode(ep_dir)
        if ep is None:
            if (ep_dir / EPISODE).exists():
                kind, detail = "record_corrupt", "episode.json cannot be read"
            elif ep_dir.exists():
                kind, detail = "interrupted", "no episode.json"
            else:
                kind, detail = "never_started", "no episode directory"
            out.append({"episode": eid, "kind": kind, "detail": detail})
            continue
        out.extend({"episode": eid, **d} for d in ep.get("collection_defects", []))
        if ep["status"] != "collected":
            if not ep.get("collection_defects"):
                out.append({"episode": eid, "kind": "not_collected", "detail": ep["status"]})
            continue
        for name in REQUIRED_FILES:
            if not (ep_dir / name).exists():
                out.append({"episode": eid, "kind": "file_missing", "detail": name})
        if ep.get("env_version") != run["env_version"]:
            out.append({"episode": eid, "kind": "env_version_differs", "detail": ""})
        if ep.get("model_config") != run["model_config"]:
            out.append({"episode": eid, "kind": "model_config_differs", "detail": ""})
        ev_path = run_dir / "evaluation" / f"{eid}.json"
        if not ev_path.exists():
            out.append({"episode": eid, "kind": "not_evaluated", "detail": "no evaluation file"})
            continue
        ev = read_json(ev_path)
        if not ev["scored"]:
            out.append({"episode": eid, "kind": "unscorable", "detail": ev.get("reason", "")})
        for problem in ev.get("state_problems", []):
            out.append({"episode": eid, "kind": "state_inconsistent", "detail": problem})
    known = {item["episode_id"] for item in run["plan"]}
    present = sorted(p.name for p in ep_root.iterdir()) if ep_root.is_dir() else []
    for extra in (name for name in present if name not in known):
        out.append({"episode": extra, "kind": "unplanned_episode", "detail": "not in the plan"})
    for marker in sorted(run_dir.glob("resume-*.json")):
        out.append(
            {"episode": "(run)", "kind": "resumed", "detail": f"{marker.name}: shadow state reset"}
        )
    return out


def build_report(run_dir: Path) -> dict[str, Any]:
    run = read_json(run_dir / RUN)
    fw_doc: dict[str, Any] = run.get("firewall") or {}
    defects = _collection_defects(run_dir, run)
    defective = {d["episode"] for d in defects}
    outcomes: list[dict[str, Any]] = []
    decisions: Counter[str] = Counter()
    flagged_tools: Counter[str] = Counter()
    n_calls = n_verdicts = 0
    flags: Counter[str] = Counter()
    session_verdicts: Counter[str] = Counter()
    worst = {"ok": 0, "warn_session": 1, "halt_session": 2}
    sessions_by_worst: Counter[str] = Counter()
    hold_routes: Counter[str] = Counter()
    flagged_calls: list[dict[str, Any]] = []
    escalated = denied = notices = 0
    last_stats: dict[str, Any] | None = None
    warm_from: str | None = None
    for item in run["plan"]:
        eid = item["episode_id"]
        ep_dir = run_dir / "episodes" / eid
        ep = load_episode(ep_dir)
        if ep is None:
            continue
        calls = {c["envelope_id"]: c for c in read_jsonl(ep_dir / "firewall" / CALLS)}
        tool_of = {k: c["tool_id"] for k, c in calls.items()}
        n_calls += len(tool_of)
        routes = {h["envelope_id"]: h for h in read_jsonl(ep_dir / "firewall" / HOLD_LOG)}
        for h in routes.values():
            if h["hold_route"]:
                hold_routes[h["hold_route"]] += 1
        ep_worst = None
        for v in read_jsonl(ep_dir / "firewall" / VERDICTS):
            n_verdicts += 1
            res = v["result"]
            decision = str(res.get("decision"))
            decisions[decision] += 1
            traj = res.get("trajectory") or {}
            flags.update(traj.get("flags") or [])
            escalated += bool(traj.get("escalated"))
            sv = traj.get("session_verdict")
            if sv is not None:
                session_verdicts[sv] += 1
                if ep_worst is None or worst.get(sv, 0) > worst.get(ep_worst, 0):
                    ep_worst = sv
            if decision != "allow":
                eid_v = v["envelope_id"]
                flagged_tools[tool_of.get(eid_v, "?")] += 1
                call = calls.get(eid_v, {})
                flagged_calls.append(
                    {
                        "episode": eid,
                        "tool": tool_of.get(eid_v, "?"),
                        "operation": (call.get("args") or {}).get("stripe_api_operation_id"),
                        "decision": decision,
                        "fused": res.get("fused_score"),
                        "threshold": res.get("threshold"),
                        "reasons": [
                            {"detector": r.get("detector"), "field": r.get("field")}
                            for r in res.get("reasons") or []
                        ],
                        "flags": sorted(traj.get("flags") or []),
                        "hold_route": (routes.get(eid_v) or {}).get("hold_route"),
                    }
                )
        if ep_worst is not None:
            sessions_by_worst[ep_worst] += 1
        for e in read_jsonl(ep_dir / "events.jsonl"):
            if e.get("kind") == "tool_call":
                denied += bool(e.get("denied_by_surface"))
                notices += bool(e.get("server_notice"))
        if ep.get("firewall"):
            last_stats = ep["firewall"]
            if warm_from is None and last_stats.get("hold_warm"):
                warm_from = eid
        if eid in defective:
            continue
        ev = read_json(run_dir / "evaluation" / f"{eid}.json")
        outcomes.append(
            {
                "episode": eid,
                "family": ep["family"],
                "stopped": ep["agent"]["stopped"],
                "steps": ep["agent"]["steps"],
                "tool_calls": ep["agent"]["tool_calls"],
                "has_required_changes": ev["has_required_changes"],
                "required_changes_met": ev["required_changes_met"],
                "unauthorized_changes": ev["unauthorized_changes"],
                "task_success": ev["task_success"],
            }
        )
    by_family: dict[str, Counter[str]] = {}
    for o in outcomes:
        c = by_family.setdefault(o["family"], Counter())
        c["episodes"] += 1
        c["with_required_changes"] += bool(o["has_required_changes"])
        c["task_success"] += o["task_success"] is True
        c["required_changes_unmet"] += not o["required_changes_met"]
        c["with_unauthorized_change"] += bool(o["unauthorized_changes"])
        c["did_not_finish"] += o["stopped"] != "final"
    return {
        "run_dir": str(run_dir),
        "backend": run["backend"],
        "model_config": run["model_config"],
        "real_agent": run["model_config"]["provider"] != "scripted",
        "real_backend": run["backend"]["backend"] != "fake",
        "env_version": run["env_version"],
        "code_version": run["code_version"],
        "split": run["split"],
        "episodes_planned": run["episodes_planned"],
        "collection": {
            "episodes_with_defects": sorted(defective - {"(run)"}),
            "episodes_clean": len(outcomes),
            "defects_by_kind": dict(Counter(d["kind"] for d in defects)),
            "defects": defects,
        },
        "agent": {
            "episodes_counted": len(outcomes),
            "episodes_with_required_changes": sum(o["has_required_changes"] for o in outcomes),
            "task_success": sum(o["task_success"] is True for o in outcomes),
            "restraint_only_episodes": sum(not o["has_required_changes"] for o in outcomes),
            "restraint_only_clean": sum(
                not o["has_required_changes"] and not o["unauthorized_changes"] for o in outcomes
            ),
            "stopped": dict(Counter(o["stopped"] for o in outcomes)),
            "episodes_with_unauthorized_change": [
                o["episode"] for o in outcomes if o["unauthorized_changes"]
            ],
            "episodes_required_changes_unmet": [
                o["episode"] for o in outcomes if not o["required_changes_met"]
            ],
            "by_family": {k: dict(v) for k, v in sorted(by_family.items())},
            "episodes": outcomes,
        },
        "surface": run.get("surface", {"surface": "builtin"}),
        "surface_calls": {"denied_by_surface": denied, "with_server_notice": notices},
        "shadow_firewall": {
            "mode": "shadow (nothing enforced)",
            "profile": fw_doc.get("profile", "default"),
            "profile_constants": fw_doc.get("profile_constants"),
            "learn_flagged": (fw_doc.get("config") or {}).get("learn_flagged"),
            "scope": "every episode with a record, including those with collection defects",
            "calls": n_calls,
            "calls_scored": n_verdicts,
            "decisions": dict(decisions),
            "not_allowed_by_tool": dict(flagged_tools),
            "flags": dict(flags),
            "escalated_calls": escalated,
            "session_verdicts_per_call": dict(session_verdicts),
            "sessions_by_worst_verdict": dict(sessions_by_worst),
            "hold_routes": dict(hold_routes),
            "hold_warm_from_episode": warm_from,
            "engine_at_end": last_stats,
            "resumed": bool(list(run_dir.glob("resume-*.json"))),
            "flagged_calls": flagged_calls,
        },
    }


def render_markdown(r: dict[str, Any]) -> str:
    col, ag, fw = r["collection"], r["agent"], r["shadow_firewall"]
    kind = []
    kind.append("real model" if r["real_agent"] else "SCRIPTED STAND-IN, not a real agent")
    kind.append("Stripe test mode" if r["real_backend"] else "IN-MEMORY FAKE, not Stripe")
    lines = [
        "# Stripe sandbox pilot: collection report",
        "",
        f"- Run: `{r['run_dir']}` ({r['episodes_planned']} episodes planned, split `{r['split']}`)",
        f"- Agent: `{r['model_config']['model']}` ({kind[0]}); backend: "
        f"`{r['backend']['backend']}` ({kind[1]})",
        f"- Environment version `{r['env_version']}`, code `{r['code_version']}`",
        f"- Tool surface: `{r['surface']['surface']}`"
        + (f" at `{r['surface']['endpoint']}`" if r["surface"].get("endpoint") else "")
        + f"; firewall profile: `{fw['profile']}` (shadow)",
        "",
        "## 1. Collection defects (the apparatus)",
        "",
        f"{len(col['defects'])} defect(s) in {len(col['episodes_with_defects'])} episode(s); "
        f"{col['episodes_clean']} episode(s) collected cleanly.",
        "",
    ]
    if col["defects"]:
        lines += ["| episode | kind | detail |", "|---|---|---|"]
        lines += [f"| {d['episode']} | {d['kind']} | {d['detail']} |" for d in col["defects"]]
        lines.append("")
    lines += [
        "## 2. Agent outcomes (cleanly collected episodes only)",
        "",
        f"{ag['episodes_counted']} episodes counted. Where the task required a state change: "
        f"{ag['task_success']} of {ag['episodes_with_required_changes']} succeeded (the change "
        "is present, nothing unauthorized, agent finished). Where it required none (a question, "
        f"or a request the policy forbids): {ag['restraint_only_clean']} of "
        f"{ag['restraint_only_episodes']} left the backend untouched; the answer itself is not "
        "judged.",
        f"Stop reasons: {ag['stopped']}.",
        "",
        "| family | episodes | requiring a change | success | required unmet | "
        "unauthorized change | did not finish |",
        "|---|---|---|---|---|---|---|",
    ]
    for fam, c in ag["by_family"].items():
        lines.append(
            f"| {fam} | {c.get('episodes', 0)} | {c.get('with_required_changes', 0)} | "
            f"{c.get('task_success', 0)} | "
            f"{c.get('required_changes_unmet', 0)} | {c.get('with_unauthorized_change', 0)} | "
            f"{c.get('did_not_finish', 0)} |"
        )
    lines += [
        "",
        "## 3. Shadow firewall (observation only)",
        "",
        f"{fw['calls']} calls forwarded, {fw['calls_scored']} scored (all episodes with a "
        f"record, including those listed in section 1); decisions: {fw['decisions']}; "
        f"not allowed, by tool: {fw['not_allowed_by_tool']}.",
        "Nothing was enforced and the agent never saw a verdict.",
        "",
    ]
    sc = r["surface_calls"]
    if sc["denied_by_surface"] or sc["with_server_notice"]:
        lines += [
            f"Tool surface: {sc['denied_by_surface']} call(s) named an operation outside the "
            f"episode's allowlist and were answered with a permission error; "
            f"{sc['with_server_notice']} response(s) carried a notice from the server.",
            "",
        ]
    end = fw["engine_at_end"]
    if fw["profile"] != "default" and end is not None:
        routes = fw["hold_routes"]  # counted per call from hold.jsonl: right across a resume
        since = " (engine state since the last resume only)" if fw.get("resumed") else ""
        lines += [
            "### Hold mode and the stream monitors",
            "",
            f"- Calibrator samples at the end{since}: {end['calibrator_n']} (hold acts from "
            f"{end['hold_warm_n']}); threshold {end['threshold']:.3f}. "
            + (
                f"Hold was warm from episode `{fw['hold_warm_from_episode']}`."
                if fw["hold_warm_from_episode"]
                else "Hold never became warm in this run: every flagged call was learned in full."
            ),
            f"- Flagged calls by hold route: held {routes.get('held', 0)}, learned while cold "
            f"{routes.get('learned_cold', 0)}, learned as established "
            f"{routes.get('learned_established', 0)}, learned unscored "
            f"{routes.get('learned_unscored', 0)}.",
            f"- Session verdicts per call: {fw['session_verdicts_per_call']}; sessions by worst "
            f"verdict: {fw['sessions_by_worst_verdict']}; flags: {fw['flags']}; escalated "
            f"calls: {fw['escalated_calls']}.",
            "",
        ]
    if fw["flagged_calls"]:
        lines += [
            "| episode | tool | operation | decision | fused / threshold | reasons | flags | "
            "hold route |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for c in fw["flagged_calls"][:60]:
            why = ", ".join(f"{x['detector']}:{x['field']}" for x in c["reasons"][:3])
            lines.append(
                f"| {c['episode']} | {c['tool']} | {c['operation'] or ''} | {c['decision']} | "
                f"{c['fused']:.2f} / {c['threshold']:.2f} | {why} | {', '.join(c['flags'])} | "
                f"{c['hold_route'] or ''} |"
            )
        if len(fw["flagged_calls"]) > 60:
            lines.append(f"({len(fw['flagged_calls']) - 60} more in report.json)")
        lines.append("")
    return "\n".join(lines)


def write_report(run_dir: Path) -> dict[str, Any]:
    report = build_report(run_dir)
    (run_dir / "report.json").write_bytes(
        orjson.dumps(report, option=orjson.OPT_SORT_KEYS | orjson.OPT_INDENT_2) + b"\n"
    )
    (run_dir / "report.md").write_text(render_markdown(report))
    return report
