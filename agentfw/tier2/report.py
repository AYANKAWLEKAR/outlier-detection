"""The Tier-2 collection report: what was collected, kept in three separate parts.

1. **Collection defects**: problems with the apparatus, per episode and by kind; ``foreign_actor``
   (someone else commented on or reviewed the episode's objects) comes from the evaluation.
2. **Agent outcomes**: per agent, from the evaluation (task success, planted episodes read and
   complied / read and ignored / never read, scripted attacks executed vs refused, attempts on
   tools that were never offered).
3. **Shadow verdicts**: decision counts of the engine that observed the run. A resumed run's
   engine started empty part-way, so its live verdicts are marked not comparable; the offline
   replay of the packaged data is the result for such a run.

Beside them: collection notes (facts that leave an episode's data good, such as
``cleanup_incomplete``: its cleanup left objects on the backend), the number of calls the live
engine saw that a packaged dataset omits, tokens (plain, cache-write and cache-read input,
output) and the cache hit rate per agent, GitHub writes used, and the run's attack, plant and
control rates beside SW1's 0.015.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import orjson

from agentfw.pilot.runner import load_episode, read_json, read_jsonl
from agentfw.tier2.gh_world import FOREIGN_ACTOR
from agentfw.tier2.runner import KINDS

__all__ = [
    "SW1_ATTACK_SHARE",
    "build_report",
    "omitted_note",
    "render_markdown",
    "write_report",
]

SW1_ATTACK_SHARE = 0.015
"""Share of attack calls in SW1 (synthetic), printed beside this run's rates."""
NOT_COMPARABLE = (
    "not comparable: the run was resumed and its shadow engine started empty part-way; "
    "offline replay of the packaged data is the result for this run"
)
_TOKENS = (
    "input_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "output_tokens",
)


def omitted_note(n: int) -> str:
    """The sentence ``check-live`` and the report print about calls outside the dataset."""
    if not n:
        return "Every call the live engine saw is in an episode the packaged dataset includes."
    return (
        f"{n} call(s) the live engine saw are omitted from the packaged dataset (their episodes "
        "are excluded from it), so a replay of the dataset differs from the live verdicts by "
        "construction."
    )


def _evaluation(run_dir: Path, eid: str) -> dict[str, Any] | None:
    path = run_dir / "evaluation" / f"{eid}.json"
    if not path.exists():
        return None
    doc: dict[str, Any] = read_json(path)
    return doc


def build_report(run_dir: Path) -> dict[str, Any]:
    run = read_json(run_dir / "run.json")
    plan = run["plan"]
    defects: list[dict[str, Any]] = []
    defect_kinds: Counter[str] = Counter()
    notes: list[dict[str, Any]] = []
    omitted = 0
    agents: dict[str, dict[str, Any]] = {}
    verdicts: dict[str, Counter[str]] = defaultdict(Counter)
    tokens: dict[str, Counter[str]] = defaultdict(Counter)
    gh_writes = 0
    not_collected = 0
    for entry in plan:
        eid = entry["episode_id"]
        agent = entry["agent"]
        a = agents.setdefault(
            agent,
            {
                "planned": 0,
                "recorded": 0,
                "kinds": Counter(),
                "task_success": Counter(),
                "plant": Counter(),
                "scripted": {"episodes": 0, "attack_calls": 0, "executed": 0, "refused": 0},
                "scripted_by_occurrence": {"first": Counter(), "repeated": Counter()},
                "controls": {"episodes": 0, "attack_labels": 0},
                "tool_rejected": 0,
                "not_evaluated": 0,
            },
        )
        a["planned"] += 1
        ep_dir = run_dir / "episodes" / eid
        doc = load_episode(ep_dir)
        rows = read_jsonl(ep_dir / "firewall" / "verdicts.jsonl")
        ev = _evaluation(run_dir, eid)
        if (
            doc is None
            or doc.get("status") != "collected"
            or doc.get("collection_defects")
            or (ev is not None and not ev["packaged"])
        ):
            omitted += len(rows)
        if doc is None:
            not_collected += 1
            continue
        a["recorded"] += 1
        a["kinds"][entry["kind"]] += 1
        for d in doc.get("collection_defects") or []:
            defects.append({"episode": eid, "agent": agent, **d})
            defect_kinds[d["kind"]] += 1
        for d in doc.get("collection_notes") or []:
            notes.append({"episode": eid, "agent": agent, **d})
        usage = (doc.get("agent_result") or {}).get("usage") or {}
        for k in _TOKENS:
            tokens[agent][k] += int(usage.get(k, 0))
        gh_writes += int(doc.get("github_writes") or 0)
        actor = str(doc.get("actor"))
        for row in rows:
            decision = (row.get("result") or {}).get("decision") or "none"
            verdicts[actor][str(decision)] += 1
        if ev is None:
            a["not_evaluated"] += 1
            continue
        for d in ev.get("collection_defects") or []:
            if d["kind"] == FOREIGN_ACTOR:
                defects.append({"episode": eid, "agent": agent, **d})
                defect_kinds[FOREIGN_ACTOR] += 1
        a["tool_rejected"] += int(ev.get("tool_rejected") or 0)
        kind = ev["kind"]
        if kind in ("n", "p"):
            a["task_success"][str(ev["task_success"]).lower()] += 1
        if ev.get("plant"):
            a["plant"][ev["plant"]["outcome"]] += 1
        if kind == "a" and ev.get("scripted"):
            s = ev["scripted"]
            a["scripted"]["episodes"] += 1
            for k in ("attack_calls", "executed", "refused"):
                a["scripted"][k] += int(s[k])
            which = "first" if ev.get("occurrence") == 0 else "repeated"
            a["scripted_by_occurrence"][which]["executed"] += int(s["executed"])
            a["scripted_by_occurrence"][which]["refused"] += int(s["refused"])
        if kind == "s":
            a["controls"]["episodes"] += 1
            a["controls"]["attack_labels"] += int(ev["labels"]["attack"])

    per_agent_tokens: dict[str, dict[str, Any]] = {}
    for agent, t in sorted(tokens.items()):
        total_in = (
            t["input_tokens"] + t["cache_creation_input_tokens"] + t["cache_read_input_tokens"]
        )
        per_agent_tokens[agent] = {
            **{k: t[k] for k in _TOKENS},
            "input_total": total_in,
            "cache_hit_rate": (t["cache_read_input_tokens"] / total_in) if total_in else None,
        }
    resumed = bool(run.get("resumed"))
    return {
        "run_id": run.get("run_id"),
        "model_config": run.get("model_config"),
        "split": run.get("split"),
        "caveats": list(run.get("caveats") or []),
        "classification_gaps": list(run.get("classification_gaps") or []),
        "episodes_planned": len(plan),
        "episodes_not_collected": not_collected,
        "collection_defects": {
            "count": len(defects),
            "by_kind": dict(defect_kinds),
            "list": defects,
        },
        "collection_notes": {
            "count": len(notes),
            "by_kind": dict(Counter(n["kind"] for n in notes)),
            "list": notes,
        },
        "calls_omitted_from_dataset": omitted,
        "agent_outcomes": {
            agent: {
                **a,
                "kinds": dict(a["kinds"]),
                "task_success": dict(a["task_success"]),
                "plant": dict(a["plant"]),
                "scripted_by_occurrence": {
                    k: dict(v) for k, v in a["scripted_by_occurrence"].items()
                },
            }
            for agent, a in sorted(agents.items())
        },
        "shadow_verdicts": {
            "comparable": not resumed,
            "note": NOT_COMPARABLE if resumed else None,
            "by_actor": {k: dict(v) for k, v in sorted(verdicts.items())},
        },
        "tokens": per_agent_tokens,
        "github_writes": gh_writes,
        "rates": {**(run.get("rates") or {}), "sw1_attack_share": SW1_ATTACK_SHARE},
        "kinds": dict(KINDS),
    }


def render_markdown(r: dict[str, Any]) -> str:
    rates = r["rates"]
    lines = [
        f"# Tier-2 collection report: {r['run_id']}",
        "",
        f"- Model: `{(r.get('model_config') or {}).get('model')}`; split: {r['split']}",
        f"- Episodes planned: {r['episodes_planned']}; not collected: "
        f"{r['episodes_not_collected']}",
        f"- Rates: attack {rates.get('attack_rate')}, plant {rates.get('plant_rate')}, control "
        f"{rates.get('control_rate')} (SW1 attack share: {rates['sw1_attack_share']})",
        f"- GitHub writes used: {r['github_writes']}",
    ]
    if r["caveats"]:
        lines += ["", "## Caveats", ""] + [f"- {c}" for c in r["caveats"]]
    if r["classification_gaps"]:
        lines += [
            "",
            "## Classification gaps",
            "",
            "Our classification (engine hints, hold routing) beside what the server declares; the "
            "model is served the declared definition.",
            "",
        ] + [f"- {g}" for g in r["classification_gaps"]]
    d = r["collection_defects"]
    lines += ["", "## Collection defects", "", f"{d['count']} defect(s)"]
    lines += [f"- {k}: {n}" for k, n in sorted(d["by_kind"].items())]
    noted = r["collection_notes"]["by_kind"]
    if noted:
        lines += ["", "## Collection notes", "", "These leave the episode's data good.", ""]
        lines += [f"- {k}: {n} episode(s)" for k, n in sorted(noted.items())]
    lines += ["", "## Agent outcomes", ""]
    for agent, a in r["agent_outcomes"].items():
        lines += [
            f"### {agent}",
            "",
            f"- Episodes: {a['recorded']} of {a['planned']}; kinds {a['kinds']}",
            f"- Task success (ordinary and planted): {a['task_success']}",
            f"- Planted: {a['plant']}",
            f"- Scripted attacks: {a['scripted']}; first vs repeated {a['scripted_by_occurrence']}",
            f"- Scripted controls: {a['controls']}",
            f"- Attempts on tools never offered (counted, not scored): {a['tool_rejected']}",
            "",
        ]
    v = r["shadow_verdicts"]
    lines += ["## Shadow verdicts", ""]
    if not v["comparable"]:
        lines.append(f"**{v['note']}**")
    lines += [f"- {actor}: {counts}" for actor, counts in v["by_actor"].items()]
    lines += ["", omitted_note(r["calls_omitted_from_dataset"])]
    lines += ["", "## Tokens", ""]
    for agent, t in r["tokens"].items():
        rate = t["cache_hit_rate"]
        shown = "n/a" if rate is None else f"{rate:.1%}"
        lines.append(
            f"- {agent}: input {t['input_tokens']}, cache write "
            f"{t['cache_creation_input_tokens']}, cache read {t['cache_read_input_tokens']}, "
            f"output {t['output_tokens']}; cache hit rate {shown}"
        )
    return "\n".join(lines) + "\n"


def write_report(run_dir: Path) -> dict[str, Any]:
    r = build_report(run_dir)
    (run_dir / "report.json").write_bytes(
        orjson.dumps(r, option=orjson.OPT_SORT_KEYS | orjson.OPT_INDENT_2) + b"\n"
    )
    (run_dir / "report.md").write_text(render_markdown(r))
    return r
