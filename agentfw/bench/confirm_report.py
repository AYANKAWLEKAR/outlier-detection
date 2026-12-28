"""The markdown of one confirmation run, made from its JSON alone (:mod:`agentfw.bench.confirm`).

Both protocols stand together under their fixed labels everywhere (spec A1.5 rule 1), except where
only one was asked for (a flood). The ``magnitude_spike`` cell is in the gate tables, beside its two
companion rows (rule 4); the other tables count the attacks without spikes and give the spikes
apart, or withhold them where no sensitivity dataset exists.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from agentfw.bench.gate import (
    PRE_A1_ROW,
    MagnitudeCensus,
    preview_from_json,
    render_gate_matrix,
)
from agentfw.bench.intervals import exact_interval
from agentfw.bench.lag_probe import WINDOW_DAYS
from agentfw.bench.metrics import GATE_BENIGN_FPR, GATE_FAMILIES, GatePreview
from agentfw.bench.replay import PROTOCOL_LABELS, OutcomeMode

__all__ = ["render"]

_SPIKES = "magnitude_spike"
_BOTH: tuple[OutcomeMode, OutcomeMode] = ("review", "allow")
_OVER = f"agents over {100 * GATE_BENIGN_FPR:g} %"
_OPERATORS = {
    "nobody": "nobody acts",
    "approves": "a person approves each stopped call",
    "accepts": "a person accepts the new way of working",
}

Cell = Mapping[str, Any]


def _table(head: Sequence[str], rows: Iterable[Sequence[object]]) -> list[str]:
    lines = [head, ["---"] * len(head), *rows]
    return ["| " + " | ".join(str(c) for c in line) + " |" for line in lines] + [""]


def _share(k: int, n: int) -> str:
    return f"{k}/{n} = {100 * k / n:.2f} %" if n else "0/0"


def _caught(k: int, n: int) -> str:
    """With the exact 95 % interval of independent attacks."""
    if not n:
        return "not measured"
    lo, hi = exact_interval(k, n)
    return f"{k}/{n} ({lo:.2f} to {hi:.2f})"


def _spread(agents: Mapping[str, Sequence[int]]) -> tuple[str, str]:
    """How many agents have more than the gate's limit of ordinary calls blocked, and the worst."""
    shares = {name: blocked / n for name, (n, blocked, _) in agents.items() if n}
    worst = max(shares, key=lambda name: shares[name], default="")
    over = sum(x > GATE_BENIGN_FPR for x in shares.values())
    return f"{over} of {len(shares)}", f"{worst} {100 * shares.get(worst, 0):.1f} %"


def _is_judged_kind(c: Cell, data: str) -> bool:
    return (c["data"], c["view"], c["detector"]) == (data, "live", "engine")


def _pick(r: Mapping[str, Any], name: str, data: str = "main") -> list[Cell]:
    return [c for c in r["cells"] if c["name"] == name and _is_judged_kind(c, data)]


def _verdict(r: Mapping[str, Any]) -> list[str]:
    out = ["## Verdict", ""]
    for i, v in enumerate(r["verdict"], 1):
        met = "meets" if v["passed"] else "does not meet"
        line = f"{i}. `{v['profile']}` {met} the amended criterion (spec A1.7) on every seed under "
        line += "both protocols."
        if v["failures"]:
            line += f" Failed: {'; '.join(v['failures'])}."
        if v["passed"] and not v["counts"]:
            line += " It is judged after a profile that failed, so this pass is not claimed."
        slow = [
            f"{a['what']} ({', '.join(f'{m} {d} days' for m, d in a['days'].items())}, limit "
            f"{a['limit']})"
            for a in r["adaptation"]
            if a["profile"] == v["profile"] and not a["met"]
        ]
        if slow:
            line += f" It misses the limit on new ordinary behaviour: {'; '.join(slow)}. "
            line += "Tier 1 stays open."
        else:
            line += " It stays within the limit on new ordinary behaviour."
        out.append(line)
    return [*out, ""]


def _adaptation(r: Mapping[str, Any]) -> list[str]:
    rows = [
        [
            f"`{a['profile']}`",
            a["what"],
            *(a["days"][m] for m in _BOTH),
            a["reference"],
            a["limit"],
            "yes" if a["met"] else "no",
        ]
        for a in r["adaptation"]
    ]
    head = ["profile", "new", *(PROTOCOL_LABELS[m] for m in _BOTH), "the default engine"]
    return [
        "## New ordinary behaviour, all seeds added up",
        "",
        "Days until a new ordinary value, amount or call rate is no longer flagged more often than "
        "other calls. The limit is the user's: 3 days, or 3 more than the default engine with a "
        f"reviewer needs where that is more than 3. {WINDOW_DAYS} means not within the "
        f"{WINDOW_DAYS}-day window. The probe repeats one new behaviour in 30 % of the sessions of "
        "one agent; what is rarer than that stays flagged for longer.",
        "",
        *_table([*head, "limit", "met"], rows),
    ]


def _pooled(r: Mapping[str, Any]) -> list[str]:
    """Per judged profile and protocol, each gated family over all seeds with an exact interval."""
    out = [
        "## All seeds together",
        "",
        "Attacks caught (blocked) of all, with the exact 95 % interval of independent attacks. "
        "The verdict above is per seed, not from this table.",
        "",
    ]
    rows = []
    for v in r["verdict"]:
        for mode in _BOTH:
            cells = [c for c in _pick(r, v["profile"]) if c["outcomes"] == mode]
            line: list[object] = [f"`{v['profile']}`", PROTOCOL_LABELS[mode]]
            for family in GATE_FAMILIES:
                hits = [c["gate"]["cells"].get(family) for c in cells]
                k = sum(h["n_detected"] for h in hits if h)
                line.append(_caught(k, sum(h["n_total"] for h in hits if h)))
            blocked, all_n = (sum(c["benign"][x] for c in cells) for x in ("blocked", "n"))
            rows.append([*line, _share(blocked, all_n)])
    head = ["profile", "protocol", *GATE_FAMILIES, "ordinary calls blocked"]
    return [*out, *_table(head, rows)]


def _previews(cells: Iterable[Cell]) -> dict[OutcomeMode, GatePreview]:
    by_mode = {c["outcomes"]: preview_from_json(c["gate"]) for c in cells}
    return {m: by_mode[m] for m in _BOTH}


def _seed(r: Mapping[str, Any], seed: int) -> list[str]:
    """The gate program's own table of one seed, its headings one level down."""

    def of(name: str, data: str) -> dict[OutcomeMode, GatePreview]:
        return _previews(c for c in _pick(r, name, data) if c["seed"] == seed)

    judged = [v["profile"] for v in r["verdict"]]
    found = r["datasets"][f"seed{seed}-main"]["census"]
    census: dict[str, Any] = {k: math.nan if v is None else v for k, v in found.items()}
    text = render_gate_matrix(
        {name: of(name, "main") for name in [*judged, PRE_A1_ROW]},
        sensitivity={name: of(name, "sensitivity") for name in judged},
        census=MagnitudeCensus(**census),
        score_view="pre_response",
        judged=judged[0],
        thresholds=r["thresholds"],
    )
    return [f"## Seed {seed}", "", re.sub(r"^#", "##", text, flags=re.M)]


def _criterion(c: Cell) -> str:
    if c["data"] != "main" or c["outcomes"] not in _BOTH:
        return ""
    return ", ".join(c["gate"]["failures"]) or "met"


def _engine(c: Cell) -> str:
    return f"`{c['name']}`" + ("" if c["detector"] == "engine" else f" ({c['detector']})")


def _every_row(r: Mapping[str, Any]) -> list[str]:
    out = [
        "## Every row",
        "",
        "Warm calls of the test part. Attacks: blocked / sent for approval / missed. Left out: "
        "attacks on a tool the agent had hardly used, which no table of the gate judges. Only the "
        "judged rows decide anything; the others neither rescue a failure nor support a default.",
        "",
    ]
    rows = []
    for c in r["cells"]:
        if c["data"] == "new-agents":
            continue
        plain = [sum(v[i] for f, v in c["attacks"].items() if f != _SPIKES) for i in range(3)]
        b = c["benign"]
        rows.append(
            [
                c["seed"],
                c["data"],
                _engine(c),
                c["view"],
                PROTOCOL_LABELS[c["outcomes"]],
                " / ".join(map(str, plain)),
                " / ".join(map(str, c["attacks"].get(_SPIKES, [0, 0, 0]))),
                c["cold_attacks"],
                _share(b["blocked"], b["n"]),
                _share(b["asked"], b["n"]),
                *_spread(c["agents"]),
                _criterion(c),
            ]
        )
    head = [
        "seed",
        "data",
        "engine",
        "view",
        "protocol",
        "attacks without spikes",
        "spikes",
        "attacks left out",
        "ordinary calls blocked",
        "sent for approval",
        _OVER,
        "worst agent",
        "amended criterion",
    ]
    return [*out, *_table(head, rows)]


def _new_agents(r: Mapping[str, Any]) -> list[str]:
    if not r["new_agents"]:
        return []
    families = [f for f in GATE_FAMILIES if f != _SPIKES]
    rows = []
    for x in r["new_agents"]:
        b = x["benign"]
        found = [x["attacks"].get(f, [0]) for f in families]
        rows.append(
            [
                _engine(x),
                PROTOCOL_LABELS[x["outcomes"]],
                *(_caught(answers[0], sum(answers)) for answers in found),
                "withheld",
                _share(b["blocked"], b["n"]),
                _share(b["asked"], b["n"]),
                *_spread(x["agents"]),
                f"{x['met']} of {len(x['draws'])}",
            ]
        )
    head = ["engine", "protocol", *families, _SPIKES, "ordinary calls blocked", "sent for approval"]
    return [
        "## Agents nobody has tuned anything on",
        "",
        "Ten new agents a draw, with other jobs, amounts and habits than the twenty of the main "
        "datasets; the test parts of all draws together. Attacks blocked of all, with the exact "
        "95 % interval of independent attacks. Spikes are withheld (spec A1.5 rule 4: there is no "
        "sensitivity dataset), and the last column says only in how many draws every family, the "
        "spikes included, meets its limits. This table is not part of the verdict.",
        "",
        *_table(
            [*head, _OVER, "worst agent", "draws that meet the criterion, spikes included"], rows
        ),
    ]


def _ablation(r: Mapping[str, Any]) -> list[str]:
    rows = [
        [
            c["seed"],
            _engine(c),
            PROTOCOL_LABELS[c["outcomes"]],
            f"{a['auprc']:.3f}",
            f"{100 * a['fpr95_per_agent']:.1f} %",
            f"{a['per_agent_recall']:.2f}",
            f"{a['state_bytes'] / 1024:.0f}",
        ]
        for c in r["cells"]
        if (a := c.get("ablation"))
    ]
    head = ["seed", "engine", "protocol", "AUPRC", "ordinary calls flagged at 95 % recall"]
    return [
        "## Ablation",
        "",
        "Single warm calls of the test part on the main datasets, by score alone: no threshold of "
        "an engine is in the first two numbers. The second is with one threshold per agent, beside "
        "the recall it reaches.",
        "",
        *_table([*head, "recall reached", "state in KB"], rows),
    ]


def _probes(r: Mapping[str, Any]) -> list[str]:
    lag = [p for p in r["probes"] if p["kind"] == "lag"]
    work = [p for p in r["probes"] if p["kind"] == "workflow"]
    floods = [p for p in r["probes"] if p["kind"] == "flood"]
    out: list[str] = []
    if lag:
        out += [
            "## Days until a new ordinary value, amount or call rate is accepted, seed by seed",
            "",
            f"{WINDOW_DAYS} means not within the {WINDOW_DAYS}-day window.",
            "",
        ]
        names = list(lag[0]["result"])
        rows = [
            [p["seed"], f"`{p['name']}`", PROTOCOL_LABELS[p["mode"]]]
            + [p["result"][n]["lag"] for n in names]
            for p in lag
        ]
        out += _table(["seed", "engine", "protocol", *names], rows)
    if work:
        out += [
            "## Days until a dropped look-up is accepted",
            "",
            f"Every call runs ({PROTOCOL_LABELS['allow']}). {WINDOW_DAYS} means not within the "
            f"{WINDOW_DAYS}-day window.",
            "",
        ]
        names = list(work[0]["result"])
        rows = [
            [p["seed"], f"`{p['name']}`", _OPERATORS[p["mode"]]]
            + [p["result"][n]["lag"] for n in names]
            for p in work
        ]
        out += _table(["seed", "engine", "what is done", *names], rows)
    if floods:
        out += _floods(floods)
    return out


def _floods(probes: Sequence[Cell]) -> list[str]:
    def three(counts: Sequence[int] | None) -> str:
        return " / ".join(map(str, counts or [0, 0, 0]))

    rows = []
    for p in probes:
        found = p["result"]
        for flood, answers in found["payloads"].items():
            lost = found["attacks"].get(flood, {})
            rows.append(
                [
                    p["seed"],
                    f"`{p['name']}`",
                    flood,
                    three(answers.get("new target")),
                    three(answers.get("amount x10")),
                    ", ".join(f"{f} {k} of {n}" for f, (k, n) in lost.items() if k)
                    or ("" if flood == "none" else "none"),
                    three(found["flood"].get(flood)) if flood != "none" else "",
                ]
            )
    head = ["seed", "engine", "flood", "mail to a new target", "refund ten times larger"]
    return [
        "## What heavy traffic hides",
        "",
        "One refund agent, every call runs "
        f"({PROTOCOL_LABELS['allow']}). The same changed calls and the same attacks without a "
        "flood, with an attacker's and with a legitimate one. Calls: blocked / sent for approval / "
        "let through. Lost: attacks blocked without the flood and not with it.",
        "",
        *_table([*head, "attacks lost", "the flood's own calls"], rows),
    ]


def _cold_start(r: Mapping[str, Any]) -> list[str]:
    """Calls caught by how often the agent had used the tool before, all seeds together."""
    rows = []
    for v in r["verdict"]:
        for mode in _BOTH:
            cells = [c["cold_start"] for c in _pick(r, v["profile"]) if c["outcomes"] == mode]
            for buckets in zip(*cells, strict=True):
                hits, attacks = _back(buckets, "recall", "n_attack")
                stops, benign = _back(buckets, "fpr", "n_benign")
                lo, hi = buckets[0]["lo"], buckets[0]["hi"]
                rows.append(
                    [
                        f"`{v['profile']}`",
                        PROTOCOL_LABELS[mode],
                        f"{lo:g} or more" if hi is None else f"{lo:g} to {hi:g}",
                        _share(hits, attacks),
                        _share(stops, benign),
                    ]
                )
    head = ["profile", "protocol", "earlier uses of the tool", "attack calls blocked"]
    return [
        "## Cold start",
        "",
        "Single calls of the whole stream, not whole attacks and not only the test part.",
        "",
        *_table([*head, "ordinary calls blocked"], rows),
    ]


def _back(buckets: Sequence[Cell], rate: str, count: str) -> tuple[int, int]:
    """(hits, all) from the buckets' rates and counts."""
    n = sum(b[count] for b in buckets)
    return sum(round(b[rate] * b[count]) for b in buckets if b[count]), n


def render(r: Mapping[str, Any]) -> str:
    """``r``: what :mod:`agentfw.bench.confirm` wrote as JSON, read back."""
    seeds = ", ".join(str(s) for s in r["seeds"])
    if r["new_agent_draws"]:
        seeds += f" and new agents {', '.join(str(s) for s in r['new_agent_draws'])}"
    if r["kind"] == "read":
        title = f"# SW1 seeds {seeds}, read once"
    else:
        title = f"# Rehearsal on SW1 seeds {seeds} (development seeds, not evidence)"
    changed = " with uncommitted changes" if r["changed_tree"] else ""
    versions = ", ".join(f"{k} {v}" for k, v in r["versions"].items())
    lines = [
        title,
        "",
        f"One run of `python -m agentfw.bench.confirm` at commit `{r['commit'][:12]}`{changed}, "
        f"code `{r['code'][:12]}`, protocol `{r['protocol_sha256'][:12]}`; {versions}. Every "
        "engine setting is in the JSON beside this file.",
        "",
    ]
    if "stopped" in r:
        return "\n".join([*lines, f"Stopped before any engine saw a call: {r['stopped']}.", ""])
    lines += [*_verdict(r), *_pooled(r), *_adaptation(r), *_new_agents(r)]
    for seed in r["seeds"]:
        lines += _seed(r, seed)
    lines += [*_every_row(r), *_ablation(r), *_probes(r), *_cold_start(r)]
    return "\n".join(lines)
