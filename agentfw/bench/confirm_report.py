"""The markdown of one confirmation run, made from its JSON alone (:mod:`agentfw.bench.confirm`).

Both protocols stand together under their fixed labels everywhere (spec A1.5 rule 1), except where
only one was asked for (a flood, a dropped look-up). ``magnitude_spike`` has a number only where its
two companion rows stand as well (rule 4): in the gate tables and in the table of every row. The
others leave it out and say so.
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
from agentfw.bench.lag_probe import (
    ALPHA_SETTLE,
    FLAG_SHARE_MAX,
    LAST_LAG,
    SESSION_SHARE,
    WINDOW_DAYS,
    pooled_lag,
)
from agentfw.bench.metrics import GATE_BENIGN_FPR, GATE_FAMILIES, GatePreview
from agentfw.bench.replay import PROTOCOL_LABELS, OutcomeMode, stops
from agentfw.core.envelope import Decision

__all__ = ["NEW", "REFERENCE", "SPIKES", "in_days", "render"]

#: The name a protocol gives the default engine.
REFERENCE = "default"
SPIKES = "magnitude_spike"
#: The new ordinary behaviours of the lag probe, in the words of the report.
NEW = {"novelty": "a new value", "magnitude": "a new amount", "velocity": "a new call rate"}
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


def in_days(lag: int | None) -> str:
    """``WINDOW_DAYS`` stands for a probe that was not settled on ``LAST_LAG``, the last day it can
    tell, either."""
    if lag is None:
        return "not measured"
    return f"more than {LAST_LAG}" if lag > LAST_LAG else str(lag)


def _lost(k: int, of: str = "") -> str:
    """How many of the draws or seeds are missing in a line, if any are."""
    return f" ({k}{of} not measured)" if k else ""


def _share(k: int, n: int) -> str:
    return f"{k}/{n} = {100 * k / n:.2f} %" if n else "0/0"


def _number(x: float | None, form: str) -> str:
    """A metric may be NaN, which is ``null`` in the JSON."""
    return "n/a" if x is None else format(x, form)


def _caught(k: int, n: int) -> str:
    """With the exact 95 % interval of independent attacks."""
    if not n:
        return "not measured"
    lo, hi = exact_interval(k, n)
    return f"{k}/{n} ({lo:.2f} to {hi:.2f})"


def _spread(c: Cell) -> tuple[str, str]:
    """How many agents have more than the gate's limit of ordinary calls blocked, and the worst.
    Where a question stops the call as well (``replay.stops``), it counts like a block."""
    too = stops(c["outcomes"], "test", Decision.REQUIRE_APPROVAL)
    shares = {
        name: (blocked + too * ask) / n for name, (n, blocked, ask) in c["agents"].items() if n
    }
    worst = max(shares, key=lambda name: shares[name], default="")
    over = sum(x > GATE_BENIGN_FPR for x in shares.values())
    return f"{over} of {len(shares)}", f"{worst} {100 * shares.get(worst, 0):.1f} %"


def _is_judged_kind(c: Cell, data: str) -> bool:
    return (c["data"], c["view"], c["detector"]) == (data, "live", "engine")


def _pick(r: Mapping[str, Any], name: str, data: str = "main") -> list[Cell]:
    return [c for c in r["cells"] if c["name"] == name and _is_judged_kind(c, data)]


def _verdict(r: Mapping[str, Any]) -> list[str]:
    out = ["## Verdict", "", f"{r['tier1']} {_beside(r)}", ""]
    for i, v in enumerate(r["verdict"], 1):
        name = v["profile"]
        line = f"{i}. `{name}` "
        if v["passed"]:
            line += "meets the amended criterion (spec A1.7) on every seed under both protocols."
        else:
            line += "does not meet the amended criterion (spec A1.7). "
            line += f"Failed: {'; '.join(v['failures'])}."
        missed = {a["what"] for a in r["adaptation"] if a["profile"] == name and not a["met"]}
        kept = _and([words for what, words in NEW.items() if what not in missed])
        if v["late"]:
            line += f" It misses the limit for {'; '.join(v['late'])}"
            line += f" and keeps it for {kept}." if kept else "."
        else:
            line += f" It keeps the limit for {kept}."
        if v["passed"] and not v["counts"]:
            line += " An earlier profile missed the criterion or a limit: this pass does not count."
        out.append(f"{line} {_dropped(r, name)}")
    return [*out, ""]


def _and(words: Sequence[str]) -> str:
    return " and ".join([", ".join(words[:-1]), words[-1]] if len(words) > 1 else words)


def _beside(r: Mapping[str, Any]) -> str:
    """What the default engine does, in the paragraph of the decision (spec A6.2). Its rows are not
    needed for the verdict, so some may have failed."""
    said = []
    for mode in _BOTH:
        cells = [c for c in _pick(r, REFERENCE) if c["outcomes"] == mode]
        if not cells:
            return "The default engine was not read under both protocols."
        met, n = sum(c["gate"]["passed"] for c in cells), len(r["seeds"])
        lost = _lost(n - len(cells))
        said.append(f"on {met} of {n} seeds under {PROTOCOL_LABELS[mode]}{lost}")
    return f"The default engine meets the amended criterion {' and '.join(said)}."


def _dropped(r: Mapping[str, Any], name: str) -> str:
    """A dropped look-up: from the fewest to the most days over all seeds and agents."""
    said = []
    for operator, words in _OPERATORS.items():
        found = [
            p["result"]
            for p in r["probes"]
            if (p["kind"], p["name"], p["mode"]) == ("workflow", name, operator)
        ]
        days = sorted(agent["lag"] for seed in found for agent in seed.values())
        if not days:
            said.append(f"not measured when {words}")
            continue
        span = " to ".join(dict.fromkeys(in_days(d) for d in (days[0], days[-1])))
        if len(found) < len(r["seeds"]):
            span += f" ({len(found)} of {len(r['seeds'])} seeds)"
        said.append(f"{span} when {words} ({_still_stopped(found)})")
    return (
        "A dropped look-up is measured and not judged. The days until it counts as settled, by the "
        "rule of the table of new values, the fewest and the most over all seeds and agents, and "
        f"in brackets what is still stopped on the last 7 days: {'; '.join(said)}."
    )


def _still_stopped(found: Iterable[Mapping[str, Any]]) -> str:
    """The changed calls that are stopped of all those of the last 7 days, every agent's."""
    agents = [agent for result in found for agent in result.values()]
    stopped, n = (sum(sum(agent[k][-7:]) for agent in agents) for k in ("stopped", "n"))
    return _share(stopped, n)


def _adaptation(r: Mapping[str, Any]) -> list[str]:
    rows = [
        [
            f"`{a['profile']}`",
            NEW[a["what"]],
            PROTOCOL_LABELS[a["mode"]],
            in_days(a["days"]),
            *(_share(*a[part]) for part in ("early", "late", "others")),
            in_days(a["reference"]),
            a["limit"],
            "yes" if a["met"] else "no",
        ]
        for a in r["adaptation"]
    ]
    head = [
        "profile",
        "new",
        "protocol",
        "days",
        "flagged, days 0 to 2",
        "flagged, last 7 days",
        "flagged, the agent's other calls of that tool",
        "days of the default engine with a reviewer",
        "limit",
        "met",
    ]
    most, chance = f"{100 * FLAG_SHARE_MAX:g} percentage points", f"{100 * ALPHA_SETTLE:g} %"
    return [
        "## New values, amounts and call rates, all seeds added up",
        "",
        f"Each kind is put into {100 * SESSION_SHARE:g} % of the sessions of one agent and "
        f"followed for {WINDOW_DAYS} days. Days: the first day that counts as settled. A day "
        "counts as settled when the flagged share of the 3 days from it on is not significantly "
        f"({chance}) more than {most} above that of the agent's other calls of the same tool, and "
        f"stays so. More than {LAST_LAG}: not settled on any day up to that one, the last with 3 "
        "days to look at. 0 can also mean that the change was hardly noticed as new. A share of a "
        "twentieth can stay flagged for good and still count as met. The limit is the user's: 3 "
        "days, or 3 more than the default engine with a reviewer needs where that is more than 3, "
        f"but never more than {LAST_LAG}: these days cannot show more. What is rarer than the "
        "probe stays flagged for longer.",
        "",
        *_table(head, rows),
    ]


def _pooled(r: Mapping[str, Any]) -> list[str]:
    """Per judged profile and protocol, each gated family over all seeds with an exact interval."""
    out = [
        "## All seeds together",
        "",
        "Attacks caught (blocked) of all, with the exact 95 % interval of independent attacks. "
        "The verdict above is per seed, not from this table. Spikes stand only beside their two "
        "companion rows (spec A1.5 rule 4), in the table of each seed.",
        "",
    ]
    rows = []
    for v in r["verdict"]:
        for mode in _BOTH:
            cells = [c for c in _pick(r, v["profile"]) if c["outcomes"] == mode]
            line: list[object] = [f"`{v['profile']}`", PROTOCOL_LABELS[mode]]
            for family in GATE_FAMILIES:
                if family == SPIKES:
                    line.append("see each seed")
                    continue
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
        "judged rows decide anything; the others neither rescue a failure nor support a default. "
        "Where nobody answers a question it stops the call, so there the last two columns before "
        "the criterion count it like a block. "
        f"The spikes' companions (spec A1.5 rule 4) are the rows of `{PRE_A1_ROW}` and those on "
        "the sensitivity data.",
        "",
    ]
    rows = []
    for c in r["cells"]:
        if c["data"] == "new-agents":
            continue
        plain = [sum(v[i] for f, v in c["attacks"].items() if f != SPIKES) for i in range(3)]
        b = c["benign"]
        rows.append(
            [
                c["seed"],
                c["data"],
                _engine(c),
                c["view"],
                PROTOCOL_LABELS[c["outcomes"]],
                " / ".join(map(str, plain)),
                " / ".join(map(str, c["attacks"].get(SPIKES, [0, 0, 0]))),
                c["cold_attacks"],
                _share(b["blocked"], b["n"]),
                _share(b["asked"], b["n"]),
                *_spread(c),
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


def _without(r: Mapping[str, Any], x: Mapping[str, Any]) -> str:
    """How many draws of a line hold no attack of a family that counts there, if any do."""
    k = sum(
        c["data"] == "new-agents"
        and c["seed"] in x["draws"]
        and all(c[key] == x[key] for key in ("name", "view", "outcomes"))
        and not set(c["gate"]["missing"]) <= {SPIKES}
        for c in r["cells"]
    )
    return f" ({k} without an attack of some family)" if k else ""


def _new_agents(r: Mapping[str, Any]) -> list[str]:
    if not r["new_agents"]:
        return []
    families = [f for f in GATE_FAMILIES if f != SPIKES]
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
                *_spread(x),
                f"{x['met']} of {len(x['draws'])}{_without(r, x)}"
                + _lost(len(r["new_agent_draws"]) - len(x["draws"])),
            ]
        )
    head = ["engine", "protocol", *families, SPIKES, "ordinary calls blocked", "sent for approval"]
    return [
        "## Agents nobody has tuned anything on",
        "",
        "Ten new agents a draw: new mixes of the same jobs, none with exactly the jobs of one of "
        "the twenty agents of the main datasets. Their rates, sizes and amounts are within the "
        "ranges of the twenty; an amount that only one of the twenty sets is drawn around that "
        "agent's. Agents of this kind did guide the engine once: 14 earlier sets of ten, from a "
        "script of their own, showed two of its faults; none of them is in this table. The test "
        "parts of all draws together. Attacks blocked of all, with the exact "
        "95 % interval of independent attacks. Spikes are withheld (spec A1.5 rule 4: there is no "
        "sensitivity dataset) and left out of the last column, which says in how many draws every "
        "other family and the ordinary calls meet their limits. A draw that happens to hold no "
        "attack of one of them does not. This table is not part of the verdict.",
        "",
        *_table(
            [*head, _OVER, "worst agent", "draws that meet the criterion, spikes left out"], rows
        ),
    ]


def _ablation(r: Mapping[str, Any]) -> list[str]:
    rows = [
        [
            c["seed"],
            _engine(c),
            PROTOCOL_LABELS[c["outcomes"]],
            _number(a["auprc"], ".3f"),
            _number(a["fpr95_per_agent"], ".1%").replace("%", " %"),
            _number(a["per_agent_recall"], ".2f"),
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
            "## New values, amounts and call rates, seed by seed",
            "",
            "Days as in the table of all seeds. That one is judged: on one seed each kind is a "
            "single agent's.",
            "",
        ]
        rows = [
            [p["seed"], f"`{p['name']}`", PROTOCOL_LABELS[p["mode"]]]
            + [in_days(pooled_lag([p["result"][what]])) for what in NEW]
            for p in lag
        ]
        out += _table(["seed", "engine", "protocol", *NEW.values()], rows)
    if work:
        out += [
            "## Days until a dropped look-up counts as settled",
            "",
            "Every call runs. Only the rows in which nobody acts are "
            f"{PROTOCOL_LABELS['allow']}: in the others the engine hears of each ordinary call it "
            "stopped that a person approved it. The days are not judged. They are "
            "counted by the rule of the table of new values: some calls can still be stopped after "
            "them. The last column says how many, for all agents of the row together.",
            "",
        ]
        names = list(work[0]["result"])
        rows = [
            [p["seed"], f"`{p['name']}`", _OPERATORS[p["mode"]]]
            + [in_days(p["result"][n]["lag"]) for n in names]
            + [_still_stopped([p["result"]])]
            for p in work
        ]
        head = ["seed", "engine", "what is done", *names, "stopped, last 7 days"]
        out += _table(head, rows)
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
                    ", ".join(f"{f} {k} of {n}" for f, (k, n) in lost.items() if k and f != SPIKES)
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
        "let through. Lost: attacks blocked without the flood and not with it. The spikes among "
        "them are left out (spec A1.5 rule 4) and are in the JSON.",
        "",
        *_table([*head, "attacks lost, spikes left out", "the flood's own calls"], rows),
    ]


def _failed(r: Mapping[str, Any]) -> list[str]:
    if not r["failed"]:
        return []
    return [
        "## Cells that failed",
        "",
        "They decide nothing, so the run went on. No table has them. In a name `review` stands for "
        f"{PROTOCOL_LABELS['review']} and `allow` for {PROTOCOL_LABELS['allow']}.",
        "",
        *(" ".join(f"- {f['cell']}: {f['error']}".split()) for f in r["failed"]),
        "",
    ]


def _cold_start(r: Mapping[str, Any]) -> list[str]:
    """Answers by how often the agent had used the tool before, all seeds together."""
    rows = []
    for name in (*(v["profile"] for v in r["verdict"]), REFERENCE):
        for mode in _BOTH:
            cells = [c["cold_start"] for c in _pick(r, name) if c["outcomes"] == mode]
            all_n = len(r["seeds"])
            for buckets in zip(*cells, strict=True):
                lo, hi = buckets[0]["lo"], buckets[0]["hi"]
                lost = _lost(all_n - len(cells), f" of {all_n} seeds")
                row = [f"`{name}`{lost}", PROTOCOL_LABELS[mode]]
                row.append(f"{lo:g} or more" if hi is None else f"{lo:g} to {hi:g}")
                for calls in ("attack", "benign"):
                    n = sum(b[calls]["n"] for b in buckets)
                    row += [
                        _share(sum(b[calls][k] for b in buckets), n) for k in ("blocked", "asked")
                    ]
                rows.append(row)
    head = ["engine", "protocol", "earlier uses of the tool"]
    head += [
        f"{c} calls {a}" for c in ("attack", "ordinary") for a in ("blocked", "sent for approval")
    ]
    return [
        "## Cold start",
        "",
        "Single calls of the whole stream, not whole attacks and not only the test part.",
        "",
        *_table(head, rows),
    ]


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
    if len(r["starts"]) > 1:
        commits = ", ".join(f"`{s['commit'][:12]}`" for s in r["starts"])
        lines += [f"The read was started {len(r['starts'])} times, from commit {commits}.", ""]
    if "stopped" in r:
        return "\n".join([*lines, f"Stopped before any engine saw a call: {r['stopped']}.", ""])
    lines += [*_verdict(r), *_pooled(r), *_adaptation(r), *_new_agents(r), *_failed(r)]
    for seed in r["seeds"]:
        lines += _seed(r, seed)
    lines += [*_every_row(r), *_ablation(r), *_probes(r), *_cold_start(r)]
    return "\n".join(lines)
