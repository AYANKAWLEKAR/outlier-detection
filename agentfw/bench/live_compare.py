"""The pages of live results in words: where a simple alternative does as well as an engine.

Every number here, and every word that depends on one, comes from the JSON of the pages
(:mod:`agentfw.bench.live_table`). :mod:`agentfw.bench.live_table_report` puts them on a page.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple

from agentfw.bench.replay import PROTOCOL_LABELS

__all__ = [
    "COUNTED",
    "LABELS",
    "SHORT",
    "Line",
    "Place",
    "as_well",
    "caught",
    "conjoin",
    "count",
    "in_words",
    "limit",
    "listed",
    "missing",
    "named",
    "one_agent_alone",
    "pair",
    "places",
    "short_names",
    "size",
    "some",
    "where",
]

Line = Mapping[str, Any]

LABELS = {mode: PROTOCOL_LABELS[mode] for mode in ("allow", "review", "shadow")}
#: What a label is called in lists and sentences. :func:`short_names` has to stand before them.
SHORT = {"allow": "allow-all", "review": "reviewer", "shadow": "shadow first"}
#: The answers that count as caught. The second way was added after a trial with the fixed rules:
#: most of them ask, and the first way does not show what that catches.
COUNTED = {
    "only blocked calls count as caught": ("blocked",),
    "calls sent to a person count too": ("blocked", "asked"),
}


class Place(NamedTuple):
    """An alternative and the engines it is held against, in one table under one protocol."""

    counted: str
    kind: str  # "as well", "one agent" (as well for ``agent``, not in total) or "more" of both
    recording: str
    table: str
    protocol: str
    agent: str
    line: Line
    engines: Sequence[Line]


# --- small words ----------------------------------------------------------------------------------


def count(x: float) -> str:
    """A count, or an average."""
    return f"{x:,}" if isinstance(x, int) else f"{x:,.1f}"


def some(n: float, what: str) -> str:
    """``1 attack``, ``2 attacks``."""
    return f"{count(n)} {what}{'' if n == 1 else 's'}"


def size(t: Line) -> int:
    return int(round(t["blocked"] + t["asked"] + t["missed"]))


def conjoin(names: Iterable[str]) -> str:
    *most, last = names
    return f"{', '.join(most)} and {last}" if most else last


def named(row: str) -> str:
    """A row within a sentence."""
    return f"the {row}" if " " in row else f"`{row}`"


def short_names() -> str:
    each = (f'**{name}** stands for "{LABELS[mode]}"' for mode, name in SHORT.items())
    return f"In the text {conjoin(each)}."


def limit(r: Line) -> str:
    return f"{100 * r['settings']['budget']:g} %"


def where(r: Line, recording: str, table: str) -> str:
    apart = {
        "budget": f", a cut for at most {limit(r)} of ordinary calls",
        "look_first": ", the attacker looks first",
    }
    return f"`{recording}`{apart.get(table, '')}"


def missing(r: Line) -> dict[str, str]:
    """The rows that have no number, and why."""
    rows = r["settings"]["alternatives"].items()
    return {row: s["missing"] for row, s in rows if "missing" in s}


# --- where an alternative does as well ------------------------------------------------------------


def caught(x: Line, counted: str) -> tuple[float, float]:
    """The attacks and the ordinary calls that count as caught."""
    attacks, ordinary = (
        sum(x[part][answer] for answer in COUNTED[counted]) for part in ("attacks", "ordinary")
    )
    return attacks, ordinary


def pair(x: Line, counted: str) -> str:
    """``53 and 5``: its attacks and its ordinary calls."""
    return " and ".join(map(count, caught(x, counted)))


def as_well(x: Line, engine: Line, counted: str) -> bool:
    """At least as many attacks and no more ordinary calls. Never where nobody attacks."""
    attacks, ordinary = caught(x, counted)
    of_engine = caught(engine, counted)
    return size(x["attacks"]) > 0 and attacks >= of_engine[0] and ordinary <= of_engine[1]


def _rivals(r: Line) -> Iterator[tuple[str, str, str, Line, list[Line]]]:
    """For each recording, table and protocol, all by name: one simple alternative, the engines."""
    for d in r["datasets"]:
        for table, lines in d["tables"].items():
            # What never learns has no line in the shadow table: that of the main table holds.
            same = {x["row"]: x for x in (*d["tables"]["main"], *lines) if x["protocol"] == "both"}
            for protocol in LABELS:
                here = [x for x in lines if x["protocol"] == protocol]
                engines = [x for x in here if x["row"] in r["settings"]["engines"]]
                others = [x for x in here if x not in engines]
                for x in (*others, *same.values()) if engines else ():
                    yield d["name"], table, protocol, x, engines


def places(r: Line) -> Iterator[Place]:
    for counted in COUNTED:
        for recording, table, protocol, x, engines in _rivals(r):
            reached = [e for e in engines if as_well(x, e, counted)]
            ahead = [e for e in engines if e not in reached]
            more = [e for e in ahead if caught(x, counted)[0] > caught(e, counted)[0]]
            found = [("as well", "", x, reached), ("more", "", x, more)]
            for agent, own in x["agents"].items():
                alone: Line = {**x, **own}
                theirs: list[Line] = [{**e, **e["agents"][agent]} for e in ahead]
                equal = [e for e in theirs if as_well(alone, e, counted)]
                found.append(("one agent", agent, alone, equal))
            for kind, agent, line, beside in found:
                if beside:
                    yield Place(counted, kind, recording, table, protocol, agent, line, beside)


def _told(r: Line, p: Place) -> str:
    at = ", ".join(filter(None, (where(r, p.recording, p.table), p.agent, SHORT[p.protocol])))
    attacks, ordinary = map(count, caught(p.line, p.counted))
    each = [
        f"**{p.line['row']}** {attacks} of {some(size(p.line['attacks']), 'attack')} and "
        f"{ordinary} of {some(p.line['ordinary']['calls'], 'ordinary call')}",
        *(f"**{e['row']}** {pair(e, p.counted)}" for e in p.engines),
    ]
    return f"- {at}: {', '.join(each)}."


def _by_count(r: Line, found: Iterable[Place], kind: str) -> dict[str, list[str]]:
    lines: dict[str, list[str]] = {counted: [] for counted in COUNTED}
    for p in found:
        if p.kind == kind:
            lines[p.counted].append(_told(r, p))
    return lines


def one_agent_alone(r: Line) -> dict[str, list[str]]:
    """Every place where an alternative does as well for one agent, though not in total. The page
    has those of its main table, the JSON has them all."""
    return _by_count(r, places(r), "one agent")


def listed(r: Line, found: Iterable[Place], kind: str) -> list[str]:
    lines: list[str] = []
    for counted, said in _by_count(r, found, kind).items():
        lines += [f"If {counted}:", "", *said, ""] if said else [f"If {counted}: none.", ""]
    return lines


def in_words(r: Line, found: Sequence[Place]) -> list[str]:
    agents: dict[str, dict[str, set[str]]] = {}
    for p in found:
        if p.kind == "one agent":
            own = agents.setdefault(p.line["row"], {})
            own.setdefault(f"`{p.recording}`", set()).add(p.agent)
    alone = ", ".join(
        f"{row} ({'; '.join(f'{name}: {conjoin(sorted(own))}' for name, own in rest.items())})"
        for row, rest in agents.items()
    )
    lines = [
        "A simple alternative does at least as well as an engine where it catches at least as many "
        "attacks and no more ordinary calls. These are the places, all agents together.",
        "",
        *listed(r, found, "as well"),
        f"For one agent alone, though not for all together: {alone or 'none'} "
        "([those of the main table](#one-agent-alone)). A "
        "[second page](live-results-more.md#more-attacks-for-more-ordinary-calls) has the places "
        "where one catches more attacks, but more ordinary calls too.",
        "",
    ]
    if without := missing(r):
        rows = conjoin(f"{row} ({why})" for row, why in without.items())
        lines += [f"Not compared, because there are no numbers: {rows}.", ""]
    return lines
