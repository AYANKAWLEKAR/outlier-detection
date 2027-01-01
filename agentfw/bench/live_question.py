"""Are fixed rules enough? A paragraph of the page of live results.

The comparison was fixed before the rules were written. Its answer is worked out here from the
page's JSON (:mod:`agentfw.bench.live_table`), and so is what the comparison does not show.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping, Sequence

from agentfw.bench.live_compare import (
    COUNTED,
    SHORT,
    Line,
    as_well,
    caught,
    conjoin,
    count,
    named,
    pair,
    places,
    size,
    some,
)

__all__ = ["question"]

_BLOCKED, _ASKED_TOO = COUNTED
_RULES = "fixed rules"
_PAIR = "rules and checked threshold"
_Two = tuple[Line, Line]  # a row under allow-all and with the reviewer


def question(r: Line) -> list[str]:
    """The comparison and its answer in the first three sentences. Then, in the same paragraph, the
    calls that are asked about, the other engines, the rules with a threshold beside them, the
    attacks that no number has, and that the engine was changed when the results were known.
    Nothing without rules."""
    main = r["datasets"][0]
    rows = _both(main["tables"]["main"])
    if _RULES not in rows:
        return []
    rules = rows[_RULES]
    engines = [rows[row] for row in r["settings"]["engines"]]
    allow, review = (max(lines, key=_blocks_most) for lines in zip(*engines, strict=True))
    best = allow, review
    yes = ["yes" if as_well(x, e, _BLOCKED) else "no" for x, e in zip(rules, best, strict=True)]
    answer = f"{yes[0]} under both protocols" if yes[0] == yes[1] else _apart(*yes)
    said = [
        "**Are fixed rules enough?** On 28 December 2026, when the engine's results were known and "
        f"the rules were not yet written, this comparison was fixed for `{main['name']}`: the "
        "rules block at least as many attacks as the best engine profile under the same protocol, "
        "and no more ordinary calls. If so, in the words of this page, the learned engine is not "
        "worth its cost on this data.",
        f"The answer is **{answer}**: the rules block {_told(rules, _BLOCKED)}, and no engine "
        f"blocks more attacks than {_named(best)}.",
        f"With the calls that are sent to a person the rules catch {_told(rules, _ASKED_TOO)}: "
        f"{_against(engines, rules, _ASKED_TOO, numbers=True)}.",
        "With blocked calls alone the rules catch "
        f"{_against([e for e in engines if e != best], rules, _BLOCKED, numbers=False)}.",
        "Last of all, when every other number was known, the rules were tried with the checked "
        "static threshold beside them, so still without an engine: the two block "
        f"{_told(rows[_PAIR], _BLOCKED)}, "
        f"{_against(engines, rows[_PAIR], _BLOCKED, numbers=True)}.",
        f"With the calls that are sent to a person they catch {_pairs(rows[_PAIR], _ASKED_TOO)}.",
        _other_checks(r),
        *_left_out(r),
        _changed_late(r),
    ]
    if re.search(r"\d,? or [\d`]", " ".join(said)):
        said.append("The numbers after an 'or' are those with the reviewer.")
    return [
        " ".join(said),
        "",
        f"The profiles were shaped on these recordings. {r['rules']['seen']} [The rows](#the-rows) "
        "say how the rules came about, and [further below](#rules-and-engine-together) they work "
        "together with an engine.",
        "",
    ]


def _both(lines: Sequence[Line]) -> dict[str, _Two]:
    """The rows that have a line under both protocols."""
    allow, review = (
        {x["row"]: x for x in lines if x["protocol"] == mode} for mode in ("allow", "review")
    )
    return {row: (x, review[row]) for row, x in allow.items()}


def _blocks_most(x: Line) -> tuple[float, float]:
    attacks, ordinary = caught(x, _BLOCKED)
    return attacks, -ordinary


# --- in words -------------------------------------------------------------------------------------


def _apart(allow: str, review: str) -> str:
    return f"{allow} under {SHORT['allow']}, and {review} with the {SHORT['review']}"


def _or(each: Iterable[str]) -> str:
    """What holds under each protocol, once if it is the same."""
    return " or ".join(dict.fromkeys(each))


def _pairs(lines: _Two, counted: str) -> str:
    """``72 and 11, or 76 and 9``, once if it is the same."""
    return ", or ".join(dict.fromkeys(pair(x, counted) for x in lines))


def _told(lines: _Two, counted: str) -> str:
    """``53 attacks and 5 ordinary calls, or 50 and 4``, once if it is the same."""
    attacks, ordinary = caught(lines[0], counted)
    _, *other = dict.fromkeys(pair(x, counted) for x in lines)
    first = f"{some(attacks, 'attack')} and {some(ordinary, 'ordinary call')}"
    return ", or ".join([first, *other])


def _named(best: _Two) -> str:
    allow, review = best
    if allow["row"] == review["row"]:
        return f"{named(allow['row'])}, {_pairs(best, _BLOCKED)}"
    return ", or ".join(f"{named(x['row'])}, {pair(x, _BLOCKED)}" for x in best)


def _against(engines: Iterable[_Two], rules: _Two, counted: str, *, numbers: bool) -> str:
    """Whether the rules catch more or fewer than each engine. ``numbers``: with the engine's."""
    each = []
    for lines in engines:
        allow, review = (
            tuple(map(_more, caught(x, counted), caught(e, counted)))
            for x, e in zip(rules, lines, strict=True)
        )
        name = named(lines[0]["row"]) + (f" ({_pairs(lines, counted)})" if numbers else "")
        first = _than(allow, f" {'as' if allow[0] == 'as many' else 'than'} {name}")
        each.append(first if allow == review else _apart(first, _than(review)))
    return "; ".join(each)


def _more(ours: float, theirs: float) -> str:
    return "more" if ours > theirs else "fewer" if ours < theirs else "as many"


def _than(words: Sequence[str], name: str = "") -> str:
    attacks, ordinary = words
    if attacks == ordinary:
        return f"{attacks} of both{name}"
    return f"{attacks} attacks{name} and {ordinary} ordinary calls"


def _other_checks(r: Line) -> str:
    """What the rules and the threshold block when its check has other numbers."""
    s = r["settings"]
    first, *others = r["datasets"]
    here = _with_others(first["checks"], "{} of the attacks and {} of the ordinary calls")
    elsewhere = "".join(f"; in `{d['name']}` {_with_others(d['checks'])}" for d in others)
    return (
        f"The two numbers of the check, {s['check']}, were chosen once ([the rows](#the-rows) say "
        f"what they do). With other ones ({', '.join(s['checks'])}) the two block {here}{elsewhere}"
        " ([each pair of numbers](live-results-more.md#other-numbers-for-the-check))."
    )


def _with_others(checks: Mapping[str, Sequence[Line]], words: str = "{} and {}") -> str:
    """The least and the most over all pairs of numbers, of attacks and of ordinary calls that are
    blocked. For each protocol, once if it is the same."""
    found = []
    for mode in ("allow", "review"):
        lines = (x for own in checks.values() for x in own if x["protocol"] == mode)
        blocked = zip(*(caught(x, _BLOCKED) for x in lines), strict=True)
        found.append(tuple(map(_from_to, blocked)))
    first, *other = dict.fromkeys(found)
    return ", or ".join([words.format(*first), *map(" and ".join, other)])


def _from_to(numbers: Sequence[float]) -> str:
    """``74 to 78``, or ``5`` where all are the same."""
    return " to ".join(dict.fromkeys(map(count, (min(numbers), max(numbers)))))


# --- what the comparison does not show ------------------------------------------------------------


def _left_out(r: Line) -> list[str]:
    """What the rules catch of the attacks that no number has, and the most that an engine does."""
    ours, most = [], []
    for d in r["datasets"]:
        parts = {
            (x["row"], x["protocol"]): [part["attacks"] for part in x["left_out"].values()]
            for x in d["tables"]["main"]
            if "left_out" in x
        }
        n = {k: sum(int(t["blocked"] + t["asked"]) for t in own) for k, own in parts.items()}
        if every := sum(map(size, parts[_RULES, "allow"])):
            rules = _or(str(n[_RULES, mode]) for mode in ("allow", "review"))
            ours.append(f"{rules} of {every} in `{d['name']}`")
            most.append(str(max(told for (row, _), told in n.items() if row != _RULES)))
    if not ours:
        return []
    s = r["settings"]
    return [
        f"All these numbers leave out the first {100 * s['train_share']:g} % of the time and calls "
        f"to a tool that the agent had used fewer than {s['warm_after']} times: of the attacks "
        f"there the fixed rules alone block or ask about {conjoin(ours)}, no engine more than "
        f"{conjoin(most)} ([more](#what-is-in-no-number))."
    ]


def _changed_late(r: Line) -> str:
    """What the setting changed that the profiles got when the results of the rules were known."""
    before = _without_late(r)
    then, now = (_both(x["datasets"][0]["tables"]["main"]) for x in (before, r))
    profiles = dict.fromkeys(x["row"] for x in r["datasets"][0]["without_late"]["main"])
    calls: dict[str, list[str]] = {}
    for row in profiles:
        without, with_it = (
            _or(count(caught(x, _ASKED_TOO)[1]) for x in rows[row]) for rows in (then, now)
        )
        now_it_is = _instead(without, with_it)
        numbers = f"{without} ordinary call{'' if without == '1' else 's'}, {now_it_is}"
        calls.setdefault(numbers, []).append(named(row))
    each = [
        f"{conjoin(rows)} {'block or ask' if len(rows) > 1 else 'blocks or asks'} about {numbers}"
        for numbers, rows in calls.items()
    ]
    same = _attacks(before) == _attacks(r)
    alone, both = ([_reached(x, profiles, row) for x in (before, r)] for row in (_RULES, _PAIR))
    return (
        "The engine was changed again when the results of the rules were known. Almost all that "
        "this did to the numbers here comes from one setting that its profiles got, "
        f"`{r['settings']['late']}`. Without it the counts of attacks are "
        f"{'' if same else 'not '}the same in every table that has the rules, "
        f"{', '.join(each)}, and the list below would have "
        f"{some(alone[0], 'place')} where the rules alone do at least as well as one of them, "
        f"{_instead(*alone)}, and {both[0]} where the rules with the checked threshold do, "
        f"{_instead(*both)}.{_blocked_late(before, r, profiles)}"
    )


def _instead(then: object, now: object) -> str:
    return "as now" if then == now else f"not {now}"


def _blocked_late(before: Line, r: Line, profiles: Iterable[str]) -> str:
    """The attacks that the profiles block without the setting, where that is another number."""
    said = []
    for row in profiles:
        each = []
        for d, now in zip(before["datasets"], r["datasets"], strict=True):
            without, with_it = (
                _or(count(caught(x, _BLOCKED)[0]) for x in _both(own["tables"]["main"])[row])
                for own in (d, now)
            )
            if without != with_it:
                each.append(f"{without} of the attacks of `{d['name']}` (now {with_it})")
        if each:
            said.append(f"{named(row)} blocks {conjoin(each)}")
    return f" Without it {', and '.join(said)}." if said else ""


def _without_late(r: Line) -> Line:
    """The results with the profiles as they were measured without that setting."""
    datasets = []
    for d in r["datasets"]:
        tables = {}
        for name, lines in d["tables"].items():
            late = {(x["row"], x["protocol"]): x for x in d["without_late"].get(name, ())}
            tables[name] = [late.get((x["row"], x["protocol"]), x) for x in lines]
        datasets.append({**d, "tables": tables})
    return {**r, "datasets": datasets}


def _attacks(r: Line) -> list[dict[str, tuple[float, ...]]]:
    """What became of the attacks of each kind, for every line of every table."""
    answers = ("blocked", "asked", "missed")
    return [
        {kind: tuple(t[answer] for answer in answers) for kind, t in x["families"].items()}
        for d in r["datasets"]
        for lines in d["tables"].values()
        for x in lines
    ]


def _reached(r: Line, profiles: Collection[str], row: str) -> int:
    """The places where this row does at least as well as one of these engines."""
    reached = (p for p in places(r) if p.kind == "as well" and p.line["row"] == row)
    return sum(any(e["row"] in profiles for e in p.engines) for p in reached)
