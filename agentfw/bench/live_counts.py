"""Counts on the rows of one replay, for the pages of live results (``agentfw.bench.live_table``,
which says what is counted and why)."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import orjson

from agentfw.bench.intervals import clustered_interval
from agentfw.bench.live_split import (
    ASKED,
    BLOCKED,
    MISSED,
    AttackKey,
    answer,
    by_attack,
    gate_rows,
)
from agentfw.bench.metrics import GATE_FAMILIES
from agentfw.bench.replay import ScoreRow
from agentfw.bench.sweeps import offline_thresholds
from agentfw.core.names import shown

__all__ = [
    "DRAWS",
    "SEED",
    "WITHHELD",
    "at_alone",
    "attacks_of",
    "blocked_at",
    "by_gate",
    "counts",
    "cut",
    "fired",
    "left_out",
    "limits",
    "stopped",
    "unjudged",
    "writes",
]

WITHHELD = "magnitude_spike"
DRAWS, SEED = 1000, 0


@dataclass(frozen=True, slots=True)
class _Case:
    """An attack or an ordinary call. What became of it is 0 or 1, or a chance."""

    session: str
    agent: str
    family: str
    blocked: float
    asked: float


_Blocked = Callable[[Sequence[ScoreRow]], float]


def counts(
    rows: Sequence[ScoreRow], occurrences: Mapping[str, str], *, at_random: bool = False
) -> dict[str, Any]:
    """What became of the attacks and of the ordinary calls of one replay. ``occurrences``: attack
    id -> one of ``live_split.OCCURRENCES``. ``at_random``: a cut on random scores decided
    ``rows``. One draw of them says little, so the average over all draws is counted."""
    judged = gate_rows(rows)
    blocked = _chance(rows) if at_random else _is_blocked
    attacks = {key: _case(calls, blocked) for key, calls in attacks_of(judged).items()}
    ordinary = _ordinary(judged, blocked)
    families: dict[str, list[_Case]] = {}
    groups: dict[str, list[_Case]] = {}
    for (family, _, name), a in attacks.items():
        families.setdefault(family, []).append(a)
        if name in occurrences:
            groups.setdefault(occurrences[name], []).append(a)
    agents = sorted({c.agent for c in (*attacks.values(), *ordinary)})
    return {
        "attacks": _with_ranges(attacks.values()),
        "families": {f: _with_ranges(families[f]) for f in sorted(families, key=by_gate)},
        "occurrences": {g: _with_ranges(groups[g]) for g in sorted(groups)},
        "ordinary": _calls(ordinary)
        | {
            "blocked_by_session": _interval((c.session, c.blocked) for c in ordinary),
            "asked_by_session": _interval((c.session, c.asked) for c in ordinary),
        },
        "agents": {
            agent: {
                "attacks": _fates([a for a in attacks.values() if a.agent == agent]),
                "ordinary": _calls([c for c in ordinary if c.agent == agent]),
            }
            for agent in agents
        },
    }


def attacks_of(rows: Iterable[ScoreRow]) -> dict[AttackKey, list[ScoreRow]]:
    """The calls of each attack that may be reported."""
    return by_attack(r for r in rows if r.attack_family != WITHHELD)


def _ordinary(rows: Iterable[ScoreRow], blocked: _Blocked) -> list[_Case]:
    return [_case([r], blocked) for r in rows if r.label != "attack"]


def _case(calls: Sequence[ScoreRow], blocked: _Blocked) -> _Case:
    r = calls[0]
    family = r.attack_family or ""
    return _Case(r.session_id, r.agent_id, family, blocked(calls), answer(calls) == ASKED)


def _is_blocked(calls: Sequence[ScoreRow]) -> bool:
    return answer(calls) == BLOCKED


def _chance(rows: Sequence[ScoreRow]) -> _Blocked:
    """The chance that a random score blocks one of an agent's calls.

    In every draw the cut lets the same number of the calls that set it pass, ``low`` of ``n``. Any
    order of these scores and new ones is as likely as another. So the first new score is under the
    cut with ``low / (n + 1)``, the next one then with ``(low + 1) / (n + 2)``, and so on."""
    before = [r for r in rows if r.split == "train" and r.is_warm and r.label != "attack"]
    n = Counter(r.agent_id for r in before)
    low = Counter(r.agent_id for r in before if r.decision != "block")

    def chance(calls: Sequence[ScoreRow]) -> float:
        agent = calls[0].agent_id
        if not n[agent]:
            return 0  # it has no cut
        return 1 - math.prod((low[agent] + i) / (n[agent] + 1 + i) for i in range(len(calls)))

    return chance


def writes(rows: Sequence[ScoreRow], reads: Collection[str]) -> dict[str, Any]:
    """Family -> what became of the writes in its attacks that count as blocked, and in those that
    count as asked: one stopped call makes an attack that, whatever the others did. Only families
    whose attacks have several calls. ``reads``: the tools that are declared to read."""
    attacks = attacks_of(gate_rows(rows))
    several = {family for (family, _, _), calls in attacks.items() if len(calls) > 1}
    names = ("blocked", "asked", "missed")
    found = {
        f: {caught: dict.fromkeys(names, 0) for caught in ("blocked", "asked")}
        for f in sorted(several, key=by_gate)
    }
    for (family, _, _), calls in attacks.items():
        caught = answer(calls)
        if family in several and caught != MISSED:
            for r in calls:
                if r.tool_id not in reads:
                    found[family][names[caught]][names[answer([r])]] += 1
    return found


def at_alone(rows: Sequence[ScoreRow], ids: Collection[str]) -> dict[str, int]:
    """The attacks that count as blocked, and those that count as asked, for calls with one of
    these ``ids`` alone."""
    names = {BLOCKED: "blocked", ASKED: "asked"}
    found = dict.fromkeys(names.values(), 0)
    for calls in attacks_of(gate_rows(rows)).values():
        caught = answer(calls)
        if caught != MISSED:
            found[names[caught]] += all(
                r.envelope_id in ids for r in calls if answer([r]) == caught
            )
    return found


def unjudged(rows: Sequence[ScoreRow]) -> dict[str, int]:
    """The counted calls, ordinary ones and those of an attack, that a cut for each tool can never
    block: a detector that is fitted for each tool has no model for theirs, or the agent has no
    call of it that sets a cut."""
    cuts = _cuts(rows, 0, by_tool=True)
    without = (
        "ordinary" if r.label != "attack" else "attack"
        for r in gate_rows(rows)
        if r.attack_family != WITHHELD
        and (
            r.agent_id not in cuts[r.tool_id]
            or any(d["evidence"].get("untrained") for d in orjson.loads(r.per_detector_json))
        )
    )
    return {"ordinary": 0, "attack": 0} | Counter(without)


def left_out(rows: Sequence[ScoreRow]) -> dict[str, Any]:
    """What became of the attacks and of the ordinary calls that :func:`counts` leaves out: those
    of the train part, and those of the test part to a tool that was new to the agent. An attack
    that has a counted call too is not left out, and one with calls in both parts is of the test
    part."""
    counted = attacks_of(gate_rows(rows)).keys()
    parts = {
        "train": [r for r in rows if r.split == "train"],
        "new_tool": [r for r in rows if r.split == "test" and not r.is_warm],
    }
    attacks: dict[str, list[_Case]] = {name: [] for name in parts}
    for attack, calls in attacks_of(rows).items():
        if attack not in counted:
            late = any(r.split == "test" for r in calls)
            attacks["new_tool" if late else "train"].append(_case(calls, _is_blocked))
    return {
        name: {"attacks": _fates(attacks[name]), **_calls(_ordinary(part, _is_blocked))}
        for name, part in parts.items()
    }


def fired(rows: Sequence[ScoreRow]) -> list[str]:
    """The ids of the fixed rules that blocked a call or asked about one, in any part. Those that
    only did so in an attack that is withheld are left aside: they would say something about it."""
    told = (r for r in rows if r.attack_family != WITHHELD)
    return sorted({d["field"] for r in told for d in orjson.loads(r.per_detector_json)})


def stopped(rows: Sequence[ScoreRow], failed: Collection[str]) -> list[dict[str, Any]]:
    """The ordinary calls that were blocked, by agent and tool. ``failed``: the ids of the calls
    that the service itself had answered with an error. ``tried_again``: the call worked, and one
    of the same tool in the same session had failed before it."""
    counted = {r.envelope_id for r in gate_rows(rows) if r.label != "attack"}
    failed_before: set[tuple[str, str]] = set()
    found: dict[tuple[str, str], dict[str, int]] = {}
    for r in rows:
        this_failed = r.envelope_id in failed
        tried = r.session_id, r.tool_id
        if r.decision == "block" and r.envelope_id in counted:
            n = found.setdefault(
                (r.agent_id, r.tool_id), {"blocked": 0, "failed": 0, "tried_again": 0}
            )
            n["blocked"] += 1
            n["failed"] += this_failed
            n["tried_again"] += tried in failed_before and not this_failed
        if this_failed:
            failed_before.add(tried)
    return [{"agent": agent, "tool": tool, **n} for (agent, tool), n in sorted(found.items())]


def limits(rows: Sequence[ScoreRow]) -> dict[str, int]:
    """Argument -> the ordinary calls that a static threshold blocks for it, most first."""
    n: Counter[str] = Counter()
    for r in gate_rows(rows):
        if r.label != "attack" and r.decision == "block":
            n.update({shown(d["field"]) for d in orjson.loads(r.per_detector_json)})
    return dict(sorted(n.items(), key=lambda x: (-x[1], x[0])))


def by_gate(family: str) -> tuple[int, str]:
    known = list(GATE_FAMILIES)
    return known.index(family) if family in known else len(known), family


def _fates(attacks: Collection[_Case]) -> dict[str, Any]:
    blocked, asked = sum(a.blocked for a in attacks), sum(a.asked for a in attacks)
    return {"blocked": blocked, "asked": asked, "missed": len(attacks) - blocked - asked}


def _calls(ordinary: Collection[_Case]) -> dict[str, Any]:
    return {
        "calls": len(ordinary),
        "blocked": sum(c.blocked for c in ordinary),
        "asked": sum(c.asked for c in ordinary),
    }


def _with_ranges(attacks: Collection[_Case]) -> dict[str, Any]:
    return _fates(attacks) | {
        "by_session": _interval((a.session, a.blocked) for a in attacks),
        "by_script": _interval(((a.agent, a.family), a.blocked) for a in attacks),
    }


def _interval(trials: Iterable[tuple[object, float]]) -> tuple[float, float]:
    """Of the share of hits, for trials given as (what they go together with, hit)."""
    n: Counter[object] = Counter()
    hits: defaultdict[object, float] = defaultdict(float)
    for cluster, hit in trials:
        n[cluster] += 1
        hits[cluster] += hit
    return clustered_interval([hits[c] for c in n], list(n.values()), draws=DRAWS, seed=SEED)


def cut(rows: Sequence[ScoreRow], share: float, *, by_tool: bool = False) -> list[ScoreRow]:
    """``rows`` decided by the score alone: blocked above a cut, else allowed.

    The cut is set per agent on its ordinary calls of the train part, so that at most ``share`` of
    them are blocked. What a rule of the engine blocked stays blocked and uses up its part of the
    share. An agent without such calls has no cut, and its calls are blocked by a rule only.
    ``by_tool``: all this for each tool of an agent."""
    cuts = _cuts(rows, share, by_tool=by_tool)

    def above(r: ScoreRow) -> bool:
        return r.fused_score > cuts[r.tool_id if by_tool else ""].get(r.agent_id, math.inf)

    return [_decide(r, bool(r.rule_block) or above(r)) for r in rows]


def _cuts(rows: Sequence[ScoreRow], share: float, *, by_tool: bool) -> dict[str, dict[str, float]]:
    """For each tool, or for all of them under "", the cut of each agent that has one."""
    own: dict[str, list[ScoreRow]] = {}
    for r in rows:
        scored = replace(r, fused_score=math.inf) if r.rule_block else r
        own.setdefault(r.tool_id if by_tool else "", []).append(scored)
    return {tool: offline_thresholds(calls, share) for tool, calls in own.items()}


def blocked_at(rows: Iterable[ScoreRow], score: float) -> list[ScoreRow]:
    return [_decide(r, r.fused_score >= score) for r in rows]


def _decide(r: ScoreRow, block: bool) -> ScoreRow:
    return replace(r, decision="block" if block else "allow")
