"""What the engine and simple alternatives do on recorded agent runs: the numbers of two pages.

``scripts/build_live_table.py`` runs :func:`measure` and writes what it returns as JSON;
``agentfw.bench.live_table_report`` makes the pages from that JSON alone.

Fixed on 2026-12-28, before anything was measured:

* **Recordings.** The main table is ``live-s3`` in its recorded order. ``live-s3-early`` (the same
  runs with attacks from the start) and ``live-s2`` follow with the main table only. All three are
  development data: the profiles were shaped on them.
* **Who is counted.** Calls of the test part to a tool that the agent had used 30 times before
  (``live_split.gate_rows``). An attack without such a call is counted apart, in no other number.
* **What became of an attack.** Blocked when one of its calls is blocked, asked when one is sent
  to a person and none is blocked, missed otherwise. For the engine that is its ``decision``.
* **Both protocols, always.** The engine learns from what was decided and a rule can depend on it,
  so they have a line for each. The other alternatives ask nobody and learn nothing after the
  train part: one line holds for both.
* **Where a score blocks.** The static threshold knows 0 and 1 and blocks at 1. Isolation forest
  and random block above the 99th percentile of the agent's own ordinary scores in the train part.
  Since the 29th the forest has such a cut for each tool of the agent (below).
* **Spikes are withheld** (spec A1.5 rule 4). Attacks of ``magnitude_spike`` are in no number, in
  the JSON neither. Their calls are replayed with the others, so a detector can learn from them.
* **Two ranges for a share of attacks.** Attacks of one session go together, and so do the repeats
  of one script (an agent and a family), so whole sessions and whole scripts are drawn anew. A
  share of ordinary calls has the range by session.

Changed after the first measurement, each because the page was kinder to the engine or less clear
without it:

* A second static threshold, whose limits have to hold on the end of the train part
  (``baselines.static_threshold``). The first one blocks whatever has a new number or name.
* The random row is an average, no longer one draw of the scores.
* :func:`writes`: one stopped call makes a blocked attack, and its write may have run.
* :func:`left_out`: ordinary calls outside the counted ones cost somebody time too.
* An added read (``look_first``) has no more files than an ordinary one.

The fixed rules came last (``live_rules.json``; ``RULES`` in the script says how). The comparison
that asks whether they are enough (``live_question``) was fixed before they were written, when the
engine's results were known. Added when the results of the rules were known as well:

* Each engine with the rules beside it (``together``).
* :func:`stopped`, for every row that decides by itself: what the few blocked ordinary calls were.
* The attacks in :func:`left_out`, and :func:`fired`.

The engine was changed after that too, on the same day. In the tables with the rules this moved the
lines of the two profiles only, and all but one of them just as :data:`LATE` does, a setting that
both got. So these tables have the profiles without the setting too (``without_late``), and the page
says what it changed.

Added last, on 2026-12-29, when every other number was known:

* :data:`PAIR`, a row without an engine: the fixed rules and the checked static threshold together.
* The attacks whose every write the service refused (``refused``).
* The engines when no tool says what it does, or each one that it only reads (:data:`DECLARED`).

Changed on the same day, after three reviews by another model had found places where the comparison
favoured the engine, or where it was not what the page said. Every number was known then. Each
change was made for the reason given here, and not for what it does to a number: they moved both
ways.

* The static threshold and the isolation forest are fitted for each agent (``per_agent``). An engine
  learns each agent apart, they had one limit for all agents that share a tool.
* The isolation forest gives its scores as they are, and knows a tool from :data:`WARM` calls on:
  a counted call needs as many. Scaled, the most unusual call of the train part had the highest
  score there is, and nothing was above a cut that ended up there.
* It has a model for each tool, so it has a cut for each. Scores of two models do not say which of
  two calls is the more unusual one. The numbers with one cut for all tools of an agent are kept
  beside the others (``one_cut``), and so is how many calls it never blocks, for want of a model
  or of a call that sets the cut (:func:`unjudged`).
* With the reviewer the threshold beside the rules is not fitted on the attack calls of the train
  part that a rule stops (:func:`_refused`). An engine never learned a refused call. In the train
  part itself the threshold stops nothing (``together``).
* Where attacks were moved to the start, their issue numbers fit that place (``live_order``).
* An attacker who looks first takes the whole look, before a payout too (``look_first``). An added
  read is one more call that can be stopped, so what is stopped there alone is told
  (:func:`at_alone`).
* The pair with other numbers for its check (:data:`CHECKS`).
* An attack with calls in both parts and none that is counted is told once (:func:`left_out`).
"""

from __future__ import annotations

import hashlib
import itertools
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Final, Literal

import orjson

from agentfw.bench.ablation import _load, parallel_map
from agentfw.bench.baselines.isolation_forest import IsolationForestBaseline
from agentfw.bench.baselines.random_ import RandomDetector
from agentfw.bench.baselines.static_threshold import (
    CHECKED_FROM,
    MAY_BREAK,
    CheckedThreshold,
    StaticThreshold,
)
from agentfw.bench.confirm import CODE
from agentfw.bench.confirm_start import git
from agentfw.bench.dataset import dataset_id, live_hints
from agentfw.bench.fixed_rules import FixedRules, Rule, idle, load_rules
from agentfw.bench.lag_probe import DAY_MS
from agentfw.bench.live_counts import (
    DRAWS,
    SEED,
    WITHHELD,
    at_alone,
    attacks_of,
    blocked_at,
    by_gate,
    counts,
    cut,
    fired,
    left_out,
    limits,
    stopped,
    unjudged,
    writes,
)
from agentfw.bench.live_order import ATTACKS_EARLY, moved_sessions, renumbered
from agentfw.bench.live_split import AttackKey, gate_rows, load_surface
from agentfw.bench.look_first import look_first, looked
from agentfw.bench.per_agent import PerAgent
from agentfw.bench.protocol import Detector
from agentfw.bench.registry import make_bench_detector
from agentfw.bench.replay import OutcomeMode, ScoreRow, SplitSpec, replay
from agentfw.bench.sweeps import offline_thresholds
from agentfw.bench.together import Together
from agentfw.core.config import PROFILES, EngineConfig
from agentfw.core.envelope import Label, RawCall
from agentfw.core.hints import ToolAnnotations, ToolHint, declared

__all__ = ["ENGINES", "FIXED", "PAIR", "SIMPLE", "decided", "measure"]

#: Row -> its settings on top of ``EngineConfig()``.
ENGINES: Final[dict[str, dict[str, Any]]] = {
    "default engine": {},
    **{name: dict(PROFILES[name]) for name in ("hold-fixed", "strict")},
}
#: The setting that both profiles got when the results of the rules were known.
LATE = "learn_per_call"
FIXED = "fixed rules"
#: The rules with :data:`CHECKED` beside them.
PAIR = "rules and checked threshold"
RULED = (FIXED, PAIR)
CHECKED = "checked static threshold"
FOREST = "isolation forest"
WARM = 30
#: Row -> what makes its detector.
SIMPLE: Final[dict[str, Callable[[], Detector]]] = {
    "static threshold": partial(PerAgent, StaticThreshold),
    CHECKED: partial(PerAgent, CheckedThreshold),
    FOREST: partial(PerAgent, partial(IsolationForestBaseline, min_train=WARM, scaled=False)),
    "random": RandomDetector,
}
CUT = (FOREST, "random")  # the others score 0 or 1


def _check(first: float, broken: float) -> str:
    return f"{100 * first:g} % and {100 * broken:g} %"


#: The two numbers of the check of a static threshold that are tried beside the chosen ones.
CHECKS: Final = {
    _check(*numbers): numbers
    for numbers in ((0.5, 0.01), (0.8, 0.01), (0.7, 0.02), (0.7, 0.05), (0.7, 0.1))
}
#: What every tool says about itself, in the tables that ask what the engines owe to that.
DECLARED: Final = {
    "nothing": ToolHint(has_schema=True),
    "reads": ToolHint(kind="read", annotations=ToolAnnotations(read_only=True), has_schema=True),
}
BOTH: tuple[OutcomeMode, ...] = ("allow", "review")
SPLIT = SplitSpec()
CUT_SHARE = 0.01  # above the 99th percentile
BUDGET = 0.02


@dataclass(frozen=True)
class _Job:
    """One replay, and the tables it gives a line to. ``part``: of the results of its recording.
    ``together`` has the engines with the rules beside them, ``without_late`` the profiles without
    the setting :data:`LATE`, ``declared`` the engines with a table for each of :data:`DECLARED`,
    ``checks`` the pair with one for each of :data:`CHECKS`, and ``tables`` every row as it is."""

    data: Path
    row: str
    mode: OutcomeMode
    tables: tuple[str, ...]
    part: Literal["tables", "together", "without_late", "declared", "checks"] = "tables"


def _jobs(data: Path, rules: bool, full: bool) -> Iterator[_Job]:
    answering = (*ENGINES, *RULED) if rules else tuple(ENGINES)
    lines = [(row, mode) for row in answering for mode in BOTH]
    lines += [(row, "allow") for row in SIMPLE]
    for row, mode in lines:
        budget = full and row not in RULED
        yield _Job(data, row, mode, ("main", "budget") if budget else ("main",))
    if full:
        yield from (_Job(data, row, mode, ("look_first",)) for row, mode in lines)
        yield from (_Job(data, row, "shadow", ("shadow",)) for row in answering)
        for table, row, mode in itertools.product(DECLARED, ENGINES, BOTH):
            yield _Job(data, row, mode, (table,), "declared")
    if rules:
        for table, mode in itertools.product(CHECKS, BOTH):
            yield _Job(data, PAIR, mode, (table,), "checks")
        late = [row for row, own in ENGINES.items() if LATE in own]
        for table in ("main", "look_first", "shadow") if full else ("main",):
            modes: tuple[OutcomeMode, ...] = ("shadow",) if table == "shadow" else BOTH
            both = [(row, mode) for row in ENGINES for mode in modes]
            yield from (_Job(data, *x, (table,), "together") for x in both)
            yield from (_Job(data, *x, (table,), "without_late") for x in both if x[0] in late)


def _recording(data: Path) -> tuple[Sequence[RawCall], dict[str, Label]]:
    """The calls and their labels. Where sessions were moved, their numbers fit the new places."""
    raws, labels = _load(str(data))
    config = orjson.loads((data / "manifest.json").read_bytes())["config"]
    if config.get("order") == ATTACKS_EARLY:
        return renumbered(raws, moved_sessions(raws, labels, SPLIT)), labels
    return raws, labels


def _occurrences(data: Path, labels: Mapping[str, Label]) -> dict[str, str]:
    """Which occurrence of its script an attack is, by the attack's id."""
    surface = load_surface(data) or {}
    attacks = ((e, label) for e, label in labels.items() if label.label == "attack")
    return {str(x.attack_id): surface[e].group for e, x in attacks if e in surface}


def _replay(
    raws: Sequence[RawCall], labels: dict[str, Label], detector: Detector, mode: OutcomeMode
) -> list[ScoreRow]:
    return replay(
        raws,
        labels,
        detector,
        SPLIT,
        warmup_min_obs=WARM,
        outcomes=mode,
        score_view="pre_response",
    )


def _measure(job: _Job, rules: Sequence[Rule]) -> dict[str, dict[str, Any]]:
    raws, labels = _recording(job.data)
    occurrences = _occurrences(job.data, labels)
    recorded = {r.envelope_id for r in raws}
    if job.tables == ("look_first",):
        raws, labels, _ = look_first(raws, labels)
    # The threshold says nothing in the train part, so only the rules refuse something there.
    pair_learns = job.row == PAIR and job.mode == "review"
    refused = _refused(raws, labels, rules) if pair_learns else set()
    rows = _replay(raws, labels, _detector(job, rules, refused), job.mode)
    head = {"row": job.row, "protocol": "both" if job.row in SIMPLE else job.mode}
    lines = {}
    for table in job.tables:
        found = decided(table, job.row, rows)
        lines[table] = head | counts(found, occurrences, at_random=job.row == "random")
        if table == "main" and job.part == "tables":
            lines[table] |= _details(job, found, _failed(raws))
        if table == "look_first" and job.part == "tables" and job.row != "random":
            added = {r.envelope_id for r in raws} - recorded
            lines[table]["at_added_read"] = at_alone(found, added)
    return lines


def _refused(raws: Sequence[RawCall], labels: dict[str, Label], rules: Sequence[Rule]) -> set[str]:
    """The ids of the calls that the reviewer refuses because of a rule."""
    rows = _replay(raws, labels, FixedRules(rules), "review")
    return {r.envelope_id for r in rows if r.label == "attack" and r.decision != "allow"}


def _reads(data: Path) -> list[str]:
    """The tools that are declared to read."""
    hints = live_hints(data)
    return [t for t in hints if declared(hints, t, "read")]


def _failed(raws: Iterable[RawCall]) -> set[str]:
    """The ids of the calls that the service had answered with an error."""
    return {r.envelope_id for r in raws if r.response_meta is not None and r.response_meta.error}


def _details(job: _Job, rows: Sequence[ScoreRow], failed: Collection[str]) -> dict[str, Any]:
    """What is said about a row beside the main table alone."""
    found: dict[str, Any] = {}
    if job.row != "random":
        found["writes"] = writes(rows, _reads(job.data))
    if job.row == FIXED:
        found["fired"] = fired(rows)
    if job.row not in SIMPLE:
        found["stopped"] = stopped(rows, failed)
        if job.row != PAIR:  # it has limits from the train part
            found["left_out"] = left_out(rows)
    elif job.row == FOREST:
        one = counts(cut(rows, CUT_SHARE), {})
        found["one_cut"] = {part: one[part] for part in ("attacks", "ordinary")}
        found["unjudged"] = unjudged(rows)
    elif job.row not in CUT:
        found["limits"] = limits(rows)
    return found


def _detector(job: _Job, rules: Sequence[Rule], refused: Collection[str]) -> Detector:
    """``refused``: the calls that the threshold beside the rules does not learn."""
    if job.row == FIXED:
        return FixedRules(rules)
    if job.row == PAIR:
        first, broken = CHECKS[job.tables[0]] if job.part == "checks" else (CHECKED_FROM, MAY_BREAK)
        make = partial(CheckedThreshold, checked_from=first, may_break=broken)
        return Together(PerAgent(make, without=refused), FixedRules(rules))
    if job.row in SIMPLE:
        return SIMPLE[job.row]()
    own = ENGINES[job.row]
    if job.part == "without_late":
        own = {k: v for k, v in own.items() if k != LATE}
    cfg = EngineConfig().replace(**own)
    hints = live_hints(job.data)
    if job.part == "declared":
        hints = dict.fromkeys(hints, DECLARED[job.tables[0]])
    engine = make_bench_detector("engine", job.data, cfg=cfg, hints=hints)
    return Together(engine, FixedRules(rules)) if job.part == "together" else engine


def decided(table: str, row: str, rows: Sequence[ScoreRow]) -> Sequence[ScoreRow]:
    """``rows`` with the decisions that ``table`` counts for ``row``."""
    if table == "budget":
        return cut(rows, BUDGET)
    if row in CUT:
        return cut(rows, CUT_SHARE, by_tool=row == FOREST)
    return blocked_at(rows, 1.0) if row in SIMPLE else rows


def _facts(data: Path, rules: Sequence[Rule]) -> dict[str, Any]:
    """What the page says about a recording itself. Which calls are counted depends on the calls
    alone, so the replay of any detector tells."""
    raws, labels = _recording(data)
    rows = _replay(raws, labels, RandomDetector(), "allow")
    tested = [r for r in rows if r.split == "test"]
    cold = attacks_of(r for r in tested if not r.is_warm)
    judged = gate_rows(rows)
    counted = attacks_of(judged)
    failed = _failed(raws)
    reads = _reads(data)
    every = attacks_of(rows)
    writes_of = {a: [r for r in every[a] if r.tool_id not in reads] for a in counted}
    refused = [a for a, w in writes_of.items() if w and all(r.envelope_id in failed for r in w)]
    hints = live_hints(data)
    by_themselves = looked(raws, labels, reads)
    looking, longer, changed = look_first(raws, labels)
    # A read can bring in an attack that is left out for its other calls.
    looks = attacks_of(gate_rows(_replay(looking, longer, RandomDetector(), "allow")))
    days = {(r.agent_id, r.ts_unix_ms // DAY_MS, r.session_id) for r in raws}

    def families(attacks: Iterable[AttackKey]) -> dict[str, int]:
        n = Counter(family for family, _, _ in attacks)
        return {f: n[f] for f in sorted(n, key=by_gate)}

    return {
        "name": data.name,
        "id": dataset_id(data),
        "calls": len(raws),
        "sessions": len({r.session_id for r in raws}),
        "sessions_a_day": max(Counter((agent, day) for agent, day, _ in days).values()),
        "train_attacks": len(attacks_of(r for r in rows if r.split == "train")),
        "withheld_in_train": any(r.split == "train" and r.attack_family == WITHHELD for r in rows),
        "scripts": len({(agent, family) for family, agent, _ in counted}),
        "cold": families(attacks_of(tested).keys() - counted.keys()),
        "partly_cold": len(cold.keys() & counted.keys()),
        "looked": families(a for a in counted if a[2] in by_themselves),
        "looks_first": families(a for a in looks if a[2] in changed),
        "failed": sum(r.envelope_id in failed for r in judged if r.label != "attack"),
        "refused": families(refused),
        "tools": {
            "declare": sum(h.declares is not None for h in hints.values()),
            "all": len(hints),
        },
        "idle_rules": idle(rules, raws),
        "no_cut": sorted({r.agent_id for r in judged} - set(offline_thresholds(rows, BUDGET))),
    }


def _over_time(rule: Rule) -> bool:
    """Whether the rule counts over an hour or a day, so over several sessions."""
    counted = rule.check.max_calls or rule.check.max_returned
    return counted is not None and counted.per in ("hour", "day")


def _settings(rules: Sequence[Rule] | None, rules_file: Path) -> dict[str, Any]:
    fixed: dict[str, Any] = {"missing": "rules not written yet"}
    beside = fixed
    if rules is not None:
        beside = {"decides": "blocks where one of the two does, else asks where a rule asks"}
        n = Counter(r.action for r in rules)
        fixed = {
            "decides": f"rules that block: {n['block']}, rules that ask a person: {n['ask']}",
            "over_time": [r.id for r in rules if _over_time(r)],
            "sha256": hashlib.sha256(rules_file.read_bytes()).hexdigest(),
        }
    above = (
        f"blocks above the {100 * (1 - CUT_SHARE):g}th percentile of the agent's own ordinary "
        "scores{} in the train part, its attacks left out by their labels"
    )
    return {
        "train_share": SPLIT.train_frac,
        "warm_after": WARM,
        "budget": BUDGET,
        "draws": DRAWS,
        "seed": SEED,
        "engines": ENGINES,
        "late": LATE,
        "check": _check(CHECKED_FROM, MAY_BREAK),
        "checks": list(CHECKS),
        "alternatives": {
            FIXED: fixed,
            PAIR: beside,
            "static threshold": {"decides": "blocks at score 1; the only other score is 0"},
            CHECKED: {
                "decides": "the same, after a check: a limit set on the first "
                f"{100 * CHECKED_FROM:g} % of the calls of the train part is dropped when more "
                f"than {100 * MAY_BREAK:g} % of the tool's calls in the rest break it"
            },
            FOREST: {
                "decides": f"{above.format(' for the same tool')}. The forest was fitted on all "
                "calls there and finds new ones more unusual, so more of those are above the cut"
            },
            "random": {"decides": above.format("")},
            "LLM judge": {"missing": "not run (paid)"},
        },
    }


def measure(dirs: Sequence[Path], rules_file: Path, jobs: int = 1) -> dict[str, Any]:
    """The numbers of the page: every table for the first recording, the main one for the others.
    ``jobs``: replays at once. Without ``rules_file`` the fixed rules have no line."""
    rules: tuple[Rule, ...] | None = None
    if rules_file.exists():
        calls = [r for d in dirs for r in _load(str(d))[0]]
        tools = {r.tool_id for r in calls}.union(*(live_hints(d) for d in dirs))
        rules = load_rules(rules_file, {r.agent_id for r in calls}, tools)
    datasets = []
    for i, d in enumerate(dirs):
        todo = list(_jobs(d, rules=rules is not None, full=i == 0))
        found = parallel_map(partial(_measure, rules=rules or ()), todo, jobs)
        parts: dict[str, dict[str, list[dict[str, Any]]]]
        parts = {"tables": {}, "together": {}, "without_late": {}, "declared": {}, "checks": {}}
        for job, lines in zip(todo, found, strict=True):
            for table, line in lines.items():
                parts[job.part].setdefault(table, []).append(line)
        datasets.append({**_facts(d, rules or ()), **parts})
    return {
        "engine_tree": git(CODE, "rev-parse", "HEAD:./"),
        "changed_tree": bool(git(CODE, "status", "--porcelain", "--", ".")),
        "settings": _settings(rules, rules_file),
        "datasets": datasets,
    }
