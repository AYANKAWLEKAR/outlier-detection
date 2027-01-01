"""The report of ``agentfw replay``: Markdown for somebody who has never heard of the engine.

It may be passed on, so it holds counts, line numbers and names, and the names only as
``core.names`` shows them. A log has no labels: nothing here says how good the firewall is.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Final

from agentfw import __version__
from agentfw.core.calibration import band
from agentfw.core.config import EngineConfig
from agentfw.core.detectors.first_time import ASKED_MAX
from agentfw.core.detectors.sequence import LearnedRule
from agentfw.core.hints import ToolHint
from agentfw.core.names import shown
from agentfw.core.read_index import MAX_TOOLS, MAX_VALUES
from agentfw.core.response import MAX_IDS
from agentfw.replay_log.monitor import Group, Kind, Summary
from agentfw.replay_log.read import DAY_MS, Log, Named, most, split_name

__all__ = ["SAYS", "render"]

_ROWS: Final = 10  # the longest list: the report is read in two minutes
_RULES: Final = 5  # of an agent, and of so many agents
_MONTH: Final = 30

SAYS: Final[Mapping[Kind, str]] = {
    "unread": "what {argument} names was not read earlier in the session; it usually is",
    "lookup": "the value of {argument} was not looked up earlier in the session; it usually is",
    "form": "the value of {argument} is usually looked up earlier in the session; this one is in a "
    "form that the firewall does not know as an id, so it cannot tell",
    "never": "no call of {tool} ran before it in the session; one usually does",
    "step": "{tool} was not one of the last {steps} calls{ran} before it in the session; it "
    "usually is",
    "target": "nothing it names was looked up earlier in the session; something usually is",
    "order": "it does not usually come at this point of a session",
    "tool": "this tool is new to the agent",
    "argument": "the argument {argument} is new",
    "more": "more than {most} things in its arguments are new or unusual",
    "text": "{argument} holds a text where a number is usual",
    "plain": "{argument} holds a text that is no id, address or link, which is rare there",
    "long": "{argument} holds a long text for the first time",
    "switch": "the switch {argument} is turned the other way for the first time",
    "value": "the value of {argument} is not one of the usual ones",
    "domain": "the mail domain in {argument} is not one of the usual ones",
    "host": "the web address in {argument} is not on one of the usual hosts",
    "id": "{argument} is an id of an unusual kind",
    "higher": "{argument} is higher than usual",
    "lower": "{argument} is lower than usual",
    "list": "the list in {argument} is longer than usual",
    "length": "the text in {argument} is longer than usual",
    "records": "far more new values of {argument} in one day than were learned on the days before",
    "answer": "{tool}, the last call{ran} before it, returned more records than usual",
    "rate": "more calls of this tool in a short time than usual",
    "sum": "{argument} adds up to more in a short time than usual",
    "low": "nothing in it stands out, but the line for a flag is very low for this agent",
}
#: The rules by what they say of a call, the most first.
_KEEPS: Final[Mapping[str, str]] = {
    "flow": "The {name} of {tool} was looked up earlier in the session {share} % of the time "
    "({cases}).",
    "read": "What the {name} of {tool} names was read earlier in the session {share} % of the time "
    "({cases}).",
    "prereq": "{tool} comes after {name}, at most {steps} calls later, in {share} % of {n:,} "
    "calls{first}.",
    "sought": "{tool} named something that was looked up earlier in the session {share} % of the "
    "time ({cases}).",
}
#: The same of a step that only a session's first call of the tool is held to.
_BEGINS: Final = (
    "A session's first call of {tool} comes after one of {name} in {share} % of {n:,} sessions."
)


class _Names:
    """What agents and tools are called in the report: as the log spells them where ``core.names``
    leaves that whole, else by a number, so that two hidden names stay two."""

    def __init__(self, log: Log) -> None:
        self.hidden: list[str] = []
        self._numbers: Counter[str] = Counter()
        self.agents = [self._name("agent", x, x.text) for x in log.agents]
        self.tools = {
            tool: self._name("tool", x, x.text, ".".join(split_name(x.text)))
            for tool, x in log.tools.items()
        }

    def _name(self, what: str, name: Named, *spellings: str) -> str:
        for x in spellings:
            if shown(x) == x:
                return f"`{x}`"
        self._numbers[what] += 1
        number = f"{what} {self._numbers[what]}"
        self.hidden.append(f"{number} (line {name.line})")
        return number


def render(
    log: Log, s: Summary, profile: str, cfg: EngineConfig, hints: Mapping[str, ToolHint]
) -> str:
    names = _Names(log)
    short = s.ran < cfg.hold_warm_n
    text = ["# What the firewall would have said"]
    if short:
        has = f"{s.ran} in all" if s.ran == s.calls else f"{s.ran} that were not refused"
        text.append(
            f"**Still learning.** The firewall needs about {cfg.hold_warm_n} calls of an agent to "
            f"know it. This log has {has}, so what it would have said is not shown."
        )
    text += [
        f"agentfw {__version__}, profile `{profile}`: {_count(s.calls, 'call')}, "
        f"{_count(s.sessions, 'session')}, {_count(len(s.agents), 'agent')}, "
        f"{_day(s.first_ms)} to {_day(s.last_ms)} (UTC).",
        "Nothing was stopped." + ("" if short else " This is what the firewall would have said."),
        "## What this log cannot show",
        _items(_limits(log, s, names, cfg, len(hints))),
        "## What it learned",
        *_learned(s, names, cfg),
    ]
    if short:
        tools = [f"{names.tools[x]}: {_count(n, 'call')}" for x, n in s.tools.most_common()]
        text += ["## The tools of this log", _items(_first(tools))]
    else:
        text += [
            "## What it would have stopped or asked about",
            *_flagged(s, names, cfg),
            "## New things",
            *_new(s, names),
            "## How to read this",
            "A flag is not proof of a problem. No flag is not proof of safety. In the agentfw "
            "repository, `docs/replay-report.md` says what each reason and each profile means.",
        ]
    masked = re.search(r"`[^`\n]*\*", "\n".join(text)) is not None
    text.append(
        "Names of agents, tools and arguments are shown as the log has them where they look like "
        "names. Some tools take data as the name of an argument, such as the id of a record or a "
        "user's name, and that can look like a name as well: read them through before you pass "
        "this report on."
        + (" In a name, `*` stands for a part that can hold data." if masked else "")
    )
    return "\n\n".join(text) + "\n"


# -- sections -------------------------------------------------------------------------------------


def _limits(log: Log, s: Summary, names: _Names, cfg: EngineConfig, known: int) -> list[str]:
    """``known``: of how many tools it is known whether they read or write."""
    out = []
    if n := sum(x.count for x in log.left_out.values()):
        why = "; ".join(f"{reason} ({x})" for reason, x in most(log.left_out))
        out.append(
            f"{n:,} of {_count(log.lines, 'line')} {_was(n)} left out: {why}. A call after such a "
            "line can look as if a step or a look-up was missing."
        )
    if n := log.repeated.count:
        out.append(
            f"{_count(n, 'line')} with the id of an earlier call of the same session {_was(n)} "
            f"not counted ({log.repeated})."
        )
    if n := log.copies.count:
        out.append(
            f"Exact copies of earlier lines, without an `id`: {n:,} ({log.copies}). Each was "
            "counted as a call of its own."
        )
    if not log.in_order:
        out.append("The lines were not in the order of their times, so they were sorted.")
    if names.hidden:
        hidden = ", ".join(_first(names.hidden, _RULES))
        out.append(f"Names that can hold data are not shown: {hidden}.")
    if n := s.unread:
        found = [(-k, names.tools[tool], name) for (tool, name), k in s.unread_in.items()]
        where = [f"`{name}` of {tool} ({_count(-k, 'call')})" for k, tool, name in sorted(found)]
        out.append(
            f"{n:,} of {_count(s.calls, 'call')} {'holds' if n == 1 else 'hold'} a text of "
            f"{cfg.freetext_min_len} characters or more of which the firewall sees only the "
            "length. What a command, a query or a message says there was not checked: "
            f"{', '.join(_first(where, _RULES))}."
        )
    if n := len(log.tools) - known:
        out.append(_unknown_kinds(n, len(log.tools), cfg))
    looked_up = "an id counts as looked up only if an earlier call of the session named it"
    that_ran = " that ran" if s.ran < s.calls else ""
    missing = not log.answered or 2 * log.answered < s.ran
    if missing:
        some = f"Only {log.answered:,} of {_count(s.ran, 'call')}{that_ran} have a result."
        out.append(
            f"{some if log.answered else f'No call{that_ran} has a result.'} Without one, the "
            f"number of records a call returns is not checked, and {looked_up}."
        )
    elif log.with_ids == (log.failed_ids if cfg.forget_refused else 0):
        which = " of a call that did not fail" if log.failed_ids else ""
        out.append(
            f"No result{which} holds an id in a form that the firewall knows (`agentfw replay "
            f"--help`), so {looked_up}."
        )
    if n := log.more_ids.count:
        out.append(
            f"Results with more than {MAX_IDS} ids: {n:,} ({log.more_ids}). Only the first "
            f"{MAX_IDS} of each were read, so one further down can count as not looked up."
        )
    if n := log.unread.count:
        out.append(
            "Results with JSON where the firewall does not look, such as in a text inside the "
            f"result: {n:,} ({log.unread}). An id there counts as not looked up, and records there "
            "are not counted. `result_ids` and `result_items` can give both."
        )
    if n := log.uncounted.count:
        out.append(
            f"Results with a list under a key that the firewall does not know: {n:,} "
            f"({log.uncounted}). It was not checked whether they hold more records than usual. "
            "`result_items` can say how many there are."
        )
    elif not log.counted and not missing:
        out.append(
            "No result has a number of records, so it was not checked whether one holds more than "
            "usual. `result_items` can say how many there are."
        )
    if n := log.shared:
        out.append(
            f"Session names used by more than one agent: {n:,}. Each agent has a session of its "
            "own there, so what one of them looked up counts as not looked up for the other."
        )
    agents = _count(len(s.agents), "agent")
    if s.sessions == s.calls:
        out.append(
            "No session has more than one call, so steps and look-ups are not checked. `session` "
            "is meant to name one run of an agent."
        )
    elif n := sum(all(r.check == "prereq" for r in a.rules) for a in s.agents):
        out.append(
            f"At the end of the log no look-up rule holds for {n} of {agents}, so a change of "
            "something that nobody looked up can go unnoticed there."
        )
    if n := log.started:
        out.append(
            f"{n:,} of {_count(s.sessions, 'session')} {_was(n)} started by another session. "
            "Nothing is judged across sessions: a step or a look-up that was made in the other "
            "one counts as missing."
        )
    need, on = cfg.hold_min_sessions, cfg.hold_min_days
    few = sum(a.sessions < need or len(a.days) < on for a in s.agents)
    if few and cfg.learn_flagged == "hold":
        out.append(
            f"{few} of {agents} {'has' if few == 1 else 'have'} fewer than {need} sessions or "
            f"{on} days: too few for a flagged call to be learned because the same keeps coming "
            "back."
        )
    days = s.last_ms // DAY_MS - s.first_ms // DAY_MS + 1
    if days < _MONTH:
        out.append(
            f"The log covers {_count(days, 'day')}. With fewer than {_MONTH}, what an agent does "
            "once a month looks new."
        )
    if s.sessions == len(s.agents):
        values = (
            " A new value can be flagged less often as well: it takes two sessions to show that "
            "values come back."
        )
        out.append(
            "No agent has more than one session, so what was looked up once counts as looked up "
            f"from then on.{values if cfg.learn_per_call else ''} `agent` is meant to name a kind "
            "of agent, and `session` one run of it."
        )
    if s.first_ms == s.last_ms:
        out.append("Every call has the same time, so how fast calls come was not checked.")
    return out or [
        "No gap was found in the log as a whole. A check can still be off for a single tool or "
        "argument."
    ]


def _unknown_kinds(n: int, of: int, cfg: EngineConfig) -> str:
    if n == of:
        text = "Nothing says which tools read and which ones write (`--tools`)."
    else:
        text = f"For {n} of {of} tools nothing says whether they read or write."
    text += " The firewall guesses it."
    if cfg.lenient_reads:
        reads = "cannot check that what is changed was read before"
        text += (
            " It then judges a look-up as strictly as a change, "
            f"{reads if cfg.seq_read_index else 'which can mean more flags'}, and does not notice "
            "when far more is read in one day than before."
        )
    return text


def _learned(s: Summary, names: _Names, cfg: EngineConfig) -> list[str]:
    ranked = sorted(zip(names.agents, s.agents, strict=True), key=lambda x: -x[1].calls)
    head = ("Agent", "Calls", "Sessions", "Days", "Still learning", "Flagged but learned")
    rows = [
        (
            name,
            f"{a.calls:,}",
            f"{a.sessions:,}",
            len(a.days),
            "yes" if a.learning else "no",
            a.learned_early,
        )
        for name, a in ranked
    ]
    text = [_table(head, rows[:_ROWS])]
    if len(rows) > _ROWS:
        text.append(f"And {_count(len(rows) - _ROWS, 'more agent')}.")
    hold = cfg.learn_flagged == "hold"
    text += [
        f"The firewall is still learning an agent for about its first {cfg.hold_warm_n} calls, not "
        f"counting refused ones{' and some repeats of a flagged one in the same session' * hold}. "
        "The last column counts the calls that were flagged in this time and learned as normal all "
        "the same.",
        _when_learned(cfg),
    ]
    with_rules, checks = [(name, a.rules) for name, a in ranked if a.rules], list(_KEEPS)
    text.append(
        "The rules below are those at the end of the log. Their numbers count what was learned as "
        "normal."
        if with_rules
        else f"No rule holds at the end of the log. {_what_a_rule_takes(cfg)}"
    )
    for name, rules in with_rules[:_RULES]:
        best = sorted(rules, key=lambda r: (checks.index(r.check), -r.n))
        items = [_rule(r, names, cfg) for r in best]
        text += [f"Rules of {name}:", _items(_first(items, _RULES))]
    if len(with_rules) > _RULES:
        text.append(f"And rules of {_count(len(with_rules) - _RULES, 'more agent')}.")
    return text


def _what_a_rule_takes(cfg: EngineConfig) -> str:
    few, many = cfg.flow_min_obs, cfg.prereq_min_n
    ways = [f"{many} calls of a tool that nearly always come after the same other tool"]
    if cfg.learn_per_call:
        ways.append(f"{few} sessions that nearly all called the same other tool first")
    if cfg.seq_read_index:
        ways.append(
            f"{many} calls of a tool that by `--tools` changes what was nearly always read before"
        )
    if cfg.strict_rules and cfg.ask_first_time:
        ways.append(
            f"{few} calls of a tool that changes something, nearly all of them with something that "
            "was looked up before"
        )
    known = ", and nearly always once the tool is no longer new to the agent"
    last = (
        f"{few} calls with an id that was mostly looked up before{known * cfg.ask_while_learning}"
    )
    return f"That takes at least {', at least '.join(ways)}, or at least {last}."


def _when_learned(cfg: EngineConfig) -> str:
    if cfg.learn_flagged == "all":
        return "With this profile every call that ran is learned as normal, flagged or not."
    text = (
        f"A flagged call is learned when the same has come up in {cfg.hold_min_sessions} sessions "
        f"and on {cfg.hold_min_days} days. For most reasons a day counts only once the same came "
        f"up in at least 1 in {round(1 / cfg.hold_min_share)} of the agent's sessions so far that "
        "day, or of the day before if it had more. Some are learned at once, while the agent or "
        "the tool is new."
    )
    if cfg.strict_rules:
        text += (
            f" Where a look-up or read comes first in at least {10 * cfg.gate_flow_rate:.0f} of 10 "
            "cases, a change without it is never learned, except in a session with more than "
            f"{MAX_VALUES:,} different values or {MAX_TOOLS} tools."
        )
    return text


def _rule(r: LearnedRule, names: _Names, cfg: EngineConfig) -> str:
    begins = r.check == "prereq" and not r.score
    return (_BEGINS if begins else _KEEPS[r.check]).format(
        tool=names.tools[r.tool_id],
        name=names.tools[r.name] if r.check == "prereq" else f"`{shown(r.name)}`",
        steps=cfg.k_prior_tools,
        share=_percent(r.first or 0.0 if begins else r.score),
        n=r.n,
        cases=_count(r.n, "case"),
        first=_first_call(r, cfg),
    )


def _first_call(r: LearnedRule, cfg: EngineConfig) -> str:
    """How often the step came before a session's first call of the tool, where such a call without
    it gets another answer than a later one: it is held to less, or to more."""
    line = cfg.cal_fixed
    if r.first is None or (
        line is not None
        and band(r.first, line, cfg.cal_delta) is band(r.score, line, cfg.cal_delta)
    ):
        return ""
    and_, only = (", and", "") if r.first > r.score else (", but", " only")
    return f"{and_} before the first one of a session{only} in {_percent(r.first)} %"


def _flagged(s: Summary, names: _Names, cfg: EngineConfig) -> list[str]:
    """The later calls first: at the time of the others the engine knew little of the agent."""
    later = sum(a.late for a in s.agents)
    groups = sorted(s.groups, key=lambda g: g.early)
    items = [f"{i}. {_group(g, names, cfg)}" for i, g in enumerate(groups[:_ROWS], 1)]
    n = sum(not g.early for g in groups)
    text = [
        f"Once the firewall knew the agent: {_totals(groups[:n], later)}",
        "\n".join(items[:n]),
        f"While it was still learning the agent: {_totals(groups[n:], s.calls - later)}"
        + " These say little." * bool(groups[n:]),
        "\n".join(items[n:]),
    ]
    if len(groups) > _ROWS:
        text.append(f"And {_count(len(groups) - _ROWS, 'more group')}.")
    return [x for x in text if x]


def _totals(groups: Sequence[Group], calls: int) -> str:
    if not calls:
        return "no calls."
    blocked, asked = sum(g.blocked for g in groups), sum(g.asked for g in groups)
    text = f"{blocked:,} of {_count(calls, 'call')} blocked, {asked:,} sent to a person"
    return text + _new_tool(sum(g.new_tool for g in groups)) + "."


def _new_tool(n: int) -> str:
    return f", {n:,} of them only because the tool was still new to the agent" if n else ""


def _group(g: Group, names: _Names, cfg: EngineConfig) -> str:
    why = SAYS[g.why.kind].format(
        argument=f"`{g.why.argument}`",
        tool=names.tools.get(g.why.tool, ""),
        steps=cfg.k_prior_tools,
        ran=" that ran" if cfg.forget_refused or cfg.strict_rules else "",
        most=ASKED_MAX,
    )
    text = (
        f"{names.agents[g.agent]}, {names.tools[g.tool]}: {why}. {g.blocked:,} blocked, "
        f"{g.asked:,} sent to a person{'' if g.why.kind == 'tool' else _new_tool(g.new_tool)}, in "
        f"{_count(len(g.sessions), 'session')}, first at line {g.first}."
    )
    if (n := g.learned.count) and cfg.learn_flagged == "hold":
        where = f"{'' if n == 1 else 'first '}at line {g.learned.first[0]}"
        text += f" {n:,} of them {_was(n)} learned as normal, {where}."
    return text


def _new(s: Summary, names: _Names) -> list[str]:
    items = []
    for x in s.new:
        what = "the tool" if x.argument is None else f"the argument `{x.argument}` of"
        items.append(f"{names.agents[x.agent]}: {what} {names.tools[x.tool]} ({x.lines})")
    when = "for the first time once the firewall knew the agent"
    if not items:
        return [f"No tool or argument was used {when}."]
    return [f"Used {when}:", _items(_first(items))]


# -- text -----------------------------------------------------------------------------------------


def _count(n: int, what: str) -> str:
    return f"{n:,} {what}{'' if n == 1 else 's'}"


def _percent(share: float) -> int:
    """Rounded down: 99.7 % is not all of them. (0.29 times 100 is a little less than 29.)"""
    return math.floor(round(100 * share, 9))


def _was(n: int) -> str:
    return "was" if n == 1 else "were"


def _day(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000, dt.UTC).date().isoformat()


def _first(items: Sequence[str], n: int = _ROWS) -> list[str]:
    more = len(items) - n
    return [*items[:n], f"and {more} more"] if more > 0 else list(items)


def _items(items: Iterable[str]) -> str:
    return "\n".join(f"- {x}" for x in items)


def _table(head: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)
