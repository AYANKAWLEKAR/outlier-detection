"""The replay of a log: every call is judged before its result is known, as a proxy would, and then
taught to the engine as what it was. Nothing is stopped, so a flagged call counts as one that ran;
only a call the log itself calls refused did not.

``watch`` yields the calls one by one. ``summary`` runs it and keeps what the report needs: counts,
line numbers, tools, and argument names as ``core.names`` shows them, never a value.
"""

from __future__ import annotations

import dataclasses
import math
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal, NamedTuple

from agentfw.core.config import EngineConfig
from agentfw.core.detectors.first_time import argument_names
from agentfw.core.detectors.magnitude import RESP_FIELD
from agentfw.core.detectors.sequence import LearnedRule
from agentfw.core.engine import Engine
from agentfw.core.envelope import (
    ActionEnvelope,
    Decision,
    DetectorResult,
    DetectorScore,
    Outcome,
    RawCall,
)
from agentfw.core.fusion import ask_line, fuse, support_line
from agentfw.core.hints import ToolHint
from agentfw.core.hold import top_hit
from agentfw.core.names import record_name, shown
from agentfw.core.normalize import SessionTracker, normalize
from agentfw.core.patterns import try_number
from agentfw.core.trajectory.rule_block import broken_rule
from agentfw.replay_log.read import DAY_MS, Lines, Log, LogCall, LogError, Named

__all__ = [
    "Agent",
    "Group",
    "Judged",
    "Kind",
    "New",
    "Summary",
    "Why",
    "summary",
    "watch",
]

Kind = Literal[
    "unread", "lookup", "form", "never", "step", "target", "order", "tool", "argument", "more",
    "text", "plain", "long", "switch", "value", "domain", "host", "id", "higher", "lower", "list",
    "length", "records", "answer", "rate", "sum", "low",
]  # fmt: skip
_RULES: Final[frozenset[Kind]] = frozenset({"unread", "lookup", "form", "never", "step", "target"})
_ODD: Final = 0.5  # what scores less is like many calls before, and gets no reason of its own
#: What a person is asked about. A large answer is told apart before.
_ASKS: Final[Mapping[object, Kind]] = {
    "tool": "tool",
    "argument": "argument",
    "more": "more",
    "text": "text",
    "plain": "plain",
    "long": "long",
    "switch": "switch",
    "lookup": "target",
    "records": "records",
}
#: What a field that was derived from an argument says of it.
_DERIVED: Final[Mapping[str, Kind]] = {
    "__domain__": "domain",
    "__host__": "host",
    "__prefix__": "id",
    "__len__": "list",
    "__strlen__": "length",
}


class Judged(NamedTuple):
    """One call and what the engine said of it. ``learned``: it moved the baselines. ``early``: the
    engine was still learning the agent."""

    call: LogCall
    env: ActionEnvelope
    result: DetectorResult
    learned: bool
    early: bool


class Why(NamedTuple):
    """The leading reason of a flagged call, and the argument or the other tool it is about."""

    kind: Kind
    argument: str | None = None  # as ``core.names`` shows it
    tool: str = ""


@dataclass(slots=True)
class Group:
    """The flagged calls of one agent and tool with the same reason. ``early``: while the engine was
    still learning the agent. ``new_tool``: how many a person is asked about only because the agent
    never or rarely used the tool before. ``learned``: those that moved the baselines all the same.
    """

    agent: int
    tool: str
    why: Why
    early: bool
    first: int  # line
    blocked: int = 0
    asked: int = 0
    new_tool: int = 0
    sessions: set[int] = field(default_factory=set)
    learned: Lines = field(default_factory=Lines)


class New(NamedTuple):
    """A tool, or an argument of a tool it knew, that an agent first used once the engine knew the
    agent. An argument that never held anything (a list that was always empty) is new once it does.
    """

    agent: int
    tool: str
    argument: str | None  # as ``core.names`` shows it; ``None``: the tool itself
    lines: Lines  # more than one: names that are shown alike


@dataclass(slots=True)
class Agent:
    name: Named
    calls: int = 0
    ran: int = 0  # all but the refused ones
    late: int = 0  # calls once the engine knew it
    learning: bool = True  # is the engine still, at the end of the log?
    sessions: int = 0
    days: set[int] = field(default_factory=set)
    learned_early: int = 0  # flagged calls, while the engine was, that moved the baselines
    rules: list[LearnedRule] = field(default_factory=list)


@dataclass(slots=True)
class Summary:
    agents: list[Agent]
    tools: Counter[str] = field(default_factory=Counter)  # calls
    # Calls with a text of which the engine sees only the length, and how many of them have
    # it in which argument (tool, and the name as ``core.names`` shows it).
    unread: int = 0
    unread_in: Counter[tuple[str, str]] = field(default_factory=Counter)
    groups: list[Group] = field(default_factory=list)  # broken rules first, then by sessions
    new: list[New] = field(default_factory=list)
    first_ms: int = 0
    last_ms: int = 0

    @property
    def calls(self) -> int:
        return sum(a.calls for a in self.agents)

    @property
    def ran(self) -> int:
        return sum(a.ran for a in self.agents)

    @property
    def sessions(self) -> int:
        return sum(a.sessions for a in self.agents)


def watch(log: Log, engine: Engine) -> Iterator[Judged]:
    trackers: dict[int, SessionTracker] = {}  # one per session, as one proxy serves one
    for call in log.calls():
        tracker = trackers.setdefault(call.session, SessionTracker())
        try:
            judged = _judge(call, tracker, engine)
        except Exception as e:  # its text can quote the call
            raise LogError(
                f"line {call.line} could not be judged ({type(e).__name__} in the engine)"
            ) from None
        yield judged
        if call.last:
            del trackers[call.session]


def _judge(call: LogCall, tracker: SessionTracker, engine: Engine) -> Judged:
    # not validated again: the reader made it, and pydantic refuses what is nested very deep
    raw = RawCall.model_construct(
        envelope_id=str(call.line),
        session_id=str(call.session),
        agent_id=str(call.agent),
        principal_id="",
        seq_no=call.seq,
        ts_unix_ms=call.ts_ms,
        tool_id=call.tool,
        args=call.args,
    )
    env = normalize(raw, tracker)
    result, early = engine.score(env), _is_learning(engine, call.agent)
    held = engine.hold_stats()["held"]
    outcome = Outcome.DENIED if call.refused else Outcome.ALLOWED
    if not call.refused:
        env = dataclasses.replace(env, response_meta=call.answer)
    engine.update(env, outcome)
    tracker.observe(env, outcome)
    learned = not call.refused and engine.hold_stats()["held"] == held
    return Judged(call, env, result, learned, early)


def _is_learning(engine: Engine, agent: int) -> bool:
    """For an agent's first ``hold_warm_n`` calls, as the engine counts them: a refused one does not
    count, nor, with a profile that holds, do some repeats of a flagged one in the same session."""
    return engine.calibrator.n_scored(str(agent)) < engine.cfg.hold_warm_n


def summary(log: Log, cfg: EngineConfig, hints: Mapping[str, ToolHint]) -> Summary:
    """Replay the log. The calls from the time in which the engine was still learning their agent
    are told apart from the others: what it says of them rests on little."""
    engine = Engine(cfg, hints=hints)
    s = Summary([Agent(name) for name in log.agents])
    groups: dict[tuple[int, str, Why, bool], Group] = {}
    new: dict[tuple[int, str, str | None], Lines] = {}  # ``None``: the tool itself
    # The same by the name in full: can it not be new any more?
    seen: dict[tuple[int, str, str | None], bool] = {}
    uses: Counter[tuple[int, str]] = Counter()
    for call, env, result, learned, early in watch(log, engine):
        s.first_ms, s.last_ms = s.first_ms or call.ts_ms, call.ts_ms
        s.tools[call.tool] += 1
        s.unread += bool(env.unread)
        s.unread_in.update({(call.tool, shown(x)) for x in env.unread})
        a = s.agents[call.agent]
        a.calls += 1
        a.sessions += call.last
        a.days.add(call.ts_ms // DAY_MS)
        a.ran += not call.refused
        a.late += not early
        by = call.agent, call.tool
        # A refused call used nothing, any other one the tool first.
        used = () if call.refused else ((None, True), *argument_names(env).items())
        for name, holds in used:
            what = *by, None if name is None else record_name(name)
            if what in seen and (seen[what] or not holds):
                continue
            seen[what] = holds or not early
            known = (*by, None) not in new or uses[by] >= cfg.type_min_obs  # else all of it is new
            if not early and (known or name is None):
                as_shown = None if name is None else shown(name)
                new.setdefault((*by, as_shown), Lines()).add(call.line)
        uses[by] += not call.refused
        if result.decision is Decision.ALLOW:
            continue
        a.learned_early += early and learned
        key = call.agent, call.tool, _why(env, result, engine), early
        g = groups.setdefault(key, Group(*key, call.line))
        g.blocked += result.decision is Decision.BLOCK
        g.asked += result.decision is Decision.REQUIRE_APPROVAL
        g.new_tool += _is_new_tool(result, cfg)
        g.sessions.add(call.session)
        if learned:
            g.learned.add(call.line)
    for i, a in enumerate(s.agents):
        a.learning = _is_learning(engine, i)
    for rule in engine.learned_rules():
        s.agents[int(rule.agent_id)].rules.append(rule)
    s.groups = sorted(
        groups.values(), key=lambda g: (g.why.kind not in _RULES, -len(g.sessions), g.first)
    )
    s.new = [New(*x, lines) for x, lines in new.items()]
    return s


def _is_new_tool(result: DetectorResult, cfg: EngineConfig) -> bool:
    """Is a person asked only because the tool is new to the agent? Such a tool is asked about
    sooner, and its first use is a reason of its own. Not where the rest of what was found is enough
    with a tool that the agent knows."""
    sooner = result.trajectory is not None and result.trajectory.asked_while_learning
    others = [d for d in result.per_detector if d.evidence.get("asks") != "tool"]
    if not sooner and len(others) == len(result.per_detector):
        return False
    return fuse([_in_full(d, cfg) for d in others], cfg).fused < ask_line(cfg)


def _in_full(d: DetectorScore, cfg: EngineConfig) -> DetectorScore:
    """A new value or argument scores less while few calls are behind it. With more of them it
    counts by how rare a new one is. Where new ones are usual it only backs up another reason,
    however many calls there are."""
    rare = d.evidence.get("p_unseen")
    if d.score <= 0.0 or not isinstance(rare, float):
        return d
    most = support_line(cfg) if "supports" in d.evidence else 1.0
    return dataclasses.replace(d, score=max(d.score, min(1.0 - rare, most)))


def _why(env: ActionEnvelope, result: DetectorResult, engine: Engine) -> Why:
    why = _leading(env, result, engine)
    return why if why.argument is None else why._replace(argument=shown(why.argument))


def _leading(env: ActionEnvelope, result: DetectorResult, engine: Engine) -> Why:
    """A broken rule that is usually kept leads, whatever else scored higher, and any other only
    where nothing did. Then what the engine puts first. Where that is the place of a tool in the
    order and the tool is new to the agent, this is what is named: any new one is a surprise there.
    The argument has its name from the call. Where the line is one that the engine learned, a call
    can be flagged that is hardly odd at all."""
    if result.fused_score < _ODD:
        return Why("low")
    per, cfg = result.per_detector, engine.cfg
    order = next((d.evidence for d in per if d.detector == "sequence"), {})
    top = _top(per, cfg)
    fired = top.evidence.get("fired")
    rule = broken_rule(per, cfg, guess=True)
    if rule == "read":
        return Why("unread", str(order["unread_path"]))
    if rule == "lookup" or fired == "flow":
        path = str(order["missing_id_path"])
        return Why("form" if engine.unknown_form(env, path) else "lookup", path)
    step = order.get("prereq_missing")
    share = order.get("r_prereq", 1.0)  # not told where it is always one that is usually kept
    kept = isinstance(share, float) and share >= cfg.prereq_rate
    if step is not None and "supports" not in order and (kept or fired == "prereq"):
        ran = None if env.executed is None else env.executed.used
        if ran is not None and not (cfg.forget_refused or cfg.strict_rules):
            ran |= {c.tool_id for c in env.recent}  # a refused call is a step as well
        return Why("step" if ran is None or step in ran else "never", tool=str(step))
    name = top.field
    if name == RESP_FIELD and "tool" in top.evidence:  # else an argument is called so
        return Why("answer", tool=str(top.evidence["tool"]))
    if "asks" in top.evidence:
        return Why(_ASKS[top.evidence["asks"]], name)
    if top.detector == "sequence":
        return Why("tool" if any(d.evidence.get("asks") == "tool" for d in per) else "order")
    if name is None:
        return Why("rate")
    if top.detector == "velocity":
        return Why("sum", name)
    base, _, part = name.rpartition(".")
    if part in _DERIVED:
        return Why(_DERIVED[part], base)
    number, usual = top.evidence.get("observed"), top.evidence.get("median_raw")
    if top.evidence.get("non_finite") is True:  # a text such as "1e999": the engine names no amount
        numbers = map(try_number, env.flat_args[name])
        number, usual = next(x for x in numbers if x is not None and math.isinf(x)), 0.0
    if isinstance(number, float) and isinstance(usual, float):
        return Why("higher" if number > usual else "lower", name)
    return Why("value", name)


def _top(per: Sequence[DetectorScore], cfg: EngineConfig) -> DetectorScore:
    """The highest score, and a question only where it is more than the others make together, as in
    ``fusion.fuse``."""
    others = [d for d in per if "asks" not in d.evidence]
    top, first = top_hit(per), top_hit(others)
    assert top is not None  # a call that scores half and more has one
    return top if first is None or fuse(others, cfg).fused < top.score else first
