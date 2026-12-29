"""The replay of a log: every call is judged before its result is known, as a proxy would, and then
taught to the engine as what it was. Nothing is stopped, so a flagged call counts as one that ran;
only a call the log itself calls refused did not.

``watch`` yields the calls one by one. ``summary`` runs it and keeps what the report needs: counts,
line numbers, tools, and argument names as ``core.names`` shows them, never a value.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal, NamedTuple

from agentfw.core.config import EngineConfig
from agentfw.core.detectors.first_time import argument_names
from agentfw.core.detectors.magnitude import RESP_FIELD
from agentfw.core.detectors.sequence import OrderCheck
from agentfw.core.engine import Engine
from agentfw.core.envelope import (
    ActionEnvelope,
    Decision,
    DetectorResult,
    DetectorScore,
    Outcome,
    RawCall,
)
from agentfw.core.fusion import ask_line, fuse
from agentfw.core.hints import ToolHint
from agentfw.core.hold import top_hit
from agentfw.core.names import shown
from agentfw.core.normalize import SessionTracker, normalize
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
    "unread", "lookup", "step", "target", "order", "tool", "argument", "text", "value", "domain",
    "host", "id", "higher", "lower", "list", "length", "records", "rate", "sum",
]  # fmt: skip
_RULES: Final[frozenset[Kind]] = frozenset({"unread", "lookup", "step", "target"})
_ASKS: Final[Mapping[object, Kind]] = {
    "argument": "argument",
    "text": "text",
    "lookup": "target",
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
    """One call and what the engine said of it. ``learned``: it moved the baselines."""

    call: LogCall
    env: ActionEnvelope
    result: DetectorResult
    learned: bool


class Why(NamedTuple):
    """The leading reason of a flagged call, and the argument or the other tool it is about."""

    kind: Kind
    argument: str = ""  # as ``core.names`` shows it
    tool: str = ""


@dataclass(slots=True)
class Group:
    """The flagged calls of one agent and tool with the same reason. ``early``: among the first
    calls of the agent. ``new_tool``: how many a person is asked about only because the agent never
    or rarely used the tool before. ``learned``: those that moved the baselines all the same."""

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
    """A tool, or an argument of a tool it knew, that an agent first used after its first calls."""

    agent: int
    tool: str
    argument: str  # as ``core.names`` shows it; empty: the tool itself
    line: int


@dataclass(slots=True)
class Agent:
    name: Named
    calls: int = 0
    sessions: int = 0
    days: set[int] = field(default_factory=set)
    learned_early: int = 0  # flagged calls among its first ones that moved the baselines
    rules: list[OrderCheck] = field(default_factory=list)


@dataclass(slots=True)
class Summary:
    agents: list[Agent]
    tools: Counter[str] = field(default_factory=Counter)  # calls
    groups: list[Group] = field(default_factory=list)  # broken rules first, then by sessions
    new: list[New] = field(default_factory=list)
    first_ms: int = 0
    last_ms: int = 0

    @property
    def calls(self) -> int:
        return sum(a.calls for a in self.agents)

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
    result = engine.score(env)
    held = engine.hold_stats()["held"]
    outcome = Outcome.DENIED if call.refused else Outcome.ALLOWED
    if not call.refused:
        env = dataclasses.replace(env, response_meta=call.answer)
    engine.update(env, outcome)
    tracker.observe(env, outcome)
    return Judged(call, env, result, not call.refused and engine.hold_stats()["held"] == held)


def summary(log: Log, cfg: EngineConfig, hints: Mapping[str, ToolHint]) -> Summary:
    """Replay the log. An agent's first ``hold_warm_n`` calls are told apart from the others: what
    the engine says of them rests on little."""
    engine = Engine(cfg, hints=hints)
    s = Summary([Agent(name) for name in log.agents])
    groups: dict[tuple[int, str, Why, bool], Group] = {}
    used: dict[tuple[int, str, str], tuple[int, bool]] = {}  # the first line, and was it early
    for call, env, result, learned in watch(log, engine):
        s.first_ms, s.last_ms = s.first_ms or call.ts_ms, call.ts_ms
        s.tools[call.tool] += 1
        a = s.agents[call.agent]
        a.calls += 1
        a.sessions += call.last
        a.days.add(call.ts_ms // DAY_MS)
        early = a.calls <= cfg.hold_warm_n
        for name in ("", *map(shown, argument_names(env))):  # the tool itself first
            used.setdefault((call.agent, call.tool, name), (call.line, early))
        if result.decision is Decision.ALLOW:
            continue
        a.learned_early += early and learned
        key = call.agent, call.tool, _why(result.per_detector, cfg), early
        g = groups.setdefault(key, Group(*key, call.line))
        g.blocked += result.decision is Decision.BLOCK
        g.asked += result.decision is Decision.REQUIRE_APPROVAL
        g.new_tool += _is_new_tool(result, cfg)
        g.sessions.add(call.session)
        if learned:
            g.learned.add(call.line)
    for rule in engine.learned_rules():
        s.agents[int(rule.agent_id)].rules.append(rule)
    s.groups = sorted(
        groups.values(), key=lambda g: (g.why.kind not in _RULES, -len(g.sessions), g.first)
    )
    s.new = [
        New(agent, tool, name, line)
        for (agent, tool, name), (line, early) in used.items()
        if not early and (not name or used[agent, tool, ""][1])  # all of a new tool is new
    ]
    return s


def _is_new_tool(result: DetectorResult, cfg: EngineConfig) -> bool:
    """Would a flagged call have passed if the agent had known the tool? A tool that is rarely used
    is asked about sooner, and its first use is a reason of its own."""
    if result.trajectory is not None and result.trajectory.asked_while_learning:
        return True
    others = [d for d in result.per_detector if d.evidence.get("asks") != "tool"]
    return len(others) < len(result.per_detector) and fuse(others, cfg).fused < ask_line(cfg)


def _why(per: Sequence[DetectorScore], cfg: EngineConfig) -> Why:
    why = _leading(per, cfg)
    return why._replace(argument=shown(why.argument)) if why.argument else why


def _leading(per: Sequence[DetectorScore], cfg: EngineConfig) -> Why:
    """A broken rule leads, whatever else scored higher; then the first use of a tool, whose place
    in the order is then a surprise as well; then the highest score. The argument has its name from
    the call."""
    order = next((d.evidence for d in per if d.detector == "sequence"), {})
    top = top_hit(per)
    assert top is not None  # else there is nothing to flag a call for
    fired = top.evidence.get("fired")
    rule = broken_rule(per, cfg)
    if rule == "read" or fired == "read":
        return Why("unread", str(order["unread_path"]))
    if rule == "lookup" or fired == "flow":
        return Why("lookup", str(order["missing_id_path"]))
    if order.get("prereq_missing") is not None and "supports" not in order:
        return Why("step", tool=str(order["prereq_missing"]))
    if any(d.evidence.get("asks") == "tool" for d in per):
        return Why("tool")
    name = top.field or ""
    if "asks" in top.evidence:
        return Why(_ASKS[top.evidence["asks"]], name)
    if top.detector == "sequence":
        return Why("order")
    if top.detector == "velocity":
        return Why("sum", name) if name else Why("rate")
    if name == RESP_FIELD:
        return Why("records", tool=str(top.evidence["tool"]))
    base, _, part = name.rpartition(".")
    if part in _DERIVED:
        return Why(_DERIVED[part], base)
    number, usual = top.evidence.get("observed"), top.evidence.get("median_raw")
    if isinstance(number, float) and isinstance(usual, float):
        return Why("higher" if number > usual else "lower", name)
    return Why("value", name)
