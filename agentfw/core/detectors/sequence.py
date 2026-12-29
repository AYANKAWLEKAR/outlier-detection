"""Sequence detector: transitions, prerequisites, id flow (spec §6.6) and the read index.

Transitions (a): the context is the last ``k`` entries of ``prior_tools`` (left-padded with
``"<s>"``). Back-off: k=2 if that context's total >= ``trans_min_ctx``, else k=1 if its total is,
else k=0 (unigram). With ``V = len(tools) + 1`` (the +1 is an "unseen" slot) the smoothed
probability is ``P = (c + a) / (total + a*V)``; ``H`` is the entropy of that distribution over the
V outcomes and ``s_trans = (1 - P) * (1 - H / ln V)`` (0 when ``V <= 2``). Evidence: ``k``, ``p``,
``entropy_ratio``, ``n_trans`` (the backed-off context's ``total``, 0 without a record).
With ``learn_per_call`` a step that the session took before, the tool after the same two, is not
counted for k=2 and k=1 (``_again``; the session remembers its last 32 calls). Forty edits in a row
say once that an edit follows two others. By call, what every session does once when it is done with
them would be unusual every time.

Prerequisites (b): per (agent, tool Y) we count Y-observations in which tool X was anywhere in the
``prior_tools`` window (once per observation). X is a prerequisite when ``n_y >= prereq_min_n`` and
``cnt[X] / n_y >= prereq_rate``. ``s_prereq = 1`` if any prerequisite is absent from
``prior_tools`` (evidence ``prereq_missing`` = first missing tool, sorted; ``n_prereq`` = ``n_y``,
0 without a record) under the spec's ``seq_prereq_graded=False``; with ``seq_prereq_graded``
(Task 1.15, decision 008; the default by user decision 2026-11-10) it is instead the highest
``cnt[X] / n_y`` among the missing prerequisites. The mined set is cached on the record;
``update`` refreshes it and ``score`` never writes (it recomputes if stale).
With ``seq_prereq_acyclic`` a mined X that itself needs Y first, directly or through other mined
steps, is no prerequisite of Y (``_needs``): in long sessions each of two alternating tools is
found before the other, and both rules would stop the first call of every new session. Unless it is
plain which comes first: X stays one when it had run before the session's first Y in at least
``prereq_rate`` of ``_FIRST_MIN`` or more sessions (``ActionEnvelope.executed.used``; the record's
``first``). An agent that does many tasks in one session shows nowhere else that it approves before
it pays. A session's first Y is itself judged by those sessions: a missing X scores the share of
them that had it, where that is less than its share of all Y. ``prereq_missing`` is then the first
of those that reach ``prereq_rate``, else the one with the highest share; ``r_prereq`` is its share.
With ``learn_per_call`` as well, a session's first Y is also held to what at least ``cal_fixed`` of
those sessions, once there are ``flow_min_obs``, had run at any time before theirs, and scores that
share (``_always``). By call, one approval before ten payments is in the window of the first few
only, and so no prerequisite of any.
With ``lenient_reads`` a tool declared a read may be called in any order: (a) and (b) then score
at most just above ``fusion_bonus_gate``, the evidence says ``supports: "velocity"``, the engine
counts the score only together with a burst of calls (``rule_block.backed_up``), and
``accept`` has nothing to end there.

Id flow (c): for a *write* tool, each ID-typed flat value absent from ``session_ids_seen`` scores
``present / total`` of that (agent, tool, path)'s history (0 until ``total >= flow_min_obs``); the
max over missing values is ``s_flow``. Evidence: ``missing_id_path``, ``r_flow``, ``n`` (the
history's ``total``; the deepest over ID paths when nothing is missing), ``ref_source`` (never
raw ids).
With ``learn_per_call`` a call is one count, and only an id's first use by the tool in a session
counts: a session that was given an id and names it ten times has not looked it up nine times. The
rate is then that of the sessions (``core.by_session``): one counts once a day for the rule if a
call of it kept it, and once against it if one did not, so no long session makes the rule or ends
it. While one session alone has counted it is the rate of its calls. ``flow_min_obs`` goes by all
calls, also those that name only ids the session gave the tool before (``FlowRecord.again``): five
writes to each of four tickets are twenty. But they are four cases, so while there are fewer than
``flow_min_obs`` of those, ``n``, the rate counts ``n / (n + 1)`` of itself. In the profiles a call
that breaks the rule is a question after six in a row that kept it, and is stopped after nineteen
(after nine, where ``rule_block`` stops a clear break).
With ``flow_ledger`` (Task 1.4) "present" means the value has a ``LedgerRef`` on this envelope
(an id produced earlier in the session, or seeded from the task input) or is in
``session_ids_seen`` (ids known only through the Bloom overflow); the history counts presence
the same way and ``FlowRecord.producers`` tallies the producer tool of each ref
(``usual_producer`` names the commonest). ``ref_source`` is the source of the first ref on the
flagged path (or, when nothing is missing, on any ID-typed path); None without one or without the
switch.
With ``strict_rules`` "present" means looked up: a completed call returned the id without having
been given it (``ActionEnvelope.executed``), or a completed call of another tool, not a
declared write, named it. A call never makes its own target known, so sending a refused call again
changes nothing. Where the session's index has lost values it is not known who named one: evidence
``index_truncated``, and only approved calls are learned.
Nothing looked up (``strict_rules`` with ``ask_first_time``): (c) knows a target by its argument,
so one named in another argument has no history. When at least ``gate_flow_rate`` of a write tool's
learned calls (at least ``flow_min_obs``), or of its sessions as in (c), named something looked up,
in whatever argument, one that names nothing is asked about: a second ``DetectorScore`` with
evidence ``asks: "lookup"``, at most ``fusion.ask_line``.
Age discount (F6, Task 2.3, ``seq_age_discount``): ``s_trans`` is multiplied by
``omega = 1`` if the tool is in the agent's ``ValidatedRecord`` (an irreversible call named it as
a ledger producer), else ``min(1, c0[tool] / age_h)``; evidence gains ``age_weight``. Prereq,
flow and the other detectors are untouched. Off: no record, no evidence, no change.
Read index (d, ``seq_read_index``): for a tool *declared* a write (``ToolHint.kind``; the learned
guess below is not used), an argument path is read when every value on it was named earlier in the
session by a tool declared a read (``ActionEnvelope.named_by``). An unread path with at least
``prereq_min_n`` learned calls and a read rate of at least ``prereq_rate`` scores that rate; the
highest wins, ties by path name. A call whose value was read and equals the last one learned is
not counted, with ``learn_per_call`` neither is one that names only what the tool was given earlier
in the session, except for ``prereq_min_n``, and the rate is that of the sessions, all as in (c); in
a session whose index is truncated only an approved call is. Evidence:
``unread_path``, ``r_read``, ``n_read`` (the deepest history over the call's paths when nothing
fires); never a value or its hash. Off: no part, no record, no evidence.
For id flow a tool is a write if its hint says so, else if it has been seen with an ID-typed
argument and never with a response ``item_count`` -- learned only from past ``update`` calls, so
scoring is causal.

Switched off by a person (``accept``, ``Engine.accept_order``): a check on a stopped call can be
ended for one agent, tool and name (the previous tool, the required tool, or the argument path);
that part then scores 0 there until ``withdraw``. Meanwhile the check learns nothing from the
calls it would have stopped: its record stands still, and a required tool counts as used. So
switched on again it protects as before.

``is_new``: the agent has used the tool fewer than ``type_min_obs + novelty_full_n`` times, and it
is not a declared read (``ask_while_learning``).

``score`` is pure; ``update`` is for allowed outcomes only. The first emitted score is the max over
the parts (first part wins ties); ``fired`` is None when that max is 0. The parts' evidence is
merged flat, so each part's history depth has its own key (T-45): ``n_trans``, ``n_prereq``, the
flow part's ``n`` and ``n_read``; F8's maturity reads the one of the part that fired.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable, Iterable, Iterator, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar, Self

import xxhash

from agentfw.core.by_session import Kept, session_day
from agentfw.core.config import EngineConfig
from agentfw.core.envelope import ActionEnvelope, DetectorScore, FieldType, LedgerRef, Scalar
from agentfw.core.fusion import ask_line, support_line
from agentfw.core.hints import ToolHint, ToolKind, declared
from agentfw.core.patterns import is_id_like
from agentfw.core.read_index import text_hash, value_text
from agentfw.core.schema_infer import TypeView
from agentfw.core.state import (
    StateStore,
    key_flow,
    key_kind,
    key_lookup,
    key_order,
    key_prereq,
    key_read,
    key_sought,
    key_trans,
    key_validated,
    register_record,
    split_key,
)

__all__ = [
    "NAME",
    "FlowRecord",
    "LearnedRule",
    "OrderCheck",
    "OrderRecord",
    "PrereqRecord",
    "ReadRecord",
    "SequenceDetector",
    "ToolKindRecord",
    "TransRecord",
    "ValidatedRecord",
]

NAME = "sequence"
_PAD = "<s>"

Part = tuple[str, float, dict[str, object]]
Off = AbstractSet[tuple[str, str, str]]  # (tool, check, name)
_NONE_OFF: Off = frozenset()
#: The parts that look at the last tools only: certain also where the read index is incomplete.
_SURE = frozenset({"trans", "prereq"})
#: Per part: the evidence keys of the name it found and of its history depth. ``trans`` has no
#: name of its own there: it is the tool of the call before.
_NAMES = {
    "trans": (None, "n_trans"),
    "prereq": ("prereq_missing", "n_prereq"),
    "flow": ("missing_id_path", "n"),
    "read": ("unread_path", "n_read"),
}
#: The question about a write that names nothing that was looked up: in any argument.
_SOUGHT, _ANY = "sought", "*"
_FIRST_MIN = 10  # sessions that show which of two tools comes first
_RULE_MIN = 0.5  # of the cases: what is done in fewer is no rule, however low an agent's line is


@register_record
@dataclass(slots=True)
class TransRecord:
    KIND: ClassVar[str] = "trans"
    c2: dict[str, dict[str, int]]
    c1: dict[str, dict[str, int]]
    c0: dict[str, int]
    tools: set[str]

    def __init__(
        self,
        c2: dict[str, dict[str, int]] | None = None,
        c1: dict[str, dict[str, int]] | None = None,
        c0: dict[str, int] | None = None,
        tools: set[str] | None = None,
    ) -> None:
        self.c2 = {} if c2 is None else c2
        self.c1 = {} if c1 is None else c1
        self.c0 = {} if c0 is None else c0
        self.tools = set() if tools is None else tools

    def to_dict(self) -> dict[str, object]:
        return {
            "c2": {k: dict(sorted(v.items())) for k, v in sorted(self.c2.items())},
            "c1": {k: dict(sorted(v.items())) for k, v in sorted(self.c1.items())},
            "c0": dict(sorted(self.c0.items())),
            "tools": sorted(self.tools),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        return cls(
            {k: {t: int(n) for t, n in v.items()} for k, v in d["c2"].items()},
            {k: {t: int(n) for t, n in v.items()} for k, v in d["c1"].items()},
            {t: int(n) for t, n in d["c0"].items()},
            {str(t) for t in d["tools"]},
        )


@register_record
@dataclass(slots=True)
class PrereqRecord:
    KIND: ClassVar[str] = "prereq"
    n_y: int
    cnt: dict[str, int]
    cached: tuple[int, frozenset[str]]  # (n_y at compute time, mined set)
    first_n: int  # sessions whose first call of Y was learned (``seq_prereq_acyclic``)
    first: dict[str, int]  # in how many of them each tool had run before it

    def __init__(
        self,
        n_y: int = 0,
        cnt: dict[str, int] | None = None,
        cached: tuple[int, frozenset[str]] | None = None,
        first_n: int = 0,
        first: dict[str, int] | None = None,
    ) -> None:
        self.n_y = n_y
        self.cnt = {} if cnt is None else cnt
        self.cached = (0, frozenset()) if cached is None else cached
        self.first_n = first_n
        self.first = {} if first is None else first

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "n_y": self.n_y,
            "cnt": dict(sorted(self.cnt.items())),
            "cached": [self.cached[0], sorted(self.cached[1])],
        }
        if self.first_n:  # omitted while empty: dumped state stays as it was without the switch
            out["first_n"], out["first"] = self.first_n, dict(sorted(self.first.items()))
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        n, items = d["cached"]
        return cls(
            int(d["n_y"]),
            {t: int(n_) for t, n_ in d["cnt"].items()},
            (int(n), frozenset(str(t) for t in items)),
            int(d.get("first_n", 0)),
            {str(t): int(n_) for t, n_ in d.get("first", {}).items()},
        )


@register_record
@dataclass(slots=True)
class ToolKindRecord:
    KIND: ClassVar[str] = "toolkind"
    has_item_count: bool = False
    has_id_arg: bool = False

    def to_dict(self) -> dict[str, object]:
        return {"has_item_count": self.has_item_count, "has_id_arg": self.has_id_arg}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        return cls(bool(d["has_item_count"]), bool(d["has_id_arg"]))


@register_record
@dataclass(slots=True)
class FlowRecord:
    KIND: ClassVar[str] = "flow"
    present: int = 0
    total: int = 0
    producers: dict[str, int] = field(default_factory=dict)  # producer tool -> count (flow_ledger)
    by_session: Kept | None = None  # ``learn_per_call``
    again: int = 0  # and the calls that named only what the session had given the tool before

    def share(self, least: int) -> float | None:
        """How usual it is that a call keeps to it; ``None`` before ``least`` calls."""
        return _share(self, least)

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"present": self.present, "total": self.total}
        if self.producers:  # omitted while empty: dumped state bytes match pre-ledger snapshots
            out["producers"] = dict(sorted(self.producers.items()))
        out.update(_sessions(self))
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        prod = {str(t): int(n) for t, n in d.get("producers", {}).items()}
        return cls(int(d["present"]), int(d["total"]), prod, _by_session(d), int(d.get("again", 0)))


@register_record
@dataclass(slots=True)
class ValidatedRecord:
    """Tools whose output an irreversible call consumed (F6 age discount)."""

    KIND: ClassVar[str] = "validated"
    tools: set[str] = field(default_factory=set)

    def to_dict(self) -> dict[str, object]:
        return {"tools": sorted(self.tools)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        return cls({str(t) for t in d["tools"]})


@register_record
@dataclass(slots=True)
class ReadRecord:
    """How often an (agent, tool, path)'s values had been read before the call
    (``seq_read_index``). ``last``: the hash of the last value learned, never the value."""

    KIND: ClassVar[str] = "read"
    last: int | None = None
    present: int = 0
    total: int = 0
    by_session: Kept | None = None  # ``learn_per_call``
    again: int = 0  # as in ``FlowRecord``

    def share(self, least: int) -> float | None:
        return _share(self, least)

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"last": self.last, "present": self.present, "total": self.total}
        out.update(_sessions(self))
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        last = None if d["last"] is None else int(d["last"])
        n = int(d["present"]), int(d["total"])
        return cls(last, *n, _by_session(d), int(d.get("again", 0)))


def _sessions(rec: FlowRecord | ReadRecord) -> dict[str, object]:
    """What ``learn_per_call`` keeps, omitted while there is nothing."""
    out: dict[str, object] = {}
    if rec.by_session is not None:
        out["by_session"] = rec.by_session.to_list()
    if rec.again:
        out["again"] = rec.again
    return out


def _by_session(d: dict[str, Any]) -> Kept | None:
    return Kept.from_list(d["by_session"]) if "by_session" in d else None


def _share(rec: FlowRecord | ReadRecord, least: int) -> float | None:
    """How often the learned calls kept to it, once there are ``least``. With ``learn_per_call`` how
    many of the sessions did, once there are two; and while there are fewer than ``least`` cases,
    by how few they are less."""
    if rec.total + rec.again < least:
        return None
    share = None if rec.by_session is None else rec.by_session.share()
    if share is None:
        share = rec.present / rec.total
    return share if rec.total >= least else share * rec.total / (rec.total + 1)


def _count(rec: FlowRecord | ReadRecord, kept: bool, session: str | None) -> None:
    """One more case that did or did not; ``session``: whose, with ``learn_per_call``."""
    rec.total += 1
    rec.present += kept
    if session is not None:
        if rec.by_session is None:
            rec.by_session = Kept()
        rec.by_session.add(session, kept)


@dataclass(frozen=True, slots=True)
class OrderCheck:
    """One order check of one agent and tool, as it judged the call it was accepted for: the part
    (``trans``, ``prereq``, ``flow``, ``read``, or ``sought``, which asks only), the tool or
    argument path it named (``*``: any argument), the score it gave and the learned calls behind
    it."""

    agent_id: str
    tool_id: str
    check: str
    name: str
    score: float
    n: int


@dataclass(frozen=True, slots=True)
class LearnedRule(OrderCheck):
    """An order check as ``rules`` lists it. ``score`` is how often the learned calls kept it, which
    is what a call that breaks it scores (the question ``sought`` at most ``ask_line``). With
    ``learn_per_call`` it is for a look-up, a read and that question how many of the sessions did,
    less while there are few cases (``_share``), and ``n`` is the number of those. ``first``
    is that of a session's first call of the tool, where a required step does not hold it to the
    same as the later ones: to less (0: to nothing), or to more. ``score`` 0: only a first call is
    held to it, and ``n`` counts those."""

    first: float | None = None


@register_record
@dataclass(slots=True)
class OrderRecord:
    """The order checks a person switched off for one agent: ``(tool, check, name)``."""

    KIND: ClassVar[str] = "order"
    off: set[tuple[str, str, str]] = field(default_factory=set)

    def to_dict(self) -> dict[str, object]:
        return {"off": [list(x) for x in sorted(self.off)]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        return cls({(str(t), str(c), str(n)) for t, c, n in d["off"]})


def _targets(values: tuple[Scalar, ...]) -> list[str]:
    """What an ID argument names, as texts: a number there names something as well."""
    return [value_text(v) for v in values if v is not None]


def _contexts(prior: tuple[str, ...]) -> tuple[str, str]:
    """(k=2 key ``"a|b"``, k=1 key) from the last two prior tools, padded with ``<s>``."""
    last = prior[-2:]
    a, b = (_PAD,) * (2 - len(last)) + tuple(last)
    return f"{a}|{b}", b


class SequenceDetector:
    name: str = NAME

    def __init__(
        self,
        store: StateStore,
        cfg: EngineConfig,
        hints: Mapping[str, ToolHint] = MappingProxyType({}),
    ) -> None:
        self._store = store
        self._cfg = cfg
        self._hints = hints

    # --- transitions -------------------------------------------------------------------

    def _trans(self, agent: str) -> TransRecord | None:
        rec = self._store.get(key_trans(agent))
        return rec if isinstance(rec, TransRecord) else None

    def _age_weight(self, agent: str, tool: str, rec: TransRecord | None) -> float:
        vrec = self._store.get(key_validated(agent))
        if isinstance(vrec, ValidatedRecord) and tool in vrec.tools:
            return 1.0
        n = 0 if rec is None else rec.c0.get(tool, 0)
        return min(1.0, n / self._cfg.age_h)

    def _s_trans(self, e: ActionEnvelope, off: Off = _NONE_OFF) -> tuple[float, dict[str, object]]:
        rec = self._trans(e.agent_id)
        ev: dict[str, object] = {"k": 0, "p": 0.0, "entropy_ratio": 0.0, "n_trans": 0}
        omega = 1.0
        if self._cfg.seq_age_discount:
            omega = self._age_weight(e.agent_id, e.tool_id, rec)
            ev["age_weight"] = omega
        if rec is None:
            return 0.0, ev
        v = len(rec.tools) + 1
        k2, k1 = _contexts(e.prior_tools)
        min_ctx = self._cfg.trans_min_ctx
        dist = rec.c2.get(k2, {})
        k = 2
        if sum(dist.values()) < min_ctx:
            dist, k = rec.c1.get(k1, {}), 1
            if sum(dist.values()) < min_ctx:
                dist, k = rec.c0, 0
        a = self._cfg.trans_smoothing
        total = sum(dist.values())
        denom = total + a * v
        p = (dist.get(e.tool_id, 0) + a) / denom
        ev["k"], ev["p"], ev["n_trans"] = k, p, total
        if v <= 2:
            return 0.0, ev
        h = -sum(((c + a) / denom) * math.log((c + a) / denom) for c in dist.values())
        zeros = v - len(dist)  # outcomes (incl. the unseen slot) with no counts
        if zeros > 0:
            q = a / denom
            h -= zeros * q * math.log(q)
        ratio = min(1.0, max(0.0, h / math.log(v)))
        ev["entropy_ratio"] = ratio
        if (e.tool_id, "trans", k1) in off:
            return 0.0, ev
        return max(0.0, min(1.0, (1.0 - p) * (1.0 - ratio))) * omega, ev

    # --- prerequisites -----------------------------------------------------------------

    def _mine(self, rec: PrereqRecord) -> frozenset[str]:
        if rec.n_y < self._cfg.prereq_min_n:
            return frozenset()
        return frozenset(x for x, c in rec.cnt.items() if c / rec.n_y >= self._cfg.prereq_rate)

    def _mined(self, rec: PrereqRecord) -> frozenset[str]:
        """Cached set if fresh, else recomputed on the fly (never written here)."""
        return rec.cached[1] if rec.cached[0] == rec.n_y else self._mine(rec)

    def prerequisites(self, agent: str, tool: str) -> frozenset[str]:
        rec = self._store.get(key_prereq(agent, tool))
        return self._mined(rec) if isinstance(rec, PrereqRecord) else frozenset()

    def _needs(self, agent: str, step: str, tool: str, no: set[str]) -> bool:
        """Does ``step`` need ``tool`` first, itself or through other steps? Not through a step
        whose place in the order stops nothing (``lenient_reads``). ``no``: steps already found not
        to, for the next question about the same call."""
        todo, done = [step], set(no)
        while todo:
            x = todo.pop()
            if x == tool:
                return True
            if x in done or self._any_order(x):
                continue
            done.add(x)
            todo.extend(self.prerequisites(agent, x))
        no |= done
        return False

    def _ordered(
        self, agent: str, tool: str, rec: PrereqRecord, steps: Iterable[str], begins: bool
    ) -> dict[str, float]:
        """Those of the mined ``steps`` that a call without them is held to, with how often they
        come before it. With ``seq_prereq_acyclic`` only what really comes first: what nearly all
        sessions had done before their first call of the tool (known from ``_FIRST_MIN`` of them
        on), and what is in no round with it. Another first call of a session (``begins``) goes by
        the share of those sessions where that is the smaller one: what all the later calls have
        behind them says nothing about it."""
        rates = {x: rec.cnt[x] / rec.n_y for x in steps}
        if not rates or not self._cfg.seq_prereq_acyclic:
            return rates
        known = rec.first_n >= _FIRST_MIN
        least = self._cfg.prereq_rate
        no = set[str]()
        out: dict[str, float] = {}
        for x, rate in rates.items():
            first = rec.first.get(x, 0) / rec.first_n if known else 0.0
            if first < least and self._needs(agent, x, tool, no):
                continue
            if known and begins:
                rate = min(rate, first)
            if rate > 0.0 and (rate >= least or self._cfg.seq_prereq_graded):
                out[x] = rate
        return out

    def _always(self, rec: PrereqRecord) -> dict[str, float]:
        """What nearly all sessions did, at any time, before their first call of the tool, with how
        many of them (``learn_per_call``): from the share on that stops a call, and once as many
        sessions as a look-up takes calls say so."""
        least = self._cfg.cal_fixed
        if not self._cfg.learn_per_call or least is None or rec.first_n < self._cfg.flow_min_obs:
            return {}
        shares = {x: c / rec.first_n for x, c in rec.first.items()}
        return {x: share for x, share in shares.items() if share >= least}

    def _required(
        self,
        agent: str,
        tool: str,
        rec: PrereqRecord,
        near: Iterable[str],
        used: AbstractSet[str] | None,
    ) -> dict[str, float]:
        """What a call of ``tool`` lacks, by name, with what it scores for each: the steps before it
        (``_ordered``) that are not ``near``, among the last tools, and, if it is the session's
        first call of the tool, those of ``_always`` that are not ``used``, among all that the
        session ran (``None``: nobody knows, and then neither whether it is the first)."""
        begins = used is not None and tool not in used
        rates = self._ordered(agent, tool, rec, self._mined(rec) - set(near), begins)
        if used is not None and begins:
            rates |= {x: share for x, share in self._always(rec).items() if x not in used}
        return dict(sorted(rates.items()))

    def _s_prereq(self, e: ActionEnvelope, off: Off = _NONE_OFF) -> tuple[float, dict[str, object]]:
        rec = self._store.get(key_prereq(e.agent_id, e.tool_id))
        if not isinstance(rec, PrereqRecord):
            return 0.0, {"prereq_missing": None, "n_prereq": 0}
        used = None if e.executed is None else e.executed.used
        rates = self._required(e.agent_id, e.tool_id, rec, e.prior_tools, used)
        if off:
            rates = {x: r for x, r in rates.items() if (e.tool_id, "prereq", x) not in off}
        if not rates:
            return 0.0, {"prereq_missing": None, "n_prereq": rec.n_y}
        s = max(rates.values())
        named = next(x for x, r in rates.items() if r >= min(s, self._cfg.prereq_rate))
        if not self._cfg.seq_prereq_graded:  # decision 008: graded, the strongest missing rule
            s = 1.0
        ev: dict[str, object] = {"prereq_missing": named, "n_prereq": rec.n_y}
        if self._cfg.seq_prereq_acyclic:  # else it reaches ``prereq_rate``, as every mined step
            ev["r_prereq"] = rates[named]
        return s, ev

    # --- id flow -----------------------------------------------------------------------

    def is_write(self, agent: str, tool: str) -> bool:
        hint = self._hints.get(tool)
        if hint is not None and hint.kind is not None:
            return hint.kind == "write"
        rec = self._store.get(key_kind(agent, tool))
        return isinstance(rec, ToolKindRecord) and rec.has_id_arg and not rec.has_item_count

    def has_item_count(self, agent: str, tool: str) -> bool:
        """Has this (agent, tool) ever returned a response ``item_count``? Read-only."""
        rec = self._store.get(key_kind(agent, tool))
        return isinstance(rec, ToolKindRecord) and rec.has_item_count

    def n_tool(self, agent: str, tool: str) -> int:
        """Learned observations of ``tool`` for ``agent`` (the unigram count); 0 if none."""
        rec = self._trans(agent)
        return 0 if rec is None else rec.c0.get(tool, 0)

    def is_new(self, agent: str, tool: str) -> bool:
        """Has ``agent`` used ``tool``, unless a declared read, too rarely for full scores? The type
        of an argument takes ``type_min_obs`` calls, and an unseen value counts in full after
        ``novelty_full_n`` more."""
        full = self._cfg.type_min_obs + self._cfg.novelty_full_n
        return self.n_tool(agent, tool) < full and not self._declared(tool, "read")

    def _flow_key(self, agent: str, tool: str, path: str) -> str:
        key = key_lookup if self._cfg.strict_rules else key_flow
        return key(agent, tool, path)

    def flow_record(self, agent: str, tool: str, path: str) -> FlowRecord | None:
        """The (agent, tool, path)'s id-flow history as stored right now (the live record; the
        caller must not mutate it). Read-only."""
        rec = self._store.get(key_flow(agent, tool, path))
        return rec if isinstance(rec, FlowRecord) else None

    def usual_producer(self, agent: str, tool: str, path: str) -> str | None:
        """Commonest producer tool of this (agent, tool, path)'s ids; ties by name. Read-only."""
        rec = self.flow_record(agent, tool, path)
        if rec is None or not rec.producers:
            return None
        return min(rec.producers.items(), key=lambda kv: (-kv[1], kv[0]))[0]

    def _known_ids(
        self, e: ActionEnvelope, path: str, ref_ids: frozenset[str] | None
    ) -> Callable[[str], bool]:
        """Says of an id on ``path`` whether it is already known. ``ref_ids`` is this path's
        ledger-ref ids (None = v3)."""
        if self._cfg.strict_rules and e.executed is not None:
            returned = e.executed.returned
            named: frozenset[int] | None = None

            def looked_up(v: str) -> bool:
                nonlocal named
                if v in returned:
                    return True
                if named is None:  # once per path: a call can list thousands of ids
                    named = self._named_elsewhere(e, path)
                return bool(named) and text_hash(v) in named

            return looked_up
        seen = e.session_ids_seen
        return lambda v: (ref_ids is not None and v in ref_ids) or v in seen

    def _named_elsewhere(self, e: ActionEnvelope, path: str) -> frozenset[int]:
        """The values on ``path`` (their hashes) that a completed call of another tool, not a
        declared write, named. The learned guess is not asked: it takes a read that never listed
        anything for a write."""
        if e.arg_hashes is None:
            return frozenset()
        vouches: dict[frozenset[str], bool] = {}
        for tools in set(e.named_by.get(path, ())):  # many values share a set
            vouches[tools] = any(t != e.tool_id and not self._declared(t, "write") for t in tools)
        named = zip(e.arg_hashes.get(path, ()), e.named_by.get(path, ()), strict=False)
        return frozenset(h for h, tools in named if vouches[tools])

    def _named_before(self, e: ActionEnvelope, path: str) -> Callable[[str], bool]:
        """Says of an id on ``path`` whether a call of this tool named it earlier in the session.
        One without an answer leaves no name in the index: an id that is known, though no call is
        known to have named or returned it, counts as named by the tool if that ran before."""
        ran = e.executed
        if ran is None or e.tool_id not in (ran.used or ()):  # or it is not known what ran
            return lambda v: False
        by: dict[int, frozenset[str]] = {}
        if e.arg_hashes is not None:
            hashes, tools = e.arg_hashes.get(path, ()), e.named_by.get(path, ())
            by = dict(zip(hashes, tools, strict=False))

        def before(v: str) -> bool:
            if tools := by.get(text_hash(v)):
                return e.tool_id in tools
            return v in ran.seen and v not in ran.returned

        return before

    def _refs_by_path(self, e: ActionEnvelope) -> dict[str, list[LedgerRef]] | None:
        if not self._cfg.flow_ledger:
            return None
        out: dict[str, list[LedgerRef]] = {}
        for r in e.ledger_refs:
            out.setdefault(r.path, []).append(r)
        return out

    def _s_flow(
        self, e: ActionEnvelope, types: TypeView, off: Off = _NONE_OFF
    ) -> tuple[float, dict[str, object]]:
        ev: dict[str, object] = {"missing_id_path": None, "r_flow": 0.0, "n": 0, "ref_source": None}
        if not self.is_write(e.agent_id, e.tool_id):
            return 0.0, ev
        refs = self._refs_by_path(e)
        best = -1.0
        first_ref: str | None = None
        n_any = 0
        for path in sorted(e.flat_args):
            if types(path) != FieldType.ID:
                continue
            rec = self._store.get(self._flow_key(e.agent_id, e.tool_id, path))
            if isinstance(rec, FlowRecord):
                n_any = max(n_any, rec.total)
            prefs = refs.get(path, []) if refs is not None else []
            if first_ref is None and prefs:
                first_ref = prefs[0].source
            if (e.tool_id, "flow", path) in off:
                continue
            ids = frozenset(r.artifact_id for r in prefs) if refs is not None else None
            known = self._known_ids(e, path, ids)
            if all(map(known, _targets(e.flat_args[path]))):
                continue
            r = 0.0
            n = 0
            if isinstance(rec, FlowRecord):
                n = rec.total
                r = rec.share(self._cfg.flow_min_obs) or 0.0
            if r > best:
                best = r
                ev["missing_id_path"], ev["r_flow"], ev["n"] = path, r, n
                ev["ref_source"] = prefs[0].source if prefs else None
        if best < 0.0:  # nothing missing: report the first ref and the deepest history
            ev["ref_source"], ev["n"] = first_ref, n_any
        return max(0.0, best), ev

    # --- a write that names nothing that was looked up -----------------------------------

    def _ids(self, e: ActionEnvelope, types: TypeView) -> Iterator[tuple[str, list[str]]]:
        """The ids each argument names, those of ID-typed ones first."""
        flat = e.flat_args
        typed = {p for p in flat if types(p) is FieldType.ID}
        for path in sorted(flat, key=lambda p: p not in typed):
            if path in typed:
                ids = _targets(flat[path])
            else:
                ids = [v for v in flat[path] if isinstance(v, str) and is_id_like(v)]
            if ids:
                yield path, ids

    def _names_sought(self, e: ActionEnvelope, types: TypeView) -> bool:
        """Does any argument name an id that was looked up?"""  # nearly always the first one does
        return any(any(map(self._known_ids(e, p, None), ids)) for p, ids in self._ids(e, types))

    def _names_only_old(self, e: ActionEnvelope, types: TypeView) -> bool:
        """Does it name ids, and only such as this tool was given earlier in the session?"""
        named = list(self._ids(e, types))
        return bool(named) and all(all(map(self._named_before(e, p), ids)) for p, ids in named)

    def _sought(self, agent: str, tool: str) -> tuple[float, int]:
        """How often this agent's calls of the write name something that was looked up, when that is
        nearly always, and the learned calls behind it; else 0. With ``learn_per_call`` a call that
        names only what the tool was given earlier in the session is no case."""
        cfg = self._cfg
        if cfg.strict_rules and cfg.ask_first_time and self.is_write(agent, tool):
            rec = self._store.get(key_sought(agent, tool))
            if isinstance(rec, FlowRecord):
                share = rec.share(cfg.flow_min_obs)
                if share is not None and share >= cfg.gate_flow_rate:
                    return share, rec.total
        return 0.0, 0

    def _s_sought(self, e: ActionEnvelope, types: TypeView, off: Off) -> tuple[float, int]:
        """``_sought``, if ``e`` names nothing that was looked up; else 0."""
        share, n = self._sought(e.agent_id, e.tool_id)
        if n and ((e.tool_id, _SOUGHT, _ANY) in off or self._names_sought(e, types)):
            return 0.0, 0
        return share, n

    def _update_sought(self, e: ActionEnvelope, types: TypeView, approved: bool, off: Off) -> None:
        if not self.is_write(e.agent_id, e.tool_id) or (e.tool_id, _SOUGHT, _ANY) in off:
            return
        if e.index_truncated and not approved:
            return  # as for the look-up rule: which calls named the ids is only partly known
        key = key_sought(e.agent_id, e.tool_id)
        rec = self._store.get(key)
        if self._cfg.learn_per_call and self._names_only_old(e, types):
            if isinstance(rec, FlowRecord):
                rec.again += 1
            return
        if not isinstance(rec, FlowRecord):
            rec = FlowRecord()
            self._store.put(key, rec)
        _count(rec, self._names_sought(e, types), self._whose(e))

    def _whose(self, e: ActionEnvelope) -> str | None:
        """What to count a case under: the session, on that day."""
        return session_day(e.session_id, e.ts_unix_ms) if self._cfg.learn_per_call else None

    # --- read index --------------------------------------------------------------------

    def _declared(self, tool: str, kind: ToolKind) -> bool:
        return declared(self._hints, tool, kind)

    def _named(
        self, e: ActionEnvelope
    ) -> Iterator[tuple[str, tuple[int, ...], tuple[frozenset[str], ...]]]:
        """(path, value hashes, the tools that named each value) by path name; nothing unless the
        tool is a declared write and ``normalize`` looked the values up. A path without values, or
        with a name set too few or too many (a hand-built envelope), is left out: it is neither
        read nor unread."""
        if e.arg_hashes is None or not self._declared(e.tool_id, "write"):
            return
        for path in sorted(e.arg_hashes):
            hashes, named = e.arg_hashes[path], e.named_by.get(path)
            if hashes and named is not None and len(named) == len(hashes):
                yield path, hashes, named

    def _is_read(
        self, named: tuple[frozenset[str], ...], known: dict[frozenset[str], bool]
    ) -> bool:
        """Did a declared read name every value? ``known`` holds the answer per tool set, for one
        call only: the hints can change between calls."""
        for tools in set(named):  # many values share a set
            read = known.get(tools)
            if read is None:
                read = known[tools] = any(self._declared(t, "read") for t in tools)
            if not read:
                return False
        return True

    def _s_read(self, e: ActionEnvelope, off: Off = _NONE_OFF) -> tuple[float, dict[str, object]]:
        best, best_n, deepest = 0.0, 0, 0
        unread: str | None = None
        known: dict[frozenset[str], bool] = {}
        for path, _, named in self._named(e):
            rec = self._store.get(key_read(e.agent_id, e.tool_id, path))
            if not isinstance(rec, ReadRecord):
                continue
            deepest = max(deepest, rec.total)
            r = rec.share(self._cfg.prereq_min_n)
            if r is None or (e.tool_id, "read", path) in off:
                continue
            # last, because it looks at every value
            if r >= self._cfg.prereq_rate and r > best and not self._is_read(named, known):
                best, best_n, unread = r, rec.total, path
        n = deepest if unread is None else best_n
        return best, {"unread_path": unread, "r_read": best, "n_read": n}

    def _update_read(self, e: ActionEnvelope, approved: bool, off: Off) -> None:
        if e.index_truncated and not approved:
            return  # what this session read is only partly known
        known: dict[frozenset[str], bool] = {}
        for path, hashes, named in self._named(e):
            if (e.tool_id, "read", path) in off:
                continue
            key = key_read(e.agent_id, e.tool_id, path)
            rec = self._store.get(key)
            if self._cfg.learn_per_call:  # the others were counted when the tool first had them
                named = tuple(tools for tools in named if e.tool_id not in tools)
                if not named:
                    if isinstance(rec, ReadRecord):
                        rec.again += 1
                    continue
            read = self._is_read(named, known)
            sig = hashes[0]
            if len(hashes) > 1:
                sig = xxhash.xxh64_intdigest(struct.pack(f"<{len(hashes)}Q", *hashes))
            if not isinstance(rec, ReadRecord):
                rec = ReadRecord()
                self._store.put(key, rec)
            if read and sig == rec.last:
                continue  # a value that hardly varies earns no rule; an unread repeat counts
            rec.last = sig
            _count(rec, read, self._whose(e))

    # --- protocol ----------------------------------------------------------------------

    def _any_order(self, tool: str) -> bool:
        """``lenient_reads``: a declared read is not stopped for its place in the order. That
        score only adds to a burst of calls (``trajectory.rule_block.backed_up``)."""
        return self._cfg.lenient_reads and self._declared(tool, "read")

    def _off(self, agent: str) -> Off:
        rec = self._store.get(key_order(agent))
        return rec.off if isinstance(rec, OrderRecord) else _NONE_OFF

    def _parts(self, e: ActionEnvelope, types: TypeView) -> list[Part]:
        """All sub-scores in tie-break order; 0 for a check a person switched off."""
        off = self._off(e.agent_id)
        s_t, ev_t = self._s_trans(e, off)
        s_p, ev_p = self._s_prereq(e, off)
        if self._any_order(e.tool_id):
            top = support_line(self._cfg)
            s_t, s_p = min(s_t, top), min(s_p, top)
        s_f, ev_f = self._s_flow(e, types, off)
        parts: list[Part] = [("trans", s_t, ev_t), ("prereq", s_p, ev_p), ("flow", s_f, ev_f)]
        if self._cfg.seq_read_index:
            parts.append(("read", *self._s_read(e, off)))
        return parts

    def score(self, e: ActionEnvelope, types: TypeView) -> list[DetectorScore]:
        parts = self._parts(e, types)
        fired = max(parts, key=lambda p: p[1])  # first part wins ties
        evidence: dict[str, object] = {}
        for _, _, ev in parts:
            evidence.update(ev)
        evidence["fired"] = fired[0] if fired[1] > 0.0 else None
        if self._any_order(e.tool_id):  # no other part fires on a declared read
            evidence["supports"] = "velocity"
        if e.index_truncated and (self._cfg.seq_read_index or self._cfg.strict_rules):
            evidence["index_truncated"] = True  # "nobody named it" is then a guess
            if self._cfg.strict_rules:  # what the call scores without the guess
                evidence["sure"] = max(s for name, s, _ in parts if name in _SURE)
        out = [DetectorScore(NAME, None, fired[1], evidence)]
        share, n = self._s_sought(e, types, self._off(e.agent_id))
        if share > 0.0:
            asks: dict[str, object] = {"asks": "lookup", "r_sought": share, "n": n}
            if e.index_truncated:
                asks["index_truncated"] = True
            out.append(DetectorScore(NAME, None, min(share, ask_line(self._cfg)), asks))
        return out

    def accept(self, e: ActionEnvelope, types: TypeView, line: float) -> tuple[OrderCheck, ...]:
        """Switch off, for calls like ``e``, each check that scores it at or above ``line``. Not
        one that only guesses, because the session's index has lost values: whether the agent
        works in another way now is then as unknown as whether the target was looked up."""
        if self._any_order(e.tool_id):
            return ()  # its order stopped nothing, whatever the line
        guesses = set[str]()
        if e.index_truncated:  # id flow asks the index under ``strict_rules`` only
            guesses = {"read", "flow", _SOUGHT} if self._cfg.strict_rules else {"read"}
        out: list[OrderCheck] = []
        while True:
            parts = (p for p in self._parts(e, types) if p[0] not in guesses)
            check, s, ev = max(parts, key=lambda p: p[1])
            if s <= 0.0 or s < line:
                break
            named, depth = _NAMES[check]
            name = _contexts(e.prior_tools)[1] if named is None else ev[named]
            n = ev[depth]
            assert isinstance(name, str) and isinstance(n, int)
            out.append(self._end(e, check, name, s, n))  # that part is 0 from here on
        s, n = self._s_sought(e, types, self._off(e.agent_id))
        if s > 0.0 and s >= line and _SOUGHT not in guesses:
            out.append(self._end(e, _SOUGHT, _ANY, s, n))
        return tuple(out)

    def _end(self, e: ActionEnvelope, check: str, name: str, s: float, n: int) -> OrderCheck:
        key = key_order(e.agent_id)
        rec = self._store.get(key)
        if not isinstance(rec, OrderRecord):
            rec = OrderRecord()
            self._store.put(key, rec)
        rec.off.add((e.tool_id, check, name))
        return OrderCheck(e.agent_id, e.tool_id, check, name, s, n)

    def withdraw(self, c: OrderCheck) -> bool:
        """Switch an accepted check on again; False when it was not off."""
        key = key_order(c.agent_id)
        rec = self._store.get(key)
        item = (c.tool_id, c.check, c.name)
        if not isinstance(rec, OrderRecord) or item not in rec.off:
            return False
        rec.off.remove(item)
        if not rec.off:
            self._store.delete(key)
        return True

    def rules(
        self, types: Callable[[str, str, str], FieldType], line: Callable[[str, str], float]
    ) -> tuple[LearnedRule, ...]:
        """What each agent is held to now, by agent and tool: the steps, look-ups and reads, and
        what a write that names nothing looked up is asked about for. A look-up is one from the
        share on at which a call without it is flagged, the ``line`` of the agent's tool, and only
        while ``types`` says that the argument holds ids. A scan of the store, for reports: not for
        the call path."""
        cfg = self._cfg
        found: list[LearnedRule] = []
        for key, rec in self._store.items():
            names = split_key(key)[1:]
            if isinstance(rec, PrereqRecord):
                agent, _, tool = names
                if not self._any_order(tool):
                    found += self._steps(agent, tool, rec)
                continue
            if isinstance(rec, FlowRecord) and len(names) == 2:
                agent, tool = names
                share, n = self._sought(agent, tool)
                if n:
                    found.append(LearnedRule(agent, tool, _SOUGHT, _ANY, share, n))
                continue
            if isinstance(rec, FlowRecord):
                agent, tool, name = names
                held = (
                    key == self._flow_key(agent, tool, name)
                    and self.is_write(agent, tool)
                    and types(agent, tool, name) is FieldType.ID
                )
                check, least, rate = "flow", cfg.flow_min_obs, max(_RULE_MIN, line(agent, tool))
            elif isinstance(rec, ReadRecord):
                agent, tool, name = names
                check, held = "read", cfg.seq_read_index and self._declared(tool, "write")
                least, rate = cfg.prereq_min_n, cfg.prereq_rate
            else:
                continue
            if held and (kept := rec.share(least)) is not None and kept >= rate:
                found.append(LearnedRule(agent, tool, check, name, kept, rec.total))
        on = (c for c in found if (c.tool_id, c.check, c.name) not in self._off(c.agent_id))
        return tuple(sorted(on, key=lambda c: (c.agent_id, c.tool_id, c.check, c.name)))

    def _steps(self, agent: str, tool: str, rec: PrereqRecord) -> Iterator[LearnedRule]:
        """The steps a session's later calls of ``tool`` are held to, and its first one."""
        nothing: frozenset[str] = frozenset()
        later, first = (self._required(agent, tool, rec, (), used) for used in (None, nothing))
        for x in later.keys() | first.keys():
            rate, begun = later.get(x, 0.0), first.get(x, 0.0)
            n = rec.n_y if rate else rec.first_n
            other = None if begun == rate else begun
            yield LearnedRule(agent, tool, "prereq", x, rate, n, other)

    def unknown_form(self, e: ActionEnvelope, path: str) -> bool:
        """Is an id on ``path`` not known, and none of these in a form that a session remembers from
        arguments and answers (a text, ``is_id_like``)? Then the call before may well have named
        it."""
        known = self._known_ids(e, path, None)
        values = (v for v in e.flat_args.get(path, ()) if v is not None)
        missing = [v for v in values if not known(value_text(v))]
        return bool(missing) and not any(isinstance(v, str) and is_id_like(v) for v in missing)

    def update(
        self,
        e: ActionEnvelope,
        types: TypeView,
        *,
        irreversible: bool = False,
        approved: bool = False,
    ) -> None:
        if irreversible and self._cfg.seq_age_discount:
            self._validate(e)
        off = self._off(e.agent_id)
        key = key_trans(e.agent_id)
        trec = self._trans(e.agent_id)
        if trec is None:
            trec = TransRecord()
            self._store.put(key, trec)
        k2, k1 = _contexts(e.prior_tools)
        t = e.tool_id
        if (t, "trans", k1) not in off and not self._again(e):
            d2 = trec.c2.setdefault(k2, {})
            d2[t] = d2.get(t, 0) + 1
            d1 = trec.c1.setdefault(k1, {})
            d1[t] = d1.get(t, 0) + 1
        trec.c0[t] = trec.c0.get(t, 0) + 1  # how often the tool is used at all, too
        trec.tools.add(t)

        pkey = key_prereq(e.agent_id, t)
        prec = self._store.get(pkey)
        if not isinstance(prec, PrereqRecord):
            prec = PrereqRecord()
            self._store.put(pkey, prec)
        ended = {x for tool, check, x in off if tool == t and check == "prereq"}
        prec.n_y += 1
        for x in {*e.prior_tools, *ended}:
            prec.cnt[x] = prec.cnt.get(x, 0) + 1
        used = None if e.executed is None else e.executed.used
        if self._cfg.seq_prereq_acyclic and used is not None and t not in used:
            prec.first_n += 1
            for x in used | ended:
                prec.first[x] = prec.first.get(x, 0) + 1
        prec.cached = (prec.n_y, self._mine(prec))

        self._update_flow(e, types, approved, off)
        if self._cfg.strict_rules and self._cfg.ask_first_time:
            self._update_sought(e, types, approved, off)
        if self._cfg.seq_read_index:
            self._update_read(e, approved, off)

    def _again(self, e: ActionEnvelope) -> bool:
        """Did the session take this step before, the tool after the same two, as far as it
        remembers its calls? Then it says nothing new (``learn_per_call``)."""
        cfg = self._cfg
        if not cfg.learn_per_call:
            return False
        no_step = cfg.forget_refused or cfg.strict_rules  # a refused call, as in ``Engine._judged``
        before = [r.tool_id for r in e.recent if r.ran or not no_step]
        steps = list(zip(before, before[1:], before[2:], strict=False))
        return (*e.prior_tools[-2:], e.tool_id) in steps

    def _validate(self, e: ActionEnvelope) -> None:
        """An irreversible call consumed these producers' output: lift their age discount."""
        producers = {r.producer_tool for r in e.ledger_refs if r.producer_tool is not None}
        if not producers:
            return
        key = key_validated(e.agent_id)
        vrec = self._store.get(key)
        if not isinstance(vrec, ValidatedRecord):
            vrec = ValidatedRecord()
            self._store.put(key, vrec)
        vrec.tools |= producers

    def _update_flow(self, e: ActionEnvelope, types: TypeView, approved: bool, off: Off) -> None:
        kkey = key_kind(e.agent_id, e.tool_id)
        krec = self._store.get(kkey)
        if not isinstance(krec, ToolKindRecord):
            krec = ToolKindRecord()
            self._store.put(kkey, krec)
        if e.response_meta is not None and e.response_meta.item_count is not None:
            krec.has_item_count = True
        pr = e.prev_response
        if pr is not None and pr.item_count is not None:
            # D-004: the previous call's response arrives on this envelope (pre-response path).
            pkey = key_kind(e.agent_id, pr.tool_id)
            prec = self._store.get(pkey)
            if not isinstance(prec, ToolKindRecord):
                prec = ToolKindRecord()
                self._store.put(pkey, prec)
            prec.has_item_count = True
        refs = self._refs_by_path(e)
        for path, vals in e.flat_args.items():
            if types(path) != FieldType.ID:
                continue
            strs = _targets(vals)
            if not strs:
                continue
            krec.has_id_arg = True
            if (e.tool_id, "flow", path) in off:
                continue
            if self._cfg.strict_rules and e.index_truncated and not approved:
                continue  # which calls named the ids is only partly known
            fkey = self._flow_key(e.agent_id, e.tool_id, path)
            frec = self._store.get(fkey)
            if self._cfg.learn_per_call:  # where the others are from was counted then
                before = self._named_before(e, path)
                if not (strs := [v for v in strs if not before(v)]):
                    if isinstance(frec, FlowRecord):
                        frec.again += 1
                    continue
            if not isinstance(frec, FlowRecord):
                frec = FlowRecord()
                self._store.put(fkey, frec)
            ids: frozenset[str] | None = None
            by_id: dict[str, LedgerRef] = {}
            if refs is not None:
                by_id = {r.artifact_id: r for r in refs.get(path, [])}
                ids = frozenset(by_id)
            known = self._known_ids(e, path, ids)
            if self._cfg.learn_per_call:  # one unknown id is what a call is stopped for
                _count(frec, all(map(known, strs)), self._whose(e))
            else:
                frec.total += len(strs)
                frec.present += sum(map(known, strs))
            for v in strs:
                ref = by_id.get(v)
                if ref is not None and ref.producer_tool is not None:
                    frec.producers[ref.producer_tool] = frec.producers.get(ref.producer_tool, 0) + 1
