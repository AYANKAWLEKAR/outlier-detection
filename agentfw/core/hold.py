"""A2 (hold what the engine flags): the pattern key of a flagged call, the agent's recurrence
table of keys and its daily session counter.

``pattern_key`` / ``top_hit`` are pure, hold no raw id or freetext (an argument name that is data is
kept as a hash, ``names.record_name``) and read the scores of the four fused detectors only (a score
the engine reports without fusing it names no key). ``HoldTable``
keeps, per agent, one ``HoldRecord`` in the store: the keys with the sessions and qualifying days
each was flagged in (``touch``), and the distinct sessions of the agent's current UTC day with the
previous day's total (``observe_session``), which the day and share rule (``hold_min_share``)
reads.

The day and share rule trusts the envelope: the day is ``ts_unix_ms`` (UTC) and a session is
``session_id``, as the caller supplies them. Nothing here checks either against a clock or an
identity; the one guard is that a call dated before the agent's current day counts toward the
current day (its session and its touch alike). See decision 011
(``docs/decisions/011-a2-hold-flagged.md``) for what that leaves open.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Self

from agentfw.core.config import EngineConfig
from agentfw.core.envelope import ActionEnvelope, DetectorScore
from agentfw.core.names import record_name
from agentfw.core.state import StateStore, key_hold, register_record

__all__ = ["HoldRecord", "HoldTable", "Touch", "pattern_key", "top_hit"]

_SEP = "|"
#: The detectors a pattern key is built from: the fused ones (``engine.ALL_DETECTORS``, which
#: imports this module, so the names are repeated here and a test keeps the two equal).
_FUSED = frozenset({"magnitude", "novelty", "velocity", "sequence"})


def _seg(s: str | None) -> str:
    return (s or "").replace(_SEP, "/")


def _name(path: object) -> str:
    return record_name(path) if isinstance(path, str) and path else ""


def _bucket(x: object) -> str:
    """floor(log2(1 + |x|)) as an int string, or "nan" when x is not a number."""
    if isinstance(x, bool) or not isinstance(x, int | float):
        return "nan"
    try:
        if not math.isfinite(x):
            return "nan"
        return str(int(math.floor(math.log2(1.0 + abs(x)))))
    except OverflowError:  # a Python int too large for a float
        return "inf"


def _value_key(e: ActionEnvelope, top: DetectorScore) -> str:
    ev = top.evidence
    name = top.detector
    if "asks" in ev:
        return f"asks:{ev['asks']}"
    if name == "novelty":
        return _seg(str(ev.get("value_hash", "")))
    if name == "magnitude":
        prefix = "bool:" if ev.get("type_violation") == "bool" else ""
        if ev.get("non_finite"):
            return prefix + "inf"
        obs = ev.get("observed")
        b = _bucket(obs)
        neg = isinstance(obs, int | float) and not isinstance(obs, bool) and obs < 0
        return prefix + ("-" if neg and b != "nan" else "") + b
    if name == "velocity":
        return f"{_seg(str(ev.get('signal') or 'count'))}:{_bucket(ev.get('window_count'))}"
    if name == "sequence":
        fired = ev.get("fired")
        x = ""
        if fired == "prereq":
            x = str(ev.get("prereq_missing") or "")
        elif fired == "trans":
            x = e.prior_tools[-1] if e.prior_tools else ""
        elif fired == "flow":
            x = _name(ev.get("missing_id_path"))
        elif fired == "read":
            x = _name(ev.get("unread_path"))
        return f"{_seg(str(fired or ''))}:{_seg(x)}"
    return ""


def top_hit(per: Sequence[DetectorScore]) -> DetectorScore | None:
    """The top-scoring hit of a fused detector (first wins ties, NaN as 0); ``None`` if none is
    > 0. A score of any other detector (``vital``: reported, never fused) is ignored."""
    top: DetectorScore | None = None
    best = 0.0
    for s in per:
        if s.detector not in _FUSED:
            continue
        v = 0.0 if math.isnan(s.score) else s.score
        if v > best:
            best, top = v, s
    return top


def _unread(per: Sequence[DetectorScore]) -> str | None:
    """The unread path the sequence detector's ``read`` part found, if any."""
    for s in per:
        if s.detector == "sequence":
            path = s.evidence.get("unread_path")
            return None if path is None else str(path)
    return None


def pattern_key(
    e: ActionEnvelope,
    per: Sequence[DetectorScore],
    cfg: EngineConfig,
    hit: DetectorScore | None = None,
) -> str:
    """Key of ``hit``, one of ``per``, by default ``top_hit(per)``; `none` if nothing > 0. An
    unread path the ``read`` part found is always in it, whatever the hit is: a pattern accepted
    from calls that read their target must not cover calls that did not. Without ``seq_read_index``
    there is none and nothing is added."""
    del cfg  # interface stability only
    top = top_hit(per) if hit is None else hit
    if top is None:
        return f"{_seg(e.tool_id)}|none||"
    key = _SEP.join((_seg(e.tool_id), top.detector, _name(top.field), _value_key(e, top)))
    unread = _unread(per)
    if unread is not None and not (
        top.detector == "sequence" and top.evidence.get("fired") == "read"
    ):
        key += f"{_SEP}read:{_name(unread)}"
    return key


_DAY_MS = 86_400_000
_RECENT = 16
_DAY_SESSIONS = 4096  # cap of an agent's distinct sessions per day: the count saturates there


@dataclass(slots=True)
class HoldEntry:
    sessions: list[str] = field(default_factory=list)  # distinct, capped at hold_min_sessions
    days: list[int] = field(default_factory=list)  # distinct qualifying days, capped at min_days
    established: bool = False  # sticky
    recent: list[str] = field(default_factory=list)  # last 16 sessions counted, oldest first
    # hold_min_share > 0 only: the latest day touched and its distinct flagged sessions, kept
    # until the day qualifies (then emptied), so never more than the threshold needs
    tally_day: int | None = None
    tally: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "sessions": list(self.sessions),
            "days": list(self.days),
            "established": self.established,
            "recent": list(self.recent),
            "tally_day": self.tally_day,
            "tally": list(self.tally),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        tally_day = d.get("tally_day")
        return cls(
            [str(x) for x in d["sessions"]],
            [int(x) for x in d["days"]],
            bool(d["established"]),
            [str(x) for x in d["recent"]],
            None if tally_day is None else int(tally_day),
            [str(x) for x in d.get("tally", ())],
        )


@register_record
@dataclass(slots=True)
class HoldRecord:
    """Per-agent recurrence table; `keys` is in LRU order (oldest first). With
    ``hold_min_share > 0`` it also counts the agent's distinct sessions per day: `day` (the
    latest day seen), `day_sessions` (that day's, capped at 4096) and `prev_total` (the day
    before's count, 0 when no session was seen that day)."""

    KIND: ClassVar[str] = "hold"
    keys: OrderedDict[str, HoldEntry] = field(default_factory=OrderedDict)
    day: int | None = None
    day_sessions: set[str] = field(default_factory=set)
    prev_total: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "keys": [[k, e.to_dict()] for k, e in self.keys.items()],
            "day": self.day,
            "day_sessions": sorted(self.day_sessions),
            "prev_total": self.prev_total,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        day = d.get("day")
        return cls(
            OrderedDict((str(k), HoldEntry.from_dict(e)) for k, e in d["keys"]),
            None if day is None else int(day),
            {str(x) for x in d.get("day_sessions", ())},
            int(d.get("prev_total", 0)),
        )


@dataclass(frozen=True)
class Touch:
    established: bool  # after this touch
    first_in_session: bool  # first touch of this (session, key) (within the 16-session LRU)
    new: bool  # the key had no entry before this touch (never seen, or evicted since)


class HoldTable:
    def __init__(self, store: StateStore, cfg: EngineConfig) -> None:
        self.store = store
        self.cfg = cfg

    def _record(self, agent: str) -> HoldRecord:
        k = key_hold(agent)
        rec = self.store.get(k)
        if not isinstance(rec, HoldRecord):
            rec = HoldRecord()
            self.store.put(k, rec)
        return rec

    def observe_session(self, agent: str, session_id: str, ts_unix_ms: int) -> None:
        """Count `session_id` among the agent's distinct sessions of its day (UTC). A later day
        starts a new count (the previous total is the old count if the new day is the next one,
        else 0); a call dated before the current day counts toward the current day. A no-op
        with ``hold_min_share == 0`` (the count is not needed: no record is created)."""
        if not self.cfg.hold_min_share:
            return
        rec = self._record(agent)
        day = ts_unix_ms // _DAY_MS
        if rec.day is None:
            rec.day = day
        elif day > rec.day:
            rec.prev_total = len(rec.day_sessions) if day == rec.day + 1 else 0
            rec.day, rec.day_sessions = day, set()
        if len(rec.day_sessions) < _DAY_SESSIONS:
            rec.day_sessions.add(session_id)

    def touch(
        self, agent: str, key: str, session_id: str, ts_unix_ms: int, *, share: bool = True
    ) -> Touch:
        """One flagged call of this pattern. Without ``share`` any day it comes up on counts,
        whatever ``hold_min_share`` says: what is used now and then never fills a share. A touch
        dated before the agent's current day (``rec.day``) counts toward the current day, as its
        session does in ``observe_session``, so it opens no past day; with no session counted yet
        its own day stands."""
        cfg = self.cfg
        rec = self._record(agent)
        e = rec.keys.get(key)
        new = e is None
        if e is None:
            e = rec.keys[key] = HoldEntry()
            while len(rec.keys) > cfg.hold_max_keys:
                rec.keys.popitem(last=False)
        else:
            rec.keys.move_to_end(key)
        if session_id not in e.sessions and len(e.sessions) < cfg.hold_min_sessions:
            e.sessions.append(session_id)
        day = ts_unix_ms // _DAY_MS
        if rec.day is not None:
            day = max(day, rec.day)
        if len(e.days) < cfg.hold_min_days:
            if not (cfg.hold_min_share and share):
                if day not in e.days:
                    e.days.append(day)
            else:
                self._tally(rec, e, session_id, day)
        if len(e.sessions) >= cfg.hold_min_sessions and len(e.days) >= cfg.hold_min_days:
            e.established = True
        first = session_id not in e.recent
        if first:
            e.recent.append(session_id)
            if len(e.recent) > _RECENT:
                del e.recent[0]
        return Touch(e.established, first, new)

    def _tally(self, rec: HoldRecord, e: HoldEntry, session_id: str, day: int) -> None:
        """The day qualifies once the key was flagged in max(1, ceil(share * D)) distinct
        sessions, D = max(rec.prev_total, len(rec.day_sessions)) read at this touch (the engine
        counts the call's session first)."""
        if e.tally_day is None or day > e.tally_day:
            e.tally_day, e.tally = day, []
        if e.tally_day in e.days:  # already qualified: stays so
            return
        if session_id not in e.tally:
            e.tally.append(session_id)
        d = max(rec.prev_total, len(rec.day_sessions))
        if len(e.tally) >= max(1, math.ceil(self.cfg.hold_min_share * d)):
            e.days.append(e.tally_day)
            e.tally = []
