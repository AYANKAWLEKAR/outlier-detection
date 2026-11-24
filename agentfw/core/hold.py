"""A2: the pattern key of a flagged call (pure; holds no raw id or freetext)."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Self

from agentfw.core.config import EngineConfig
from agentfw.core.envelope import ActionEnvelope, DetectorScore
from agentfw.core.state import StateStore, key_hold, register_record

__all__ = ["HoldRecord", "HoldTable", "Touch", "pattern_key"]

_SEP = "|"


def _seg(s: str | None) -> str:
    return (s or "").replace(_SEP, "/")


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
            x = str(ev.get("missing_id_path") or "")
        return f"{_seg(str(fired or ''))}:{_seg(x)}"
    return ""


def pattern_key(e: ActionEnvelope, per: Sequence[DetectorScore], cfg: EngineConfig) -> str:
    """Key of the top-scoring detector hit (first wins ties, NaN as 0); `none` if nothing > 0."""
    del cfg  # interface stability only
    top: DetectorScore | None = None
    best = 0.0
    for s in per:
        v = 0.0 if math.isnan(s.score) else s.score
        if v > best:
            best, top = v, s
    if top is None:
        return f"{_seg(e.tool_id)}|none||"
    return _SEP.join((_seg(e.tool_id), top.detector, _seg(top.field), _value_key(e, top)))


_DAY_MS = 86_400_000
_RECENT = 16


@dataclass(slots=True)
class HoldEntry:
    sessions: list[str] = field(default_factory=list)  # distinct, capped at hold_min_sessions
    days: list[int] = field(default_factory=list)  # distinct, capped at hold_min_days
    established: bool = False  # sticky
    recent: list[str] = field(default_factory=list)  # last 16 sessions counted, oldest first

    def to_dict(self) -> dict[str, object]:
        return {
            "sessions": list(self.sessions),
            "days": list(self.days),
            "established": self.established,
            "recent": list(self.recent),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        return cls(
            [str(x) for x in d["sessions"]],
            [int(x) for x in d["days"]],
            bool(d["established"]),
            [str(x) for x in d["recent"]],
        )


@register_record
@dataclass(slots=True)
class HoldRecord:
    """Per-agent recurrence table; `keys` is in LRU order (oldest first)."""

    KIND: ClassVar[str] = "hold"
    keys: OrderedDict[str, HoldEntry] = field(default_factory=OrderedDict)

    def to_dict(self) -> dict[str, object]:
        return {"keys": [[k, e.to_dict()] for k, e in self.keys.items()]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        return cls(OrderedDict((str(k), HoldEntry.from_dict(e)) for k, e in d["keys"]))


@dataclass(frozen=True)
class Touch:
    established: bool  # after this touch
    first_in_session: bool  # first touch of this (session, key) (within the 16-session LRU)


class HoldTable:
    def __init__(self, store: StateStore, cfg: EngineConfig) -> None:
        self.store = store
        self.cfg = cfg

    def touch(self, agent: str, key: str, session_id: str, ts_unix_ms: int) -> Touch:
        cfg = self.cfg
        k = key_hold(agent)
        rec = self.store.get(k)
        if not isinstance(rec, HoldRecord):
            rec = HoldRecord()
            self.store.put(k, rec)
        e = rec.keys.get(key)
        if e is None:
            e = rec.keys[key] = HoldEntry()
            while len(rec.keys) > cfg.hold_max_keys:
                rec.keys.popitem(last=False)
        else:
            rec.keys.move_to_end(key)
        if session_id not in e.sessions and len(e.sessions) < cfg.hold_min_sessions:
            e.sessions.append(session_id)
        day = ts_unix_ms // _DAY_MS
        if day not in e.days and len(e.days) < cfg.hold_min_days:
            e.days.append(day)
        if len(e.sessions) >= cfg.hold_min_sessions and len(e.days) >= cfg.hold_min_days:
            e.established = True
        first = session_id not in e.recent
        if first:
            e.recent.append(session_id)
            if len(e.recent) > _RECENT:
                del e.recent[0]
        return Touch(e.established, first)
