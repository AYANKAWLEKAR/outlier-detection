"""A2: the pattern key of a flagged call (pure; holds no raw id or freetext)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from agentfw.core.config import EngineConfig
from agentfw.core.envelope import ActionEnvelope, DetectorScore

_SEP = "|"


def _seg(s: str | None) -> str:
    return (s or "").replace(_SEP, "/")


def _bucket(x: object) -> str:
    """floor(log2(1 + |x|)) as an int string, or "nan" when x is not a number."""
    if isinstance(x, bool) or not isinstance(x, int | float) or not math.isfinite(x):
        return "nan"
    return str(int(math.floor(math.log2(1.0 + abs(x)))))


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
