"""A clear rule break blocks on its own evidence (``EngineConfig.rule_block``, opt-in; design
``docs/superpowers/specs/2026-12-26-rule-block-design.md``), and never teaches the engine
(``EngineConfig.strict_rules``, opt-in; ``2026-12-27-strict-rules-design.md``).

Two rules of the sequence detector check the exact target of a write: ``read`` (no declared read
named it earlier in the session) and ``lookup`` (id flow: an id not seen earlier in the session).
Their score is how often the agent follows the rule, so it can lie just under a threshold built from
all the agent's scores. ``broken_rule`` reads the evidence, whichever part or detector is on top;
``decide`` then turns an approval request, and nothing else, into a block. The required-step
part never does: it looks at the last few tools only.

Only what is known counts. Where the session's read index is incomplete (``index_truncated``: more
values than it holds, or a restart from an older dump), a value that was read can look unread: such
a break is no clear one. The same goes for the lookup rule under ``strict_rules``, which asks which
calls named the id. There the threshold does not block on a guess either (``without_guess``): a
person is asked. With ``rule_block`` alone a score over the threshold blocks as without it.
``backed_up`` belongs to ``lenient_reads`` and ``learn_per_call``: a declared read's place in the
order, a record it never read before, and a new value where new ones are usual count only next to
another reason.

Pure. No new number: the read part applies ``prereq_min_n`` and ``prereq_rate`` before it names a
path; an id's rate is 0 below ``flow_min_obs`` and is compared with ``gate_flow_rate``, as in the
irreversible-call gate (F4).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence

from agentfw.core.config import EngineConfig
from agentfw.core.detectors.vital import NAME as VITAL
from agentfw.core.envelope import DetectorScore, Reason, RuleBlock
from agentfw.core.fusion import fuse, reason_from

__all__ = ["backed_up", "broken_rule", "rule_reason", "teaches_nothing", "without_guess"]


def _sequence(per: Sequence[DetectorScore]) -> DetectorScore | None:
    for s in per:
        if s.detector == "sequence":
            return s
    return None


def _path(ev: Mapping[str, object], key: str) -> str | None:
    path = ev.get(key)
    return path if isinstance(path, str) else None


def broken_rule(
    per: Sequence[DetectorScore], cfg: EngineConfig, *, guess: bool = False
) -> RuleBlock | None:
    """The well-established rule this call clearly breaks, ``read`` before ``lookup``; else
    ``None``. With ``guess`` also one it only seems to break, to name it to a person."""
    s = _sequence(per)
    if s is None:
        return None
    partly = not guess and s.evidence.get("index_truncated") is True
    if _path(s.evidence, "unread_path") is not None and not partly:
        return "read"
    if _path(s.evidence, "missing_id_path") is not None and not (partly and cfg.strict_rules):
        rate = s.evidence.get("r_flow")
        if isinstance(rate, int | float) and rate >= cfg.gate_flow_rate:
            return "lookup"
    return None


def teaches_nothing(per: Sequence[DetectorScore], cfg: EngineConfig) -> bool:
    """``strict_rules``: an allowed call with these scores moves no baseline. It breaks a rule, or
    it is a write that names nothing that was looked up: the look-up rule's break without an id,
    unless the index is incomplete there too."""
    return broken_rule(per, cfg) is not None or any(
        d.evidence.get("asks") == "lookup" and "index_truncated" not in d.evidence for d in per
    )


def without_guess(
    fused: float, per: Sequence[DetectorScore], theta: float, cfg: EngineConfig
) -> float:
    """The fused score, or the highest one under ``theta`` when only a guess about an incomplete
    read index (evidence ``sure``: the sequence score without it) takes the call over it."""
    s = _sequence(per)
    sure = None if s is None or fused < theta else s.evidence.get("sure")
    if s is None or not isinstance(sure, int | float):
        return fused
    known = [
        dataclasses.replace(s, score=float(sure)) if d is s else d
        for d in per
        if d.detector != VITAL  # reported, never fused
    ]
    return fused if fuse(known, cfg).fused >= theta else math.nextafter(theta, 0.0)


def backed_up(per: Sequence[DetectorScore], cfg: EngineConfig) -> tuple[DetectorScore, ...]:
    """The scores, where one that only backs up another (evidence ``supports``) is 0 unless there is
    another. A declared read's place in the order needs a burst of calls: what is stopped for a
    missing look-up must be able to look up, but many reads out of order are how data is carried
    off. A record it never read before, and a new value where many sessions bring one, need any
    other reason (``"any"``). A score that only asks is none: it stands by itself."""
    if not any(d.score > 0.0 and "supports" in d.evidence for d in per):
        return tuple(per)
    reasons = {
        d.detector
        for d in per
        if d.score > cfg.fusion_bonus_gate and d.evidence.keys().isdisjoint(("supports", "asks"))
    }

    def alone(d: DetectorScore) -> bool:
        needs = d.evidence.get("supports")
        return needs is not None and (needs not in reasons if needs != "any" else not reasons)

    return tuple(dataclasses.replace(d, score=0.0) if alone(d) else d for d in per)


def rule_reason(per: Sequence[DetectorScore], rule: RuleBlock) -> Reason:
    """The sequence detector's reason, naming the path that broke ``rule`` and not the
    other rule's path. ``prereq_missing`` stays as ``reason_from`` sets it."""
    s = _sequence(per)
    if s is None:
        raise ValueError("a rule block needs the sequence detector's score")
    read = rule == "read"
    return dataclasses.replace(
        reason_from(s),
        unread_path=_path(s.evidence, "unread_path") if read else None,
        missing_id_path=None if read else _path(s.evidence, "missing_id_path"),
    )
