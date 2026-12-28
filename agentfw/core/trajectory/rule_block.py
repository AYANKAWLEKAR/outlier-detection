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
values than it holds, or a restart from an older dump), a value that was read can look unread. The
score stays, so a person is asked, but nothing blocks on it. The same goes for the lookup rule
under ``strict_rules``, which asks which calls named the id.

Pure. No new number: the read part applies ``prereq_min_n`` and ``prereq_rate`` before it names a
path; an id's rate is 0 below ``flow_min_obs`` and is compared with ``gate_flow_rate``, as in the
irreversible-call gate (F4).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

from agentfw.core.config import EngineConfig
from agentfw.core.envelope import DetectorScore, Reason, RuleBlock
from agentfw.core.fusion import reason_from

__all__ = ["broken_rule", "rule_reason"]


def _sequence(per: Sequence[DetectorScore]) -> DetectorScore | None:
    for s in per:
        if s.detector == "sequence":
            return s
    return None


def _path(ev: Mapping[str, object], key: str) -> str | None:
    path = ev.get(key)
    return path if isinstance(path, str) else None


def broken_rule(per: Sequence[DetectorScore], cfg: EngineConfig) -> RuleBlock | None:
    """The well-established rule this call clearly breaks, ``read`` before ``lookup``; else
    ``None``."""
    s = _sequence(per)
    if s is None:
        return None
    partly = s.evidence.get("index_truncated") is True
    if _path(s.evidence, "unread_path") is not None and not partly:
        return "read"
    if _path(s.evidence, "missing_id_path") is not None and not (partly and cfg.strict_rules):
        rate = s.evidence.get("r_flow")
        if isinstance(rate, int | float) and rate >= cfg.gate_flow_rate:
            return "lookup"
    return None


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
