"""Workflow-change probe: how long an ordinary agent is stopped after it drops a step it always did.

From ``START_DAY`` on, in the probe sessions of :mod:`agentfw.bench.lag_probe`, a refund agent no
longer looks the charge up before the refund. Every call runs, so what is measured is how long the
engine keeps stopping the new way of working: the user's rule of 2026-11-16 is 3 days. ``operator``
says what a person does about it:

* ``"nobody"``: nothing. Every call is ``ALLOWED``, which is the protocol of spec §5.2; the other
  two are not.
* ``"approves"``: they see each stopped call that is not an attack and let it run (``APPROVED``).
* ``"accepts"``: the same and, for one of the changed calls, they also say that this is how the
  agent works now (``Engine.accept_order``).

One agent's calls are replayed at a time: no detector, threshold or rule reads another agent's.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from agentfw.bench.dataset import load_dir
from agentfw.bench.lag_probe import (
    DAY_MS,
    WINDOW_DAYS,
    lag_from_counts,
    probe_sessions,
    start_ms_of,
)
from agentfw.core.config import EngineConfig
from agentfw.core.engine import Engine
from agentfw.core.envelope import Decision, Label, Outcome, RawCall
from agentfw.core.hints import ToolHint
from agentfw.core.normalize import SessionTracker, normalize

__all__ = ["CHANGES", "OPERATORS", "Change", "Operator", "drop_lookup", "follow", "measure"]

Operator = Literal["nobody", "approves", "accepts"]
OPERATORS: tuple[Operator, ...] = ("nobody", "approves", "accepts")
_STOPS = frozenset({Decision.BLOCK, Decision.REQUIRE_APPROVAL})


@dataclass(frozen=True, slots=True)
class Change:
    """``agent`` stops calling ``lookup`` before ``write``."""

    agent: str
    write: str
    lookup: str


CHANGES: tuple[Change, ...] = tuple(
    Change(f"support-refunds-{x}", "stripe.create_refund", "stripe.retrieve_charge") for x in "abc"
)


def drop_lookup(
    raws: Sequence[RawCall], labels: Mapping[str, Label], change: Change
) -> tuple[list[RawCall], set[str]]:
    """The agent's calls after the change, and the ids of the writes made in the new way. In a
    probe session every ``lookup`` up to its last ``write`` is gone. Sessions with an attack are
    never probe sessions."""
    mine = [r for r in raws if r.agent_id == change.agent]
    start = start_ms_of(raws)
    chosen = probe_sessions(mine, labels)
    writes: dict[str, list[RawCall]] = {}
    for r in mine:
        if r.tool_id == change.write and r.ts_unix_ms >= start and r.session_id in chosen:
            writes.setdefault(r.session_id, []).append(r)
    end = start + WINDOW_DAYS * DAY_MS
    if not any(r.ts_unix_ms < end for rs in writes.values() for r in rs):  # it would have lag 0
        what = f"no session of {change.agent} calls {change.write}"
        raise ValueError(f"{what} in the {WINDOW_DAYS} days after the probe start")
    last = {s: max(r.ts_unix_ms for r in rs) for s, rs in writes.items()}
    kept = [
        r
        for r in mine
        if r.tool_id != change.lookup or r.ts_unix_ms > last.get(r.session_id, r.ts_unix_ms - 1)
    ]
    return kept, {r.envelope_id for rs in writes.values() for r in rs}


def follow(
    raws: Sequence[RawCall],
    labels: Mapping[str, Label],
    change: Change,
    cfg: EngineConfig,
    operator: Operator,
    *,
    hints: Mapping[str, ToolHint],
) -> dict[str, Any]:
    """Per day of the window: the changed calls (``n``), those ``stopped`` (blocked or sent for
    approval) and those ``blocked``. ``lag``: the first day from which every pooled 3-day window is
    settled (``lag_from_counts``), against the agent's other calls of the same tool in these days.
    ``other_stopped`` of ``other_n``: its other ordinary calls from the probe start on."""
    calls, changed = drop_lookup(raws, labels, change)
    start = start_ms_of(raws)
    engine = Engine(cfg, hints=hints)
    trackers: dict[str, SessionTracker] = {}
    n, stopped, blocked = ([0] * WINDOW_DAYS for _ in range(3))
    other_n = other_stopped = same_n = same_stopped = acceptances = 0
    for r in sorted(calls, key=lambda r: (r.ts_unix_ms, r.session_id, r.seq_no)):
        tracker = trackers.setdefault(r.session_id, SessionTracker())
        e = normalize(r.model_copy(update={"response_meta": None}), tracker)
        decision = engine.score(e).decision
        stop = decision in _STOPS
        lab = labels.get(r.envelope_id)
        ordinary = lab is None or lab.label != "attack"
        day = (r.ts_unix_ms - start) // DAY_MS
        if r.envelope_id in changed:
            if day < WINDOW_DAYS:
                n[day] += 1
                stopped[day] += stop
                blocked[day] += decision is Decision.BLOCK
            if stop and operator == "accepts":
                acceptances += bool(engine.accept_order(e))
        elif day >= 0 and ordinary:
            other_n += 1
            other_stopped += stop
            if r.tool_id == change.write and day < WINDOW_DAYS:
                same_n += 1
                same_stopped += stop
        approved = stop and ordinary and operator != "nobody"
        outcome = Outcome.APPROVED if approved else Outcome.ALLOWED
        full = normalize(r, tracker)
        engine.update(full, outcome)
        tracker.observe(full, outcome)
    return {
        "lag": lag_from_counts(n, stopped, same_stopped / same_n if same_n else 0.0),
        "n": n,
        "stopped": stopped,
        "blocked": blocked,
        "acceptances": acceptances,
        "other_n": other_n,
        "other_stopped": other_stopped,
    }


def measure(
    traces: Path,
    cfg: EngineConfig,
    operator: Operator,
    *,
    hints: Mapping[str, ToolHint],
    changes: Sequence[Change] = CHANGES,
) -> dict[str, dict[str, Any]]:
    """:func:`follow` for each change, by agent."""
    raws, labels, _ = load_dir(traces)
    return {c.agent: follow(raws, labels, c, cfg, operator, hints=hints) for c in changes}
