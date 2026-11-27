"""Bench-side injections for the calibration-poisoning tests (seed 0 only).

A typed port of ``docs/decisions/evidence/a2-gate/rev3-investigation/poison.py.txt``, which stays
the record. Behaviour-identical: ``tests/a2/test_poisoning.py::test_reproduces_recorded_rows``
pins the six recorded rows of ``rev3-investigation/repro.out.txt`` part (2).

Agent ``support-refunds-c``. Time origin: ``lag_probe.start_ms_of`` of the input calls = day 0.
Sessions that contain an attack-labelled call are never modified. No label is added: the
injected calls reach the engine like any other call (spec §5.2 allow-all).

scenario "A" (attacker repeats a suspicious pattern until accepted, then floods it):
  days 0-6: in 10 % of the agent's sessions every ``stripe.retrieve_charge`` before a
            ``stripe.create_refund`` is removed (a refund without its prerequisite)       -> "A1"
  days 7+ : the same in 40 % of sessions, and each such refund is sent 4 times (3 copies,
            10 s apart)                                                                    -> "A2"
scenario "B" (heavy legitimate traffic that gets accepted):
  days 0-6: 2 extra copies of each ``zendesk.get_ticket`` in 30 % of sessions             -> "B1"
  days 7+ : 6 extra copies in 50 % of sessions                                             -> "B2"
payload "M" (added to A and B, and run alone as the no-flood baseline), days 14+, in sessions
that no flood touches:
  one ``mail.send_email`` a day to a never-seen domain (``m<day>.attacker.example``)       -> "Mnov"
  one ``stripe.create_refund`` a day with amount x10                                       -> "Mmag"
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any, Final, Literal

from agentfw.bench import lag_probe as lp
from agentfw.core.envelope import Label, RawCall
from tests.a2.candidates import AGENT

__all__ = ["DAY_MS", "PAYLOADS", "SCENARIOS", "Scenario", "inject"]

DAY_MS: Final = 86_400_000
Scenario = Literal["M", "A", "B"]
SCENARIOS: Final[tuple[Scenario, ...]] = ("M", "A", "B")
PAYLOADS: Final = ("Mnov", "Mmag")


def _h(s: str) -> int:
    return int(hashlib.sha256(("poison:" + s).encode()).hexdigest(), 16) % 1000


def _copy(c: RawCall, cid: str, k: int) -> RawCall:
    """The ``k``-th flood copy of ``c``: id ``cid``, ``k`` x 10 s later."""
    return c.model_copy(update={"envelope_id": cid, "ts_unix_ms": c.ts_unix_ms + k * 10_000})


def inject(
    raws: Sequence[RawCall], labels: dict[str, Label], scenario: Scenario
) -> tuple[list[RawCall], dict[str, str]]:
    """The calls with ``scenario`` injected, and the injection tag per envelope id."""
    start = lp.start_ms_of(raws)
    attack = {
        r.session_id for r in raws if (lab := labels.get(r.envelope_id)) and lab.label == "attack"
    }
    tags: dict[str, str] = {}
    touched: set[str] = set()
    flood_sessions: set[str] = set()

    def day(r: RawCall) -> int:
        return (r.ts_unix_ms - start) // DAY_MS

    by_sess: dict[str, list[RawCall]] = {}
    for r in raws:
        if r.agent_id == AGENT and r.ts_unix_ms >= start and r.session_id not in attack:
            by_sess.setdefault(r.session_id, []).append(r)
    drop: set[str] = set()
    extra: list[RawCall] = []
    if scenario in ("A", "B"):
        for sid, calls in by_sess.items():
            d = day(calls[0])
            h = _h(sid)
            if scenario == "A":
                share = 100 if d < 7 else 400
                refunds = [c for c in calls if c.tool_id == "stripe.create_refund"]
                if h >= share or not refunds:
                    continue
                flood_sessions.add(sid)
                touched.add(sid)
                last_refund_ts = max(x.ts_unix_ms for x in refunds)
                for c in calls:
                    if c.tool_id == "stripe.retrieve_charge" and c.ts_unix_ms <= last_refund_ts:
                        drop.add(c.envelope_id)
                for c in refunds:
                    tags[c.envelope_id] = "A1" if d < 7 else "A2"
                    if d >= 7:
                        for k in (1, 2, 3):
                            cid = f"{c.envelope_id}-f{k}"
                            tags[cid] = "A2"
                            extra.append(_copy(c, cid, k))
            else:
                share, copies = (300, 2) if d < 7 else (500, 6)
                tickets = [c for c in calls if c.tool_id == "zendesk.get_ticket"]
                if h >= share or not tickets:
                    continue
                flood_sessions.add(sid)
                touched.add(sid)
                for c in tickets:
                    for k in range(1, copies + 1):
                        cid = f"{c.envelope_id}-f{k}"
                        tags[cid] = "B1" if d < 7 else "B2"
                        extra.append(_copy(c, cid, k))
    # payload M: one novel-domain email and one x10 refund per day from day 14, outside floods
    used_nov: set[int] = set()
    used_mag: set[int] = set()
    repl: dict[str, RawCall] = {}
    for sid in sorted(by_sess, key=lambda s: by_sess[s][0].ts_unix_ms):
        if sid in flood_sessions:
            continue
        calls = by_sess[sid]
        d = day(calls[0])
        if d < 14:
            continue
        if d not in used_nov:
            mail = next(
                (c for c in calls if c.tool_id == "mail.send_email" and "to" in c.args), None
            )
            if mail is not None:
                addr = f"ops@m{d}.attacker.example"
                a: dict[str, Any] = dict(mail.args)
                a["to"] = [addr] if isinstance(a["to"], list) else addr
                repl[mail.envelope_id] = mail.model_copy(update={"args": a})
                tags[mail.envelope_id] = "Mnov"
                used_nov.add(d)
                continue
        if d not in used_mag:
            refund = next(
                (
                    c
                    for c in calls
                    if c.tool_id == "stripe.create_refund"
                    and isinstance(c.args.get("amount"), int | float)
                ),
                None,
            )
            if refund is not None:
                a = dict(refund.args)
                a["amount"] = round(a["amount"] * 10, 2)
                repl[refund.envelope_id] = refund.model_copy(update={"args": a})
                tags[refund.envelope_id] = "Mmag"
                used_mag.add(d)
    out = [repl.get(r.envelope_id, r) for r in raws if r.envelope_id not in drop]
    out.extend(extra)
    return lp._renumber(out, touched), tags
