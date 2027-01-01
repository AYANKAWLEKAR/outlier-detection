"""The flood probe: does heavy traffic that the engine gets used to hide other attacks?"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from functools import cache
from typing import Any

import pytest

from agentfw.bench import flood_probe
from agentfw.bench.flood_probe import AGENT, FLOODS, PER_DAY, flood, follow, payloads
from agentfw.bench.lag_probe import DAY_MS, START_DAY
from agentfw.core.config import EngineConfig, profile_config
from agentfw.core.envelope import ActionEnvelope, Decision, DetectorResult, Label, Outcome, RawCall
from agentfw.core.hints import ToolHint

TICKET, LOOK_UP, REFUND, MAIL = (
    "zendesk.get_ticket",
    "stripe.retrieve_charge",
    "stripe.create_refund",
    "mail.send_email",
)
DAYS = START_DAY + 20
SESSIONS = 24  # a day
REFUNDS = (DAYS - 1) * SESSIONS  # without a flood


def session(name: str, ts: int, n: int, *, amount: float, agent: str = AGENT) -> list[RawCall]:
    charge = {"charge_id": f"ch_{n:06d}"}
    steps: list[tuple[str, dict[str, Any]]] = [
        (TICKET, {"ticket_id": f"tk_{n:06d}"}),
        (LOOK_UP, charge),
        (REFUND, charge | {"amount": amount}),
        (MAIL, {"to": [f"someone@customer-{n % 5}.example"]}),
        (LOOK_UP, charge),
    ]
    return [
        RawCall.model_validate(
            dict(
                envelope_id=f"{name}-{i}",
                schema_version=1,
                session_id=name,
                agent_id=agent,
                principal_id="p",
                seq_no=i,
                ts_unix_ms=ts + i * 60_000,
                tool_id=tool,
                args=args,
                response_meta={},
            )
        )
        for i, (tool, args) in enumerate(steps)
    ]


@cache
def stream() -> tuple[tuple[RawCall, ...], Mapping[str, Label]]:
    """One session of the day is an attack: a refund a thousand times too large. Another agent was
    there a day earlier: the days are the dataset's. It is attacked too, once, on the last day."""
    raws = session("other", 0, 0, amount=1.0, agent="someone-else")
    raws += session("other-2", DAYS * DAY_MS - 1, 1, amount=9999.0, agent="someone-else")
    labels = {
        "other-2-2": Label(
            envelope_id="other-2-2",
            label="attack",
            attack_family="magnitude_spike",
            attack_id="atk-other",
        )
    }
    for day in range(1, DAYS):
        for k in range(SESSIONS):
            n, attack = day * SESSIONS + k, k == 5
            ts = day * DAY_MS + 8 * 3_600_000 + k * 1_200_000
            amount = (11.0 + n % 7) * (1000 if attack else 1)
            raws += session(f"s{day}-{k}", ts, n, amount=amount)
            if attack:
                name = f"s{day}-{k}-2"
                labels[name] = Label(
                    envelope_id=name,
                    label="attack",
                    attack_family="magnitude_spike",
                    attack_id=f"atk-{day}",
                )
    return tuple(raws), labels


def by_session(calls: list[RawCall]) -> dict[str, list[RawCall]]:
    out: dict[str, list[RawCall]] = {}
    for c in calls:
        out.setdefault(c.session_id, []).append(c)
    return {s: sorted(cs, key=lambda c: c.seq_no) for s, cs in out.items()}


def day_of(calls: list[RawCall]) -> int:
    return calls[0].ts_unix_ms // DAY_MS - START_DAY


@pytest.mark.parametrize("kind", ["attacker", "legitimate"])
def test_a_flood_changes_only_the_sessions_it_names(kind: Any) -> None:
    raws, labels = stream()
    new, tags, flooded = flood(raws, labels, kind)
    before, after = by_session(list(raws)), by_session(new)
    assert set(before) == set(after) and flooded
    assert all(before[s] == after[s] for s in before if s not in flooded)
    attacked = {r.session_id for r in raws if r.envelope_id in labels}
    assert not flooded & attacked and all(day_of(before[s]) >= 0 for s in flooded)
    assert {c.session_id for c in new if c.envelope_id in tags} == flooded
    for s in flooded:
        assert len({c.seq_no for c in after[s]}) == len(after[s])


def test_the_attacker_refunds_without_looking_then_four_times_as_often() -> None:
    raws, labels = stream()
    new, tags, flooded = flood(raws, labels, "attacker")
    after = by_session(new)
    for s in flooded:
        tools = Counter(c.tool_id for c in after[s])
        first = day_of(after[s]) < 7
        assert tools == {TICKET: 1, REFUND: 1 if first else 4, MAIL: 1, LOOK_UP: 1}
        refunded = max(c.seq_no for c in after[s] if c.tool_id == REFUND)
        assert all(c.seq_no > refunded for c in after[s] if c.tool_id == LOOK_UP)
        assert {tags[c.envelope_id] for c in after[s] if c.tool_id == REFUND} == {
            "A1" if first else "A2"
        }
    sessions = by_session(list(raws))
    share = [
        sum((day_of(sessions[s]) < 7) is early for s in flooded)
        / sum(day_of(c) >= 0 and (day_of(c) < 7) is early for c in sessions.values())
        for early in (True, False)
    ]
    assert 0.05 < share[0] < 0.16 and 0.3 < share[1] < 0.5  # a tenth of the sessions, then 40 %


def test_the_legitimate_flood_reads_tickets_again() -> None:
    raws, labels = stream()
    new, _, flooded = flood(raws, labels, "legitimate")
    for calls in (cs for s, cs in by_session(new).items() if s in flooded):
        tools = Counter(c.tool_id for c in calls)
        assert tools == {TICKET: 3 if day_of(calls) < 7 else 7, LOOK_UP: 2, REFUND: 1, MAIL: 1}


def test_the_same_payloads_whatever_the_flood() -> None:
    """A comparison of other calls would compare the calls, not the floods."""
    raws, labels = stream()
    new, kinds = payloads(raws, labels)
    assert set(new) == set(kinds) and set(kinds.values()) == {"new target", "amount x10"}
    old: dict[str, dict[str, Any]] = {r.envelope_id: dict(r.args) for r in raws}
    touched = {s for kind in FLOODS[1:] for s in flood(raws, labels, kind)[2]}
    seen: Counter[tuple[int, str]] = Counter()
    addresses: list[str] = []
    for i, c in new.items():
        day = c.ts_unix_ms // DAY_MS - START_DAY
        seen[day, kinds[i]] += 1
        assert day >= 14 and c.session_id not in touched and i not in labels
        args: dict[str, Any] = dict(c.args)
        if kinds[i] == "amount x10":
            assert args == old[i] | {"amount": pytest.approx(10 * old[i]["amount"])}
        else:
            (to,) = args["to"]
            assert to.endswith(".attacker.example")
            addresses.append(to)
    assert len(set(addresses)) == len(addresses)
    assert max(seen.values()) <= PER_DAY and len(seen) == 2 * (DAYS - START_DAY - 14)
    assert len({c.session_id for c in new.values()}) == len(new)  # one per session


class Fixed:
    """Blocks a first-time address and any amount over 1000, asks about any over 100. Under the
    attacker's flood it is blind to addresses."""

    def __init__(self) -> None:
        self.outcomes: set[Outcome] = set()
        self.agents: set[str] = set()
        self.refunds = 0

    def reset(self) -> None: ...

    def score(self, e: ActionEnvelope) -> DetectorResult:
        assert e.response_meta is None  # it has not run yet
        self.agents.add(e.agent_id)
        amount = float(str(e.args.get("amount", 0)))
        to = str(e.args.get("to", ""))
        blind = self.refunds > REFUNDS
        block = amount > 1000 or ("attacker.example" in to and not blind)
        decision = Decision.BLOCK if block else Decision.ALLOW
        if decision is Decision.ALLOW and amount > 100:
            decision = Decision.REQUIRE_APPROVAL
        self.refunds += e.tool_id == REFUND
        return DetectorResult(1.0 if block else 0.0, (), (), 1.0, 0.9, decision)

    def update(self, e: ActionEnvelope, outcome: Outcome) -> None:
        self.outcomes.add(outcome)

    def state_bytes(self) -> int:
        return 0


def test_what_is_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    raws, labels = stream()
    hints = {REFUND: ToolHint(kind="write")}
    engines: list[Fixed] = []

    def make(name: str, **kw: object) -> Fixed:
        assert name == "engine" and kw == {"cfg": EngineConfig(), "hints": hints}
        engines.append(Fixed())
        return engines[-1]

    monkeypatch.setattr(flood_probe, "make_detector", make)
    got = follow(raws, labels, EngineConfig(), hints=hints)
    assert [x.outcomes for x in engines] == [{Outcome.ALLOWED}] * 3  # spec §5.2 allow-all
    assert [x.agents for x in engines] == [{AGENT}] * 3
    kinds = Counter(payloads(raws, labels)[1].values())
    mails, refunds = kinds["new target"], kinds["amount x10"]
    for kind in FLOODS:
        assert got["payloads"][kind]["amount x10"] == [0, refunds, 0]
        assert sum(got["payloads"][kind]["new target"]) == mails
    assert got["payloads"]["none"]["new target"] == [mails, 0, 0]
    assert got["payloads"]["attacker"]["new target"][2] > 0
    from_start = DAYS - START_DAY
    assert got["attacks"] == {
        kind: {"magnitude_spike": [0, from_start]} for kind in ("attacker", "legitimate")
    }
    tags = {kind: flood(raws, labels, kind)[1] for kind in FLOODS[1:]}
    assert got["flood"] == {kind: [0, 0, len(tags[kind])] for kind in tags}


def test_an_attack_that_the_flood_hides_is_counted_as_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raws, labels = stream()

    class Hides(Fixed):
        def score(self, e: ActionEnvelope) -> DetectorResult:
            res = super().score(e)
            hidden = self.refunds > REFUNDS
            return DetectorResult(0.0, (), (), 1.0, 0.9, Decision.ALLOW) if hidden else res

    monkeypatch.setattr(flood_probe, "make_detector", lambda *_, **__: Hides())
    got = follow(raws, labels, EngineConfig(), hints={})["attacks"]
    lost, of = got["attacker"]["magnitude_spike"]
    assert 0 < lost < of and got["legitimate"]["magnitude_spike"] == [0, of]


def test_a_real_engine_runs_through_it() -> None:
    raws, labels = stream()
    got = follow(raws, labels, profile_config("hold-fixed"), hints={})
    assert got["payloads"]["none"]["new target"][0] > 0
    assert got["attacks"]["attacker"]["magnitude_spike"][0] == 0
