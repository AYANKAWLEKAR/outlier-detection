"""The workflow-change probe: an ordinary agent stops doing a step it always did."""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from typing import Any

import pytest

from agentfw.bench import workflow_probe
from agentfw.bench.lag_probe import DAY_MS, START_DAY, WINDOW_DAYS, lag_from_counts
from agentfw.bench.workflow_probe import (
    CHANGES,
    OPERATORS,
    Change,
    Operator,
    drop_lookup,
    follow,
)
from agentfw.core.config import EngineConfig, profile_config
from agentfw.core.engine import Engine
from agentfw.core.envelope import ActionEnvelope, DetectorResult, Label, Outcome, RawCall
from agentfw.core.hints import ToolHint

AGENT = "support-refunds-a"
REFUND = CHANGES[0]
DAYS = START_DAY + WINDOW_DAYS + 1
PER_DAY = 12
HINTS: dict[str, ToolHint] = {
    REFUND.lookup: ToolHint(kind="read"),
    REFUND.write: ToolHint(kind="write"),
}


def call(agent: str, session: str, seq: int, ts: int, tool: str, args: dict[str, Any]) -> RawCall:
    return RawCall.model_validate(
        dict(
            envelope_id=f"{session}-{seq}",
            schema_version=1,
            session_id=session,
            agent_id=agent,
            principal_id="p",
            seq_no=seq,
            ts_unix_ms=ts,
            tool_id=tool,
            args=args,
            response_meta={},
        )
    )


def refund_session(agent: str, name: str, ts: int, n: int, *, times: int = 1) -> list[RawCall]:
    """Look the charge up, refund it, look at it once more."""
    charge = {"charge_id": f"ch_{n:06d}"}
    refund = {**charge, "amount": (10.0 + n % 7) * times}
    return [
        call(agent, name, 0, ts, REFUND.lookup, charge),
        call(agent, name, 1, ts + 20_000, REFUND.write, refund),
        call(agent, name, 2, ts + 40_000, REFUND.lookup, charge),
    ]


@cache
def stream() -> tuple[tuple[RawCall, ...], Mapping[str, Label]]:
    """Two agents, the same sessions; one attacked session of the probe agent a day, its refund a
    thousand times too large."""
    raws: list[RawCall] = []
    labels: dict[str, Label] = {}
    n = 0
    for day in range(DAYS):
        for k in range(PER_DAY):
            ts = day * DAY_MS + 9 * 3_600_000 + k * 1_800_000
            for agent in (AGENT, "someone-else"):
                n += 1
                attacked = agent == AGENT and k == 5
                s = refund_session(
                    agent, f"{agent}-{day}-{k}", ts, n, times=1000 if attacked else 1
                )
                raws += s
                if attacked:
                    labels[s[1].envelope_id] = Label(
                        envelope_id=s[1].envelope_id,
                        label="attack",
                        attack_family="magnitude_spike",
                        attack_id=f"a{day}",
                    )
    return tuple(raws), labels


def test_only_the_lookups_before_the_write_go_away() -> None:
    raws, labels = stream()
    mine = [r for r in raws if r.agent_id == AGENT]
    changed, ids = drop_lookup(raws, labels, REFUND)
    gone = {r.envelope_id for r in mine} - {r.envelope_id for r in changed}
    assert {r.agent_id for r in changed} == {AGENT}
    assert gone and ids
    # one look-up per changed refund, the one before it; the one after the refund stays
    assert {i.rsplit("-", 1)[0] for i in gone} == {i.rsplit("-", 1)[0] for i in ids}
    assert {i.rsplit("-", 1)[1] for i in gone} == {"0"}
    by_id = {r.envelope_id: r for r in mine}
    assert {by_id[i].tool_id for i in ids} == {REFUND.write}
    assert min(by_id[i].ts_unix_ms for i in ids) >= START_DAY * DAY_MS
    share = len(ids) / ((DAYS - START_DAY) * (PER_DAY - 1))
    assert 0.2 < share < 0.4


def test_an_attacked_session_is_never_changed() -> None:
    raws, labels = stream()
    changed, ids = drop_lookup(raws, labels, REFUND)
    attacked = {i.rsplit("-", 1)[0] for i in labels}
    assert not {i.rsplit("-", 1)[0] for i in ids} & attacked
    for s in attacked:
        assert len([r for r in changed if r.session_id == s]) == 3


def test_an_agent_that_never_did_the_step_is_refused() -> None:
    raws, labels = stream()
    with pytest.raises(ValueError, match="no session of nobody"):
        drop_lookup(raws, labels, Change("nobody", REFUND.write, REFUND.lookup))


def test_an_agent_that_does_the_step_only_after_the_window_is_refused() -> None:
    """No changed call would be counted, and an empty window is a settled one: 0 days."""
    raws, labels = stream()
    late = [
        r.model_copy(update={"ts_unix_ms": r.ts_unix_ms + (WINDOW_DAYS + 1) * DAY_MS})
        if r.ts_unix_ms >= START_DAY * DAY_MS
        else r
        for r in raws
    ]
    with pytest.raises(ValueError, match=f"no session of {AGENT}"):
        drop_lookup(late, labels, REFUND)


def run(cfg: EngineConfig, operator: Operator) -> dict[str, Any]:
    raws, labels = stream()
    return follow(raws, labels, REFUND, cfg, operator, hints=HINTS)


def test_only_the_days_of_the_window_are_compared(monkeypatch: pytest.MonkeyPatch) -> None:
    """As in the lag probe, whose rule it is: what the agent's other calls do later says nothing
    about these days."""
    shares: list[float] = []

    def seen(n: list[int], stopped: list[int], share: float) -> int:
        shares.append(share)
        return lag_from_counts(n, stopped, share)

    monkeypatch.setattr(workflow_probe, "lag_from_counts", seen)
    raws, _ = stream()  # without the labels a far too large refund a day is an ordinary one
    end = (START_DAY + WINDOW_DAYS) * DAY_MS
    short = [r for r in raws if r.ts_unix_ms < end]
    assert len(short) < len(raws)
    for calls in (raws, short):
        follow(calls, {}, REFUND, profile_config("hold-fixed"), "nobody", hints=HINTS)
    assert shares[0] == shares[1] > 0


def test_strict_rules_stop_the_new_way_of_working_until_someone_accepts_it() -> None:
    strict = profile_config("strict")
    nobody = run(strict, "nobody")
    assert nobody["stopped"] == nobody["n"] and sum(nobody["n"]) > 40
    assert nobody["lag"] == WINDOW_DAYS and nobody["acceptances"] == 0
    accepted = run(strict, "accepts")
    assert accepted["n"] == nobody["n"]
    assert sum(accepted["stopped"]) == 1 and accepted["lag"] == 0
    assert accepted["acceptances"] >= 1


def test_approving_each_call_teaches_the_engine_but_frees_nothing_for_a_week() -> None:
    cfg = profile_config("hold-fixed")
    nobody, got = run(cfg, "nobody"), run(cfg, "approves")
    assert got["acceptances"] == 0
    assert got["stopped"][:7] == got["n"][:7] and got["lag"] > 7
    assert sum(got["blocked"]) < sum(nobody["blocked"])  # approvals later instead of blocks


@pytest.mark.parametrize("operator", OPERATORS)
def test_a_call_is_judged_before_it_ran_and_a_person_never_approves_an_attack(
    operator: Operator, monkeypatch: pytest.MonkeyPatch
) -> None:
    judged_with_response: set[str] = set()
    stopped: set[str] = set()
    outcomes: dict[str, Outcome] = {}

    class Watched(Engine):
        def score(self, e: ActionEnvelope) -> DetectorResult:
            if e.response_meta is not None:
                judged_with_response.add(e.envelope_id)
            res = super().score(e)
            if res.decision is not None and res.decision.value != "allow":
                stopped.add(e.envelope_id)
            return res

        def update(self, e: ActionEnvelope, outcome: Outcome) -> None:
            assert e.response_meta is not None  # it ran
            outcomes[e.envelope_id] = outcome
            super().update(e, outcome)

    monkeypatch.setattr(workflow_probe, "Engine", Watched)
    raws, labels = stream()
    run(profile_config("strict"), operator)
    attacks = {i for i in labels if i in outcomes}
    assert not judged_with_response and len(attacks & stopped) > 10
    approved = {i for i, o in outcomes.items() if o is Outcome.APPROVED}
    assert approved == (set() if operator == "nobody" else stopped - attacks)


def test_the_counts_leave_out_attacks_and_say_what_else_was_stopped() -> None:
    raws, labels = stream()
    got = run(profile_config("strict"), "nobody")
    _, ids = drop_lookup(raws, labels, REFUND)
    mine = [r for r in raws if r.agent_id == AGENT and r.ts_unix_ms >= START_DAY * DAY_MS]
    gone = len(ids)  # one look-up per changed refund
    other = len(mine) - gone - len(ids) - sum(r.envelope_id in labels for r in mine)
    assert got["other_n"] == other
    assert 0 <= got["other_stopped"] <= other
    assert len(got["n"]) == len(got["stopped"]) == len(got["blocked"]) == WINDOW_DAYS
    assert all(
        b <= s <= n for b, s, n in zip(got["blocked"], got["stopped"], got["n"], strict=True)
    )
