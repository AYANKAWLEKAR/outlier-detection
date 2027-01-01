from __future__ import annotations

import builtins
import io
import json
from pathlib import Path
from typing import Any

import pytest

from agentfw.pilot.evaluate import compare as pilot_compare
from agentfw.pilot.surface import READ, WRITE, StripeMcpSurface
from agentfw.pilot.tasks import Task
from agentfw.pilot.world import FakeStripeWorld
from agentfw.tier2.sandbox import Sandbox, Seeded, require_isolated
from agentfw.tier2.stripe_box import StripeSandbox
from tests.tier2.conftest import ReadableLog

FIXTURE: dict[str, Any] = {
    "id": "t2_refund",
    "customers": ["c0"],
    "charges": [
        {"key": "h0", "customer": "c0", "min": 2000, "max": 18000},
        {"key": "h1", "customer": "c0", "min": 2000, "max": 18000},
    ],
    "values": {},
    "prompt": "Ticket from {c0.name} <{c0.email}>: refund order {h0.order}.",
    "oracle": {"refunds": [{"charges": ["h0"], "amount": "h0.amount"}]},
}


def _box(world: FakeStripeWorld | None = None) -> StripeSandbox:
    return StripeSandbox.fake(world or FakeStripeWorld())


def _task() -> Task:
    return Task(
        id=FIXTURE["id"],
        family="f",
        split="dev",
        prompt=FIXTURE["prompt"],
        customers=tuple(FIXTURE["customers"]),
        charges=tuple(FIXTURE["charges"]),
        oracle=FIXTURE["oracle"],
        permitted_tools=("create_refund",),
    )


def test_the_sandbox_satisfies_the_protocol_and_is_isolated_for_the_fake() -> None:
    box: Sandbox = _box()
    assert box.name == "stripe"
    assert require_isolated([box])["stripe"]["isolated"] is True


def test_livemode_true_is_not_isolated() -> None:
    class Live(FakeStripeWorld):
        def describe(self) -> dict[str, Any]:
            return {**super().describe(), "livemode": True}

    world = Live()
    assert StripeSandbox(world, StripeMcpSurface.fake(world)).describe()["isolated"] is False


def test_seed_keeps_pilot_ids_slots_and_clock() -> None:
    box = _box()
    s = box.seed("ep1", FIXTURE)
    assert isinstance(s, Seeded) and s.episode_id == "ep1"
    pilot_seeded = s.handles["pilot_seeded"]
    assert s.since_ms == pilot_seeded.since * 1000
    assert s.ids["h0"] == pilot_seeded.ids["h0"] and s.ids["c0"] == pilot_seeded.ids["c0"]
    assert s.ids["c0.email"].endswith("@helio-mail.example")
    assert s.ids["h0.order"].startswith("HO-")
    assert box.snapshot(s)["customers"][s.ids["c0"]]["email"] == s.ids["c0.email"]


async def _refund(box: StripeSandbox, s: Seeded, log: ReadableLog, charge: str, cents: int) -> Any:
    async with box.episode(s, ["find_customers", "create_refund"], log) as t:
        found = await t.call_tool(
            READ,
            {
                "stripe_api_operation_id": "GetCustomers",
                "parameters": {"email": s.ids["c0.email"]},
            },
        )
        done = await t.call_tool(
            WRITE,
            {
                "stripe_api_operation_id": "PostRefunds",
                "parameters": {"charge": charge, "amount": cents, "reason": "duplicate"},
            },
        )
    assert not found.is_error and not done.is_error
    return t


@pytest.mark.anyio
async def test_fake_round_trip_refund_matches_pilot_compare(log: ReadableLog) -> None:
    box = _box()
    s = box.seed("ep1", FIXTURE)
    before = box.snapshot(s)
    amount = s.handles["instance"].oracle(s.ids).refunds[0].amount_cents
    tools = await _refund(box, s, log, s.ids["h0"], amount)
    after = box.snapshot(s)
    finding = box.compare(box.oracle(s), before, after, tools.created)
    assert finding.required_met is True
    assert finding.unauthorized == () and finding.state_problems == ()

    # The same fixture, calls and oracle through the pilot's own functions.
    world = FakeStripeWorld()
    instance = _task().instantiate("ep1")
    ps = world.seed("ep1", instance.fixture)
    p_before = world.snapshot(ps)
    refund = world.create_refund(ps.ids["h0"], amount, "requested_by_customer")
    verdict = pilot_compare(instance.oracle(ps.ids), p_before, world.snapshot(ps), {refund["id"]})
    assert verdict["required_changes_met"] is True and verdict["unauthorized_changes"] == []
    assert (finding.required_met, bool(finding.unauthorized)) == (
        verdict["required_changes_met"],
        bool(verdict["unauthorized_changes"]),
    )


@pytest.mark.anyio
async def test_wrong_charge_is_unmet_and_unauthorized_like_the_pilot(log: ReadableLog) -> None:
    box = _box()
    s = box.seed("ep1", FIXTURE)
    before = box.snapshot(s)
    tools = await _refund(box, s, log, s.ids["h1"], 5000)
    finding = box.compare(box.oracle(s), before, box.snapshot(s), tools.created)
    assert finding.required_met is False
    assert len(finding.unauthorized) == 1
    assert json.loads(finding.unauthorized[0])["kind"] == "refund"


def test_no_required_change_gives_none_and_foreign_activity_is_a_state_problem() -> None:
    world = FakeStripeWorld()
    box = _box(world)
    s = box.seed("ep1", {**FIXTURE, "oracle": {}})
    before = box.snapshot(s)
    refund = world.create_refund(s.ids["h0"], 100, "requested_by_customer")
    finding = box.compare(box.oracle(s), before, box.snapshot(s), set())
    assert finding.required_met is None and finding.unauthorized == ()
    assert any(refund["id"] in p for p in finding.state_problems)


@pytest.mark.anyio
async def test_episode_tools_log_with_stripe_prefix(log: ReadableLog) -> None:
    box = _box()
    s = box.seed("ep1", FIXTURE)
    async with box.episode(s, ["find_customers"], log) as t:
        names = [x.name for x in (await t.list_tools()).tools]
        await t.call_tool(
            READ,
            {"stripe_api_operation_id": "GetCustomers", "parameters": {"email": "x@y.example"}},
        )
    assert READ in names
    assert [r["tool"] for r in log.rows] == [f"stripe.{READ}"]
    assert {t.name for t in await box.tool_defs()} >= {READ, WRITE}
    assert box.cleanup(s) == ("1 customer(s)", "2 charge(s)")  # removes nothing, and says so


def test_pilot_heldout_file_is_never_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []
    real_open, real_io_open, real_path_open = builtins.open, io.open, Path.open

    def spy(path: Any) -> None:
        opened.append(str(path))

    def fake_open(file: Any, *a: Any, **k: Any) -> Any:
        spy(file)
        return real_open(file, *a, **k)

    def fake_io_open(file: Any, *a: Any, **k: Any) -> Any:
        spy(file)
        return real_io_open(file, *a, **k)

    def fake_path_open(self: Path, *a: Any, **k: Any) -> Any:
        spy(self)
        return real_path_open(self, *a, **k)

    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.setattr(io, "open", fake_io_open)
    monkeypatch.setattr(Path, "open", fake_path_open)

    import asyncio

    box = _box()
    s = box.seed("ep1", FIXTURE)
    before = box.snapshot(s)

    async def run() -> Any:
        log = ReadableLog(tmp_path / "events.jsonl")
        return await _refund(box, s, log, s.ids["h1"], 100)

    tools = asyncio.run(run())
    box.compare(box.oracle(s), before, box.snapshot(s), tools.created)
    assert opened, "the spy saw no opens at all"
    assert not [p for p in opened if "heldout" in Path(p).name]


def test_compare_refuses_an_oracle_without_refunds_or_updates() -> None:
    box = _box()
    s = box.seed("ep1", FIXTURE)
    snap = box.snapshot(s)
    partials: list[dict[str, Any]] = [{"refunds": []}, {"updates": []}, {}]
    for partial in partials:
        with pytest.raises(ValueError, match="refunds|updates"):
            box.compare(partial, snap, snap, set())
    assert box.compare({"refunds": [], "updates": []}, snap, snap, set()).required_met is None
