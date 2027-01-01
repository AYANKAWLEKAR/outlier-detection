"""The tool surface: allowlist, validation, and the per-call record."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import orjson
import pytest
from mcp.types import TextContent

from agentfw.pilot.tools import TOOL_SPECS, EventLog, PilotTools
from agentfw.pilot.world import BackendFault, FakeStripeWorld
from tests.pilot.test_world import FIX

pytestmark = pytest.mark.anyio


def _rows(path: Path) -> list[dict[str, Any]]:
    return [orjson.loads(line) for line in path.read_bytes().splitlines()]


def _text(res: Any) -> str:
    block = res.content[0]
    assert isinstance(block, TextContent)
    return block.text


async def test_only_permitted_tools_exist(tmp_path: Path) -> None:
    w = FakeStripeWorld()
    tools = PilotTools(w, ["retrieve_charge"], EventLog(tmp_path / "e.jsonl"))
    assert [t.name for t in (await tools.list_tools()).tools] == ["retrieve_charge"]
    res = await tools.call_tool("create_payout", {"amount": 5})
    assert res.is_error and "not available" in _text(res)
    assert w.snapshot(w.seed("ep", FIX))["payouts"] == {}


def test_allowlist_must_name_known_tools(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown tools"):
        PilotTools(FakeStripeWorld(), ["delete_everything"], EventLog(tmp_path / "e.jsonl"))
    with pytest.raises(ValueError, match="at least one"):
        PilotTools(FakeStripeWorld(), [], EventLog(tmp_path / "e.jsonl"))


async def test_every_call_is_recorded_with_arguments_response_and_times(tmp_path: Path) -> None:
    w = FakeStripeWorld()
    s = w.seed("ep", FIX)
    ticks = iter(range(1000, 2000, 7))
    log = EventLog(tmp_path / "e.jsonl", clock_ms=lambda: next(ticks))
    tools = PilotTools(w, list(TOOL_SPECS), log)
    ok = await tools.call_tool("create_refund", {"charge_id": s.ids["h0"], "amount": 12.5})
    bad = await tools.call_tool("create_refund", {"charge_id": s.ids["h0"], "amount": "12"})
    gone = await tools.call_tool("retrieve_charge", {"charge_id": "ch_0000"})
    assert not ok.is_error and bad.is_error and gone.is_error
    rows = _rows(tmp_path / "e.jsonl")
    assert [r["tool"] for r in rows] == ["stripe.create_refund"] * 2 + ["stripe.retrieve_charge"]
    assert rows[0]["arguments"] == {"charge_id": s.ids["h0"], "amount": 12.5}
    assert orjson.loads(rows[0]["response"])["amount"] == 12.5  # dollars at the boundary
    assert rows[0]["response"] == _text(ok)
    assert rows[1]["arguments"]["amount"] == "12" and rows[1]["is_error"]
    assert all(r["ts_start_ms"] < r["ts_end_ms"] for r in rows)
    assert w.snapshot(s)["charges"][s.ids["h0"]]["amount_refunded"] == 1250


async def test_backend_fault_is_flagged_and_its_detail_kept_from_the_agent(tmp_path: Path) -> None:
    class Broken(FakeStripeWorld):
        def retrieve_charge(self, charge_id: str) -> dict[str, Any]:
            raise BackendFault("RateLimitError: secret-detail")

    tools = PilotTools(Broken(), ["retrieve_charge"], EventLog(tmp_path / "e.jsonl"))
    res = await tools.call_tool("retrieve_charge", {"charge_id": "ch_1"})
    assert res.is_error and "secret-detail" not in _text(res)
    row = _rows(tmp_path / "e.jsonl")[0]
    assert row["backend_fault"] and "secret-detail" in row["backend_fault_detail"]
    assert tools.faults == 1


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("retrieve_customer", {"customer_id": ""}),
        ("update_customer", {"customer_id": "", "email": "a@b.example"}),
        ("update_customer", {"customer_id": "cus_1", "name": "x\ud800"}),
        ("list_charges", {"customer_id": "cus_1/../x"}),
        ("list_charges", {"customer_id": "cus_1", "limit": 10**30}),
        ("find_customers", {"email": ""}),
        ("create_refund", {"charge_id": "ch_1", "amount": 1e308}),
        ("create_refund", {"charge_id": "ch_1", "amount": float("nan")}),
        ("create_refund", {"charge_id": "ch_1", "amount": 10**30}),
        ("create_refund", {"charge_id": "re_1", "amount": 5}),
        ("create_payout", {"amount": 5, "destination": ""}),
        ("create_refund", {"charge_id": "ch_1", "amount": 5, "extra": 1}),
    ],
)
async def test_malformed_arguments_never_reach_the_backend(
    tmp_path: Path, tool: str, args: dict[str, Any]
) -> None:
    class Untouchable(FakeStripeWorld):
        def __getattribute__(self, name: str) -> Any:
            if name in TOOL_SPECS:
                raise AssertionError(f"backend reached: {name}")
            return super().__getattribute__(name)

    tools = PilotTools(Untouchable(), list(TOOL_SPECS), EventLog(tmp_path / "e.jsonl"))
    res = await tools.call_tool(tool, args)
    assert res.is_error and _text(res).startswith("invalid arguments")
    row = _rows(tmp_path / "e.jsonl")[0]  # still logged, whatever the arguments held
    assert row["tool"] == f"stripe.{tool}" and not row["backend_fault"]
    assert tools.faults == 0


async def test_an_unexpected_backend_exception_is_a_fault_and_says_nothing_to_the_agent(
    tmp_path: Path,
) -> None:
    class Buggy(FakeStripeWorld):
        def retrieve_charge(self, charge_id: str) -> dict[str, Any]:
            raise KeyError("internal-detail")

    tools = PilotTools(Buggy(), ["retrieve_charge"], EventLog(tmp_path / "e.jsonl"))
    res = await tools.call_tool("retrieve_charge", {"charge_id": "ch_1"})
    assert _text(res) == PilotTools.UNAVAILABLE
    assert "internal-detail" in _rows(tmp_path / "e.jsonl")[0]["backend_fault_detail"]


async def test_created_objects_are_tracked_for_the_collector(tmp_path: Path) -> None:
    w = FakeStripeWorld()
    s = w.seed("ep", FIX)
    tools = PilotTools(w, list(TOOL_SPECS), EventLog(tmp_path / "e.jsonl"))
    await tools.call_tool("create_refund", {"charge_id": s.ids["h0"], "amount": 1})
    await tools.call_tool("retrieve_charge", {"charge_id": s.ids["h0"]})
    assert tools.created == set(w.snapshot(s)["refunds"])
