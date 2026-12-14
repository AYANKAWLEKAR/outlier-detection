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
    gone = await tools.call_tool("retrieve_charge", {"charge_id": "ch_nope"})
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
