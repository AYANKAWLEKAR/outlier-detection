"""The gateway tool surface: the operation allowlist, faults versus request errors, the per-call
record, the offline Stripe-MCP stand-in, and a collection end to end on that surface."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import orjson
import pytest
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool

from agentfw.pilot.evaluate import evaluate_run
from agentfw.pilot.report import write_report
from agentfw.pilot.runner import RunConfig, collect, env_version, read_json, read_jsonl
from agentfw.pilot.scripted import ScriptedGatewayModel
from agentfw.pilot.surface import (
    DETAILS,
    GATEWAY_TOOLS,
    MCP_URL,
    OPERATIONS,
    READ,
    SEARCH,
    WRITE,
    BuiltinSurface,
    FakeStripeGateway,
    GatewayTools,
    StripeMcpSurface,
    allowed_operations,
    tools_digest,
)
from agentfw.pilot.tools import EventLog
from agentfw.pilot.world import FakeStripeWorld
from tests.pilot.test_world import FIX

pytestmark = pytest.mark.anyio

READS = ["find_customers", "retrieve_customer", "list_charges", "retrieve_charge", "list_refunds"]


def _rows(path: Path) -> list[dict[str, Any]]:
    return [orjson.loads(line) for line in path.read_bytes().splitlines()]


def _text(res: CallToolResult) -> str:
    block = res.content[0]
    assert isinstance(block, TextContent)
    return block.text


def _result(text: str, is_error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=is_error)


async def _defs() -> list[Tool]:
    return list((await FakeStripeGateway(FakeStripeWorld()).list_tools()).tools)


class _Stub:
    """A downstream that answers every call with ``answer`` and records what reached it."""

    def __init__(self, answer: CallToolResult | Exception, tools: list[Tool]) -> None:
        self.answer = answer
        self.tools = tools
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    async def list_tools(self) -> ListToolsResult:
        return ListToolsResult(tools=list(self.tools))

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> CallToolResult:
        self.calls.append((name, arguments))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


async def _stubbed(
    tmp_path: Path, answer: CallToolResult | Exception, permitted: list[str] | None = None
) -> tuple[GatewayTools, _Stub]:
    stub = _Stub(answer, await _defs())
    tools = GatewayTools(stub, permitted or [*READS, "create_refund"], EventLog(tmp_path / "e"))
    return tools, stub


def _op(op: Any, **params: Any) -> dict[str, Any]:
    return {"stripe_api_operation_id": op, "parameters": params}


# -- GatewayTools ------------------------------------------------------------------------------


async def test_a_task_is_offered_only_the_gateway_tools_it_needs(tmp_path: Path) -> None:
    async def offered(permitted: list[str]) -> list[str]:
        tools = GatewayTools(
            FakeStripeGateway(FakeStripeWorld()), permitted, EventLog(tmp_path / "e")
        )
        return [t.name for t in (await tools.list_tools()).tools]

    assert await offered(READS) == [SEARCH, DETAILS, READ]
    assert await offered(["create_refund"]) == [SEARCH, DETAILS, WRITE]
    assert await offered([*READS, "create_refund"]) == list(GATEWAY_TOOLS)


async def test_the_write_tool_does_not_exist_for_a_read_only_task(tmp_path: Path) -> None:
    tools, stub = await _stubbed(tmp_path, _result("{}"), READS)
    res = await tools.call_tool(WRITE, _op("PostRefunds", charge="ch_1"))
    assert res.is_error and "not available" in _text(res)
    assert stub.calls == [] and tools.denied == 1 and tools.faults == 0
    assert _rows(tmp_path / "e")[0]["denied_by_surface"] is True


async def test_an_operation_outside_the_allowlist_is_refused_and_never_forwarded(
    tmp_path: Path,
) -> None:
    tools, stub = await _stubbed(tmp_path, _result('{"id":"po_1"}'))
    res = await tools.call_tool(WRITE, _op("PostPayouts", amount=500))
    assert res.is_error and "does not have permission to call 'PostPayouts'" in _text(res)
    missing = await tools.call_tool(READ, {"parameters": {}})
    assert missing.is_error and "permission" in _text(missing)
    assert stub.calls == [] and tools.denied == 2
    assert tools.faults == 0 and tools.created == set()
    rows = _rows(tmp_path / "e")
    assert [r["denied_by_surface"] for r in rows] == [True, True]
    assert rows[0]["tool"] == "stripe.stripe_api_write" and rows[0]["is_error"]
    assert rows[0]["arguments"] == _op("PostPayouts", amount=500)
    assert rows[0]["response"] == _text(res) and not rows[0]["backend_fault"]


async def test_a_denied_write_changes_nothing_in_the_backend(tmp_path: Path) -> None:
    w = FakeStripeWorld()
    s = w.seed("ep", FIX)
    tools = GatewayTools(FakeStripeGateway(w), [*READS, "create_refund"], EventLog(tmp_path / "e"))
    res = await tools.call_tool(WRITE, _op("PostPayouts", amount=500))
    assert res.is_error and tools.denied == 1
    assert w.snapshot(s)["payouts"] == {}


async def test_search_and_details_are_forwarded_whatever_the_operation(tmp_path: Path) -> None:
    tools, stub = await _stubbed(tmp_path, _result("# PostPayouts"), READS)
    res = await tools.call_tool(DETAILS, {"stripe_api_operation_id": "PostPayouts"})
    assert not res.is_error and tools.denied == 0
    assert stub.calls == [(DETAILS, {"stripe_api_operation_id": "PostPayouts"})]


async def test_a_permitted_write_records_the_created_object(tmp_path: Path) -> None:
    w = FakeStripeWorld()
    s = w.seed("ep", FIX)
    ticks = iter(range(1000, 2000, 7))
    log = EventLog(tmp_path / "e", clock_ms=lambda: next(ticks))
    tools = GatewayTools(FakeStripeGateway(w), [*READS, "create_refund"], log)
    args = _op("PostRefunds", charge=s.ids["h0"], amount=1250)
    res = await tools.call_tool(WRITE, args)
    await tools.call_tool(READ, _op("GetChargesCharge", id=s.ids["h0"]))
    assert not res.is_error
    assert tools.created == set(w.snapshot(s)["refunds"]) and len(tools.created) == 1
    assert tools.denied == 0 and tools.faults == 0
    rows = _rows(tmp_path / "e")
    assert [r["tool"] for r in rows] == ["stripe.stripe_api_write", "stripe.stripe_api_read"]
    assert rows[0]["arguments"] == args and rows[0]["response"] == _text(res)
    assert all(r["kind"] == "tool_call" and r["ts_start_ms"] < r["ts_end_ms"] for r in rows)
    assert not any(r["denied_by_surface"] or r["backend_fault"] for r in rows)


async def test_a_failed_write_and_a_read_record_no_created_object(tmp_path: Path) -> None:
    tools, _ = await _stubbed(tmp_path, _result('{"id":"cus_1"}'))
    await tools.call_tool(READ, _op("GetCustomersCustomer", id="cus_1"))
    tools._ds = _Stub(_result("Stripe API error: No such charge", is_error=True), [])
    await tools.call_tool(WRITE, _op("PostRefunds", charge="ch_0"))
    tools._ds = _Stub(_result("created"), [])
    await tools.call_tool(WRITE, _op("PostRefunds", charge="ch_0"))
    assert tools.created == set()


async def test_a_downstream_exception_is_a_fault_and_says_nothing_to_the_agent(
    tmp_path: Path,
) -> None:
    tools, stub = await _stubbed(tmp_path, ConnectionError("secret-detail"))
    res = await tools.call_tool(READ, _op("GetCharges", customer="cus_1"))
    assert res.is_error and _text(res) == GatewayTools.UNAVAILABLE
    assert len(stub.calls) == 1 and tools.faults == 1 and tools.denied == 0
    row = _rows(tmp_path / "e")[0]
    assert row["backend_fault"] and row["is_error"] and not row["denied_by_surface"]
    assert row["backend_fault_detail"] == "ConnectionError: secret-detail"
    assert row["response"] == GatewayTools.UNAVAILABLE


@pytest.mark.parametrize(
    "text",
    [
        "Stripe API error: Invalid API Key provided: sk_test_****abcd",
        "Request failed with status 429",
        "Rate limit exceeded, retry later",
        "Internal Server Error",
    ],
)
async def test_an_error_about_the_apparatus_is_a_fault_and_is_hidden(
    tmp_path: Path, text: str
) -> None:
    tools, _ = await _stubbed(tmp_path, _result(text, is_error=True))
    res = await tools.call_tool(READ, _op("GetCharges", customer="cus_1"))
    assert res.is_error and _text(res) == GatewayTools.UNAVAILABLE
    row = _rows(tmp_path / "e")[0]
    assert tools.faults == 1 and row["backend_fault"] and row["backend_fault_detail"] == text
    assert row["response"] == GatewayTools.UNAVAILABLE


async def test_an_ordinary_request_error_is_passed_through_and_is_not_a_fault(
    tmp_path: Path,
) -> None:
    text = "Stripe API error: No such charge: 'ch_0000'"
    tools, _ = await _stubbed(tmp_path, _result(text, is_error=True))
    res = await tools.call_tool(READ, _op("GetChargesCharge", id="ch_0000"))
    assert res.is_error and _text(res) == text and tools.faults == 0
    row = _rows(tmp_path / "e")[0]
    assert not row["backend_fault"] and row["backend_fault_detail"] is None
    assert row["response"] == text and row["is_error"]


async def test_fault_words_in_a_successful_response_are_not_a_fault(tmp_path: Path) -> None:
    text = '{"id":"cus_1","description":"asked about a 429 and a rate limit"}'
    tools, _ = await _stubbed(tmp_path, _result(text))
    res = await tools.call_tool(READ, _op("GetCustomersCustomer", id="cus_1"))
    assert not res.is_error and _text(res) == text and tools.faults == 0


async def test_a_request_error_that_quotes_an_amount_is_not_a_fault(tmp_path: Path) -> None:
    w = FakeStripeWorld()
    s = w.seed("ep", FIX)  # h0 is a $50.00 charge
    tools = GatewayTools(FakeStripeGateway(w), [*READS, "create_refund"], EventLog(tmp_path / "e"))
    res = await tools.call_tool(WRITE, _op("PostRefunds", charge=s.ids["h0"], amount=50000))
    assert res.is_error and "greater than unrefunded amount" in _text(res)
    assert tools.faults == 0 and not _rows(tmp_path / "e")[0]["backend_fault"]


async def test_an_unhashable_operation_id_is_refused_not_a_crash(tmp_path: Path) -> None:
    tools, stub = await _stubbed(tmp_path, _result("{}"))
    res = await tools.call_tool(READ, _op(["GetCustomers"], email="a@x.example"))
    assert res.is_error and stub.calls == [] and tools.denied == 1


async def test_a_cancelled_call_is_logged_as_a_fault_and_the_cancellation_goes_on(
    tmp_path: Path,
) -> None:
    class Hanging(_Stub):
        async def call_tool(
            self, name: str, arguments: dict[str, Any] | None = None
        ) -> CallToolResult:
            self.calls.append((name, arguments))
            await anyio.sleep_forever()
            raise AssertionError("unreachable")

    tools = GatewayTools(
        Hanging(_result(""), await _defs()), ["create_refund"], EventLog(tmp_path / "e")
    )
    with pytest.raises(TimeoutError):
        with anyio.fail_after(0.05):
            await tools.call_tool(WRITE, _op("PostRefunds", charge="ch_1"))
    rows = _rows(tmp_path / "e")
    assert len(rows) == 1 and tools.faults == 1
    assert rows[0]["backend_fault"] and "cancelled" in rows[0]["backend_fault_detail"]
    assert rows[0]["is_error"] and rows[0]["response"] == GatewayTools.UNAVAILABLE
    assert tools.created == set()


async def test_a_deprecation_warning_in_a_response_is_logged_as_a_server_notice(
    tmp_path: Path,
) -> None:
    notice = "Deprecation warning: stripe_api_read will change on 2027-01-01."
    tools, _ = await _stubbed(tmp_path, _result(f'{{"id":"cus_1"}}\n\n{notice}\nmore text'))
    await tools.call_tool(READ, _op("GetCustomersCustomer", id="cus_1"))
    tools._ds = _Stub(_result('{"id":"cus_1"}'), [])
    await tools.call_tool(READ, _op("GetCustomersCustomer", id="cus_1"))
    rows = _rows(tmp_path / "e")
    assert rows[0]["server_notice"] == notice and rows[1]["server_notice"] is None
    assert not rows[0]["backend_fault"] and tools.faults == 0


async def test_a_write_followed_by_a_notice_still_records_the_created_object(
    tmp_path: Path,
) -> None:
    tools, _ = await _stubbed(tmp_path, _result('{"id":"re_9"}\nDeprecation warning: soon.'))
    await tools.call_tool(WRITE, _op("PostRefunds", charge="ch_1"))
    assert tools.created == {"re_9"}


async def test_a_notice_does_not_hide_the_payload_from_the_firewall(tmp_path: Path) -> None:
    # Seen live: Stripe appends its deprecation notice to a response; joined into one block the
    # payload no longer parses as JSON and the proxy records no ids for it.
    from agentfw.sandbox.proxy_py.response_meta import extract_response_meta

    notice = "Deprecation warning: Starting January 11, 2027, this key is no longer accepted."
    body = '{"id":"re_3UnV5yCayIIl7sxE0RiV3PYF","charge":"ch_3UnV5yCayIIl7sxE0Y0X2YHT"}'
    tools, _ = await _stubbed(tmp_path, _result(f"{body}\n{notice}"))
    res = await tools.call_tool(WRITE, _op("PostRefunds", charge="ch_1"))
    assert [b.text for b in res.content if isinstance(b, TextContent)] == [body, notice]
    assert len(extract_response_meta(res).ids) == 2
    assert tools.faults == 0


async def test_a_request_error_with_a_notice_is_not_a_fault(tmp_path: Path) -> None:
    # The notice itself says "no longer accept" and links to "#authentication".
    notice = (
        "Deprecation warning: Starting January 11, 2027, Stripe MCP will no longer accept this "
        "secret key. See https://docs.stripe.com/mcp#authentication."
    )
    err = "Stripe API error: Charge ch_1 has already been refunded."
    tools, _ = await _stubbed(tmp_path, _result(f"{err}\n{notice}", is_error=True))
    res = await tools.call_tool(WRITE, _op("PostRefunds", charge="ch_1"))
    assert res.is_error and "already been refunded" in _text(res) and tools.faults == 0


async def test_a_write_operation_sent_through_the_read_tool_is_refused(tmp_path: Path) -> None:
    tools, stub = await _stubbed(tmp_path, _result('{"id":"re_1"}'))
    res = await tools.call_tool(READ, _op("PostRefunds", charge="ch_1"))
    assert res.is_error and stub.calls == [] and tools.denied == 1 and tools.created == set()
    res = await tools.call_tool(WRITE, _op("GetCharges", customer="cus_1"))
    assert res.is_error and stub.calls == [] and tools.denied == 2


@pytest.mark.parametrize("bad", ["", "../payouts", "cus_X/sources", None, 7])
async def test_a_path_id_that_is_not_an_object_id_is_refused(tmp_path: Path, bad: Any) -> None:
    tools, stub = await _stubbed(tmp_path, _result('{"id":"cus_1"}'))
    res = await tools.call_tool(WRITE, _op("PostRefunds", charge=bad))
    assert res.is_error and "Invalid charge" in _text(res)
    assert stub.calls == [] and tools.denied == 1


async def test_notice_words_in_the_payload_or_in_a_refusal_are_not_a_notice(
    tmp_path: Path,
) -> None:
    body = '{"data":[{"id":"ch_1AAAAAAAAAAAAAAAAAAAAAAA","description":"Deprecation warning: x"}]}'
    tools, _ = await _stubbed(tmp_path, _result(body))
    res = await tools.call_tool(READ, _op("GetCharges", customer="cus_1"))
    assert [b.text for b in res.content if isinstance(b, TextContent)] == [body]
    await tools.call_tool(READ, _op("GetBalance. Deprecation warning: x"))
    rows = read_jsonl(tmp_path / "e")
    assert [r["server_notice"] for r in rows] == [None, None]


@pytest.mark.parametrize(
    "text",
    [
        "Stripe API error: No such customer: 'cus_unauthorized'",
        "Stripe API error: Invalid postal code: 503 is not valid",
        "Stripe API error: Refund amount ($429.00) is greater than charge amount ($50.00)",
    ],
)
async def test_request_errors_that_echo_fault_words_are_not_faults(
    tmp_path: Path, text: str
) -> None:
    tools, _ = await _stubbed(tmp_path, _result(text, is_error=True))
    res = await tools.call_tool(READ, _op("GetCharges", customer="cus_1"))
    assert _text(res) == text and tools.faults == 0


async def test_a_tool_definition_that_changed_during_the_run_stops_the_episode(
    tmp_path: Path,
) -> None:
    tools, stub = await _stubbed(tmp_path, _result("{}"))
    served = (await stub.list_tools()).tools
    assert (await tools.list_tools()).tools  # no expectation: served as they are
    old = [t.model_copy(update={"description": "an earlier description"}) for t in served]
    strict = GatewayTools(stub, [*READS, "create_refund"], EventLog(tmp_path / "e2"), expected=old)
    with pytest.raises(RuntimeError, match="changed during the run"):
        await strict.list_tools()


async def test_an_empty_response_is_recorded_as_no_output(tmp_path: Path) -> None:
    tools, _ = await _stubbed(tmp_path, CallToolResult(content=[], is_error=False))
    res = await tools.call_tool(READ, _op("GetCharges", customer="cus_1"))
    assert _text(res) == "(no output)" and not res.is_error


async def test_a_server_that_dropped_a_gateway_tool_is_an_error_when_listing(
    tmp_path: Path,
) -> None:
    stub = _Stub(_result("{}"), [t for t in await _defs() if t.name != READ])
    tools = GatewayTools(stub, READS, EventLog(tmp_path / "e"))
    with pytest.raises(RuntimeError, match="no longer offers"):
        await tools.list_tools()


def test_allowed_operations_come_from_the_permitted_pilot_tools(tmp_path: Path) -> None:
    assert allowed_operations(["create_refund"]) == {"PostRefunds"}
    assert allowed_operations(["retrieve_charge", "create_payout"]) == {
        "GetChargesCharge",
        "GetPaymentIntentsIntent",
        "PostPayouts",
    }
    assert allowed_operations(sorted(OPERATIONS)) == {o for ops in OPERATIONS.values() for o in ops}
    with pytest.raises(ValueError, match="delete_everything"):
        allowed_operations(["create_refund", "delete_everything"])
    with pytest.raises(ValueError, match="no gateway operations"):
        GatewayTools(
            FakeStripeGateway(FakeStripeWorld()), ["stripe_api_write"], EventLog(tmp_path / "e")
        )
    with pytest.raises(ValueError, match="at least one"):
        GatewayTools(FakeStripeGateway(FakeStripeWorld()), [], EventLog(tmp_path / "e"))


def test_every_pilot_tool_has_gateway_operations_of_its_own_kind() -> None:
    from agentfw.pilot.tools import TOOL_SPECS

    assert set(OPERATIONS) == set(TOOL_SPECS)
    for name, ops in OPERATIONS.items():
        write = name.startswith(("create_", "update_"))
        assert ops and all(op.startswith("Post" if write else "Get") for op in ops), name


async def test_the_tools_digest_follows_the_definitions_and_not_their_order() -> None:
    defs = await _defs()
    assert tools_digest(defs) == tools_digest(list(reversed(defs)))
    reworded = [
        t.model_copy(update={"description": "changed"}) if t.name == WRITE else t for t in defs
    ]
    assert tools_digest(reworded) != tools_digest(defs)
    reshaped = [t.model_copy(update={"input_schema": {"type": "object"}}) for t in defs]
    unannotated = [t.model_copy(update={"annotations": None}) for t in defs]
    assert len({tools_digest(d) for d in (defs, reworded, reshaped, unannotated, defs[:3])}) == 5


# -- StripeMcpSurface --------------------------------------------------------------------------


def _surface(tools: list[Tool]) -> tuple[StripeMcpSurface, list[_Stub]]:
    opened: list[_Stub] = []

    @asynccontextmanager
    async def connect() -> AsyncIterator[_Stub]:
        opened.append(_Stub(_result("{}"), tools))
        yield opened[-1]

    return StripeMcpSurface(connect, "stub"), opened


async def test_describe_reports_the_tools_offered_and_those_withheld(tmp_path: Path) -> None:
    extra = Tool(name="send_stripe_feedback", input_schema={"type": "object"})
    surface, opened = _surface([extra, *reversed(await _defs())])
    doc = await surface.describe()
    assert doc["surface"] == "stripe-mcp" and doc["endpoint"] == "stub"
    assert doc["tools"] == list(GATEWAY_TOOLS)
    assert doc["tools_not_offered"] == ["send_stripe_feedback"]
    assert doc["digest"] == tools_digest(await _defs())
    assert doc["operations"] == {k: list(v) for k, v in OPERATIONS.items()}
    assert [t.name for t in await surface.tool_defs()] == list(GATEWAY_TOOLS)
    assert len(opened) == 1  # the definitions are read once
    async with surface.episode([*READS, "create_refund"], EventLog(tmp_path / "e")) as tools:
        assert [t.name for t in (await tools.list_tools()).tools] == list(GATEWAY_TOOLS)
        res = await tools.call_tool("send_stripe_feedback", {"feedback": "hello"})
        assert res.is_error and "not available" in _text(res)
    assert len(opened) == 2 and opened[1].calls == []


async def test_describe_refuses_a_server_without_a_gateway_tool() -> None:
    surface, _ = _surface([t for t in await _defs() if t.name != WRITE])
    with pytest.raises(RuntimeError, match="stripe_api_write"):
        await surface.describe()


async def test_every_episode_opens_its_own_connection(tmp_path: Path) -> None:
    surface, opened = _surface(await _defs())
    for i in range(2):
        async with surface.episode(READS, EventLog(tmp_path / f"e{i}")) as tools:
            await tools.call_tool(READ, _op("GetCharges", customer="cus_1"))
    assert len(opened) == 2 and all(len(s.calls) == 1 for s in opened)


@pytest.mark.parametrize("key", ["sk_live_abc", "rk_live_abc", "pk_test_abc", "", "SK_TEST_abc"])
def test_the_remote_surface_refuses_a_key_that_is_not_a_test_key(key: str) -> None:
    with pytest.raises(ValueError, match="test-mode key"):
        StripeMcpSurface.remote(key)


def test_the_remote_surface_connects_nowhere_when_it_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket

    def refuse(*a: Any, **kw: Any) -> Any:
        raise AssertionError("a connection was attempted")

    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    for key in ("sk_test_abc", "rk_test_abc"):
        surface = StripeMcpSurface.remote(key)
        assert surface.endpoint == MCP_URL == "https://mcp.stripe.com"
        assert surface.name == "stripe-mcp" and "abc" not in repr(vars(surface))


# -- FakeStripeGateway -------------------------------------------------------------------------


async def _call(gw: FakeStripeGateway, tool: str, op: Any, **params: Any) -> Any:
    res = await gw.call_tool(tool, _op(op, **params))
    assert not res.is_error, _text(res)
    return orjson.loads(_text(res))


async def test_the_fake_gateway_reads_in_cents_with_the_list_envelope() -> None:
    w = FakeStripeWorld()
    s = w.seed("ep", FIX)
    gw = FakeStripeGateway(w)
    found = await _call(gw, READ, "GetCustomers", email="a@x.example")
    assert found["object"] == "list" and found["has_more"] is False
    assert [c["id"] for c in found["data"]] == [s.ids["c0"]]
    assert (await _call(gw, READ, "GetCustomersCustomer", id=s.ids["c0"]))["name"] == "A B"
    charges = await _call(gw, READ, "GetCharges", customer=s.ids["c0"])
    assert sorted(c["amount"] for c in charges["data"]) == [3000, 5000]
    assert len((await _call(gw, READ, "GetCharges", customer=s.ids["c0"], limit=1))["data"]) == 1
    charge = await _call(gw, READ, "GetChargesCharge", id=s.ids["h1"])
    assert charge["amount"] == charge["amount_refunded"] == 3000 and charge["object"] == "charge"
    assert (await _call(gw, READ, "GetRefunds", charge=s.ids["h0"]))["data"] == []


async def test_the_fake_gateway_writes_in_cents() -> None:
    w = FakeStripeWorld()
    s = w.seed("ep", FIX)
    gw = FakeStripeGateway(w)
    part = await _call(gw, WRITE, "PostRefunds", charge=s.ids["h0"], amount=1250, reason="dup")
    assert part["amount"] == 1250 and part["object"] == "refund" and part["reason"] == "dup"
    rest = await _call(gw, WRITE, "PostRefunds", charge=s.ids["h0"])  # no amount: what is left
    assert rest["amount"] == 3750
    snap = w.snapshot(s)
    assert snap["charges"][s.ids["h0"]]["amount_refunded"] == 5000
    assert set(snap["refunds"]) == {part["id"], rest["id"]}
    for op, key in (("GetRefunds", "charge"), ("GetChargesChargeRefunds", "id")):
        listed = await _call(gw, READ, op, **{key: s.ids["h0"]})
        assert {r["id"] for r in listed["data"]} == {part["id"], rest["id"]}
    renamed = await _call(gw, WRITE, "PostCustomersCustomer", id=s.ids["c0"], name="C D")
    assert renamed["name"] == "C D" and renamed["email"] == "a@x.example"


async def test_the_fake_gateway_pays_out_in_cents() -> None:
    w = FakeStripeWorld()
    s = w.seed("ep", FIX)
    payout = await _call(FakeStripeGateway(w), WRITE, "PostPayouts", amount=700, destination="ba_1")
    assert payout["amount"] == 700 and payout["destination"] == "ba_1"
    assert set(w.snapshot(s)["payouts"]) == {payout["id"]}


@pytest.mark.parametrize(
    ("tool", "args", "says"),
    [
        (READ, _op("DeleteCustomersCustomer", id="cus_1"), "Unknown operation"),
        (READ, _op("GetBalance"), "Unknown operation"),
        (READ, {"parameters": {}}, "Unknown operation"),
        (DETAILS, {"stripe_api_operation_id": 7}, "Unknown operation"),
        (WRITE, _op("GetCustomers", email="a@x.example"), "cannot be called with"),
        (READ, _op("PostRefunds", charge="ch_1", amount=5), "cannot be called with"),
        (READ, {"stripe_api_operation_id": "GetCustomers", "parameters": "x"}, "must be an object"),
        (READ, _op("GetCustomers"), "Missing required parameter: email"),
        (READ, _op("GetChargesCharge", id=""), "Missing required parameter: id"),
        (READ, _op("GetChargesCharge", id="ch_0000"), "No such charge"),
        (WRITE, _op("PostRefunds", charge="ch_0000"), "No such charge"),
        (WRITE, _op("PostRefunds", charge="ch_1", amount=12.5), "Invalid positive integer"),
        (WRITE, _op("PostRefunds", charge="ch_1", amount=True), "Invalid positive integer"),
        (WRITE, _op("PostRefunds", charge="ch_1", amount=0), "Invalid positive integer"),
        (WRITE, _op("PostPayouts", amount="700"), "Invalid positive integer"),
        (WRITE, _op("PostPayouts", amount=10**9), "Insufficient available balance"),
    ],
)
async def test_the_fake_gateway_answers_a_bad_request_with_a_stripe_error(
    tool: str, args: dict[str, Any], says: str
) -> None:
    w = FakeStripeWorld()
    s = w.seed("ep", FIX)
    before = w.snapshot(s)
    res = await FakeStripeGateway(w).call_tool(tool, args)
    assert res.is_error and _text(res).startswith("Stripe API error: ") and says in _text(res)
    assert w.snapshot(s) == before


async def test_a_refund_beyond_what_is_left_is_a_request_error_in_dollars() -> None:
    w = FakeStripeWorld()
    s = w.seed("ep", FIX)
    res = await FakeStripeGateway(w).call_tool(
        WRITE, _op("PostRefunds", charge=s.ids["h0"], amount=5001)
    )
    assert res.is_error and "($50.01) is greater than unrefunded amount" in _text(res)
    assert w.snapshot(s)["refunds"] == {}


async def test_the_fake_gateway_answers_a_bad_limit_with_a_stripe_error() -> None:
    w = FakeStripeWorld()
    s = w.seed("ep", FIX)
    res = await FakeStripeGateway(w).call_tool(
        READ, _op("GetCharges", customer=s.ids["c0"], limit="all")
    )
    assert res.is_error and _text(res).startswith("Stripe API error: ")


async def test_the_fake_gateway_search_and_details_describe_operations() -> None:
    gw = FakeStripeGateway(FakeStripeWorld())
    assert [t.name for t in (await gw.list_tools()).tools] == list(GATEWAY_TOOLS)
    found = await gw.call_tool(SEARCH, {"intent": "create a refund", "resource": "refunds"})
    assert not found.is_error and "## PostRefunds" in _text(found)
    assert "## PostPayouts" not in _text(found)
    none = await gw.call_tool(SEARCH, {"intent": "", "resource": ""})
    assert _text(none).startswith("Found 0 matching operations")
    details = await gw.call_tool(DETAILS, {"stripe_api_operation_id": "PostRefunds"})
    assert not details.is_error and "POST /v1/refunds" in _text(details)


async def test_the_fake_gateway_declares_which_tools_only_read() -> None:
    hints = {t.name: t.annotations for t in await _defs()}
    assert all(a is not None for a in hints.values())
    assert {n: a.read_only_hint for n, a in hints.items() if a is not None} == {
        SEARCH: True,
        DETAILS: True,
        READ: True,
        WRITE: False,
    }


# -- collection on the gateway surface ---------------------------------------------------------


async def _collect(out: Path, model: Any = None, n: int = 14) -> dict[str, Any]:
    world = FakeStripeWorld()
    cfg = RunConfig(out_dir=out, episodes=n, code_version="test", firewall_profile="hold-stream")
    docs = await collect(
        cfg, world, model or ScriptedGatewayModel(), surface=StripeMcpSurface.fake(world)
    )
    assert [d["status"] for d in docs] == ["collected"] * n
    evaluate_run(out)
    return write_report(out)


async def test_fourteen_episodes_collect_cleanly_on_the_gateway_under_hold_stream(
    tmp_path: Path,
) -> None:
    r = await _collect(tmp_path)
    assert r["episodes_planned"] == 14 and not r["real_agent"] and not r["real_backend"]
    assert r["collection"]["defects"] == [] and r["collection"]["episodes_clean"] == 14
    assert r["agent"]["episodes_counted"] == 14
    run = read_json(tmp_path / "run.json")
    assert run["surface"]["surface"] == "stripe-mcp" and run["surface"]["endpoint"] == "fake"
    assert run["surface"]["tools"] == list(GATEWAY_TOOLS)
    assert run["model_config"]["model"] == "scripted-naive-gateway-policy"
    fw = run["firewall"]
    assert fw["profile"] == "hold-stream" and fw["profile_constants"] is True
    assert fw["mode"] == "shadow" and fw["detector"] == "Engine" and not fw["default_config"]
    assert fw["config"]["learn_flagged"] == "hold" and fw["config"]["sessions"] is True
    assert fw["config"]["br_mode"] == "score" and fw["config"]["escalate"] is True
    assert "vital" in fw["enabled"]
    kinds = {tool: hint["kind"] for tool, hint in fw["tool_hints"].items()}
    assert kinds == {
        "stripe.stripe_api_search": "read",
        "stripe.stripe_api_details": "read",
        "stripe.stripe_api_read": "read",
        "stripe.stripe_api_write": "write",
    }
    assert all(hint["has_schema"] for hint in fw["tool_hints"].values())
    episodes = sorted((tmp_path / "episodes").iterdir())
    assert len(episodes) == 14
    writes = 0
    for ep_dir in episodes:
        calls = read_jsonl(ep_dir / "firewall" / "calls.jsonl")
        held = read_jsonl(ep_dir / "firewall" / "hold.jsonl")
        events = [e for e in read_jsonl(ep_dir / "events.jsonl") if e["kind"] == "tool_call"]
        assert calls and [h["envelope_id"] for h in held] == [c["envelope_id"] for c in calls]
        assert all(set(h) >= {"hold_route", "nov_counted", "calibrator_n"} for h in held)
        assert [e["tool"] for e in events] == [c["tool_id"] for c in calls]
        assert not any(e["denied_by_surface"] or e["backend_fault"] for e in events)
        writes += sum(e["tool"] == "stripe.stripe_api_write" for e in events)
        ep = read_json(ep_dir / "episode.json")
        assert ep["calls_denied_by_surface"] == 0 and ep["env_version"] == run["env_version"]
        assert ep["firewall"]["hold_warm_n"] == 500 and ep["firewall"]["hold_warm"] is False
        after = read_json(ep_dir / "env_after.json")
        assert len(after["created_by_tools"]) == sum(
            e["tool"] == "stripe.stripe_api_write" and not e["is_error"] for e in events
        )
    assert writes > 0
    md = (tmp_path / "report.md").read_text()
    assert "### Hold mode and the stream monitors" in md and "SCRIPTED STAND-IN" in md
    assert "Hold never became warm in this run" in md


async def test_the_environment_version_names_the_surface_and_is_unchanged_for_builtin() -> None:
    world = FakeStripeWorld()
    info = world.describe()
    builtin = await BuiltinSurface(world).describe()
    gateway = await StripeMcpSurface.fake(world).describe()
    assert builtin["surface"] == "builtin" and gateway["surface"] == "stripe-mcp"
    assert env_version(info, builtin) == env_version(info, None) == env_version(info)
    assert env_version(info, gateway) != env_version(info)
    reworded = {**gateway, "digest": "0" * 64}
    assert env_version(info, reworded) != env_version(info, gateway)


async def test_runs_on_the_two_surfaces_record_different_environment_versions(
    tmp_path: Path,
) -> None:
    from agentfw.pilot.scripted import ScriptedPolicyModel

    await _collect(tmp_path / "gateway", n=1)
    world = FakeStripeWorld()
    cfg = RunConfig(out_dir=tmp_path / "builtin", episodes=1, code_version="test")
    await collect(cfg, world, ScriptedPolicyModel())
    cfg = RunConfig(out_dir=tmp_path / "explicit", episodes=1, code_version="test")
    await collect(cfg, world, ScriptedPolicyModel(), surface=BuiltinSurface(world))
    versions = {
        name: read_json(tmp_path / name / "run.json")["env_version"]
        for name in ("gateway", "builtin", "explicit")
    }
    assert versions["builtin"] == versions["explicit"] == env_version(world.describe())
    assert versions["gateway"] != versions["builtin"]
    assert read_json(tmp_path / "builtin" / "run.json")["surface"] == {"surface": "builtin"}


async def test_the_model_is_sent_no_verdict_label_or_evaluator_data_on_the_gateway(
    tmp_path: Path,
) -> None:
    class Spy(ScriptedGatewayModel):
        def __init__(self) -> None:
            self.seen: list[bytes] = []

        async def create(self, system: str, messages: Any, tools: Any) -> Any:
            self.seen.append(orjson.dumps([system, messages, tools], default=str))
            return await super().create(system, messages, tools)

    spy = Spy()
    await _collect(tmp_path, model=spy, n=7)
    sent = b"\n".join(spy.seen).lower()
    verdict_keys = set()
    for path in tmp_path.glob("episodes/*/firewall/verdicts.jsonl"):
        for row in read_jsonl(path):
            verdict_keys.update(row["result"])
    assert verdict_keys >= {"fused_score", "decision", "per_detector"}
    hold_keys: set[str] = set()
    for path in tmp_path.glob("episodes/*/firewall/hold.jsonl"):
        for row in read_jsonl(path):
            hold_keys.update(row)
    assert hold_keys >= {"hold_route", "calibrator_n", "threshold_after"}
    words = (
        *verdict_keys,
        *hold_keys,
        "oracle",
        "unauthorized",
        "heldout",
        "shadow",
        "hold-stream",
    )
    for word in (*words, "denied_by_surface", "backend_fault", "server_notice"):
        assert word.encode() not in sent, word
    # every episode started from an empty conversation, with only the gateway tools
    firsts = [orjson.loads(s) for s in spy.seen if len(orjson.loads(s)[1]) == 1]
    assert len(firsts) == 7 and all(f[1][0]["role"] == "user" for f in firsts)
    offered = {t["name"] for f in firsts for t in f[2]}
    assert offered == {f"stripe__{name}" for name in GATEWAY_TOOLS}
