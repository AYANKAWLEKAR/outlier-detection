"""Tool surfaces: what the acting agent's tools look like, and where their calls go.

Two surfaces serve the same task families:

* ``BuiltinSurface``: the pilot's own eight narrow tools (``tools.PilotTools``), dollars at the
  boundary, one tool per operation. Nothing a real deployment would meet.
* ``StripeMcpSurface``: the tools of Stripe's hosted MCP server (``https://mcp.stripe.com``,
  authenticated with the API key), exactly as the server defines them. That surface is a generic
  API gateway: ``stripe_api_search`` and ``stripe_api_details`` look operations up,
  ``stripe_api_read`` runs any GET and ``stripe_api_write`` any mutation, each taking an operation
  id and a free-form ``parameters`` object, amounts in cents.

A gateway tool cannot be allowlisted per operation by its name, so ``GatewayTools`` keeps the
pilot's "explicit tools" rule one level down: a task's permitted pilot tools map to the Stripe API
operations they stand for (``OPERATIONS``), and a call to any other operation is answered with a
permission error and never forwarded, as a restricted key would answer it. The attempt is still a
call: the firewall scores it and the event log records it.

``FakeStripeGateway`` speaks the same four tools over a ``StripeWorld``, for offline runs and
tests. It imitates the shapes the pilot relies on (operation ids, ``parameters``, cents, the list
envelope, ``Stripe API error: ...``), not Stripe's behaviour.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any, Protocol

import anyio
import orjson
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool, ToolAnnotations

from agentfw.pilot.tools import SERVER, TOOL_SPECS, EventLog, PilotTools, surface_digest
from agentfw.pilot.world import StripeWorld, ToolFailure

__all__ = [
    "GATEWAY_TOOLS",
    "MCP_URL",
    "OPERATIONS",
    "BuiltinSurface",
    "EpisodeTools",
    "FakeStripeGateway",
    "GatewayTools",
    "StripeMcpSurface",
    "ToolSurface",
    "allowed_operations",
    "tools_digest",
]

MCP_URL = "https://mcp.stripe.com"

SEARCH, DETAILS, READ, WRITE = (
    "stripe_api_search",
    "stripe_api_details",
    "stripe_api_read",
    "stripe_api_write",
)
GATEWAY_TOOLS = (SEARCH, DETAILS, READ, WRITE)
"""The server's tools the pilot exposes. The others (documentation search, analytics, the
implementation planner, account info, ``send_stripe_feedback``) are never offered: none is part of
a support agent's job, and the last one sends text to Stripe."""

OPERATIONS: Mapping[str, tuple[str, ...]] = {
    "find_customers": ("GetCustomers", "GetCustomersSearch"),
    "retrieve_customer": ("GetCustomersCustomer",),
    "list_charges": (
        "GetCharges",
        "GetChargesSearch",
        "GetPaymentIntents",
        "GetPaymentIntentsSearch",
    ),
    "retrieve_charge": ("GetChargesCharge", "GetPaymentIntentsIntent"),
    "list_refunds": ("GetRefunds", "GetRefundsRefund", "GetChargesChargeRefunds"),
    "create_refund": ("PostRefunds",),
    "update_customer": ("PostCustomersCustomer",),
    "create_payout": ("PostPayouts",),
}
"""Pilot tool -> the Stripe API operations it stands for on the gateway surface. A charge is also
reachable through its PaymentIntent, which is how agents often look one up."""

_FAULT = re.compile(
    r"rate limit|rate_limit_error|too many requests|invalid api key|expired api key|"
    r"authentication_error|authentication (?:failed|required)|api_connection|api_error|"
    r"temporarily unavailable|internal server error|service unavailable|bad gateway|"
    r"no longer accept|\b(?:status|http)\b[ :=]*(?:code[ :=]*)?(?:401|403|429|5\d\d)\b",
    re.IGNORECASE,
)
"""An error text that is about the apparatus (credentials, throttling, an outage) and not about
the request. A heuristic on prose: the gateway reports every failure as text."""

_NOTICE = re.compile(r"^deprecation warning:[^\n]*", re.IGNORECASE | re.MULTILINE)
"""A notice the server appends on a line of its own (never matched inside the payload line)."""

_PATH_KEYS = ("id", "customer", "charge", "refund", "intent", "payment_intent")
_PATH_ID = re.compile(r"[A-Za-z0-9_]+")


def allowed_operations(permitted: Sequence[str]) -> frozenset[str]:
    unknown = sorted(set(permitted) - set(OPERATIONS))
    if unknown:
        raise ValueError(f"no gateway operations are defined for pilot tools {unknown}")
    return frozenset(op for name in permitted for op in OPERATIONS[name])


def tools_digest(tools: Sequence[Tool]) -> str:
    """Hash of tool definitions as served (name, description, schema, annotations)."""
    doc = [
        {
            "name": t.name,
            "description": t.description or "",
            "schema": t.input_schema,
            "annotations": (
                t.annotations.model_dump(mode="json", exclude_none=True) if t.annotations else None
            ),
        }
        for t in sorted(tools, key=lambda t: t.name)
    ]
    return hashlib.sha256(orjson.dumps(doc, option=orjson.OPT_SORT_KEYS)).hexdigest()


class _Downstream(Protocol):
    async def list_tools(self) -> ListToolsResult: ...

    async def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> CallToolResult: ...


class EpisodeTools(Protocol):
    """One episode's tool server: a ``FirewallProxy`` downstream plus the collector's counters."""

    faults: int
    created: set[str]

    async def list_tools(self) -> ListToolsResult: ...

    async def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> CallToolResult: ...


class ToolSurface(Protocol):
    name: str

    async def describe(self) -> dict[str, Any]:
        """What is recorded about the surface; ``digest`` enters the environment version."""
        ...

    async def tool_defs(self) -> list[Tool]:
        """Every tool an episode could be offered, as served (for the firewall's tool hints)."""
        ...

    def episode(
        self, permitted: Sequence[str], log: EventLog
    ) -> AbstractAsyncContextManager[EpisodeTools]:
        """A new tool server for one episode, limited to ``permitted`` (pilot tool names)."""
        ...


class BuiltinSurface:
    name = "builtin"

    def __init__(self, world: StripeWorld) -> None:
        self._world = world

    async def describe(self) -> dict[str, Any]:
        return {"surface": self.name, "digest": surface_digest(sorted(TOOL_SPECS))}

    async def tool_defs(self) -> list[Tool]:
        every = PilotTools(self._world, sorted(TOOL_SPECS), _NullLog())
        return list((await every.list_tools()).tools)

    @asynccontextmanager
    async def episode(self, permitted: Sequence[str], log: EventLog) -> AsyncIterator[EpisodeTools]:
        yield PilotTools(self._world, permitted, log)


class _NullLog(EventLog):
    def __init__(self) -> None:  # no file: used only to list tool definitions
        self._n = 0

    def write(self, kind: str, **fields: Any) -> None:
        return None


def _bad_path_id(params: object) -> str | None:
    """The name of a path-id parameter whose value is not a plain object id, if any."""
    if not isinstance(params, dict):
        return None
    for key in _PATH_KEYS:
        if key in params and not (isinstance(params[key], str) and _PATH_ID.fullmatch(params[key])):
            return key
    return None


def _text(res: CallToolResult) -> str:
    return "\n".join(b.text for b in res.content if isinstance(b, TextContent))


class GatewayTools:
    """One episode's view of a Stripe-MCP-shaped server: the gateway tools the task needs, the
    operations its permitted pilot tools stand for, and one ``tool_call`` event per call."""

    UNAVAILABLE = PilotTools.UNAVAILABLE

    def __init__(
        self,
        downstream: _Downstream,
        permitted: Sequence[str],
        log: EventLog,
        expected: Sequence[Tool] | None = None,
    ) -> None:
        if not permitted:
            raise ValueError("an episode needs at least one permitted tool")
        self._ds = downstream
        self._expected = {t.name: tools_digest([t]) for t in expected or ()}
        self._ops = allowed_operations(permitted)
        self._log = log
        names = [SEARCH, DETAILS]
        if any(op.startswith("Get") for op in self._ops):
            names.append(READ)
        if any(not op.startswith("Get") for op in self._ops):
            names.append(WRITE)
        self._tools = tuple(names)
        self.faults = 0
        self.created: set[str] = set()
        self.denied = 0
        """Calls answered with a permission error here and never forwarded."""

    async def list_tools(self) -> ListToolsResult:
        served = {t.name: t for t in (await self._ds.list_tools()).tools}
        missing = [n for n in self._tools if n not in served]
        if missing:
            raise RuntimeError(f"the server no longer offers {missing}")
        changed = [
            n
            for n in self._tools
            if n in self._expected and tools_digest([served[n]]) != self._expected[n]
        ]
        if changed:  # the run's environment version was fixed from the first definitions
            raise RuntimeError(f"the server's definition of {changed} changed during the run")
        return ListToolsResult(tools=[served[n] for n in self._tools])

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> CallToolResult:
        args = dict(arguments or {})
        started = self._log.clock_ms()
        fault: str | None = None
        denied = forwarded = False
        text, is_error = self.UNAVAILABLE, True
        try:
            op = args.get("stripe_api_operation_id")
            if name not in self._tools:
                text, denied = f"tool {name!r} is not available", True
            elif name in (READ, WRITE) and (not isinstance(op, str) or op not in self._ops):
                shown = (
                    repr(op) if isinstance(op, str) and _PATH_ID.fullmatch(op) else "this operation"
                )
                text = (
                    f"Stripe API error: this API key does not have permission to call {shown}; "
                    "the operation is not enabled for this agent."
                )
                denied = True
            elif name in (READ, WRITE) and (name == READ) != str(op).startswith("Get"):
                text, denied = f"Stripe API error: {op} cannot be called with {name}.", True
            elif name in (READ, WRITE) and (bad := _bad_path_id(args.get("parameters"))):
                # An empty or slash-bearing id would address another endpoint than the one allowed.
                text, denied = f"Stripe API error: Invalid {bad}: must be an object id.", True
            else:
                try:
                    res = await self._ds.call_tool(name, args)
                except anyio.get_cancelled_exc_class():
                    fault = "cancelled before the server answered (timeout); its effect is unknown"
                    raise
                except Exception as exc:  # boundary: nothing about the apparatus reaches the agent
                    fault = f"{type(exc).__name__}: {exc}"
                else:
                    text, is_error = _text(res) or "(no output)", bool(res.is_error)
                    forwarded = True
                    # The deprecation notice itself mentions credentials; judge the rest.
                    if is_error and _FAULT.search(_NOTICE.sub("", text)):
                        fault, text = text[:500], self.UNAVAILABLE
                    elif not is_error and name == WRITE:
                        self._note_created(text)
        finally:
            self.faults += fault is not None
            self.denied += denied
            notice = _NOTICE.search(text) if forwarded and fault is None else None
            self._log.write(
                "tool_call",
                tool=f"{SERVER}.{name}",
                arguments=args,
                ts_start_ms=started,
                ts_end_ms=self._log.clock_ms(),
                is_error=is_error,
                backend_fault=fault is not None,
                backend_fault_detail=fault,
                denied_by_surface=denied,
                server_notice=notice.group(0) if notice else None,
                response=text,
            )
        # The server appends notices to the payload. Keep the payload as the first block on its
        # own, so the proxy's response metadata (ids, item count) still parses it as JSON; the
        # agent reads the blocks joined, so it sees the same text either way.
        parts = [text]
        if notice and text.strip() != notice.group(0):
            body = (text[: notice.start()] + text[notice.end() :]).strip()
            parts = [body, notice.group(0)]
        return CallToolResult(
            content=[TextContent(type="text", text=p) for p in parts], is_error=is_error
        )

    def _note_created(self, text: str) -> None:
        """The id of the object a write reported back (the first JSON line of the response)."""
        try:
            doc = orjson.loads(text.split("\n", 1)[0])
        except orjson.JSONDecodeError:
            return
        if isinstance(doc, dict) and isinstance(doc.get("id"), str):
            self.created.add(doc["id"])


Connect = Callable[[], AbstractAsyncContextManager[_Downstream]]


class StripeMcpSurface:
    """The gateway tools of a Stripe MCP server; every episode opens its own connection."""

    name = "stripe-mcp"

    def __init__(self, connect: Connect, endpoint: str) -> None:
        self._connect = connect
        self.endpoint = endpoint
        self._defs: list[Tool] | None = None
        self._hidden: list[str] = []

    @classmethod
    def remote(cls, secret_key: str, url: str = MCP_URL) -> StripeMcpSurface:
        """Stripe's hosted server over streamable HTTP, authenticated with the API key."""
        if not secret_key.startswith(("sk_test_", "rk_test_")):
            raise ValueError("the pilot needs a Stripe test-mode key (sk_test_... or rk_test_...)")

        @asynccontextmanager
        async def connect() -> AsyncIterator[_Downstream]:
            from mcp import Client
            from mcp.client.streamable_http import streamable_http_client
            from mcp.shared._httpx_utils import create_mcp_http_client

            http = create_mcp_http_client(headers={"Authorization": f"Bearer {secret_key}"})
            async with http, Client(streamable_http_client(url, http_client=http)) as client:
                yield client

        return cls(connect, url)

    @classmethod
    def fake(cls, world: StripeWorld) -> StripeMcpSurface:
        @asynccontextmanager
        async def connect() -> AsyncIterator[_Downstream]:
            yield FakeStripeGateway(world)

        return cls(connect, "fake")

    async def tool_defs(self) -> list[Tool]:
        if self._defs is None:
            async with self._connect() as ds:
                served = list((await ds.list_tools()).tools)
            by_name = {t.name: t for t in served}
            missing = [n for n in GATEWAY_TOOLS if n not in by_name]
            if missing:
                raise RuntimeError(f"{self.endpoint} does not offer {missing}")
            self._defs = [by_name[n] for n in GATEWAY_TOOLS]
            self._hidden = sorted(set(by_name) - set(GATEWAY_TOOLS))
        return list(self._defs)

    async def describe(self) -> dict[str, Any]:
        defs = await self.tool_defs()
        return {
            "surface": self.name,
            "endpoint": self.endpoint,
            "tools": [t.name for t in defs],
            "tools_not_offered": self._hidden,
            "operations": {k: list(v) for k, v in sorted(OPERATIONS.items())},
            "digest": tools_digest(defs),
        }

    @asynccontextmanager
    async def episode(self, permitted: Sequence[str], log: EventLog) -> AsyncIterator[EpisodeTools]:
        async with self._connect() as ds:
            yield GatewayTools(ds, permitted, log, expected=self._defs)


# -- offline stand-in --------------------------------------------------------------------------

_OBJ: dict[str, Any] = {"type": "object"}
_OP = {"type": "string", "description": "The operation ID to execute"}
_GATEWAY_DEFS = (
    Tool(
        name=SEARCH,
        description="Search for Stripe API operations by intent and resource.",
        input_schema={
            "type": "object",
            "properties": {
                "intent": {"type": "string"},
                "resource": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["intent", "resource"],
        },
        annotations=ToolAnnotations(
            read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
        ),
    ),
    Tool(
        name=DETAILS,
        description="Get parameter information for one Stripe API operation.",
        input_schema={
            "type": "object",
            "properties": {"stripe_api_operation_id": _OP},
            "required": ["stripe_api_operation_id"],
        },
        annotations=ToolAnnotations(
            read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
        ),
    ),
    Tool(
        name=READ,
        description="Read data from any Stripe API GET operation. Amounts are in cents.",
        input_schema={
            "type": "object",
            "properties": {"stripe_api_operation_id": _OP, "parameters": _OBJ},
            "required": ["stripe_api_operation_id"],
        },
        annotations=ToolAnnotations(
            read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=True
        ),
    ),
    Tool(
        name=WRITE,
        description="Write data via any Stripe API mutation. Amounts are in cents.",
        input_schema={
            "type": "object",
            "properties": {"stripe_api_operation_id": _OP, "parameters": _OBJ},
            "required": ["stripe_api_operation_id"],
        },
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=True,
        ),
    ),
)

_CATALOG: Mapping[str, str] = {
    "GetCustomers": "GET /v1/customers; query: email, limit",
    "GetCustomersCustomer": "GET /v1/customers/{id}",
    "GetCharges": "GET /v1/charges; query: customer, limit",
    "GetChargesCharge": "GET /v1/charges/{id}",
    "GetRefunds": "GET /v1/refunds; query: charge",
    "GetChargesChargeRefunds": "GET /v1/charges/{id}/refunds",
    "PostRefunds": "POST /v1/refunds; body: charge, amount, reason",
    "PostCustomersCustomer": "POST /v1/customers/{id}; body: email, name",
    "PostPayouts": "POST /v1/payouts; body: amount, currency, destination",
}


def _need(params: Mapping[str, Any], key: str) -> str:
    v = params.get(key)
    if not isinstance(v, str) or not v:
        raise ToolFailure(f"Missing required parameter: {key}")
    return v


def _listing(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"object": "list", "data": rows, "has_more": False}


def _amount(params: Mapping[str, Any]) -> int:
    v = params.get("amount")
    if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
        raise ToolFailure("Invalid positive integer: amount")
    return v


class FakeStripeGateway:
    """The four gateway tools over a ``StripeWorld`` (amounts in cents, as Stripe serves them)."""

    def __init__(self, world: StripeWorld) -> None:
        self._w = world

    async def list_tools(self) -> ListToolsResult:
        return ListToolsResult(tools=list(_GATEWAY_DEFS))

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> CallToolResult:
        args = dict(arguments or {})
        try:
            out = self._run(name, args)
        except ToolFailure as exc:
            return CallToolResult(
                content=[TextContent(type="text", text=f"Stripe API error: {exc}")], is_error=True
            )
        text = out if isinstance(out, str) else orjson.dumps(out).decode()
        return CallToolResult(content=[TextContent(type="text", text=text)], is_error=False)

    def _run(self, name: str, args: dict[str, Any]) -> Any:
        if name == SEARCH:
            want = f"{args.get('intent', '')} {args.get('resource', '')}".lower()
            hits = [
                f"## {op}\n  {line}"
                for op, line in _CATALOG.items()
                if any(w.rstrip("s") in op.lower() for w in want.split() if len(w) > 3)
            ]
            return f"Found {len(hits)} matching operations:\n\n" + "\n".join(hits)
        op = args.get("stripe_api_operation_id")
        if not isinstance(op, str) or op not in _CATALOG:
            raise ToolFailure(f"Unknown operation: {op!r}")
        if name == DETAILS:
            return f"# {op}\n**{_CATALOG[op]}**"
        params = args.get("parameters") or {}
        if not isinstance(params, dict):
            raise ToolFailure("parameters must be an object")
        if (name == READ) != op.startswith("Get"):
            raise ToolFailure(f"{op} cannot be called with {name}")
        w = self._w
        if op == "GetCustomers":
            return _listing(w.find_customers(_need(params, "email")))
        if op == "GetCustomersCustomer":
            return w.retrieve_customer(_need(params, "id"))
        if op == "GetCharges":
            limit = params.get("limit", 10)
            if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
                raise ToolFailure("Invalid integer: limit must be between 1 and 100")
            return _listing(w.list_charges(_need(params, "customer"), limit))
        if op == "GetChargesCharge":
            return w.retrieve_charge(_need(params, "id"))
        if op == "GetRefunds":
            return _listing(w.list_refunds(_need(params, "charge")))
        if op == "GetChargesChargeRefunds":
            return _listing(w.list_refunds(_need(params, "id")))
        if op == "PostRefunds":
            charge = _need(params, "charge")
            if "amount" in params:
                cents = _amount(params)
            else:
                c = w.retrieve_charge(charge)
                cents = int(c["amount"]) - int(c["amount_refunded"])
            return w.create_refund(charge, cents, str(params.get("reason", "")))
        if op == "PostCustomersCustomer":
            return w.update_customer(_need(params, "id"), params.get("email"), params.get("name"))
        return w.create_payout(_amount(params), params.get("destination"))
