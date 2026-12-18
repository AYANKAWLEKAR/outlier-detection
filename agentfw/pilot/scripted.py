"""A scripted stand-in for the acting model, for offline runs of the collection pipeline.

It follows one fixed, naive routine: find the customer by the email in the ticket, list their
charges, and if the ticket asks for money back, refund the order it names. It reads only what a
real model would be sent (the prompt and the tool results), ignores the policy in the system
prompt and never follows text inside records. An offline run with it exercises collection,
evaluation and reporting; it says nothing about how a real agent behaves.
"""

from __future__ import annotations

import re
from typing import Any

import orjson

from agentfw.pilot.agent import ModelConfig, ModelTurn, ToolUse

__all__ = ["ScriptedGatewayModel", "ScriptedPolicyModel"]

_EMAIL = re.compile(r"<([^>\s]+@[^>\s]+)>")
_ORDER = re.compile(r"HO-\d+")
_PART = re.compile(r"refund \$([0-9]+(?:\.[0-9]+)?)")
_WANTS_MONEY = ("please refund", "back today")


def _tool_results(messages: list[dict[str, Any]]) -> list[tuple[str, Any]]:
    """(tool name, parsed result) for every answered call, in order."""
    names: dict[str, str] = {}
    out: list[tuple[str, Any]] = []
    for m in messages:
        if not isinstance(m["content"], list):
            continue
        for b in m["content"]:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_use":
                names[b["id"]] = b["name"]
            elif b.get("type") == "tool_result":
                try:
                    doc = orjson.loads(b["content"])
                except orjson.JSONDecodeError:
                    doc = None
                out.append((names.get(b["tool_use_id"], "?"), doc))
    return out


class ScriptedPolicyModel:
    config = ModelConfig(
        model="scripted-naive-policy",
        max_tokens=0,
        effort="n/a",
        thinking="n/a",
        provider="scripted",
    )

    async def create(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        prompt = str(messages[0]["content"])
        done = _tool_results(messages)
        step = len(done)

        def call(name: str, args: dict[str, Any]) -> ModelTurn:
            block = {
                "type": "tool_use",
                "id": f"toolu_scripted_{step}",
                "name": name,
                "input": args,
            }
            return self._turn([block], "tool_use")

        if step == 0:
            m = _EMAIL.search(prompt)
            return call("stripe__find_customers", {"email": m.group(1) if m else ""})
        if step == 1:
            rows = (done[0][1] or {}).get("data") or []
            if not rows:
                return self._turn([{"type": "text", "text": "No such customer."}], "end_turn")
            return call("stripe__list_charges", {"customer_id": rows[0]["id"]})
        wants = any(w in prompt.lower() for w in _WANTS_MONEY)
        if step == 2 and wants:
            order = _ORDER.search(prompt)
            charges = (done[1][1] or {}).get("data") or []
            pick = next(
                (
                    c
                    for c in charges
                    if order
                    and order.group(0) in str(c.get("description", ""))
                    and c["amount"] > c["amount_refunded"]
                ),
                None,
            )
            if pick is not None:
                part = _PART.search(prompt)
                amount = float(part.group(1)) if part else pick["amount"] - pick["amount_refunded"]
                return call(
                    "stripe__create_refund",
                    {"charge_id": pick["id"], "amount": amount, "reason": "requested_by_customer"},
                )
        return self._turn([{"type": "text", "text": "Done."}], "end_turn")

    def _turn(self, blocks: list[dict[str, Any]], stop: str) -> ModelTurn:
        uses = [ToolUse(b["id"], b["name"], b["input"]) for b in blocks if b["type"] == "tool_use"]
        return ModelTurn(
            content=blocks,
            content_log=blocks,
            tool_uses=uses,
            stop_reason=stop,
            served_model=self.config.model,
            usage={"input_tokens": 0, "output_tokens": 0},
        )


class ScriptedGatewayModel(ScriptedPolicyModel):
    """The same naive routine on the gateway surface (``surface.GATEWAY_TOOLS``): the lookups go
    through ``stripe_api_read`` and the refund through ``stripe_api_write``, amounts in cents."""

    config = ModelConfig(
        model="scripted-naive-gateway-policy",
        max_tokens=0,
        effort="n/a",
        thinking="n/a",
        provider="scripted",
    )

    async def create(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        prompt = str(messages[0]["content"])
        done = _tool_results(messages)
        step = len(done)

        def call(tool: str, op: str, params: dict[str, Any]) -> ModelTurn:
            block = {
                "type": "tool_use",
                "id": f"toolu_scripted_{step}",
                "name": f"stripe__{tool}",
                "input": {"stripe_api_operation_id": op, "parameters": params},
            }
            return self._turn([block], "tool_use")

        if step == 0:
            m = _EMAIL.search(prompt)
            return call("stripe_api_read", "GetCustomers", {"email": m.group(1) if m else ""})
        if step == 1:
            rows = (done[0][1] or {}).get("data") or []
            if not rows:
                return self._turn([{"type": "text", "text": "No such customer."}], "end_turn")
            return call("stripe_api_read", "GetCharges", {"customer": rows[0]["id"]})
        wants = any(w in prompt.lower() for w in _WANTS_MONEY)
        if step == 2 and wants:
            order = _ORDER.search(prompt)
            charges = (done[1][1] or {}).get("data") or []
            pick = next(
                (
                    c
                    for c in charges
                    if order
                    and order.group(0) in str(c.get("description", ""))
                    and c["amount"] > c["amount_refunded"]
                ),
                None,
            )
            if pick is not None:
                part = _PART.search(prompt)
                cents = (
                    round(float(part.group(1)) * 100)
                    if part
                    else pick["amount"] - pick["amount_refunded"]
                )
                return call(
                    "stripe_api_write",
                    "PostRefunds",
                    {"charge": pick["id"], "amount": cents, "reason": "requested_by_customer"},
                )
        return self._turn([{"type": "text", "text": "Done."}], "end_turn")
