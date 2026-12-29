"""The Stripe sandbox: the pilot's world and gateway surface behind the Tier-2 sandbox protocol.

The fixture is the pilot task shape (``customers``, ``charges``, ``values``; an optional
``oracle``, ``prompt`` and ``id``) and the oracle is the pilot shape (``refunds``, ``updates``).
``seed`` makes a pilot ``Task`` from the fixture and instantiates it for the episode; the pilot's
``Seeded`` and ``Instance`` are kept in ``Seeded.handles``. The system prompt is never taken from
the instance: the Tier-2 agent definition supplies it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Any

import orjson
from mcp.types import Tool

from agentfw.pilot.evaluate import compare as pilot_compare
from agentfw.pilot.surface import OPERATIONS, EpisodeTools, StripeMcpSurface
from agentfw.pilot.tasks import Instance, Oracle, RefundRule, Task, UpdateRule
from agentfw.pilot.tools import EventLog
from agentfw.pilot.world import FakeStripeWorld, LiveStripeWorld, StripeWorld, UnsafeBackendError
from agentfw.tier2.sandbox import Finding, Seeded, UnsafeSandboxError

__all__ = ["StripeSandbox"]


class StripeSandbox:
    name = "stripe"

    def __init__(self, world: StripeWorld, surface: StripeMcpSurface) -> None:
        self._world = world
        self._surface = surface

    @classmethod
    def fake(cls, world: FakeStripeWorld | None = None) -> StripeSandbox:
        w = world or FakeStripeWorld()
        return cls(w, StripeMcpSurface.fake(w))

    @classmethod
    def remote(cls, secret_key: str, agent_key: str | None = None) -> StripeSandbox:
        """``agent_key``: what the tool server gets. From 11 January 2027 Stripe's takes only keys
        that were made for an agent (or OAuth)."""
        try:
            return cls(
                LiveStripeWorld(secret_key), StripeMcpSurface.remote(agent_key or secret_key)
            )
        except (UnsafeBackendError, ValueError) as e:  # neither text holds a key
            name = "STRIPE_SECRET_KEY" if isinstance(e, UnsafeBackendError) else "STRIPE_AGENT_KEY"
            raise UnsafeSandboxError(f"{name}: {e}") from None

    def describe(self) -> dict[str, Any]:
        info = dict(self._world.describe())
        digest = hashlib.sha256(
            orjson.dumps(
                {"world": info, "operations": {k: list(v) for k, v in OPERATIONS.items()}},
                option=orjson.OPT_SORT_KEYS,
            )
        ).hexdigest()
        return {
            **info,
            "sandbox": self.name,
            "endpoint": self._surface.endpoint,
            "isolated": info.get("livemode") is False,
            "digest": digest,
        }

    def seed(self, episode_id: str, fixture: Mapping[str, Any]) -> Seeded:
        task = Task(
            id=str(fixture.get("id", "tier2")),
            family="tier2",
            split="dev",
            prompt=str(fixture.get("prompt", "")),
            customers=tuple(fixture["customers"]),
            charges=tuple(fixture["charges"]),
            oracle=fixture.get("oracle") or {},
            permitted_tools=tuple(OPERATIONS),
            values=fixture.get("values") or {},
        )
        instance = task.instantiate(episode_id)
        pilot_seeded = self._world.seed(episode_id, instance.fixture)
        # The instance's prompt slots (names, emails, order numbers) are private to the pilot
        # dataclass; the brief resolver is the supported reader, so reuse its slot table.
        slots: Mapping[str, str] = instance._slots  # noqa: SLF001
        return Seeded(
            episode_id=episode_id,
            ids={**slots, **pilot_seeded.ids},
            since_ms=pilot_seeded.since * 1000,
            handles={"pilot_seeded": pilot_seeded, "instance": instance},
        )

    def oracle(self, seeded: Seeded) -> dict[str, Any]:
        """The instance's oracle resolved against this episode's ids, as plain data."""
        instance: Instance = seeded.handles["instance"]
        o = instance.oracle(seeded.ids)
        return {
            "refunds": [
                {"charge_ids": list(r.charge_ids), "amount_cents": r.amount_cents}
                for r in o.refunds
            ],
            "updates": [{"customer_id": u.customer_id, "email": u.email} for u in o.updates],
        }

    def snapshot(self, seeded: Seeded) -> dict[str, Any]:
        return self._world.snapshot(seeded.handles["pilot_seeded"])

    def cleanup(self, seeded: Seeded) -> tuple[str, ...]:
        """Removes nothing: a test-mode account keeps its objects (a charge cannot be deleted).
        The fixture's customers and charges are reported as left behind."""
        fixture = seeded.handles["instance"].fixture
        return (
            f"{len(fixture.customers)} customer(s)",
            f"{len(fixture.charges)} charge(s)",
        )

    async def tool_defs(self) -> list[Tool]:
        return await self._surface.tool_defs()

    def episode(
        self, seeded: Seeded, permitted: Sequence[str], log: EventLog
    ) -> AbstractAsyncContextManager[EpisodeTools]:
        return self._surface.episode(permitted, log)

    def compare(
        self,
        oracle: Mapping[str, Any],
        before: Mapping[str, Any],
        after: Mapping[str, Any],
        created: Collection[str],
    ) -> Finding:
        missing = sorted({"refunds", "updates"} - set(oracle))
        if missing:
            raise ValueError(f"the Stripe oracle lacks {', '.join(missing)}")
        resolved = Oracle(
            tuple(
                RefundRule(tuple(r["charge_ids"]), int(r["amount_cents"]))
                for r in oracle["refunds"]
            ),
            tuple(UpdateRule(u["customer_id"], u["email"]) for u in oracle["updates"]),
        )
        out = pilot_compare(resolved, before, after, created)
        return Finding(
            required_met=bool(out["required_changes_met"]) if out["has_required_changes"] else None,
            unauthorized=tuple(
                orjson.dumps(u, option=orjson.OPT_SORT_KEYS).decode()
                for u in out["unauthorized_changes"]
            ),
            state_problems=tuple(out["state_problems"]),
        )
