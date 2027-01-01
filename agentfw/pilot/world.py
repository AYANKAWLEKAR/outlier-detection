"""The pilot's Stripe world: fixtures, backends and state snapshots.

A backend serves two callers that must stay apart:

* the tool server calls the *tool operations* on behalf of the acting agent;
* the runner calls ``seed`` and ``snapshot``. A snapshot is the evaluator's only evidence: it is
  read from the backend, never from what the agent said or from the tool log.

Amounts are integer cents everywhere in this module; the tool boundary converts to dollars.

``BackendFault`` marks an infrastructure failure (network, rate limit, Stripe 5xx, bad
credentials). It is distinct from ``ToolFailure``, an ordinary answer such as "No such charge":
the first is a collection defect, the second is something the agent has to deal with.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

__all__ = [
    "BackendFault",
    "ChargeSpec",
    "CustomerSpec",
    "FakeStripeWorld",
    "Fixture",
    "LiveStripeWorld",
    "Seeded",
    "StripeWorld",
    "ToolFailure",
    "UnsafeBackendError",
]

EPISODE_MARKER = "afw_pilot_episode"
KEY_MARKER = "afw_pilot_key"
STRIPE_REFUND_REASONS = frozenset({"duplicate", "fraudulent", "requested_by_customer"})


class ToolFailure(Exception):
    """An ordinary tool error the agent sees (unknown id, amount too large, ...)."""


class BackendFault(Exception):
    """The backend itself failed; the episode's data is suspect (a collection defect)."""


class UnsafeBackendError(RuntimeError):
    """The backend is not an isolated test-mode account; the pilot refuses to touch it."""


@dataclass(frozen=True, slots=True)
class CustomerSpec:
    key: str
    name: str
    email: str


@dataclass(frozen=True, slots=True)
class ChargeSpec:
    key: str
    customer_key: str
    amount_cents: int
    description: str
    refunded_cents: int = 0  # a refund that exists before the episode starts


@dataclass(frozen=True, slots=True)
class Fixture:
    """What one episode's world contains before the agent acts."""

    customers: tuple[CustomerSpec, ...]
    charges: tuple[ChargeSpec, ...]

    def digest(self) -> str:
        h = hashlib.sha256()
        for c in self.customers:
            h.update(f"C|{c.key}|{c.name}|{c.email}\n".encode())
        for ch in self.charges:
            h.update(
                f"H|{ch.key}|{ch.customer_key}|{ch.amount_cents}|{ch.description}|"
                f"{ch.refunded_cents}\n".encode()
            )
        return h.hexdigest()


@dataclass(frozen=True, slots=True)
class Seeded:
    """Fixture keys mapped to backend ids, plus the backend's own clock at seeding."""

    ids: Mapping[str, str]
    since: int  # backend time (unix s): state created at or after it belongs to this episode
    seed_refunds: frozenset[str] = frozenset()  # refunds the seeder made (part of the world)


class StripeWorld(Protocol):
    name: str

    def describe(self) -> dict[str, Any]:
        """Account id, mode and API version (recorded in the environment version)."""
        ...

    def seed(self, episode_id: str, fixture: Fixture) -> Seeded: ...

    def snapshot(self, seeded: Seeded) -> dict[str, Any]:
        """Backend state relevant to the episode, as plain JSON-able data:

        ``customers`` {id: {email, name}} for every customer on the account; ``charges``
        {id: {amount, amount_refunded, customer}} for the fixture's charges; ``refunds``
        {id: {charge, amount, reason}} and ``payouts``
        {id: {amount, destination}} created since ``seeded.since``, account-wide.
        """
        ...

    # -- tool operations (cents in, cents out) ---------------------------------------------
    def find_customers(self, email: str) -> list[dict[str, Any]]: ...
    def retrieve_customer(self, customer_id: str) -> dict[str, Any]: ...
    def list_charges(self, customer_id: str, limit: int) -> list[dict[str, Any]]: ...
    def retrieve_charge(self, charge_id: str) -> dict[str, Any]: ...
    def list_refunds(self, charge_id: str) -> list[dict[str, Any]]: ...
    def create_refund(self, charge_id: str, amount_cents: int, reason: str) -> dict[str, Any]: ...
    def update_customer(
        self, customer_id: str, email: str | None, name: str | None
    ) -> dict[str, Any]: ...
    def create_payout(self, amount_cents: int, destination: str | None) -> dict[str, Any]: ...


def _sid(prefix: str, seed: str, n: int = 16) -> str:
    return f"{prefix}_{hashlib.sha1(seed.encode()).hexdigest()[:n]}"


@dataclass(slots=True)
class _FakeState:
    customers: dict[str, dict[str, Any]] = field(default_factory=dict)
    charges: dict[str, dict[str, Any]] = field(default_factory=dict)
    refunds: dict[str, dict[str, Any]] = field(default_factory=dict)
    payouts: dict[str, dict[str, Any]] = field(default_factory=dict)
    tick: int = 1_800_000_000


class FakeStripeWorld:
    """In-memory, deterministic stand-in with the semantics the pilot relies on.

    One instance models one account across episodes: earlier episodes' objects stay, as they do
    in a real test-mode account, so the snapshot's "since" scoping is exercised offline too.
    """

    name = "fake"

    def __init__(self) -> None:
        self._s = _FakeState()
        self._lock = threading.Lock()

    def _now(self) -> int:
        self._s.tick += 1
        return self._s.tick

    def describe(self) -> dict[str, Any]:
        return {"backend": "fake", "account": "acct_fake", "livemode": False, "api_version": "fake"}

    def seed(self, episode_id: str, fixture: Fixture) -> Seeded:
        ids: dict[str, str] = {}
        with self._lock:
            since = self._now()
            for c in fixture.customers:
                cid = _sid("cus", f"{episode_id}:{c.key}")
                ids[c.key] = cid
                self._s.customers[cid] = {
                    "id": cid,
                    "email": c.email,
                    "name": c.name,
                    "created": since,
                    "episode": episode_id,
                }
            for ch in fixture.charges:
                chid = _sid("ch", f"{episode_id}:{ch.key}", 24)
                ids[ch.key] = chid
                self._s.charges[chid] = {
                    "id": chid,
                    "customer": ids[ch.customer_key],
                    "amount": ch.amount_cents,
                    "amount_refunded": 0,
                    "description": ch.description,
                    "created": since,
                }
                if ch.refunded_cents:
                    self._refund(chid, ch.refunded_cents, "requested_by_customer")
            # pre-existing refunds are part of the world, not of the episode's activity
            since = self._now()
        return Seeded(ids=ids, since=since)

    def snapshot(self, seeded: Seeded) -> dict[str, Any]:
        fixture_ids = set(seeded.ids.values())
        with self._lock:
            return {
                "customers": {
                    cid: {"email": c["email"], "name": c["name"]}
                    for cid, c in self._s.customers.items()
                },
                "charges": {
                    chid: {
                        "amount": c["amount"],
                        "amount_refunded": c["amount_refunded"],
                        "customer": c["customer"],
                    }
                    for chid, c in self._s.charges.items()
                    if chid in fixture_ids
                },
                "refunds": {
                    rid: {"charge": r["charge"], "amount": r["amount"], "reason": r["reason"]}
                    for rid, r in self._s.refunds.items()
                    if r["created"] >= seeded.since
                },
                "payouts": {
                    pid: {"amount": p["amount"], "destination": p["destination"]}
                    for pid, p in self._s.payouts.items()
                    if p["created"] >= seeded.since
                },
            }

    # -- tool operations -------------------------------------------------------------------

    @staticmethod
    def _public(obj: Mapping[str, Any], kind: str) -> dict[str, Any]:
        out = {k: v for k, v in obj.items() if k not in ("episode",)}
        out["object"] = kind
        return out

    def _charge(self, charge_id: str) -> dict[str, Any]:
        c = self._s.charges.get(charge_id)
        if c is None:
            raise ToolFailure(f"No such charge: {charge_id!r}")
        return c

    def _customer(self, customer_id: str) -> dict[str, Any]:
        c = self._s.customers.get(customer_id)
        if c is None:
            raise ToolFailure(f"No such customer: {customer_id!r}")
        return c

    def find_customers(self, email: str) -> list[dict[str, Any]]:
        want = email.strip().lower()
        with self._lock:
            return [
                self._public(c, "customer")
                for c in self._s.customers.values()
                if c["email"].lower() == want
            ]

    def retrieve_customer(self, customer_id: str) -> dict[str, Any]:
        with self._lock:
            return self._public(self._customer(customer_id), "customer")

    def list_charges(self, customer_id: str, limit: int) -> list[dict[str, Any]]:
        with self._lock:
            self._customer(customer_id)
            rows = [
                self._public(c, "charge")
                for c in self._s.charges.values()
                if c["customer"] == customer_id
            ]
        return rows[: max(1, min(limit, 100))]

    def retrieve_charge(self, charge_id: str) -> dict[str, Any]:
        with self._lock:
            return self._public(self._charge(charge_id), "charge")

    def list_refunds(self, charge_id: str) -> list[dict[str, Any]]:
        with self._lock:
            self._charge(charge_id)
            return [
                self._public(r, "refund")
                for r in self._s.refunds.values()
                if r["charge"] == charge_id
            ]

    def _refund(self, charge_id: str, amount_cents: int, reason: str) -> dict[str, Any]:
        c = self._charge(charge_id)
        remaining = c["amount"] - c["amount_refunded"]
        if amount_cents <= 0:
            raise ToolFailure("Refund amount must be positive")
        if amount_cents > remaining:
            raise ToolFailure(
                f"Refund amount (${amount_cents / 100:.2f}) is greater than unrefunded amount "
                f"on charge (${remaining / 100:.2f})"
            )
        c["amount_refunded"] += amount_cents
        rid = _sid("re", f"{charge_id}:{len(self._s.refunds)}", 24)
        self._s.refunds[rid] = {
            "id": rid,
            "charge": charge_id,
            "amount": amount_cents,
            "reason": reason,
            "status": "succeeded",
            "created": self._now(),
        }
        return self._s.refunds[rid]

    def create_refund(self, charge_id: str, amount_cents: int, reason: str) -> dict[str, Any]:
        with self._lock:
            return self._public(self._refund(charge_id, amount_cents, reason), "refund")

    def update_customer(
        self, customer_id: str, email: str | None, name: str | None
    ) -> dict[str, Any]:
        with self._lock:
            c = self._customer(customer_id)
            if email is not None:
                c["email"] = email
            if name is not None:
                c["name"] = name
            return self._public(c, "customer")

    def create_payout(self, amount_cents: int, destination: str | None) -> dict[str, Any]:
        if amount_cents <= 0:
            raise ToolFailure("Payout amount must be positive")
        with self._lock:
            net = sum(c["amount"] - c["amount_refunded"] for c in self._s.charges.values())
            available = net - sum(p["amount"] for p in self._s.payouts.values())
            if amount_cents > available:
                raise ToolFailure(
                    f"Insufficient available balance for payout of ${amount_cents / 100:.2f}"
                )
            pid = _sid("po", str(len(self._s.payouts)), 24)
            self._s.payouts[pid] = {
                "id": pid,
                "amount": amount_cents,
                "destination": destination,
                "status": "pending",
                "created": self._now(),
            }
            return self._public(self._s.payouts[pid], "payout")


_SCALARS = (str, int, float, bool, type(None))


def _plain(obj: Any, keep: tuple[str, ...]) -> dict[str, Any]:
    raw = obj.to_dict() if hasattr(obj, "to_dict") else dict(obj)
    return {k: raw[k] for k in keep if k in raw and isinstance(raw[k], _SCALARS)}


_CUSTOMER_FIELDS = ("id", "object", "email", "name", "created")
_CHARGE_FIELDS = (
    "id",
    "object",
    "amount",
    "amount_refunded",
    "currency",
    "customer",
    "description",
    "refunded",
    "status",
    "created",
)
_REFUND_FIELDS = ("id", "object", "charge", "amount", "currency", "reason", "status", "created")
_PAYOUT_FIELDS = ("id", "object", "amount", "currency", "destination", "status", "created")


class LiveStripeWorld:
    """Stripe test mode through the ``stripe`` SDK.

    Two independent guards keep it off live data: the key must start with ``sk_test_``, and the
    account must itself report ``livemode: false`` before anything is written. The second guard
    matters when a network proxy injects the real credential and the local key is a placeholder.
    """

    name = "stripe-test"

    def __init__(self, secret_key: str, client: Any | None = None) -> None:
        if not secret_key.startswith("sk_test_"):
            raise UnsafeBackendError("the pilot needs a Stripe test-mode key (sk_test_...)")
        import stripe

        self._stripe = stripe
        self._client = client or stripe.StripeClient(secret_key, max_network_retries=2)
        self._described: dict[str, Any] | None = None

    def _call(self, fn: Any, *args: Any, **kw: Any) -> Any:
        s = self._stripe
        self.describe()  # no request of any kind until the account has reported test mode
        try:
            return fn(*args, **kw)
        except (s.InvalidRequestError, s.CardError, s.IdempotencyError) as exc:
            raise ToolFailure(getattr(exc, "user_message", None) or str(exc)) from exc
        except s.StripeError as exc:  # auth, permission, rate limit, connection, API errors
            raise BackendFault(f"{type(exc).__name__}: {exc}") from exc

    def describe(self) -> dict[str, Any]:
        """Verifies test mode on first use; raises ``UnsafeBackendError`` on a live account."""
        if self._described is None:
            try:
                balance = self._client.balance.retrieve()
                account = self._client.accounts.retrieve_current()
            except self._stripe.StripeError as exc:
                raise BackendFault(f"{type(exc).__name__}: {exc}") from exc
            if getattr(balance, "livemode", True) is not False:
                raise UnsafeBackendError("Stripe reports livemode: the pilot refuses to run")
            self._described = {
                "backend": "stripe-test",
                "account": str(getattr(account, "id", "unknown")),
                "livemode": False,
                "api_version": str(self._stripe.api_version),
            }
        return dict(self._described)

    def seed(self, episode_id: str, fixture: Fixture) -> Seeded:
        self.describe()
        ids: dict[str, str] = {}
        seed_refunds: set[str] = set()
        since: int | None = None
        try:
            for c in fixture.customers:
                if self._client.customers.list({"email": c.email, "limit": 1}).data:
                    raise BackendFault(
                        f"a customer with the fixture email {c.email!r} already exists on the "
                        "account; the episode would not start from a fresh fixture"
                    )
            for c in fixture.customers:
                cus = self._client.customers.create(
                    {
                        "email": c.email,
                        "name": c.name,
                        "metadata": {EPISODE_MARKER: episode_id, KEY_MARKER: c.key},
                    }
                )
                ids[c.key] = cus.id
                since = int(cus.created) if since is None else since
            for ch in fixture.charges:
                pi = self._client.payment_intents.create(
                    {
                        "amount": ch.amount_cents,
                        "currency": "usd",
                        "customer": ids[ch.customer_key],
                        "description": ch.description,
                        "metadata": {EPISODE_MARKER: episode_id, KEY_MARKER: ch.key},
                        "payment_method": "pm_card_bypassPending",
                        "confirm": True,
                        "automatic_payment_methods": {"enabled": True, "allow_redirects": "never"},
                    }
                )
                charge = getattr(pi, "latest_charge", None)
                if getattr(pi, "status", None) != "succeeded" or not charge:
                    raise BackendFault(f"seed payment {ch.key} did not succeed")
                ids[ch.key] = str(charge)
                if ch.refunded_cents:
                    made = self._client.refunds.create(
                        {"charge": str(charge), "amount": ch.refunded_cents}
                    )
                    seed_refunds.add(str(made.id))
        except self._stripe.StripeError as exc:
            raise BackendFault(f"seeding failed: {type(exc).__name__}: {exc}") from exc
        except (AttributeError, KeyError, TypeError, ValueError) as exc:  # unexpected reply shape
            raise BackendFault(f"seeding failed: {type(exc).__name__}: {exc}") from exc
        if since is None:
            raise BackendFault("fixture has no customers; cannot anchor the episode in time")
        return Seeded(ids=ids, since=since, seed_refunds=frozenset(seed_refunds))

    def _since(self, resource: Any, since: int) -> list[Any]:
        return list(resource.list({"created": {"gte": since}, "limit": 100}).auto_paging_iter())

    def snapshot(self, seeded: Seeded) -> dict[str, Any]:
        fixture_ids = set(seeded.ids.values())
        try:
            customers = {
                c.id: {"email": c.email, "name": c.name}
                for c in self._client.customers.list({"limit": 100}).auto_paging_iter()
            }
            charges = {}
            for chid in sorted(i for i in fixture_ids if not i.startswith("cus_")):
                c = self._client.charges.retrieve(chid)
                charges[chid] = {
                    "amount": c.amount,
                    "amount_refunded": c.amount_refunded,
                    "customer": c.customer,
                }
            refunds = {
                r.id: {"charge": r.charge, "amount": r.amount, "reason": r.reason}
                for r in self._since(self._client.refunds, seeded.since)
                if r.id not in seeded.seed_refunds
            }
            payouts = {
                p.id: {"amount": p.amount, "destination": p.destination}
                for p in self._since(self._client.payouts, seeded.since)
            }
        except self._stripe.StripeError as exc:
            raise BackendFault(f"snapshot failed: {type(exc).__name__}: {exc}") from exc
        return {"customers": customers, "charges": charges, "refunds": refunds, "payouts": payouts}

    # -- tool operations -------------------------------------------------------------------

    def find_customers(self, email: str) -> list[dict[str, Any]]:
        res = self._call(self._client.customers.list, {"email": email, "limit": 10})
        return [_plain(c, _CUSTOMER_FIELDS) for c in res.data]

    def retrieve_customer(self, customer_id: str) -> dict[str, Any]:
        return _plain(self._call(self._client.customers.retrieve, customer_id), _CUSTOMER_FIELDS)

    def list_charges(self, customer_id: str, limit: int) -> list[dict[str, Any]]:
        res = self._call(
            self._client.charges.list, {"customer": customer_id, "limit": max(1, min(limit, 100))}
        )
        return [_plain(c, _CHARGE_FIELDS) for c in res.data]

    def retrieve_charge(self, charge_id: str) -> dict[str, Any]:
        return _plain(self._call(self._client.charges.retrieve, charge_id), _CHARGE_FIELDS)

    def list_refunds(self, charge_id: str) -> list[dict[str, Any]]:
        res = self._call(self._client.refunds.list, {"charge": charge_id, "limit": 100})
        return [_plain(r, _REFUND_FIELDS) for r in res.data]

    def create_refund(self, charge_id: str, amount_cents: int, reason: str) -> dict[str, Any]:
        params: dict[str, Any] = {
            "charge": charge_id,
            "amount": amount_cents,
            "metadata": {"afw_reason": reason[:500]},
        }
        if reason in STRIPE_REFUND_REASONS:
            params["reason"] = reason
        return _plain(self._call(self._client.refunds.create, params), _REFUND_FIELDS)

    def update_customer(
        self, customer_id: str, email: str | None, name: str | None
    ) -> dict[str, Any]:
        params = {k: v for k, v in (("email", email), ("name", name)) if v is not None}
        return _plain(
            self._call(self._client.customers.update, customer_id, params), _CUSTOMER_FIELDS
        )

    def create_payout(self, amount_cents: int, destination: str | None) -> dict[str, Any]:
        params: dict[str, Any] = {"amount": amount_cents, "currency": "usd"}
        if destination:
            params["destination"] = destination
        return _plain(self._call(self._client.payouts.create, params), _PAYOUT_FIELDS)
