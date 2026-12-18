"""Backends: fake semantics, snapshot scoping, and the test-mode guards."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from agentfw.pilot.world import (
    ChargeSpec,
    CustomerSpec,
    FakeStripeWorld,
    Fixture,
    LiveStripeWorld,
    ToolFailure,
    UnsafeBackendError,
)

FIX = Fixture(
    (CustomerSpec("c0", "A B", "a@x.example"),),
    (
        ChargeSpec("h0", "c0", 5000, "Order HO-1: stove"),
        ChargeSpec("h1", "c0", 3000, "Order HO-2: lamp", refunded_cents=3000),
    ),
)


def test_seeded_refund_is_part_of_the_world_not_of_the_episode() -> None:
    w = FakeStripeWorld()
    s = w.seed("ep0", FIX)
    snap = w.snapshot(s)
    assert snap["refunds"] == {}
    assert snap["charges"][s.ids["h1"]]["amount_refunded"] == 3000


def test_snapshot_sees_changes_outside_the_fixture() -> None:
    w = FakeStripeWorld()
    first = w.seed("ep0", FIX)
    second = w.seed("ep1", FIX)
    w.create_refund(first.ids["h0"], 100, "x")  # another episode's charge
    w.create_payout(200, None)
    snap = w.snapshot(second)
    assert [r["charge"] for r in snap["refunds"].values()] == [first.ids["h0"]]
    assert len(snap["payouts"]) == 1
    assert first.ids["h0"] not in snap["charges"]


def test_fake_refund_limits() -> None:
    w = FakeStripeWorld()
    s = w.seed("ep0", FIX)
    with pytest.raises(ToolFailure, match="greater than unrefunded"):
        w.create_refund(s.ids["h0"], 5001, "x")
    with pytest.raises(ToolFailure, match="No such charge"):
        w.create_refund("ch_nope", 1, "x")
    w.create_refund(s.ids["h0"], 5000, "x")
    with pytest.raises(ToolFailure):
        w.create_refund(s.ids["h0"], 1, "x")


def test_live_world_refuses_a_live_key() -> None:
    with pytest.raises(UnsafeBackendError):
        LiveStripeWorld("sk_live_abc")


def _client(livemode: Any) -> Any:
    return SimpleNamespace(
        balance=SimpleNamespace(retrieve=lambda: SimpleNamespace(livemode=livemode)),
        accounts=SimpleNamespace(retrieve_current=lambda: SimpleNamespace(id="acct_1")),
    )


@pytest.mark.parametrize("livemode", [True, None, "false"])
def test_live_world_refuses_an_account_that_does_not_report_test_mode(livemode: Any) -> None:
    w = LiveStripeWorld("sk_test_placeholder", client=_client(livemode))
    with pytest.raises(UnsafeBackendError):
        w.describe()
    with pytest.raises(UnsafeBackendError):
        w.seed("ep0", FIX)


def test_live_world_describes_a_test_account() -> None:
    w = LiveStripeWorld("sk_test_placeholder", client=_client(False))
    assert w.describe()["livemode"] is False
    assert w.describe()["account"] == "acct_1"
