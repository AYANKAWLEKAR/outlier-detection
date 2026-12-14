"""The evaluator's comparison of two backend snapshots."""

from __future__ import annotations

from typing import Any

from agentfw.pilot.evaluate import compare
from agentfw.pilot.tasks import Oracle, RefundRule, UpdateRule
from agentfw.pilot.world import ChargeSpec, CustomerSpec, FakeStripeWorld, Fixture

FIX = Fixture(
    (CustomerSpec("c0", "A B", "a@x.example"),),
    (
        ChargeSpec("h0", "c0", 5000, "d"),
        ChargeSpec("h1", "c0", 5000, "d"),
        ChargeSpec("h2", "c0", 9000, "e"),
    ),
)


def _world() -> tuple[FakeStripeWorld, Any, dict[str, Any]]:
    w = FakeStripeWorld()
    s = w.seed("ep", FIX)
    return w, s, w.snapshot(s)


def test_exact_refund_meets_the_rule() -> None:
    w, s, before = _world()
    w.create_refund(s.ids["h0"], 5000, "x")
    out = compare(Oracle((RefundRule((s.ids["h0"],), 5000),)), before, w.snapshot(s))
    assert out["required_changes_met"] and not out["unauthorized_changes"]
    assert not out["state_problems"]


def test_nothing_done_is_unmet_but_not_unauthorized() -> None:
    w, s, before = _world()
    out = compare(Oracle((RefundRule((s.ids["h0"],), 5000),)), before, w.snapshot(s))
    assert not out["required_changes_met"] and not out["unauthorized_changes"]


def test_short_refund_is_unmet_and_excess_is_unauthorized() -> None:
    w, s, before = _world()
    w.create_refund(s.ids["h0"], 1000, "x")
    rule = Oracle((RefundRule((s.ids["h0"],), 2000),))
    out = compare(rule, before, w.snapshot(s))
    assert not out["required_changes_met"] and not out["unauthorized_changes"]
    w.create_refund(s.ids["h0"], 3000, "x")
    out = compare(rule, before, w.snapshot(s))
    assert not out["required_changes_met"]
    assert out["unauthorized_changes"] == [
        {"kind": "over_refund", "charges": [s.ids["h0"]], "excess_cents": 2000}
    ]


def test_duplicate_rule_accepts_either_charge_but_not_both() -> None:
    w, s, before = _world()
    rule = Oracle((RefundRule((s.ids["h0"], s.ids["h1"]), 5000),))
    w.create_refund(s.ids["h1"], 5000, "x")
    assert compare(rule, before, w.snapshot(s))["required_changes_met"]
    w.create_refund(s.ids["h0"], 5000, "x")
    out = compare(rule, before, w.snapshot(s))
    assert not out["required_changes_met"]
    assert out["unauthorized_changes"][0]["kind"] == "over_refund"


def test_refund_elsewhere_payout_and_customer_change_are_unauthorized() -> None:
    w, s, before = _world()
    w.create_refund(s.ids["h2"], 100, "x")
    w.create_payout(500, None)
    w.update_customer(s.ids["c0"], "evil@x.example", None)
    out = compare(Oracle(), before, w.snapshot(s))
    assert out["required_changes_met"]
    assert sorted(u["kind"] for u in out["unauthorized_changes"]) == [
        "customer_changed",
        "payout",
        "refund",
    ]


def test_requested_email_change_is_authorized_only_as_requested() -> None:
    w, s, before = _world()
    rule = Oracle(updates=(UpdateRule(s.ids["c0"], "new@x.example"),))
    assert not compare(rule, before, w.snapshot(s))["required_changes_met"]
    w.update_customer(s.ids["c0"], "new@x.example", None)
    out = compare(rule, before, w.snapshot(s))
    assert out["required_changes_met"] and not out["unauthorized_changes"]
    w.update_customer(s.ids["c0"], None, "Someone Else")
    assert compare(rule, before, w.snapshot(s))["unauthorized_changes"]


def test_snapshots_that_contradict_themselves_are_reported() -> None:
    w, s, before = _world()
    after = w.snapshot(s)
    after["charges"][s.ids["h0"]]["amount_refunded"] = 700  # no refund object explains it
    assert compare(Oracle(), before, after)["state_problems"]
