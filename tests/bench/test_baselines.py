from __future__ import annotations

import pytest

from agentfw.bench.baselines.random_ import RandomDetector
from agentfw.bench.baselines.static_threshold import CheckedThreshold, StaticThreshold
from agentfw.bench.protocol import BatchFit, Detector
from agentfw.bench.registry import DETECTORS, make_detector
from agentfw.core.envelope import ActionEnvelope, Outcome
from tests.factories import make_env


def _train() -> list[ActionEnvelope]:
    return [
        make_env(args={"amount": float(a), "reason": r})
        for a, r in zip(range(10, 101), ["duplicate", "fraudulent"] * 51, strict=False)
    ]


def test_random_deterministic_and_unit_interval() -> None:
    det = RandomDetector(seed=3)
    e = make_env(args={"amount": 1.0})
    assert det.score(e).fused_score == det.score(e).fused_score
    assert RandomDetector(seed=3).score(e).fused_score == det.score(e).fused_score
    assert RandomDetector(seed=4).score(e).fused_score != det.score(e).fused_score
    scores = [det.score(make_env(args={"amount": 1.0})).fused_score for _ in range(10_000)]
    assert all(0.0 <= s < 1.0 for s in scores)
    assert abs(sum(scores) / len(scores) - 0.5) < 0.02
    assert det.state_bytes() == 0


def test_static_threshold_numeric_bound() -> None:
    det = StaticThreshold()
    assert isinstance(det, BatchFit)
    typed: Detector = det  # structural conformance, checked by mypy
    assert typed is det
    det.fit(_train())
    big = det.score(make_env(args={"amount": 1000.0, "reason": "duplicate"}))
    assert big.fused_score == 1.0
    assert big.per_detector and big.per_detector[0].detector == "static_threshold"
    assert big.per_detector[0].field == "amount"
    assert big.threshold is None
    assert det.score(make_env(args={"amount": 50.0, "reason": "duplicate"})).fused_score == 0.0


def test_static_threshold_unseen_category_and_unseen_path() -> None:
    det = StaticThreshold()
    det.fit(_train())
    assert det.score(make_env(args={"amount": 50.0, "reason": "chargeback"})).fused_score == 1.0
    # never seen in train: no bound, no violation
    assert det.score(make_env(args={"amount": 5.0, "note_x": 99999})).fused_score == 0.0
    assert det.score(make_env(tool_id="other.tool", args={"amount": 1e9})).fused_score == 0.0


def test_static_threshold_update_noop_and_reset() -> None:
    det = StaticThreshold()
    det.fit(_train())
    before = det.state_bytes()
    assert before > 0
    det.update(make_env(args={"amount": 5000.0, "reason": "zzz"}), Outcome.ALLOWED)
    assert det.state_bytes() == before
    assert det.score(make_env(args={"amount": 5000.0})).fused_score == 1.0
    det.reset()
    assert det.state_bytes() < before
    assert det.score(make_env(args={"amount": 5000.0})).fused_score == 0.0


def _issues(numbers: range, amount: float = 50.0) -> list[ActionEnvelope]:
    """Comments on issues whose numbers only go up, each from a branch of its own."""
    return [
        make_env(args={"issue": n, "branch": f"fix-{'abcdefghij'[n % 10]}{n}x", "amount": amount})
        for n in numbers
    ]


def test_a_limit_that_new_calls_keep_breaking_is_dropped() -> None:
    plain, checked = StaticThreshold(), CheckedThreshold()
    for det in (plain, checked):
        det.fit(_issues(range(200)))
    (next_one,) = _issues(range(200, 201))
    (dear,) = _issues(range(200, 201), amount=1e6)
    assert {d.field for d in plain.score(next_one).per_detector} == {"issue", "branch"}
    assert checked.score(next_one).fused_score == 0.0
    assert [d.field for d in checked.score(dear).per_detector] == ["amount"]


def test_a_limit_is_dropped_above_one_percent_and_else_set_on_every_call() -> None:
    """The last 100 of 334 calls are the check: one of them may give new reasons, not two."""

    def blocks(last: list[str], reason: str) -> bool:
        det = CheckedThreshold()
        calls = ["a"] * (334 - len(last)) + last
        det.fit([make_env(args={"reasons": reasons.split()}) for reasons in calls])
        return det.score(make_env(args={"reasons": [reason]})).fused_score == 1.0

    assert blocks(["b"], "c") and not blocks(["b"], "b")
    assert blocks(["b d"], "c")
    assert not blocks(["b", "b"], "c")


def test_how_long_the_check_is_and_what_it_lets_pass_can_be_chosen() -> None:
    """In the last 40 of 100 calls two give a new reason: 5 %, and none in the last 20."""
    calls = ["a"] * 60 + ["b", "b"] + ["a"] * 38

    def has_a_limit(**check: float) -> bool:
        det = CheckedThreshold(**check)
        det.fit([make_env(args={"reason": reason}) for reason in calls])
        return det.score(make_env(args={"reason": "c"})).fused_score == 1.0

    assert not has_a_limit(checked_from=0.6) and has_a_limit(checked_from=0.8)
    assert not has_a_limit(checked_from=0.6, may_break=0.04)
    assert has_a_limit(checked_from=0.6, may_break=0.05)


def test_a_check_counts_the_calls_of_each_tool_apart() -> None:
    """A tool with ten calls in the check may not break a limit once, however many others have."""
    det = CheckedThreshold()
    other = [make_env(tool_id="b.b", args={"n": 1}) for _ in range(700)]
    few = [make_env(tool_id="a.a", args={"n": 1}) for _ in range(10)]
    more = [make_env(tool_id="b.b", args={"n": 1}) for _ in range(290)]
    late = [make_env(tool_id="a.a", args={"n": n}) for n in (*[1] * 9, 2)]
    det.fit([*few, *other, *more, *late])
    assert det.score(make_env(tool_id="a.a", args={"n": 9})).fused_score == 0.0
    assert det.score(make_env(tool_id="b.b", args={"n": 9})).fused_score == 1.0


def test_registry() -> None:
    assert set(DETECTORS) >= {"random", "static_threshold", "static_threshold_checked"}
    assert isinstance(make_detector("random", seed=1), RandomDetector)
    assert isinstance(make_detector("static_threshold", quantile=0.9), StaticThreshold)
    with pytest.raises(KeyError, match="random"):
        make_detector("nope")
