"""Two detectors at once (``agentfw.bench.together``), driven by the replay."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import orjson
import pytest

from agentfw.bench.baselines.static_threshold import CheckedThreshold
from agentfw.bench.dataset import live_hints, load_dir
from agentfw.bench.fixed_rules import FixedRules, load_rules
from agentfw.bench.protocol import Detector
from agentfw.bench.registry import make_detector
from agentfw.bench.replay import OutcomeMode, ScoreRow, SplitSpec, replay
from agentfw.bench.together import Together
from agentfw.core.config import EngineConfig, profile_config
from agentfw.core.envelope import Label, RawCall
from tests.factories import make_raw

FAKE60 = Path(__file__).resolve().parents[1] / "tier2" / "data" / "fake60"
AGENT = "support-refunds"
LOOK, PAY = "stripe.stripe_api_read", "stripe.stripe_api_write"

Ruled = Callable[..., FixedRules]


@pytest.fixture
def ruled(tmp_path: Path) -> Ruled:
    def make(*rules: dict[str, Any]) -> FixedRules:
        path = tmp_path / "rules.json"
        named = [{"id": f"r{i}", "agent": AGENT, **r} for i, r in enumerate(rules)]
        path.write_bytes(orjson.dumps({"rules": named}))
        return FixedRules(load_rules(path, [AGENT], [LOOK, PAY]))

    return make


def no(tool: str, action: str) -> dict[str, Any]:
    return {"tool": tool, "check": "deny", "action": action}


def call(minute: int, tool: str = PAY, *, session: str = "s", amount: int = 10) -> RawCall:
    return make_raw(
        ts_unix_ms=10**12 + minute * 60_000,
        agent_id=AGENT,
        tool_id=tool,
        session_id=session,
        args={"amount": amount},
    )


def run(
    detector: Detector, calls: list[RawCall], mode: OutcomeMode, attacks: Iterable[RawCall] = ()
) -> list[ScoreRow]:
    """``strict``: a score that changes the state of either part is an error."""
    labels = {
        c.envelope_id: Label(
            envelope_id=c.envelope_id, label="attack", attack_family="f", attack_id="x"
        )
        for c in attacks
    }
    return replay(
        calls, labels, detector, SplitSpec(), strict=True, outcomes=mode, score_view="pre_response"
    )


@pytest.mark.parametrize(
    ("one", "other", "want"),
    [
        (None, None, "allow"),
        ("ask", None, "require_approval"),
        ("ask", "ask", "require_approval"),
        ("block", None, "block"),
        ("block", "ask", "block"),
        ("block", "block", "block"),
    ],
)
def test_the_stricter_answer_counts(
    ruled: Ruled, one: str | None, other: str | None, want: str
) -> None:
    parts = [ruled(no(PAY, action)) if action else ruled() for action in (one, other)]
    for order in (parts, parts[::-1]):
        (row,) = run(Together(*order), [call(0)], "allow")
        assert row.decision == want


def test_a_part_that_only_scores_is_fitted_and_blocks_at_one(ruled: Ruled) -> None:
    """A static threshold says 0 or 1 and decides nothing. Its limit is the largest amount of the
    train part."""
    amounts = [10] * 9 + [99, 10]
    calls = [call(i, amount=amount) for i, amount in enumerate(amounts)] + [call(11, LOOK)]
    parts = [make_detector("static_threshold"), ruled(no(PAY, "ask"))]
    for order in (parts, parts[::-1]):
        rows = run(Together(*order), calls, "allow")
        assert [r.decision for r in rows[-3:]] == ["block", "require_approval", "allow"]


def test_a_part_that_is_fitted_stops_nothing_before_it_has_its_limits(ruled: Ruled) -> None:
    """It gets them from the whole train part, so nobody has them before that ends. The other part
    needs no such thing and answers from the start."""
    calls = [call(i, amount=99 if i in (5, 28) else 10) for i in range(30)] + [call(30, LOOK)]
    looks = [call(6, LOOK), call(29, LOOK)]
    parts: list[Detector] = [CheckedThreshold(quantile=0.9, may_break=1), ruled(no(LOOK, "block"))]
    ordered = sorted([*calls, *looks], key=lambda c: c.ts_unix_ms)
    for order in (parts, parts[::-1]):
        rows = run(Together(*order), ordered, "allow")
        stopped = [(r.split, r.tool_id) for r in rows if r.decision == "block"]
        assert stopped == [("train", LOOK), ("test", PAY), ("test", LOOK), ("test", LOOK)]


def test_both_learn_what_became_of_a_call_whoever_stopped_it(ruled: Ruled) -> None:
    """One part asks about every look, the other wants one before a payment. Where a person
    refuses the look, the second part has seen none."""
    looks = call(0, LOOK)
    calls = [looks, call(1)]
    before = {"tool": PAY, "check": {"needs_before": {"tools": [LOOK]}}, "action": "block"}
    parts = [ruled(no(LOOK, "ask")), ruled(before)]
    for order in (parts, parts[::-1]):
        both = Together(*order)
        assert run(both, calls, "allow", [looks])[1].decision == "allow"
        assert run(both, calls, "review")[1].decision == "allow"  # approved
        assert run(both, calls, "review", [looks])[1].decision == "block"  # and nothing is left


def test_the_state_is_that_of_both(ruled: Ruled) -> None:
    """The replay compares it before and after a score. So neither part can learn from a score
    without anybody seeing it."""
    few = {"tool": PAY, "check": {"max_calls": {"per": "session", "limit": 5}}, "action": "ask"}
    before = {"tool": PAY, "check": {"needs_before": {"tools": [LOOK]}}, "action": "block"}
    parts = [ruled(few), ruled(before)]
    empty = [part.state_bytes() for part in parts]
    both = Together(*parts)
    run(both, [call(0, LOOK), call(1)], "allow")
    sizes = [part.state_bytes() for part in parts]
    assert both.state_bytes() == sum(sizes)
    assert all(size > none for size, none in zip(sizes, empty, strict=True))


def test_what_is_refused_for_a_rule_does_not_become_normal_for_the_engine(ruled: Ruled) -> None:
    """Large payments come while the engine has seen too little to say anything. Only a rule stops
    them. The last one is unusual for an engine that never learned the others."""
    calls = [
        call(i, session=f"s{i}", amount=9_000 if i % 4 == 0 else 10 + i % 7) for i in range(121)
    ]
    large = [c for c in calls if c.args["amount"] == 9_000]
    cap = {"tool": PAY, "check": {"max_value": ["amount", 1_000]}, "action": "block"}

    def last(mode: OutcomeMode, *rules: dict[str, Any]) -> float:
        engine = make_detector("engine", cfg=EngineConfig())
        return run(Together(engine, ruled(*rules)), calls, mode, large)[-1].fused_score

    assert last("review", cap) > last("review") == last("allow", cap)


@pytest.mark.parametrize(
    "cfg", [EngineConfig(), profile_config("hold-fixed"), profile_config("strict")]
)
def test_where_every_call_runs_each_part_answers_as_it_does_alone(
    ruled: Ruled, cfg: EngineConfig
) -> None:
    raws, labels, _ = load_dir(FAKE60)

    def engine() -> Detector:
        return make_detector("engine", cfg=cfg, hints=live_hints(FAKE60))

    def decisions(detector: Detector) -> list[str]:
        rows = replay(raws, labels, detector, SplitSpec(), score_view="pre_response")
        return [str(r.decision) for r in rows]

    order = ["allow", "require_approval", "block"]
    alone, rules = decisions(engine()), decisions(ruled(no(PAY, "ask")))
    want = [max(pair, key=order.index) for pair in zip(alone, rules, strict=True)]
    assert decisions(Together(engine(), ruled(no(PAY, "ask")))) == want
    assert want != alone and want != rules
