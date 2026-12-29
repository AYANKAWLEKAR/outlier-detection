"""One detector for each agent (``agentfw.bench.per_agent``)."""

from __future__ import annotations

from collections.abc import Sequence

from agentfw.bench.baselines.isolation_forest import IsolationForestBaseline
from agentfw.bench.baselines.static_threshold import CheckedThreshold, StaticThreshold
from agentfw.bench.per_agent import PerAgent
from agentfw.bench.protocol import BatchFit, Detector
from agentfw.core.envelope import ActionEnvelope, Outcome
from tests.factories import make_env


def pays(agent: str, *amounts: float) -> list[ActionEnvelope]:
    return [make_env(agent_id=agent, args={"amount": amount}) for amount in amounts]


def blocks(detector: Detector, e: ActionEnvelope) -> bool:
    return detector.score(e).fused_score == 1


def test_an_agent_has_the_limits_of_its_own_calls() -> None:
    both: Detector = PerAgent(StaticThreshold)
    assert isinstance(both, BatchFit)
    shared = StaticThreshold()
    calls = [*pays("small", *range(10, 60)), *pays("large", *range(1000, 1050))]
    for detector in (both, shared):
        assert isinstance(detector, BatchFit)
        detector.fit(calls)
    (dear,), (usual,), (more,) = pays("small", 900), pays("large", 1020), pays("large", 2000)
    assert not blocks(shared, dear) and blocks(shared, more)
    assert [blocks(both, e) for e in (dear, usual, more)] == [True, False, True]


def test_each_agent_has_a_check_of_its_own() -> None:
    """The numbers of one agent only go up, those of the other are the same few."""
    climbing = [e for n in range(100) for e in pays("a", n)]
    steady = [e for n in range(100) for e in pays("b", n % 5)]
    mixed = [e for two in zip(climbing, steady, strict=True) for e in two]
    detector = PerAgent(CheckedThreshold)
    detector.fit(mixed)
    assert not blocks(detector, *pays("a", 500)) and blocks(detector, *pays("b", 500))


def test_an_agent_that_was_not_there_has_no_limit() -> None:
    detector = PerAgent(StaticThreshold)
    detector.fit(pays("a", *range(10)))
    assert not blocks(detector, *pays("new", 10**6))
    detector.reset()
    assert not blocks(detector, *pays("a", 10**6))


def test_calls_that_did_not_run_are_not_learned() -> None:
    refused = pays("a", 5000, 6000)
    calls = [*pays("a", *range(10, 60)), *refused]

    def limit_holds(without: Sequence[ActionEnvelope]) -> bool:
        detector = PerAgent(StaticThreshold, without={e.envelope_id for e in without})
        detector.fit(calls)
        return blocks(detector, *pays("a", 5400))

    assert limit_holds(refused) and not limit_holds([])


def test_a_score_is_that_of_the_agents_own_model() -> None:
    lowest = {"a": 0, "b": 99}
    calls = {agent: pays(agent, *(n + i % 9 for i in range(60))) for agent, n in lowest.items()}
    detector = PerAgent(IsolationForestBaseline)
    detector.fit([*calls["a"], *calls["b"]])
    for agent, own in calls.items():
        alone = IsolationForestBaseline()
        alone.fit(own)
        for e in pays(agent, 4, 50, 103, 500):
            assert detector.score(e).fused_score == alone.score(e).fused_score


def test_its_state_is_that_of_all_and_nothing_changes_it_after_the_fit() -> None:
    calls = {agent: pays(agent, *range(9)) for agent in ("a", "b")}
    parts = [StaticThreshold(), StaticThreshold()]
    for part, own in zip(parts, calls.values(), strict=True):
        part.fit(own)
    detector = PerAgent(StaticThreshold)
    detector.fit([*calls["a"], *calls["b"]])
    size = detector.state_bytes()
    assert size == sum(part.state_bytes() for part in parts) > 0
    (e,) = pays("new", 3)
    detector.score(e)
    detector.update(e, Outcome.ALLOWED)
    assert detector.state_bytes() == size
