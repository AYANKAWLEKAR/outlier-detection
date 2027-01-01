"""One detector for each agent, fitted on that agent's calls alone.

The engine learns each agent apart. A baseline that is fitted on all calls together has one limit
for all agents that share a tool, so beside the engine it would be judged on less than it can do.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence

from agentfw.bench.protocol import BatchFit, Detector
from agentfw.core.envelope import ActionEnvelope, DetectorResult, Outcome

__all__ = ["PerAgent"]


class PerAgent:
    """``make`` gives the detector of an agent. ``without``: the ids of calls that are not learned
    from, because they were refused."""

    def __init__(self, make: Callable[[], Detector], without: Collection[str] = ()) -> None:
        self._make = make
        self._without = without
        self._own: dict[str, Detector] = {}
        self._unfitted = make()  # for an agent without a call in the train part

    def reset(self) -> None:
        self._own = {}

    def fit(self, train: Sequence[ActionEnvelope]) -> None:
        calls: dict[str, list[ActionEnvelope]] = {}
        for e in train:
            if e.envelope_id not in self._without:
                calls.setdefault(e.agent_id, []).append(e)
        self._own = {agent: self._make() for agent in calls}
        for agent, detector in self._own.items():
            if isinstance(detector, BatchFit):
                detector.fit(calls[agent])

    def score(self, e: ActionEnvelope) -> DetectorResult:
        return self._of(e).score(e)

    def update(self, e: ActionEnvelope, outcome: Outcome) -> None:
        self._of(e).update(e, outcome)

    def state_bytes(self) -> int:
        return sum(detector.state_bytes() for detector in self._own.values())

    def _of(self, e: ActionEnvelope) -> Detector:
        return self._own.get(e.agent_id, self._unfitted)
