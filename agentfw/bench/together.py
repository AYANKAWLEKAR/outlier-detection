"""Two detectors at once: a call is blocked when one of them blocks it, else sent to a person when
one of them asks.

Both see every call and what became of it. So neither learns a call that was refused because of the
other, and where every call runs, each answers as it does alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from agentfw.bench.protocol import BatchFit, Detector
from agentfw.core.envelope import ActionEnvelope, Decision, DetectorResult, Outcome
from agentfw.core.trajectory.escalate import SEVERITY

__all__ = ["Together"]


class Together:
    """The score and the reasons of a result are those of ``first``. A part that gives a score
    and no decision blocks at 1: a static threshold knows 0 and 1.

    A part that is fitted on the train part stops nothing there. It would have its limits before
    the calls that they come from."""

    def __init__(self, first: Detector, second: Detector) -> None:
        self._parts = first, second
        self._train: frozenset[str] = frozenset()  # the ids of its calls

    def reset(self) -> None:
        for part in self._parts:
            part.reset()

    def fit(self, train: Sequence[ActionEnvelope]) -> None:
        self._train = frozenset(e.envelope_id for e in train)
        for part in self._parts:
            if isinstance(part, BatchFit):
                part.fit(train)

    def score(self, e: ActionEnvelope) -> DetectorResult:
        results = [part.score(e) for part in self._parts]
        early = e.envelope_id in self._train
        answers = [
            Decision.ALLOW if early and isinstance(part, BatchFit) else _answer(r)
            for part, r in zip(self._parts, results, strict=True)
        ]
        return replace(results[0], decision=max(answers, key=SEVERITY.__getitem__))

    def update(self, e: ActionEnvelope, outcome: Outcome) -> None:
        for part in self._parts:
            part.update(e, outcome)

    def state_bytes(self) -> int:
        return sum(part.state_bytes() for part in self._parts)


def _answer(r: DetectorResult) -> Decision:
    if r.decision is not None:
        return r.decision
    return Decision.BLOCK if r.fused_score >= 1 else Decision.ALLOW
