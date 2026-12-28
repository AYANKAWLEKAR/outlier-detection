"""Per-agent threshold calibration (spec §6.8).

State per agent is a P-squared tail estimator over the fused scores of allowed (or approved)
actions plus ``n_scored``. ``threshold`` is pure: it never creates or mutates a record. With
``cal_fixed`` it is that number for every agent, and the estimator only counts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar, Self

from agentfw.core.config import EngineConfig
from agentfw.core.envelope import Decision, Outcome
from agentfw.core.state import StateStore, key_cal, register_record
from agentfw.core.stats.p2 import P2Quantiles, p2_tail

__all__ = ["CalRecord", "Calibrator", "band"]


def band(fused: float, theta: float, cal_delta: float) -> Decision:
    """The §6.8 decision band of ``fused`` against ``theta`` (NaN -> ``ALLOW``)."""
    if fused >= theta:
        return Decision.BLOCK
    if fused >= theta - cal_delta:
        return Decision.REQUIRE_APPROVAL
    return Decision.ALLOW


@register_record
@dataclass(slots=True)
class CalRecord:
    KIND: ClassVar[str] = "cal"
    q: P2Quantiles
    n_scored: int

    @classmethod
    def new(cls, cfg: EngineConfig) -> Self:
        return cls(p2_tail(1.0 - cfg.cal_alpha), 0)

    def to_dict(self) -> dict[str, object]:
        return {"q": self.q.to_dict(), "n_scored": self.n_scored}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        return cls(P2Quantiles.from_dict(d["q"]), int(d["n_scored"]))


class Calibrator:
    def __init__(self, store: StateStore, cfg: EngineConfig) -> None:
        self.store = store
        self.cfg = cfg

    def _rec(self, agent: str) -> CalRecord | None:
        rec = self.store.get(key_cal(agent))
        return rec if isinstance(rec, CalRecord) else None

    def n_scored(self, agent: str) -> int:
        rec = self._rec(agent)
        return 0 if rec is None else rec.n_scored

    def threshold(self, agent: str) -> float:
        cfg = self.cfg
        if cfg.cal_fixed is not None:
            return cfg.cal_fixed
        rec = self._rec(agent)
        if rec is None or rec.n_scored <= 0:
            return cfg.cal_theta0
        q = rec.q.quantile(1.0 - cfg.cal_alpha)
        if math.isnan(q):
            return cfg.cal_theta0
        w = min(1.0, rec.n_scored / cfg.cal_blend_n)
        return w * q + (1.0 - w) * cfg.cal_theta0

    def decide(self, agent: str, fused: float, theta: float | None = None) -> Decision:
        """The §6.8 band of ``fused`` against ``theta`` (default: the agent's threshold)."""
        if theta is None:
            theta = self.threshold(agent)
        return band(fused, theta, self.cfg.cal_delta)

    def observe(self, agent: str, fused: float, outcome: Outcome) -> None:
        if outcome not in (Outcome.ALLOWED, Outcome.APPROVED):
            return
        self._push(agent, fused)

    def observe_censored(self, agent: str, theta: float) -> None:
        """Count a call the engine blocked at ``theta`` as tail mass at ``theta`` (its fused score
        is never learned). Used with ``cal_censor="winsorize"`` (decision 008), and under Amendment
        A2 with ``hold_cal="theta"`` for a held call (the threshold in place of its score)."""
        self._push(agent, theta)

    def _push(self, agent: str, fused: float) -> None:
        if not math.isfinite(fused):
            return
        rec = self._rec(agent)
        if rec is None:
            rec = CalRecord.new(self.cfg)
            self.store.put(key_cal(agent), rec)
        rec.q.add(fused)
        rec.n_scored += 1
