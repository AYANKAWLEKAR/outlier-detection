"""Intervals for rates counted on a benchmark."""

from __future__ import annotations

import math

from agentfw.bench.lag_probe import binom_sf

__all__ = ["exact_interval"]


def exact_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """The exact (Clopper-Pearson) two-sided interval of ``k`` successes in ``n`` independent
    trials; ``(nan, nan)`` when ``n`` is 0. It assumes independent trials: calls or attacks that
    repeat one script need a clustered interval instead."""
    if not 0 <= k <= n:
        raise ValueError(f"{k} of {n}")
    if n == 0:
        return math.nan, math.nan
    tail = (1.0 - level) / 2.0

    def solve(k: int, target: float) -> float:
        """The p with P(X >= k) = target (P rises with p)."""
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2.0
            lo, hi = (mid, hi) if binom_sf(k, n, mid) < target else (lo, mid)
        return (lo + hi) / 2.0

    return (
        0.0 if k == 0 else solve(k, tail),
        1.0 if k == n else solve(k + 1, 1.0 - tail),
    )
