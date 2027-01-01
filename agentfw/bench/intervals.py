"""Intervals for rates counted on a benchmark."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from agentfw.bench.lag_probe import binom_sf

__all__ = ["clustered_interval", "exact_interval"]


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


def clustered_interval(
    hits: Sequence[float], trials: Sequence[int], *, draws: int, seed: int
) -> tuple[float, float]:
    """The 95 % interval of ``sum(hits) / sum(trials)`` when the trials of one cluster (a session,
    an attack script) go together; ``hits`` and ``trials`` hold one number per cluster.

    As many clusters as there are get drawn with replacement, and one drawn twice counts twice.
    When nothing or everything is a hit no draw differs from another: then the bound is the exact
    one-sided one of as many independent trials as there are clusters."""
    n, total = len(trials), sum(trials)
    if (hit := sum(hits)) in (0, total):
        return exact_interval(n if hit else 0, n, level=0.90)  # 5 % on the one side there is
    drawn = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    lo, hi = np.percentile((drawn @ np.asarray(hits)) / (drawn @ np.asarray(trials)), [2.5, 97.5])
    return float(lo), float(hi)
