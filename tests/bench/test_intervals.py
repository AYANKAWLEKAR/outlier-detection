"""Exact binomial intervals (``agentfw.bench.intervals``)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from agentfw.bench.intervals import clustered_interval, exact_interval


@pytest.mark.parametrize(
    ("k", "n", "lo", "hi"),
    [  # Clopper-Pearson, 95 % two-sided: published table values
        (0, 10, 0.0000, 0.3085),
        (5, 10, 0.1871, 0.8129),
        (10, 10, 0.6915, 1.0000),
        (18, 18, 0.8147, 1.0000),
        (76, 90, 0.7528, 0.9123),
    ],
)
def test_known_values(k: int, n: int, lo: float, hi: float) -> None:
    got = exact_interval(k, n)
    assert got == pytest.approx((lo, hi), abs=2e-4)


@pytest.mark.parametrize(
    ("k", "n", "lo", "hi"),
    [  # rates of ordinary calls: scipy.stats.beta gives the same bounds
        (13, 1_394, 0.004975, 0.015894),
        (1_394, 1_394, 0.997357, 1.0),
        (0, 50_884, 0.0, 0.000072),
        (612, 50_884, 0.011098, 0.013013),
    ],
)
def test_counts_past_a_thousand(k: int, n: int, lo: float, hi: float) -> None:
    assert exact_interval(k, n) == pytest.approx((lo, hi), abs=2e-6)


def test_how_many_attacks_without_a_miss_show_ninety_percent() -> None:
    assert exact_interval(35, 35)[0] < 0.90 <= exact_interval(36, 36)[0]


def test_nothing_measured_is_not_a_number() -> None:
    assert all(math.isnan(x) for x in exact_interval(0, 0))
    with pytest.raises(ValueError, match="3 of 2"):
        exact_interval(3, 2)


def binomial_range(k: int, n: int) -> tuple[float, float]:
    """The 2.5 and 97.5 % quantiles of the share of hits in ``n`` independent trials at ``k/n``."""
    p = k / n
    below, quantiles = 0.0, []
    for i in range(n + 1):
        before, below = below, below + math.comb(n, i) * p**i * (1 - p) ** (n - i)
        quantiles += [i / n for q in (0.025, 0.975) if before < q <= below]
    return quantiles[0], quantiles[1]


def test_clusters_of_one_trial_give_the_binomial_interval() -> None:
    """A helper that counts a cluster drawn twice only once would give 0.23 to 0.37."""
    got = clustered_interval([1] * 30 + [0] * 70, [1] * 100, draws=1000, seed=0)
    assert binomial_range(30, 100) == (0.21, 0.39)
    assert got == pytest.approx((0.21, 0.39), abs=0.0101)


def test_what_goes_together_in_a_cluster_counts_as_one_trial() -> None:
    hits, trials = [6] * 5 + [0] * 5, [6] * 10
    assert (
        clustered_interval(hits, trials, draws=1000, seed=0) == binomial_range(5, 10) == (0.2, 0.8)
    )
    alone = clustered_interval([1] * 30 + [0] * 30, [1] * 60, draws=1000, seed=0)
    assert alone == pytest.approx(binomial_range(30, 60), abs=0.0167)
    assert 0.35 < alone[0] < alone[1] < 0.65


def test_clusters_of_different_size_keep_their_weight() -> None:
    """One cluster of 90 hits and nine of one miss: a draw without the large one has no hit."""
    lo, hi = clustered_interval([90] + [0] * 9, [90] + [1] * 9, draws=1000, seed=0)
    assert lo == 0.0 and hi == pytest.approx(0.98, abs=0.01)


def test_all_or_nothing_gives_the_exact_one_sided_bound_of_the_clusters() -> None:
    """14 scripts, none stopped: with one in twenty chances of an error, at most 19 % would be."""
    bound = 1 - 0.05 ** (1 / 14)
    assert clustered_interval([0] * 14, [6] * 14, draws=1000, seed=0) == pytest.approx((0, bound))
    assert clustered_interval([6] * 14, [6] * 14, draws=1000, seed=0) == pytest.approx(
        (1 - bound, 1)
    )


def test_the_range_holds_the_truth_less_often_near_the_edge() -> None:
    """The page of live results warns of this. 90 attacks that are blocked independently of each
    other: every number of hits, by how likely it is."""

    def held(p: float, n: int = 90) -> float:
        chance = 0.0
        for k in range(n + 1):
            lo, hi = clustered_interval([1] * k + [0] * (n - k), [1] * n, draws=1000, seed=0)
            chance += (lo <= p <= hi) * math.comb(n, k) * p**k * (1 - p) ** (n - k)
        return chance

    assert held(0.4) == pytest.approx(0.95, abs=0.02)
    assert 0.8 < held(0.96) < 0.9


@pytest.mark.parametrize(("share", "least", "most"), [(0.5, 0.90, 0.95), (0.9, 0.80, 0.90)])
def test_the_range_of_few_scripts_holds_the_truth_less_often(
    share: float, least: float, most: float
) -> None:
    """14 scripts of six attacks, each script with a chance of its own."""
    rng = np.random.default_rng(100)
    held = 0
    for hits in rng.binomial(6, rng.beta(4 * share, 4 * (1 - share), (2000, 14))):
        lo, hi = clustered_interval([int(h) for h in hits], [6] * 14, draws=1000, seed=0)
        held += lo <= share <= hi
    assert least < held / 2000 < most


def test_a_clustered_interval_is_the_same_every_time_and_needs_a_cluster() -> None:
    def once() -> tuple[float, float]:
        return clustered_interval(range(40), range(40, 80), draws=1000, seed=7)

    assert once() == once()
    assert all(math.isnan(x) for x in clustered_interval([], [], draws=1000, seed=0))
