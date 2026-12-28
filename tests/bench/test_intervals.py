"""Exact binomial intervals (``agentfw.bench.intervals``)."""

from __future__ import annotations

import math

import pytest

from agentfw.bench.intervals import exact_interval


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
