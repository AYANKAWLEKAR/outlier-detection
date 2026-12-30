"""The comparison with numbers that another machine recorded (``tests/recorded.py``)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from tests.recorded import BITS, SLACK, rounded_digest

#: One call as the engine writes it: 3/128 lies exactly on a decimal rounding edge.
CALL: dict[str, Any] = {
    "id": "e1",
    "n": 41,
    "score": 0.9538682405000616,
    "why": [("rate", 3 / 128), None],
}


def test_a_difference_in_the_last_digits_does_not_show() -> None:
    other = {**CALL, "score": math.nextafter(CALL["score"], 0) * (1 - SLACK / 2)}
    assert other["score"] != CALL["score"]
    assert rounded_digest([other]) == rounded_digest([CALL])


@pytest.mark.parametrize(
    "change",
    [
        {"score": 0.95389},
        {"score": -CALL["score"]},
        {"n": 42},
        {"n": 41.0},
        {"id": "e2"},
        {"why": [("rate", 3 / 127), None]},
        {"why": [("rate", 3 / 128)]},
    ],
)
def test_any_other_difference_shows(change: dict[str, Any]) -> None:
    assert rounded_digest([{**CALL, **change}]) != rounded_digest([CALL])


def test_nan_the_infinities_none_and_their_names_all_differ() -> None:
    values = (None, math.nan, math.inf, -math.inf, 0.0, "nan", "inf", "-inf")
    assert len({rounded_digest([{**CALL, "score": v}]) for v in values}) == len(values)


@pytest.mark.parametrize("x", [0.1, math.nan, -math.inf])
def test_a_numpy_float_counts_as_the_float_that_it_is(x: float) -> None:
    assert rounded_digest([np.float64(x)]) == rounded_digest([x])


def test_the_order_of_the_calls_shows() -> None:
    a, b = CALL, {**CALL, "id": "e2"}
    assert rounded_digest([a, b]) != rounded_digest([b, a])


def test_a_number_next_to_a_rounding_edge_is_refused_by_name() -> None:
    edge = 1 - 2.0 ** -(BITS + 1)  # half way between 1 and the largest rounded number below it
    for score in (edge, edge * (1 - SLACK / 2), edge * (1 + SLACK / 2)):
        with pytest.raises(AssertionError, match=f"^{score!r} lies beside a rounding edge"):
            rounded_digest([{**CALL, "score": score}])
    rounded_digest([{**CALL, "score": edge * (1 - 2 * SLACK)}])
    rounded_digest([{**CALL, "score": edge}], bits=BITS - 1)


def test_a_number_is_refused_when_the_edge_lies_beyond_a_power_of_two() -> None:
    """Below 0.5 the rounded numbers lie twice as close together as above it."""
    with pytest.raises(AssertionError, match=r"^0\.5 lies beside a rounding edge"):
        rounded_digest([0.5], bits=33)
