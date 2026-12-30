"""Comparing an output with a recording that was made on another machine.

``math.erfc``, ``log1p``, ``expm1``, ``exp`` and ``**`` come from the operating system, and their
last digits differ between systems. So an output that was recorded to the last digit comes out
again only on the kind of machine that recorded it. On every machine it can be compared rounded.

Recording anew, after a change that is meant to change the numbers: on an Apple-silicon Mac, and
the exact and the rounded values together. When the exact tests fail there and the rounded ones
pass, only last digits moved: look for a new macOS or a calculation in another order.
"""

from __future__ import annotations

import hashlib
import math
import platform
import sys
from collections.abc import Sequence
from typing import Any

import orjson
import pytest

#: For a test that compares every digit. All these recordings come from an Apple-silicon Mac.
every_digit = pytest.mark.skipif(
    (sys.platform, platform.machine()) != ("darwin", "arm64"),
    reason="recorded to the last digit on an Apple-silicon Mac, and other systems compute the "
    "last digits differently",
)

#: What a float keeps: 17 bits, about five digits. Not decimal digits, because common fractions
#: such as 3/128 lie exactly on a decimal rounding edge.
BITS = 17
#: How far a number may differ between two machines, as a share of its size. The largest
#: difference between the Mac and Linux in these recordings is 1.3e-12.
SLACK = 1e-10


def _nearest(x: float, bits: int) -> float:
    """The number of ``bits`` bits that is nearest to ``x``."""
    mantissa, exponent = math.frexp(x)
    return math.ldexp(round(mantissa * 2**bits), exponent - bits)


def _rounded(x: Any, bits: int) -> Any:
    """``x`` with every float in it rounded to ``bits``."""
    if isinstance(x, float):
        if not math.isfinite(x):
            return {"float": x.hex()}  # orjson would write null, as for None
        # Where both ends of the range go, everything between them goes too.
        low, high = (_nearest(x * f, bits) for f in (1 - SLACK, 1 + SLACK))
        assert low == high, (
            f"{x!r} lies beside a rounding edge. Where a digest was recorded before, this means "
            "that the output has changed. A new recording can take other bits."
        )
        return low
    if isinstance(x, dict):
        return {k: _rounded(v, bits) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_rounded(v, bits) for v in x]
    return x


def rounded_digest(items: Sequence[Any], bits: int = BITS) -> str:
    """A digest of ``items`` with every float rounded: the same on every machine.

    Rounding alone does not ensure that. A number beside a rounding edge can fall to one side on
    one machine and to the other on the next, so such a number is refused.

    It is coarser than the exact digest. A single number can move by up to 1.5e-5 of its size
    unseen. When all numbers of a recording move, 1e-6 shows.
    """
    text = orjson.dumps(_rounded(items, bits), option=orjson.OPT_SORT_KEYS)
    return hashlib.sha256(text).hexdigest()[:16]
