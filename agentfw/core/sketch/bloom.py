"""Bloom filter with xxhash64 double hashing, for a set whose size is not known beforehand."""

from __future__ import annotations

import base64
import math
from typing import Any, Self

import xxhash

__all__ = ["BloomFilter"]


class BloomFilter:
    """Texts seen: never "no" to one that was added, and "yes" to about one other in ``1 /
    fp_rate``. That holds for ``capacity`` texts; a filter that takes more ends up saying yes to
    every one. So a full one is kept as it is and the next part opens, twice as large and half as
    often wrong (scalable Bloom filters, Almeida et al., 2007): all parts together stay under twice
    the first ``fp_rate``. ``capacity``, ``fp_rate`` and ``n``, the texts in it, are those of the
    open part."""

    __slots__ = ("_bits", "_full", "_k", "_m", "capacity", "fp_rate", "n")

    def __init__(self, capacity: int, fp_rate: float = 1e-3) -> None:
        self._full: tuple[BloomFilter, ...] = ()  # never change again: copies share them
        self._open(capacity, fp_rate)

    def _open(self, capacity: int, fp_rate: float) -> None:
        if capacity < 1 or not 0.0 < fp_rate < 1.0:
            raise ValueError("capacity must be >= 1 and fp_rate in (0, 1)")
        self.capacity = capacity
        self.fp_rate = fp_rate
        self.n = 0
        self._m = max(8, math.ceil(-capacity * math.log(fp_rate) / (math.log(2) ** 2)))
        self._k = max(1, round(self._m / capacity * math.log(2)))
        self._bits = bytearray((self._m + 7) // 8)

    def _has(self, h1: int, h2: int) -> bool:
        bits, m = self._bits, self._m
        for i in range(self._k):
            p = (h1 + i * h2) % m
            if not bits[p >> 3] & (1 << (p & 7)):
                return False
        return True

    def add(self, v: str) -> bool:
        """Add a text. True when it was new: ``v in self`` said no."""
        h1, h2 = _hashes(v)
        if self._full and any(p._has(h1, h2) for p in self._full):
            return False
        if self.n >= self.capacity:
            if self._has(h1, h2):
                return False
            self._full = (*self._full, self._part())
            self._open(2 * self.capacity, self.fp_rate / 2)
        bits, m, new = self._bits, self._m, False
        for i in range(self._k):
            p = (h1 + i * h2) % m
            bit = 1 << (p & 7)
            if not bits[p >> 3] & bit:
                bits[p >> 3] |= bit
                new = True
        self.n += new
        return new

    def __contains__(self, v: str) -> bool:
        h1, h2 = _hashes(v)
        return self._has(h1, h2) or any(p._has(h1, h2) for p in self._full)

    def _part(self) -> BloomFilter:
        """The open part alone, on the same bits."""
        part = BloomFilter.__new__(BloomFilter)
        part._full = ()
        part.capacity, part.fp_rate, part.n = self.capacity, self.fp_rate, self.n
        part._m, part._k, part._bits = self._m, self._k, self._bits
        return part

    def copy(self) -> BloomFilter:
        other = self._part()
        other._bits = bytearray(self._bits)
        other._full = self._full
        return other

    def to_dict(self) -> dict[str, Any]:
        out = {
            "capacity": self.capacity,
            "fp_rate": self.fp_rate,
            "bits": base64.b64encode(bytes(self._bits)).decode("ascii"),
            "n": self.n,
        }
        return {**out, "full": [p.to_dict() for p in self._full]} if self._full else out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        bf = cls(int(d["capacity"]), float(d["fp_rate"]))
        bits = bytearray(base64.b64decode(d["bits"]))
        if len(bits) != len(bf._bits):
            raise ValueError("bloom bit array size does not match capacity/fp_rate")
        bf._bits = bits
        bf.n = int(d.get("n", bf.capacity))  # an older dump did not count: taken for full
        bf._full = tuple(BloomFilter.from_dict(p) for p in d.get("full", ()))
        return bf


def _hashes(v: str) -> tuple[int, int]:
    data = v.encode("utf-8", "surrogatepass")
    return xxhash.xxh64_intdigest(data), xxhash.xxh64_intdigest(data, seed=1) | 1
