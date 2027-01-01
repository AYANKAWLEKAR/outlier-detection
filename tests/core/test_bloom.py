from __future__ import annotations

import pytest

from agentfw.core.sketch.bloom import BloomFilter


def test_no_false_negatives() -> None:
    bf = BloomFilter(capacity=5000)
    for i in range(5000):
        bf.add(f"id_{i}")
    assert all(f"id_{i}" in bf for i in range(5000))


def test_false_positive_rate_at_capacity() -> None:
    bf = BloomFilter(capacity=5000)
    for i in range(5000):
        bf.add(f"id_{i}")
    fp = sum(f"other_{i}" in bf for i in range(20_000))
    assert fp / 20_000 < 0.005


def test_dict_round_trip_and_copy() -> None:
    bf = BloomFilter(capacity=1000)
    for i in range(1000):
        bf.add(f"id_{i}")
    clone = BloomFilter.from_dict(bf.to_dict())
    cp = bf.copy()
    bf.add("late")
    assert "late" not in cp
    probes = [f"id_{i}" for i in range(1000)] + [f"x_{i}" for i in range(2000)]
    assert [p in cp for p in probes] == [p in clone for p in probes]


def filled(n: int, capacity: int = 1000) -> BloomFilter:
    bf = BloomFilter(capacity)
    for i in range(n):
        bf.add(f"id_{i}")
    return bf


def test_past_its_capacity_it_goes_on_in_a_larger_part() -> None:
    """One filter filled this far says "seen" of every text."""
    bf = filled(50_000)
    assert all(f"id_{i}" in bf for i in range(50_000))
    assert sum(f"other_{i}" in bf for i in range(20_000)) / 20_000 < 0.003
    assert len(bf.to_dict()["bits"]) + sum(len(p["bits"]) for p in bf.to_dict()["full"]) < 250_000


@pytest.mark.parametrize("n", [500, 1000, 5000])
def test_add_says_whether_the_text_was_new(n: int) -> None:
    bf = filled(n)
    held = bf.n
    assert not any(bf.add(f"id_{i}") for i in range(n)) and bf.n == held
    new = sum(bf.add(f"new_{i}") for i in range(100))
    assert 98 <= new <= 100


def test_up_to_its_capacity_it_is_one_filter() -> None:
    d = filled(1000).to_dict()
    assert d.keys() == {"capacity", "fp_rate", "bits", "n"} and d["n"] >= 995


@pytest.mark.parametrize("n", [900, 1000, 1001, 2500, 9000])
def test_a_copy_and_a_dump_stand_still_while_the_filter_goes_on(n: int) -> None:
    bf = filled(n)
    copies = [bf.copy(), BloomFilter.from_dict(bf.to_dict())]
    probes = [f"id_{i}" for i in range(n)] + [f"x_{i}" for i in range(2000)]
    was = [p in bf for p in probes]
    for i in range(3000):
        bf.add(f"late_{i}")
    for c in copies:
        assert [p in c for p in probes] == was
        assert sum(f"late_{i}" in c for i in range(3000)) < 15
        c.add("later")
        assert "later" in c and "later" not in bf


def test_a_dump_that_did_not_count_is_taken_for_full() -> None:
    old = filled(1000).to_dict()
    del old["n"]
    bf = BloomFilter.from_dict(old)
    assert all(f"id_{i}" in bf for i in range(1000))
    bf.add("next")
    assert bf.capacity == 2000 and bf.n == 1 and "next" in bf and "id_1" in bf
