from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from typing import Any

import orjson
import pytest
from hypothesis import given
from hypothesis import strategies as st

from agentfw.core import read_index
from agentfw.core.normalize import flatten
from agentfw.core.read_index import (
    MAX_DEPTH,
    MAX_HASH_CHARS,
    MAX_TOOLS,
    MAX_VALUES,
    ReadIndex,
    text_hash,
    value_hashes,
)


def h(v: object) -> int:
    return value_hashes({"x": v})["x"][0]


def test_numbers_match_their_text() -> None:
    assert h(412) == h("412") == h(412.0)
    assert h(412.5) == h("412.5") and h(412.5) != h(412)


def test_paths_are_spelled_as_flatten_spells_them() -> None:
    args: dict[str, object] = {"a": {"b": [1, {"c": "z"}]}, "n": None, "t": True, "e": []}
    assert set(value_hashes(args)) == {"a.b[]", "a.b[].c"}


def test_every_value_on_a_path_is_kept_in_order() -> None:
    assert value_hashes({"f": [{"p": "/a"}, {"p": "/b"}, {"p": "/a"}]}) == {
        "f[].p": (h("/a"), h("/b"), h("/a"))
    }


@pytest.mark.parametrize("levels", range(MAX_DEPTH - 2, MAX_DEPTH + 2))
@pytest.mark.parametrize("wrap", [lambda v: [v], lambda v: {"k": v}], ids=["lists", "dicts"])
def test_the_depth_limit_is_the_one_flatten_uses(
    wrap: Callable[[object], object], levels: int
) -> None:
    v: object = 1
    for _ in range(levels):
        v = wrap(v)
    args: dict[str, object] = {"v": v}  # ``levels`` containers inside the top one
    assert set(value_hashes(args)) == set(flatten(args)[0])
    assert bool(value_hashes(args)) == (levels < MAX_DEPTH)


@pytest.mark.parametrize("v", ["ch_1", "", "ü\ud800", "a" * MAX_HASH_CHARS, "a" * 5000])
def test_the_hash_of_one_text_is_the_one_it_has_among_arguments(v: str) -> None:
    assert text_hash(v) == h(v)


def test_long_strings_are_hashed_and_bounded() -> None:
    p = "/srv/" + "d" * 60
    assert h(p) == h(p) and h(p) != h(p + "x")
    big = "a" * 5000
    assert h(big) != h("a" * 5001)  # length counts past the cut
    assert h(big) != h("a" * MAX_HASH_CHARS)
    assert h(big) == h(big[:MAX_HASH_CHARS] + "b" * (5000 - MAX_HASH_CHARS))  # the cut


@pytest.mark.parametrize(
    "v",
    [10**5000, -(10**5000), float("nan"), float("inf"), "\ud800", 1 << 64],
    ids=["huge", "huge-negative", "nan", "inf", "lone-surrogate", "65-bit"],
)
def test_odd_scalars_never_raise(v: object) -> None:
    assert h(v) == h(v)


def test_integers_beyond_64_bits_use_the_tagged_hex_form() -> None:
    assert h(1 << 64) == h(f"#int:{1 << 64:x}")
    assert h(-(1 << 63) - 1) == h(f"#int:{-(1 << 63) - 1:x}")
    assert h((1 << 64) - 1) == h(str((1 << 64) - 1))
    assert h(-(1 << 63)) == h(str(-(1 << 63)))
    assert h(1e300) == h(int(1e300))


def test_hashes_are_the_same_in_another_process() -> None:
    code = (
        "from agentfw.core.read_index import value_hashes;"
        "print(value_hashes({'x': ['/a', 7, 'a' * 5000]})['x[]'])"
    )
    env = {**os.environ, "PYTHONHASHSEED": "random"}
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
    ).stdout
    assert out.strip() == str((h("/a"), h(7), h("a" * 5000)))


def test_named_by_reports_every_tool() -> None:
    ix = ReadIndex()
    ix.add("fs.read", value_hashes({"path": "/a"}))
    ix.add("fs.delete", value_hashes({"path": "/a"}))
    assert ix.named_by(value_hashes({"p": ["/a", "/b"]})) == {
        "p[]": (frozenset({"fs.read", "fs.delete"}), frozenset())
    }


def test_an_empty_index_names_nothing() -> None:
    probe = value_hashes({"p": ["/a", "/a", "/b"], "q": 1})
    none: frozenset[str] = frozenset()
    assert ReadIndex().named_by(probe) == {"p[]": (none, none, none), "q": (none,)}
    assert ReadIndex().named_by({}) == {}


def seen(ix: ReadIndex, v: object) -> bool:
    return bool(ix.named_by(value_hashes({"i": v}))["i"][0])


def test_oldest_is_dropped_and_renaming_refreshes() -> None:
    ix = ReadIndex()
    for i in range(MAX_VALUES):
        ix.add("r.x", value_hashes({"i": i}))
    assert not ix.truncated and len(ix) == MAX_VALUES
    ix.add("r.x", value_hashes({"i": 0}))  # refresh, nothing dropped
    assert not ix.truncated
    ix.add("r.x", value_hashes({"i": "new"}))
    assert ix.truncated and len(ix) == MAX_VALUES
    assert seen(ix, 0) and not seen(ix, 1) and seen(ix, "new")


def test_one_call_naming_more_than_the_bound_keeps_the_newest() -> None:
    ix = ReadIndex()
    ix.add("r.x", value_hashes({"i": list(range(MAX_VALUES + 500))}))
    assert ix.truncated and len(ix) == MAX_VALUES
    assert not seen(ix, 499) and seen(ix, 500) and seen(ix, MAX_VALUES + 499)


def test_a_65th_tool_is_refused() -> None:
    ix = ReadIndex()
    for i in range(MAX_TOOLS):
        ix.add(f"t.x{i}", value_hashes({"i": i}))
    assert not ix.truncated
    ix.add("t.late", value_hashes({"i": "late"}))
    assert ix.truncated and ix.named_by(value_hashes({"i": "late"})) == {"i": (frozenset(),)}


def test_a_call_with_no_values_takes_no_tool_slot() -> None:
    ix = ReadIndex()
    for i in range(MAX_TOOLS + 1):
        ix.add(f"t.x{i}", value_hashes({"n": None}))
    assert not ix.truncated and len(ix) == 0 and ix.to_dict()["tools"] == []


def round_trip(ix: ReadIndex) -> ReadIndex:
    raw = orjson.dumps(ix.to_dict(), option=orjson.OPT_SORT_KEYS)
    return ReadIndex.from_dict(orjson.loads(raw))


def test_round_trip_keeps_content_order_truncation_and_the_64th_tool() -> None:
    ix = ReadIndex()
    for i in range(MAX_TOOLS):
        ix.add(f"t.x{i}", value_hashes({"i": [i, "shared"]}))
    ix.add("t.late", value_hashes({"i": "late"}))
    back = round_trip(ix)
    assert back.to_dict() == ix.to_dict()
    assert back.truncated and len(back) == len(ix)
    probe = value_hashes({"i": ["shared", MAX_TOOLS - 1]})
    assert back.named_by(probe) == ix.named_by(probe)
    assert len(back.named_by(probe)["i[]"][0]) == MAX_TOOLS
    for side in (ix, back):  # same eviction order and same tool table afterwards
        side.add("t.x63", value_hashes({"i": list(range(1000, 1000 + MAX_VALUES - 3))}))
    assert back.to_dict() == ix.to_dict()


def test_an_index_can_start_truncated() -> None:
    assert round_trip(ReadIndex(truncated=True)).truncated
    assert not round_trip(ReadIndex()).truncated


def test_no_argument_text_is_dumped() -> None:
    ix = ReadIndex()
    ix.add("fs.read", value_hashes({"path": "MARKER-93c1", "long": "MARKER-93c1" * 500}))
    assert b"MARKER-93c1" not in orjson.dumps(ix.to_dict())


_scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.sampled_from([400, 5000]).map(lambda n: -(10**n)),
    st.floats(),
    st.text(st.characters(), max_size=50),  # surrogates included
)
_json = st.recursive(
    _scalars,
    lambda c: st.one_of(st.lists(c, max_size=4), st.dictionaries(st.text(max_size=4), c)),
    max_leaves=30,
)


def _flatten_paths(args: Mapping[str, Any]) -> set[str]:
    """The paths ``flatten`` puts a value on, without ``None`` and booleans; a long string
    is only there as its length."""
    flat, derived = flatten(args)
    short = {p for p, vs in flat.items() if any(not isinstance(v, bool | None) for v in vs)}
    return short | {p.removesuffix(".__strlen__") for p in derived if p.endswith(".__strlen__")}


@given(st.lists(st.dictionaries(st.text(max_size=4), _json, max_size=4), max_size=5))
def test_any_json_hashes_and_the_index_stays_bounded(calls: list[Mapping[str, Any]]) -> None:
    bound = 3  # small enough for these calls to evict
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(read_index, "MAX_VALUES", bound)
        ix = ReadIndex()
        distinct: set[int] = set()
        for n, args in enumerate(calls):
            hashes = value_hashes(args)
            assert set(hashes) == _flatten_paths(args)
            ix.add(f"t.x{n}", hashes)
            distinct.update(x for hs in hashes.values() for x in hs)
            assert len(ix) == min(len(distinct), bound)
            assert ix.truncated == (len(distinct) > bound)
