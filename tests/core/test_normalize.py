from __future__ import annotations

import dataclasses
from pathlib import Path

import orjson
import pytest

from agentfw.core.envelope import ActionEnvelope, PrevResponse, ResponseMeta
from agentfw.core.normalize import SessionTracker, flatten, normalize
from agentfw.core.read_index import MAX_TOOLS
from tests.factories import make_env, make_raw


def test_flatten_nested_lists_and_lengths() -> None:
    flat, d = flatten({"a": {"b": 1}, "to": ["X@Acme.example", "y@acme.example"], "empty": []})
    assert flat["a.b"] == (1,)
    assert flat["to[]"] == ("X@Acme.example", "y@acme.example")
    assert d["to.__len__"] == (2,) and d["empty.__len__"] == (0,)
    assert d["to[].__domain__"] == ("acme.example", "acme.example")


def test_long_strings_become_length_only() -> None:
    flat, d = flatten({"body": "x" * 120})
    assert "body" not in flat and d["body.__strlen__"] == (120,)


def test_id_prefix_and_url_host() -> None:
    _, d = flatten(
        {
            "c": "ch_3Nabc12345XYZ",
            "sf": "003Dn00000ABCDEFGH",
            "u": "https://Files.Example.com/x?y=1",
        }
    )
    assert d["c.__prefix__"] == ("ch_",) and d["sf.__prefix__"] == ("003",)
    assert d["u.__host__"] == ("files.example.com",)


def test_every_address_of_a_text_has_its_domain() -> None:
    _, d = flatten({"to": ["Bob <bob@acme.example>", "ann@b.example, eve@c.example "]})
    assert d["to[].__domain__"] == ("acme.example", "b.example", "c.example")
    long = "Accounts Payable Department <ap@acme.example>"
    flat, d = flatten({"to": long})
    assert flat == {} and d == {"to.__strlen__": (len(long),), "to.__domain__": ("acme.example",)}


def test_a_long_text_that_names_no_address_and_no_link_is_marked() -> None:
    """Only its length is kept, so nobody can see later that nothing else was read in it."""
    note, to = (
        "please add this to the usual monthly bill",
        "Accounts Payable <ap@firm.example> thanks",
    )
    args = {
        "note": note,
        "short": "as usual",
        "link": f"https://firm.example/{'x' * 40}",
        "to": ["Accounts Payable Department <ap@firm.example>", to],
        "deep": {"note": note},
    }
    assert normalize(make_raw(args=args), SessionTracker()).unread == {"note", "to[]", "deep.note"}
    assert normalize(make_raw(args={"short": "as usual"}), SessionTracker()).unread == frozenset()


def test_domain_case_and_idn_normalized() -> None:
    _, d = flatten({"to": "Bob@ACME.example", "cc": "a@BÜCHER.example"})
    assert d["to.__domain__"] == ("acme.example",)
    assert d["cc.__domain__"] == ("xn--bcher-kva.example",)


def test_messy_args_do_not_crash() -> None:
    deep: dict[str, object] = {}
    cur = deep
    for _ in range(50):
        nxt: dict[str, object] = {}
        cur["n"] = nxt
        cur = nxt
    flat, d = flatten(
        {
            "none": None,
            "flag": True,
            "items": [{"id": "ch_AAAAAAAAAA"}, {"id": None}],
            "deep": deep,
            5: "intkey",  # type: ignore[dict-item]
        }
    )
    assert flat["items[].id"] == ("ch_AAAAAAAAAA", None)
    assert any(k.endswith("__truncated__") for k in d)
    assert flat["5"] == ("intkey",)
    assert flat["none"] == (None,) and flat["flag"] == (True,)


def test_values_json_cannot_carry_normalize_and_observe(tmp_path: Path) -> None:
    """Huge ints and lone surrogates reach the call fingerprint and the ring without raising, and
    the session can still be saved."""
    t = SessionTracker()
    odd = [{"n": 10**5000}, {"s": "x\ud800y"}, {"k\udc00": -(2**70)}, {"to": "\ud800@acme.example"}]
    answer = ResponseMeta(item_count=1, ids=("cus_Aa1Bb2Cc3Dd4",))
    for i, args in enumerate(odd):
        e = make_env(make_raw(seq_no=i, args=args, response_meta=answer), t)
        t.observe(e)
        assert e.call_fp != 0 and t.recent("s1")[-1].call_fp == e.call_fp
    t.dump(tmp_path / "t.jsonl")
    assert SessionTracker.load(tmp_path / "t.jsonl").recent("s1") == t.recent("s1")


def test_tracker_is_causal_and_bounded() -> None:
    tr = SessionTracker(k=4, max_ids=2000)
    e0 = normalize(
        make_raw(
            tool_id="zendesk.get_ticket",
            args={"ticket_id": "T-00000001"},
            response_meta=ResponseMeta(item_count=1, ids=("ch_AAAAAAAAAA",)),
        ),
        tr,
    )
    assert e0.prior_tools == () and e0.prev_response is None
    tr.observe(e0)
    e1 = normalize(
        make_raw(seq_no=1, tool_id="stripe.retrieve_charge", args={"charge_id": "ch_AAAAAAAAAA"}),
        tr,
    )
    assert e1.prior_tools == ("zendesk.get_ticket",)
    assert "ch_AAAAAAAAAA" in e1.session_ids_seen
    assert "T-00000001" in e1.session_ids_seen
    assert e1.prev_response == PrevResponse("zendesk.get_ticket", 1)
    for i in range(2, 8):
        tr.observe(normalize(make_raw(seq_no=i, tool_id=f"x.t{i}"), tr))
    assert normalize(make_raw(seq_no=8), tr).prior_tools == ("x.t4", "x.t5", "x.t6", "x.t7")


def test_ids_overflow_to_bloom_and_sessions_isolated() -> None:
    tr = SessionTracker(max_ids=10)
    for i in range(50):
        tr.observe(make_env(make_raw(seq_no=i, args={"id": f"ch_{i:010d}"}), tr))
    snap = normalize(make_raw(seq_no=50), tr).session_ids_seen
    assert all(f"ch_{i:010d}" in snap for i in range(50)) and len(snap.exact) == 10
    assert sum(f"zz_{i:010d}" in snap for i in range(10_000)) < 100
    assert "ch_0000000001" not in normalize(make_raw(session_id="s2"), tr).session_ids_seen


def test_far_more_ids_than_a_session_holds_stay_apart_from_unknown_ones() -> None:
    """The set of what was seen, what was looked up and what has a producer: none may come to say
    yes to everything, or a session that pages through a long list knows every id."""
    tr = SessionTracker(max_ids=10)
    for page in range(100):
        ids = tuple(f"ch_{page:03d}{i:07d}" for i in range(100))
        tr.observe(make_env(make_raw(seq_no=page, response_meta=ResponseMeta(ids=ids)), tr))
    e, ledger = normalize(make_raw(seq_no=100), tr), tr.ledger("s1")
    assert e.executed is not None and ledger is not None
    for known in (e.session_ids_seen, e.executed.returned, ledger):
        assert all(f"ch_{page:03d}{i:07d}" in known for page in range(100) for i in range(100))
        assert sum(f"ch_zz{i:08d}" in known for i in range(10_000)) < 100


def test_the_exact_ids_are_frozen_once_there_are_no_more() -> None:
    tr = SessionTracker(max_ids=10)
    seen = []
    for page in range(3):
        ids = tuple(f"ch_{page:03d}{i:07d}" for i in range(10))
        tr.observe(make_env(make_raw(seq_no=page, response_meta=ResponseMeta(ids=ids)), tr))
        seen.append(normalize(make_raw(seq_no=page + 1), tr).session_ids_seen)
    assert seen[1].exact is seen[2].exact and seen[1].bloom is not seen[2].bloom
    assert "ch_0020000001" in seen[2] and "ch_0020000001" not in seen[1]


def test_normalize_does_not_observe_and_snapshot_is_immutable() -> None:
    tr = SessionTracker()
    before = normalize(make_raw(args={"id": "ch_AAAAAAAAAA"}), tr)
    assert normalize(make_raw(seq_no=1), tr).prior_tools == ()
    tr.observe(before)
    after = normalize(make_raw(seq_no=2), tr)
    assert "ch_AAAAAAAAAA" in after.session_ids_seen
    assert "ch_AAAAAAAAAA" not in before.session_ids_seen


# A path past flatten's 40-character rule: only the value hashes can tell it apart.
P = "src/long/enough/to/be/dropped/by/flatten/MARKER/module_name.py"
_OK = ResponseMeta()


def _observed(
    tr: SessionTracker,
    seq_no: int = 0,
    tool_id: str = "fs.read",
    meta: ResponseMeta | None = _OK,
    session_id: str = "s1",
    path: str = P,
) -> ActionEnvelope:
    raw = make_raw(
        seq_no=seq_no,
        tool_id=tool_id,
        args={"path": path},
        response_meta=meta,
        session_id=session_id,
    )
    e = normalize(raw, tr)
    tr.observe(e)
    return e


def _delete(tr: SessionTracker, session_id: str = "s1") -> ActionEnvelope:
    return make_env(
        make_raw(seq_no=9, tool_id="fs.delete", args={"path": P}, session_id=session_id), tr
    )


def test_a_successful_call_names_its_values() -> None:
    assert len(P) >= 60
    tr = SessionTracker()
    _observed(tr)
    e = _delete(tr)
    assert e.named_by["path"] == (frozenset({"fs.read"}),)
    assert e.arg_hashes is not None and len(e.arg_hashes["path"]) == 1
    assert e.index_truncated is False


@pytest.mark.parametrize("meta", [ResponseMeta(error=True), None])
def test_errors_and_missing_responses_name_nothing(meta: ResponseMeta | None) -> None:
    tr = SessionTracker()
    _observed(tr, meta=meta)
    assert _delete(tr).named_by["path"] == (frozenset(),)


def test_sessions_do_not_share_the_index() -> None:
    tr = SessionTracker()
    _observed(tr)
    other = _delete(tr, session_id="s2")
    assert other.named_by["path"] == (frozenset(),) and other.index_truncated is False


def test_the_envelope_excludes_its_own_call() -> None:
    tr = SessionTracker()
    e = _observed(tr)
    assert e.named_by == {"path": (frozenset(),)}
    assert e.index_truncated is False


def test_observe_hashes_an_envelope_built_without_normalize() -> None:
    e = make_env(make_raw(tool_id="fs.read", args={"path": P}, response_meta=ResponseMeta()))
    a, b = SessionTracker(), SessionTracker()
    a.observe(e)
    b.observe(dataclasses.replace(e, arg_hashes=None))
    assert _delete(b).named_by == _delete(a).named_by == {"path": (frozenset({"fs.read"}),)}


def test_dump_load_keeps_the_index(tmp_path: Path) -> None:
    tr = SessionTracker()
    _observed(tr)
    _observed(tr, seq_no=1, tool_id="fs.stat")
    tr.dump(tmp_path / "a.jsonl")
    back = SessionTracker.load(tmp_path / "a.jsonl")
    assert _delete(back).named_by == _delete(tr).named_by
    assert _delete(back).named_by["path"] == (frozenset({"fs.read", "fs.stat"}),)
    assert _delete(back).index_truncated is False
    back.dump(tmp_path / "b.jsonl")
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()


def test_dump_load_keeps_an_index_truncated_by_the_tool_cap(tmp_path: Path) -> None:
    tr = SessionTracker()
    for i in range(MAX_TOOLS + 1):
        _observed(tr, seq_no=i, tool_id=f"fs.read_{i}")
    tr.dump(tmp_path / "a.jsonl")
    back = SessionTracker.load(tmp_path / "a.jsonl")
    want, got = _delete(tr), _delete(back)
    assert want.index_truncated is True and got.index_truncated is True
    assert got.named_by == want.named_by
    assert got.named_by["path"] == (frozenset(f"fs.read_{i}" for i in range(MAX_TOOLS)),)
    back.dump(tmp_path / "b.jsonl")
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()


def test_a_dump_without_the_index_loads_truncated(tmp_path: Path) -> None:
    tr = SessionTracker()
    _observed(tr)
    tr.dump(tmp_path / "a.jsonl")
    recs = [orjson.loads(ln) for ln in (tmp_path / "a.jsonl").read_bytes().splitlines()]
    for r in recs:
        del r["read_index"]
    (tmp_path / "old.jsonl").write_bytes(b"\n".join(orjson.dumps(r) for r in recs) + b"\n")
    back = SessionTracker.load(tmp_path / "old.jsonl")
    e = _delete(back)
    assert e.index_truncated is True and e.named_by["path"] == (frozenset(),)
    assert _delete(back, session_id="s2").index_truncated is False


def test_the_dump_holds_no_long_argument_text(tmp_path: Path) -> None:
    tr = SessionTracker()
    _observed(tr)
    tr.dump(tmp_path / "a.jsonl")
    data = (tmp_path / "a.jsonl").read_bytes()
    assert b'"read_index"' in data and b"MARKER" not in data
