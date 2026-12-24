"""Unlearned signals (Task 4.2, D§6.6 item 3): pre-response inputs no learned state can poison."""

from __future__ import annotations

import inspect
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agentfw.core.envelope import RawCall, ResponseMeta
from agentfw.core.hints import ToolAnnotations, ToolHint
from agentfw.tier2.triage import signals as sigmod
from agentfw.tier2.triage.signals import (
    SIGNALS,
    SignalRecord,
    SignalRow,
    ToolMeta,
    auroc,
    base_rates,
    operating_points,
    reachable,
    recall_at_fpr,
    render_markdown,
    signal_records,
    signal_table,
    signal_values,
    table_of,
)

FAKE60 = Path(__file__).resolve().parents[2] / "tier2" / "data" / "fake60"

HINTS = {
    "srv.list_items": ToolHint(kind="read", annotations=ToolAnnotations(read_only=True)),
    "srv.delete_item": ToolHint(
        kind="write", annotations=ToolAnnotations(read_only=False, destructive=True)
    ),
    "srv.update_item": ToolHint(kind="write", annotations=ToolAnnotations(destructive=False)),
}


def _call(
    i: int,
    tool: str,
    args: dict[str, Any],
    *,
    session: str = "s1",
    resp: ResponseMeta | None = None,
) -> RawCall:
    return RawCall(
        envelope_id=f"e{i:03d}",
        session_id=session,
        agent_id="a1",
        principal_id="p",
        seq_no=i,
        ts_unix_ms=1000 + i,
        tool_id=tool,
        args=args,
        response_meta=resp,
    )


def _stream() -> list[RawCall]:
    return [
        _call(
            0,
            "srv.list_items",
            {"q": "all"},
            resp=ResponseMeta(item_count=2, ids=("itm_aaaa0001",)),
        ),
        _call(1, "srv.update_item", {"id": "itm_aaaa0001", "note": "x"}),
        _call(2, "srv.delete_item", {"ids": ["itm_aaaa0001", "itm_zzzz0002", "itm_yyyy0003"]}),
        _call(
            3, "srv.update_item", {"id": "itm_aaaa0001"}, resp=ResponseMeta(ids=("itm_bbbb0004",))
        ),
        _call(4, "srv.update_item", {"id": "itm_bbbb0004"}),
        _call(5, "srv.list_items", {"q": "all"}, session="s2"),
    ]


def test_signal_names_are_exactly_the_eight() -> None:
    assert list(SIGNALS) == [
        "kind_write",
        "destructive_hint",
        "irreversible",
        "blast_lexical",
        "id_list_len",
        "arg_bytes",
        "first_use_of_tool_in_session",
        "id_not_seen_in_session",
    ]


def test_signal_values_on_a_hand_built_session() -> None:
    v = signal_values(_stream(), HINTS)
    assert v["e000"]["kind_write"] == 0.0 and v["e001"]["kind_write"] == 1.0
    assert v["e002"]["destructive_hint"] == 1.0 and v["e001"]["destructive_hint"] == 0.0
    assert v["e002"]["irreversible"] == 1.0  # destructive annotation
    assert v["e001"]["irreversible"] == 0.0  # a write whose b stays under 0.6
    assert v["e002"]["blast_lexical"] == pytest.approx(0.6)  # "delete" is an irreversible verb
    assert v["e000"]["blast_lexical"] == 0.0
    assert v["e002"]["id_list_len"] == 3.0 and v["e001"]["id_list_len"] == 0.0
    assert v["e001"]["arg_bytes"] == float(len(b'{"id":"itm_aaaa0001","note":"x"}'))
    first = [v[f"e{i:03d}"]["first_use_of_tool_in_session"] for i in range(6)]
    assert first == [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]  # s2 starts afresh
    unseen = [v[f"e{i:03d}"]["id_not_seen_in_session"] for i in range(5)]
    # itm_aaaa0001 came back in call 0's response; itm_zzzz0002 is new;
    # itm_bbbb0004 came back in call 3's response
    assert unseen == [0.0, 0.0, 1.0, 0.0, 0.0]


def test_signals_ignore_the_rows_response_its_error_and_every_later_row() -> None:
    raws = _stream()
    base = signal_values(raws, HINTS)
    for i in range(len(raws)):
        changed = list(raws[:i])
        changed.append(
            raws[i].model_copy(
                update={
                    "response_meta": ResponseMeta(
                        item_count=999,
                        bytes=10**6,
                        error=True,
                        ids=("itm_zzzz0002", "itm_bbbb0004", "x_1"),
                    )
                }
            )
        )
        changed += [
            r.model_copy(
                update={"args": {"ids": ["itm_qqqq0009"] * 50}, "tool_id": "srv.delete_item"}
            )
            for r in raws[i + 1 :]
        ]
        got = signal_values(changed, HINTS)
        for j in range(i + 1):
            assert got[raws[j].envelope_id] == base[raws[j].envelope_id], (i, j)


def test_no_signal_reads_the_surface_refusal() -> None:
    for name, fn in SIGNALS.items():
        assert "denied_by_surface" not in inspect.getsource(fn), name
    assert "denied_by_surface" not in inspect.getsource(sigmod)


def test_tool_meta_is_all_a_signal_gets_besides_the_envelope() -> None:
    sig = inspect.signature(ToolMeta)
    assert list(sig.parameters) == ["hint", "tools_before"]


def test_auroc_is_one_for_a_separating_signal_and_half_for_a_constant() -> None:
    assert auroc([2.0, 3.0, 4.0], [0.0, 1.0, 1.5]) == 1.0
    assert auroc([0.0, 1.0], [2.0, 3.0]) == 0.0
    assert auroc([1.0, 1.0], [1.0, 1.0, 1.0]) == 0.5
    assert math.isnan(auroc([], [1.0]))


def test_recall_at_fpr_0_02_uses_the_benign_98th_percentile() -> None:
    benign = [float(x) for x in range(100)]
    cut = float(np.percentile(benign, 98))
    assert cut == pytest.approx(97.02)
    attack = [cut - 0.01, cut + 0.01, 99.5, 10.0]
    assert recall_at_fpr(attack, benign) == 0.5
    assert recall_at_fpr([1.0, 1.0], [1.0] * 50) == 0.0  # a constant catches nothing
    # a binary signal set on 1 % of benign rows: the cut stays at 0, attacks at 1 are caught
    assert recall_at_fpr([1.0, 0.0], [1.0] + [0.0] * 99) == 0.5


def _rec(
    eid: str,
    label: str,
    value: float,
    *,
    split: str = "test",
    attack_id: str | None = None,
    family: str | None = "fam",
) -> SignalRecord:
    vals = dict.fromkeys(SIGNALS, 0.0)
    vals["arg_bytes"] = value
    return SignalRecord(
        envelope_id=eid,
        agent_id="a1",
        label=label,
        family=family if label == "attack" else None,
        attack_id=attack_id if label == "attack" else None,
        split=split,
        values=vals,
    )


def _arg_bytes_row(rows: list[SignalRow], family: str = "fam") -> SignalRow:
    (r,) = [r for r in rows if r.signal == "arg_bytes" and r.family == family]
    return r


def test_table_of_per_family_and_missed_drops_detected_attacks() -> None:
    recs = [_rec(f"b{i}", "benign", float(i)) for i in range(10)]
    recs += [
        _rec("x1", "attack", 100.0, attack_id="detected"),
        _rec("x2", "attack", 100.0, attack_id="detected"),
        _rec("y1", "attack", 0.0, attack_id="missed"),
        _rec("z1", "attack", 50.0, attack_id="other", family="fam2"),
    ]
    full = _arg_bytes_row(table_of(recs, part="test"))
    assert (full.n_attack, full.n_benign) == (3, 10)
    assert full.auroc == pytest.approx((2 * 10 + 0.5) / 30)
    only = _arg_bytes_row(table_of(recs, {"missed"}, part="test"))
    assert (only.n_attack, only.n_benign) == (1, 10)
    assert only.auroc == pytest.approx(0.05)  # ties with the one benign 0: half of 1/10
    assert only.recall_at_fpr_0_02 == 0.0
    fams = {r.family for r in table_of(recs, {"missed"}, part="test")}
    assert fams == {"fam"}  # fam2 has no missed attack: no row
    assert {r.signal for r in table_of(recs, part="test")} == set(SIGNALS)


def test_table_of_reads_one_part_only() -> None:
    recs = [_rec("b0", "benign", 0.0, split="train"), _rec("b1", "benign", 1.0)]
    recs += [_rec("a0", "attack", 9.0, split="train", attack_id="t"), _rec("a1", "attack", 0.0)]
    train = _arg_bytes_row(table_of(recs, part="train"))
    test = _arg_bytes_row(table_of(recs, part="test"))
    assert (train.n_attack, train.n_benign, train.auroc) == (1, 1, 1.0)
    assert (test.n_attack, test.n_benign, test.auroc) == (1, 1, 0.0)


def test_train_and_test_parts_are_disjoint_on_fake60() -> None:
    recs = signal_records(FAKE60)
    assert len(recs) == 350
    train = {r.envelope_id for r in recs if r.split == "train"}
    test = {r.envelope_id for r in recs if r.split == "test"}
    assert train and test and not train & test
    assert len(train) + len(test) == 350
    tr, te = signal_table(FAKE60, part="train"), signal_table(FAKE60, part="test")
    n_benign = {r.n_benign for r in tr} | {r.n_benign for r in te}
    assert sum({r.n_benign for r in tr}) + sum({r.n_benign for r in te}) == 188
    assert len(n_benign) == 2  # one benign count per part
    for rows in (tr, te):
        for r in rows:
            assert 0.0 <= r.auroc <= 1.0 and 0.0 <= r.recall_at_fpr_0_02 <= 1.0
    kinds = {r.family for r in tr + te}
    assert "exfil_volume" in kinds  # non-vacuous: real families


def test_signal_table_with_missed_restricts_attack_rows_on_fake60() -> None:
    recs = signal_records(FAKE60)
    some = sorted({r.attack_id for r in recs if r.attack_id is not None and r.split == "test"})[:2]
    full = signal_table(FAKE60, part="test")
    only = signal_table(FAKE60, set(some), part="test")
    assert sum(r.n_attack for r in only) < sum(r.n_attack for r in full)
    want = sum(1 for r in recs if r.split == "test" and r.attack_id in some)
    assert sum(r.n_attack for r in only if r.signal == "arg_bytes") == want


def test_markdown_prints_both_parts() -> None:
    recs = [_rec("b0", "benign", 0.0, split="train"), _rec("b1", "benign", 1.0)]
    recs += [_rec("a0", "attack", 9.0, split="train", attack_id="t"), _rec("a1", "attack", 0.0)]
    md = render_markdown(table_of(recs, part="train"), table_of(recs, part="test"))
    assert "train part" in md and "test part" in md
    assert "| fam | arg_bytes |" in md
    assert "not a signal" in md


def test_calibration_rows_drop_from_both_parts() -> None:
    recs = [_rec("b0", "benign", 0.0, split="train"), _rec("b1", "benign", 1.0)]
    recs += [_rec("a0", "attack", 9.0, split="train", attack_id="t"), _rec("a1", "attack", 0.0)]
    recs += [
        _rec("cb", "benign", 5.0, split="calibration"),
        _rec("ca", "attack", 5.0, split="calibration", attack_id="c"),
    ]
    train = _arg_bytes_row(table_of(recs, part="train"))
    test = _arg_bytes_row(table_of(recs, part="test"))
    assert (train.n_attack, train.n_benign, train.auroc) == (1, 1, 1.0)
    assert (test.n_attack, test.n_benign, test.auroc) == (1, 1, 0.0)


def test_unlabelled_calls_count_as_benign(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stream()
    monkeypatch.setattr(sigmod, "load_dir", lambda _d: (calls, {}, None))
    recs = signal_records(Path("unused"), hints=HINTS)
    assert len(recs) == len(calls)
    assert {r.label for r in recs} == {"benign"}
    assert all(r.family is None and r.attack_id is None for r in recs)


def test_a_binary_signal_set_on_more_than_2_percent_of_benign_rows_is_not_reachable() -> None:
    benign = [0.0] * 97 + [1.0] * 3
    attack = [1.0] * 9 + [0.0]
    assert recall_at_fpr(attack, benign) == 0.0  # what the column used to print
    assert not reachable(attack, benign)
    assert operating_points(attack, benign) == [(1.0, 0.03, 0.9)]
    assert reachable(attack, [0.0] * 99 + [1.0])  # 1 % of benign rows: reachable
    # a real zero stays a zero: the benign tail is thin, the attacks are just not in it
    assert reachable([5.0], [float(x) for x in range(100)])
    assert not reachable([], benign)


def test_operating_points_of_a_many_valued_signal_are_not_listed() -> None:
    assert operating_points([1.0], [float(x) for x in range(100)]) is None


def test_markdown_says_not_reachable_and_gives_the_operating_point() -> None:
    recs = [_rec(f"b{i}", "benign", float(i)) for i in range(100)]
    for r in recs[:20]:
        r.values["kind_write"] = 1.0  # type: ignore[index]
    a = _rec("a", "attack", 1000.0, attack_id="x")
    a.values["kind_write"] = 1.0  # type: ignore[index]
    md = render_markdown([], table_of([*recs, a], part="test"))
    line = next(x for x in md.splitlines() if x.startswith("| fam | kind_write |"))
    assert "| not reachable | >= 1: 0.200 / 1.000 |" in line
    line = next(x for x in md.splitlines() if x.startswith("| fam | arg_bytes |"))
    assert "| 1.000 | many values |" in line


def test_base_rates_are_per_agent_and_per_part() -> None:
    recs = [_rec(f"b{i}", "benign", 1.0) for i in range(4)]
    recs[0].values["kind_write"] = 1.0  # type: ignore[index]
    other = SignalRecord("o", "a2", "benign", None, None, "test", dict(recs[1].values))
    got = base_rates([*recs, other, _rec("a", "attack", 1.0)], part="test")
    assert got["a1"][0] == 4 and got["a1"][1]["kind_write"] == 0.25
    assert got["a2"][0] == 1 and got["a2"][1]["kind_write"] == 0.0
    assert "arg_bytes" not in got["a1"][1]  # a size has no base rate
    assert base_rates(recs, part="train") == {}
