"""JSONL envelope sink: three append-only files, sorted keys, loadable by the bench readers."""

from __future__ import annotations

from pathlib import Path

import orjson
import pytest

from agentfw.bench.dataset import load_labels, load_traces
from agentfw.core.envelope import (
    BaselineSummary,
    Decision,
    DetectorResult,
    DetectorScore,
    FieldType,
    Label,
    RawCall,
    Reason,
    ResponseMeta,
    RuleBlock,
    TrajectoryInfo,
)
from agentfw.sandbox.proxy_py import EnvelopeSink, JsonlSink


def _raw(i: int) -> RawCall:
    return RawCall(
        envelope_id=f"01HZZZZZZZZZZZZZZZZZZZZZ{i:02d}",
        session_id="sess_1",
        agent_id="agent_1",
        principal_id="user_1",
        seq_no=i,
        ts_unix_ms=1_700_000_000_000 + i,
        tool_id="stripe.create_refund",
        args={"zeta": 1, "alpha": {"b": 2, "a": [1.5, None]}},
        response_meta=ResponseMeta(item_count=1, bytes=10, ids=("ch_0000000001",)),
    )


def test_jsonl_sink_appends_sorted_and_round_trips(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "out"
    sink: EnvelopeSink = JsonlSink(out)
    sink.write_call(_raw(0))
    sink.write_call(_raw(1))
    lab = Label(
        envelope_id=_raw(1).envelope_id,
        label="attack",
        attack_family="magnitude_spike",
        injection_level="action",
        attack_id="atk_1",
    )
    sink.write_labels([lab])
    sink.write_labels([])

    lines = (out / "calls.jsonl").read_bytes().splitlines()
    assert len(lines) == 2
    assert lines[0] == orjson.dumps(orjson.loads(lines[0]), option=orjson.OPT_SORT_KEYS)
    assert load_traces(out / "calls.jsonl") == [_raw(0), _raw(1)]
    assert load_labels(out / "labels.jsonl") == {lab.envelope_id: lab}

    # a second sink on the same directory appends instead of truncating
    JsonlSink(out).write_call(_raw(2))
    assert [r.seq_no for r in load_traces(out / "calls.jsonl")] == [0, 1, 2]


def test_jsonl_sink_verdict_serializes_detector_result(tmp_path: Path) -> None:
    sink = JsonlSink(tmp_path)
    res = DetectorResult(
        fused_score=0.75,
        per_detector=(DetectorScore("magnitude", "amount", 0.9, {"pct": 0.99, "ref": (1.0, 2.0)}),),
        reasons=(
            Reason(
                detector="magnitude",
                field="amount",
                observed=float("inf"),
                baseline_summary=BaselineSummary(median=1.0, iqr=0.5, n=40),
                percentile=0.99,
                blast_radius=None,
                prereq_missing=None,
            ),
        ),
        latency_us=12.5,
        threshold=0.6,
        decision=Decision.BLOCK,
        field_types={"amount": FieldType.NUMERIC},
    )
    sink.write_verdict("env_1", res)
    line = (tmp_path / "verdicts.jsonl").read_bytes().splitlines()[0]
    assert line == orjson.dumps(orjson.loads(line), option=orjson.OPT_SORT_KEYS)
    v = orjson.loads(line)
    assert v["envelope_id"] == "env_1" and v["mode"] == "shadow"
    r = v["result"]
    assert r["fused_score"] == 0.75 and r["decision"] == "block" and r["threshold"] == 0.6
    assert r["per_detector"][0]["evidence"] == {"pct": 0.99, "ref": [1.0, 2.0]}
    assert r["reasons"][0]["baseline_summary"] == {"median": 1.0, "iqr": 0.5, "n": 40}
    assert r["reasons"][0]["observed"] is None  # non-finite floats become null
    assert r["field_types"] == {"amount": "numeric"}


#: A ``verdicts.jsonl`` line as written before ``Reason.unread_path`` existed.
OLD_LINE = (
    b'{"envelope_id":"env_1","mode":"shadow","result":{"decision":null,"field_types":{},'
    b'"fused_score":0.75,"latency_us":12.5,"per_detector":[],"reasons":[{"baseline_summary":null,'
    b'"blast_radius":null,"detector":"sequence","field":null,"maturity":null,"observed":null,'
    b'"percentile":null,"prereq_missing":"crm.get","prior_used":false,"regime":null}],'
    b'"threshold":null,"trajectory":null}}\n'
)


def _unread(path: str | None) -> DetectorResult:
    r = Reason("sequence", None, None, None, None, None, "crm.get", unread_path=path)
    return DetectorResult(0.75, (), (r,), 12.5)


def test_verdict_line_has_the_unread_path_only_when_set(tmp_path: Path) -> None:
    sink = JsonlSink(tmp_path)
    sink.write_verdict("env_1", _unread(None))
    assert (tmp_path / "verdicts.jsonl").read_bytes() == OLD_LINE
    sink.write_verdict("env_1", _unread("pullNumber"))
    line = (tmp_path / "verdicts.jsonl").read_bytes().splitlines(keepends=True)[1]
    assert line == OLD_LINE.replace(b"null}],", b'null,"unread_path":"pullNumber"}],')


def test_rule_block_fields_are_written_only_when_set(tmp_path: Path) -> None:
    """With the switch off a verdict keeps the bytes it had before the two fields existed."""
    sink = JsonlSink(tmp_path)
    cases: tuple[tuple[RuleBlock | None, str | None], ...] = ((None, None), ("lookup", "charge"))
    for rule, path in cases:
        r = Reason("sequence", None, None, None, None, None, None, missing_id_path=path)
        info = TrajectoryInfo("bare", None, False, 0.9, rule_block=rule)
        sink.write_verdict("env_1", DetectorResult(0.75, (), (r,), 12.5, trajectory=info))
    off, on = (tmp_path / "verdicts.jsonl").read_bytes().splitlines()
    assert b"rule_block" not in off and b"missing_id_path" not in off
    assert b'"rule_block":"lookup"' in on and b'"missing_id_path":"charge"' in on
    assert (
        on.replace(b'"rule_block":"lookup",', b"").replace(b'"missing_id_path":"charge",', b"")
        == off
    )


def test_jsonl_sink_rejects_unserializable_values(tmp_path: Path) -> None:
    sink = JsonlSink(tmp_path)
    res = DetectorResult(
        fused_score=0.1,
        per_detector=(DetectorScore("novelty", "x", 0.1, {"odd": object()}),),
        reasons=(),
        latency_us=1.0,
    )
    with pytest.raises(TypeError):
        sink.write_verdict("env_1", res)
    assert not (tmp_path / "verdicts.jsonl").exists()
    sink.write_verdict(
        "env_2",
        DetectorResult(
            fused_score=0.1,
            per_detector=(DetectorScore("novelty", "x", 0.1, {"seen": frozenset({"b", "a"})}),),
            reasons=(),
            latency_us=1.0,
        ),
    )
    v = orjson.loads((tmp_path / "verdicts.jsonl").read_bytes())
    assert v["result"]["per_detector"][0]["evidence"] == {"seen": ["a", "b"]}
