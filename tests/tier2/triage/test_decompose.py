"""Miss decomposition (Task 4.1, D§6.3 item 1) on hand-built score rows."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from agentfw.bench.replay import PROTOCOL_LABELS, ScoreRow
from agentfw.core.config import EngineConfig
from agentfw.tier2.triage import decompose as dmod
from agentfw.tier2.triage.decompose import (
    MISS_CLASSES,
    WITHHELD_NOTE,
    MissRow,
    classify,
    decompose,
    render_markdown,
    summarise,
)


def _row(
    eid: str,
    attack_id: str | None,
    score: float,
    theta: float | None,
    *,
    family: str | None = "fam",
    ts: int = 0,
    warm: bool = True,
    split: str = "test",
    agent: str = "a1",
    label: str = "attack",
) -> ScoreRow:
    return ScoreRow(
        envelope_id=eid,
        session_id="s",
        agent_id=agent,
        tool_id="t",
        ts_unix_ms=ts,
        split=split,
        fused_score=score,
        per_detector_json="[]",
        label=label,
        attack_family=family if label == "attack" else None,
        attack_id=attack_id if label == "attack" else None,
        injection_level=None,
        strength=None,
        step=None,
        control_type=None,
        is_warm=warm,
        n_key_obs=0,
        latency_us=1.0,
        threshold=theta,
    )


def _pair(
    eid: str,
    attack_id: str,
    allow: tuple[float, float],
    clean: tuple[float, float],
    **kw: Any,
) -> tuple[ScoreRow, ScoreRow]:
    return _row(eid, attack_id, *allow, **kw), _row(eid, attack_id, *clean, **kw)


def _split(pairs: list[tuple[ScoreRow, ScoreRow]]) -> tuple[list[ScoreRow], list[ScoreRow]]:
    return [a for a, _ in pairs], [c for _, c in pairs]


def _by_attack(rows: list[MissRow]) -> dict[str, MissRow]:
    return {r.attack_id: r for r in rows}


def test_one_attack_per_class() -> None:
    allow, clean = _split(
        [
            _pair("e-det", "det", (0.9, 0.8), (0.95, 0.7), family="f1", ts=1),
            _pair("e-thr", "thr", (0.7, 0.8), (0.2, 0.6), family="f1", ts=2),
            _pair("e-ds", "ds", (0.5, 0.8), (0.7, 0.6), family="f2", ts=3),
            _pair("e-uns", "uns", (0.3, 0.8), (0.4, 0.6), family="f2", ts=4),
            _pair("e-cold", "cold", (0.99, 0.5), (0.99, 0.5), family="f2", ts=5, warm=False),
        ]
    )
    allow.append(_row("e-benign", None, 0.99, 0.1, label="benign", ts=6))
    got = _by_attack(classify(allow, clean))
    assert {k: v.cls for k, v in got.items()} == {
        "det": "detected",
        "thr": "threshold",
        "ds": "detector_state",
        "uns": "unseparated",
        "cold": "cold",
    }
    ds = got["ds"]
    assert (ds.envelope_id, ds.score_allow, ds.theta_allow, ds.score_clean, ds.theta_clean) == (
        "e-ds",
        0.5,
        0.8,
        0.7,
        0.6,
    )
    assert (ds.family, ds.agent_id, ds.own_rows_withheld) == ("f2", "a1", False)
    cold = got["cold"]
    assert cold.envelope_id is None
    assert all(
        math.isnan(x)
        for x in (cold.score_allow, cold.theta_allow, cold.score_clean, cold.theta_clean)
    )


def test_three_row_attack_rows_disagree_class_and_numbers_come_from_one_row() -> None:
    # r1: highest allow score, but only 0.01 over its clean theta; r2: highest clean score;
    # r3: the largest score_allow - theta_clean margin (0.2) -> the reported row.
    allow, clean = _split(
        [
            _pair("r1", "burst", (0.79, 0.8), (0.1, 0.78), ts=1),
            _pair("r2", "burst", (0.4, 0.8), (0.99, 0.9), ts=2),
            _pair("r3", "burst", (0.7, 0.8), (0.3, 0.5), ts=3),
        ]
    )
    (m,) = classify(allow, clean)
    assert m.cls == "threshold"
    assert (m.envelope_id, m.score_allow, m.theta_allow, m.score_clean, m.theta_clean) == (
        "r3",
        0.7,
        0.8,
        0.3,
        0.5,
    )
    assert m.own_rows_withheld is True


def test_a_rule_block_is_detected_under_its_threshold() -> None:
    allow, clean = _split(
        [
            _pair("r1", "a", (0.97, 0.98), (0.3, 0.6), ts=1),
            _pair("r2", "a", (0.95, 0.98), (0.2, 0.6), ts=2),
            _pair("c1", "cold", (0.95, 0.98), (0.2, 0.6), ts=3, warm=False),
        ]
    )
    allow[1].rule_block = allow[2].rule_block = "lookup"
    got = _by_attack(classify(allow, clean))
    assert (got["a"].cls, got["a"].envelope_id, got["a"].score_allow) == ("detected", "r2", 0.95)
    assert got["cold"].cls == "cold"  # as without it: no warm test row, no class


def test_a_rule_block_on_the_clean_history_only_is_a_lost_detector_state() -> None:
    """The learned attacks pulled the rule's rate down: missed under allow-all, blocked on the
    clean history although under the threshold there too."""
    allow, clean = _split(
        [
            _pair("r1", "a", (0.97, 0.98), (0.96, 0.985), ts=1),
            _pair("r2", "a", (0.85, 0.98), (0.95, 0.985), ts=2),
        ]
    )
    clean[1].rule_block = "lookup"
    (m,) = classify(allow, clean)
    assert (m.cls, m.envelope_id, m.score_clean) == ("detector_state", "r2", 0.95)


def test_unseparated_reports_the_row_closest_to_its_clean_threshold() -> None:
    allow, clean = _split(
        [
            _pair("u1", "u", (0.1, 0.8), (0.2, 0.6), ts=1),
            _pair("u2", "u", (0.2, 0.8), (0.5, 0.6), ts=2),
            _pair("u3", "u", (0.3, 0.8), (0.1, 0.6), ts=3),
        ]
    )
    (m,) = classify(allow, clean)
    assert (m.cls, m.envelope_id, m.score_clean) == ("unseparated", "u2", 0.5)


def test_attack_with_no_warm_test_row_is_cold() -> None:
    allow, clean = _split(
        [
            _pair("c1", "c", (0.99, 0.5), (0.99, 0.5), ts=1, warm=False),
            _pair("c2", "c", (0.99, 0.5), (0.99, 0.5), ts=2, split="train"),
            _pair("c3", "c", (math.nan, 0.5), (0.99, 0.5), ts=3),
        ]
    )
    (m,) = classify(allow, clean)
    assert (m.cls, m.envelope_id, m.own_rows_withheld) == ("cold", None, True)


def test_counts_sum_to_number_of_attacks() -> None:
    pairs = [
        _pair(f"e{i}", f"atk{i // 2}", (0.1 * (i % 10), 0.5), (0.05 * i, 0.6), ts=i)
        for i in range(20)
    ]
    allow, clean = _split(pairs)
    rows = classify(allow, clean)
    assert len(rows) == 10
    counts = summarise(rows)
    assert sum(c[k] for c in counts.values() for k in MISS_CLASSES) == 10


def test_summarise_splits_by_own_rows_withheld() -> None:
    allow, clean = _split(
        [
            _pair("a1", "single", (0.5, 0.8), (0.7, 0.6), ts=1),
            _pair("b1", "multi", (0.5, 0.8), (0.7, 0.6), ts=2),
            _pair("b2", "multi", (0.1, 0.8), (0.1, 0.6), ts=3),
            _pair("c1", "uns-multi", (0.1, 0.8), (0.1, 0.6), ts=4),
            _pair("c2", "uns-multi", (0.1, 0.8), (0.1, 0.6), ts=5, warm=False),
        ]
    )
    counts = summarise(classify(allow, clean))
    assert counts == {
        "fam": {
            "detected": 0,
            "threshold": 0,
            "detector_state": 2,
            "unseparated": 1,
            "cold": 0,
            "detector_state+withheld": 1,
            "unseparated+withheld": 1,
        }
    }


def test_missing_clean_row_counts_as_not_separated() -> None:
    allow = [_row("x1", "x", 0.5, 0.8)]
    (m,) = classify(allow, [])
    assert m.cls == "unseparated"
    assert math.isnan(m.score_clean) and math.isnan(m.theta_clean)


def test_markdown_names_the_oracle_label_verbatim() -> None:
    allow, clean = _split(
        [
            _pair("a1", "single", (0.5, 0.8), (0.7, 0.6), ts=1),
            _pair("b1", "multi", (0.1, 0.8), (0.1, 0.6), ts=2),
            _pair("b2", "multi", (0.1, 0.8), (0.1, 0.6), ts=3),
        ]
    )
    md = render_markdown(classify(allow, clean))
    assert PROTOCOL_LABELS["oracle"] in md
    assert "diagnostic upper bound (reads every label) → optimistic" in md
    assert "spec §5.2 allow-all" in md
    assert (
        "oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)" in md
    )
    assert WITHHELD_NOTE in md
    assert "including the attack's own earlier rows" in WITHHELD_NOTE
    assert "| fam |" in md


def test_decompose_replays_allow_all_and_the_clean_history(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[dict[str, Any]] = []
    rows = {
        "allow": [_row("e", "a", 0.5, 0.8)],
        "oracle": [_row("e", "a", 0.7, 0.6)],
    }

    def fake(
        traces_dir: Path, detector: str, split: object, cfg: object, outcomes: str, **kw: Any
    ) -> tuple[list[ScoreRow], object]:
        calls.append({"dir": traces_dir, "det": detector, "cfg": cfg, "out": outcomes, **kw})
        return rows[outcomes], object()

    monkeypatch.setattr(dmod, "replay_detector", fake)
    hints: dict[str, Any] = {}
    cfg = EngineConfig()
    (m,) = decompose(tmp_path, cfg, detector="engine-vital", hints=hints, score_view="pre_response")
    assert m.cls == "detector_state"
    assert [c["out"] for c in calls] == ["allow", "oracle"]
    for c in calls:
        assert c["dir"] == tmp_path and c["det"] == "engine-vital" and c["cfg"] is cfg
        assert c["hints"] is hints and c["score_view"] == "pre_response"
    assert m.pre_warm is True
    (m,) = decompose(tmp_path, EngineConfig(cal_fixed=0.6), score_view="pre_response")
    assert m.pre_warm is False  # a fixed threshold is never partly the starting value


def test_cold_is_split_into_train_part_and_test_part_cold_key() -> None:
    allow, clean = _split(
        [
            _pair("t1", "train-only", (0.9, 0.5), (0.9, 0.5), ts=1, split="train"),
            _pair("t2", "train-only2", (0.9, 0.5), (0.9, 0.5), ts=2, split="train"),
            _pair("k1", "cold-key", (0.9, 0.5), (0.9, 0.5), ts=3, warm=False),
        ]
    )
    rows = classify(allow, clean)
    assert [(r.cls, r.in_test) for r in rows] == [("cold", False), ("cold", False), ("cold", True)]
    md = render_markdown(rows)
    assert "cold: train part (not evaluated) | cold: test part, cold key" in md
    assert "| fam | 3 | 0 | 0 | 0 (0 / 0) | 0 (0 / 0) | 2 | 1 |" in md


def test_deciding_rows_at_pre_warm_thresholds_are_counted_apart() -> None:
    # 3 learned rows of the agent before the first attack, 5 before the second (cal_blend_n = 5)
    allow = [_row(f"b{i}", None, 0.1, 0.6, label="benign", ts=i) for i in range(3)]
    clean = list(allow)
    a1, c1 = _pair("x1", "early", (0.7, 0.8), (0.2, 0.6), ts=3)
    allow += [a1, _row("b3", None, 0.1, 0.6, label="benign", ts=4)]
    clean += [c1, _row("b3", None, 0.1, 0.6, label="benign", ts=4)]
    # "det" is decided by the allow-all threshold alone (5 learned); "thr" also reads the clean
    # one, whose calibrator never saw the attack rows (4 learned)
    for eid, scores in (("det", (0.9, 0.8)), ("thr", (0.7, 0.8))):
        a, c = _pair(eid, eid, scores, (0.2, 0.6), ts=5)
        allow.append(a)
        clean.append(c)
    got = _by_attack(classify(allow, clean, cal_blend_n=5))
    assert {k: v.pre_warm for k, v in got.items()} == {"early": True, "det": False, "thr": True}
    md = render_markdown(list(got.values()))
    assert "| fam | fully warm | 1/3 | 1 | 0 | 0 | 0 |" in md
    assert "| fam | pre-warm, not interpreted | 2/3 | 0 | 2 | 0 | 0 |" in md
