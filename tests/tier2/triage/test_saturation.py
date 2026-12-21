"""Per-agent threshold saturation (Task 4.2, D§6.6 item 2) on hand-built score rows."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from agentfw.bench.replay import ScoreRow
from agentfw.core.config import EngineConfig
from agentfw.tier2.triage import saturation as smod
from agentfw.tier2.triage.saturation import (
    PRE_WARM_N,
    AgentThetaStats,
    render_markdown,
    saturation,
    saturation_of,
)


def _row(
    i: int,
    theta: float | None,
    *,
    attack: bool = False,
    agent: str = "a1",
    score: float = 0.5,
    decision: str | None = "allow",
) -> ScoreRow:
    return ScoreRow(
        envelope_id=f"e{i:05d}",
        session_id="s",
        agent_id=agent,
        tool_id="t",
        ts_unix_ms=i,
        split="train",
        fused_score=score,
        per_detector_json="[]",
        label="attack" if attack else "benign",
        attack_family="fam" if attack else None,
        attack_id=f"atk{i}" if attack else None,
        injection_level=None,
        strength=None,
        step=None,
        control_type=None,
        is_warm=True,
        n_key_obs=i,
        latency_us=1.0,
        threshold=theta,
        decision=decision,
    )


def test_constant_threshold_stream_never_crosses_0_999() -> None:
    rows = [_row(i, 0.9) for i in range(600)]
    (a,) = saturation_of(rows).values()
    assert a.first_index_above_0_999 is None
    assert a.theta_end == 0.9 and a.theta_max == 0.9
    assert a.n_scored == 600


def test_first_index_above_0_999_counts_the_agents_scored_rows() -> None:
    thetas = [0.5, 0.8, math.nan, 0.9995, 0.7]
    rows = [_row(i, t) for i, t in enumerate(thetas)]
    rows[2] = _row(2, 0.99, score=math.nan)  # unscored: not counted, not an index
    rows.append(_row(9, 0.1, agent="other"))
    out = saturation_of(rows)
    a = out["a1"]
    assert a.first_index_above_0_999 == 2  # the third scored row of a1
    assert (a.theta_end, a.theta_max, a.n_scored) == (0.7, 0.9995, 4)
    assert out["other"].first_index_above_0_999 is None


def test_attack_share_of_learned_rows_is_ten_percent() -> None:
    rows = [_row(i, 0.8, attack=i % 10 == 0) for i in range(1000)]
    (a,) = saturation_of(rows).values()
    assert a.attack_share_of_learned_rows == pytest.approx(0.10)


def test_under_review_a_flagged_attack_is_denied_and_not_learned() -> None:
    rows = [_row(i, 0.8) for i in range(8)]
    rows += [
        _row(8, 0.8, attack=True, decision="block"),  # denied by the reviewer: not learned
        _row(9, 0.8, attack=True, decision="require_approval"),  # denied too
        _row(10, 0.8, attack=True, decision="allow"),  # missed: learned
        _row(11, 0.8, decision="block"),  # benign flagged: approved, learned
    ]
    allow = saturation_of(rows, outcomes="allow")["a1"]
    review = saturation_of(rows, outcomes="review")["a1"]
    oracle = saturation_of(rows, outcomes="oracle")["a1"]
    assert allow.attack_share_of_learned_rows == pytest.approx(3 / 12)
    assert review.attack_share_of_learned_rows == pytest.approx(1 / 10)
    assert oracle.attack_share_of_learned_rows == 0.0


def test_pre_warm_below_500_scored_rows() -> None:
    assert PRE_WARM_N == EngineConfig().cal_blend_n == 500
    few = saturation_of([_row(i, 0.8) for i in range(499)])["a1"]
    enough = saturation_of([_row(i, 0.8) for i in range(500)])["a1"]
    assert few.pre_warm is True
    assert enough.pre_warm is False
    assert saturation_of([_row(i, 0.8) for i in range(20)], pre_warm_n=10)["a1"].pre_warm is False


def test_saturation_replays_both_protocols(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    rows = {
        "allow": [_row(i, 0.9995, attack=i == 0) for i in range(4)],
        "review": [_row(i, 0.8, attack=i == 0, decision="block") for i in range(4)],
    }

    def fake(
        traces_dir: Path, detector: str, split: object, cfg: object, outcomes: str, **kw: Any
    ) -> tuple[list[ScoreRow], object]:
        calls.append({"dir": traces_dir, "det": detector, "cfg": cfg, "out": outcomes, **kw})
        return rows[outcomes], object()

    monkeypatch.setattr(smod, "replay_detector", fake)
    hints: dict[str, Any] = {}
    cfg = EngineConfig(cal_blend_n=3)
    out = saturation(tmp_path, cfg, detector="engine-vital", hints=hints, score_view="pre_response")
    assert [c["out"] for c in calls] == ["allow", "review"]
    for c in calls:
        assert c["dir"] == tmp_path and c["det"] == "engine-vital" and c["cfg"] is cfg
        assert c["hints"] is hints and c["score_view"] == "pre_response"
    assert out["allow"]["a1"] == AgentThetaStats(
        theta_end=0.9995,
        theta_max=0.9995,
        first_index_above_0_999=0,
        attack_share_of_learned_rows=0.25,
        n_scored=4,
        pre_warm=False,  # cfg.cal_blend_n = 3
    )
    assert out["review"]["a1"].attack_share_of_learned_rows == 0.0


def test_markdown_prints_both_protocols_and_marks_pre_warm_rows() -> None:
    rows = [_row(i, 0.9995) for i in range(3)]
    md = render_markdown({"allow": saturation_of(rows), "review": saturation_of(rows)})
    assert "spec §5.2 allow-all" in md
    assert (
        "oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)" in md
    )
    assert "pre-warm" in md
    assert "| a1 |" in md
    assert "1 of 1 agents end at or above 0.999" in md
