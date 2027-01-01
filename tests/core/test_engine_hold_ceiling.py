"""The warm-up ceiling of hold mode (``cal_warm_ceiling``): what the threshold may learn from a
flagged, unapproved call before hold takes over."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agentfw.bench.ci_regress import ci_dataset
from agentfw.bench.registry import make_detector
from agentfw.bench.replay import OutcomeMode, SplitSpec, replay
from agentfw.core.calibration import band
from agentfw.core.config import EngineConfig
from agentfw.core.engine import Engine
from agentfw.core.envelope import ActionEnvelope, Outcome
from agentfw.core.state import key_cal
from tests.core.test_engine_hold import (
    ALL,
    D0,
    FLAGGED,
    MIN,
    SPIKE,
    benign,
    call,
    feed,
    records,
    spike,
    warmed,
)

C = 0.95
HOLD = EngineConfig().replace(learn_flagged="hold")  # hold_warm_n = 500
CEIL = HOLD.replace(cal_warm_ceiling=C)


def pushed(monkeypatch: pytest.MonkeyPatch, eng: Engine) -> list[float]:
    """Every sample the engine's calibrator takes from here on."""
    seen: list[float] = []
    push = eng.calibrator._push

    def spy(agent: str, x: float) -> None:
        seen.append(x)
        push(agent, x)

    monkeypatch.setattr(eng.calibrator, "_push", spy)
    return seen


def one(eng: Engine, e: ActionEnvelope, outcome: Outcome) -> float:
    res = eng.score(e)
    eng.update(e, outcome)
    return res.fused_score


def test_off_by_default() -> None:
    assert EngineConfig().cal_warm_ceiling is None
    assert HOLD.cal_warm_ceiling is None


@pytest.mark.parametrize("ceiling", [C, 0.9])
def test_flagged_allowed_cold_call_teaches_the_ceiling(
    ceiling: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    eng = warmed(CEIL.replace(cal_warm_ceiling=ceiling))
    seen = pushed(monkeypatch, eng)
    assert one(eng, SPIKE, Outcome.ALLOWED) > ceiling
    assert seen == [ceiling]
    assert eng.calibrator.n_scored("a1") == 251  # it still counts as one sample
    stats = eng.hold_stats()
    assert (eng.warm_capped, stats["learned_cold"], stats["held"]) == (1, 1, 0)


def test_only_the_calibrator_differs_from_hold(tmp_path: Path) -> None:
    eng, ref = warmed(CEIL), warmed(HOLD)
    one(eng, SPIKE, Outcome.ALLOWED)
    one(ref, SPIKE, Outcome.ALLOWED)
    a, b = records(eng, tmp_path), records(ref, tmp_path)
    cal = key_cal("a1")
    assert a.pop(cal) != b.pop(cal)
    assert a == b


def test_approved_call_teaches_its_real_score(monkeypatch: pytest.MonkeyPatch) -> None:
    eng = warmed(CEIL)
    seen = pushed(monkeypatch, eng)
    fused = one(eng, SPIKE, Outcome.APPROVED)
    assert fused > C and seen == [fused]
    assert eng.warm_capped == 0


@pytest.mark.parametrize("outcome", [Outcome.BLOCKED, Outcome.DENIED])
def test_refused_call_teaches_nothing(outcome: Outcome, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = warmed(CEIL)
    seen = pushed(monkeypatch, eng)
    one(eng, SPIKE, outcome)
    assert seen == [] and eng.warm_capped == 0


def test_flagged_call_at_or_below_the_ceiling_teaches_its_real_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = warmed(CEIL.replace(cal_warm_ceiling=1.0))
    seen = pushed(monkeypatch, eng)
    fused = one(eng, SPIKE, Outcome.ALLOWED)
    assert seen == [fused] and eng.warm_capped == 0


def test_only_flagged_calls_can_score_above_an_accepted_ceiling() -> None:
    """Why the rule needs no check of the decision: at the lowest ceiling the engine accepts, a
    higher score is flagged under any threshold in [0, 1]."""
    low = 1.0 - CEIL.cal_delta
    Engine(CEIL.replace(cal_warm_ceiling=low))
    for theta in (0.0, 0.6, 1.0):
        assert band(math.nextafter(low, 2.0), theta, CEIL.cal_delta) in FLAGGED


def test_hold_takes_over_at_hold_warm_n_without_a_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    """The last cold call (n = hold_warm_n - 1) is capped; the next flagged one is held."""
    eng = warmed(CEIL.replace(hold_warm_n=251))
    seen = pushed(monkeypatch, eng)
    one(eng, SPIKE, Outcome.ALLOWED)
    assert seen == [C]
    nxt = spike(SPIKE.ts_unix_ms + MIN, "x2")
    theta = eng.score(nxt).threshold
    eng.update(nxt, Outcome.ALLOWED)
    assert seen == [C, theta]  # hold_cal="theta"
    stats = eng.hold_stats()
    assert (eng.warm_capped, stats["held"]) == (1, 1)


def test_from_hold_warm_n_on_an_unscored_call_teaches_its_real_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ceiling ends exactly at hold_warm_n; what hold leaves open there stays as it was."""
    eng = warmed(CEIL.replace(hold_warm_n=250))
    assert eng.calibrator.n_scored("a1") == 250
    seen = pushed(monkeypatch, eng)
    eng.update(SPIKE, Outcome.ALLOWED)
    assert len(seen) == 1 and seen[0] > C and eng.warm_capped == 0


def test_an_accepted_pattern_teaches_its_real_score_after_warm_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = CEIL.replace(hold_warm_n=250, hold_min_sessions=2, hold_min_days=1, hold_min_share=0.0)
    eng = warmed(cfg)
    seen = pushed(monkeypatch, eng)
    one(eng, SPIKE, Outcome.ALLOWED)
    fused = one(eng, spike(SPIKE.ts_unix_ms + MIN, "x2"), Outcome.ALLOWED)
    assert eng.hold_stats()["learned_established"] == 1
    assert fused > C and seen[-1] == fused and eng.warm_capped == 0


def test_the_ceiling_follows_hold_warm_n_past_500(monkeypatch: pytest.MonkeyPatch) -> None:
    eng = Engine(CEIL.replace(hold_warm_n=700))
    feed(eng, benign(520), Outcome.APPROVED)
    seen = pushed(monkeypatch, eng)
    one(eng, spike(D0 + 600 * MIN, "x1"), Outcome.ALLOWED)
    assert seen == [C]


def test_unscored_flagged_cold_call_is_capped_too(monkeypatch: pytest.MonkeyPatch) -> None:
    eng = warmed(CEIL)
    assert eng.score(SPIKE).decision in FLAGGED
    eng._cache = None
    seen = pushed(monkeypatch, eng)
    eng.update(SPIKE, Outcome.ALLOWED)
    assert seen == [C]
    stats = eng.hold_stats()
    assert (eng.warm_capped, stats["learned_unscored"]) == (1, 1)


def test_the_cap_uses_the_session_path_score_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """With ``sessions`` on, the session book fills an unscored call's score first."""
    eng = warmed(CEIL.replace(sessions=True))
    eng._cache = None
    seen = pushed(monkeypatch, eng)
    eng.update(SPIKE, Outcome.ALLOWED)
    assert seen == [C] and eng.warm_capped == 1


def test_a_flood_saturates_hold_and_not_the_ceiling() -> None:
    flood = [spike(D0 + (300 + i) * MIN, f"f{i}") for i in range(200)]
    out: dict[str, float] = {}
    for name, cfg in (("hold", HOLD), ("ceiling", CEIL)):
        eng = Engine(cfg)
        feed(eng, benign(), Outcome.ALLOWED)
        feed(eng, flood, Outcome.ALLOWED)
        out[name] = eng.calibrator.threshold("a1")
    assert out["hold"] > C >= out["ceiling"]


@settings(max_examples=25, deadline=None)
@given(
    amounts=st.lists(
        st.one_of(st.floats(1.0, 100.0), st.floats(1e3, 1e9), st.just(1e6)),
        min_size=1,
        max_size=120,
    ),
    n0=st.integers(0, 120),
)
def test_no_unapproved_stream_moves_the_threshold_above_the_ceiling(
    amounts: list[float], n0: int
) -> None:
    # A short blend, so the threshold can reach 1 within the stream (at 500 it could not pass 0.8).
    eng = Engine(CEIL.replace(cal_blend_n=20))
    feed(eng, benign(n0), Outcome.ALLOWED)
    for i, x in enumerate(amounts):  # at most 240 calls: always in warm-up
        one(eng, call(x, D0 + (300 + i) * MIN, f"p{i // 4}"), Outcome.ALLOWED)
        assert eng.calibrator.threshold("a1") <= C


@pytest.mark.parametrize("bad", [0.0, 0.89, 1.01, float("nan"), float("inf")])
def test_out_of_range_ceiling_is_refused(bad: float) -> None:
    with pytest.raises(ValueError, match="cal_warm_ceiling must be in"):
        Engine(HOLD.replace(cal_warm_ceiling=bad))


def test_ceiling_without_hold_is_refused() -> None:
    with pytest.raises(ValueError, match="cal_warm_ceiling needs learn_flagged='hold'"):
        Engine(ALL.replace(cal_warm_ceiling=C))


def _ci_rows(cfg: EngineConfig, mode: OutcomeMode) -> tuple[list[tuple[Any, ...]], Engine]:
    raws, labels = ci_dataset()
    eng = make_detector("engine", cfg=cfg)
    assert isinstance(eng, Engine)
    rows = replay(raws, labels, eng, SplitSpec(), outcomes=mode)
    return [(r.envelope_id, r.fused_score, r.threshold, r.decision) for r in rows], eng


@pytest.mark.parametrize("warm_n", [100, 500])
def test_reviewer_replay_is_identical_to_hold(warm_n: int) -> None:
    ref, _ = _ci_rows(HOLD.replace(hold_warm_n=warm_n), "review")
    got, eng = _ci_rows(CEIL.replace(hold_warm_n=warm_n), "review")
    assert got == ref
    assert eng.warm_capped == 0


def test_allow_all_replay_caps_and_differs() -> None:
    ref, _ = _ci_rows(HOLD, "allow")
    got, eng = _ci_rows(CEIL, "allow")
    assert eng.warm_capped > 0
    assert got != ref
