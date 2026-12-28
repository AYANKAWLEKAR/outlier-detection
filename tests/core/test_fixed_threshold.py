"""One threshold for every agent (``EngineConfig.cal_fixed``, opt-in): nothing an agent does moves
it, from the first call on. The baselines learn as before."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from agentfw.core.calibration import Calibrator
from agentfw.core.config import EngineConfig
from agentfw.core.engine import Engine
from agentfw.core.envelope import Decision, Outcome
from agentfw.core.state import DictStore, key_cal
from tests.core.test_engine_hold import D0, SPIKE, call, feed, records, warmed

X = 0.95
FIXED = EngineConfig().replace(cal_fixed=X)
HOLD = FIXED.replace(learn_flagged="hold")


def test_off_by_default() -> None:
    assert EngineConfig().cal_fixed is None


@pytest.mark.parametrize("seen", [[], [0.1] * 600, [0.999] * 600])
def test_it_is_the_threshold_whatever_was_seen(seen: list[float]) -> None:
    c = Calibrator(DictStore(), FIXED)
    for s in seen:
        c.observe("a", s, Outcome.ALLOWED)
    assert c.threshold("a") == c.threshold("someone new") == X
    assert c.n_scored("a") == len(seen)  # still counted: hold starts at hold_warm_n


def test_the_bands_follow_it() -> None:
    c = Calibrator(DictStore(), FIXED)
    assert c.decide("a", X) is Decision.BLOCK
    assert c.decide("a", math.nextafter(X, 0.0)) is Decision.REQUIRE_APPROVAL
    assert c.decide("a", X - FIXED.cal_delta) is Decision.REQUIRE_APPROVAL
    assert c.decide("a", 0.84) is Decision.ALLOW


@pytest.mark.parametrize("cfg", [FIXED, HOLD])
def test_every_result_carries_it(cfg: EngineConfig) -> None:
    eng = Engine(cfg)
    first = eng.score(call(10.0, D0))
    assert (first.threshold, first.decision) == (X, Decision.ALLOW)  # θ₀ = 0.6 plays no part
    eng = warmed(cfg)
    for o in (Outcome.ALLOWED, Outcome.APPROVED, Outcome.BLOCKED):
        res = eng.score(SPIKE)
        assert (res.threshold, res.decision) == (X, Decision.BLOCK)
        eng.update(SPIKE, o)


def test_scores_and_what_is_learned_do_not_change(tmp_path: Path) -> None:
    """Only the threshold differs, so the same calls leave the same records behind."""
    one, two = warmed(EngineConfig()), warmed(FIXED)
    a, b = one.score(SPIKE), two.score(SPIKE)
    assert (a.fused_score, a.per_detector) == (b.fused_score, b.per_detector)
    for eng in (one, two):
        feed(eng, [SPIKE], Outcome.ALLOWED)
    assert records(one, tmp_path) == records(two, tmp_path)


def test_a_restored_engine_uses_its_own_setting(tmp_path: Path) -> None:
    eng = warmed(EngineConfig())
    eng.store.dump(tmp_path / "s")
    again = Engine(FIXED)
    again.store.load(tmp_path / "s")
    assert again.calibrator.threshold("a1") == X != eng.calibrator.threshold("a1")
    assert again.store.get(key_cal("a1")) is not None


@pytest.mark.parametrize("bad", [0.0, 0.1, 1.01, -1.0, math.nan, math.inf])
def test_a_value_that_would_flag_everything_or_nothing_is_refused(bad: float) -> None:
    with pytest.raises(ValueError, match="cal_fixed must be in"):
        Engine(FIXED.replace(cal_fixed=bad))
    Engine(FIXED.replace(cal_fixed=1.0))


def test_the_warm_up_ceiling_is_refused_with_it() -> None:
    with pytest.raises(ValueError, match="cal_warm_ceiling does nothing with cal_fixed"):
        Engine(HOLD.replace(cal_warm_ceiling=X))
