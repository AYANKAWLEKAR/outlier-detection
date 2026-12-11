"""The candidate table of the revision-3 regression tests (fast)."""

from __future__ import annotations

from agentfw.core.config import EngineConfig
from tests.a2.candidates import CANDIDATES


def test_frozen_candidate_is_the_hold_default() -> None:
    """Diagnostic: not a gate. Pins the candidate table: ``frozen`` is the shipped hold setting."""
    assert CANDIDATES["frozen"] == EngineConfig().replace(learn_flagged="hold")


def test_rev3_differs_from_its_control_only_in_the_calibration_policy() -> None:
    """Diagnostic: not a gate. ``r2-once`` is revision 3's control: one field apart."""
    a, b = CANDIDATES["r2-once"], CANDIDATES["rev3"]
    assert a.replace(hold_cal_est="all") == b
    assert a.hold_cal_est == "once"
