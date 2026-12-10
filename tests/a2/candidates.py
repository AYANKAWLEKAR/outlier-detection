"""The three A2 hold-mode candidates the revision-3 regression tests run against.

Spelled out field by field (task 11 brief; docs/decisions/evidence/a2-gate/tdd-plan.md): no test
relies on a default silently. ``frozen`` must equal ``EngineConfig().replace(learn_flagged="hold")``
(``tests/a2/test_candidates.py`` asserts it).
"""

from __future__ import annotations

from typing import Any, Final

from agentfw.core.config import EngineConfig

__all__ = ["AGENT", "CANDIDATES", "COMMON", "OVERRIDES"]

AGENT: Final = "support-refunds-c"

COMMON: Final[dict[str, Any]] = {
    "learn_flagged": "hold",
    "hold_cal": "theta",
    "hold_warm_n": 500,
    "hold_min_sessions": 3,
    "hold_max_keys": 4096,
    "hold_nov_count": "id",
}

OVERRIDES: Final[dict[str, dict[str, Any]]] = {
    # the A2 candidate (the frozen setting)
    "frozen": {**COMMON, "hold_min_days": 3, "hold_min_share": 0.10, "hold_cal_est": "once"},
    # control for revision 3: same setting, old calibration policy
    "r2-once": {**COMMON, "hold_min_days": 2, "hold_min_share": 0.05, "hold_cal_est": "once"},
    # revision 3, the failed candidate
    "rev3": {**COMMON, "hold_min_days": 2, "hold_min_share": 0.05, "hold_cal_est": "all"},
}

CANDIDATES: Final[dict[str, EngineConfig]] = {
    name: EngineConfig().replace(**ov) for name, ov in OVERRIDES.items()
}
