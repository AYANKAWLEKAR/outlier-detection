from __future__ import annotations

import dataclasses
from typing import Literal, get_args

import pytest

from agentfw.core.config import EngineConfig, ScoreModel, VelCountStat
from agentfw.core.hints import ToolHint

# Verbatim from global-constraints.md ("All tuned constants live in ... EngineConfig").
GLOBAL_CONSTRAINT_VALUES: dict[str, object] = {
    "k_prior_tools": 4,
    "max_session_ids": 2000,
    "freetext_min_len": 40,
    "type_min_obs": 10,
    "type_sticky_window": 100,
    "reservoir_size": 64,
    "mag_probs": (0.05, 0.25, 0.5, 0.75, 0.95),
    "ewma_alpha": 0.02,
    "mag_cold_n": 30,
    "z0": 3.0,
    "tau": 0.75,
    "mag_eps": 0.05,
    "prior_iqr_inflate": 1.5,
    "prior_novelty_discount": 0.67,
    "priors_mode": "all",
    "vel_short_min": 10,
    "vel_long_min": 1440,
    "vel_eps": 0.25,
    "vel_cold_n": 30,
    "novelty_lru": 10_000,
    "novelty_full_n": 200,
    "cms_width": 2048,
    "cms_depth": 4,
    "trans_min_ctx": 20,
    "trans_smoothing": 0.5,
    "prereq_min_n": 50,
    "prereq_rate": 0.95,
    "flow_min_obs": 20,
    "fusion_bonus": 0.15,
    "fusion_bonus_gate": 0.5,
    "reason_min": 0.3,
    "cal_alpha": 0.005,
    "cal_theta0": 0.6,
    "cal_blend_n": 500,
    "cal_delta": 0.1,
}

# Task 1.14 sweep switches (Open Decisions 2 and 5, velocity sum signal): defaults keep the
# spec's behaviour.
SWEEP_SWITCH_DEFAULTS: dict[str, object] = {
    "mag_direction_default": "both",
    "mag_resp_signal": True,
    "vel_sum_signal": True,
}


# Task 1.15 switches (docs/decisions/008-tier1-gate.md). The censoring switches stay opt-in and
# keep the spec's behaviour; the other three are defaults by user decision (below).
GATE_SWITCH_DEFAULTS: dict[str, object] = {
    "cal_censor": "none",
    "cal_censor_min_n": 0,
    "cal_warm_ceiling": None,  # opt-in, 2026-12-24
    "cal_fixed": None,  # opt-in, 2026-12-27
    "seq_read_index": False,  # opt-in, 2026-12-25
    "rule_block": False,  # opt-in, 2026-12-26
    "strict_rules": False,  # opt-in, 2026-12-27
    "seq_prereq_acyclic": False,  # opt-in, 2026-12-28, as the next four
    "lenient_reads": False,
    "forget_refused": False,
    "learn_per_call": False,
    "ask_first_time": False,
    "ask_while_learning": False,
}

# User decision 2026-11-10 (decision 008, "User decision"): three engine switches on by default.
# Spec values: vel_count_attempts=False, seq_prereq_graded=False (§6.6(b)), novelty_full_n=200
# (§6.5); tests of spec behaviour pin those values explicitly.
USER_DECISION_DEFAULTS: dict[str, object] = {
    "vel_count_attempts": True,
    "seq_prereq_graded": True,
    "novelty_full_n": 50,
}


# Defaults changed by an open-decision record (Task 1.14), overriding the spec value above.
DECISION_OVERRIDES: dict[str, object] = {
    "prereq_rate": 0.90,  # docs/decisions/003-prereq-threshold.md
}

# Amendment A1 (spec A1.9): the amended scoring is the default (Task 1.21). Pre-amendment values:
# vel_count_stat="logz" (§6.4), mag_score="z" (§6.3), mag_bool_numeric=False; tests of the old
# behaviour pin them explicitly (``agentfw.bench.sweeps.PRE_A1_SWITCHES``). ``tail_prior``
# equals ``cal_alpha`` by definition (D-023).
A1_DEFAULTS: dict[str, object] = {
    "vel_count_stat": "poisson",
    "mag_score": "tail",
    "tail_prior": 0.005,
    "mag_bool_numeric": True,
}

# Amendment A2: opt-in (learn_flagged stays "all"); the hold_* values are frozen from the seed-0
# grid (the revision-2 fallback point hold-theta-w500-s3-d3-m10-nid; revision 3 not retained).
A2_DEFAULTS: dict[str, object] = {
    "learn_flagged": "all",
    "hold_cal": "theta",
    "hold_warm_n": 500,
    "hold_from_start": False,  # opt-in, 2026-12-27
    "hold_each_reason": False,  # opt-in, 2026-12-28
    "hold_min_sessions": 3,
    "hold_min_days": 3,
    "hold_max_keys": 4096,
    "hold_min_share": 0.10,
    "hold_nov_count": "id",
    "hold_cal_est": "once",
}


# Trajectory switches (T-03): off by default. Task 1.4: flow_ledger; Task 1.7: blast radius
# (br_k and irreversible_b are the §6.9 / F3 constants, read only when br_mode is not "off").
TRAJECTORY_SWITCH_DEFAULTS: dict[str, object] = {
    "flow_ledger": False,
    "br_mode": "off",
    "br_k": 0.6,
    "irreversible_b": 0.6,
}

# Task 1.5 vital-signs constants (feature spec F2; the detector itself is opt-in via ``enabled``).
VITAL_DEFAULTS: dict[str, object] = {
    "vital_w_loop": 8,
    "vital_w_loop_polling": 32,
    "vital_r_max": 3,
    "vital_jaccard": 0.9,
    "vital_w_spin": 4,
    "vital_spin_di": 0.1,
    "vital_w_stall": 6,
    "vital_stall_di": 0.3,
}

# Task 2.1 session flag window (feature spec F7; T-09, T-15, T-51). ``sessions`` gates recording
# (T-34).
SESSION_DEFAULTS: dict[str, object] = {
    "sessions": False,
    "session_window": 6,
    "flag_min": 0.5,
    "sess_idle_ms": 1_800_000,
    "sess_sweep_every": 4096,
    "sess_halted_idle_ms": 86_400_000,
    "prov_unresolved_weight": 0.125,
}

# Task 2.2 provisional flags (feature spec F6). ``provisional`` also opens the session gate (T-34).
PROVISIONAL_DEFAULTS: dict[str, object] = {
    "provisional": False,
    "prov_ttl": 3,
    "prov_budget": 0.25,
    "prov_min_calls": 8,
}

# Task 2.3 age discount for transition surprise (feature spec F6).
AGE_DEFAULTS: dict[str, object] = {"seq_age_discount": False, "age_h": 3}

# Task 3.1 pre-execution gate for irreversible calls (feature spec F4; T-11, T-41).
PREEXEC_GATE_DEFAULTS: dict[str, object] = {"gate": False, "gate_flow_rate": 0.90}

# Task 3.2 two-tier escalation with an optional judge in the approval band (feature spec F5).
ESCALATION_DEFAULTS: dict[str, object] = {
    "escalate": False,
    "judge_block": 0.8,
    "judge_allow": 0.2,
}

# Task 3.3 session verdicts (feature spec F7; T-43). ``session_enforce`` also opens the session
# gate (T-34).
SESSION_VERDICT_DEFAULTS: dict[str, object] = {
    "theta_warn": 0.33,
    "theta_halt": 0.6,
    "session_enforce": False,
}

# Task 3.4 verdict authority scaled by evidence maturity (feature spec F8; T-14, T-44).
AUTHORITY_DEFAULTS: dict[str, object] = {
    "authority": False,
    "mat_warm_n": 30,
    "mat_mature_n": 300,
}


def test_engine_config_defaults_match_global_constraints() -> None:
    expected = (
        GLOBAL_CONSTRAINT_VALUES
        | SWEEP_SWITCH_DEFAULTS
        | GATE_SWITCH_DEFAULTS
        | DECISION_OVERRIDES
        | USER_DECISION_DEFAULTS
        | A1_DEFAULTS
        | TRAJECTORY_SWITCH_DEFAULTS
        | VITAL_DEFAULTS
        | SESSION_DEFAULTS
        | PROVISIONAL_DEFAULTS
        | AGE_DEFAULTS
        | PREEXEC_GATE_DEFAULTS
        | ESCALATION_DEFAULTS
        | SESSION_VERDICT_DEFAULTS
        | AUTHORITY_DEFAULTS
        | A2_DEFAULTS
    )
    assert dataclasses.asdict(EngineConfig()) == expected


def test_tail_prior_equals_cal_alpha_by_default() -> None:
    assert EngineConfig().tail_prior == EngineConfig().cal_alpha == 0.005


def test_vel_count_stat_values() -> None:
    assert get_args(VelCountStat) == ("logz", "poisson")
    assert EngineConfig().replace(vel_count_stat="poisson").vel_count_stat == "poisson"


def test_score_model_values() -> None:
    assert get_args(ScoreModel) == ("z", "tail")
    cfg = EngineConfig()
    assert cfg.replace(mag_score="tail").mag_score == "tail"
    assert cfg.tail_prior == cfg.cal_alpha  # equal by definition (A1.2), a field of its own


def test_user_decision_engine_defaults() -> None:
    """Decision 008, user decision 2026-11-10: attempts count, graded prereq, novelty ramp 50."""
    cfg = EngineConfig()
    assert cfg.vel_count_attempts is True
    assert cfg.seq_prereq_graded is True
    assert cfg.novelty_full_n == 50


def test_engine_config_frozen_slots_and_replace() -> None:
    cfg = EngineConfig()
    assert not hasattr(cfg, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.z0 = 4.0  # type: ignore[misc]
    other = cfg.replace(z0=4.0, priors_mode="off")
    assert other.z0 == 4.0 and other.priors_mode == "off"
    assert cfg.z0 == 3.0 and cfg == EngineConfig()
    with pytest.raises(TypeError):
        cfg.replace(not_a_field=1)


def test_tool_hint_defaults_and_immutability() -> None:
    h = ToolHint()
    assert h.kind is None and dict(h.field_hints) == {}
    src: dict[str, Literal["money", "count"]] = {"amount": "money"}
    h2 = ToolHint(kind="write", field_hints=src)
    src["qty"] = "count"
    assert dict(h2.field_hints) == {"amount": "money"}
    with pytest.raises(dataclasses.FrozenInstanceError):
        h2.kind = "read"  # type: ignore[misc]
    with pytest.raises(TypeError):
        h2.field_hints["x"] = "count"  # type: ignore[index]


def test_hold_fields_default_to_the_frozen_grid_point() -> None:
    cfg = EngineConfig()
    assert cfg.learn_flagged == "all"
    assert (
        cfg.hold_cal,
        cfg.hold_warm_n,
        cfg.hold_min_sessions,
        cfg.hold_min_days,
        cfg.hold_max_keys,
        cfg.hold_min_share,
        cfg.hold_nov_count,
        cfg.hold_cal_est,
    ) == ("theta", 500, 3, 3, 4096, 0.10, "id", "once")
