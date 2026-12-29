"""The opt-in profiles (``config.PROFILES``; ``docs/decisions/020-opt-in-profiles.md``). One source:
the benchmark, the triage matrix and the documents read them here."""

from __future__ import annotations

import pytest

from agentfw.core.config import PROFILES, EngineConfig, ProfileName, profile_config
from agentfw.core.engine import Engine

NAMES: tuple[ProfileName, ...] = ("hold-fixed", "strict")
HOLD_FIXED = {
    "learn_flagged": "hold",
    "cal_fixed": 0.95,
    "hold_from_start": True,
    "hold_each_reason": True,
    "ask_first_time": True,
    "ask_while_learning": True,
    "seq_prereq_acyclic": True,
    "lenient_reads": True,
    "forget_refused": True,
    "learn_per_call": True,
}


def test_they_are_these_switches_and_nothing_else() -> None:
    assert {n: dict(p) for n, p in PROFILES.items()} == {
        "hold-fixed": HOLD_FIXED,
        "strict": HOLD_FIXED | {"seq_read_index": True, "rule_block": True, "strict_rules": True},
    }
    default = EngineConfig()
    assert all(getattr(default, f) != v for p in PROFILES.values() for f, v in p.items())


@pytest.mark.parametrize("name", NAMES)
def test_the_config_is_the_default_plus_the_profile(name: ProfileName) -> None:
    assert profile_config(name) == EngineConfig().replace(**PROFILES[name])
    Engine(profile_config(name))  # the engine starts with it


def test_further_fields_can_be_set_but_a_profile_cannot_be_undone() -> None:
    assert profile_config("strict", hold_warm_n=20) == profile_config("strict").replace(
        hold_warm_n=20
    )
    with pytest.raises(ValueError, match="not the strict profile.*rule_block"):
        profile_config("strict", rule_block=False)
    assert profile_config("hold-fixed", rule_block=False) == profile_config("hold-fixed")
    with pytest.raises(TypeError):
        profile_config("strict", no_such_field=1)
    with pytest.raises(KeyError):
        profile_config("lenient")  # type: ignore[arg-type]


def test_a_profile_cannot_be_changed_at_run_time() -> None:
    with pytest.raises(TypeError):
        PROFILES["strict"]["rule_block"] = False  # type: ignore[index]
    with pytest.raises(TypeError):
        PROFILES["strict"] = {}  # type: ignore[index]
