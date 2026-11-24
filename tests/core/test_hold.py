from __future__ import annotations

from agentfw.core.config import EngineConfig
from agentfw.core.envelope import DetectorScore
from agentfw.core.hold import pattern_key
from agentfw.core.normalize import SessionTracker
from tests.factories import make_env

CFG = EngineConfig()
env = make_env()


def test_velocity_bursts_and_benign_windows_get_different_keys() -> None:
    burst = pattern_key(
        env, [DetectorScore("velocity", None, 0.99, {"signal": "count", "window_count": 34})], CFG
    )
    calm = pattern_key(
        env, [DetectorScore("velocity", None, 0.99, {"signal": "count", "window_count": 3})], CFG
    )
    assert burst != calm
    assert burst.endswith("|count:5")
    assert calm.endswith("|count:2")


def test_key_uses_top_score_first_on_ties_and_nan_as_zero() -> None:
    per = [
        DetectorScore("magnitude", "amount", float("nan"), {"observed": 9.0}),
        DetectorScore("novelty", "to", 0.8, {"value_hash": "h1"}),
        DetectorScore("sequence", None, 0.8, {"fired": "prereq", "prereq_missing": "crm.get"}),
    ]
    assert pattern_key(env, per, CFG) == f"{env.tool_id}|novelty|to|h1"


def test_magnitude_key_is_a_log2_bucket_with_sign() -> None:
    def k(x: object) -> str:
        return pattern_key(env, [DetectorScore("magnitude", "amount", 0.9, {"observed": x})], CFG)

    assert k(100.0) == k(120.0) != k(1000.0)
    assert k(-100.0) != k(100.0)
    assert k(100.0).endswith("|amount|6")
    assert k(-100.0).endswith("|amount|-6")


def test_magnitude_special_values() -> None:
    def k(ev: dict[str, object]) -> str:
        return pattern_key(env, [DetectorScore("magnitude", "amount", 0.9, ev)], CFG)

    assert k({"non_finite": True, "observed": 5.0}).endswith("|inf")
    assert k({}).endswith("|nan")
    assert k({"observed": "x"}).endswith("|nan")
    assert k({"observed": 3.0, "type_violation": "bool"}).endswith("|bool:2")


def test_sequence_transition_key_names_previous_tool() -> None:
    tracker = SessionTracker()
    for tool in ("crm.get", "stripe.list"):
        tracker.observe(make_env(tracker=tracker, tool_id=tool))
    e = make_env(tracker=tracker)
    assert e.prior_tools[-1] == "stripe.list"
    s = DetectorScore("sequence", None, 0.9, {"fired": "trans"})
    assert pattern_key(e, [s], CFG).endswith("|sequence||trans:stripe.list")
    assert pattern_key(env, [s], CFG).endswith("|sequence||trans:")


def test_sequence_flow_and_prereq() -> None:
    flow = DetectorScore("sequence", None, 0.9, {"fired": "flow", "missing_id_path": "args.id"})
    assert pattern_key(env, [flow], CFG).endswith("|flow:args.id")
    none = DetectorScore("sequence", None, 0.9, {})
    assert pattern_key(env, [none], CFG).endswith("|sequence||:")


def test_no_raw_value_in_novelty_key() -> None:
    s = DetectorScore(
        "novelty", "to", 0.9, {"value_hash": "h9", "observed": "attacker@evil.example"}
    )
    assert "evil" not in pattern_key(env, [s], CFG)
    assert pattern_key(env, [DetectorScore("novelty", "to", 0.9, {})], CFG).endswith("|to|")


def test_separator_is_sanitised_and_none_key() -> None:
    s = DetectorScore("novelty", "a|b", 0.9, {"value_hash": "x|y"})
    assert pattern_key(env, [s], CFG).endswith("|novelty|a/b|x/y")
    assert (
        pattern_key(env, [DetectorScore("novelty", "to", 0.0, {})], CFG) == f"{env.tool_id}|none||"
    )
    assert pattern_key(env, [], CFG) == f"{env.tool_id}|none||"
