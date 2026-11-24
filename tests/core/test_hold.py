from __future__ import annotations

from pathlib import Path

from agentfw.core.config import EngineConfig
from agentfw.core.envelope import DetectorScore
from agentfw.core.hold import HoldRecord, HoldTable, pattern_key
from agentfw.core.normalize import SessionTracker
from agentfw.core.state import DictStore, key_hold
from tests.factories import make_env

CFG = EngineConfig()
DAY0 = 20_000 * 86_400_000
DAY = 86_400_000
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


def test_pattern_key_never_raises_on_huge_int() -> None:
    per = [DetectorScore("magnitude", "amount", 0.9, {"observed": 10**400})]
    assert pattern_key(env, per, CFG).endswith("|inf")


def test_burst_in_one_session_counts_once() -> None:
    t = HoldTable(DictStore(), CFG)
    touches = [t.touch("a", "k", "s1", DAY0 + i) for i in range(34)]
    assert [x.first_in_session for x in touches] == [True] + [False] * 33
    assert not touches[-1].established


def test_established_needs_sessions_and_days() -> None:
    t = HoldTable(DictStore(), CFG)
    t.touch("a", "k", "s1", DAY0)
    t.touch("a", "k", "s2", DAY0)
    assert not t.touch("a", "k", "s3", DAY0).established
    assert t.touch("a", "k", "s4", DAY0 + DAY).established


def test_interleaved_sessions_each_count_once() -> None:
    t = HoldTable(DictStore(), CFG)
    seq = ("s1", "s2", "s1", "s2", "s1")
    firsts = [t.touch("a", "k", s, DAY0).first_in_session for s in seq]
    assert firsts == [True, True, False, False, False]


def test_one_session_across_midnight_never_establishes() -> None:
    t = HoldTable(DictStore(), CFG)
    assert not any(t.touch("a", "k", "s1", DAY0 + d * DAY).established for d in range(5))


def test_established_is_sticky() -> None:
    t = HoldTable(DictStore(), CFG)
    for s in ("s1", "s2", "s3"):
        t.touch("a", "k", s, DAY0)
    assert t.touch("a", "k", "s4", DAY0 + DAY).established
    assert t.touch("a", "k", "s5", DAY0 + DAY).established


def test_table_is_bounded_and_evicts_lru() -> None:
    store = DictStore()
    t = HoldTable(store, CFG.replace(hold_max_keys=2))
    for s in ("s1", "s2", "s3"):
        t.touch("a", "old", s, DAY0)
    t.touch("a", "old", "s4", DAY0 + DAY)
    t.touch("a", "k2", "s1", DAY0)
    t.touch("a", "k3", "s1", DAY0)
    rec = store.get(key_hold("a"))
    assert isinstance(rec, HoldRecord)
    assert len(rec.keys) == 2
    assert not t.touch("a", "old", "s9", DAY0).established


def test_agents_are_independent() -> None:
    t = HoldTable(DictStore(), CFG)
    assert t.touch("a", "k", "s1", DAY0).first_in_session
    assert t.touch("b", "k", "s1", DAY0).first_in_session


def test_session_lru_is_bounded_at_16() -> None:
    store = DictStore()
    t = HoldTable(store, CFG)
    for i in range(20):
        t.touch("a", "k", f"s{i}", DAY0)
    rec = store.get(key_hold("a"))
    assert isinstance(rec, HoldRecord)
    e = rec.keys["k"]
    assert len(e.recent) == 16
    assert len(e.sessions) == CFG.hold_min_sessions
    assert t.touch("a", "k", "s0", DAY0).first_in_session  # fell out of the 16-LRU


def _populated(store: DictStore) -> HoldTable:
    t = HoldTable(store, CFG.replace(hold_max_keys=3))
    for s in ("s1", "s2", "s3"):
        t.touch("a", "k1", s, DAY0)
    t.touch("a", "k1", "s4", DAY0 + DAY)  # established
    t.touch("a", "k2", "s1", DAY0)
    t.touch("a", "k3", "s1", DAY0)
    t.touch("a", "k2", "s2", DAY0)  # LRU order now: k1, k3, k2
    return t


def test_hold_record_round_trips(tmp_path: Path) -> None:
    before = DictStore()
    _populated(before)
    rec = before.get(key_hold("a"))
    assert isinstance(rec, HoldRecord)
    path = tmp_path / "s.jsonl"
    before.dump(path)
    after = DictStore()
    after.load(path)
    rec2 = after.get(key_hold("a"))
    assert isinstance(rec2, HoldRecord)
    assert rec2.to_dict() == rec.to_dict()
    assert list(rec2.keys) == ["k1", "k3", "k2"]
    assert rec2.keys["k1"].established

    # a new key evicts the same victim (k1, the LRU) with or without the round-trip
    for store in (before, after):
        t = HoldTable(store, CFG.replace(hold_max_keys=3))
        t.touch("a", "k4", "s1", DAY0)
        r = store.get(key_hold("a"))
        assert isinstance(r, HoldRecord)
        assert list(r.keys) == ["k3", "k2", "k4"]
