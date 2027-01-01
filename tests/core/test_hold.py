from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from agentfw.core.config import EngineConfig
from agentfw.core.envelope import DetectorScore
from agentfw.core.hold import HoldRecord, HoldTable, pattern_key, top_hit
from agentfw.core.names import record_name
from agentfw.core.normalize import SessionTracker
from agentfw.core.state import DictStore, key_hold
from tests.factories import make_env

# pinned to the pre-freeze share (0.0): the rule under test here is the one without a share
CFG = EngineConfig().replace(hold_min_share=0.0, hold_min_days=2)  # pre-freeze values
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


def test_sequence_read_key_is_the_unread_path_whatever_the_value() -> None:
    def k(path: str, value: str) -> str:
        s = DetectorScore("sequence", None, 0.95, {"fired": "read", "unread_path": path})
        return pattern_key(make_env(args={path: value}), [s], CFG)

    assert k("path", "a.md") == k("path", "b.md") != k("sha", "a.md")
    assert k("path", "a.md").endswith("|sequence||read:path")


def test_unread_path_is_named_beside_another_sequence_part() -> None:
    def k(ev: dict[str, object]) -> str:
        return pattern_key(env, [DetectorScore("sequence", None, 0.95, ev)], CFG)

    read: dict[str, object] = {"r_read": 0.0, "n_read": 60}
    parts: tuple[dict[str, object], ...] = (
        {"fired": "prereq", "prereq_missing": "crm.get"},
        {"fired": "flow", "missing_id_path": "args.id"},
        {"fired": "trans"},
    )
    for fired in parts:
        plain = k(fired)
        assert k(fired | read | {"unread_path": None}) == plain
        assert k(fired | read | {"unread_path": "path"}) == f"{plain}|read:path"
        assert k(fired | read | {"unread_path": "a|b"}) == f"{plain}|read:{record_name('a|b')}"
    assert k({"fired": "read", "unread_path": "path"}).endswith("||read:path")
    # a tool id that spells the suffix does not collide with it
    spelled = k({"fired": "prereq", "prereq_missing": "crm.get|read:path"})
    assert spelled != k({"fired": "prereq", "prereq_missing": "crm.get", "unread_path": "path"})


def test_unread_path_is_named_beside_another_detector() -> None:
    """Whatever is on top, by a higher score or a tie; not when no path is unread."""

    def k(top: DetectorScore, seq: float, unread: str | None) -> str:
        ev = {"fired": "read" if unread else None, "unread_path": unread}
        return pattern_key(env, [top, DetectorScore("sequence", None, seq, ev)], CFG)

    for top in (
        DetectorScore("magnitude", "amount", 0.95, {"observed": 100.0}),
        DetectorScore("novelty", "to", 0.95, {"value_hash": "h1"}),
        DetectorScore("velocity", "amount", 0.95, {"signal": "sum", "window_count": 1}),
    ):
        plain = pattern_key(env, [top], CFG)
        assert k(top, 0.0, None) == plain
        assert k(top, 0.92, "path") == k(top, 0.95, "path") == f"{plain}|read:path"


def test_no_raw_value_in_novelty_key() -> None:
    s = DetectorScore(
        "novelty", "to", 0.9, {"value_hash": "h9", "observed": "attacker@evil.example"}
    )
    assert "evil" not in pattern_key(env, [s], CFG)
    assert pattern_key(env, [DetectorScore("novelty", "to", 0.9, {})], CFG).endswith("|to|")


@pytest.mark.parametrize(
    "hit",
    [
        lambda name: DetectorScore("novelty", name, 0.9, {"asks": "argument"}),
        lambda name: DetectorScore("magnitude", name, 0.9, {"observed": 5.0}),
        lambda name: DetectorScore(
            "sequence", None, 0.9, {"fired": "flow", "missing_id_path": name}
        ),
        lambda name: DetectorScore("sequence", None, 0.9, {"fired": "read", "unread_path": name}),
        lambda name: DetectorScore("sequence", None, 0.9, {"fired": "trans", "unread_path": name}),
    ],
)
def test_a_name_that_is_data_is_not_in_the_key(hit: Callable[[str], DetectorScore]) -> None:
    """``metadata.<mail address>``: the table is state, and two such names stay two patterns."""
    one, two = (
        pattern_key(env, [hit(f"notify.{who}@example.org")], CFG) for who in ("jane.roe", "j.doe")
    )
    assert one != two and "example" not in one and "roe" not in one


def test_separator_is_sanitised_and_none_key() -> None:
    s = DetectorScore("novelty", "a|b", 0.9, {"value_hash": "x|y"})
    assert pattern_key(env, [s], CFG).endswith(f"|novelty|{record_name('a|b')}|x/y")
    assert "|" not in record_name("a|b")
    assert (
        pattern_key(env, [DetectorScore("novelty", "to", 0.0, {})], CFG) == f"{env.tool_id}|none||"
    )
    assert pattern_key(env, [], CFG) == f"{env.tool_id}|none||"


def test_pattern_key_never_raises_on_huge_int() -> None:
    per = [DetectorScore("magnitude", "amount", 0.9, {"observed": 10**400})]
    assert pattern_key(env, per, CFG).endswith("|inf")


def test_top_hit_highest_first_on_ties_nan_as_zero_none_when_nothing_scores() -> None:
    nan = DetectorScore("magnitude", "amount", float("nan"), {})
    a = DetectorScore("novelty", "to", 0.8, {})
    b = DetectorScore("sequence", None, 0.8, {})
    c = DetectorScore("velocity", None, 0.9, {})
    assert top_hit([nan, a, b]) is a
    assert top_hit([a, c, b]) is c
    zero = DetectorScore("novelty", "to", 0.0, {})
    assert top_hit([nan, zero]) is None
    assert top_hit([]) is None


def test_top_hit_ignores_a_detector_that_is_not_fused() -> None:
    """The pattern key is built from the four fused detectors only (spec A2.2): a ``vital``
    score, which the engine appends to ``per_detector`` and never fuses, names no key even when
    it is the highest."""
    vital = DetectorScore("vital", "__loop__", 1.0, {})
    mag = DetectorScore("magnitude", "amount", 0.9, {"observed": 100.0})
    assert top_hit([vital, mag]) is mag
    assert top_hit([mag, vital]) is mag
    assert top_hit([vital]) is None
    assert pattern_key(env, [vital, mag], CFG) == f"{env.tool_id}|magnitude|amount|6"
    assert pattern_key(env, [vital], CFG) == f"{env.tool_id}|none||"
    assert pattern_key(env, [vital, DetectorScore("novelty", "to", 0.0, {})], CFG).endswith(
        "|none||"
    )


def test_the_detectors_a_key_is_built_from_are_the_engines_fused_detectors() -> None:
    from agentfw.core import engine, hold

    assert hold._FUSED == engine.ALL_DETECTORS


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


def test_touch_new_on_first_touch_and_again_after_eviction() -> None:
    t = HoldTable(DictStore(), CFG.replace(hold_max_keys=1))
    assert t.touch("a", "k", "s1", DAY0).new
    assert not t.touch("a", "k", "s1", DAY0).new
    assert not t.touch("a", "k", "s2", DAY0).new
    assert t.touch("a", "k2", "s1", DAY0).new  # evicts k
    assert t.touch("a", "k", "s3", DAY0).new  # evicted, back: new again
    assert t.touch("b", "k", "s1", DAY0).new  # per agent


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


# -- revision 1: a day counts only with a share of the agent's sessions ------------------------

SHARE = EngineConfig().replace(
    hold_min_share=0.10, hold_min_days=2
)  # hold_min_sessions=3, hold_min_days=2


def _rec(store: DictStore, agent: str = "a") -> HoldRecord:
    rec = store.get(key_hold(agent))
    assert isinstance(rec, HoldRecord)
    return rec


def test_low_share_recurrence_never_establishes() -> None:
    # agent runs 40 sessions/day; the key is flagged in 1 session/day for 10 days
    t = HoldTable(DictStore(), SHARE)
    for day in range(10):
        for s in range(40):
            t.observe_session("a", f"d{day}s{s}", DAY0 + day * DAY)
        assert not t.touch("a", "k", f"d{day}s0", DAY0 + day * DAY).established


def test_high_share_adoption_establishes_by_day_two() -> None:
    # 40 sessions/day, the key flagged in 8 of them (20 %) on day 0 and day 1
    t = HoldTable(DictStore(), SHARE)
    for s in range(40):
        t.observe_session("a", f"d0s{s}", DAY0)
    day0 = [t.touch("a", "k", f"d0s{s}", DAY0).established for s in range(8)]
    assert not any(day0)  # 3 sessions and day 0 qualified (4 of 40), but one day only
    day1 = []
    for s in range(40):  # interleaved: the previous day's 40 is the denominator from the start
        ts = DAY0 + DAY + s
        t.observe_session("a", f"d1s{s}", ts)
        if s < 8:
            day1.append(t.touch("a", "k", f"d1s{s}", ts).established)
    assert day1 == [False, False, False, True, True, True, True, True]


def test_previous_day_total_is_the_early_day_denominator() -> None:
    # day 0: 40 sessions; day 1 first session flags the key -> 1 < ceil(0.1 * 40)
    store = DictStore()
    t = HoldTable(store, SHARE)
    for s in range(40):
        t.observe_session("a", f"d0s{s}", DAY0)
    for s in range(4):
        t.touch("a", "k", f"d0s{s}", DAY0)  # day 0 qualifies, 3 sessions reached
    t.observe_session("a", "d1s0", DAY0 + DAY)
    assert _rec(store).prev_total == 40
    assert not t.touch("a", "k", "d1s0", DAY0 + DAY).established  # D = 40, not 1
    for s in range(1, 4):
        t.observe_session("a", f"d1s{s}", DAY0 + DAY + s)
    touches = [t.touch("a", "k", f"d1s{s}", DAY0 + DAY + s).established for s in range(1, 4)]
    assert touches == [False, False, True]
    assert _rec(store).keys["k"].days == [20_000, 20_001]


def test_day_rollover_gap_and_out_of_order_calls() -> None:
    store = DictStore()
    t = HoldTable(store, SHARE)
    for s in range(30):
        t.observe_session("a", f"s{s}", DAY0)
    t.observe_session("a", "late", DAY0 + DAY)
    rec = _rec(store)
    assert (rec.day, rec.prev_total, sorted(rec.day_sessions)) == (20_001, 30, ["late"])
    t.observe_session("a", "early", DAY0)  # out of order: counts toward the current day
    assert (rec.day, sorted(rec.day_sessions)) == (20_001, ["early", "late"])
    t.observe_session("a", "s", DAY0 + 3 * DAY)  # a gap: the previous day had no session
    assert (rec.day, rec.prev_total, sorted(rec.day_sessions)) == (20_003, 0, ["s"])


def _back_dated(t: HoldTable, name: str, day: int, i: int) -> bool:
    """One flagged session of agent "a" whose call is dated on ``day``, counted before it is
    touched (as the engine does); True if the key "k" is established after it."""
    ts = DAY0 + day * DAY + i
    t.observe_session("a", name, ts)
    return t.touch("a", "k", name, ts).established


def test_back_dated_touches_open_no_tally_for_a_past_day() -> None:
    """A touch dated before the agent's current day counts toward the current day, as its
    session does in ``observe_session``. Twelve flagged sessions on one day, dated back across
    three earlier days, are one qualifying day and do not accept the key."""
    t = HoldTable(store := DictStore(), FROZEN_RULE)
    _busy_day(t, 8)  # 40 sessions: on day 9 a day of the key takes 4 flagged sessions
    _busy_day(t, 9, n=1)
    assert (_rec(store).day, _rec(store).prev_total) == (20_009, 40)
    touches = [_back_dated(t, f"b{i}", 3 + i // 4, i) for i in range(12)]  # days 3, 4 and 5
    assert not any(touches)
    assert _rec(store).keys["k"].days == [20_009]
    assert _rec(store).day == 20_009


def test_back_dated_and_in_order_touches_share_the_current_days_tally() -> None:
    """Two flagged sessions dated back and two in order, all on the agent's day 9, are that
    day's four: the day qualifies. Order of arrival does not matter."""
    for order in ((3, 3, 9, 9), (9, 3, 9, 3), (9, 9, 3, 3)):
        t = HoldTable(store := DictStore(), FROZEN_RULE)
        _busy_day(t, 8)
        _busy_day(t, 9, n=1)
        for i, day in enumerate(order):
            _back_dated(t, f"b{i}", day, i)
        assert _rec(store).keys["k"].days == [20_009], order


def test_back_dated_first_times_count_on_the_current_day_too() -> None:
    """Without a share (``share=False``) any day counts, but only one that has come: three late
    calls dated on three past days are one day."""
    t = HoldTable(store := DictStore(), FROZEN_RULE)
    _busy_day(t, 9, n=1)
    for i, day in enumerate((5, 4, 3)):
        ts = DAY0 + day * DAY
        t.observe_session("a", f"b{i}", ts)
        assert not t.touch("a", "k", f"b{i}", ts, share=False).established
    assert _rec(store).keys["k"].days == [20_009]


def test_touch_without_a_counted_session_keeps_its_own_day() -> None:
    """With no session counted for the agent (the table used without ``observe_session``), there
    is no current day to count toward: the touch's own day stands."""
    t = HoldTable(store := DictStore(), FROZEN_RULE)
    t.touch("a", "k", "s1", DAY0 + 5 * DAY)
    assert _rec(store).day is None
    assert _rec(store).keys["k"].days == [20_005]


def test_threshold_is_at_least_one_session() -> None:
    # tiny share: ceil(share * D) rounds up to one flagged session, never zero
    t = HoldTable(DictStore(), EngineConfig().replace(hold_min_share=1e-9, hold_min_days=2))
    for s in ("s1", "s2", "s3"):
        t.touch("a", "k", s, DAY0)  # no session observed at all: D = 0, still needs 1
    assert t.touch("a", "k", "s4", DAY0 + DAY).established


def test_qualified_day_stays_qualified_and_tally_is_dropped() -> None:
    store = DictStore()
    t = HoldTable(store, SHARE)
    for s in range(20):
        t.observe_session("a", f"s{s}", DAY0)
    t.touch("a", "k", "s0", DAY0)
    t.touch("a", "k", "s1", DAY0)  # 2 of 20: day qualifies
    e = _rec(store).keys["k"]
    assert e.days == [20_000] and e.tally == []
    for s in range(20, 100):  # the denominator grows past the threshold later that day
        t.observe_session("a", f"s{s}", DAY0)
    t.touch("a", "k", "s2", DAY0)
    assert e.days == [20_000] and e.tally == []


def test_share_one_needs_every_session() -> None:
    store = DictStore()
    t = HoldTable(store, EngineConfig().replace(hold_min_share=1.0, hold_min_days=2))
    for s in range(3):
        t.observe_session("a", f"s{s}", DAY0)
    t.touch("a", "k", "s0", DAY0)
    t.touch("a", "k", "s1", DAY0)
    assert _rec(store).keys["k"].days == []
    t.touch("a", "k", "s2", DAY0)
    assert _rec(store).keys["k"].days == [20_000]


def _sequence() -> list[tuple[str, str, str, int]]:
    """A deterministic in-order mix of agents, keys, sessions and days."""
    out = []
    for i in range(600):
        day = i // 60
        key = "k0" if i % 3 else f"k{1 + (i // 3) % 4}"  # one frequent key, LRU churn on others
        out.append((f"a{i % 2}", key, f"s{(i * 13) % 11}", DAY0 + day * DAY + i))
    return out


@pytest.mark.parametrize("share", [0.0, 1e-9])
def test_share_zero_is_todays_rule(share: float) -> None:
    """share 0.0 (and, for in-order calls, any share whose threshold is one session) gives the
    touch sequence of the rule without the share, observe_session calls or not."""
    plain = HoldTable(DictStore(), CFG.replace(hold_max_keys=3))
    store = DictStore()
    shared = HoldTable(store, CFG.replace(hold_max_keys=3, hold_min_share=share))
    a = [plain.touch(*x) for x in _sequence()]
    b = []
    for agent, key, session, ts in _sequence():
        shared.observe_session(agent, session, ts)
        b.append(shared.touch(agent, key, session, ts))
    assert a == b
    assert any(x.established for x in a) and not all(x.established for x in a)
    if share == 0.0:
        t = HoldTable(empty := DictStore(), CFG)
        t.observe_session("a", "s1", DAY0)
        assert empty.get(key_hold("a")) is None  # off: no counting work, no record


def test_session_counter_bounded_and_round_trips(tmp_path: Path) -> None:
    store = DictStore()
    t = HoldTable(store, SHARE)
    for s in range(5000):
        t.observe_session("a", f"s{s:05d}", DAY0)
    rec = _rec(store)
    assert len(rec.day_sessions) == 4096  # saturates
    t.touch("a", "k", "s00001", DAY0)
    d = rec.to_dict()
    assert d["day_sessions"] == sorted(rec.day_sessions)
    assert rec.keys["k"].to_dict()["tally"] == ["s00001"]
    path = tmp_path / "s.jsonl"
    store.dump(path)
    after = DictStore()
    after.load(path)
    assert _rec(after).to_dict() == d
    t.observe_session("a", "next", DAY0 + DAY)
    assert (rec.prev_total, len(rec.day_sessions)) == (4096, 1)
    # the round-tripped table counts on identically
    t2 = HoldTable(after, SHARE)
    t2.observe_session("a", "next", DAY0 + DAY)
    assert _rec(after).to_dict() == rec.to_dict()


# Known limits of the day and share rule at the frozen constants (decision 011,
# docs/decisions/011-a2-hold-flagged.md, "Open failures of the frozen candidate"). These tests
# pass today: they record what the rule does, not what it should do, so that a change to it is
# seen. FROZEN_RULE is EngineConfig() unchanged (share 0.10, 3 sessions, 3 days).
FROZEN_RULE = EngineConfig()


def _busy_day(t: HoldTable, day: int, n: int = 40, flagged: int = 0) -> None:
    """``n`` sessions of agent "a" on ``day``; the key "k" is flagged in the last ``flagged`` of
    them, each counted before it is touched (as the engine does)."""
    for s in range(n):
        ts = DAY0 + day * DAY + s
        t.observe_session("a", f"d{day}s{s}", ts)
        if s >= n - flagged:
            t.touch("a", "k", f"d{day}s{s}", ts)


def test_known_limit_011_first_session_after_an_idle_day_qualifies_its_day_alone() -> None:
    """Known limit (decision 011, reachable in ordinary operation): after a day with no session
    the previous-day total is 0, so the first session of the day is the whole denominator and a
    key flagged in it qualifies the day alone. An agent that runs 40 sessions a day, idle every
    other day, gets a key accepted from three lone first-of-day sessions; flagged in one of its
    40 sessions a day without idle days, the same key is never accepted."""
    assert (FROZEN_RULE.hold_min_share, FROZEN_RULE.hold_min_sessions) == (0.10, 3)
    assert FROZEN_RULE.hold_min_days == 3
    idle = HoldTable(store := DictStore(), FROZEN_RULE)
    _busy_day(idle, 0)
    touches = []
    for day in (2, 4, 6):  # days 1, 3 and 5 have no session
        ts = DAY0 + day * DAY
        idle.observe_session("a", f"d{day}first", ts)
        touches.append(idle.touch("a", "k", f"d{day}first", ts).established)
        _busy_day(idle, day, n=39)
    assert touches == [False, False, True]
    assert _rec(store).keys["k"].days == [20_002, 20_004, 20_006]

    busy = HoldTable(DictStore(), FROZEN_RULE)
    for day in range(10):
        _busy_day(busy, day, flagged=1)
    assert not busy.touch("a", "k", "d9s39", DAY0 + 9 * DAY + 39).established


def test_known_limit_011_any_of_the_first_ten_sessions_after_an_idle_day_qualifies_alone() -> None:
    """Known limit (decision 011, reachable in ordinary operation): after an idle day the
    denominator is the sessions seen so far that day, so at the frozen share one flagged session
    among the day's first ten qualifies the day alone; from the eleventh on it takes two."""
    assert FROZEN_RULE.hold_min_share == 0.10
    for seen, qualifies in ((10, True), (11, False)):
        t = HoldTable(store := DictStore(), FROZEN_RULE)
        _busy_day(t, 0)
        _busy_day(t, 2, n=seen, flagged=1)  # day 1 has no session; the key is in the last one
        assert (_rec(store).keys["k"].days == [20_002]) is qualifies, seen


def test_known_limit_011_forward_dated_calls_accept_a_key_on_a_busy_agent() -> None:
    """Known limit (decision 011, reachable only by a caller that controls ``ts_unix_ms``): the
    rule trusts the envelope's timestamp forward as well as backward. Straight after a 40-session
    day, three calls dated two days apart each open a new day after a gap (previous-day total 0,
    denominator 1), so each qualifies its day alone and the key is accepted."""
    t = HoldTable(store := DictStore(), FROZEN_RULE)
    _busy_day(t, 0)
    touches = []
    for i, day in enumerate((2, 4, 6)):
        ts = DAY0 + day * DAY
        t.observe_session("a", f"x{i}", ts)
        touches.append(t.touch("a", "k", f"x{i}", ts).established)
    assert touches == [False, False, True]
    assert _rec(store).day == 20_006  # the agent's counter now sits on the forward date


def test_known_limit_011_one_far_future_call_pins_the_daily_counter() -> None:
    """Known limit (decision 011, reachable only by a caller that controls ``ts_unix_ms``, or a
    clock once set far ahead): the counter's day only moves forward, so after one envelope dated
    far ahead every later session counts toward that one day, up to the 4096 cap, and the
    denominator never falls back. A key flagged in 8 of an agent's 40 sessions a day, accepted
    on day 2 without that call, is never accepted with it."""
    far = 100_000  # days after DAY0
    plain = HoldTable(DictStore(), FROZEN_RULE)
    _busy_day(plain, 0, flagged=8)
    _busy_day(plain, 1, flagged=8)
    _busy_day(plain, 2, flagged=8)
    assert plain.touch("a", "k", "d2s39", DAY0 + 2 * DAY + 39).established

    t = HoldTable(store := DictStore(), FROZEN_RULE)
    t.observe_session("a", "future", DAY0 + far * DAY)
    for day in range(110):
        _busy_day(t, day, flagged=8)
    rec = _rec(store)
    assert rec.day == 20_000 + far
    assert len(rec.day_sessions) == 4096  # saturated: the share needs 410 flagged sessions
    assert not t.touch("a", "k", "d109s39", DAY0 + 109 * DAY + 39).established
    assert rec.keys["k"].days == [20_000 + far]  # every touch counted toward the pinned day


def test_known_limit_011_after_a_far_future_call_only_the_pinned_day_can_qualify() -> None:
    """Known limit (decision 011; same reach as the test above; it fails closed): since the guard
    for back-dated touches, every real-time touch after a far-future envelope is dated before
    the agent's current day and counts toward the pinned day. That one day can qualify; no other
    can until the clock reaches it. A key flagged in 500 of 4200 sessions a day, well above the
    saturated share, for five days is not accepted; without the far-future call it is accepted
    on day 2."""
    far = 100_000
    for pinned in (False, True):
        t = HoldTable(store := DictStore(), FROZEN_RULE)
        if pinned:
            t.observe_session("a", "future", DAY0 + far * DAY)
        for day in range(5):
            _busy_day(t, day, n=4200, flagged=500)
        entry = _rec(store).keys["k"]
        assert entry.established is not pinned
        assert entry.days == ([20_000 + far] if pinned else [20_000, 20_001, 20_002])
