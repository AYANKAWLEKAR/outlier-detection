"""A2 hold mode, learning boundaries: T3, B1, B2 and B4 of
``docs/decisions/evidence/a2-gate/tdd-plan.md`` section 3.

Engine unit tests on the synthetic agent of ``tests/core/hold_world.py`` under the frozen candidate
(``CANDIDATES["frozen"]`` of ``tests/a2/candidates.py``, the shipped hold setting) unless a test
varies one named field. No label reaches the engine; outcomes are ``ALLOWED``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import pytest

from agentfw.core.envelope import ActionEnvelope, FieldType, Outcome
from agentfw.core.hold import pattern_key
from agentfw.core.state import (
    key_flow,
    key_mag,
    key_nov,
    key_prereq,
    key_trans,
    key_type,
    key_vel,
)
from tests.core.hold_world import (
    AGENT,
    CUSTOMERS,
    FLAGGED,
    FROZEN,
    HUGE,
    LOOKUP,
    MAG_KEY,
    MIN,
    ORDERS,
    REFUND,
    World,
    accept,
    cal_spy,
    day,
    huge_refund,
    pick,
    require,
    snapshot,
    touch_spy,
    warm_world,
    without_refused,
)

TDD_PLAN: Final = "docs/decisions/evidence/a2-gate/tdd-plan.md"
MAG_NOV: Final = frozenset({"magnitude", "novelty"})
FRESH: Final = "cus_fresh00001"


def _prefix(k: str) -> str:
    return k[: -len("x")]


# -- T3: one calibrator sample per (session, key) for an accepted key -----------------------------


@pytest.mark.parametrize(
    "cal_est",
    [
        "once",
        pytest.param(
            "all",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=(
                    "existing E6: revision 3 (hold_cal_est='all') feeds every call of an "
                    f"accepted key to the calibrator; expected red, {TDD_PLAN} T3"
                ),
            ),
        ),
    ],
)
def test_t3_accepted_burst_reaches_the_calibrator_as_one_sample(
    cal_est: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforces: existing E6

    A key accepted under the frozen rule, then a burst of ten repeats of it inside one session:
    every repeat is learned, and the calibrator receives one sample for the whole burst. Magnitude
    and novelty only: with velocity and sequence on, the learned repeats lower their own magnitude
    score below the money-sum and prerequisite hits, which then take the top hit (other keys).
    """
    w = warm_world(FROZEN.replace(hold_cal_est=cal_est), MAG_NOV)
    accept(w, huge_refund, MAG_KEY)
    w.prelude("burst", day(5))
    n0 = w.stats()["learned_established"]
    touches = touch_spy(w, monkeypatch)
    fed = cal_spy(w.eng, monkeypatch)
    for i in range(10):
        e = w.refund("burst", day(5) + (2 + i) * MIN, amount=HUGE)
        if i == 0:
            require(w.eng.score(e).decision in FLAGGED, "first burst call not flagged")
        w.run(e)
    require({k for k, _ in touches} == {MAG_KEY}, f"burst keys {touches}")
    require(w.stats()["learned_established"] - n0 == len(touches), f"stats {w.stats()}")
    assert [kind for kind, _ in fed] == ["obs"], fed


# -- B1: score before update ------------------------------------------------------------------


def _huge_after_prelude(w: World, session: str = "h1") -> ActionEnvelope:
    w.prelude(session, day(2))
    return w.refund(session, day(2) + 2 * MIN, amount=HUGE)


def test_b1_held_call_uses_the_score_time_key_and_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforces: existing E2

    The held call's pattern key and the threshold given to the calibrator are the ones ``score``
    computed before the call moved anything.
    """
    w = warm_world()
    e = _huge_after_prelude(w)
    touches, fed = touch_spy(w, monkeypatch), cal_spy(w.eng, monkeypatch)
    r = w.eng.score(e)
    require(r.decision in FLAGGED and r.threshold is not None, "not flagged")
    w.eng.update(e, Outcome.ALLOWED)
    assert [k for k, _ in touches] == [pattern_key(e, r.per_detector, w.cfg)]
    assert fed == [("cens", r.threshold)]
    assert w.stats()["held"] == 1


def test_b1_accepted_call_feeds_the_score_time_fused_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforces: existing E2

    An accepted call's detectors are updated before the calibrator in ``update``; the calibrator
    still receives the fused score ``score`` computed, not a score of the moved state.
    """
    w = warm_world()
    accept(w, huge_refund, MAG_KEY)
    e = _huge_after_prelude(w, "x4")
    fed = cal_spy(w.eng, monkeypatch)
    r = w.eng.score(e)
    w.eng.update(e, Outcome.ALLOWED)
    require(w.stats()["learned_established"] == 2, f"stats {w.stats()}")  # acceptance + e
    assert fed == [("obs", r.fused_score)]


def test_b1_state_moved_between_score_and_update_does_not_re_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforces: existing E2

    ``score(x)``, then another call is learned unscored (it moves the threshold and the amount
    reference), then ``update(x)``: the hold decision is the cached one (same key, the threshold of
    ``score`` time), not a silent re-score of the moved state.
    """
    w = warm_world()
    x = _huge_after_prelude(w)
    r = w.eng.score(x)
    require(r.decision in FLAGGED and r.threshold is not None, "not flagged")
    other = w.refund("o1", day(2) + 30 * MIN, CUSTOMERS[1], amount=2 * HUGE)
    w.eng.update(other, Outcome.ALLOWED)  # unscored: learned as today, the cache is x's
    require(w.eng.calibrator.threshold(AGENT) != r.threshold, "threshold did not move")
    touches, fed = touch_spy(w, monkeypatch), cal_spy(w.eng, monkeypatch)
    w.eng.update(x, Outcome.ALLOWED)
    assert [k for k, _ in touches] == [pattern_key(x, r.per_detector, w.cfg)]
    assert fed == [("cens", r.threshold)]
    assert w.stats()["held"] == 1


def _unscored(w: World, x: ActionEnvelope) -> None:
    w.eng.update(x, Outcome.ALLOWED)


def _other_cached(w: World, x: ActionEnvelope) -> None:
    y = w.refund("y1", x.ts_unix_ms + MIN, CUSTOMERS[2], amount=3 * HUGE)
    require(w.eng.score(y).decision in FLAGGED, "y not flagged")
    w.eng.update(x, Outcome.ALLOWED)  # the cache holds y's score


@pytest.mark.parametrize("how", [_unscored, _other_cached], ids=["unscored", "other-cached"])
def test_b1_call_without_its_own_score_is_learned_as_today(
    how: Callable[[World, ActionEnvelope], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforces: existing E2

    A flagged-if-scored call that reaches ``update`` without its own cached score is not re-scored
    for a hold decision: it never touches the recurrence table and is learned as today (the same
    state as a ``learn_flagged="all"`` twin given the same calls, the daily session count apart).
    """
    w = warm_world()
    x = _huge_after_prelude(w)
    require(w.eng.score(x).decision in FLAGGED, "x would not be flagged")
    w.eng._cache = None
    twin = w.learner()
    touches = touch_spy(w, monkeypatch)
    how(w, x)
    how(twin, x)
    assert touches == []
    assert twin.stats()["learned_unscored"] == 0  # the switch is off: nothing to count
    assert w.stats() == {**twin.stats(), "learned_unscored": 1}
    no_hold = pick(snapshot(w.eng), lambda k, kind: kind != "hold")
    assert no_hold == pick(snapshot(twin.eng), lambda k, kind: kind != "hold")


# -- B2: a held call moves no protected state ------------------------------------------------------

_NOV_PREFIX = _prefix(key_nov(AGENT, REFUND, "x"))
_TYPE_PREFIX = _prefix(key_type(AGENT, REFUND, "x"))

PROTECTED: Final[dict[str, Callable[[str, str], bool]]] = {
    "magnitude-reference": lambda k, kind: (
        k in {key_mag(AGENT, REFUND, "amount"), key_mag(AGENT, REFUND, "adjust")}
    ),
    "response-item-count-reference": lambda k, kind: (
        k == key_mag(AGENT, ORDERS, "__resp__.item_count")
    ),
    "novelty-vocabulary-and-counts": lambda k, kind: k.startswith(_NOV_PREFIX),
    "velocity-history": lambda k, kind: (
        k in {key_vel(AGENT, REFUND), key_vel(AGENT, REFUND, "amount")}
    ),
    "sequence-transitions": lambda k, kind: k == key_trans(AGENT),
    "sequence-prerequisites": lambda k, kind: k == key_prereq(AGENT, REFUND),
    "sequence-id-flow": lambda k, kind: k == key_flow(AGENT, REFUND, "customer_id"),
    "pooled-priors": lambda k, kind: k.startswith("p:"),
    "type-inference": lambda k, kind: k.startswith(_TYPE_PREFIX),
}


@pytest.mark.parametrize("kind", list(PROTECTED))
def test_b2_held_call_moves_no_protected_record(kind: str) -> None:
    """Enforces: existing E5

    One record kind per parameter. A huge refund at the end of an ordinary session is held: the
    kind's records are unchanged (velocity compared without its refused-attempt minutes, route
    1). Control: a ``learn_flagged="all"`` twin given the same call does move them.
    """
    keep = PROTECTED[kind]
    w = warm_world()
    x = _huge_after_prelude(w)
    learner = w.learner()
    before = without_refused(pick(snapshot(w.eng), keep))
    require(bool(before), f"no {kind} record before the call")
    require(w.held(x), "call not held")
    learner.run(x)
    require(without_refused(pick(snapshot(learner.eng), keep)) != before, f"{kind} would not move")
    assert without_refused(pick(snapshot(w.eng), keep)) == before


@pytest.mark.parametrize("hold_cal", ["theta", "skip"])
def test_b2_held_call_gives_the_calibrator_no_real_score(
    hold_cal: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforces: existing E5

    The calibrator never receives a held call's fused score. Route 3 (listed in the design): with
    ``hold_cal="theta"`` (frozen) it receives the score-time threshold, once per (session, key);
    with ``"skip"`` nothing.
    """
    w = warm_world(FROZEN.replace(hold_cal=hold_cal))
    x = _huge_after_prelude(w)
    fed = cal_spy(w.eng, monkeypatch)
    r = w.eng.score(x)
    require(w.held(x), "call not held")
    again = w.refund("h1", x.ts_unix_ms + MIN, amount=HUGE)
    require(w.key(again) == MAG_KEY and w.held(again), "repeat not held under the same key")
    assert fed == ([("cens", r.threshold)] if hold_cal == "theta" else [])


def test_b2_held_call_moves_the_velocity_window_count() -> None:
    """Enforces: existing E5

    Route 1, listed in the design ("still moves: velocity's current-window count"): the held call
    adds one refused-attempt minute, and the next call in the window counts it.
    """
    w = warm_world()
    x = _huge_after_prelude(w)
    twin = w.fork()
    before = _refused(w)
    require(w.held(x), "call not held")
    assert _refused(w) == [*before, x.ts_unix_ms // MIN]
    nxt = w.refund("n1", x.ts_unix_ms + MIN, CUSTOMERS[1])
    assert _window_count(w, nxt) == _window_count(twin, nxt) + 1


def _refused(w: World) -> list[int]:
    return list(snapshot(w.eng)[key_vel(AGENT, REFUND)][1].get("refused", []))


def _window_count(w: World, e: ActionEnvelope) -> int:
    [vel] = [s for s in w.eng.score(e).per_detector if s.detector == "velocity"]
    n = vel.evidence["window_count"]
    assert isinstance(n, int)
    return n


def test_b2_held_call_touches_the_recurrence_table() -> None:
    """Enforces: existing E5

    Route 2, listed in the design: the held call's key gets an entry carrying its session and
    day; it is not established.
    """
    w = warm_world()
    x = _huge_after_prelude(w)
    require(w.entry(MAG_KEY) is None, "key already in the table")
    require(w.held(x), "call not held")
    entry = w.entry(MAG_KEY)
    assert entry is not None
    assert (entry.sessions, entry.established) == (["h1"], False)


def _nov_counts(w: World, tool: str, path: str) -> tuple[tuple[int, int, int], list[object]]:
    _, data = snapshot(w.eng)[key_nov(AGENT, tool, path)]
    return (data["n_total"], data["n_singletons"], data["n_distinct"]), data["seen"]


@pytest.mark.parametrize(
    ("mode", "target", "counted"),
    [
        ("off", "id", False),
        ("id", "id", True),
        ("id", "categorical", False),
    ],
)
def test_b2_novelty_counts_of_a_held_first_sighting(mode: str, target: str, counted: bool) -> None:
    """Enforces: existing E5

    Route 4, a stated departure from E5 (revision 2, ``hold_nov_count``): a held first sighting
    on an ID-typed path counts one new singleton under ``"id"`` (the value itself stays unseen);
    under ``"off"``, and on a non-ID (categorical) path under ``"id"``, nothing moves.
    """
    w = warm_world(FROZEN.replace(hold_nov_count=mode))
    if target == "id":
        tool, path = LOOKUP, "customer_id"
        x = w.lookup("h1", day(2), FRESH)
    else:
        tool, path = REFUND, "reason"
        w.prelude("h1", day(2))
        x = w.refund("h1", day(2) + 2 * MIN, reason="chargeback")
    r = w.eng.score(x)
    top = max(r.per_detector, key=lambda s: s.score)
    require((top.detector, top.field) == ("novelty", path), f"top hit {top}")
    want = FieldType.ID if target == "id" else FieldType.CATEGORICAL
    require(r.field_types is not None and r.field_types[path] is want, "path type")
    counts, seen = _nov_counts(w, tool, path)
    require(w.held(x), "call not held")
    counts2, seen2 = _nov_counts(w, tool, path)
    assert seen2 == seen
    assert counts2 == (tuple(c + 1 for c in counts) if counted else counts)
    assert w.stats()["nov_counted"] == int(counted)


# -- B4: no replay on acceptance ---------------------------------------------------------------


def test_b4_acceptance_learns_only_the_accepting_call_and_later_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforces: existing E6

    Five calls of one key are held over two days (three in one session, two in another), then the
    third session on the third day establishes the key. Every protected record then equals that
    of a ``learn_flagged="all"`` fork taken just before the accepting call and given only it (no
    held call is replayed into a detector), and the calibrator receives only the accepting call's
    fused score. A later call of the session is learned in full (route 7) without a calibrator
    sample; a call in a new session gives one more.
    """
    w = warm_world()
    amounts = iter([6e5, 7e5, 8e5, 9e5, 1e6])
    for d, s, n in ((2, "x1", 3), (3, "x2", 2)):
        w.prelude(s, day(d))
        for i in range(n):
            e = w.refund(s, day(d) + (2 + i) * MIN, amount=next(amounts))
            require(w.key(e) == MAG_KEY and w.held(e), "held phase")
    w.prelude("x3", day(4))
    acc = w.refund("x3", day(4) + 2 * MIN, amount=6.5e5)
    require(w.key(acc) == MAG_KEY, "accepting key")
    learner = w.learner()
    fed = cal_spy(w.eng, monkeypatch)
    r = w.eng.score(acc)
    w.eng.update(acc, Outcome.ALLOWED)
    w.tracker.observe(acc)
    learner.run(acc)
    require(w.established(MAG_KEY), "not established by the accepting call")
    stats = w.stats()
    assert (stats["held"], stats["learned_established"]) == (5, 1)
    assert fed == [("obs", r.fused_score)]
    assert _protected(w) == _protected(learner)
    # route 7: later calls of the accepted key are learned in full
    mag = key_mag(AGENT, REFUND, "amount")
    n0 = snapshot(w.eng)[mag][1]["n"]
    w.run(w.refund("x3", day(4) + 3 * MIN, amount=7.5e5))  # a repeat in the session: no sample
    assert len(fed) == 1
    w.prelude("x4", day(4) + 30 * MIN)
    fed.clear()
    w.run(w.refund("x4", day(4) + 32 * MIN, amount=8.5e5))  # a new session: one sample
    assert [kind for kind, _ in fed] == ["obs"]
    assert snapshot(w.eng)[mag][1]["n"] == n0 + 2
    assert w.stats()["learned_established"] == 3
    assert w.stats()["cal_skipped_repeat"] == 1


def _protected(v: World) -> object:
    """Every record but the recurrence table and the calibrator, velocity without refused."""
    return without_refused(pick(snapshot(v.eng), lambda k, kind: kind not in ("hold", "cal")))
