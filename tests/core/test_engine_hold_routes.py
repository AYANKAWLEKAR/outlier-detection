"""A2 hold mode: the routes by which a held call reaches later scores (B3 of
``docs/decisions/evidence/a2-gate/tdd-plan.md`` section 3, and one test per route 2, 5 and 6 of
the numbered route table in ``tdd-plan.md`` section 6, "Routes by which a held call still affects
later scoring").

Engine unit tests on the synthetic agent of ``tests/core/hold_world.py`` under the frozen candidate
unless a test varies one named field. No label reaches the engine; outcomes are ``ALLOWED``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import pytest

from agentfw.core.detectors.base import signed_log1p
from agentfw.core.detectors.magnitude import RESP_FIELD, MagnitudeDetector
from agentfw.core.envelope import ActionEnvelope, Scalar
from agentfw.core.state import (
    key_flow,
    key_mag,
    key_nov,
    key_prereq,
    key_prior_mag,
    key_trans,
)
from tests.core.hold_world import (
    AGENT,
    CUSTOMERS,
    FROZEN,
    HUGE,
    LOOKUP,
    MAG_KEY,
    MIN,
    ORDERS,
    PREREQ_KEY,
    REFUND,
    World,
    accept,
    bare_refund,
    cal_spy,
    day,
    huge_refund,
    require,
    snapshot,
    warm_world,
)

FRESH: Final = "cus_fresh00001"

Step = tuple[str, Callable[[World], ActionEnvelope]]


def _script() -> list[Step]:
    """Held calls of six kinds on day 2, each the last call of its session, sessions 30 minutes
    apart (velocity's 10-minute window empties in between), ordinary sessions in between."""
    t = day(2)
    steps: list[Step] = []

    def at(minute: int) -> int:
        return t + minute * MIN

    def full(s: str, m: int, c: str = CUSTOMERS[0], **kw: Any) -> None:
        steps.append((s, lambda w: w.lookup(s, at(m), c)))
        steps.append((s, lambda w: w.orders(s, at(m + 1), c)))
        steps.append((s, lambda w: w.refund(s, at(m + 2), c, **kw)))

    full("n1", 0)
    full("h-amount", 30, amount=HUGE)  # magnitude
    steps.append(("h-new-id", lambda w: w.lookup("h-new-id", at(60), FRESH)))  # novelty, ID path
    steps.append(("h-skip", lambda w: w.refund("h-skip", at(90))))  # prerequisite skip
    full("h-reason", 120, reason="chargeback")  # novelty, categorical path
    full("h-adjust", 150, adjust=-HUGE)  # magnitude, two-sided field, negative
    full("n2", 180, CUSTOMERS[1])

    def rate(s: str, c: str) -> Callable[[World], ActionEnvelope]:
        return lambda w: w.lookup(s, at(210), c)

    for j in range(12):  # call rate: twelve one-call sessions in one minute
        s = f"h-rate{j:02d}"
        steps.append((s, rate(s, CUSTOMERS[j % 6])))
    full("n3", 240, CUSTOMERS[2])
    return steps


def _drive(w: World, steps: list[Step], skip: frozenset[int] = frozenset()) -> list[int]:
    """Run the script (``skip``: indices built but not run); the indices the engine held."""
    held: list[int] = []
    for i, (_, make) in enumerate(steps):
        e = make(w)
        if i in skip:
            continue
        if w.held(e):
            held.append(i)
    return held


def _nov_counts(data: dict[str, Any]) -> tuple[int, int, int]:
    return data["n_total"], data["n_singletons"], data["n_distinct"]


def test_b3_held_calls_reach_protected_state_only_by_the_listed_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforces: existing E5

    The scope of the list itself is P4's. After held calls of six kinds (magnitude spike on a
    one-sided and on a two-sided field, a new identifier, a new categorical value, a skipped
    prerequisite, a call-rate burst), every record equals that of a twin given the same script
    without the held calls, except for the listed engine routes: velocity's refused minutes
    (route 1), the recurrence table and daily session count (routes 2 and 5, not compared), the
    calibrator's threshold-valued samples (route 3; its real-score samples are identical), and the
    novelty counts of the held new identifier (route 4, revision 2). Session-context routes (6) do
    not arise: each held call is the last call of its session.
    """
    steps = _script()
    w, twin = warm_world(), warm_world()
    fed, fed_twin = cal_spy(w.eng, monkeypatch), cal_spy(twin.eng, monkeypatch)
    held = _drive(w, steps)
    kinds = {"h-rate" if steps[i][0].startswith("h-rate") else steps[i][0] for i in held}
    require(
        {"h-amount", "h-new-id", "h-skip", "h-reason", "h-adjust", "h-rate"} <= kinds,
        f"held: {sorted(kinds)}",
    )
    require(all(steps[i][0].startswith("h-") for i in held), "an ordinary call was held")
    require(
        all(i + 1 == len(steps) or steps[i + 1][0] != steps[i][0] for i in held),
        "a held call is not the last of its session",
    )
    require(not _drive(twin, steps, frozenset(held)), "the twin held a call")
    a, b = snapshot(w.eng), snapshot(twin.eng)
    counted = key_nov(AGENT, LOOKUP, "customer_id")
    assert set(a) - {k for k, v in a.items() if v[0] == "hold"} == set(b) - {
        k for k, v in b.items() if v[0] == "hold"
    }
    for k, (kind, data) in a.items():
        if kind in ("hold", "cal"):
            continue
        other = b[k][1]
        if kind == "vel":
            data = {f: v for f, v in data.items() if f != "refused"}
            other = {f: v for f, v in other.items() if f != "refused"}
        if k == counted:
            assert data["seen"] == other["seen"], k
            n = w.stats()["nov_counted"]
            assert _nov_counts(data) == tuple(c + n for c in _nov_counts(other)), k
            assert n == 1
            continue
        assert data == other, k
    assert [v for kind, v in fed if kind == "obs"] == [v for kind, v in fed_twin if kind == "obs"]
    assert fed_twin == [(kind, v) for kind, v in fed_twin if kind == "obs"]
    assert {kind for kind, _ in fed} == {"obs", "cens"}


# -- route 5: the daily session count -------------------------------------------------------------


@pytest.mark.parametrize("others", [0, 10])
def test_route5_held_calls_count_in_the_daily_session_denominator(others: int) -> None:
    """Characterizes: route 5, held calls in the daily session count behind hold_min_share

    Stated in revision 1 (``EngineConfig.hold_min_share``, engine docstring): every call's session
    is counted, held calls included. A key flagged in one session of a day qualifies that day
    when the agent has no other session; when ten other sessions that day hold nothing but a held
    call of another key, the denominator is eleven, the share needs two sessions, and the day does
    not qualify.
    """
    w = warm_world()
    for j in range(others):
        e = bare_refund(w, f"z{j}", day(2) + j * MIN)
        require(w.key(e) == PREREQ_KEY and w.held(e), "other session's call not held")
    e = huge_refund(w, "k1", day(2) + 30 * MIN)
    require(w.key(e) == MAG_KEY and w.held(e), "key call not held")
    entry = w.entry(MAG_KEY)
    assert entry is not None
    assert entry.days == ([day(2) // 86_400_000] if others == 0 else [])


# -- route 6: session context carried by the harness's tracker -----------------------------------


def test_route6_held_call_satisfies_later_prerequisites_and_transitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Characterizes: route 6, a held call's tool in later calls' prior_tools

    Listed in the design ("Session context (prior_tools, prev_response) is carried on the
    envelope by the normalizer, not in engine state, so it is unaffected"). A held lookup of a new
    customer is still the previous tool of the session's next call and a prerequisite present for
    the refund after it: both are scored as ordinary and learned, including the transition from
    the held tool and the prerequisite count it satisfies. Without the held lookup the same two
    calls are flagged (unseen start transition, missing prerequisite) and held. The held lookup's
    response count also reaches its tool's response reference and pooled prior through the next
    call (route 6b).
    """
    w = warm_world()
    s, t = "s1", day(2)
    twin = w.fork()
    trans0, prereq0 = (
        snapshot(w.eng)[key_trans(AGENT)][1],
        snapshot(w.eng)[key_prereq(AGENT, REFUND)][1],
    )
    require(w.held(w.lookup(s, t, FRESH)), "lookup not held")
    resp, priors = _resp_pushes(w, monkeypatch), _resp_priors(w, monkeypatch)
    assert not w.held(w.orders(s, t + MIN))
    assert not w.held(w.refund(s, t + 2 * MIN))
    trans1, prereq1 = (
        snapshot(w.eng)[key_trans(AGENT)][1],
        snapshot(w.eng)[key_prereq(AGENT, REFUND)][1],
    )
    assert trans1["c1"][LOOKUP][ORDERS] == trans0["c1"][LOOKUP][ORDERS] + 1
    assert prereq1["cnt"][LOOKUP] == prereq0["cnt"][LOOKUP] + 1
    assert resp == [(LOOKUP, (1,)), (ORDERS, (3,))]
    assert priors == [(LOOKUP, signed_log1p(1)), (ORDERS, signed_log1p(3))]
    assert twin.held(twin.orders(s, t + MIN))
    assert twin.held(twin.refund(s, t + 2 * MIN))


def _resp_pushes(w: World, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, tuple[Scalar, ...]]]:
    pushes: list[tuple[str, tuple[Scalar, ...]]] = []
    [mag] = [d for d in w.eng._detectors if isinstance(d, MagnitudeDetector)]
    push = mag._push

    def spy(agent: str, tool: str, path: str, values: tuple[Scalar, ...]) -> None:
        if path == RESP_FIELD:
            pushes.append((tool, values))
        push(agent, tool, path, values)

    monkeypatch.setattr(mag, "_push", spy)
    return pushes


def _resp_priors(w: World, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, float]]:
    """Pooled-prior pushes under the response field: (tool, signed_log1p(item_count))."""
    pushes: list[tuple[str, float]] = []
    observe = w.eng.priors.observe_numeric

    def spy(tool: str, path: str, y: float) -> None:
        if path == RESP_FIELD:
            pushes.append((tool, y))
        observe(tool, path, y)

    monkeypatch.setattr(w.eng.priors, "observe_numeric", spy)
    return pushes


def test_route6_held_call_response_count_enters_the_reference_via_its_successor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Characterizes: route 6, a held call's response item_count learned by the next call

    Accepted departure (user decision, 2026-11-27; design addendum of that date). When found it
    was in no governing document: E5 lists "the response item_count reference" as not learned for
    a held call, and the design calls prev_response session context that is "unaffected". But
    magnitude scores and learns a response's item_count on the call after it,
    and the engine feeds the same value to the pooled priors (``Engine._observe_priors``, on under
    the frozen ``priors_mode="all"`` and ``mag_resp_signal=True``): a held call's own response
    therefore enters ``__resp__.item_count`` of its tool, and that tool's pooled prior, as soon as
    the next call of the session is learned.
    """
    w = warm_world()
    s, t = "s1", day(2)
    w.prelude(s, t)
    held = w.orders(s, t + 2 * MIN, items=6, status="closed")
    require(w.held(held), "orders call not held")
    ref, prior = key_mag(AGENT, ORDERS, RESP_FIELD), key_prior_mag(ORDERS, RESP_FIELD)
    before = snapshot(w.eng)
    pushes, priors = _resp_pushes(w, monkeypatch), _resp_priors(w, monkeypatch)
    nxt = w.refund(s, t + 3 * MIN)
    require(not w.held(nxt), "refund held")
    after = snapshot(w.eng)
    assert pushes == [(ORDERS, (6,))]
    assert priors == [(ORDERS, signed_log1p(6))]
    assert after[ref] != before[ref]
    assert after[prior] != before[prior]


def test_route6_held_call_ids_count_as_present_for_a_later_write() -> None:
    """Characterizes: route 6, a held call's identifiers in later calls' session_ids_seen

    Accepted departure (user decision, 2026-11-27; design addendum of that date). When found it
    was in no governing document (the design names prior_tools and prev_response as session
    context, not the session's identifier set). A held call's customer id enters the
    session's identifier set; a later refund of that customer is then not an id-flow miss and is
    learned, counting the id as present. Without the held call the same refund is a flow miss,
    flagged and held.
    """
    w = warm_world()
    s, t = "s1", day(2)
    w.prelude(s, t)
    twin = w.fork()
    flow = key_flow(AGENT, REFUND, "customer_id")
    f0 = snapshot(w.eng)[flow][1]
    require(w.held(w.orders(s, t + 2 * MIN, CUSTOMERS[1], status="closed")), "orders not held")
    assert not w.held(w.refund(s, t + 3 * MIN, CUSTOMERS[1]))
    f1 = snapshot(w.eng)[flow][1]
    assert (f1["present"], f1["total"]) == (f0["present"] + 1, f0["total"] + 1)
    miss = twin.refund(s, t + 3 * MIN, CUSTOMERS[1])
    require(twin.key(miss) == f"{REFUND}|sequence||flow:customer_id", "twin not a flow miss")
    assert twin.held(miss)


# -- route 2: the recurrence table's bound --------------------------------------------------------


def test_route2_held_calls_of_new_keys_evict_an_accepted_key() -> None:
    """Characterizes: route 2, least-recently-seen eviction from the recurrence table

    Listed in the design ("The table is bounded per agent (hold_max_keys, least recently seen
    evicted)"). ``hold_max_keys=3`` (frozen: 4096) to see it with few calls: three held calls of
    new keys evict an accepted key, whose next call is held again as if never seen.
    """
    w = warm_world(FROZEN.replace(hold_max_keys=3))
    accept(w, huge_refund, MAG_KEY)
    for j in range(3):
        require(w.held(w.lookup(f"e{j}", day(5) + j * MIN, f"cus_fresh{j:05d}")), "not held")
    assert w.entry(MAG_KEY) is None
    e = huge_refund(w, "after", day(5) + 30 * MIN)
    assert w.held(e)
    assert not w.established(MAG_KEY)


def test_route2_once_per_session_and_key_is_bounded_by_16_recent_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Characterizes: route 2/3, "once per (session, key)" remembers only the last 16 sessions

    Accepted departure (user decision, 2026-11-27; design addendum of that date). When found it
    was in no governing document: the design says the calibrator takes at most one sample per
    (session, key); ``HoldEntry.recent`` (``agentfw/core/hold.py``) keeps only the last
    16 sessions of a key. After 16 other sessions touch the key, a call of the first session counts
    as that session's first touch again and gives the calibrator a second threshold sample.
    """
    w = warm_world()
    fed = cal_spy(w.eng, monkeypatch)
    sessions = ["s00", *(f"s{j:02d}" for j in range(1, 17)), "s00"]
    for i, s in enumerate(sessions):
        e = huge_refund(w, s, day(2) + i * 10 * MIN)
        require(w.key(e) == MAG_KEY, f"call {i} key {w.key(e)}")
        require(w.held(e), f"call {i} not held")
    cens = [v for kind, v in fed if kind == "cens"]
    assert len(cens) == len(sessions)  # s00 twice: 18 samples for 17 distinct sessions
