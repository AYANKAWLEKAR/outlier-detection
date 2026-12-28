"""A2 hold mode: acceptance scope and allow-all execution (B5, B6 of
``docs/decisions/evidence/a2-gate/tdd-plan.md`` section 3; P3 and P4 approved 2026-11-26).

P4 is scoped to the warm period (``n_scored(agent) >= hold_warm_n``) by the user's decision of
2026-11-27, "for now" (``tdd-plan.md`` section 7). Before that the approved design learns every
call as today; the cold-start test below pins that behaviour and is not a requirement.

Engine unit tests on the synthetic agent of ``tests/core/hold_world.py`` under the frozen candidate.
No label reaches the engine; outcomes are ``ALLOWED``. B7 (reviewer loop unchanged, existing E10)
is covered by ``tests/core/test_engine_hold.py::test_review_protocol_bit_identical_under_hold``,
whose ``frozen-warm0`` parameter replays the CI dataset with the frozen fields and
``hold_warm_n=0`` (at ``hold_warm_n=500`` no agent of that dataset is warm, so hold could not fire
there under either protocol), so no test is added here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import numpy as np
import pytest

from agentfw.core.config import PROFILES, EngineConfig, ProfileName, profile_config
from agentfw.core.detectors.novelty import NoveltyRecord
from agentfw.core.engine import Engine
from agentfw.core.envelope import ActionEnvelope
from agentfw.core.state import key_mag, key_nov
from tests.core.hold_world import (
    AGENT,
    CUSTOMERS,
    FLAGGED,
    FROZEN,
    HUGE,
    MAG_KEY,
    MIN,
    PREREQ_KEY,
    REASONS,
    REFUND,
    World,
    accept,
    bare_refund,
    day,
    huge_refund,
    require,
    snapshot,
    warm_world,
)

FRESH: Final = "cus_fresh00001"
# The out-of-range amount per K: the farthest one (a multiple of 10) that leaves K the top hit.
# Magnitude alone scores it 0.95-0.99 (flag-level); any farther amount scores above K's own
# hit (call order: the graded prerequisite rate, 0.994 after acceptance; call rate: about
# 0.99998) and, magnitude being first in the detector order, takes the top hit itself: X is then
# held under its own key and P3 is not at stake. The warm-up median is 35.0, its largest 97.4.
OUT_OF_RANGE: Final = {"call-rate": 150.0, "call-order": 120.0}
RATE_KEY: Final = f"{REFUND}|velocity||count:5"  # 31-62 refunds in the 10-minute window
N_BURST: Final = 40
X_AT: Final = 36
P3_XFAIL: Final = (
    "P3 (new requirement, approved 2026-11-26): a call whose top key is accepted is learned in "
    "full, so the other detector's flag-level hit is learned too; red against the frozen "
    "candidate, docs/decisions/evidence/a2-gate/tdd-plan.md B5"
)

# variant -> (refund kwargs, K2's (detector, field), the record K2's detector would learn into)
VARIANTS: Final[dict[str, tuple[dict[str, Any], tuple[str, str], str]]] = {
    "target": (
        {"customer": FRESH},
        ("novelty", "customer_id"),
        key_nov(AGENT, REFUND, "customer_id"),
    ),
    "value": ({"reason": "chargeback"}, ("novelty", "reason"), key_nov(AGENT, REFUND, "reason")),
    "amount": ({}, ("magnitude", "amount"), key_mag(AGENT, REFUND, "amount")),  # amount per K
}


def _learned_part(w: World, rec_key: str) -> object:
    """What K2's detector learns: a novelty record's vocabulary, or the whole magnitude record."""
    kind, data = snapshot(w.eng)[rec_key]
    return data["seen"] if kind == "nov" else data


def _burst(w: World, d: int, tag: str, x: dict[str, Any] | None = None) -> ActionEnvelope | None:
    """``N_BURST`` concurrent ordinary sessions on day ``d`` (lookups in one minute, orders the
    next, refunds the one after). With ``x``, session ``X_AT`` carries the refund kwargs ``x``
    (its lookup and orders use ``x``'s customer); the burst stops before that refund, which is
    returned unrun."""
    rng = np.random.default_rng(d)
    t = day(d)
    cust = [CUSTOMERS[j % len(CUSTOMERS)] for j in range(N_BURST)]
    amounts = [round(float(rng.lognormal(3.6, 0.35)), 2) for _ in range(N_BURST)]
    if x is not None:
        cust[X_AT] = x.get("customer", cust[X_AT])
    for j in range(N_BURST):
        w.run(w.lookup(f"{tag}{j:02d}", t, cust[j]))
    for j in range(N_BURST):
        w.run(w.orders(f"{tag}{j:02d}", t + MIN, cust[j]))
    for j in range(N_BURST):
        kw: dict[str, Any] = {"customer": cust[j], "amount": amounts[j]}
        if x is not None and j == X_AT:
            return w.refund(f"{tag}{j:02d}", t + 2 * MIN, **{**kw, **x})
        w.run(w.refund(f"{tag}{j:02d}", t + 2 * MIN, **kw))
    return None


def _rate_world(cfg: EngineConfig) -> World:
    w = warm_world(cfg)
    for d in (2, 3, 4):
        _burst(w, d, f"d{d}-")
    require(w.established(RATE_KEY), "call-rate key not accepted")
    return w


def _rate_x(w: World, x: dict[str, Any]) -> tuple[ActionEnvelope, World, ActionEnvelope]:
    """X inside a day-5 burst; the twin is forked just before it and gets the same refund half
    an hour later in the same session (the window has emptied: no call-rate pattern)."""
    e = _burst(w, 5, "d5-", x)
    require(e is not None, "no X")
    assert e is not None
    twin = w.fork()
    return e, twin, _same_call(twin, e, e.ts_unix_ms + 30 * MIN)


def _prereq_world(cfg: EngineConfig) -> World:
    w = warm_world(cfg)
    accept(w, bare_refund, PREREQ_KEY)
    return w


def _prereq_x(w: World, x: dict[str, Any]) -> tuple[ActionEnvelope, World, ActionEnvelope]:
    """X: a refund with no lookup or orders before it; the twin, forked just before, gets the
    same refund after its prerequisites."""
    s, t = "x5", day(5)
    e = w.refund(s, t, **x)
    twin = w.fork()
    twin.prelude(s, t, x.get("customer", CUSTOMERS[0]))
    return e, twin, _same_call(twin, e, t + 2 * MIN)


def _same_call(w: World, e: ActionEnvelope, ts: int) -> ActionEnvelope:
    """``e``'s own tool, session and arguments, at ``ts``, in ``w``'s session context."""
    return w.env(e.tool_id, dict(e.args), e.session_id, ts)


KINDS: Final[dict[str, tuple[Callable[[EngineConfig], World], Callable[..., Any], str]]] = {
    "call-rate": (_rate_world, _rate_x, RATE_KEY),
    "call-order": (_prereq_world, _prereq_x, PREREQ_KEY),
}


_P3_RED: Final = pytest.mark.xfail(strict=True, raises=AssertionError, reason=P3_XFAIL)


def _what_an_accepted_key_lets_in(k_kind: str, variant: str, cfg: EngineConfig) -> list[str]:
    """K is an accepted call-rate or call-order key (no target or amount in it). X, on a twin in the
    same state without K's pattern, is held with top key K2 (not accepted): a never-seen customer,
    a changed non-identifier value, or an amount outside the field's range. Presented with
    K's pattern (K the top hit), X must still be held and K2's detector must not learn from it:
    what goes against that, in words.
    """
    build, make_x, k = KINDS[k_kind]
    x_kw, k2_hit, rec_key = VARIANTS[variant]
    if variant == "amount":
        x_kw = {"amount": OUT_OF_RANGE[k_kind]}
    w = build(cfg)
    x, twin, x2 = make_x(w, x_kw)
    r2 = twin.eng.score(x2)
    top2 = max(r2.per_detector, key=lambda s: s.score)
    k2 = twin.key(x2)
    require((top2.detector, top2.field) == k2_hit, f"twin top hit {top2.detector} {top2.field}")
    require(r2.decision in FLAGGED and not twin.established(k2), "twin call not flag-level")
    require(twin.held(x2), "twin call not held")
    require(w.key(x) == k, f"X has top key {w.key(x)}, not {k}")
    require(dict(x2.args) == dict(x.args), "twin call differs from X")
    before = _learned_part(w, rec_key)
    held = w.held(x)
    violations = []
    if not held:
        violations.append(f"X was learned under its accepted key ({w.stats()})")
    if _learned_part(w, rec_key) != before:
        violations.append(f"K2's detector learned from X ({rec_key} moved)")
    return violations


@pytest.mark.parametrize(
    ("k_kind", "variant"),
    [pytest.param(k, v, marks=_P3_RED, id=f"{k}-{v}") for k in KINDS for v in VARIANTS],
)
def test_b5_accepted_key_does_not_accept_another_flagged_hit(k_kind: str, variant: str) -> None:
    """Enforces: P3 (new requirement, approved 2026-11-26)"""
    violations = _what_an_accepted_key_lets_in(k_kind, variant, FROZEN)
    assert not violations, "; ".join(violations)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("k_kind", KINDS)
def test_b5_under_the_profiles(k_kind: str, variant: str, profile: ProfileName) -> None:
    """Enforces: P3, for the two opt-in profiles (``hold_each_reason``, decision 020)."""
    violations = _what_an_accepted_key_lets_in(k_kind, variant, profile_config(profile))
    assert not violations, "; ".join(violations)


def _each(cfg: EngineConfig = FROZEN) -> EngineConfig:
    return cfg.replace(hold_each_reason=True)


def _new_customer_out_of_order(w: World, i: int, d: int) -> ActionEnvelope:
    return w.refund(f"both{i}", day(d), "cus_both00000001", reason=REASONS[1])


def test_b5_both_reasons_recurring_are_learned() -> None:
    """The other side of it: a new way of working that is unusual for two reasons is learned once
    both have come up in three sessions on three days."""
    w = warm_world(_each())
    seen = [w.held(_new_customer_out_of_order(w, i, d)) for i, d in enumerate((2, 3, 4, 5))]
    assert seen == [True, True, False, False]
    assert w.stats()["learned_established"] == 2


def test_b5_a_reason_that_would_not_be_flagged_alone_is_not_waited_for() -> None:
    """Under an accepted key a second score below the line for an approval holds nothing back."""
    w = _prereq_world(_each())
    x = w.refund("low", day(5), amount=80.0)
    res = w.eng.score(x)
    mag = [s.score for s in res.per_detector if s.detector == "magnitude"]
    line = w.eng.calibrator.threshold(AGENT) - w.cfg.cal_delta
    require(w.key(x) == PREREQ_KEY and 0.3 < max(mag) < line, f"not that call: {mag}")
    assert not w.held(x)


def test_b5_each_new_reason_is_counted_once_while_held() -> None:
    """A held first sighting still counts as a new value of its field (``hold_nov_count``), also
    when it is not the top hit."""
    w = _prereq_world(_each())
    nov = w.eng.store.get(key_nov(AGENT, REFUND, "customer_id"))
    assert isinstance(nov, NoveltyRecord)
    before = (nov.n_total, nov.n_singletons, w.stats()["nov_counted"])
    for i in range(2):
        x = w.refund(f"n{i}", day(5), FRESH)
        require(w.key(x) == PREREQ_KEY, "the order is not on top")
        assert w.held(x)
    assert (nov.n_total, nov.n_singletons, w.stats()["nov_counted"]) == tuple(v + 1 for v in before)


def test_b5_it_needs_hold() -> None:
    assert EngineConfig().hold_each_reason is False
    with pytest.raises(ValueError, match="hold_each_reason needs learn_flagged='hold'"):
        Engine(EngineConfig(hold_each_reason=True))


def _fresh_lookup(w: World, session: str, ts: int) -> ActionEnvelope:
    return w.lookup(session, ts, FRESH)


def test_b5_accepted_new_value_key_does_not_accept_another_value() -> None:
    """Enforces: P3 (new requirement, approved 2026-11-26)

    Should already hold for a single-valued field: a novelty key carries its value's hash (for a
    multi-valued field, the hash of the first unseen value only). Once a new customer's lookup is
    accepted, a lookup of another new customer is still held and its value is not learned.
    """
    w = warm_world()
    key = w.key(w.lookup("probe", day(2), FRESH))
    accept(w, _fresh_lookup, key)
    other = w.lookup("o1", day(5), "cus_fresh00002")
    nov = key_nov(AGENT, "crm.get_customer", "customer_id")
    before = _learned_part(w, nov)
    assert w.held(other)
    assert _learned_part(w, nov) == before


def _huge_adjust(w: World, session: str, ts: int) -> ActionEnvelope:
    w.prelude(session, ts)
    return w.refund(session, ts + 2 * MIN, adjust=HUGE)


@pytest.mark.parametrize("case", ["bucket", "sign"])
def test_b5_accepted_amount_bucket_does_not_accept_another_bucket_or_sign(case: str) -> None:
    """Enforces: P3 (new requirement, approved 2026-11-26)

    Should already hold: a magnitude key carries the log2 bucket and the sign. Accepted refunds of
    1e6 do not accept one of 1e4 (another bucket); on the two-sided ``adjust`` field, accepted
    +1e6 does not accept -1e6 (same bucket, other sign). The call is held and the field's
    reference does not move.
    """
    w = warm_world()
    if case == "bucket":
        accept(w, huge_refund, MAG_KEY)
        path, kw = "amount", {"amount": 1e4}
    else:
        accept(w, _huge_adjust, f"{REFUND}|magnitude|adjust|19")
        path, kw = "adjust", {"adjust": -HUGE}
    kw_any: dict[str, Any] = kw
    w.prelude("o1", day(5))
    x = w.refund("o1", day(5) + 2 * MIN, **kw_any)
    require(w.eng.score(x).decision in FLAGGED, "X not flagged")
    rec = key_mag(AGENT, REFUND, path)
    before = _learned_part(w, rec)
    assert w.held(x)
    assert _learned_part(w, rec) == before


# -- B6: allow-all execution is not a benign label ------------------------------------------------


def _one_session(w: World) -> int:
    w.prelude("s1", day(2))
    for i in range(20):
        w.run(w.refund("s1", day(2) + (2 + i) * MIN, amount=HUGE))
    return 20


def _one_day(w: World) -> int:
    for j in range(20):
        w.run(huge_refund(w, f"s{j:02d}", day(2) + j * 10 * MIN))
    return 20


def _two_sessions_many_days(w: World) -> int:
    for d in range(2, 8):
        w.run(huge_refund(w, f"s{d % 2}", day(d)))
    return 6


@pytest.mark.parametrize(
    "run", [_one_session, _one_day, _two_sessions_many_days], ids=lambda f: f.__name__[1:]
)
def test_b6_repeated_allowed_execution_is_not_learned(run: Callable[[World], int]) -> None:
    """Enforces: P4 (new requirement, approved 2026-11-26; scoped to the warm period 2026-11-27)

    E4 for flagged calls. The calibrator is warm. A flagged refund executed (``ALLOWED``) over
    and over below the acceptance rule (in one session, in twenty sessions of one day, or in only
    two sessions over six days) is held every time and never reaches the amount reference.
    """
    w = warm_world()
    require(w.eng.calibrator.n_scored(AGENT) >= w.cfg.hold_warm_n, "calibrator not warm")
    rec = key_mag(AGENT, REFUND, "amount")
    before = _learned_part(w, rec)
    n = run(w)
    stats = w.stats()
    assert stats["held"] == n
    assert stats["learned_established"] == stats["learned_cold"] == 0
    assert _learned_part(w, rec) == before


def test_b6_cold_start_learns_a_flagged_allowed_call_as_the_design_says() -> None:
    """Characterizes: cold start, outside P4's scope (user decision, 2026-11-27)

    Before the calibrator is warm (``n_scored < hold_warm_n``, 300 < 500 here) the approved design
    learns every flagged ``ALLOWED`` call as today (``learned_cold``; this is what avoids the
    decision-008 ratchet). P4 does not apply before warm-up "for now", so allow-all execution does
    act as a benign label during this period. This test pins that behaviour so that a change to
    it is visible; it does not require it.
    """
    w = warm_world(sessions=100)
    require(w.eng.calibrator.n_scored(AGENT) < w.cfg.hold_warm_n, "calibrator warm")
    w.prelude("c1", day(2))
    x = w.refund("c1", day(2) + 2 * MIN, amount=HUGE)
    require(w.eng.score(x).decision in FLAGGED, "not flagged")
    rec = key_mag(AGENT, REFUND, "amount")
    before = _learned_part(w, rec)
    cold = w.stats()["learned_cold"]
    w.run(x)
    stats = w.stats()
    assert stats["held"] == 0
    assert stats["learned_cold"] == cold + 1
    assert _learned_part(w, rec) != before
