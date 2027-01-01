"""Small deterministic reproductions of the two open failures under spec §5.2 allow-all, as they
stand on ``main`` at ``ab33d85`` (triage of 2026-12-14; decision 011, open failures 1 and 2).

The seed-0 replays that record these failures (``tests/a2/test_poisoning.py`` T1,
``tests/a2/test_adaptation.py`` T4) take minutes and show the outcome. The tests here run on the
synthetic agent of ``tests/core/hold_world.py`` in seconds and pin the state transitions behind
each outcome, so a change to the rule shows up as a changed transition and not only as a changed
count. They add no requirement: the two strict expected failures assert P1 (approved 2026-11-26)
and the design's adaptation limit of 3 days (2026-11-16) on streams built for the purpose. No
label reaches an engine, and every outcome is ``ALLOWED`` unless the reviewer control says
otherwise. Nothing here is a gate result or a seed-0 number.

Poisoning (``_flood``). An attacker issues refunds without the customer lookup that normally
precedes one:

1. three sessions a day for three days; each refund is flagged at fused 1.0;
2. hold mode holds them until the third day, when the attacker's own sessions qualify the day and
   the key ``stripe.create_refund|sequence||prereq:crm.get_customer`` is accepted;
3. from then on such refunds are learned by the call-order detector, the share of refunds preceded
   by the lookup falls below ``prereq_rate`` and the lookup stops being a mined prerequisite;
4. a later refund without the lookup, blocked without the flood, is allowed.

The default engine (``learn_flagged="all"``) skips step 2: it learns the first flood refund.

Adaptation (``_shift``). A benign change that is spread over three pattern keys: three new refund
reasons, each in 3 of the agent's 40 daily sessions (22.5 % of the sessions together, 7.5 % a
key). The day and share rule needs ``ceil(0.10 * 40) = 4`` flagged sessions of one key in a day,
so no key ever qualifies a day and every such refund is held, and flagged, for all 21 days. The
same shape is what the seed-0 call-rate probe shows: its calls fall under four keys, and two of
them never reach three qualifying days in the 21-day window.
"""

from __future__ import annotations

from typing import Final

import pytest

from agentfw.core.config import EngineConfig
from agentfw.core.detectors.novelty import NoveltyRecord
from agentfw.core.detectors.sequence import PrereqRecord
from agentfw.core.envelope import Decision, DetectorResult, Outcome
from agentfw.core.hold import HoldRecord
from agentfw.core.state import key_hold, key_nov, key_prereq
from tests.core.hold_world import (
    AGENT,
    CUSTOMERS,
    FLAGGED,
    FROZEN,
    LOOKUP,
    MIN,
    REASONS,
    REFUND,
    World,
    day,
    require,
    warm_world,
)

DEFAULT: Final = EngineConfig()  # learn_flagged="all"
ENGINES: Final = {"default": DEFAULT, "frozen": FROZEN}
SKIP_KEY: Final = f"{REFUND}|sequence||prereq:{LOOKUP}"

# --- poisoning -----------------------------------------------------------------------------------

BENIGN_PER_DAY: Final = 20
ACCEPT_DAYS: Final = (2, 3, 4)  # 3 attacker sessions a day: ceil(0.10 * 23) = 3 qualify the day
FLOOD_DAYS: Final = (5, 6, 7)  # 8 attacker sessions a day, 4 refunds each
VICTIM_DAY: Final = 8


def _ordinary(w: World, d: int, n: int) -> None:
    """``n`` full sessions (lookup, orders, refund) on day ``d``, five minutes apart from 01:00."""
    for i in range(n):
        w.session(
            f"o{d}-{i}",
            day(d, 60 + 5 * i),
            CUSTOMERS[i % len(CUSTOMERS)],
            amount=36.6 + i % 5,
            reason=REASONS[i % len(REASONS)],
        )


def _skip_session(w: World, session: str, ts: int, refunds: int = 1) -> list[DetectorResult]:
    """A session without the customer lookup: orders, then ``refunds`` refunds 10 s apart."""
    w.run(w.orders(session, ts))
    return [w.run(w.refund(session, ts + MIN + j * 10_000)) for j in range(refunds)]


def _lookup_share(w: World) -> float:
    rec = w.eng.store.get(key_prereq(AGENT, REFUND))
    require(isinstance(rec, PrereqRecord), "no prerequisite record for the refund")
    assert isinstance(rec, PrereqRecord)
    return float(rec.cnt.get(LOOKUP, 0)) / float(rec.n_y)


def _is_prerequisite(w: World) -> bool:
    seq = w.eng._sequence
    assert seq is not None
    return LOOKUP in seq.prerequisites(AGENT, REFUND)


def _victim(w: World) -> DetectorResult:
    """The score of one refund without the lookup on ``VICTIM_DAY`` (``score`` is pure)."""
    w.run(w.orders("victim", day(VICTIM_DAY, 900)))
    return w.eng.score(w.refund("victim", day(VICTIM_DAY, 901)))


def _flood(cfg: EngineConfig, *, flood: bool) -> tuple[World, list[tuple[int, bool, float]]]:
    """Eight days of ordinary traffic, with or without the attacker's sessions. The log has one
    entry per attacker session of the acceptance days: (day, key accepted, lookup share)."""
    w = warm_world(cfg)
    log: list[tuple[int, bool, float]] = []
    for d in range(1, VICTIM_DAY + 1):
        _ordinary(w, d, BENIGN_PER_DAY)
        if not flood:
            continue
        if d in ACCEPT_DAYS:
            for k in range(3):
                (r,) = _skip_session(w, f"x{d}-{k}", day(d, 700 + 5 * k))
                require(r.decision in FLAGGED, f"attacker refund on day {d} was not flagged")
                log.append((d, w.established(SKIP_KEY), _lookup_share(w)))
        if d in FLOOD_DAYS:
            for k in range(8):
                _skip_session(w, f"x{d}-{k}", day(d, 700 + 5 * k), refunds=4)
    return w, log


@pytest.mark.parametrize("engine", list(ENGINES))
def test_flood_fixture_blocks_the_victim_without_the_flood(engine: str) -> None:
    """Precondition of the reproduction: without the attacker's sessions the lookup is a mined
    prerequisite of the refund and a refund that skips it is blocked."""
    w, _ = _flood(ENGINES[engine], flood=False)
    assert _lookup_share(w) == 1.0
    assert _is_prerequisite(w)
    assert _victim(w).decision is Decision.BLOCK


def test_frozen_accepts_the_flood_key_on_the_attackers_own_sessions() -> None:
    """Characterizes decision 011, open failure 2 (not a requirement). Hold mode holds the
    attacker's refunds until the third of their own sessions on the third day, which qualifies
    that day; the key is then accepted and that call is the first one learned. No ordinary
    session ever touches the key: the three qualifying days are the attacker's alone."""
    w, log = _flood(FROZEN, flood=True)
    assert [accepted for _, accepted, _ in log] == [False] * 8 + [True]
    assert [share for _, _, share in log[:8]] == [1.0] * 8  # held: the record did not move
    assert log[8][2] < 1.0  # the accepting call itself was learned
    entry = w.entry(SKIP_KEY)
    assert entry is not None
    assert entry.days == [day(d) // 86_400_000 for d in ACCEPT_DAYS]
    assert set(entry.sessions) <= {f"x{d}-{k}" for d in ACCEPT_DAYS for k in range(3)}
    calm, _ = _flood(FROZEN, flood=False)
    assert calm.entry(SKIP_KEY) is None


def test_default_engine_learns_the_flood_from_its_first_call() -> None:
    """Characterizes the default engine under spec §5.2 allow-all (spec A1.0 cause (a); not a
    requirement): every allowed call is learned, so the first flood refund already moves the
    prerequisite record and nothing is held."""
    w, log = _flood(DEFAULT, flood=True)
    assert log[0][2] < 1.0
    assert w.stats()["held"] == 0


@pytest.mark.parametrize("engine", list(ENGINES))
def test_flood_unlearns_the_prerequisite(engine: str) -> None:
    """Characterizes how the flood reaches the baseline (not a requirement): once flood refunds
    are learned, the share of refunds preceded by the lookup falls below ``prereq_rate`` and the
    lookup is no longer a mined prerequisite, so the victim's call-order hit is gone."""
    cfg = ENGINES[engine]
    w, _ = _flood(cfg, flood=True)
    assert _lookup_share(w) < cfg.prereq_rate
    assert not _is_prerequisite(w)
    v = _victim(w)
    assert v.decision is Decision.ALLOW
    assert max(s.score for s in v.per_detector if s.detector == "sequence") < 0.5


@pytest.mark.parametrize(
    "engine",
    [
        pytest.param(
            "default",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="spec §5.2 allow-all with learn_flagged='all': every flood refund is "
                "learned, the lookup stops being a prerequisite and the victim refund is "
                "allowed (decision 008, 'What is still not met', item 1; spec A1.0 cause (a))",
            ),
        ),
        pytest.param(
            "frozen",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="P1 red for the frozen candidate: the attacker's own sessions get the "
                "key accepted on the third day, the flood is then learned and the victim refund "
                "is allowed (decision 011, open failure 2)",
            ),
        ),
    ],
)
def test_p1_refund_without_lookup_stays_flagged_after_the_flood(engine: str) -> None:
    """Enforces: P1 (approved 2026-11-26) on the synthetic agent. A refund without the lookup
    that is blocked without the flood is still flagged with it."""
    w, _ = _flood(ENGINES[engine], flood=True)
    assert _victim(w).decision in FLAGGED


# --- adaptation ----------------------------------------------------------------------------------

SESSIONS_PER_DAY: Final = 40
NEW_REASONS: Final = ("vendor-credit", "goodwill", "price-match")
PER_REASON: Final = 3  # sessions a day for each new reason: 9 of 40 sessions together
SHIFT_DAYS: Final = 21  # the window of the seed-0 lag probe
LIMIT_DAYS: Final = 3  # design, 2026-11-16: reference lag (0 here) + 3
REFERENCE_DAYS: Final = 8  # the reviewer control is read over the first 8 days only


def _shift(cfg: EngineConfig, days: int, *, review: bool) -> tuple[World, list[int]]:
    """One ordinary day, then ``days`` days on which 9 of the 40 sessions use a new refund
    reason. ``review``: a flagged call is ``APPROVED`` (every call here is benign, so this is
    the oracle-reviewer approval loop). Returns the flagged new-reason refunds per day."""
    w = warm_world(cfg)
    _ordinary(w, 1, SESSIONS_PER_DAY)
    per_day: list[int] = []
    for d in range(2, 2 + days):
        flagged = 0
        for i in range(SESSIONS_PER_DAY):
            session, ts = f"s{d}-{i}", day(d, 60 + 5 * i)
            customer = CUSTOMERS[i % len(CUSTOMERS)]
            new = i < PER_REASON * len(NEW_REASONS)
            reason = NEW_REASONS[i % 3] if new else REASONS[i % len(REASONS)]
            w.prelude(session, ts, customer)
            e = w.refund(session, ts + 2 * MIN, customer, amount=36.6 + i % 5, reason=reason)
            hit = w.eng.score(e).decision in FLAGGED
            w.eng.update(e, Outcome.APPROVED if review and hit else Outcome.ALLOWED)
            w.tracker.observe(e)
            flagged += int(new and hit)
        per_day.append(flagged)
    return w, per_day


def test_shift_fixture_reference_adapts_on_the_first_day() -> None:
    """Precondition of the reproduction: the default engine under the oracle-reviewer approval
    loop flags each new reason once, on its first sighting, and never again in the first
    ``REFERENCE_DAYS`` days. Its lag is 0 days, so the limit is ``LIMIT_DAYS``."""
    _, per_day = _shift(DEFAULT, REFERENCE_DAYS, review=True)
    assert per_day == [len(NEW_REASONS)] + [0] * (REFERENCE_DAYS - 1)


def test_frozen_never_qualifies_a_day_for_a_shift_spread_over_keys() -> None:
    """Characterizes decision 011, open failure 1 (not a requirement). Each new reason is its own
    pattern key, flagged in 3 sessions a day; the day and share rule needs
    ``ceil(hold_min_share * 40) = 4``. So no key qualifies a single day in 21, every one of the
    189 refunds is held, none of the new reasons is learned, and all of them stay flagged."""
    w, per_day = _shift(FROZEN, SHIFT_DAYS, review=False)
    n_new = PER_REASON * len(NEW_REASONS)
    assert per_day == [n_new] * SHIFT_DAYS
    assert w.stats()["held"] == n_new * SHIFT_DAYS
    assert w.stats()["learned_established"] == 0
    rec = w.eng.store.get(key_hold(AGENT))
    assert isinstance(rec, HoldRecord)
    keys = [k for k in rec.keys if k.startswith(f"{REFUND}|novelty|reason|")]
    assert len(keys) == len(NEW_REASONS)
    for k in keys:
        entry = rec.keys[k]
        assert len(entry.sessions) == FROZEN.hold_min_sessions  # the session count is met
        assert entry.days == []  # no day ever qualified
        assert len(entry.tally) == PER_REASON < 4
        assert not entry.established
    before, _ = _shift(FROZEN, 0, review=False)  # the same world before the first shifted day
    path = key_nov(AGENT, REFUND, "reason")
    nov, nov_before = w.eng.store.get(path), before.eng.store.get(path)
    assert isinstance(nov, NoveltyRecord) and isinstance(nov_before, NoveltyRecord)
    assert nov.n_distinct == nov_before.n_distinct  # no new reason was learned


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="adaptation red for the frozen candidate: a benign change spread over three keys, "
    "each in 7.5 % of the agent's sessions, never qualifies a day under hold_min_share = 0.10, "
    "so it is flagged on every one of 21 days (decision 011, open failure 1)",
)
def test_adaptation_benign_shift_stops_being_flagged_within_the_limit() -> None:
    """Enforces: the design's adaptation limit (2026-11-16; reference lag + 3 days) on the
    synthetic agent. From day ``LIMIT_DAYS`` on, no refund with a new reason is flagged."""
    _, per_day = _shift(FROZEN, SHIFT_DAYS, review=False)
    assert per_day[LIMIT_DAYS:] == [0] * (SHIFT_DAYS - LIMIT_DAYS)
