"""Where new values are nothing new (``learn_per_call``). When so many of an agent's sessions bring
a value nobody had used that one less their share asks nobody, the next one is no reason by itself:
it only backs up another (``docs/decisions/020-opt-in-profiles.md``)."""

from __future__ import annotations

import random
from typing import Final

import orjson
import pytest

from agentfw.core.by_session import SESSIONS_MAX, session_day
from agentfw.core.config import ProfileName, profile_config
from agentfw.core.detectors.novelty import NoveltyDetector, NoveltyRecord
from agentfw.core.engine import Engine
from agentfw.core.envelope import Decision, DetectorScore, FieldType, Outcome
from agentfw.core.fusion import support_line
from agentfw.core.normalize import SessionTracker
from agentfw.core.priors import PooledPriors
from agentfw.core.state import DictStore, key_nov
from tests.core.test_learn_per_call import (
    EACH,
    ON,
    PROFILES,
    T0,
    call,
    cfg,
    desk,
    record,
    reload,
    use,
)
from tests.core.test_novelty import AGENT, CAT, TOOL, StubTypes
from tests.factories import make_env

HF: Final = profile_config("hold-fixed")
RAN: Final = pytest.mark.parametrize("ran", [Outcome.ALLOWED, Outcome.APPROVED])
ALLOW: Final = Decision.ALLOW


def judged(det: NoveltyDetector) -> DetectorScore:
    """What it says about a value nobody ever had, in a session that has not used anything."""
    hits = det.score(call({"currency": "never seen"}, "the next one"), CAT)
    (hit,) = (d for d in hits if d.field == "currency")
    return hit


def is_usual(det: NoveltyDetector) -> bool:
    """Whether that is no reason by itself."""
    return judged(det).evidence.get("supports") == "any"


def brought(det: NoveltyDetector) -> list[bool]:
    """Of each session that is known, whether it brought a new value."""
    return [bool(did) for did in record(det, "currency").sessions.values()]


# -- the record ------------------------------------------------------------------------------------


@pytest.mark.parametrize("visits", [2, 3, 5])
def test_where_cases_come_back_a_new_one_only_backs_up_another_reason(visits: int) -> None:
    """No case stays with one session, which alone would say that everything is used again and a new
    one is news. But every second, third or fifth session brings one."""
    nov = NoveltyDetector(DictStore(), HF)
    for i in range(120):
        use(nov, f"case {i // visits}", session=f"s{i}")
    hit = judged(nov)
    assert hit.evidence["p_unseen"] == pytest.approx(0.0, abs=0.02)
    assert (hit.score, hit.evidence["supports"]) == (support_line(HF), "any")


def test_a_young_record_says_even_less() -> None:
    nov = NoveltyDetector(DictStore(), HF)
    for i in range(6):
        use(nov, "main", session=f"s{i}")
        use(nov, f"case {i}", session=f"s{i}")
    hit = judged(nov)
    assert hit.evidence["supports"] == "any"
    assert hit.score == hit.evidence["unseen_score"] and 0.0 < hit.score < 0.2


def test_a_value_that_is_known_backs_up_nothing() -> None:
    nov = NoveltyDetector(DictStore(), HF)
    for i in range(40):
        use(nov, f"case {i // 2}", session=f"s{i}")
    (hit,) = (d for d in nov.score(call({"currency": "case 3"}, "next"), CAT) if d.field)
    assert hit.score == 0.0 and "supports" not in hit.evidence and is_usual(nov)


@pytest.mark.parametrize(
    ("line", "bring", "usual"),
    [(0.95, 9, False), (0.95, 10, True), (0.9, 12, False), (0.9, 13, True)],
)
def test_so_many_sessions_make_a_new_value_usual(line: float, bring: int, usual: bool) -> None:
    """Of the latest 64 more than 15 %, where a person is asked from .85 on, and than 20 % from .8
    on."""
    nov = NoveltyDetector(DictStore(), HF.replace(cal_fixed=line))
    for i in range(SESSIONS_MAX):
        use(nov, "main", session=f"s{i}")
        if 1 <= i <= bring:
            use(nov, f"side {i}", session=f"s{i}")
    assert is_usual(nov) is usual


def test_two_sessions_with_a_new_value_make_nothing_usual() -> None:
    """However large a share of the few they are."""
    nov = NoveltyDetector(DictStore(), HF)
    for i in range(4):
        for k in range(20):
            use(nov, f"queue {k}", session=f"s{i}")
        assert is_usual(nov) is False
        use(nov, f"case {i}", session=f"s{i}")
    assert is_usual(nov) is True


def test_what_the_first_session_brings_says_nothing_until_there_is_a_second() -> None:
    nov = NoveltyDetector(DictStore(), HF)
    for i in range(60):
        use(nov, f"queue {i}", session="s0")
    assert record(nov, "currency").sessions == {session_day("s0", T0): False}
    use(nov, "queue 1", session="s1")
    use(nov, "queue 1", session="s0")
    assert brought(nov) == [False, False]
    use(nov, "queue 60", session="s0")
    assert brought(nov) == [True, False]


def test_a_session_with_fifty_new_values_is_one_session() -> None:
    nov = NoveltyDetector(DictStore(), HF)
    for i in range(40):
        use(nov, "main", session=f"s{i}")
    for k in range(50):
        use(nov, f"side {k}", session="bulk")
    assert sum(brought(nov)) == 1 and not is_usual(nov)


def test_what_sessions_bring_is_forgotten_after_so_many_others() -> None:
    nov = NoveltyDetector(DictStore(), HF)
    for i in range(30):
        use(nov, "main", session=f"s{i}")
        use(nov, f"case {i}", session=f"s{i}")
    for i in range(30, 30 + SESSIONS_MAX):
        assert is_usual(nov) is (i < 85), i
        use(nov, "main", session=f"s{i}")
    assert len(brought(nov)) == SESSIONS_MAX


@pytest.mark.parametrize("counted", [True, False])
def test_a_held_call_that_ran_shows_what_its_session_brings(counted: bool) -> None:
    """Once, however many of them it makes, and also where the value itself is not counted."""
    nov = NoveltyDetector(DictStore(), HF)
    for i in range(10):
        use(nov, "main", session=f"s{i}", times=6)
    was = record(nov, "currency").n_singletons, record(nov, "currency").n_total
    for i, session in enumerate(("a", "a", "a", "b", "b", "c")):
        assert is_usual(nov) is False
        if counted:
            nov.count_unseen(AGENT, TOOL, "currency", (f"side {i}",), session, T0)
        else:
            nov.note_new(AGENT, TOOL, "currency", session, T0)
    assert is_usual(nov) is True and brought(nov) == [False] * 10 + [True] * 3
    rec = record(nov, "currency")
    assert ((rec.n_singletons, rec.n_total) != was) is counted


def test_a_session_is_noted_only_where_something_is_known() -> None:
    nov = NoveltyDetector(DictStore(), HF)
    nov.note_new(AGENT, TOOL, "currency", "s0", T0)
    assert nov._store.get(key_nov(AGENT, TOOL, "currency")) is None


def test_a_value_of_the_wrong_kind_is_judged_in_full() -> None:
    """A switch that is suddenly a number is no matter of how many new values there are."""
    types = StubTypes({"currency": FieldType.BOOL})
    nov = NoveltyDetector(DictStore(), HF)
    for i in range(60):
        nov.update(call({"currency": f"x{i}"}, f"s{i}"), types)
    (hit,) = (d for d in nov.score(call({"currency": 7}, "next"), types) if d.field == "currency")
    assert hit.evidence["type_violation"] == "bool" and "supports" not in hit.evidence


def test_without_a_fixed_threshold_nobody_can_say_how_many_are_enough() -> None:
    nov = NoveltyDetector(DictStore(), ON)
    for i in range(60):
        use(nov, f"case {i // 2}", session=f"s{i}")
    assert not is_usual(nov) and judged(nov).score > 0.9


def test_a_new_agent_is_judged_by_what_the_sessions_of_the_others_bring() -> None:
    store = DictStore()
    priors = PooledPriors(store, HF)
    for i in range(120):
        priors.observe_values(TOOL, "currency", [f"case {i // 2}"], f"s{i}", T0)
    nov = NoveltyDetector(store, HF, priors)
    use(nov, "case 1", session="t0")
    hit = judged(nov)
    assert hit.evidence["prior_used"] and hit.evidence["supports"] == "any"


def test_what_sessions_bring_survives_a_restart() -> None:
    nov = NoveltyDetector(DictStore(), HF)
    for i in range(80):
        use(nov, f"case {i // 2} of a client", session=f"s{i} of a client")
    rec, again = record(nov, "currency"), reload(record(nov, "currency"))
    assert list(again.sessions.items()) == list(rec.sessions.items())
    assert b"of a client" not in orjson.dumps(rec.to_dict()["sessions"])
    nov._store.put(key_nov(AGENT, TOOL, "currency"), again)
    assert is_usual(nov)


def test_a_session_after_a_record_from_before_can_bring_something_new() -> None:
    """It was not the first one, though nobody noted the others. Without the switch nobody notes
    them again."""
    old = NoveltyRecord()
    for i in range(60):
        old.push(f"case {i}", HF)
    assert old.sessions == {} and "sessions" not in old.to_dict()
    old.push_call(["case 60"], "s60", T0, HF)
    assert list(old.sessions.values()) == [True]
    old.push("case 61", HF)
    assert old.sessions == {}


@EACH
def test_sessions_are_kept_for_values_only_with_the_switch(on: bool) -> None:
    nov = NoveltyDetector(DictStore(), HF.replace(learn_per_call=on))
    for i in range(60):
        use(nov, f"case {i // 2}", session=f"s{i}")
        nov.count_unseen(AGENT, TOOL, "currency", (f"side {i}",), f"s{i}", T0)
    assert bool(record(nov, "currency").sessions) is on
    assert is_usual(nov) is on
    assert ("sessions" in record(nov, "currency").to_dict()) is on
    assert cfg(on).learn_per_call is on


# -- the engine ------------------------------------------------------------------------------------


@PROFILES
@RAN
def test_cases_that_come_back_are_soon_no_question(profile: ProfileName, ran: Outcome) -> None:
    """Each is opened in one session and closed in the next. Counted by who else used it, none is
    new for long, and every new one would be stopped for ever."""
    note = desk(profile)
    flagged = [
        sum(note(i, k, f"case {i - k} of today", ran) is not ALLOW for k in (0, 1))
        for i in range(60)
    ]
    assert sum(flagged) <= 3 and not any(flagged[20:]), flagged


@PROFILES
@RAN
def test_another_way_of_working_is_known_after_ten_sessions(
    profile: ProfileName, ran: Outcome
) -> None:
    """For ten weeks there was one queue. Now every session has a case of its own, and names it in
    ten notes. Where they run without a yes all ten are flagged, which says no more than one. The
    first of the tenth session settles it."""
    note = desk(profile)
    for i in range(70):
        assert {note(i, k, "the usual queue") for k in range(10)} == {ALLOW}
    flagged = [
        sum(note(i, k, f"case {i} of today", ran) is not ALLOW for k in range(10))
        for i in range(70, 120)
    ]
    assert flagged == [1 if ran is Outcome.APPROVED else 10] * 9 + [1] + [0] * 40


@pytest.mark.parametrize(("types", "after"), [("off", 50), ("id", 10), ("all", 10)])
@pytest.mark.parametrize("name", ["case {} of today", "ch_3N{:06d}"])
def test_a_held_call_is_noted_unless_new_values_are_not_counted(
    types: str, after: int, name: str
) -> None:
    """Of words only the session counts, not the value (``hold_nov_count``)."""
    note = desk(HF.replace(hold_nov_count=types))
    for i in range(70):
        assert {note(i, k, name.format(7)) for k in range(10)} == {ALLOW}
    flagged = [note(i, 0, name.format(i)) is not ALLOW for i in range(70, 120)]
    assert flagged == [True] * after + [False] * (50 - after)


@EACH
def test_whose_word_was_held_is_kept_only_with_the_switch(on: bool) -> None:
    store = DictStore()
    note = desk(HF.replace(learn_per_call=on), store)
    for i in range(70):
        assert {note(i, k, "the usual queue") for k in range(10)} == {ALLOW}
    rec = store.get(key_nov(AGENT, "desk.note", "case"))
    assert isinstance(rec, NoveltyRecord)
    n = rec.n_total
    assert note(70, 0, "case 70 of today") is not ALLOW
    assert rec.n_total == n  # as a value it is not counted
    assert list(rec.sessions.values()) == ([False] * 63 + [True] if on else [])


@pytest.mark.parametrize("lenient", [False, True])
def test_a_usual_new_value_is_no_reason_at_all(lenient: bool) -> None:
    """Also where reads are judged as strictly as anything else (``lenient_reads``)."""
    eng, tr = Engine(HF.replace(lenient_reads=lenient)), SessionTracker()
    for i in range(61):
        for k in range(2):
            e = make_env(
                tracker=tr,
                agent_id=AGENT,
                tool_id="desk.note",
                session_id=f"s{i}",
                ts_unix_ms=1_700_000_000_000 + i * 24 * 3_600_000 + k * 60_000,
                args={"case": f"case {i - k} of today"},
            )
            res = eng.score(e)
            if (i, k) != (60, 0):
                eng.update(e, Outcome.ALLOWED)
                tr.observe(e, Outcome.ALLOWED)
                continue
            (hit,) = (d for d in res.per_detector if d.field == "case")
            assert (hit.score, hit.evidence["supports"], res.reasons) == (0.0, "any", ())
            assert hit.evidence["unseen_score"] == pytest.approx(1.0, abs=0.05)


@PROFILES
def test_where_nobody_answers_a_long_first_session_locks_nobody_out(profile: ProfileName) -> None:
    """It writes six hundred notes about one case. All that is flagged is refused, and none of the
    later sessions, each with a case of its own, could ever show that this is how they work."""
    note = desk(profile)
    for k in range(600):
        assert note(0, k, "case 0 of today") is ALLOW
    assert not any(
        note(i, k, f"case {i} of today", None) is not ALLOW for i in range(1, 60) for k in range(20)
    )


@PROFILES
def test_the_queues_of_a_new_tool_are_soon_known(profile: ProfileName) -> None:
    """Each session works on one of ten, and nobody answers. Until all ten have come up a new one is
    no sign of anything."""
    rng, note = random.Random(5), desk(profile)
    flagged = [note(i, 0, f"queue {rng.randrange(10)}", None) is not ALLOW for i in range(200)]
    assert not any(flagged), flagged


@PROFILES
@RAN
def test_beside_another_reason_a_usual_new_value_still_counts(
    profile: ProfileName, ran: Outcome
) -> None:
    """Every session has a case of its own that comes back in the next. A new one with an amount
    that is unusual by itself is stopped earlier than an old one."""
    eng, tr = Engine(profile_config(profile)), SessionTracker()

    def pay(i: int, k: int, case: str, amount: float, outcome: Outcome) -> tuple[float, Decision]:
        e = make_env(
            tracker=tr,
            agent_id=AGENT,
            tool_id="desk.pay",
            session_id=f"s{i}",
            ts_unix_ms=1_700_000_000_000 + i * 24 * 3_600_000 + k * 60_000,
            args={"case": case, "amount": amount},
        )
        res = eng.score(e)
        eng.update(e, outcome)
        tr.observe(e, outcome)
        assert res.decision is not None
        return res.fused_score, res.decision

    for i in range(60):
        for k in (0, 1):
            pay(i, k, f"case {i - k} of today", 40.0 + (i * 7 + k) % 20, ran)
    alone, _ = pay(60, 0, "case 60 of today", 45.0, Outcome.DENIED)
    old, _ = pay(60, 1, "case 58 of today", 75.0, Outcome.DENIED)
    both, _ = pay(60, 2, "case 61 of today", 75.0, Outcome.DENIED)
    assert alone < 0.5 < old < 0.85 and both == pytest.approx(old + HF.fusion_bonus)


@PROFILES
def test_refused_calls_show_nothing(profile: ProfileName) -> None:
    """However many sessions try. A new case is still stopped after thirty of them."""
    note = desk(profile)
    for i in range(70):
        assert {note(i, k, "the usual queue") for k in range(10)} == {ALLOW}
    for i in range(70, 101):
        assert note(i, 0, f"case {i} of today", None) is Decision.BLOCK
