"""``lenient_reads``: a tool declared a read is not stopped for its place in the order of calls, nor
for a record it names for the first time, up to a number a day
(``docs/decisions/020-opt-in-profiles.md``)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Final

import pytest

from agentfw.core.config import EngineConfig, profile_config
from agentfw.core.detectors.novelty import FRESH_DAYS, FreshRecord, NoveltyRecord
from agentfw.core.engine import Engine
from agentfw.core.envelope import Decision, DetectorResult, DetectorScore, Outcome
from agentfw.core.hints import ToolHint
from agentfw.core.render import render_reason
from agentfw.core.state import key_fresh
from agentfw.core.trajectory.rule_block import backed_up
from tests.core.test_required_steps import KINDS, OFF, taught
from tests.core.test_rule_block import charge, seq, warm
from tests.core.test_sequence_read import AGENT, READ, WRITE, Args, Session, target
from tests.core.test_strict_context import LIST, part, step
from tests.core.test_strict_rules import DAY, FLAGGED
from tests.core.test_strict_rules import ON as RULES

STRICT: Final = RULES.replace(cal_fixed=0.95)
FREE: Final = OFF.replace(lenient_reads=True)
PROFILE: Final = profile_config("hold-fixed")
RAN, YES, NO = Outcome.ALLOWED, Outcome.APPROVED, Outcome.DENIED


# -- its place in the order ------------------------------------------------------------------------


def lister(cfg: EngineConfig, hints: dict[str, ToolHint] = KINDS) -> Engine:
    """An agent that lists, then opens, then writes, every time."""
    return taught(cfg, *[(LIST, READ, WRITE)] * 120, hints=hints)


def test_off_by_default() -> None:
    assert EngineConfig().lenient_reads is False


@pytest.mark.parametrize("base", [OFF, STRICT])
def test_a_read_is_never_stopped_for_its_place_in_the_order(base: EngineConfig) -> None:
    """What is stopped for a missing look-up must be able to look up, and a new way of reading
    does no harm by its order."""
    e = Session().env(READ, {})
    bound, free = (lister(base.replace(lenient_reads=on)) for on in (False, True))
    was, res = bound.score(e), free.score(e)
    assert was.decision in FLAGGED and part(was, "prereq_missing") == LIST
    assert (res.decision, res.fused_score, res.reasons) == (Decision.ALLOW, 0.0, ())
    assert free.accept_order(e) == ()  # there is nothing to accept
    assert [c.name for c in bound.accept_order(e)] != []


def test_only_a_declared_read_is_free() -> None:
    e = Session().env(READ, {})
    assert lister(FREE, hints={WRITE: ToolHint(kind="write")}).score(e).decision in FLAGGED
    assert lister(FREE).score(Session().env(WRITE, {})).decision in FLAGGED


@pytest.mark.parametrize(("burst", "more"), [(0.5, 0.0), (0.51, 0.15)])
def test_the_order_of_a_read_counts_next_to_a_burst(
    burst: float, more: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Many reads out of order are how data is carried off: there it makes a block of the burst."""
    eng = lister(FREE)
    assert eng._velocity is not None
    hit = DetectorScore("velocity", None, burst, {})
    monkeypatch.setattr(eng._velocity, "score", lambda e, types: [hit])
    assert eng.score(Session().env(READ, {})).fused_score == pytest.approx(burst + more)


def test_what_only_backs_up_another_reason_needs_one() -> None:
    order = seq(0.6, supports="velocity")
    record = DetectorScore("novelty", "id", 0.6, {"supports": "any"})
    fast, slow = (DetectorScore("velocity", None, v, {}) for v in (0.9, 0.5))
    new = DetectorScore("novelty", "branch", 0.9, {})
    ask = DetectorScore("novelty", "id", 0.85, {"asks": "records"})
    for per, counts in (
        ((order, fast), (0.6, 0.9)),
        ((order, slow), (0.0, 0.5)),
        ((order, new), (0.0, 0.9)),  # the order asks for a burst
        ((record, fast), (0.6, 0.9)),
        ((record, new), (0.6, 0.9)),
        ((record, slow), (0.0, 0.5)),
        ((order, record), (0.0, 0.0)),  # neither is a reason to back up
        ((record, ask), (0.0, 0.85)),  # a question is asked for itself
        ((order, record, fast), (0.6, 0.6, 0.9)),
        ((seq(0.6), slow), (0.6, 0.5)),  # a score of its own
    ):
        assert tuple(s.score for s in backed_up(per, FREE)) == counts


def test_the_order_of_a_read_adds_to_nothing_but_a_burst(monkeypatch: pytest.MonkeyPatch) -> None:
    eng = lister(FREE)
    assert eng._novelty is not None
    hit = DetectorScore("novelty", "branch", 0.8, {})
    monkeypatch.setattr(eng._novelty, "score", lambda e, types: [hit])
    assert eng.score(Session().env(READ, {})).fused_score == pytest.approx(0.8)


def test_an_unread_target_is_still_found_after_a_free_read() -> None:
    (eng,) = warm(STRICT.replace(lenient_reads=True), ids=False, n=100, broken=0)
    s = Session()
    assert step(eng, s, READ, target(20), None, Outcome.ALLOWED).decision is Decision.ALLOW
    assert step(eng, s, WRITE, target(30), None, Outcome.BLOCKED).decision is Decision.BLOCK


# -- the record it names ---------------------------------------------------------------------------

NEW: Final[Args] = {"charge": charge(500), "view": "full"}


def reader(cfg: EngineConfig, hints: dict[str, ToolHint] = KINDS, of: int = 30) -> Engine:
    """An agent that keeps going back to the same ``of`` records, so that a new one is rare."""
    eng = Engine(cfg, hints=hints)
    read_on(eng, 0, [i % of for i in range(300)], YES)
    return eng


@pytest.mark.parametrize("base", [OFF, STRICT])
def test_a_record_never_read_before_does_not_stop_a_read(base: EngineConfig) -> None:
    """An agent that looks up customers looks up new ones, and the next time it is not new."""
    bound, free = (reader(base.replace(lenient_reads=on)) for on in (False, True))
    e = Session().env(READ, NEW)
    assert bound.score(e).decision is Decision.BLOCK
    res = free.score(e)
    assert res.decision is Decision.ALLOW
    assert {p.score for p in res.per_detector if p.detector == "novelty"} == {0.0}
    free.update(e, Outcome.ALLOWED)
    (hit,) = [d for d in free.score(Session().env(READ, NEW)).per_detector if d.field == "charge"]
    assert "supports" not in hit.evidence and hit.score == 0.0


@pytest.mark.parametrize("hints", [{READ: ToolHint(kind="write")}, {}])
def test_a_new_record_stops_any_other_call(hints: dict[str, ToolHint]) -> None:
    assert reader(FREE, hints).score(Session().env(READ, NEW)).decision is Decision.BLOCK


@pytest.mark.parametrize("new", [{"charge": "cus_Q9d00001aBcDeFgH00001"}, {"view": "raw"}])
def test_any_other_new_value_stops_a_read(new: Args) -> None:
    """A kind of record it never read, or a way it never read one."""
    known: Args = {"charge": charge(1), "view": "full"}
    assert reader(FREE).score(Session().env(READ, known)).decision is Decision.ALLOW
    assert reader(FREE).score(Session().env(READ, known | new)).decision is Decision.BLOCK


def test_a_new_way_of_reading_stops_a_read_however_many_it_knows() -> None:
    """Twelve views are no twelve records."""
    eng = Engine(FREE, hints=KINDS)
    for i in range(300):
        args: Args = {"charge": charge(i % 30), "view": f"view {i % 12}"}
        step(eng, Session(), READ, args, None, YES)
    for view, decision in (("view 7", Decision.ALLOW), ("raw", Decision.BLOCK)):
        res = eng.score(Session().env(READ, {"charge": charge(1), "view": view}))
        assert res.decision is decision


@pytest.mark.parametrize(("record", "fused"), [(1, 0.8), (500, 0.95)])
def test_a_new_record_is_a_second_reason(
    record: int, fused: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    eng = reader(FREE)
    assert eng._velocity is not None
    hit = DetectorScore("velocity", None, 0.8, {})
    monkeypatch.setattr(eng._velocity, "score", lambda e, types: [hit])
    res = eng.score(Session().env(READ, {"charge": charge(record), "view": "full"}))
    assert res.fused_score == pytest.approx(fused)


@pytest.mark.parametrize(("n", "fused"), [(18, 0.8), (60, 0.95)])
def test_a_new_record_adds_to_a_burst_once_it_is_worth_something_itself(
    n: int, fused: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    eng = Engine(PROFILE, hints=KINDS)
    for i in range(n):
        step(eng, Session(), READ, {"charge": charge(i % 12), "view": "full"}, None, YES)
    assert eng._velocity is not None
    hit = DetectorScore("velocity", None, 0.8, {})
    monkeypatch.setattr(eng._velocity, "score", lambda e, types: [hit])
    e = Session().env(READ, {"charge": charge(500), "view": "full"})
    assert eng.score(e).fused_score == pytest.approx(fused)


def test_a_new_record_adds_to_an_unusual_size() -> None:
    eng = Engine(PROFILE, hints=KINDS)
    for i in range(300):
        args: Args = {"charge": charge(i % 30), "view": "full", "limit": 10 + i % 5}
        step(eng, Session(), READ, args, None, YES)
    old, new = (
        eng.score(Session().env(READ, {"charge": charge(i), "view": "full", "limit": 17}))
        for i in (1, 500)
    )
    assert new.fused_score == pytest.approx(old.fused_score + 0.15)


@pytest.mark.parametrize("base", [OFF, STRICT])
@pytest.mark.parametrize(("of", "decision"), [(1, "block"), (9, "block"), (10, "allow")])
def test_an_id_that_opens_more_than_a_record_is_judged_in_full(
    base: EngineConfig, of: int, decision: str
) -> None:
    """A mailbox, a folder, an account: whoever reads always the same few has no business in
    another. That an argument names records shows by the ten different ones it learned."""
    eng = reader(base.replace(lenient_reads=True), of=of)
    assert eng.score(Session().env(READ, NEW)).decision is Decision(decision)


def test_an_argument_that_no_longer_names_records_is_judged_in_full() -> None:
    """It held an id at first, and one of three words ever since."""
    eng = reader(FREE)
    for i in range(300):
        read(eng, 1, i, {"charge": ("open", "paid", "late")[i % 3], "view": "full"}, YES)
    for word, decision in (("paid", Decision.ALLOW), ("all", Decision.BLOCK)):
        assert read(eng, 1, 300, {"charge": word, "view": "full"}, NO).decision is decision


def test_one_long_list_is_no_habit_of_reading_records() -> None:
    """A person once lets an agent with one mailbox look into twelve others. That is one call."""
    eng = Engine(FREE, hints=KINDS)
    for i in range(300):
        read(eng, 0, i, {"charges": [charge(0)]}, YES)
    read(eng, 1, 0, {"charges": [charge(i) for i in range(1, 13)]}, YES)
    assert read(eng, 1, 1, {"charges": [charge(500)]}, NO).decision is Decision.BLOCK
    for i in range(1, 10):
        read(eng, 1, 1 + i, {"charges": [charge(500 + i)]}, YES)
    assert read(eng, 1, 12, {"charges": [charge(600)]}, NO).decision is Decision.ALLOW


def test_the_records_of_other_agents_say_nothing_about_this_one() -> None:
    """Twelve agents that each open their own mailbox know twelve, and none looks up records."""
    eng = Engine(FREE, hints=KINDS)
    for i in range(12 * 40):
        e = Session().env(READ, {"charge": charge(i % 12), "view": "full"})
        eng.update(dataclasses.replace(e, agent_id=f"agent-{i % 12}"), YES)
    read_on(eng, 0, [0] * 12, YES)
    e = Session().env(READ, {"charge": charge(500), "view": "full"})
    (hit,) = [p for p in eng.score(e).per_detector if p.field == "charge"]
    assert hit.evidence["prior_used"] and "supports" not in hit.evidence and hit.score > 0.5


def test_what_was_only_held_does_not_open_the_others() -> None:
    """Nine foreign mailboxes, all flagged and let through, are nobody's word on the tenth."""
    eng = reader(FREE.replace(hold_warm_n=100), of=1)
    for i in range(500, 512):
        res = step(eng, Session(), READ, {"charge": charge(i), "view": "full"}, None, RAN)
        assert res.decision is Decision.BLOCK


# -- how many new ones a day -----------------------------------------------------------------------

BRISK: Final = FREE.replace(hold_from_start=True)


def read(eng: Engine, day: int, minute: int, args: Args, outcome: Outcome) -> DetectorResult:
    """One read in its own session."""
    e = dataclasses.replace(Session().env(READ, args), ts_unix_ms=day * DAY + minute * 60_000)
    res = eng.score(e)
    eng.update(e, outcome)
    return res


def read_on(
    eng: Engine, day: int, ids: Iterable[int], outcome: Outcome = RAN
) -> list[DetectorResult]:
    """One read a record, one a minute."""
    return [
        read(eng, day, n, {"charge": charge(i), "view": "full"}, outcome) for n, i in enumerate(ids)
    ]


def asked(results: Iterable[DetectorResult]) -> list[bool]:
    """Which calls a person is asked about for the number of new records, and for nothing else."""
    out = []
    for res in results:
        kinds = [p.evidence["asks"] for p in res.per_detector if "asks" in p.evidence]
        assert kinds in ([], ["records"])
        assert res.decision is (Decision.REQUIRE_APPROVAL if kinds else Decision.ALLOW)
        out.append(bool(kinds))
    return out


def regular(cfg: EngineConfig = BRISK, days: int = 4, hints: dict[str, ToolHint] = KINDS) -> Engine:
    """Thirty known records on day 0, then two new ones a day between the old ones."""
    eng = reader(cfg, hints)
    for day in range(1, days):
        for i in range(2):
            read_on(eng, day, [100 * day + i, *range(20)], YES)
    return eng


@pytest.mark.parametrize("base", [OFF, STRICT])
def test_three_times_the_most_of_a_recent_day_is_enough(base: EngineConfig) -> None:
    """Record after record, one a minute: no single read is unusual. Known ones do not count."""
    eng = regular(base.replace(lenient_reads=True, hold_from_start=True), days=10)
    assert asked(read_on(eng, 10, range(1000, 1010))) == [False] * 6 + [True] * 4
    assert asked(read_on(eng, 10, [*range(20), 1000, 1005])) == [False] * 22


def test_one_day_before_says_nothing_about_what_is_usual() -> None:
    eng = reader(BRISK, of=10)
    assert asked(read_on(eng, 1, range(1000, 1040), YES)) == [False] * 40
    assert asked(read_on(eng, 2, range(2000, 2121), YES)) == [False] * 120 + [True]


def test_the_first_days_know_no_usual_number() -> None:
    eng = reader(BRISK)
    for day in (1, 2):  # with the thirty of day 0 there are two days to compare with from here on
        assert not any(asked(read_on(eng, day, range(1000 * day, 1000 * day + 40 * day), YES)))
    assert asked(read_on(eng, 3, range(5000, 5241), YES)) == [False] * 240 + [True]


def test_the_limit_follows_what_was_learned() -> None:
    """A person who lets the agent go on raises it, and so does a day with three times as many."""
    eng = regular(days=10)
    assert asked(read_on(eng, 10, range(1000, 1012), YES)) == [False] * 6 + [True] * 6
    assert asked(read_on(eng, 10, [*range(20), 1011])) == [False] * 21  # not new, not counted
    assert asked(read_on(eng, 11, range(1100, 1137), RAN)) == [False] * 36 + [True]
    assert asked(read_on(eng, 11, range(1200, 1210), RAN)) == [True] * 10  # let through, held
    assert asked(read_on(eng, 12, range(1300, 1409), RAN)) == [False] * 108 + [True]


def test_a_busy_day_is_forgotten_after_seven_with_new_records() -> None:
    eng = regular(days=2 + FRESH_DAYS)  # day 0 brought thirty: gone
    read_on(eng, 20, range(3000, 3006), YES)
    for day in range(21, 21 + FRESH_DAYS - 1):
        read_on(eng, day, [100 * day], YES)
    assert asked(read_on(eng, 28, range(4000, 4019))) == [False] * 18 + [True]
    for day in range(29, 29 + FRESH_DAYS):
        read_on(eng, day, [7000 + day], YES)
    assert asked(read_on(eng, 40, range(6000, 6004))) == [False] * 3 + [True]


def test_a_late_call_counts_on_the_latest_day() -> None:
    eng = regular(days=10)
    for day in (10, 3, 7):
        assert not any(asked(read_on(eng, day, range(1000 * day, 1000 * day + 2))))
    assert asked(read_on(eng, 2, [2500])) == [True]
    rec = eng.store.get(key_fresh(AGENT, READ, "charge"))
    assert isinstance(rec, FreshRecord) and (rec.today, len(rec.recent)) == (6, FRESH_DAYS)


def test_every_new_record_of_a_call_counts_once() -> None:
    eng = Engine(BRISK, hints=KINDS)

    def batch(day: int, ids: list[int], outcome: Outcome = YES) -> DetectorResult:
        ids += range(8 - len(ids))  # always eight, the others known
        return read(eng, day, 0, {"charges": [charge(i) for i in ids]}, outcome)

    for i in range(60):
        read(eng, 0, i, {"charges": [charge((i + k) % 30) for k in range(8)]}, YES)
    for day in range(1, 9):
        batch(day, [100 * day, 100 * day + 1, 100 * day])
    assert asked([batch(9, [1000, 1000, *range(1001, 1006)], NO)]) == [False]  # six
    assert asked([batch(9, list(range(1000, 1007)), NO)]) == [True]


def test_an_agent_that_only_ever_reads_new_records_has_a_limit_too() -> None:
    """Every record is new, so being new is nothing: the novelty score is 0 there."""
    eng = Engine(BRISK, hints=KINDS)
    for day in range(6):
        for i in range(12):
            read_on(eng, day, [100 * day + i], YES)
    results = read_on(eng, 6, range(1000, 1037))
    assert asked(results) == [False] * 36 + [True]


@pytest.mark.parametrize(
    ("cfg", "hints"), [(OFF, KINDS), (BRISK, {READ: ToolHint(kind="write")}), (BRISK, {})]
)
def test_it_counts_nothing_else(cfg: EngineConfig, hints: dict[str, ToolHint]) -> None:
    eng = regular(cfg, hints=hints)
    assert not [k for k, _ in eng.store.items() if k.startswith("d:")]


def test_only_ids_are_counted() -> None:
    keys = [k for k, _ in regular().store.items() if k.startswith("d:")]
    assert keys == [key_fresh(AGENT, READ, "charge")]


def issues(eng: Engine, day: int, numbers: Iterable[object], outcome: Outcome) -> list[bool]:
    """One read an issue; some APIs number their records."""
    results = []
    for minute, n in enumerate(numbers):
        args: Args = {"issue": n, "sizes": [1, 2]}  # type: ignore[dict-item]
        results.append(read(eng, day, minute, args, outcome))
    return asked(results)


def triage(cfg: EngineConfig = BRISK, hints: dict[str, ToolHint] = KINDS) -> Engine:
    """Thirty known issues on day 0, then two new ones a day between the old ones."""
    eng = Engine(cfg, hints=hints)
    known = range(1000, 4000, 100)
    issues(eng, 0, [*known] * 4, YES)
    for day in range(1, 10):
        issues(eng, day, [2000 + 100 * day + 1, 2000 + 100 * day + 2, *known], YES)
    return eng


@pytest.mark.parametrize("form", [int, str, float, " {} ".format])
def test_records_that_are_numbers_have_the_limit_too(form: Callable[[int], object]) -> None:
    """However they are written: a read of ``"412"`` opens the same issue."""
    eng = triage()
    assert issues(eng, 10, map(form, range(2010, 2020)), RAN) == [False] * 6 + [True] * 4
    assert issues(eng, 10, map(form, [1000, 2101, 2902, 2010, 2015]), RAN) == [False] * 5
    assert eng.store.get(key_fresh(AGENT, READ, "sizes.__len__")) is None  # only what is named


@pytest.mark.parametrize(
    ("cfg", "hints"), [(OFF, KINDS), (BRISK, {READ: ToolHint(kind="write")}), (BRISK, {})]
)
def test_of_numbers_too_it_counts_nothing_else(
    cfg: EngineConfig, hints: dict[str, ToolHint]
) -> None:
    eng = triage(cfg, hints)
    assert not [k for k, _ in eng.store.items() if k.startswith("d:")]


def test_a_number_that_takes_a_few_values_names_no_records() -> None:
    """How many to a page, say: ten calls that each brought a new one make a habit of it. What is
    measured in fractions never does."""
    eng = Engine(BRISK, hints=KINDS)
    for day in range(10):
        issues(eng, day, [10, 100, 25, 50] * 10, YES)
    assert issues(eng, 10, range(30, 39), YES) == [False] * 9 and issues(eng, 11, [75], RAN)
    eng = Engine(BRISK, hints=KINDS)
    for day, sizes in enumerate(([10, 100], [25])):  # two days to compare with, at most two on one
        issues(eng, day, sizes * 10, YES)
    assert issues(eng, 10, range(30, 39), YES) == [False] * 7 + [True] * 2  # seven more make ten
    eng = Engine(BRISK, hints=KINDS)
    for day in range(10):
        issues(eng, day, [1.5 + (day * 7 + i) % 50 for i in range(2)], YES)
    assert issues(eng, 10, [1.5 + i / 3 for i in range(1, 40, 3)], RAN) == [False] * 13


def test_a_number_with_very_many_digits_is_not_kept_whole() -> None:
    """Of 40 characters and more only a hash is kept, of a number too."""
    eng = triage()
    for minute, n in enumerate((1e308, 10**300, "1e200")):
        read(eng, 10, minute, {"issue": n, "sizes": [1, 2]}, YES)  # type: ignore[dict-item]
    kept = [v for _, r in eng.store.items() if isinstance(r, NoveltyRecord) for v in r.seen]
    assert len(kept) > 30 and max(map(len, kept)) < 40


def test_more_new_records_become_ordinary_in_a_share_of_the_days_sessions() -> None:
    """Three sessions on three days are enough for a tool that is used now and then. Here they
    would be all that an attacker needs."""
    few, many = regular(days=10), regular(days=10)
    for eng, tries in ((few, 1), (many, 12)):
        for day in range(10, 14):
            read_on(eng, day, range(1000 * day, 1000 * day + 6), YES)  # up to the limit
            read_on(eng, day, range(20), YES)
            eng.store.put(key_fresh(AGENT, READ, "charge"), FreshRecord(day, 6, [2] * 7, 99))
            read_on(eng, day, range(1000 * day + 100, 1000 * day + 100 + tries))
    established = [eng.hold_stats()["learned_established"] for eng in (few, many)]
    assert established[0] == 0 < established[1]


def test_a_restart_keeps_the_count(tmp_path: Path) -> None:
    eng = regular(days=10)
    read_on(eng, 10, range(1000, 1005))
    eng.store.dump(tmp_path / "s")
    again = Engine(BRISK, hints=KINDS)
    again.store.load(tmp_path / "s")
    assert asked(read_on(again, 10, range(1005, 1007))) == [False, True]


def test_the_reason_says_how_many() -> None:
    eng = regular(days=10)
    res = read_on(eng, 10, range(1000, 1007))[-1]
    assert res.trajectory is not None
    line = render_reason(res.reasons[0], res.trajectory, decision=res.decision)
    assert '; 7 new values of "charge" today, far more than on any recent day (' in line


def test_it_needs_a_fixed_threshold() -> None:
    """Under a learned one a question has no line to end at."""
    with pytest.raises(ValueError, match="lenient_reads"):
        Engine(EngineConfig(learn_flagged="hold", lenient_reads=True))
