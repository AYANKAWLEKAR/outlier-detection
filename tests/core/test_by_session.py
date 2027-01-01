"""Counting by session: what one session does twenty times over it says once
(``agentfw.core.by_session``), and the checks that go by it."""

from __future__ import annotations

from typing import Final

import orjson
import pytest

from agentfw.core.by_session import SESSIONS_MAX, Kept, drop_oldest, session_hash
from agentfw.core.config import ProfileName, profile_config
from agentfw.core.detectors.sequence import FlowRecord, ReadRecord
from agentfw.core.envelope import Decision, Outcome
from tests.core import test_gate as gated
from tests.core.test_learn_per_call import EACH, PROFILES, Step, Threads, edits, word
from tests.factories import make_env, run_session

RAN: Final = pytest.mark.parametrize("ran", [Outcome.ALLOWED, Outcome.APPROVED])


def kept(*calls: tuple[str, bool]) -> Kept:
    """The record after these calls: whose, and whether the call kept to the habit."""
    rec = Kept()
    for session, did in calls:
        rec.add(session, did)
    return rec


def test_there_is_no_share_while_one_session_alone_has_counted() -> None:
    assert Kept().share() is None
    assert kept(*[("a", True)] * 9, ("a", False)).share() is None
    assert kept(*[("a", True)] * 9, ("b", True)).share() == 1.0
    assert kept(("a", False), ("b", False)).share() == 0.0


def test_a_session_counts_once_for_keeping_to_it_and_once_for_breaking_it() -> None:
    rec = kept(*[("a", True)] * 20, *[("b", False)] * 50, ("c", True), *[("b", True)] * 2)
    assert (rec.kept, rec.broke, rec.share()) == (3, 1, 3 / 4)


def test_a_session_that_was_forgotten_counts_again() -> None:
    """Only the latest are known one by one. What the others said stays."""
    rec = kept(*[(f"s{i}", True) for i in range(SESSIONS_MAX + 1)])
    assert (rec.kept, len(rec.latest)) == (SESSIONS_MAX + 1, SESSIONS_MAX)
    rec.add("s1", True)
    assert rec.kept == SESSIONS_MAX + 1
    rec.add("s0", True)
    assert (rec.kept, len(rec.latest)) == (SESSIONS_MAX + 2, SESSIONS_MAX)
    assert session_hash("s1") not in rec.latest


def test_a_restart_knows_who_did_what_and_no_name() -> None:
    rec = kept(("the case of client 4711", True), ("s2", False), ("s2", True), ("s3", False))
    raw = orjson.dumps(rec.to_list())
    again = Kept.from_list(orjson.loads(raw))
    assert again == rec and list(again.latest) == list(rec.latest) and b"client" not in raw
    for r in (rec, again):
        r.add("s2", False)
        r.add("s3", True)
    assert again == rec and (rec.kept, rec.broke) == (3, 2)


def test_what_is_saved() -> None:
    rec = kept(("a", True), ("b", False), ("c", True), ("c", False), ("d", False))
    did = {"a": 1, "b": 2, "c": 3, "d": 2}  # kept to it, broke it, both
    assert rec.to_list() == [2, 3, [[session_hash(s), n] for s, n in did.items()]]


def test_a_session_name_json_cannot_carry() -> None:
    rec = kept(("\ud800", True), ("\udfff", False))
    assert rec.share() == 0.5 and Kept.from_list(orjson.loads(orjson.dumps(rec.to_list()))) == rec


def test_what_came_first_is_dropped_first() -> None:
    sessions = {f"s{i}": i for i in range(SESSIONS_MAX + 3)}
    drop_oldest(sessions)
    assert list(sessions) == [f"s{i}" for i in range(3, SESSIONS_MAX + 3)]
    drop_oldest(sessions)
    assert len(sessions) == SESSIONS_MAX


# -- look-ups --------------------------------------------------------------------------------------


def looks_up(profile: ProfileName, sessions: int = 60, posts: int = 1, pause: int = 1) -> Threads:
    """An agent that looks up the thread it posts in. (Ten posts show that a thread is an id; from
    then on they count.)"""
    bot = Threads(profile_config(profile), pause=pause)
    for i in range(sessions):
        bot.find(i)
        assert {bot.post(i) for _ in range(posts)} == {Decision.ALLOW}
    return bot


@PROFILES
@RAN
@pytest.mark.parametrize("early", [1, 12, 25])
def test_one_early_session_does_not_put_the_look_up_off(
    profile: ProfileName, ran: Outcome, early: int
) -> None:
    """It posts in fifty threads that nobody looked up, when hardly any check has begun. By id
    three hundred later sessions could not outweigh it."""
    bot = Threads(profile_config(profile))
    for i in range(60):
        bot.find(i)
        if i == early:
            for k in range(50):
                bot.post(i, ran, thread=5000 + k)
        else:
            assert bot.post(i) is Decision.ALLOW
    bot.find(60, 1060)
    assert bot.post(60) is Decision.BLOCK


@PROFILES
@RAN
def test_one_session_does_not_wear_the_look_up_down(profile: ProfileName, ran: Outcome) -> None:
    """In however many threads it posts that nobody looked up, and also with a person's yes."""
    bot = looks_up(profile)
    bot.find(60, 1060)
    assert {bot.post(60, ran, thread=5000 + k) for k in range(100)} == {Decision.BLOCK}
    bot.find(61, 1061)
    assert bot.post(61) is Decision.BLOCK


def test_nor_where_every_call_runs_and_it_has_come_up_on_three_days() -> None:
    """``hold-fixed`` learns such a post from then on. But one session says so once."""
    bot = looks_up("hold-fixed", 100, posts=5, pause=600)
    for i in range(100, 112):  # every third one posts in the thread of another session
        bot.find(i)
        for _ in range(5):
            bot.post(i, Outcome.ALLOWED, thread=i if i % 3 else i - 50)
    learned = bot.looked_up[1]
    bot.find(112)
    said = [bot.post(112, Outcome.ALLOWED, thread=k) for k in range(80)]
    assert set(said) == {Decision.BLOCK} and bot.looked_up[1] == learned + 80


@PROFILES
def test_one_busy_session_does_not_make_the_look_up_a_rule(profile: ProfileName) -> None:
    """Every session is given its thread. One finds three hundred by two searches and posts in
    each."""
    bot = Threads(profile_config(profile))
    for i in range(30):
        bot.find(i, 1000 + i)
        assert bot.post(i) is Decision.ALLOW
    bot.find(30, *range(5000, 5150))
    bot.find(30, *range(5150, 5300))
    for k in range(300):
        bot.post(30, Outcome.APPROVED, thread=5000 + k)
    bot.find(31, 1031)
    assert bot.post(31) is Decision.ALLOW


def is_asked_for_a_look_up(bot: Threads) -> bool:
    """Whether a post that names nothing at all is a question (``strict``)."""
    e = make_env(tracker=bot.tr, agent_id="a1", tool_id="chat.post", session_id="next", args={})
    return "lookup" in {p.evidence.get("asks") for p in bot.eng.score(e).per_detector}


def test_one_session_does_not_end_the_question_about_a_post_that_names_nothing() -> None:
    """A person who has said yes to a hundred of them in it is asked again in the next one."""
    bot = looks_up("strict")
    assert is_asked_for_a_look_up(bot)
    for _ in range(100):
        bot.say(60, Outcome.APPROVED)
    assert is_asked_for_a_look_up(bot)


def test_a_rule_is_listed_with_the_share_of_the_sessions_that_keep_to_it() -> None:
    """And with the number of ids it was learned from."""
    bot = looks_up("hold-fixed")
    for k in range(20):
        bot.post(60, Outcome.APPROVED, thread=5000 + k)
    (rule,) = (r for r in bot.eng.learned_rules() if r.check == "flow")
    assert (rule.score, rule.n) == (50 / 51, 70)


@pytest.mark.parametrize("on", [False, True])
def test_the_gate_goes_by_session_too(on: bool) -> None:
    """After forty sessions that refund a charge they looked up, and one that refunds thirty made-up
    ones."""
    eng, clock = gated.warm(gated.GATE.replace(learn_per_call=on))
    made_up = [gated.refund(clock, "odd", k, f"ch_{k:06d}made") for k in range(30)]
    run_session(eng, made_up)
    r = gated.score_alone(eng, gated.refund(clock, "next", 0, gated.FABRICATED))
    assert (gated.gate_info(r).action == "block") is on


# -- reads before a write --------------------------------------------------------------------------


@RAN
@pytest.mark.parametrize("odd", [1, 60])
def test_one_session_does_not_end_the_reads_before_a_save(ran: Outcome, odd: int) -> None:
    """It reads one file and saves sixty others, early or late. In every other session the file that
    is saved was read, and so it must be in the last one. (The look-up rule, which knows a file as
    an id, would say so too. It is out of the way here.)"""

    def steps(i: int) -> list[Step]:
        own = f"src/{word(i)}.md"
        if i == odd:
            return [("read", own), *(("save", f"new/{word(k)}.md") for k in range(60))]
        return [("read", "other.md" if i == 80 else own), ("save", own)]

    conf = profile_config("strict").replace(flow_min_obs=10**6)
    flagged, _ = edits(conf, 81, steps, ran)
    assert flagged[80] == 1 and not any(n for i, n in enumerate(flagged[:80]) if i != odd)
    assert odd == 1 or flagged[odd] == 60


# -- the records -----------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", [FlowRecord, ReadRecord])
def test_a_record_from_before_goes_by_its_calls_until_two_sessions_have_counted(
    kind: type[FlowRecord] | type[ReadRecord],
) -> None:
    rec = kind(present=57, total=60)
    assert rec.share(60) == 57 / 60 and "by_session" not in rec.to_dict()
    rec.by_session = kept(("a", False))
    assert rec.share(60) == 57 / 60
    rec.by_session.add("b", True)
    assert rec.share(60) == 1 / 2
    assert kind.from_dict(orjson.loads(orjson.dumps(rec.to_dict()))) == rec


@EACH
def test_who_looked_up_what_is_kept_only_with_the_switch(on: bool) -> None:
    bot = Threads(profile_config("strict").replace(learn_per_call=on))
    for i in range(20):
        bot.find(i)
        bot.post(i, Outcome.APPROVED)
    recs = [rec for _, rec in bot.eng.store.items() if isinstance(rec, FlowRecord)]
    assert len(recs) == 2  # of the thread, and of whatever a post names
    for rec in recs:
        assert (rec.by_session is not None) is on
        assert ("by_session" in rec.to_dict()) is on
