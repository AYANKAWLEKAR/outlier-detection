"""``learn_per_call``: a text of its own in every session, beside many ids or numbers. How usual a
kind of text is in an argument shows in how many sessions bring one, not in how many of the calls
(``docs/decisions/020-opt-in-profiles.md``)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import orjson
import pytest

from agentfw.core.by_session import SESSIONS_MAX, session_hash
from agentfw.core.config import EngineConfig, ProfileName, profile_config
from agentfw.core.detectors.first_time import NAMES_MAX, FirstTime, NameCounts
from agentfw.core.engine import Engine
from agentfw.core.envelope import ActionEnvelope, Decision, FieldType, Outcome
from agentfw.core.normalize import SessionTracker
from agentfw.core.state import DictStore, key_args
from tests.core.test_learn_per_call import word
from tests.core.test_novelty import AGENT, StubTypes
from tests.factories import make_env

FIND: Final = "crm.find"
LINE: Final = 0.95 - 0.1  # where a person is asked
PROFILES: Final = pytest.mark.parametrize("profile", ["hold-fixed", "strict"])


class Desk:
    """An agent that looks its customers up, most of them by id. Four sessions a day."""

    def __init__(self, conf: EngineConfig | None = None) -> None:
        self.eng = Engine(profile_config("hold-fixed") if conf is None else conf)
        self.tr, self.n = SessionTracker(), 0
        self.shares: list[object] = []  # how usual each text is, by what the questions say

    def find(
        self, i: int, value: str | int, yes: Outcome = Outcome.APPROVED, arg: str = "q"
    ) -> bool:
        """A call of session ``i``: is a person asked about the text in it? ``yes``: what becomes of
        it then."""
        self.n += 1
        e = make_env(
            tracker=self.tr,
            agent_id=AGENT,
            tool_id=FIND,
            session_id=f"s{i}",
            ts_unix_ms=1_700_000_000_000 + i * 6 * 3_600_000 + self.n * 20_000,
            args={arg: value},
        )
        res = self.eng.score(e)
        ran = Outcome.ALLOWED if res.decision is Decision.ALLOW else yes
        self.eng.update(e, ran)
        self.tr.observe(e, ran)
        about = [d for d in res.per_detector if d.evidence.get("asks") in ("text", "plain")]
        self.shares += [d.evidence["p_unseen"] for d in about]
        return bool(about) and res.fused_score >= LINE

    def session(
        self, i: int, others: int = 20, *texts: str, yes: Outcome = Outcome.APPROVED
    ) -> int:
        """So many look-ups by id, and in between these: about how many texts a person is asked."""
        half = others // 2
        assert not any(self.find(i, customer(k)) for k in range(half))
        asked = sum(self.find(i, text, yes) for text in texts)
        assert not any(self.find(i, customer(k)) for k in range(half, others))
        return asked

    @property
    def rec(self) -> NameCounts:
        rec = self.eng.store.get(key_args(AGENT, FIND))
        assert isinstance(rec, NameCounts)
        return rec


def customer(k: int) -> str:
    return f"cus_{k % 7:02d}Aa1Bb2Cc3"


def words(i: int) -> str:
    return f"who asked about {word(i)}"


@PROFILES
@pytest.mark.parametrize("others", [6, 8, 12, 20, 40])
@pytest.mark.parametrize(
    ("usual", "own"), [(customer, words), (lambda k: 3 + k % 40, lambda i: f"week {word(i)}")]
)
def test_a_text_of_its_own_in_every_session_is_soon_no_question(
    profile: ProfileName,
    others: int,
    usual: Callable[[int], str | int],
    own: Callable[[int], str],
) -> None:
    """Beside ids, or beside the numbers of a table. By call one in twenty is a text, and a person
    was asked about each for ever."""

    def asked(conf: EngineConfig) -> list[bool]:
        desk, out = Desk(conf), []
        for i in range(40):
            for k in range(others):
                assert not desk.find(i, usual(k))
            out.append(desk.find(i, own(i)))
        return out

    by_session, by_call = (
        asked(profile_config(profile).replace(learn_per_call=on)) for on in (True, False)
    )
    assert sum(by_session) <= 2 and not any(by_session[4:])
    assert all(by_call[8:])


def test_two_sessions_with_a_text_do_not_end_the_question() -> None:
    desk = Desk()
    for i in range(3):
        assert desk.session(i, 20) == 0
    assert [desk.session(i, 20, words(i)) for i in range(3, 8)] == [1, 1, 1, 0, 0]


def test_a_session_with_many_texts_counts_once() -> None:
    desk = Desk()
    for i in range(2):
        desk.session(i, 20)
    desk.session(2, 20, *(words(i) for i in range(100, 130)))
    for i in range(3, 9):
        desk.session(i, 20)
    assert [desk.session(i, 20, words(i)) for i in range(9, 12)] == [1, 1, 0]


def test_it_takes_more_than_fifteen_of_a_hundred_sessions() -> None:
    """Of the latest that used the tool, and it holds only as long."""
    desk = Desk()
    for i in range(SESSIONS_MAX):
        desk.session(i, 20)
    assert [desk.session(100 + i, 20, words(i)) for i in range(13)] == [1] * 10 + [0] * 3
    for i in range(SESSIONS_MAX - 9):
        desk.session(200 + i, 20)
    assert desk.session(300, 20, words(99)) == 1


@pytest.mark.parametrize(("every", "asked"), [(6, 10), (8, 25)])
def test_now_and_then_a_text_stays_a_question(every: int, asked: int) -> None:
    """In one session of eight: that is rare. In one of six it is not, once the latest sixty-four
    are all known."""
    desk = Desk()
    texts = [
        desk.session(i, 20, *([words(i)] if i % every == every - 1 else []))
        for i in range(25 * every)
    ]
    assert sum(texts) == asked and not any(texts[asked * every :])


def test_what_is_usual_in_one_argument_says_nothing_about_another() -> None:
    desk = Desk()
    for i in range(20):
        for k in range(20):
            desk.find(i, customer(k), arg="owner" if k % 2 else "q")
        desk.find(i, words(i))
        if i == 4:
            desk.find(i, words(99), arg="owner")
    assert not desk.find(20, words(20))
    assert desk.find(20, words(21), arg="owner")


@pytest.mark.parametrize(
    ("usual", "then", "asked"),
    [
        ("who asked about it", FieldType.NUMERIC, "text"),
        ("cus_00Aa1Bb2Cc3", FieldType.ID, "plain"),
    ],
)
def test_the_same_kind_of_text_must_have_been_usual(
    usual: str, then: FieldType, asked: str
) -> None:
    """Words are nothing new to an argument that takes ids, and an id is nothing new to one that
    takes numbers. When such an argument is taken for one of the other sort, that says nothing."""
    store, conf = DictStore(), profile_config("hold-fixed")
    ft, tr = FirstTime(store, conf), SessionTracker()
    before = FieldType.ID if then is FieldType.NUMERIC else FieldType.NUMERIC

    def env(i: int, value: str | int) -> ActionEnvelope:
        sid, args = f"s{i}", {"q": value}
        return make_env(tracker=tr, agent_id=AGENT, tool_id=FIND, session_id=sid, args=args)

    for i in range(40):
        for k in range(20):
            other_value = customer(k) if before is FieldType.ID else k
            ft.update(env(i, usual if k == 7 else other_value), StubTypes({"q": before}))
        if i == 9:
            ft.update(env(i, words(99)), StubTypes({"q": then}))
    other = {"text": "plain", "plain": "text"}[asked]
    (rec,) = [r for key, r in store.items() if key == key_args(AGENT, FIND)]
    assert isinstance(rec, NameCounts)
    assert (rec.in_sessions(3, ("q", other)), rec.in_sessions(3, ("q", asked))) == (1.0, 0.0)
    (hit,) = ft.score(env(40, words(1)), StubTypes({"q": then}))
    assert hit.evidence["asks"] == asked and hit.score >= LINE


def test_a_question_says_how_usual_such_a_text_is() -> None:
    """Of the sessions or of the calls, whichever is more."""
    desk = Desk()
    for i in range(20):
        desk.session(i, 20, *([words(i)] if i in (3, 9, 15) else []))
    assert desk.find(20, words(20)) and desk.shares[-1] == 3 / 20
    desk = Desk()
    for i in range(5):
        desk.session(i, 20)
    for k in range(24):
        share = desk.rec.seen["q"].share("plain")
        if desk.find(5, customer(k) if k % 4 else words(k)):
            assert desk.shares[-1] == share
    assert len(desk.shares) == 6 and share > 0.08


@pytest.mark.parametrize("became", [Outcome.DENIED, Outcome.ALLOWED])
def test_what_nobody_said_yes_to_is_no_habit(became: Outcome) -> None:
    """Refused, or let through on two days: it was not learned."""
    desk = Desk()
    for i in range(30):
        desk.session(i, 20)
    assert [desk.session(i, 20, words(i), yes=became) for i in range(30, 38)] == [1] * 8


def test_a_text_too_long_to_be_kept_is_a_text() -> None:
    desk = Desk()
    long = "please find whoever asked about "
    assert sum(desk.session(i, 20, long + words(i)) for i in range(9)) <= 2
    assert desk.rec.in_sessions(9, ("q", "plain")) == 1.0


# -- the record ------------------------------------------------------------------------------------


def test_a_session_counts_once_and_only_from_so_many_on() -> None:
    rec, plain = NameCounts(), ("q", "plain")
    for i in range(4):
        for k in range(40):
            rec.push({"q": {"plain": ["x"]} if i and k in (7, 9) else {}}, session=f"s{i}")
    assert (rec.in_sessions(3, plain), rec.in_sessions(4, plain)) == (3 / 4, 0.0)
    assert rec.in_sessions(1, ("q", "text")) == rec.in_sessions(1, ("p", "plain")) == 0.0
    rec.push({"q": {"plain": ["x"]}}, session="s0")
    assert rec.in_sessions(4, plain) == 1.0 and list(rec.sessions.values()) == [{plain}] * 4


def test_where_the_calls_say_more_they_count() -> None:
    """One session that brings a text in every third call, among fifty that bring none."""
    desk = Desk()
    for i in range(50):
        desk.session(i, 4)
    asked = [desk.find(50, customer(k) if k % 3 else words(k)) for k in range(60)]
    assert asked[0] and not any(asked[40:])
    assert desk.rec.in_sessions(1, ("q", "plain")) == 1 / 51


def test_a_kind_without_a_text_is_not_kept_by_session() -> None:
    """Nobody is asked about a switch, or that texts can be long, a second time."""
    rec = NameCounts()
    rec.push({"on": {"true": []}, "q": {"long": [], "plain": [None]}, "n": None}, session="s0")
    assert list(rec.sessions.values()) == [{("q", "plain")}]


def test_a_text_is_no_new_name() -> None:
    """Whatever the argument is called."""
    rec = NameCounts()
    for i in range(9):
        rec.push({"a.b": {"plain": ["x"]}, "": {"text": ["x"]}}, session=f"s{i}")
    assert rec.share(3) == rec.share(3, "a") == rec.share(3, "a.b") == 0.0


def test_the_kinds_of_a_session_survive_a_restart() -> None:
    rec = NameCounts()
    for i in range(4):
        for _ in range(20):
            rec.push({"q": {}}, session=f"case of client {i}")
        rec.push(
            {"q": {"plain": ["x"], "text": ["x"]}, f"m.{i}": {}}, session=f"case of client {i}"
        )
    dump = orjson.dumps(rec.to_dict())
    again = NameCounts.from_dict(orjson.loads(dump))
    assert again == rec and b"client" not in dump
    assert (again.in_sessions(4, ("q", "text")), again.share(3, "m")) == (1.0, 3 / 4)


def test_what_is_saved_of_a_session() -> None:
    rec = NameCounts()
    rec.push({"q": {}}, session="s0")
    rec.push({"q": {"plain": ["x"]}, "m.a": {}, "b": {}}, session="s1")
    assert rec.to_dict()["sessions"] == [
        [session_hash("s0")],
        [session_hash("s1"), "", ["q", "plain"], "m"],
    ]


def test_without_a_session_nothing_is_kept() -> None:
    rec = NameCounts()
    rec.push({"q": {"plain": ["x"]}})
    assert not rec.sessions and "sessions" not in rec.to_dict()


def test_what_is_kept_of_a_session_is_bounded() -> None:
    rec = NameCounts()
    rec.push({"q": {}}, session="s0")
    for k in range(3):
        used = {f"a{i}": {"plain": ["x"]} for i in range(200 * k, 200 * (k + 1))}
        rec.push(used, session="s1")
    assert len(rec.sessions[session_hash("s1")]) < NAMES_MAX + 201
