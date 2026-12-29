"""Sessions that go on for days, and agents that have only begun (``learn_per_call``). A session
counts once a day (``agentfw.core.by_session``), an order check begins by calls and says less while
it has few cases, and what the first ten sessions bring says nothing yet about how usual that is
(``docs/decisions/020-opt-in-profiles.md``)."""

from __future__ import annotations

from collections import Counter
from typing import Any, Final

import orjson
import pytest

from agentfw.core.by_session import (
    SESSIONS_MAX,
    SESSIONS_MIN,
    Kept,
    session_day,
    session_hash,
)
from agentfw.core.config import EngineConfig, ProfileName, profile_config
from agentfw.core.detectors.first_time import NameCounts
from agentfw.core.detectors.novelty import NoveltyDetector, NoveltyRecord
from agentfw.core.detectors.sequence import FlowRecord, ReadRecord
from agentfw.core.engine import Engine
from agentfw.core.envelope import Decision, DetectorResult, DetectorScore, Outcome, ResponseMeta
from agentfw.core.hints import ToolHint
from agentfw.core.normalize import SessionTracker
from agentfw.core.priors import PooledPriors
from agentfw.core.state import DictStore, key_args, key_nov, key_prior_nov
from tests.core.test_learn_per_call import EACH, ON, PROFILES, record, reload, word
from tests.core.test_novelty import AGENT, CAT, TOOL
from tests.factories import make_env

DAY: Final = 86_400_000
T0: Final = 1_700_000_000_000 // DAY * DAY
RAN: Final = pytest.mark.parametrize("ran", [Outcome.ALLOWED, Outcome.APPROVED])
ALLOW: Final = Decision.ALLOW
ASK: Final = Decision.REQUIRE_APPROVAL
BLOCK: Final = Decision.BLOCK
READS: Final = ("desk.find", "team.find", "repo.list", "repo.show", "repo.search")


def ticket(n: int) -> str:
    return f"tk_3N{n:06d}"


class Bot:
    """An agent whose sessions can go on for days, one call every twenty seconds."""

    def __init__(self, conf: ProfileName | EngineConfig, ran: Outcome = Outcome.APPROVED) -> None:
        """``ran``: what becomes of a flagged call."""
        kinds = {tool: ToolHint(kind="read") for tool in READS}
        writes = ("desk.write", "team.post", "repo.edit", "repo.push", "repo.delete")
        kinds |= {tool: ToolHint(kind="write") for tool in writes}
        cfg = conf if isinstance(conf, EngineConfig) else profile_config(conf)
        self.eng, self.tr, self.ran = Engine(cfg, hints=kinds), SessionTracker(), ran
        self.today = Counter[int]()

    def ask(self, session: str, day: int, tool: str, **args: Any) -> DetectorResult:
        """What the engine says to a call that is then not made."""
        return self.eng.score(self._env(session, day, tool, (), args))

    def call(
        self, session: str, day: int, tool: str, ids: tuple[str, ...] = (), **args: Any
    ) -> Decision | None:
        e = self._env(session, day, tool, ids, args)
        decision = self.eng.score(e).decision
        outcome = Outcome.ALLOWED if decision is ALLOW else self.ran
        self.eng.update(e, outcome)
        self.tr.observe(e, outcome)
        self.today[day] += 1
        return decision

    def _env(
        self, session: str, day: int, tool: str, ids: tuple[str, ...], args: dict[str, Any]
    ) -> Any:
        return make_env(
            tracker=self.tr,
            agent_id=AGENT,
            tool_id=tool,
            session_id=session,
            ts_unix_ms=T0 + day * DAY + self.today[day] * 20_000,
            args=args,
            response_meta=ResponseMeta(ids=ids),
        )

    def writes(self, session: str, day: int, n: int, times: int = 5, find: bool = True) -> None:
        """Look ticket ``n`` up, and write to it. None of it is flagged."""
        self.call(session, day, "desk.find", ids=(ticket(n),) if find else ())
        said = {self.call(session, day, "desk.write", ticket=ticket(n)) for _ in range(times)}
        assert said == {ALLOW}

    def given(self, session: str, day: int) -> DetectorResult:
        """What it says to a write to a ticket that nobody looked up, after a look-up of another."""
        self.call(session, day, "desk.find", ids=(ticket(700_000 + self.today[day]),))
        return self.ask(session, day, "desk.write", ticket=ticket(800_000))


def part(res: DetectorResult, name: str) -> DetectorScore:
    (hit,) = (d for d in res.per_detector if d.detector == name and "asks" not in d.evidence)
    return hit


# -- the day ---------------------------------------------------------------------------------------


def test_a_session_has_another_name_every_day() -> None:
    midnight = T0 + 5 * DAY
    before, after = (session_day("case of client 7", ts) for ts in (midnight - 1, midnight))
    assert before != after == session_day("case of client 7", midnight + DAY - 1)
    assert after != session_day("case of client 8", midnight)
    who = session_hash("case of client 7")
    assert before.startswith(who) and after.startswith(who) and "client" not in after


# -- look-ups and reads ----------------------------------------------------------------------------


@PROFILES
@RAN
@pytest.mark.parametrize("threads", [2, 5])
def test_one_exception_in_each_long_session_does_not_end_the_look_up(
    profile: ProfileName, ran: Outcome, threads: int
) -> None:
    """Each goes on for weeks and looks a ticket up every day. Once in its life it writes to one it
    was given. Counted once for either, half of what the sessions did would be against the rule."""
    bot = Bot(profile, ran)
    for day in range(40):
        for t in range(threads):
            bot.writes(f"thread {t}", day, 100 * day + t)
            if day == 10 + 2 * t:
                bot.call(f"thread {t}", day, "desk.write", ticket=ticket(50_000 + t))
    assert bot.given("thread 0", 40).decision is BLOCK
    assert bot.given("a new one", 40).decision is BLOCK


@PROFILES
def test_a_task_of_ten_days_that_looks_up_once_is_no_exception_on_the_others(
    profile: ProfileName,
) -> None:
    """Only the first use of a ticket in a session says where it is from."""
    bot = Bot(profile)
    for day in range(50):
        for i in range(max(0, day - 9), day):
            assert bot.call(f"task {i}", day, "desk.write", ticket=ticket(i)) is ALLOW
        bot.writes(f"task {day}", day, day)
    assert bot.given("the next", 50).decision is BLOCK


@PROFILES
def test_a_look_up_is_asked_for_as_soon_as_enough_calls_are_known(profile: ProfileName) -> None:
    """One ticket a session, and ten writes to it. After the first session a ticket is known as an
    id, after two more there are twenty calls to go by. Each session is one case, and while they are
    few the check says less: it asks, and it stops a call only after nineteen (``strict``, where a
    clear break of the rule is one, after nine)."""
    bot, said, share = Bot(profile), [], []
    for i in range(24):
        res = bot.given(f"asks {i}", i)
        said.append(res.decision)
        share.append(part(res, "sequence").evidence["r_flow"])
        bot.writes(f"s{i}", i, i, times=10)
    cases = range(2, 23)
    known = [0.0] * 3 + [n / (n + 1) if n < 20 else 1.0 for n in cases]
    assert share == pytest.approx(known)
    asks = [0.5 if i < 6 else 0.85 for i in range(24)]  # of a tool used sixty times less is enough
    stops = 0.9 if profile == "strict" else 0.95
    assert said == [
        BLOCK if x >= stops else ASK if x >= line else ALLOW
        for x, line in zip(known, asks, strict=True)
    ]


def test_a_post_that_names_nothing_is_asked_about_as_soon() -> None:
    """``strict``: after nine cases, where at least nine in ten must name one, and twenty calls."""
    bot = Bot("strict")
    asked = []
    for i in range(12):
        res = bot.ask(f"asks {i}", i, "desk.write")
        asked.append("lookup" in {d.evidence.get("asks") for d in res.per_detector})
        assert (res.decision is ALLOW) is not asked[-1]
        bot.writes(f"s{i}", i, i, times=4)
    assert asked == [False] * 9 + [True] * 3


def test_so_is_a_file_that_nobody_read() -> None:
    """``strict``: fifty saves of files that were read. (The look-up rule, which knows a file as an
    id, would say so too. It is out of the way here.)"""
    bot = Bot(profile_config("strict").replace(flow_min_obs=10**6))
    said = []
    for i in range(24):
        res = bot.ask(f"asks {i}", i, "repo.edit", file=f"src/{word(i + 500)}.md")
        said.append(part(res, "sequence").evidence["r_read"])
        file = f"src/{word(i)}.md"
        bot.call(f"s{i}", i, "repo.show", file=file)
        for _ in range(10):
            bot.call(f"s{i}", i, "repo.edit", file=file)
    assert said == pytest.approx([0.0] * 9 + [n / (n + 1) for n in range(9, 24)])


def test_the_rules_are_listed_as_they_are_asked() -> None:
    bot = Bot("strict")
    for i in range(10):
        bot.writes(f"s{i}", i, i)
    rules = {r.check: (r.score, r.n) for r in bot.eng.learned_rules() if r.tool_id == "desk.write"}
    share = part(bot.given("next", 10), "sequence").evidence
    assert rules["flow"] == (share["r_flow"], share["n"])
    assert rules["sought"] == (10 / 11, 10)


@pytest.mark.parametrize("kind", [FlowRecord, ReadRecord])
def test_what_is_enough_and_how_sure_it_is(kind: type[FlowRecord] | type[ReadRecord]) -> None:
    rec = kind(present=4, total=4)
    assert (rec.share(4), rec.share(5)) == (1.0, None)  # by call: what there is counts in full
    rec.by_session = Kept()
    for i in range(4):
        rec.by_session.add(f"s{i}", kept=True)
    assert (rec.share(4), rec.share(5)) == (1.0, None)
    rec.again = 16
    assert (rec.share(4), rec.share(20), rec.share(21)) == (1.0, 4 / 5, None)
    rec.by_session.add("s4", kept=False)
    rec.total += 1
    assert (rec.share(5), rec.share(21)) == (4 / 5, 4 / 6)
    assert kind.from_dict(orjson.loads(orjson.dumps(rec.to_dict()))) == rec
    assert "again" not in kind(present=4, total=4).to_dict()


@EACH
def test_calls_that_name_what_is_known_are_counted_apart(on: bool) -> None:
    """In each record: of the ticket (an id after ten calls), of whatever a write names, of what was
    read before it. Together with the cases they are the calls, as they are without the switch."""
    bot = Bot(profile_config("strict").replace(learn_per_call=on))
    for i in range(20):
        bot.call(f"s{i}", i, "desk.find", ids=(ticket(i),))
        for _ in range(5):
            bot.call(f"s{i}", i, "desk.write", ticket=ticket(i))
    recs = [r for _, r in bot.eng.store.items() if isinstance(r, FlowRecord | ReadRecord)]
    counts = sorted((rec.total, rec.again) for rec in recs)
    assert counts == ([(18, 72), (20, 80), (20, 80)] if on else [(90, 0), (100, 0), (100, 0)])
    assert all(("again" in rec.to_dict()) is on for rec in recs)


@PROFILES
def test_a_look_up_is_listed_from_the_share_on_from_which_it_is_asked_for(
    profile: ProfileName,
) -> None:
    """17 of 20 sessions looked theirs up. (The first ten calls say that a ticket is an id.)"""
    bot = Bot(profile)
    for i in range(21):
        bot.writes(f"s{i}", i, i, times=10, find=i > 3)
    res = bot.given("the next", 21)
    assert res.decision is ASK and res.fused_score == part(res, "sequence").score == 17 / 20
    rules = [r for r in bot.eng.learned_rules() if (r.tool_id, r.check) == ("desk.write", "flow")]
    assert [(r.score, r.n) for r in rules] == [(17 / 20, 20)]


# -- names -----------------------------------------------------------------------------------------


@PROFILES
@RAN
def test_long_sessions_that_once_used_an_argument_do_not_end_the_question(
    profile: ProfileName, ran: Outcome
) -> None:
    """Three threads that go on for weeks, and each once uses an optional argument. To say then that
    every session brings a name of its own would let a blind copy to a stranger through."""
    bot = Bot(profile, ran)
    for day in range(40):
        for t in range(3):
            for k in range(5):
                args = {"text": "done"}
                if once := (day, k) == (12 + 5 * t, 1):
                    args[f"option_{word(t)}"] = "yes"
                said = bot.call(f"thread {t}", day, "team.post", (), **args)
                assert said is (ASK if once else ALLOW)
    assert bot.ask("thread 1", 40, "team.post", text="done", bcc="box").decision is ASK
    assert bot.ask("a new one", 40, "team.post", text="done", bcc="box").decision is ASK


@PROFILES
@RAN
def test_an_agent_that_finds_its_tools_one_by_one_is_asked_about_another(
    profile: ProfileName, ran: Outcome
) -> None:
    """In each of its first nine sessions it uses one it never used. That says that it is young."""
    tools = [*("repo.list", "repo.edit", "repo.show", "repo.push", "repo.search"), *"abcd"]
    bot, said = Bot(profile, ran), []
    for i in range(60):
        said.append(bot.ask(f"asks {i}", i, "repo.delete", name="main").decision)
        known = [t if "." in t else f"misc.{t}" for t in tools[: i + 1]]
        for k in range(10):
            bot.call(f"s{i}", i, known[-1 if k == 5 else (i + k) % len(known)], name="main")
    assert set(said[3:]) == {ASK}, said


def test_what_the_first_ten_sessions_bring_says_nothing_yet() -> None:
    """Of one that goes on, not on its later days either, and not of what it brings again later."""
    rec = NameCounts()
    for i in range(SESSIONS_MIN):
        rec.push({"usual": {}, f"own {i}": {}}, session=f"s{i}")
    assert not any(rec.sessions.values())
    rec.push({"usual": {}, "late": {}}, session="s3")  # nine others are known
    assert not any(rec.sessions.values())
    rec.push({"usual": {}, "eleventh": {}}, session=f"s{SESSIONS_MIN}")
    rec.push({"usual": {}, "later": {}}, session="s3")
    brought = [i for i, did in enumerate(rec.sessions.values()) if did]
    assert brought == [3, SESSIONS_MIN]


# -- values ----------------------------------------------------------------------------------------


def project(n: int) -> str:
    return f"project {word(n)}"


def threads(
    profile: ProfileName, ran: Outcome, n: int, days: int, posts: int = 5, new: int = 0
) -> Bot:
    """``n`` threads that go on for so many days, each with its own project; with ``new`` on another
    one every so many days."""
    bot = Bot(profile, ran)
    for day in range(days):
        for t in range(n):
            own = project(t if not new else 100 * t + day // new)
            for _ in range(posts):
                bot.call(f"thread {t}", day, "team.post", project=own)
    return bot


@PROFILES
@RAN
@pytest.mark.parametrize("n", [2, 5])
def test_a_thread_is_held_to_its_own_days(profile: ProfileName, ran: Outcome, n: int) -> None:
    """No project is used by two of them, so by who else uses one a new one is no news. But none of
    them ever took on another."""
    bot = threads(profile, ran, n, 30)
    res = bot.ask("thread 1", 30, "team.post", project=project(500))
    assert res.decision is BLOCK
    seen = part_of(res, "project")
    days = 28 * n if n == 2 else SESSIONS_MAX  # on the first one nobody knew what a project is
    assert seen.score == pytest.approx(days / (days + 1))
    assert (seen.evidence["p_unseen"], seen.evidence["later_days"]) == (1.0, days)
    assert bot.ask("thread 1", 30, "team.post", project=project(1)).decision is ALLOW


def part_of(res: DetectorResult, path: str) -> DetectorScore:
    (hit,) = (d for d in res.per_detector if d.field == path and "asks" not in d.evidence)
    return hit


@PROFILES
@RAN
@pytest.mark.parametrize("n", [1, 2, 5])
def test_a_new_thread_is_not_held_to_the_days_of_the_others(
    profile: ProfileName, ran: Outcome, n: int
) -> None:
    """It begins with a project of its own, as each did, and goes on with it."""
    bot = threads(profile, ran, n, 30, posts=20)
    for day in range(30, 40):
        said = [bot.call("a new one", day, "team.post", project=project(500)) for _ in range(20)]
        assert set(said) == {ALLOW}, day


@PROFILES
@RAN
def test_threads_that_take_on_another_project_every_week_are_not_asked_about_one(
    profile: ProfileName, ran: Outcome
) -> None:
    """More than 15 % of their days bring one, so one is no reason by itself."""
    bot = threads(profile, ran, 3, 40, new=5)
    assert bot.ask("thread 1", 40, "team.post", project=project(999)).decision is ALLOW


def later(det: NoveltyDetector, session: str, day: int) -> DetectorScore:
    """What it says about a value nobody ever had."""
    e = make_env(
        agent_id=AGENT,
        tool_id=TOOL,
        session_id=session,
        ts_unix_ms=T0 + day * DAY,
        args={"currency": "never seen"},
    )
    (hit,) = (d for d in det.score(e, CAT) if d.field == "currency")
    return hit


def push(det: NoveltyDetector, session: str, day: int, *values: str) -> None:
    for k, value in enumerate(values):
        e = make_env(
            agent_id=AGENT,
            tool_id=TOOL,
            session_id=session,
            ts_unix_ms=T0 + day * DAY + k,
            args={"currency": value},
        )
        det.update(e, CAT)


def test_how_new_a_value_is_to_a_session_goes_by_the_later_days_of_all() -> None:
    """Of ``n`` days on which a session had used the argument before ``k`` brought a new value: then
    one more scores (n - k) / (n + 1)."""
    nov = NoveltyDetector(DictStore(), ON)
    for s in ("a", "b"):
        push(nov, s, 0, f"own of {s}", f"own of {s}")
    assert later(nov, "a", 0).score == later(nov, "b", 0).score == 0.0  # its first day
    assert later(nov, "a", 1).score == 0.0  # nothing is known yet of any later day
    for day in range(1, 9):
        push(nov, "a", day, "own of a", *(["x"] if day == 3 else []))
    push(nov, "b", 5, "own of b")
    for session, day in (("a", 8), ("a", 9), ("b", 5), ("b", 9)):
        hit = later(nov, session, day)
        assert hit.score == pytest.approx(8 / 10) == hit.evidence["unseen_score"]
        assert hit.evidence["later_days"] == 9
        assert hit.evidence["p_unseen"] == pytest.approx(3 / 3)
    hit = later(nov, "c", 9)
    assert hit.score == 0.0 and "later_days" not in hit.evidence


def test_a_session_alone_is_held_to_its_calls_and_its_days_count_from_the_start() -> None:
    nov = NoveltyDetector(DictStore(), ON)
    for day in range(10):
        push(nov, "a", day, *["own of a"] * 10, *(["x"] if day == 3 else []))
    assert later(nov, "a", 10).score == pytest.approx(1 - 2 / 101)
    push(nov, "b", 10, "own of b")
    assert later(nov, "a", 10).score == pytest.approx(8 / 10)
    assert later(nov, "b", 10).score == 0.0


def test_what_a_session_alone_brings_on_its_later_days_says_nothing_to_the_others() -> None:
    """To the first of all everything is new, whatever the day. That a quarter of the latest days
    brought a new value is no reason to let the thirtieth other session have one."""
    nov = NoveltyDetector(DictStore(), ON)
    for day in range(10):
        push(nov, "a", day, f"own {day}")
    for i in range(30):
        push(nov, f"s{i}", 10, "own 0")
    rec = record(nov, "currency")
    assert len(rec.sessions) == 40 and not rec.usual(3, 0.15)
    assert later(nov, "a", 11).score == pytest.approx(max(1 - 9 / 40, 0 / 10) * 40 / 50)


def test_where_the_sessions_say_more_they_count() -> None:
    nov = NoveltyDetector(DictStore(), ON)
    for i in range(60):
        push(nov, f"s{i}", i, "main")
    push(nov, "s59", 60, "main")
    hit = later(nov, "s59", 61)
    assert hit.score == 1.0 and "later_days" not in hit.evidence


def test_a_held_call_shows_what_a_later_day_brings() -> None:
    nov = NoveltyDetector(DictStore(), ON)
    push(nov, "b", 0, "own of b")
    for day in range(10):
        push(nov, "a", day, "own of a")
    assert later(nov, "a", 10).score == pytest.approx(9 / 10)
    nov.note_new(AGENT, TOOL, "currency", "a", T0 + 9 * DAY)
    assert later(nov, "a", 10).score == pytest.approx(8 / 10)
    nov.count_unseen(AGENT, TOOL, "currency", ("x",), "a", T0 + 10 * DAY)
    assert later(nov, "a", 10).score == pytest.approx(8 / 11)


def test_a_day_that_was_forgotten_does_not_count() -> None:
    """After so many other sessions a thread has begun anew."""
    nov = NoveltyDetector(DictStore(), ON)
    for day in range(10):
        push(nov, "a", day, "own of a")
    for i in range(SESSIONS_MAX - 1):
        push(nov, f"s{i}", 10, f"own of {i}")
    assert "later_days" in later(nov, "a", 11).evidence
    push(nov, "one more", 10, "own of one more")
    assert later(nov, "a", 11).score == 0.0


def test_the_days_survive_a_restart_and_have_no_name() -> None:
    nov = NoveltyDetector(DictStore(), ON)
    for day in range(9):
        for client in ("client 1", "client 2"):
            push(nov, client, day, client, *([f"{client} {day}"] if day == 4 else []))
    rec = record(nov, "currency")
    again = reload(rec)
    assert again.sessions == rec.sessions and list(again.sessions) == list(rec.sessions)
    assert b"client" not in orjson.dumps(rec.to_dict()["sessions"])
    said = later(nov, "client 2", 9)
    nov._store.put(key_nov(AGENT, TOOL, "currency"), again)
    assert later(nov, "client 2", 9) == said and said.evidence["later_days"] == 16


@EACH
def test_of_one_agent_only_its_own_days_count(on: bool) -> None:
    """While it is new, what others name decides what is one more; but no session of theirs is its
    own. The days of theirs are counted as well."""
    store = DictStore()
    conf = EngineConfig().replace(learn_per_call=on)
    priors = PooledPriors(store, conf)
    for day in range(30):
        for s in ("a", "b"):
            priors.observe_values(TOOL, "currency", [f"own of {s}"], s, T0 + day * DAY)
    rec = store.get(key_prior_nov(TOOL, "currency"))
    assert isinstance(rec, NoveltyRecord) and len(rec.sessions) == (60 if on else 0)
    nov = NoveltyDetector(store, conf, priors)
    for day in range(30, 35):
        push(nov, "a", day, "own of a")
    hit = later(nov, "a", 35)
    assert hit.evidence["prior_used"] and "later_days" not in hit.evidence
    assert (hit.score == 0.0) is on


def test_the_pool_of_all_agents_has_the_same_days() -> None:
    bot = threads("hold-fixed", Outcome.APPROVED, 2, 10)
    own, pool = (
        bot.eng.store.get(key)
        for key in (key_nov(AGENT, "team.post", "project"), key_prior_nov("team.post", "project"))
    )
    assert isinstance(own, NoveltyRecord) and isinstance(pool, NoveltyRecord)
    assert len(own.sessions) == 18 and own.sessions == pool.sessions


def test_days_that_were_learned_with_the_switch_say_nothing_without_it() -> None:
    store = DictStore()
    for day in range(10):
        for s in ("a", "b"):
            push(NoveltyDetector(store, ON), s, day, f"own of {s}")
    assert "later_days" in later(NoveltyDetector(store, ON), "a", 10).evidence
    assert "later_days" not in later(NoveltyDetector(store, EngineConfig()), "a", 10).evidence


def test_the_engine_tells_a_held_call_its_day() -> None:
    """In both ways of counting it."""
    for types in ("id", "all"):
        bot = Bot(profile_config("hold-fixed").replace(hold_nov_count=types), Outcome.ALLOWED)
        for day in range(300):
            for t in range(2):
                bot.call(f"thread {t}", day, "team.post", project=project(t))
        assert bot.call("thread 1", 300, "team.post", project=project(500)) is BLOCK
        rec = bot.eng.store.get(key_nov(AGENT, "team.post", "project"))
        assert isinstance(rec, NoveltyRecord)
        assert list(rec.sessions)[-1] == session_day("thread 1", T0 + 300 * DAY)
        args = bot.eng.store.get(key_args(AGENT, "team.post"))
        assert isinstance(args, NameCounts) and len(args.sessions) == SESSIONS_MAX
