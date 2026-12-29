"""``learn_per_call``: one call is one example of how an agent works, however long a list it
carries; a value counts as used again once a second session uses it, and once a session however
often it is repeated there (``docs/decisions/020-opt-in-profiles.md``). Where it is sessions that
are counted: ``test_by_session.py`` and ``test_usual_values.py``."""

from __future__ import annotations

import dataclasses
import random
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Final

import orjson
import pytest

from agentfw.core.by_session import SESSIONS_MIN, session_hash
from agentfw.core.config import EngineConfig, ProfileName, profile_config
from agentfw.core.detectors.base import signed_log1p
from agentfw.core.detectors.first_time import NameCounts
from agentfw.core.detectors.magnitude import MagnitudeDetector, MagRecord
from agentfw.core.detectors.novelty import NoveltyDetector, NoveltyRecord
from agentfw.core.detectors.sequence import FlowRecord, ReadRecord, SequenceDetector
from agentfw.core.engine import Engine
from agentfw.core.envelope import (
    ActionEnvelope,
    Decision,
    FieldType,
    Outcome,
    ResponseMeta,
    Scalar,
)
from agentfw.core.hints import ToolHint
from agentfw.core.normalize import SessionTracker
from agentfw.core.priors import PooledPriors
from agentfw.core.schema_infer import TypeInference, TypeRecord
from agentfw.core.state import (
    DictStore,
    key_args,
    key_flow,
    key_mag,
    key_nov,
    key_prior_mag,
    key_prior_nov,
    key_read,
    key_sought,
    key_type,
)
from tests.core import test_sequence_flow as flow
from tests.core.test_novelty import AGENT, CAT, TOOL, StubTypes, score
from tests.factories import make_env

ON: Final = EngineConfig().replace(learn_per_call=True)
LIST: Final = "ccy[]"
T0: Final = 1_700_000_000_000  # when a call of ``call`` is made
EACH: Final = pytest.mark.parametrize("on", [False, True])


def cfg(on: bool) -> EngineConfig:
    return EngineConfig().replace(learn_per_call=on)


def call(args: dict[str, Any], session: str = "s1") -> ActionEnvelope:
    return make_env(agent_id=AGENT, tool_id=TOOL, session_id=session, args=args)


def use(det: NoveltyDetector, value: Any, session: str = "s1", times: int = 1) -> None:
    key = "ccy" if isinstance(value, list) else "currency"
    for _ in range(times):
        det.update(call({key: value}, session), CAT)


def record(det: NoveltyDetector, path: str) -> NoveltyRecord:
    rec = det._store.get(key_nov(AGENT, TOOL, path))
    assert isinstance(rec, NoveltyRecord)
    return rec


def reload(rec: NoveltyRecord) -> NoveltyRecord:
    return NoveltyRecord.from_dict(orjson.loads(orjson.dumps(rec.to_dict())))


def test_off_by_default_and_on_in_both_profiles() -> None:
    assert EngineConfig().learn_per_call is False
    assert profile_config("hold-fixed").learn_per_call and profile_config("strict").learn_per_call


# -- new values ------------------------------------------------------------------------------------


@pytest.mark.parametrize(("on", "new"), [(False, 1.0), (True, 0.0)])
@pytest.mark.parametrize("times", [1, 4, 20])
def test_what_one_task_names_again_and_again_is_new_to_the_next(
    on: bool, new: float, times: int
) -> None:
    """Every task has a branch of its own: that the next one has one too is no news, however often
    each names it."""
    nov = NoveltyDetector(DictStore(), cfg(on))
    for i in range(60):
        use(nov, f"branch-{i}", session=f"s{i}", times=times)
    assert score(nov, "currency", "branch-new") == pytest.approx(new if times > 1 else 0.0)


@pytest.mark.parametrize("times", [1, 20])
@pytest.mark.parametrize(("every", "new"), [(1, 1 / 2), (4, 4 / 5), (20, 20 / 21)])
def test_how_new_a_value_is_goes_by_what_a_session_brings(
    every: int, new: float, times: int
) -> None:
    """Every task uses the main branch and one in ``every`` a branch of its own."""
    nov = NoveltyDetector(DictStore(), ON)
    for i in range(60):
        use(nov, "main", session=f"s{i}", times=times)
        if i % every == 0:
            use(nov, f"branch-{i}", session=f"s{i}")
    assert score(nov, "currency", "branch-new") == pytest.approx(new)


def test_a_value_is_used_again_once_a_second_session_uses_it() -> None:
    nov = NoveltyDetector(DictStore(), ON)
    use(nov, "side", session="s0")
    use(nov, "main", session="s1", times=3)
    assert (record(nov, "currency").n_singletons, record(nov, "currency").n_total) == (2, 4)
    for n, session in ((5, "s2"), (6, "s1"), (7, "s3")):
        use(nov, "main", session=session)
        assert (record(nov, "currency").n_singletons, record(nov, "currency").n_total) == (1, n)
    assert record(nov, "currency").n_distinct == 2


def test_a_session_counts_a_value_once() -> None:
    """Also when sixty sessions run at the same time, and their calls take turns."""
    nov = NoveltyDetector(DictStore(), ON)
    for n in range(1, 4):
        for i in range(60):
            use(nov, "main", session=f"s{i}")
            use(nov, f"branch-{i}", session=f"s{i}")
        rec = record(nov, "currency")
        assert (rec.n_total, rec.n_uses, rec.n_singletons) == (120 * n, 120, 60)


def test_of_a_common_value_only_the_latest_sessions_are_kept() -> None:
    nov = NoveltyDetector(DictStore(), ON)
    for i in range(1000):
        use(nov, "main", session=f"s{i}")
        use(nov, "main", session="long")  # one that goes on all the time
    rec = record(nov, "currency")
    assert rec.n_uses == 1001 and len(rec.shared["main"]) == 64
    use(nov, "main", session="s0")  # forgotten, so it counts once more
    assert rec.n_uses == 1002


def test_the_first_of_two_sessions_is_forgotten_first() -> None:
    nov = NoveltyDetector(DictStore(), ON)
    for s in ("a", "b", *(f"s{i}" for i in range(63))):
        use(nov, "main", session=s)
    use(nov, "main", session="b")
    assert record(nov, "currency").n_uses == 65
    use(nov, "main", session="a")
    assert record(nov, "currency").n_uses == 66


def test_a_busy_session_does_not_push_the_others_out() -> None:
    nov = NoveltyDetector(DictStore(), ON)
    use(nov, "main", session="s1")
    use(nov, "main", session="s2", times=100)
    use(nov, "main", session="s1")
    assert record(nov, "currency").n_uses == 2


def new_to(det: NoveltyDetector, session: str) -> float:
    """How new a value nobody ever had is, when this session names it."""
    hits = det.score(call({"currency": "x"}, session), CAT)
    (hit,) = (d for d in hits if d.field == "currency")
    return hit.score


@pytest.mark.parametrize("known", [1, 3, 10])
def test_of_an_agent_with_one_session_the_calls_count(known: int) -> None:
    """What it used is all there is to go by, and counted by session every value would be a new one.
    That goes for its own calls: what another session brings nothing has shown."""
    nov = NoveltyDetector(DictStore(), ON)
    for i in range(200):
        use(nov, f"queue {i % known}", session="for ever")
    assert new_to(nov, "for ever") == pytest.approx(1 - known / 200)
    assert new_to(nov, "another") == 0.0
    use(nov, "queue 0", session="another")  # from here on sessions are compared
    for session in ("for ever", "another", "a third"):
        assert new_to(nov, session) == pytest.approx(1 - (known - 1) / (known + 1))


def test_of_agents_that_share_one_session_name_the_calls_count() -> None:
    """Where no agent says which session it is in, all of them name the same one."""
    store = DictStore()
    priors = PooledPriors(store, ON)
    for i in range(200):
        priors.observe_values(TOOL, "currency", [f"queue {i % 3}"], "default", T0)
    rec = store.get(key_prior_nov(TOOL, "currency"))
    assert isinstance(rec, NoveltyRecord)
    assert rec.p_unseen(session_hash("default")) == pytest.approx(3 / 200)
    nov = NoveltyDetector(store, ON, priors)
    use(nov, "queue 0", session="default")
    assert new_to(nov, "default") == pytest.approx(197 / 200 * ON.prior_novelty_discount)


def test_a_new_agent_is_judged_by_the_share_of_the_pool() -> None:
    store = DictStore()
    priors = PooledPriors(store, ON)
    for i in range(60):
        priors.observe_values(TOOL, "currency", ["main"], f"s{i}", T0)
        priors.observe_values(TOOL, "currency", [f"own {i}"], f"s{i}", T0)
    nov = NoveltyDetector(store, ON, priors)
    for i in range(10):
        use(nov, "main", session=f"t{i % 2}")
    assert score(nov, "currency", "new") == pytest.approx(0.5 * ON.prior_novelty_discount)


def test_the_ramp_goes_by_calls_and_the_evidence_says_what_is_scored() -> None:
    nov = NoveltyDetector(DictStore(), ON)
    for i in range(4):
        use(nov, "main", session=f"s{i}", times=20)
        use(nov, f"own {i}", session=f"s{i}")
    (hit,) = [s for s in nov.score(call({"currency": "new"}), CAT) if s.field == "currency"]
    assert hit.score == pytest.approx(0.5) == hit.evidence["unseen_score"]
    assert hit.evidence["p_unseen"] == pytest.approx(0.5) and hit.evidence["n_total"] == 84


def test_a_share_is_never_over_one_and_never_under_nought() -> None:
    """Nine new values of one call add up to a hair more than the call."""
    singles = 0.0
    for _ in range(9):
        singles += 1 / 9
    assert singles > 1.0
    assert NoveltyRecord(n_total=1, n_singletons=singles).p_unseen() == 1.0
    for seed in range(100):
        rng, nov = random.Random(seed), NoveltyDetector(DictStore(), ON)
        for i in range(12):
            use(nov, rng.sample("abcdefg", rng.randrange(1, 8)), session=f"s{i % 3}")
            assert 0 <= record(nov, LIST).p_unseen() <= 1
            assert 0 <= record(nov, LIST).p_unseen(session_hash("s0")) <= 1


@pytest.mark.parametrize(("on", "counts"), [(False, (170, 50, 52)), (True, (61, 1, 52))])
def test_one_long_list_is_one_example(on: bool, counts: tuple[int, int, int]) -> None:
    """One approved call that brings fifty new files says that this happens once, not that new
    files are usual here."""
    nov = NoveltyDetector(DictStore(), cfg(on))
    for i in range(60):
        use(nov, ["usd", "eur"], session=f"s{i}")
    use(nov, [f"new-{i}" for i in range(50)], session="one")
    rec = record(nov, LIST)
    assert (rec.n_total, rec.n_singletons, rec.n_distinct) == pytest.approx(counts)
    (hit,) = [s for s in nov.score(call({"ccy": ["x"]}), CAT) if s.field == LIST]
    assert hit.score == pytest.approx(1 - counts[1] / counts[0])


def test_the_new_values_of_a_list_share_the_weight_of_its_call() -> None:
    nov = NoveltyDetector(DictStore(), ON)
    use(nov, ["usd"], session="s0")
    use(nov, ["usd"], session="s1")
    use(nov, ["usd", "a", "b", "b", "c"], session="s2")  # three new ones of four
    assert record(nov, LIST).n_singletons == pytest.approx(0.75)
    use(nov, ["a", "b"], session="s2")  # the same task
    assert record(nov, LIST).n_singletons == pytest.approx(0.75)
    use(nov, ["a", "d"], session="s3")
    assert record(nov, LIST).n_singletons == pytest.approx(0.5 + 0.5)
    assert (record(nov, LIST).n_total, record(nov, LIST).n_distinct) == (5, 5)


def test_an_empty_list_teaches_nothing() -> None:
    nov = NoveltyDetector(DictStore(), ON)
    use(nov, [])
    use(nov, [None])
    assert nov._store.get(key_nov(AGENT, TOOL, LIST)) is None


def test_what_fell_out_of_the_last_values_is_new_again() -> None:
    """A sketch of everything ever seen fills up and then calls every value a known one."""
    nov = NoveltyDetector(DictStore(), ON.replace(novelty_lru=2))
    for i, v in enumerate("abc"):
        use(nov, v, session=f"s{i}")
    rec = record(nov, "currency")
    assert rec.evicted is None and list(rec.seen) == ["b", "c"] == list(rec.one_session)
    assert (rec.is_seen("a"), rec.n_singletons, rec.n_total) == (False, 3, 3)
    use(nov, "a", session="s9")
    assert (rec.n_singletons, rec.n_distinct) == (4, 4)
    use(nov, "a", session="s10")
    assert list(rec.shared) == ["a"]
    for v in "de":
        use(nov, v, session="s11")
    assert rec.shared == {} and list(rec.one_session) == ["d", "e"]


def test_what_falls_out_stays_counted() -> None:
    nov = NoveltyDetector(DictStore(), ON.replace(novelty_lru=1))
    for v, s in (("a", "s0"), ("a", "s1"), ("b", "s2")):
        use(nov, v, session=s)
    assert (record(nov, "currency").n_singletons, record(nov, "currency").n_uses) == (1, 3)


def test_a_value_in_use_stays_known() -> None:
    nov = NoveltyDetector(DictStore(), ON.replace(novelty_lru=2))
    for v in "abac":
        use(nov, v)
    assert list(record(nov, "currency").seen) == ["a", "c"]


def test_a_restart_knows_which_session_used_a_value() -> None:
    nov = NoveltyDetector(DictStore(), ON)
    use(nov, ["usd", "a", "b"], session="s1")
    raw = orjson.dumps(record(nov, LIST).to_dict())
    rec = NoveltyRecord.from_dict(orjson.loads(raw))
    assert orjson.dumps(rec.to_dict()) == raw
    rec.push_call(["a"], "s1", T0, ON)
    assert rec.n_singletons == pytest.approx(1)
    rec.push_call(["b"], "s2", T0, ON)
    assert rec.n_singletons == pytest.approx(2 / 3)
    raw = orjson.dumps(rec.to_dict())
    again = NoveltyRecord.from_dict(orjson.loads(raw))
    assert orjson.dumps(again.to_dict()) == raw
    for r in (rec, again):
        r.push_call(["b"], "s1", T0, ON)
        r.push_call(["b"], "s2", T0, ON)
        assert (r.n_total, r.n_uses) == (5, 2)


def test_a_restart_knows_that_one_session_alone_was_there() -> None:
    nov = NoveltyDetector(DictStore(), ON)
    use(nov, "main", session="s1", times=20)
    rec, s1, s2 = reload(record(nov, "currency")), session_hash("s1"), session_hash("s2")
    rec.push_call(["side"], "s1", T0, ON)
    assert (rec.p_unseen(s1), rec.p_unseen(s2)) == pytest.approx((2 / 21, 1.0))
    rec.push_call(["side"], "s2", T0, ON)
    for r in (rec, reload(rec)):
        assert r.p_unseen(s1) == r.p_unseen(s2) == pytest.approx(1 / 3)


def test_a_part_of_a_use_survives_a_restart() -> None:
    nov = NoveltyDetector(DictStore(), ON)
    use(nov, ["a", "b", "c"], session="s0")
    use(nov, ["a", "b", "d"], session="s0")
    rec = record(nov, LIST)
    assert rec.n_uses == pytest.approx(4 / 3) and reload(rec).n_uses == rec.n_uses


def test_no_session_name_is_kept() -> None:
    nov = NoveltyDetector(DictStore(), ON)
    for s in ("order 4711 of acme", "order 4712 of acme"):
        use(nov, "main", session=s)
        use(nov, f"own {s[6:10]}", session=s)
        nov.count_unseen(AGENT, TOOL, "currency", ("x",), s, T0)
        assert b"acme" not in orjson.dumps(record(nov, "currency").to_dict())
    d = record(nov, "currency").to_dict()
    assert "shared" in d and "one_session" in d


def test_a_session_name_json_cannot_carry() -> None:
    nov = NoveltyDetector(DictStore(), ON)
    use(nov, "main", session="\ud800")
    assert reload(record(nov, "currency")).n_uses == 1
    use(nov, "main", session="\udfff")
    assert reload(record(nov, "currency")).n_uses == 2


def test_a_record_from_before_goes_on_from_its_calls() -> None:
    """Of what was learned without the switch only the calls are known."""
    nov = NoveltyDetector(DictStore(), EngineConfig())
    for i in range(99):
        use(nov, "main", session=f"s{i}")
    use(nov, "side", session="s0")
    rec = NoveltyRecord.from_dict(orjson.loads(orjson.dumps(record(nov, "currency").to_dict())))
    new = NoveltyDetector(DictStore(), ON)
    new._store.put(key_nov(AGENT, TOOL, "currency"), rec)
    assert score(new, "currency", "x") == pytest.approx(0.99)
    use(new, "main", session="t1", times=100)
    assert (rec.n_total, rec.n_uses) == (200, 101)
    assert score(new, "currency", "x") == pytest.approx(1 - 1 / 101)


def test_a_held_call_goes_on_from_the_calls_of_a_record_from_before() -> None:
    old = NoveltyDetector(DictStore(), EngineConfig())
    for i in range(99):
        use(old, "main", session=f"s{i}")
    new = NoveltyDetector(DictStore(), ON)
    new._store.put(key_nov(AGENT, TOOL, "currency"), reload(record(old, "currency")))
    new.count_unseen(AGENT, TOOL, "currency", ("x",), "t1", T0)
    assert record(new, "currency").n_uses == 100
    assert score(new, "currency", "y") == pytest.approx(0.99)


@pytest.mark.parametrize("sessions", [1, 60])
@pytest.mark.parametrize("held", [False, True])
def test_without_the_switch_the_share_goes_by_calls_again(held: bool, sessions: int) -> None:
    """A record learned per call, then used by an engine that learns by value."""
    nov = NoveltyDetector(DictStore(), ON)
    for i in range(60):
        use(nov, "main", session=f"s{i % sessions}")
    rec = reload(record(nov, "currency"))
    old = NoveltyDetector(DictStore(), EngineConfig())
    old._store.put(key_nov(AGENT, TOOL, "currency"), rec)
    for i in range(3000):
        if i % 50:
            use(old, "main", session=f"t{i}")
        elif held:
            old.count_unseen(AGENT, TOOL, "currency", (f"one-off {i}",), f"t{i}", T0)
        else:
            use(old, f"one-off {i}", session=f"t{i}")
        assert (rec.n_uses, rec.only) == (0, "")  # from the first call on
    singles = 60 + (sessions == 1)  # what one session named again and again stays a single one
    assert rec.n_singletons == singles and rec.n_total == 3060
    assert score(old, "currency", "new") == pytest.approx(1 - singles / 3060)
    assert not {"n_uses", "only"} & set(rec.to_dict())


def test_without_it_a_record_is_saved_as_before() -> None:
    nov = NoveltyDetector(DictStore(), EngineConfig())
    use(nov, "usd")
    nov.count_unseen(AGENT, TOOL, "currency", ("eur",))
    d = record(nov, "currency").to_dict()
    assert list(d) == ["seen", "n_total", "n_singletons", "n_distinct", "evicted"]
    assert orjson.dumps(d["n_singletons"]) == b"2"


@pytest.mark.parametrize(("on", "counts"), [(False, (3, 1, 3)), (True, (3, 0.5, 4))])
def test_a_held_call_counts_for_its_new_values(on: bool, counts: tuple[int, float, int]) -> None:
    nov = NoveltyDetector(DictStore(), cfg(on))
    if on:
        use(nov, ["usd", "eur"], session="s1")
        use(nov, ["usd", "eur"], session="s2")
    else:
        use(nov, ["usd", "usd"])
        record(nov, LIST).n_distinct = 2
    nov.count_unseen(AGENT, TOOL, LIST, ("usd", "x", "y", "eur", "x", None))
    rec = record(nov, LIST)
    assert (rec.n_total, rec.n_singletons, rec.n_distinct) == counts
    assert rec.n_uses == (2.5 if on else 0)
    assert not rec.is_seen("x")


def test_a_held_call_that_names_no_value_counts_as_one() -> None:
    nov = NoveltyDetector(DictStore(), ON)
    nov.count_unseen(AGENT, TOOL, "cid")
    rec = record(nov, "cid")
    assert (rec.n_total, rec.n_singletons, rec.n_uses) == (1, 1, 1)


def test_a_held_call_of_another_session_ends_the_time_of_the_first() -> None:
    """One that ran shows what a session brings as well as one that was learned."""
    nov = NoveltyDetector(DictStore(), ON)
    use(nov, "main", session="s1", times=99)
    nov.count_unseen(AGENT, TOOL, "currency", ("x",), "s1", T0)
    assert score(nov, "currency", "y") == pytest.approx(0.98)
    nov.count_unseen(AGENT, TOOL, "currency", ("x",), "s2", T0)
    assert score(nov, "currency", "y") == 0.0
    use(nov, "main", session="s2")
    assert score(nov, "currency", "y") == pytest.approx(1 / 2)


# -- amounts, look-ups, kinds of values, what all agents share -------------------------------------


@pytest.mark.parametrize(
    ("path", "values", "learned"),
    [
        ("lines[].amount", (30.0, 900.0, 20.0), 900.0),  # judged by the largest
        ("lines[].amount", (30.0, -900.0, 20.0), 30.0),
        ("latitude", (40.0, 2.0, 41.0), 2.0),  # judged by the one farthest from the usual
    ],
)
def test_a_list_of_amounts_teaches_the_one_it_is_judged_by(
    path: str, values: Sequence[float], learned: float
) -> None:
    mag = MagnitudeDetector(DictStore(), ON)
    types = StubTypes({path: FieldType.NUMERIC})

    def pay(*amounts: float) -> None:
        e = dataclasses.replace(call({}), flat_args={path: amounts})
        mag.update(e, types)

    for _ in range(20):
        pay(40.0)
    rec = mag._store.get(key_mag(AGENT, TOOL, path))
    assert isinstance(rec, MagRecord) and rec.n == 20
    want = MagRecord.from_dict(orjson.loads(orjson.dumps(rec.to_dict())))
    want.push(learned)
    pay(*values)
    assert rec.to_dict() == want.to_dict()


@pytest.mark.parametrize(("on", "counts"), [(False, (60, 360)), (True, (60, 61))])
def test_one_list_of_ids_is_one_look_up(on: bool, counts: tuple[int, int]) -> None:
    """One approved refund of three hundred charges nobody looked up says that this happens once."""
    det = SequenceDetector(DictStore(), cfg(on))
    ids = flow.IdTypes("ids[]")
    for i in range(60):
        found = [f"ch_3N{i:06d}"]
        flow.run(det, [(flow.READ, {"ids": found}, 1), (flow.WRITE, {"ids": found}, None)], ids)
    flow.run(det, [(flow.WRITE, {"ids": [f"ch_9X{i:06d}" for i in range(300)]}, None)], ids)
    rec = det._store.get(key_flow(flow.AGENT, flow.WRITE, "ids[]"))
    assert isinstance(rec, FlowRecord) and (rec.present, rec.total) == counts


def test_a_list_was_looked_up_when_all_of_it_was() -> None:
    """A call is stopped for one id nobody looked up, so that is what is counted."""
    det = SequenceDetector(DictStore(), ON)
    ids = flow.IdTypes("ids[]")
    mixed = ["ch_3N000001", "ch_9X000001"]
    flow.run(det, [(flow.READ, {"ids": mixed[:1]}, 1), (flow.WRITE, {"ids": mixed}, None)], ids)
    rec = det._store.get(key_flow(flow.AGENT, flow.WRITE, "ids[]"))
    assert isinstance(rec, FlowRecord) and (rec.present, rec.total) == (0, 1)


@pytest.mark.parametrize("answer", [1, None])
@pytest.mark.parametrize(
    ("on", "looks", "counts"),
    [
        (False, False, (270, 300)),
        (True, False, (0, 30)),
        (False, True, (300, 300)),
        (True, True, (30, 30)),
    ],
)
def test_where_a_session_has_an_id_from_counts_once(
    on: bool, looks: bool, counts: tuple[int, int], answer: int | None
) -> None:
    """A session that was given an id and names it ten times has not looked it up nine times. Also
    where no call has an answer, so that nobody can say which of them named it."""
    det = SequenceDetector(DictStore(), cfg(on))
    for i in range(30):
        args = {"charge_id": f"ch_3N{i:06d}"}
        write, look = (flow.WRITE, args, answer), (flow.READ, args, answer)
        flow.run(det, [*[look] * looks, *[write] * 10])
    rec = det._store.get(key_flow(flow.AGENT, flow.WRITE, "charge_id"))
    assert isinstance(rec, FlowRecord) and (rec.present, rec.total) == counts


@pytest.mark.parametrize("answer", [1, None])
def test_each_id_of_a_session_counts(answer: int | None) -> None:
    """One that was looked up, one that was not, and a list of both with a third."""
    det = SequenceDetector(DictStore(), ON)
    ids = flow.IdTypes("ids[]", "id")
    a, b, c = (f"ch_3N{i:06d}" for i in range(3))
    steps: list[tuple[str, dict[str, Any], int | None]]
    steps = [(flow.READ, {"id": x}, answer) for x in (a, c)]
    steps += [(flow.WRITE, {"ids": x}, answer) for x in ([a], [b], [a, b], [a, b, c], [c, a])]
    flow.run(det, steps, ids)
    rec = det._store.get(key_flow(flow.AGENT, flow.WRITE, "ids[]"))
    want = (2, 3) if answer else (1, 2)  # without answers nobody knows that ``c`` is new to it
    assert isinstance(rec, FlowRecord) and (rec.present, rec.total) == want


@pytest.mark.parametrize(("on", "n"), [(False, 41), (True, 3)])
def test_a_list_says_once_what_kind_of_values_a_field_has(on: bool, n: int) -> None:
    ti = TypeInference(DictStore(), cfg(on))
    ti.observe(AGENT, TOOL, LIST, ("usd",))
    ti.observe(AGENT, TOOL, LIST, (None, "eur", *("x" * i for i in range(1, 39))))
    ti.observe(AGENT, TOOL, LIST, (None,))
    ti.observe(AGENT, TOOL, LIST, ("gbp",))
    rec = ti._store.get(key_type(AGENT, TOOL, LIST))
    assert isinstance(rec, TypeRecord) and rec.n_total == n
    assert {"usd", "eur", "gbp"} <= rec.distinct


@pytest.mark.parametrize(
    ("values", "kind"),
    [
        ((1, 40), FieldType.NUMERIC),  # a range of lines
        ((None, 0, 1, "2.5"), FieldType.NUMERIC),
        ((1, 0), FieldType.BOOL),
        ((True, 40), FieldType.NUMERIC),
        ((0, "main"), FieldType.BOOL),  # no number says otherwise: the first speaks for the list
    ],
)
def test_a_list_that_begins_with_one_may_be_numbers(
    values: tuple[Scalar, ...], kind: FieldType
) -> None:
    """By its first value alone it would be a switch, and ``[0, 40]`` would turn it."""
    ti = TypeInference(DictStore(), ON)
    for _ in range(20):
        ti.observe(AGENT, TOOL, LIST, values)
    assert ti.type_of(AGENT, TOOL, LIST) is kind
    rec = ti.record(AGENT, TOOL, LIST)
    assert rec is not None and rec.n_total == 20


@pytest.mark.parametrize(("on", "values", "amounts"), [(False, (5, 2), 3), (True, (2, 1), 1)])
def test_what_all_agents_share_learns_the_same_way(
    on: bool, values: tuple[int, int], amounts: int
) -> None:
    store = DictStore()
    priors = PooledPriors(store, cfg(on))
    priors.observe_values(TOOL, LIST, ["usd", "eur"], "s1", T0)
    priors.observe_values(TOOL, LIST, ["usd", "gbp", "usd"], "s2", T0)
    priors.observe_values(TOOL, LIST, [], "s2", T0)
    rec = store.get(key_prior_nov(TOOL, LIST))
    assert isinstance(rec, NoveltyRecord)
    assert (rec.n_total, rec.n_singletons) == values
    priors.observe_values(TOOL, LIST, ["usd"], "s2", T0)
    assert rec.n_uses == (2 if on else 0)
    priors.observe_numbers(TOOL, "amount", [signed_log1p(x) for x in (1.0, 9.0, 2.0)])
    priors.observe_numbers(TOOL, "amount", [])
    mag = store.get(key_prior_mag(TOOL, "amount"))
    assert isinstance(mag, MagRecord) and mag.n == amounts
    assert mag.q.quantile(0.5) == pytest.approx(signed_log1p(9.0 if on else 2.0))


# -- the engine ------------------------------------------------------------------------------------

PUSH: Final = "github.push_files"
OWN: Final = [f"src/part{i}.py" for i in range(8)]
WORKFLOW: Final = ".github/workflows/deploy.yml"


def pusher(on: bool) -> tuple[Engine, SessionTracker]:
    """An agent that pushes one or two of its eight files at a time, sixty times."""
    conf = profile_config("hold-fixed").replace(learn_per_call=on)
    eng, tr = Engine(conf, hints={PUSH: ToolHint(kind="write")}), SessionTracker()
    for i in range(60):
        push(eng, tr, [OWN[i % 8], OWN[(i // 8) % 8]], i, Outcome.APPROVED)
    return eng, tr


def push(
    eng: Engine, tr: SessionTracker, files: list[str], i: int, outcome: Outcome
) -> Decision | None:
    raw = {"files": [{"path": p} for p in dict.fromkeys(files)]}
    ts = 1_700_000_000_000 + i * 3_600_000
    e = make_env(
        tracker=tr, agent_id=AGENT, tool_id=PUSH, session_id=f"s{i}", ts_unix_ms=ts, args=raw
    )
    res = eng.score(e)
    eng.update(e, outcome)
    tr.observe(e, outcome)
    return res.decision


@pytest.mark.parametrize(("on", "after"), [(False, Decision.ALLOW), (True, Decision.BLOCK)])
def test_one_approved_long_list_does_not_let_the_next_new_value_through(
    on: bool, after: Decision
) -> None:
    """A library of fifty files is copied in, and a person approves it."""
    eng, tr = pusher(on)
    assert push(eng, tr, [WORKFLOW], 60, Outcome.DENIED) is Decision.BLOCK
    library = [f"lib/part{i}.js" for i in range(50)]
    assert push(eng, tr, library, 61, Outcome.APPROVED) is Decision.BLOCK
    assert push(eng, tr, [WORKFLOW], 62, Outcome.DENIED) is after


def desk(
    profile: ProfileName | EngineConfig, store: DictStore | None = None
) -> Callable[..., Decision | None]:
    """An agent that writes notes, each about a case."""
    conf = profile if isinstance(profile, EngineConfig) else profile_config(profile)
    eng, tr = Engine(conf, store), SessionTracker()

    def note(
        i: int, k: int, case: str, outcome: Outcome | None = Outcome.ALLOWED
    ) -> Decision | None:
        """Note ``k`` of session ``i``, a minute after the one before; a session a day. Without an
        ``outcome`` it is refused when it is flagged."""
        ts = 1_700_000_000_000 + i * 24 * 3_600_000 + k * 60_000
        args = {"case": case, "text": f"seen {k % 3}"}
        e = make_env(
            tracker=tr,
            agent_id=AGENT,
            tool_id="desk.note",
            session_id=f"s{i}",
            ts_unix_ms=ts,
            args=args,
        )
        res = eng.score(e)
        if outcome is None:
            outcome = Outcome.ALLOWED if res.decision is Decision.ALLOW else Outcome.DENIED
        eng.update(e, outcome)
        tr.observe(e, outcome)
        return res.decision

    return note


PROFILES: Final = pytest.mark.parametrize("profile", ["hold-fixed", "strict"])


@PROFILES
@pytest.mark.parametrize(
    ("own", "last"), [(1.0, Decision.ALLOW), (0.5, Decision.ALLOW), (0.0, Decision.BLOCK)]
)
def test_an_agent_whose_every_task_has_a_case_of_its_own(
    profile: ProfileName, own: float, last: Decision
) -> None:
    """It names the case in twenty notes. None of the later ones is stopped, and a case nobody ever
    had is one only where the agent always keeps to the same few."""
    note = desk(profile)
    for i in range(60):
        for k in range(20):
            case = f"case {i} of today" if k < own * 20 else f"queue {i % 3}"
            decision = note(i, k, case)
            assert i < 25 or decision is Decision.ALLOW
    assert note(60, 0, "the case of somebody else") is last


@PROFILES
@pytest.mark.parametrize(("name", "tries"), [("queue {}", 60), ("ch_3N{:06d}", 20)])
def test_the_only_session_of_an_agent_is_asked_about_every_new_value(
    profile: ProfileName, name: str, tries: int
) -> None:
    """It keeps to three queues, and a value it never had is stopped, however often one ran. (Of ids
    each that ran counts as a new one, so after some thirty of them a person is asked instead.)
    Nothing shows yet what another session brings, so a second one is not held to the three."""
    note = desk(profile)
    for k in range(600):
        assert note(0, k, name.format(k % 3)) is Decision.ALLOW
    for k in range(tries):
        assert note(0, 600 + k, name.format(2000 + k)) is Decision.BLOCK
    assert note(1, 0, name.format(3000)) is Decision.ALLOW


@PROFILES
@pytest.mark.parametrize("calls", [300, 600])  # the second session begins in the warm-up, or after
@pytest.mark.parametrize("name", ["case {} of today", "ch_3N{:06d}"])
def test_long_sessions_with_a_case_each_are_not_asked_about(
    profile: ProfileName, name: str, calls: int
) -> None:
    """The first one is not held against the second."""
    note = desk(profile)
    for i in range(5):
        assert {note(i, k, name.format(i)) for k in range(calls)} == {Decision.ALLOW}


class Threads:
    """An agent that writes into threads, whose ids look like ``ch_3N000001``, one call every
    ``pause`` seconds."""

    def __init__(self, conf: EngineConfig, answers: bool = True, pause: int = 1) -> None:
        hints = {"chat.post": ToolHint(kind="write"), "chat.search": ToolHint(kind="read")}
        self.eng = Engine(conf, hints=hints)
        self.tr = SessionTracker()
        self.answers, self.pause, self.n = answers, pause, 0

    def post(
        self,
        i: int,
        outcome: Outcome | None = None,
        error: bool = False,
        thread: int | None = None,
    ) -> Decision | None:
        """One more post in session ``i``, in the thread of that number or in ``thread``. Without an
        ``outcome`` it is refused when it is flagged."""
        args = {"thread": f"ch_3N{i if thread is None else thread:06d}"}
        return self._call(i, "chat.post", args, (), outcome, error)

    def say(self, i: int, outcome: Outcome | None = None, **args: Any) -> Decision | None:
        """A post with other arguments."""
        return self._call(i, "chat.post", args, (), outcome, False)

    def find(self, i: int, *threads: int) -> None:
        """A search in session ``i`` that finds the thread of that number, or these ones."""
        ids = tuple(f"ch_3N{t:06d}" for t in threads or (i,))
        done = self._call(i, "chat.search", {"about": "open"}, ids, None, False)
        assert done is Decision.ALLOW  # a refused one would have looked nothing up

    def _call(
        self,
        i: int,
        tool: str,
        args: dict[str, Any],
        ids: tuple[str, ...],
        outcome: Outcome | None,
        error: bool,
    ) -> Decision | None:
        self.n += 1
        e = make_env(
            tracker=self.tr,
            agent_id=AGENT,
            tool_id=tool,
            session_id=f"s{i}",
            seq_no=self.n,
            ts_unix_ms=1_700_000_000_000 + i * 6 * 3_600_000 + self.n * self.pause * 1000,
            args=args,
            response_meta=ResponseMeta(ids=ids, error=error) if self.answers else None,
        )
        res = self.eng.score(e)
        if outcome is None:
            outcome = Outcome.ALLOWED if res.decision is Decision.ALLOW else Outcome.DENIED
        self.eng.update(e, outcome)
        self.tr.observe(e, outcome)
        return res.decision

    def lose_what_ran(self, i: int) -> None:
        """As if session ``i`` came from a dump that does not say which tools it had used."""
        ran = self.tr._sessions[f"s{i}"].ran
        assert ran is not None
        ran.used, ran.snap = None, None

    @property
    def looked_up(self) -> tuple[int, int]:
        return self.counts(self.eng._sequence._flow_key(AGENT, "chat.post", "thread"))

    @property
    def sought(self) -> tuple[int, int]:
        """Posts that named something looked up, of all that counted (``strict``)."""
        return self.counts(key_sought(AGENT, "chat.post"))

    def counts(self, key: str) -> tuple[int, int]:
        rec = self.eng.store.get(key)
        assert isinstance(rec, FlowRecord)
        return rec.present, rec.total


@PROFILES
@pytest.mark.parametrize("answers", [True, False])
def test_an_agent_that_is_given_its_thread_is_not_held_to_a_look_up(
    profile: ProfileName, answers: bool
) -> None:
    """Every session posts twenty times in the thread it was started for. Counted by call, nineteen
    in twenty threads would be known, and the first post of each session would be stopped; where
    nobody answers, the others with it."""
    bot = Threads(profile_config(profile), answers)
    assert {bot.post(i) for i in range(60) for _ in range(20)} == {Decision.ALLOW}


@PROFILES
def test_a_call_that_did_not_happen_has_named_nothing(profile: ProfileName) -> None:
    """The next try is then the first one, and teaches where the id is from."""
    bot = Threads(profile_config(profile))
    for i in range(60):
        bot.find(i)
        for _ in range(3):
            assert bot.post(i) is Decision.ALLOW
    n = bot.looked_up[1]
    assert n > 50 and bot.looked_up == (n, n)
    bot.find(60, 1060)
    for _ in range(3):
        assert bot.post(60) is Decision.BLOCK
        assert bot.looked_up == (n, n)
    assert bot.post(60, Outcome.APPROVED) is Decision.BLOCK
    assert bot.post(60) is (Decision.BLOCK if profile == "strict" else Decision.ALLOW)
    assert bot.looked_up == (n, n + 1)
    bot.find(61, 1061)
    assert bot.post(61, Outcome.APPROVED, error=True) is Decision.BLOCK
    assert bot.post(61, Outcome.APPROVED) is Decision.BLOCK
    assert bot.looked_up == (n, n + 3)


@pytest.mark.parametrize("posts", [1, 3, 10])
def test_so_many_approvals_end_the_look_up(posts: int) -> None:
    """Sixty sessions looked up the thread they then posted in. From now on each is given it, and a
    search finds another one. An approval weighs as much as a session that looked it up, however
    often each posts."""
    bot = Threads(profile_config("hold-fixed"))
    for i in range(60):
        bot.find(i)
        for _ in range(posts):
            assert bot.post(i) is Decision.ALLOW
    asked = 0
    for i in range(60, 200):
        bot.find(i, 1000 + i)
        if bot.post(i, Outcome.APPROVED) is Decision.ALLOW:
            break
        asked += 1
        for _ in range(posts - 1):
            assert bot.post(i) is Decision.ALLOW
    assert asked in {9, 10, 11}


@PROFILES
def test_each_thread_that_one_search_found_was_looked_up(profile: ProfileName) -> None:
    """Also one that is named after a post in another."""
    bot = Threads(profile_config(profile))
    for i in range(30):
        bot.find(i, i, 1000 + i, 2000 + i)
        for thread in (i, 1000 + i, i, 2000 + i, 1000 + i):
            assert bot.post(i, thread=thread) is Decision.ALLOW
    present, total = bot.looked_up
    assert present == total > 60


@PROFILES
def test_other_calls_in_between_do_not_make_an_id_new_again(profile: ProfileName) -> None:
    bot = Threads(profile_config(profile))
    for i in range(30):
        bot.post(i, Outcome.APPROVED)
    n = bot.looked_up[1]
    for k in range(200):
        bot.find(29, 5000)
        if k % 100 == 99:
            bot.post(29, Outcome.APPROVED)
    assert bot.looked_up == (0, n)


@PROFILES
def test_of_a_session_from_before_it_is_not_known_what_ran(profile: ProfileName) -> None:
    """Its dump does not say so: each of its posts then counts as the first one."""
    bot = Threads(profile_config(profile))
    for i in range(30):
        bot.post(i, Outcome.APPROVED)
    n = bot.looked_up[1]
    bot.lose_what_ran(29)
    for k in range(3):
        bot.post(29, Outcome.APPROVED)
        assert bot.looked_up[1] == n + k + 1


def test_a_refused_post_has_named_nothing_where_refused_calls_are_remembered() -> None:
    """Without ``forget_refused`` the session knows the id from it. The post that ran is still the
    first one in that thread."""
    bot = Threads(profile_config("hold-fixed").replace(forget_refused=False))
    for i in range(30):
        bot.find(i)
        bot.post(i, Outcome.APPROVED)
    n = bot.looked_up[1]
    for outcome, more in ((Outcome.DENIED, 0), (Outcome.APPROVED, 1), (Outcome.APPROVED, 1)):
        bot.post(29, outcome, thread=5000)
        assert bot.looked_up[1] == n + more


@PROFILES
def test_a_last_post_somewhere_else_is_no_exception(profile: ProfileName) -> None:
    """Every session posts twenty times in the thread it looked up and once in that of the team,
    which nobody looks up. Counted by call, nearly every post names something looked up."""
    bot = Threads(profile_config(profile))
    for i in range(60):
        bot.find(i)
        assert {bot.post(i) for _ in range(20)} == {Decision.ALLOW}
        assert bot.post(i, thread=999_999) is Decision.ALLOW


@pytest.mark.parametrize(
    ("on", "sessions", "asks"), [(True, 8, False), (True, 9, True), (False, 7, True)]
)
def test_a_target_is_one_example_of_a_look_up_however_often_it_is_named(
    on: bool, sessions: int, asks: bool
) -> None:
    """``strict`` asks about a post that names nothing looked up after twenty that did. If they are
    in fewer than nine threads they say too little."""
    bot = Threads(profile_config("strict").replace(learn_per_call=on))
    for i in range(sessions):
        bot.find(i)
        assert {bot.post(i) for _ in range(3)} == {Decision.ALLOW}
    e = make_env(tracker=bot.tr, agent_id=AGENT, tool_id="chat.post", session_id="s99", args={})
    assert ("lookup" in {p.evidence.get("asks") for p in bot.eng.score(e).per_detector}) is asks


def test_what_counts_as_a_post_that_names_something_looked_up() -> None:
    """One that names no id counts each time; one that names a new one, too, whatever else it names;
    and one id that was looked up is enough."""
    bot = Threads(profile_config("strict"))
    own, new = "ch_3N{:06d}".format, "ch_7K{:06d}".format
    for i in range(60):  # so that the kinds of the arguments are known
        bot.find(i)
        bot.say(i, Outcome.APPROVED, thread=own(i), quotes=[new(i)], text="done")
    steps: list[tuple[dict[str, Any], tuple[int, int]]] = [
        ({"thread": own(60), "text": "done"}, (1, 1)),
        ({"thread": own(60), "text": "done"}, (0, 0)),
        ({"text": "done"}, (0, 1)),
        ({"text": "done"}, (0, 1)),
        ({"thread": own(60), "quotes": [new(60)], "text": "done"}, (1, 1)),
        ({"thread": own(60), "quotes": [new(60)], "text": "done"}, (0, 0)),
        ({"thread": own(60), "quotes": [new(60), new(61)], "text": "done"}, (1, 1)),
        ({"quotes": [new(61), new(62)], "text": "done"}, (0, 1)),
        ({"quotes": [new(63), own(1060)], "text": "done"}, (1, 1)),
    ]
    bot.find(60, 60, 1060)
    for args, (present, total) in steps:
        was = bot.sought
        bot.say(60, Outcome.APPROVED, **args)
        assert bot.sought == (was[0] + present, was[1] + total), args


def test_of_a_list_only_what_is_new_to_the_session_says_where_it_is_from() -> None:
    """``strict``, where naming an id does not make it known: one that was not looked up is counted
    for the call that names it first, and not again for one that adds a thread that was."""
    bot = Threads(profile_config("strict"))
    own, new = "ch_3N{:06d}".format, "ch_7K{:06d}".format
    for i in range(30):
        bot.find(i)
        bot.say(i, Outcome.APPROVED, threads=[own(i)])
    key = bot.eng._sequence._flow_key(AGENT, "chat.post", "threads[]")
    present, total = bot.counts(key)
    bot.find(30)
    bot.say(30, Outcome.APPROVED, threads=[new(30)])
    assert bot.counts(key) == (present, total + 1)
    bot.say(30, Outcome.APPROVED, threads=[new(30), own(30)])
    assert bot.counts(key) == (present + 1, total + 2)


# -- arguments whose names are data ----------------------------------------------------------------


def files(
    profile: ProfileName,
    yes: Outcome,
    sessions: int,
    name: Callable[[int], str],
    calls: int = 20,
    tool: Callable[[int], str] = lambda i: "disk.save",
) -> list[int]:
    """An agent that saves files, each named by the argument that holds its text, one a session:
    how many calls of each session are flagged. ``yes``: what becomes of those."""
    eng, tr = Engine(profile_config(profile)), SessionTracker()
    out = []
    for i in range(sessions):
        flagged = 0
        for k in range(calls):
            e = make_env(
                tracker=tr,
                agent_id=AGENT,
                tool_id=tool(i),
                session_id=f"s{i}",
                ts_unix_ms=1_700_000_000_000 + i * 6 * 3_600_000 + k * 60_000,
                args={"files": {name(i): f"version {k % 3}"}},
            )
            ok = eng.score(e).decision is Decision.ALLOW
            outcome = Outcome.ALLOWED if ok else yes
            eng.update(e, outcome)
            tr.observe(e, outcome)
            flagged += not ok
        out.append(flagged)
    return out


SYLLABLES: Final = ("am", "ber", "cor", "del", "fin", "gar", "hol", "jun", "kel", "lum")


def word(i: int) -> str:
    """A name of its own for each number up to a thousand, without a digit in it."""
    return "".join(SYLLABLES[i // 10**k % 10] for k in range(3))


@PROFILES
@pytest.mark.parametrize("name", [word, lambda i: f"src/{word(i)}.py", lambda i: f"order {i}"])
@pytest.mark.parametrize("yes", [Outcome.APPROVED, Outcome.ALLOWED])
def test_names_of_its_own_in_every_session_are_soon_no_question(
    profile: ProfileName, name: Callable[[int], str], yes: Outcome
) -> None:
    """Counted by call, one in twenty would bring a new name, and a person would be asked about each
    for ever. What the first ten sessions bring says only that the agent is young; when three more
    have brought one it is usual. With an approval one call a session is asked about; without one
    up to all twenty are."""
    flagged = files(profile, yes, 60, name)
    assert [n > 0 for n in flagged] == [False] * 2 + [True] * 11 + [False] * 47, flagged
    assert max(flagged) == (1 if yes is Outcome.APPROVED else 20)


@PROFILES
@pytest.mark.parametrize(("yes", "most"), [(Outcome.APPROVED, 1), (Outcome.ALLOWED, 60)])
def test_long_sessions_with_a_name_each_are_soon_no_question_either(
    profile: ProfileName, yes: Outcome, most: int
) -> None:
    """What ran without an approval shows it as well, though it stays unknown."""
    flagged = files(profile, yes, 20, word, calls=60)
    assert [n > 0 for n in flagged] == [False] + [True] * 12 + [False] * 7, flagged
    assert max(flagged) == most


@PROFILES
def test_a_tool_of_its_own_in_every_session_is_soon_no_question(profile: ProfileName) -> None:
    """Later than an argument is: about a tool with few calls a person is asked from .5 on, so more
    than half of the sessions must have brought one."""
    flagged = files(
        profile, Outcome.APPROVED, 60, lambda i: "text", 60, tool=lambda i: f"run.{word(i)}"
    )
    assert [n > 0 for n in flagged] == [False] + [True] * 20 + [False] * 39, flagged
    assert set(flagged[2:21]) == {1}


def names(rec: NameCounts, session: str, *new: str) -> None:
    """A call of the session with an argument that all have, and these."""
    rec.push({x: {} for x in ("usual", *new)}, session=session)


def old_enough() -> NameCounts:
    """The names that ten sessions used, all the same: what the next ones bring counts."""
    rec = NameCounts()
    for i in range(SESSIONS_MIN):
        names(rec, f"old {i}")
    return rec


def test_a_session_that_brings_a_name_counts_once() -> None:
    """Three sessions must have done it, the first ten aside: they find what the tool takes."""
    rec = NameCounts()
    for i in range(10):
        for k in range(50):
            names(rec, f"first {i}", *([f"a {i}", f"b {i}"] if k == 7 else []))
    for i in range(2):
        for k in range(50):
            names(rec, f"s{i}", f"own {i}", *([f"more {i} {k}"] if k < 9 else []))
    assert list(rec.sessions.values()) == [set()] * 10 + [{""}] * 2
    assert rec.share(3) == rec.rate() < 0.15
    names(rec, "s2", "own 2")
    assert rec.share(3) == 3 / 13 and rec.share(4) == rec.rate() < 0.15


def test_a_session_counts_where_it_brought_a_name() -> None:
    """One in ``metadata`` says nothing about the arguments themselves. (The first of all does:
    ``metadata`` is new as well.)"""
    rec = old_enough()
    for i in range(9):
        for k in range(20):
            names(rec, f"s{i}", *([f"metadata.order {i}"] if k == 9 else []))
    names(rec, "s9", "owner")
    assert rec.share(3, "metadata") == 9 / 20 and rec.share(3) == rec.rate() < 0.05
    assert list(rec.sessions.values())[10:] == [{"", "metadata"}, *[{"metadata"}] * 8, {""}]


def test_the_calls_count_where_they_say_more() -> None:
    rec = NameCounts()
    for k in range(60):
        names(rec, "first" if k < 5 else "second", f"x{k}")
    assert rec.share(1) == rec.rate() == pytest.approx(1.0)
    assert rec.sessions[session_hash("first")] == set()


def test_a_name_that_a_later_call_of_a_session_brings_counts_for_the_session() -> None:
    rec = old_enough()
    for i in range(5):
        for k in range(20):
            names(rec, f"s{i}", *([f"own {i}"] if k > 10 else []))
    assert list(rec.sessions.values()) == [set()] * 10 + [{""}] * 5


def test_only_the_latest_sessions_are_kept() -> None:
    rec = NameCounts()
    for i in range(300):
        names(rec, f"s{i}", *([f"own {i}"] if i < 200 else []))
    assert len(rec.sessions) == 64 and not any(rec.sessions.values())
    assert rec.share(3) < 0.15


def test_a_held_first_use_counts_for_its_session() -> None:
    rec = old_enough()
    for i in range(4):
        names(rec, f"s{i}")
        for _ in range(3):
            rec.count({""}, session=f"s{i}")
    assert list(rec.sessions.values()) == [set()] * 10 + [{""}] * 4


def test_a_held_first_use_of_a_tool_counts_for_its_session() -> None:
    eng, tr = Engine(profile_config("hold-fixed")), SessionTracker()
    for i in range(61):
        e = make_env(
            tracker=tr,
            agent_id=AGENT,
            tool_id="desk.note" if i < 60 else "pay.out",
            session_id=f"s{i}",
            ts_unix_ms=1_700_000_000_000 + i * 3_600_000,
            args={},
        )
        assert (eng.score(e).decision is Decision.ALLOW) is (i < 60)
        eng.update(e, Outcome.ALLOWED)
        tr.observe(e, Outcome.ALLOWED)
    assert eng.store.get(key_args(AGENT, "pay.out")) is None
    tools = eng.store.get(key_args(AGENT, ""))
    assert isinstance(tools, NameCounts)
    assert list(tools.sessions.values()) == [set()] * 60 + [{""}]


def test_the_sessions_of_names_survive_a_restart_and_have_no_name() -> None:
    rec = old_enough()
    for i in range(5):
        names(rec, f"the case of client {i}", f"own {i}", *(["a.b.c"] if i == 3 else []))
    assert list(rec.sessions.values())[13] == {"", "a", "a.b"}
    dump = orjson.dumps(rec.to_dict())
    assert NameCounts.from_dict(orjson.loads(dump)) == rec and b"client" not in dump


@EACH
def test_sessions_are_kept_for_names_only_with_the_switch(on: bool) -> None:
    eng, tr = Engine(profile_config("hold-fixed").replace(learn_per_call=on)), SessionTracker()
    for i in range(3):
        e = make_env(tracker=tr, agent_id=AGENT, session_id=f"s{i}", args={"a": i})
        eng.score(e)
        eng.update(e, Outcome.ALLOWED)
        tr.observe(e, Outcome.ALLOWED)
        for tool in (e.tool_id, ""):
            rec = eng.store.get(key_args(AGENT, tool))
            assert isinstance(rec, NameCounts)
            assert len(rec.sessions) == (i + 1 if on else 0)
            assert ("sessions" in rec.to_dict()) is on


def test_two_sessions_with_a_new_name_do_not_end_the_question() -> None:
    """Of an agent whose sessions all use the same arguments."""
    eng, tr = Engine(profile_config("hold-fixed")), SessionTracker()

    def save(i: int, k: int, outcome: Outcome = Outcome.ALLOWED, **more: str) -> Decision | None:
        ts = 1_700_000_000_000 + i * 6 * 3_600_000 + k * 60_000
        e = make_env(
            tracker=tr,
            agent_id=AGENT,
            tool_id="disk.save",
            session_id=f"s{i}",
            ts_unix_ms=ts,
            args={"text": f"version {k % 3}", **more},
        )
        decision = eng.score(e).decision
        eng.update(e, outcome)
        tr.observe(e, outcome)
        return decision

    for i in range(10):
        for k in range(20):
            assert save(i, k) is Decision.ALLOW
    ask = Decision.REQUIRE_APPROVAL
    assert save(10, 0, Outcome.APPROVED, owner="me") is ask
    assert save(11, 0, Outcome.APPROVED, group="us") is ask
    assert save(12, 0, Outcome.APPROVED, target="them") is ask
    assert save(13, 0, share="all") is Decision.ALLOW  # three of the last thirteen did


Step = tuple[str, str | list[str]]


def edits(
    conf: EngineConfig,
    sessions: int,
    steps: Callable[[int], Iterable[Step]],
    yes: Outcome = Outcome.ALLOWED,
) -> tuple[list[int], tuple[int, int]]:
    """An agent that reads files and saves files: how many calls of each session are flagged, and
    how many saves of all that counted were of a file it had read. ``yes``: what becomes of a
    flagged call."""
    hints = {"disk.read": ToolHint(kind="read"), "disk.save": ToolHint(kind="write")}
    eng, tr = Engine(conf, hints=hints), SessionTracker()
    flagged = [0] * sessions
    for i in range(sessions):
        for k, (tool, file) in enumerate(steps(i)):
            e = make_env(
                tracker=tr,
                agent_id=AGENT,
                tool_id=f"disk.{tool}",
                session_id=f"s{i}",
                ts_unix_ms=1_700_000_000_000 + i * 6 * 3_600_000 + k * 20_000,
                args={"file": file},
                response_meta=ResponseMeta(),
            )
            ok = eng.score(e).decision is Decision.ALLOW
            outcome = Outcome.ALLOWED if ok else yes
            eng.update(e, outcome)
            tr.observe(e, outcome)
            flagged[i] += not ok
    recs = [eng.store.get(key_read(AGENT, "disk.save", path)) for path in ("file", "file[]")]
    (rec,) = (r for r in recs if isinstance(r, ReadRecord))
    return flagged, (rec.present, rec.total)


@pytest.mark.parametrize("yes", [Outcome.APPROVED, Outcome.ALLOWED])
def test_a_new_file_after_many_edits_is_not_held_to_a_read(yes: Outcome) -> None:
    """Each session edits two files that it read, in turn, and then writes a new one. Counted by
    call, twenty of twenty-one saves are of a file that was read, and the new one would be stopped
    in every session."""

    def steps(i: int) -> list[Step]:
        own, other, new = (f"{x}/{word(i)}.md" for x in ("src", "lib", "notes"))
        edited: list[Step] = [("save", own), ("save", other)] * 10
        return [("read", own), ("read", other), *edited, ("save", new)]

    flagged, counted = edits(profile_config("strict"), 60, steps, yes)
    assert not any(flagged), flagged
    assert counted == (120, 180)


@pytest.mark.parametrize(
    ("steps", "read", "by_call"),
    [
        ([("read", "a"), ("read", "b"), *[("save", "a"), ("save", "b")] * 3], (2, 2), (6, 6)),
        ([("read", "a"), ("save", "new"), ("save", "new"), ("save", "new")], (0, 1), (0, 3)),
        ([("read", "a"), *[("save", "a"), ("save", "new")] * 3], (1, 2), (3, 6)),
        ([("save", "a"), ("read", "a"), ("save", "b"), ("save", "a")], (0, 2), (1, 3)),  # too late
        ([("read", "a"), ("read", "b"), ("save", ["a"]), ("save", ["a", "b"])], (2, 2), (2, 2)),
        ([("read", "a"), ("save", ["a"]), ("save", ["a", "new"])], (1, 2), (1, 2)),
        ([("read", "a"), ("save", ["a", "new"]), ("save", ["new"])], (0, 1), (0, 2)),
        ([("read", "a"), ("save", ["new"]), ("save", ["a", "new"])], (1, 2), (0, 2)),
    ],
)
def test_a_session_counts_a_file_once_among_the_reads_before_a_save(
    steps: list[Step], read: tuple[int, int], by_call: tuple[int, int]
) -> None:
    """When it is first saved. Of a list only the new ones say whether it was read."""
    conf = profile_config("strict")
    assert edits(conf, 1, lambda _: steps)[1] == read
    assert edits(conf.replace(learn_per_call=False), 1, lambda _: steps)[1] == by_call


@EACH
def test_a_held_list_is_counted_by_the_engine_too(on: bool) -> None:
    """Each address in it, and each domain as far as those are counted."""
    conf = profile_config("hold-fixed").replace(
        learn_per_call=on, hold_warm_n=10, hold_nov_count="all"
    )
    eng, tr = Engine(conf), SessionTracker()

    def mail(i: int, *to: str) -> Decision | None:
        e = make_env(
            tracker=tr,
            agent_id=AGENT,
            tool_id=TOOL,
            session_id=f"s{i}",
            ts_unix_ms=1_700_000_000_000 + i * 3_600_000,
            args={"to": list(to)},
        )
        res = eng.score(e)
        eng.update(e, Outcome.ALLOWED)
        return res.decision

    for i in range(60):
        mail(i, "ann@acme.example", "bob@acme.example")
    before = []
    for path in ("to[]", "to[].__domain__"):
        rec = eng.store.get(key_nov(AGENT, TOOL, path))
        assert isinstance(rec, NoveltyRecord)
        before.append((rec, rec.n_total, rec.n_singletons))
    assert mail(60, "ann@acme.example", "bob@acme.example", "eve@evil.example") is Decision.BLOCK
    more = [(rec.n_total - n, rec.n_singletons - new) for rec, n, new in before]
    assert more == [pytest.approx((1, share if on else 1)) for share in (1 / 3, 1 / 2)]
