"""``learn_per_call``: one call is one example of how an agent works, however long a list it
carries, and a value counts as used again once a second session uses it
(``docs/decisions/020-opt-in-profiles.md``)."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any, Final

import orjson
import pytest

from agentfw.core.config import EngineConfig, profile_config
from agentfw.core.detectors.base import signed_log1p
from agentfw.core.detectors.magnitude import MagnitudeDetector, MagRecord
from agentfw.core.detectors.novelty import NoveltyDetector, NoveltyRecord
from agentfw.core.detectors.sequence import FlowRecord, SequenceDetector
from agentfw.core.engine import Engine
from agentfw.core.envelope import ActionEnvelope, Decision, FieldType, Outcome, Scalar
from agentfw.core.hints import ToolHint
from agentfw.core.normalize import SessionTracker
from agentfw.core.priors import PooledPriors
from agentfw.core.schema_infer import TypeInference, TypeRecord
from agentfw.core.state import (
    DictStore,
    key_flow,
    key_mag,
    key_nov,
    key_prior_mag,
    key_prior_nov,
    key_type,
)
from tests.core import test_sequence_flow as flow
from tests.core.test_novelty import AGENT, CAT, TOOL, StubTypes, score
from tests.factories import make_env

ON: Final = EngineConfig().replace(learn_per_call=True)
LIST: Final = "ccy[]"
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


def test_off_by_default_and_on_in_both_profiles() -> None:
    assert EngineConfig().learn_per_call is False
    assert profile_config("hold-fixed").learn_per_call and profile_config("strict").learn_per_call


# -- new values ------------------------------------------------------------------------------------


@pytest.mark.parametrize(("on", "new"), [(False, 1.0), (True, 0.75)])
def test_what_one_task_names_again_and_again_is_new_to_the_next(on: bool, new: float) -> None:
    """Every task has a branch of its own and names it four times: one call in four brings a new
    one, however often that task then uses it."""
    nov = NoveltyDetector(DictStore(), cfg(on))
    for i in range(40):
        use(nov, f"branch-{i}", session=f"s{i}", times=4)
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
    rec.push_call(["a"], "s1", ON)
    assert rec.n_singletons == pytest.approx(1)
    rec.push_call(["b"], "s2", ON)
    assert rec.n_singletons == pytest.approx(2 / 3)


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
    assert not rec.is_seen("x")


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
    priors.observe_values(TOOL, LIST, ["usd", "eur"], "s1")
    priors.observe_values(TOOL, LIST, ["usd", "gbp", "usd"], "s2")
    priors.observe_values(TOOL, LIST, [], "s2")
    rec = store.get(key_prior_nov(TOOL, LIST))
    assert isinstance(rec, NoveltyRecord)
    assert (rec.n_total, rec.n_singletons) == values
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
