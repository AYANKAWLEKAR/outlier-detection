"""The sequence detector's ``read`` part (``seq_read_index``): a declared write whose target no
declared read named earlier in the session, when this agent normally reads that target first."""

from __future__ import annotations

import dataclasses
import itertools
from pathlib import Path
from typing import Any, Final

import orjson
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agentfw.core.config import EngineConfig
from agentfw.core.detectors.sequence import ReadRecord, SequenceDetector
from agentfw.core.engine import Engine
from agentfw.core.envelope import (
    ActionEnvelope,
    Decision,
    FieldType,
    JsonValue,
    Outcome,
    ResponseMeta,
)
from agentfw.core.hints import ToolHint
from agentfw.core.hold import pattern_key
from agentfw.core.normalize import SessionTracker
from agentfw.core.schema_infer import TypeInference, TypeView
from agentfw.core.state import DictStore, StateStore, key_read, split_key
from agentfw.core.trajectory.authority import evidence_n
from agentfw.core.trajectory.flags import Flag
from tests.factories import make_env

AGENT: Final = "a1"
READ: Final = "gh.pull_request_read"
WRITE: Final = "gh.merge_pull_request"
PR: Final = "pullNumber"
HINTS: Final = {READ: ToolHint(kind="read"), WRITE: ToolHint(kind="write")}
OFF: Final = EngineConfig()
ON: Final = OFF.replace(seq_read_index=True)
OK: Final = ResponseMeta(item_count=1)
READ_KEYS: Final = {"unread_path", "r_read", "n_read"}
Args = dict[str, JsonValue]
_sid = itertools.count()


class NoTypes(TypeView):
    """No path is typed: the id-flow part stays silent."""

    def __init__(self) -> None:
        super().__init__(TypeInference(DictStore(), EngineConfig()), AGENT, "t")

    def __call__(self, path: str) -> FieldType:
        return FieldType.UNKNOWN


class AllIds(NoTypes):
    """Every path is ID-typed."""

    def __call__(self, path: str) -> FieldType:
        return FieldType.ID


TYPES: Final = NoTypes()


def detector(
    cfg: EngineConfig = ON, hints: dict[str, ToolHint] | None = None
) -> tuple[SequenceDetector, DictStore]:
    store = DictStore()
    return SequenceDetector(store, cfg, HINTS if hints is None else hints), store


class Session:
    """One agent session: ``env`` builds the next call, ``observe`` completes it."""

    def __init__(self) -> None:
        self.tr = SessionTracker()
        self.sid = f"s{next(_sid)}"
        self.n = 0

    def env(self, tool: str, args: Args, rm: ResponseMeta | None = OK) -> ActionEnvelope:
        self.n += 1
        return make_env(
            tracker=self.tr,
            session_id=self.sid,
            agent_id=AGENT,
            tool_id=tool,
            seq_no=self.n,
            args=args,
            response_meta=rm,
        )

    def observe(self, tool: str, args: Args) -> None:
        self.tr.observe(self.env(tool, args))

    def truncate(self) -> None:
        index = self.tr.index(self.sid)
        assert index is not None
        index.truncated = True


def write_after(reads: list[Args], args: Args, *, truncated: bool = False) -> ActionEnvelope:
    """The write ``args`` in a new session after these reads."""
    s = Session()
    for r in reads:
        s.observe(READ, r)
    if truncated:
        s.observe("x.other", {})
        s.truncate()
    return s.env(WRITE, args)


def learn(det: SequenceDetector, reads: list[Args], args: Args) -> None:
    """A session, every call allowed and learned: the reads, then the write."""
    s = Session()
    for tool, a in [*((READ, r) for r in reads), (WRITE, args)]:
        e = s.env(tool, a)
        det.update(e, TYPES)
        s.tr.observe(e)


def target(i: int) -> Args:
    return {PR: 1000 + i}


def warm(det: SequenceDetector, n: int, *, unread: int = 0) -> None:
    """``n`` sessions with distinct targets; all but the last ``unread`` read theirs first."""
    for i in range(n):
        learn(det, [target(i if i < n - unread else 10_000 + i)], target(i))


def part(det: SequenceDetector, e: ActionEnvelope) -> tuple[float, dict[str, object]]:
    """Score and evidence of the ``read`` part alone."""
    name, s, ev = det._parts(e, TYPES)[-1]
    assert name == "read" and set(ev) == READ_KEYS
    return s, ev


def record(store: StateStore, path: str = PR, tool: str = WRITE) -> ReadRecord:
    rec = store.get(key_read(AGENT, tool, path))
    assert isinstance(rec, ReadRecord)
    return rec


def read_records(store: StateStore) -> list[str]:
    return [k for k, r in store.items() if r.KIND == "read"]


def dump(store: StateStore, tmp_path: Path) -> bytes:
    store.dump(tmp_path / "state.jsonl")
    return (tmp_path / "state.jsonl").read_bytes()


def test_wrong_target_fires() -> None:
    det, _ = detector()
    warm(det, 60)
    (s,) = det.score(write_after([{PR: 7}], {PR: 8}), TYPES)
    assert s.score == 1.0 and s.evidence["fired"] == "read"
    assert (s.evidence["unread_path"], s.evidence["r_read"], s.evidence["n_read"]) == (PR, 1.0, 60)
    right = part(det, write_after([{PR: 7}], {PR: 7}))
    assert right == (0.0, {"unread_path": None, "r_read": 0.0, "n_read": 60})


def test_unread_long_path_fires() -> None:
    """Paths too long for ``flatten`` to keep are compared too. With no read at all the
    prerequisite part scores 1.0 as well and wins the tie."""
    det, _ = detector()
    paths = [f"src/{i:04d}/".ljust(57, "x") + ".py" for i in range(61)]
    assert {len(p) for p in paths} == {60}
    for p in paths[:60]:
        learn(det, [{"path": p}], {"path": p})
    e = write_after([], {"path": paths[60]})
    assert part(det, e) == (1.0, {"unread_path": "path", "r_read": 1.0, "n_read": 60})
    (s,) = det.score(e, TYPES)
    assert s.score == 1.0 and s.evidence["fired"] == "prereq"
    (wrong,) = det.score(write_after([{"path": paths[0]}], {"path": paths[60]}), TYPES)
    assert wrong.evidence["fired"] == "read" and paths[60] not in repr(wrong.evidence)


def test_a_write_does_not_count_as_a_read() -> None:
    det, _ = detector()
    warm(det, 60)
    s = Session()
    s.observe(READ, {PR: 7})
    s.observe(WRITE, {PR: 8})  # answered, so the index holds 8 as named by the write
    retry = s.env(WRITE, {PR: 8})
    assert retry.named_by[PR] == (frozenset({WRITE}),)
    assert part(det, retry)[0] == 1.0


def test_cold_and_low_rates_are_silent() -> None:
    e = write_after([{PR: 7}], {PR: 8})
    det, _ = detector()
    warm(det, 49)
    assert part(det, e) == (0.0, {"unread_path": None, "r_read": 0.0, "n_read": 49})
    learn(det, [{PR: 5}], {PR: 5})
    assert part(det, e)[0] == 1.0
    det, _ = detector()
    warm(det, 50, unread=5)
    assert part(det, e) == (0.9, {"unread_path": PR, "r_read": 0.9, "n_read": 50})
    det, _ = detector()
    warm(det, 50, unread=6)
    assert part(det, e) == (0.0, {"unread_path": None, "r_read": 0.0, "n_read": 50})


def test_a_constant_read_argument_earns_no_rule() -> None:
    det, store = detector()
    for i in range(200):
        learn(det, [{"ref": "main", PR: i}], {"base": "main", PR: i})
    assert (record(store, "base").present, record(store, "base").total) == (1, 1)
    s, ev = part(det, write_after([{"ref": "main", PR: 7}], {"base": "release-2", PR: 7}))
    assert (s, ev["unread_path"]) == (0.0, None)


def test_unread_repeats_are_counted() -> None:
    det, store = detector()
    warm(det, 5)
    s = Session()
    for _ in range(20):
        e = s.env(WRITE, {PR: 8})
        det.update(e, TYPES)
        s.tr.observe(e)
    assert (record(store).present, record(store).total) == (5, 25)


def test_an_unread_value_becomes_the_last_one_learned() -> None:
    det, store = detector()
    x, a, b = target(1), target(2), target(3)
    learn(det, [], x)
    learn(det, [x], x)  # read now, but no new value: only the unread call counts
    assert (record(store).present, record(store).total) == (0, 1)
    det, store = detector()
    learn(det, [a], a)
    learn(det, [], b)
    learn(det, [a], a)  # b came between, so a is a change again
    assert (record(store).present, record(store).total) == (2, 3)


def test_truncated_sessions_teach_nothing_unless_approved() -> None:
    det, store = detector()
    warm(det, 60)
    before = record(store).to_dict()
    read = write_after([{PR: 7}], {PR: 7}, truncated=True)
    unread = write_after([{PR: 7}], {PR: 8}, truncated=True)
    assert read.index_truncated and unread.index_truncated
    det.update(read, TYPES)
    det.update(unread, TYPES)
    assert record(store).to_dict() == before
    assert part(det, unread)[0] == 1.0  # still scored
    det.update(unread, TYPES, approved=True)
    assert (record(store).present, record(store).total) == (60, 61)


def test_undeclared_tools_are_ignored() -> None:
    undeclared = ToolHint()
    e = write_after([{PR: 7}], {PR: 8})
    for hints in ({}, {READ: undeclared, WRITE: undeclared}, {READ: ToolHint(kind="read")}):
        det, store = detector(hints=hints)
        warm(det, 60)
        assert read_records(store) == []
        assert part(det, e) == (0.0, {"unread_path": None, "r_read": 0.0, "n_read": 0})
    det, store = detector(hints={WRITE: ToolHint(kind="write")})
    warm(det, 60)
    assert (record(store).present, record(store).total) == (0, 60)  # an undeclared reader


def test_the_learned_write_guess_does_not_declare_a_write() -> None:
    """The id-flow part takes this undeclared tool for a write; the read part does not."""
    det, store = detector(hints={READ: ToolHint(kind="read")})
    ids = AllIds()
    for i in range(61):
        s = Session()
        for tool, rm in ((READ, OK), (WRITE, ResponseMeta())):
            e = s.env(tool, {"id": f"item-{i}"}, rm)
            det.update(e, ids)
            s.tr.observe(e)
    assert det.is_write(AGENT, WRITE)
    (score,) = det.score(write_after([{"id": "item-a"}], {"id": "item-b"}), ids)
    assert (score.evidence["unread_path"], score.evidence["n_read"]) == (None, 0)
    assert read_records(store) == []


def test_a_declaration_made_later_counts() -> None:
    """The hints are a live mapping the caller may add to."""
    hints: dict[str, ToolHint] = {}
    det, _ = detector(hints=hints)
    warm(det, 60)
    hints.update(HINTS)
    warm(det, 60)
    assert part(det, write_after([{PR: 7}], {PR: 8}))[0] == 1.0


def test_a_declared_read_is_never_scored() -> None:
    det, store = detector()
    warm(det, 60)
    assert {split_key(k)[2] for k in read_records(store)} == {WRITE}
    assert part(det, Session().env(READ, {PR: 9}))[0] == 0.0


def test_an_empty_list_is_neither() -> None:
    det, store = detector()
    learn(det, [], {"files": []})
    assert read_records(store) == []
    for i in range(60):
        learn(det, [{"files": [f"f{i}"]}], {"files": [f"f{i}"]})
    assert part(det, write_after([], {"files": []}))[0] == 0.0


def test_an_envelope_without_hashes_is_silent() -> None:
    """Built without ``normalize`` (no hashes, or hashes with no record of who named them)."""
    det, store = detector()
    warm(det, 60)
    before = record(store).to_dict()
    e = write_after([{PR: 7}], {PR: 8})
    for bare in (
        dataclasses.replace(e, arg_hashes=None),
        dataclasses.replace(e, arg_hashes=None, named_by={}),
        dataclasses.replace(e, named_by={}),
    ):
        assert part(det, bare)[0] == 0.0
        det.update(bare, TYPES, approved=True)
    assert record(store).to_dict() == before


@pytest.mark.parametrize(
    ("hashes", "named"),
    [
        ((), ()),
        ((), (frozenset({READ}),)),
        ((1,), ()),
        ((1, 2), (frozenset({READ}),)),
        ((1,), (frozenset[str](), frozenset[str]())),
    ],
    ids=["empty", "no-hash", "no-names", "one-name-short", "one-name-over"],
)
def test_a_path_whose_hashes_and_names_do_not_match_is_silent(
    hashes: tuple[int, ...], named: tuple[frozenset[str], ...]
) -> None:
    """Only a hand-built envelope has one. It is neither read nor unread; its other paths are
    handled as usual."""
    det, store = detector()
    for i in range(60):
        two: Args = {PR: i, "path": f"p{i}"}
        learn(det, [two], two)
    before = record(store).to_dict()
    e = write_after([], {PR: 7, "path": "new"})
    assert e.arg_hashes is not None
    bad = dataclasses.replace(
        e, arg_hashes={**e.arg_hashes, PR: hashes}, named_by={**e.named_by, PR: named}
    )
    assert part(det, bad) == (1.0, {"unread_path": "path", "r_read": 1.0, "n_read": 60})
    alone = dataclasses.replace(e, arg_hashes={PR: hashes}, named_by={PR: named})
    assert part(det, alone) == (0.0, {"unread_path": None, "r_read": 0.0, "n_read": 0})
    for odd in (bad, alone):
        det.update(odd, TYPES, approved=True)
    assert record(store).to_dict() == before
    assert (record(store, "path").present, record(store, "path").total) == (60, 61)


def test_many_values_ask_for_each_tool_kind_once() -> None:
    """Values named by the same tools share one answer, across the call's paths too. A path with
    no record, or with fewer than ``prereq_min_n`` calls, asks nothing."""

    class Counting(dict[str, ToolHint]):
        asked = 0

        def get(self, key: str, default: Any = None) -> Any:
            self.asked += key == READ
            return super().get(key, default)

    hints = Counting(HINTS)
    det, _ = detector(hints=hints)
    warm_args: list[Args] = [{"a": [f"a{i}"], "b": [f"b{i}"]} for i in range(60)]
    for args in warm_args:
        learn(det, [args], args)
    many: Args = {k: [f"{k}{i}" for i in range(300)] for k in ("a", "b")}
    e = write_after([many], many)
    hints.asked = 0
    assert part(det, e)[0] == 0.0
    assert hints.asked == 1
    # "a0" was read, so asking about it would show: no record on "c", then one below 50 calls
    assert part(det, write_after([many], {"c": "a0"}))[0] == 0.0
    assert hints.asked == 1
    for i in range(49):
        learn(det, [{"c": f"c{i}"}], {"c": f"c{i}"})
    hints.asked = 0
    assert part(det, write_after([many], {"c": "a0"}))[0] == 0.0
    assert hints.asked == 0


def test_every_value_on_a_path_must_be_read() -> None:
    det, store = detector()
    for i in range(60):
        two: Args = {"files": [f"a{i}", f"b{i}"]}
        learn(det, [two], two)
    e = write_after([{"files": ["a"]}], {"files": ["a", "b"]})
    assert part(det, e) == (1.0, {"unread_path": "files[]", "r_read": 1.0, "n_read": 60})
    assert part(det, write_after([{"files": ["b", "a"]}], {"files": ["a", "b"]}))[0] == 0.0
    # the last value learned is the whole list, in order: a repeat is skipped, a reordering not
    last: Args = {"files": ["a59", "b59"]}
    learn(det, [last], last)
    assert record(store, "files[]").total == 60
    learn(det, [last], {"files": ["b59", "a59"]})
    assert record(store, "files[]").total == 61
    # nor is a list that differs only after its first value
    other: Args = {"files": ["b59", "c"]}
    learn(det, [other], other)
    assert record(store, "files[]").total == 62


def test_the_highest_rate_wins_and_ties_go_by_path() -> None:
    det, _ = detector()
    for i in range(60):
        args: Args = {"b": f"b{i}", "a": f"a{i}", "c": f"c{i}"}
        read: Args = {k: v for k, v in args.items() if k != "a" or i >= 3}  # a: 57 of 60
        learn(det, [read], args)
    assert part(det, write_after([], {"c": "x", "b": "y", "a": "z"}))[1]["unread_path"] == "b"
    assert part(det, write_after([], {"a": "z"})) == (
        0.95,
        {"unread_path": "a", "r_read": 0.95, "n_read": 60},
    )


def test_n_read_is_the_count_of_the_path_that_fired() -> None:
    det, store = detector()
    for i in range(80):  # "a": 76 of 80 read; "b", from the 21st call on: 60 of 60
        args: Args = {"a": f"a{i}"} if i < 20 else {"a": f"a{i}", "b": f"b{i}"}
        read: Args = {k: v for k, v in args.items() if k != "a" or i >= 4}
        learn(det, [read], args)
    assert (record(store, "a").total, record(store, "b").total) == (80, 60)
    e = write_after([], {"a": "x", "b": "y"})
    assert part(det, e) == (1.0, {"unread_path": "b", "r_read": 1.0, "n_read": 60})


def test_n_read_is_the_deepest_count_when_nothing_fires() -> None:
    det, store = detector()
    for i in range(80):
        args: Args = {"a": f"a{i}"} if i < 20 else {"a": f"a{i}", "b": f"b{i}"}
        learn(det, [args], args)
    assert (record(store, "a").total, record(store, "b").total) == (80, 60)
    both: Args = {"a": "x", "b": "y"}
    quiet = {"unread_path": None, "r_read": 0.0, "n_read": 80}
    assert part(det, write_after([both], both)) == (0.0, quiet)


def test_switch_off_leaves_no_trace(tmp_path: Path) -> None:
    """Off: no evidence key, no record, no ``r:`` key even looked up; on: only the part's own."""

    class Spy(DictStore):
        asked: set[str] = set()

        def get(self, key: str) -> Any:
            self.asked.add(key)
            return super().get(key)

    spy = Spy()
    off = SequenceDetector(spy, OFF, HINTS)
    on, on_store = detector()
    warm(off, 60)
    warm(on, 60)
    e = write_after([{PR: 7}], {PR: 8})
    (a,), (b,) = off.score(e, TYPES), on.score(e, TYPES)
    assert [p[0] for p in off._parts(e, TYPES)] == ["trans", "prereq", "flow"]
    assert not set(a.evidence) & READ_KEYS
    assert set(b.evidence) == set(a.evidence) | READ_KEYS
    assert not [k for k in spy.asked if k.startswith("r:")]
    assert read_records(on_store) == [key_read(AGENT, WRITE, PR)]
    on_store.delete(key_read(AGENT, WRITE, PR))
    assert dump(spy, tmp_path) == dump(on_store, tmp_path)


def test_record_round_trip_holds_no_argument_text(tmp_path: Path) -> None:
    det, store = detector()
    learn(det, [], {"path": "secret/plan.txt"})
    raw = dump(store, tmp_path)
    assert b"secret" not in raw
    back = DictStore()
    back.load(tmp_path / "state.jsonl")
    assert record(back, "path") == record(store, "path")
    assert dump(back, tmp_path) == raw


# -- through the engine --------------------------------------------------------------------------


def engine_warm(cfg: EngineConfig, n: int = 60) -> Engine:
    eng = Engine(cfg, hints=HINTS)
    for i in range(n):
        s = Session()
        for tool in (READ, WRITE):
            e = s.env(tool, target(i))
            eng.score(e)
            eng.update(e, Outcome.APPROVED)
            s.tr.observe(e)
    return eng


def test_an_unread_write_through_the_engine() -> None:
    """The verdict names the path, raises the flag, counts the rule's own calls and holds by
    path. (Both targets are ordinary numbers: no other detector ties with the rule.)"""
    e = write_after([target(20)], target(30))
    result = engine_warm(ON).score(e)
    (seq,) = [s for s in result.per_detector if s.detector == "sequence"]
    assert (seq.evidence["fired"], seq.evidence["n_read"], evidence_n(seq)) == ("read", 60, 60)
    (reason,) = [r for r in result.reasons if r.detector == "sequence"]
    assert reason.unread_path == PR
    assert result.trajectory is not None and Flag.PREREQ_MISSING in result.trajectory.flags
    assert pattern_key(e, result.per_detector, ON) == f"{WRITE}|sequence||read:{PR}"


@pytest.mark.parametrize("age", [False, True])  # with it, an irreversible call has its own branch
def test_engine_passes_approval(age: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = engine_warm(ON.replace(seq_age_discount=age), 5)
    if age:
        monkeypatch.setattr(eng, "_irreversible", lambda e: True)
    e = write_after([{PR: 7}], {PR: 8}, truncated=True)
    for outcome, total in ((Outcome.BLOCKED, 5), (Outcome.ALLOWED, 5), (Outcome.APPROVED, 6)):
        eng.score(e)
        eng.update(e, outcome)
        assert record(eng.store).total == total, outcome
    full = write_after([{PR: 7}], {PR: 8})
    eng.update(full, Outcome.BLOCKED)
    assert record(eng.store).total == 6
    eng.update(full, Outcome.ALLOWED)
    assert record(eng.store).total == 7


def test_held_calls_teach_nothing() -> None:
    hold = ON.replace(learn_flagged="hold", hold_warm_n=100)
    eng, ref = engine_warm(hold), engine_warm(ON)
    e = write_after([{PR: 7}], {PR: 8})
    before = record(eng.store).to_dict()
    assert eng.score(e).decision in (Decision.BLOCK, Decision.REQUIRE_APPROVAL)
    eng.update(e, Outcome.ALLOWED)
    assert eng.hold_stats()["held"] == 1
    assert record(eng.store).to_dict() == before
    ref.score(e)
    ref.update(e, Outcome.ALLOWED)
    assert record(ref.store).to_dict() != before  # what holding kept out


def test_an_established_prerequisite_pattern_does_not_teach_unread_writes() -> None:
    """Benign writes that read their target too long ago for the tool window establish a
    prerequisite pattern. Unread writes score as high on that part, and are still held."""
    filler = "gh.list_issues"
    cfg = ON.replace(learn_flagged="hold", hold_warm_n=100, hold_min_days=1, hold_min_share=0.0)
    eng = Engine(cfg, hints=HINTS | {filler: ToolHint(kind="read")})

    def call(s: Session, tool: str, args: Args, outcome: Outcome) -> str:
        e = s.env(tool, args)
        result = eng.score(e)
        eng.update(e, outcome)
        s.tr.observe(e)
        return pattern_key(e, result.per_detector, cfg)

    for i in range(60):  # two unread writes: neither rate is 1.0
        s = Session()
        call(s, READ, target(i if i >= 2 else i + 30), Outcome.APPROVED)
        call(s, WRITE, target(i), Outcome.APPROVED)
    benign = f"{WRITE}|sequence||prereq:{READ}"
    for i in range(cfg.hold_min_sessions):  # the last one is accepted and learned
        s = Session()
        call(s, READ, target(i + 10), Outcome.ALLOWED)
        for _ in range(4):
            call(s, filler, {}, Outcome.ALLOWED)
        assert call(s, WRITE, target(i + 10), Outcome.ALLOWED) == benign
    assert record(eng.store).total == 61

    before, stats = record(eng.store).to_dict(), eng.hold_stats()
    s = Session()
    keys = [call(s, WRITE, target(i + 30), Outcome.ALLOWED) for i in range(8)]
    assert record(eng.store).to_dict() == before
    assert eng.hold_stats()["held"] == stats["held"] + 8
    assert keys == [f"{benign}|read:{PR}"] * 8


def test_an_established_velocity_pattern_does_not_teach_unread_writes() -> None:
    """Benign writes of a large amount, target read, establish a velocity pattern whose key does
    not hold the amount. Unread writes of large amounts tie or lose to it, and are still held."""
    day = 86_400_000
    cfg = ON.replace(learn_flagged="hold", hold_warm_n=100, hold_min_share=0.0)
    eng = Engine(cfg, hints=HINTS)
    ts = make_env().ts_unix_ms // day * day

    def call(s: Session, tool: str, args: Args, outcome: Outcome) -> str:
        nonlocal ts
        ts += 5 * 60_000
        e = dataclasses.replace(s.env(tool, args), ts_unix_ms=ts)
        result = eng.score(e)
        eng.update(e, outcome)
        s.tr.observe(e)
        return pattern_key(e, result.per_detector, cfg)

    def pair(s: Session, i: int, amount: int, outcome: Outcome, *, read: bool) -> str:
        call(s, READ, target(i if read else i + 5000), outcome)
        return call(s, WRITE, target(i) | {"amount": amount}, outcome)

    for i in range(60):
        pair(Session(), i, 50 + i % 7, Outcome.APPROVED, read=i >= 2)
        ts += day // 4
    keys = []
    for i in range(6):
        ts += day
        keys.append(pair(Session(), 100 + i, 900 + 17 * i, Outcome.ALLOWED, read=True))
    benign = f"{WRITE}|velocity|amount|sum:1"
    assert keys.count(benign) >= cfg.hold_min_sessions  # accepted

    ts += day
    before = record(eng.store).to_dict()
    s = Session()
    keys = [pair(s, 200 + i, 900 + 31 * i, Outcome.ALLOWED, read=False) for i in range(8)]
    assert record(eng.store).to_dict() == before
    assert keys == [f"{benign}|read:{PR}"] * 8


_values = st.one_of(
    st.integers(0, 3), st.text("ab", max_size=2), st.none(), st.lists(st.integers(0, 3), max_size=3)
)
_args = st.dictionaries(st.sampled_from([PR, "path", "files"]), _values, max_size=3)


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(st.sampled_from([READ, WRITE]), _args), max_size=20), _args)
def test_score_is_pure(steps: list[tuple[str, Args]], last: Args) -> None:
    det, store = detector(ON.replace(prereq_min_n=2, prereq_rate=0.5))
    s = Session()
    for tool, args in steps:
        e = s.env(tool, args)
        det.update(e, TYPES)
        s.tr.observe(e)

    def state() -> bytes:
        rows = {k: r.to_dict() for k, r in store.items()}
        return orjson.dumps(rows, option=orjson.OPT_SORT_KEYS)

    before = state()
    e = s.env(WRITE, last)
    first = det.score(e, TYPES)
    assert det.score(e, TYPES) == first and state() == before
