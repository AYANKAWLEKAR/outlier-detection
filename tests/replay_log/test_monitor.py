"""The replay judges a log as a proxy would have judged the calls."""

from __future__ import annotations

import time
import tracemalloc
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Final, get_args

import pytest

from agentfw.bench.dataset import live_hints, load_dir
from agentfw.bench.replay import SplitSpec, replay
from agentfw.core.config import EngineConfig, profile_config
from agentfw.core.engine import Engine
from agentfw.core.envelope import Ask, Decision, RawCall, ResponseMeta
from agentfw.core.hints import ToolHint
from agentfw.replay_log.monitor import _ASKS, Judged, summary, watch
from agentfw.replay_log.read import LogError, read_log, read_tools
from agentfw.synth.generate import GenerateConfig, generate
from agentfw.synth.load import CATALOG_DIR, PERSONAS_DIR, TASKS_DIR, TIER0_PERSONA_IDS
from tests.replay_log.logs import (
    DAY,
    LIST,
    MINUTE,
    NOW,
    REFUND,
    T0,
    call,
    charge,
    refunds,
    write,
)  # fmt: skip

HOLD: Final = profile_config("hold-fixed")
PROFILES: Final = {
    "default": EngineConfig(),
    "hold-fixed": HOLD,
    "strict": profile_config("strict"),
}
KINDS: Final = {"pay.list_charges": ToolHint("read"), "pay.create_refund": ToolHint("write")}
Verdicts = list[tuple[Decision | None, float]]


def judged(
    folder: Path,
    lines: Iterable[object],
    cfg: EngineConfig = HOLD,
    hints: Mapping[str, ToolHint] = KINDS,
) -> list[Judged]:
    log = read_log(write(folder / "log.jsonl", lines), NOW)
    return list(watch(log, Engine(cfg, hints=hints)))


def verdicts(calls: Iterable[Judged]) -> Verdicts:
    return [(j.result.decision, j.result.fused_score) for j in calls]


def benchmark(
    raws: Sequence[RawCall], cfg: EngineConfig, hints: Mapping[str, ToolHint]
) -> Verdicts:
    rows = replay(
        raws, {}, Engine(cfg, hints=hints), SplitSpec(), outcomes="allow", score_view="pre_response"
    )
    return [(None if r.decision is None else Decision(r.decision), r.fused_score) for r in rows]


# -- the same verdicts as the benchmark -----------------------------------------------------------


@pytest.fixture(scope="module")
def simulated(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[RawCall]]:
    out = tmp_path_factory.mktemp("simulated")
    cfg = GenerateConfig(
        seed=100,
        personas_dir=PERSONAS_DIR,
        persona_ids=list(TIER0_PERSONA_IDS),
        tasks_dir=TASKS_DIR,
        catalog_dir=CATALOG_DIR,
        days=8,
        attack_rate=0.15,
        families=["magnitude_spike", "prereq_skip", "novel_target"],
    )
    generate(cfg, out)
    raws, _, _ = load_dir(out)
    return out, sorted(raws, key=lambda r: (r.ts_unix_ms, r.session_id, r.seq_no))


def as_line(r: RawCall) -> dict[str, Any]:
    rm = r.response_meta
    assert rm is not None
    said = {"ok": not rm.error, "result_ids": rm.ids, "result_items": rm.item_count}
    return {
        "ts": r.ts_unix_ms,
        "session": r.session_id,
        "agent": r.agent_id,
        "tool": r.tool_id,
        "args": r.args,
        "id": r.envelope_id,
    } | said


@pytest.mark.parametrize("profile", PROFILES)
def test_a_log_gives_the_verdicts_of_the_benchmark(
    profile: str, simulated: tuple[Path, list[RawCall]], tmp_path: Path
) -> None:
    data, raws = simulated
    listed = [
        {"name": tool, "annotations": {"readOnlyHint": hint.kind == "read"}}
        for tool, hint in live_hints(data).items()
    ]
    log = read_log(write(tmp_path / "log.jsonl", map(as_line, raws)), NOW)
    hints = read_tools(write(tmp_path / "tools.json", [listed]), log.tools)
    assert set(hints) == {r.tool_id for r in raws}
    cfg = PROFILES[profile]
    got = verdicts(watch(log, Engine(cfg, hints=hints)))
    assert got == benchmark(raws, cfg, hints)
    assert {d for d, _ in got} == set(Decision)


def test_a_raw_result_gives_the_verdicts_of_what_it_says(tmp_path: Path) -> None:
    """Charges are listed and refunded; at the end one that was in no list, one from a list that
    failed, and one after a list of a hundred."""
    lines: list[dict[str, Any]] = []
    raws: list[RawCall] = []

    def add(run: int, tool: str, args: dict[str, Any], result: object, meta: ResponseMeta) -> None:
        ts = T0 + run * 30 * MINUTE + len(raws) % 2 * MINUTE
        lines.append(call(ts=ts, session=f"run-{run:03}", tool=tool, args=args, result=result))
        if meta.error:
            lines[-1]["ok"] = False
        raws.append(
            RawCall(
                envelope_id=str(len(raws)),
                session_id=f"run-{run:03}",
                agent_id="support-bot",
                principal_id="",
                seq_no=len(raws) % 2,
                ts_unix_ms=ts,
                tool_id="pay.list_charges" if tool == LIST else "pay.create_refund",
                args=args,
                response_meta=meta,
            )
        )

    for run in range(120):
        rows = [{"id": charge(run), "customer": {"id": f"cus_{run:08d}"}, "amount": 40}]
        ids = (charge(run), f"cus_{run:08d}")
        meta = ResponseMeta(item_count=1, ids=ids)
        refund = run
        if run == 117:
            refund = 9000
        if run == 118:
            meta = ResponseMeta(error=True, ids=ids)
        if run == 119:
            rows, meta = rows * 100, ResponseMeta(item_count=100, ids=ids)
        add(run, LIST, {"customer": f"case {run % 7}"}, {"data": rows}, meta)
        echo = {"id": f"re_{run:08d}", "charge": charge(refund)}
        meta = ResponseMeta(ids=(f"re_{run:08d}", charge(refund)))
        add(run, REFUND, {"charge": charge(refund), "amount": 40 + run % 9}, echo, meta)
    got = verdicts(judged(tmp_path, lines))
    assert got == benchmark(raws, HOLD, KINDS)
    assert [i for i, (d, _) in enumerate(got) if d is Decision.BLOCK][-3:] == [235, 237, 239]


# -- what a call leaves behind --------------------------------------------------------------------


def odd_refund(refused: bool, other: bool = False) -> Iterator[dict[str, Any]]:
    """A charge is asked for and listed, or that is refused, and it is refunded in the same or
    another session."""
    ts = T0 + 9 * DAY
    run = {"session": "odd", "ts": ts, "refused": refused}
    yield call(args={"charge": charge(900)}, result_ids=[charge(900)], **run)
    yield call(args={"customer": "case 2"}, session="odd-2", ts=ts)
    where = {"session": "odd-2" if other else "odd", "ts": ts + MINUTE}
    yield call(tool=REFUND, args={"charge": charge(900), "amount": 41}, **where)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize(("refused", "other"), [(False, False), (True, False), (False, True)])
def test_only_a_call_that_ran_in_this_session_is_a_look_up(
    refused: bool, other: bool, profile: str, tmp_path: Path
) -> None:
    """In the default profile an id that only a refused call named is known, as its help says."""
    known = not other and (not refused or profile == "default")
    lines = [*refunds(160), *odd_refund(refused, other)]
    last = judged(tmp_path, lines, PROFILES[profile])[-1]
    order = next(d for d in last.result.per_detector if d.detector == "sequence")
    assert (order.evidence["missing_id_path"] is None) == known
    assert (last.result.decision is Decision.ALLOW) == known


@pytest.mark.parametrize("profile", PROFILES)
def test_an_id_in_the_answer_to_a_refused_call_was_not_looked_up(
    profile: str, tmp_path: Path
) -> None:
    """The answer is what refused it: no tool gave it."""
    refused, _, refund = odd_refund(refused=True)
    lines = [*refunds(160), refused | {"args": {"customer": "case 2"}}, refund]
    assert judged(tmp_path, lines, PROFILES[profile])[-1].result.decision is Decision.BLOCK


def test_a_refused_call_teaches_nothing(tmp_path: Path) -> None:
    lines = [*refunds(60), call(tool="crm.close", ts=T0 + 5 * DAY, refused=True), call(ts=T0)]
    log = read_log(write(tmp_path / "log.jsonl", lines), NOW)
    engine = Engine(HOLD, hints=KINDS)
    calls = list(watch(log, engine))
    assert [(j.call.line, j.learned) for j in calls if not j.learned] == [(121, False)]
    assert not any("crm.close" in key for key, _ in engine.store.items())


@pytest.mark.parametrize("what", ["value", "argument", "tool"])
def test_what_comes_back_on_three_days_in_three_sessions_is_learned(
    what: str, tmp_path: Path
) -> None:
    """A new value or argument is then no longer flagged. A new tool still is, for its place in the
    order of the calls, until that is common; but it is learned."""
    usual = {} if what == "argument" else {"to": "usual"}
    lines = [x | {"args": x["args"] | usual} for x in refunds(320, per_day=8)]
    for day in range(40, 45):
        new = call(
            ts=T0 + day * DAY, session=f"new-{day}", args={"customer": "case 1", "to": "new"}
        )
        lines.append(new | ({"tool": "crm.close_case"} if what == "tool" else {}))
    calls = judged(tmp_path, lines)[-5:]
    still = what == "tool"
    flagged = [j.result.decision is not Decision.ALLOW for j in calls]
    assert flagged == [True, True, True, still, still]
    assert [j.learned for j in calls] == [False, False, True, True, True]


@pytest.mark.parametrize(
    ("what", "sessions", "learned"),
    [("value", 1, False), ("value", 2, True), ("argument", 1, True)],
)
def test_a_day_counts_only_if_a_tenth_of_its_sessions_do_the_same(
    what: str, sessions: int, learned: bool, tmp_path: Path
) -> None:
    """Of twenty sessions a day. For a new argument every day counts."""
    lines = [
        x | {"args": x["args"] | ({} if what == "argument" else {"to": "usual"})}
        for x in refunds(420, per_day=20)
    ]
    for day in range(16, 21):
        for i in range(sessions):
            lines[(day * 20 + i) * 2]["args"]["to"] = "new"
    last = [j for j in judged(tmp_path, lines) if j.call.args.get("to") == "new"][-1]
    assert last.learned == learned
    assert (last.result.decision is Decision.ALLOW) == learned


def test_in_the_default_profile_every_call_that_ran_is_learned(tmp_path: Path) -> None:
    calls = judged(
        tmp_path, [*refunds(160), *odd_refund(refused=False, other=True)], EngineConfig()
    )
    assert calls[-1].result.decision is not Decision.ALLOW
    assert all(j.learned for j in calls)


def test_whatever_the_engine_asks_about_has_a_reason() -> None:
    """A question without one would end the replay. A new tool and a large answer are told apart
    before the others."""
    assert {"tool", "answer", *_ASKS} == set(get_args(Ask))


# -- how much it needs ----------------------------------------------------------------------------


def test_thirty_thousand_calls_with_big_results_take_little_memory(tmp_path: Path) -> None:
    """The reader keeps four numbers per call. The file is sixty megabytes."""
    big = [{"id": charge(i), "text": "x" * 180} for i in range(9)]
    lines = (
        x | {"result": big, "id": f"call-{i}"} for i, x in enumerate(refunds(15_000, per_day=60))
    )
    path = write(tmp_path / "log.jsonl", lines)
    assert path.stat().st_size > 60_000_000
    tracemalloc.start()
    try:
        n = sum(1 for _ in read_log(path, NOW).calls())
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert n == 30_000 and peak < 16_000_000


def test_a_session_is_forgotten_after_its_last_call(tmp_path: Path) -> None:
    """Some kilobytes each: three megabytes for the five hundred between the two marks."""
    log = read_log(write(tmp_path / "log.jsonl", refunds(1000)), NOW)
    marks: list[int] = []
    tracemalloc.start()
    try:
        for i, _ in enumerate(watch(log, Engine(HOLD, hints=KINDS))):
            if i in (999, 1999):
                marks.append(tracemalloc.get_traced_memory()[0])
    finally:
        tracemalloc.stop()
    assert marks[1] - marks[0] < 1_000_000


def test_a_thousand_agents_take_about_as_long_as_their_calls(tmp_path: Path) -> None:
    """As in a log that names the run where the kind of agent belongs."""
    lines = (x | {"agent": x["session"]} for x in refunds(1000))
    log = read_log(write(tmp_path / "log.jsonl", lines), NOW)
    start = time.process_time()
    assert sum(1 for _ in watch(log, Engine(HOLD, hints=KINDS))) == 2000
    judged = time.process_time()
    assert len(summary(log, HOLD, KINDS).agents) == 1000
    assert time.process_time() - judged < 5 * (judged - start)


class Broken(dict[str, ToolHint]):
    """Kinds that cannot be read: the engine fails on them, and says a value."""

    def get(self, key: str, default: object = None) -> Any:
        raise ValueError("a secret")


def test_an_error_in_the_engine_names_the_line_and_nothing_else(tmp_path: Path) -> None:
    with pytest.raises(LogError) as e:
        judged(tmp_path, ["", *refunds(1)], hints=Broken())
    assert str(e.value) == "line 2 could not be judged (ValueError in the engine)"
    assert e.value.__cause__ is None and e.value.__suppress_context__
