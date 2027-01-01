"""``learn_per_call``: a step that a session takes again says nothing new about the order an agent
works in. So what each session does once, after a run of the same or many rounds of the same few
calls, is as usual as it is (``docs/decisions/020-opt-in-profiles.md``)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Final

import orjson
import pytest

from agentfw.core.config import EngineConfig, ProfileName, profile_config
from agentfw.core.detectors.sequence import TransRecord
from agentfw.core.engine import Engine
from agentfw.core.envelope import Outcome, ResponseMeta
from agentfw.core.normalize import RECENT_MAX, SessionTracker
from agentfw.core.state import key_trans
from tests.core.test_sequence_read import AGENT, Session
from tests.core.test_strict_context import step

A, B, C, D = (f"x.{c}" for c in "abcd")
ON: Final = EngineConfig().replace(learn_per_call=True)
PROFILES: Final = pytest.mark.parametrize("profile", ["hold-fixed", "strict"])


def counted(cfg: EngineConfig, *sessions: Sequence[str]) -> TransRecord:
    """What an engine counted of these sessions, all approved."""
    return record(taught(cfg, *sessions))


def taught(cfg: EngineConfig, *sessions: Sequence[str]) -> Engine:
    eng = Engine(cfg)
    for tools in sessions:
        s = Session()
        for tool in tools:
            step(eng, s, tool, {}, ResponseMeta(), Outcome.APPROVED)
    return eng


def record(eng: Engine) -> TransRecord:
    rec = eng.store.get(key_trans(AGENT))
    assert isinstance(rec, TransRecord)
    return rec


def unusual(eng: Engine, *before: str, tool: str) -> float:
    """What ``tool`` scores for its place after these calls."""
    s = Session()
    for x in before:
        s.observe(x, {})
    return eng._sequence._s_trans(s.env(tool, {}))[0]


@PROFILES
@pytest.mark.parametrize("n", [5, 20, 60, 200])
@pytest.mark.parametrize("work", [(B,), (B, C), (B, C, B, D), (B, C, D, B, B, C, C, D, D)])
def test_the_last_step_of_every_session_is_usual_however_long_the_work_was(
    profile: ProfileName, n: int, work: tuple[str, ...]
) -> None:
    """After sixty calls of the same kinds one that comes once a session was unusual every time."""
    rounds, end = work * (n // len(work) + 1), "x.end"
    eng = taught(profile_config(profile), *[(A, *rounds, end)] * 40)
    assert unusual(eng, A, *rounds, tool=end) < 0.5
    if n >= 60:
        eng = taught(EngineConfig(), *[(A, *rounds, end)] * 40)
        assert unusual(eng, A, *rounds, tool=end) > 0.6


def test_each_step_of_a_round_counts_once_a_session() -> None:
    """How often a tool is used at all counts every call."""
    for cfg, n in ((ON, 1), (EngineConfig(), 10)):
        rec = counted(cfg, (A, B, C) * 10, (A, B, C) * 10)
        assert rec.c2 == {
            "<s>|<s>": {A: 2},
            f"<s>|{A}": {B: 2},
            f"{A}|{B}": {C: 2 * n},
            f"{B}|{C}": {A: 2 * max(1, n - 1)},
            f"{C}|{A}": {B: 2 * max(1, n - 1)},
        }
        assert rec.c0 == {A: 20, B: 20, C: 20}


def test_of_a_run_the_first_three_count() -> None:
    """One after nothing, one after one, one after two; from the fourth on it is the third again."""
    rec = counted(ON, (A,) * 10)
    assert rec.c2 == {"<s>|<s>": {A: 1}, f"<s>|{A}": {A: 1}, f"{A}|{A}": {A: 1}}
    assert rec.c1 == {"<s>": {A: 1}, A: {A: 2}} and rec.c0 == {A: 10}


def test_another_way_to_the_same_step_counts() -> None:
    rec = counted(ON, (A, B, C, D, B, C))
    assert rec.c1[B] == {C: 2} and rec.c2[f"{A}|{B}"] == rec.c2[f"{D}|{B}"] == {C: 1}


@pytest.mark.parametrize("others", [RECENT_MAX - 3, RECENT_MAX - 2])
def test_a_session_remembers_its_last_thirty_two_calls(others: int) -> None:
    rec = counted(ON, (A, B, C, *(f"x.{i}" for i in range(others - 2)), A, B, C))
    assert rec.c2[f"{A}|{B}"][C] == (1 if others < RECENT_MAX - 2 else 2)


@pytest.mark.parametrize("o", [Outcome.BLOCKED, Outcome.DENIED])
@pytest.mark.parametrize("restart", [False, True])
def test_a_refused_call_is_no_step(o: Outcome, restart: bool, tmp_path: Path) -> None:
    """Neither one that a later round could repeat nor one that makes a round another one."""
    cfg, s = profile_config("hold-fixed"), Session()
    eng = Engine(cfg)
    for tools in ((A, B, None, C), (A, None, B, C), (A, B, C)):
        for tool in tools:
            outcome = o if tool is None else Outcome.APPROVED
            step(eng, s, tool or D, {}, None if tool is None else ResponseMeta(), outcome)
            if restart:
                s.tr.dump(tmp_path / "t")
                s.tr = SessionTracker.load(tmp_path / "t")
    rec = record(eng)
    assert rec.c2[f"{A}|{B}"] == rec.c2[f"{B}|{C}"].fromkeys([C], 1)
    assert rec.c2[f"{B}|{C}"] == {A: 1} and D not in rec.tools


@pytest.mark.parametrize("o", [Outcome.BLOCKED, Outcome.DENIED])
def test_where_a_refused_call_is_a_step_a_round_with_one_counts_once_too(o: Outcome) -> None:
    """Without ``forget_refused`` the next call comes after the refused one, every time."""
    eng, s = Engine(ON), Session()
    for tool in (A, B, C, D) * 5:
        step(eng, s, tool, {}, ResponseMeta(), o if tool == C else Outcome.APPROVED)
    assert record(eng).c2 == {
        "<s>|<s>": {A: 1},
        f"<s>|{A}": {B: 1},
        f"{B}|{C}": {D: 1},
        f"{C}|{D}": {A: 1},
        f"{D}|{A}": {B: 1},
    }


def test_a_step_that_failed_was_taken() -> None:
    """A round done again because something in it failed says nothing new either."""
    eng = Engine(ON)
    for _ in range(2):
        s = Session()
        for tool in (A, B, C) * 10:
            step(eng, s, tool, {}, ResponseMeta(error=tool == B), Outcome.APPROVED)
    assert record(eng).c2 == counted(ON, *[(A, B, C) * 10] * 2).c2


def test_what_a_session_wrote_down_before_counts_as_run(tmp_path: Path) -> None:
    """An older dump says of no call that it was refused."""
    s, path = Session(), tmp_path / "t"
    s.tr.observe(s.env(A, {}), Outcome.DENIED)
    s.observe(B, {})
    s.tr.dump(path)
    rec = orjson.loads(path.read_bytes())
    assert [len(x) for x in rec["recent"]] == [8, 7]
    assert [r.ran for r in SessionTracker.load(path).recent(s.sid)] == [False, True]
    rec["recent"] = [x[:7] for x in rec["recent"]]
    path.write_bytes(orjson.dumps(rec))
    assert [r.ran for r in SessionTracker.load(path).recent(s.sid)] == [True, True]


def test_an_order_that_never_was_stays_unusual() -> None:
    """Rounds of three tools, then the last step: after a round comes the next one or that."""
    eng = taught(profile_config("hold-fixed"), *[(A, *(B, C, D) * 20, "x.end")] * 40)
    assert unusual(eng, A, B, C, D, B, C, D, tool=B) < 0.3
    assert unusual(eng, A, B, C, D, B, C, tool=B) > 0.8


def test_what_never_came_after_a_run_stands_out_less_than_before() -> None:
    """The price: once two things are as usual after a run, going on and the last step, a third one
    is no longer stopped for its place alone. Other checks have to know it."""
    sessions = [("x.other", A, *(B,) * 60, "x.end")] * 40
    eng, usual = (taught(cfg, *sessions) for cfg in (profile_config("hold-fixed"), EngineConfig()))
    assert 0.5 < unusual(eng, A, *(B,) * 60, tool="x.other") < 0.6
    assert unusual(usual, A, *(B,) * 60, tool="x.other") > 0.9
