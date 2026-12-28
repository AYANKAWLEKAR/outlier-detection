"""``ask_while_learning``: while a tool is new to an agent, a person is asked from a lower line on
(``docs/decisions/020-opt-in-profiles.md``). Scores grow with what is known, so under one fixed
threshold an agent's first payments were watched least."""

from __future__ import annotations

import math

import pytest

from agentfw.core.config import EngineConfig
from agentfw.core.engine import Engine
from agentfw.core.envelope import (
    Decision,
    DetectorResult,
    Outcome,
    ResponseMeta,
    TrajectoryInfo,
)
from agentfw.core.hints import ToolHint
from agentfw.core.render import render_reason
from agentfw.core.trajectory.decide import decide
from tests.core.test_first_time import FIND, HINTS, PAY, STRANGER, known, payment, send
from tests.core.test_sequence_read import AGENT, Session
from tests.core.test_strict_rules import contents

OFF = EngineConfig(learn_flagged="hold", cal_fixed=0.95, hold_from_start=True)
ON = OFF.replace(ask_while_learning=True)
ALLOW, ASK, BLOCK = Decision.ALLOW, Decision.REQUIRE_APPROVAL, Decision.BLOCK


def info(theta: float = 0.95) -> TrajectoryInfo:
    return TrajectoryInfo("history_only", None, False, theta)


def test_off_by_default_and_refused_without_a_hold_from_the_first_call() -> None:
    assert EngineConfig().ask_while_learning is False
    Engine(ON)
    with pytest.raises(ValueError, match="ask_while_learning"):
        Engine(ON.replace(hold_from_start=False))


@pytest.mark.parametrize(
    ("fused", "new", "decision", "learning"),
    [
        (0.49, True, ALLOW, None),
        (0.5, True, ASK, True),
        (0.84, True, ASK, True),
        (0.85, True, ASK, None),  # asked anyway
        (0.96, True, BLOCK, None),
        (0.84, False, ALLOW, None),
        (math.nan, True, ALLOW, None),
    ],
)
def test_the_stage(fused: float, new: bool, decision: Decision, learning: bool | None) -> None:
    got, traj = decide(fused, info(), ON, new_tool=new)
    assert (got, traj.asked_while_learning) == (decision, learning)


def test_a_broken_rule_blocks_only_what_was_asked_anyway() -> None:
    cfg = ON.replace(rule_block=True)
    assert [decide(f, info(), cfg, rule="read", new_tool=True)[0] for f in (0.6, 0.9)] == [
        ASK,
        BLOCK,
    ]


def to_a_stranger(cfg: EngineConfig, n: int) -> DetectorResult:
    """A payment to a new account after ``n`` ordinary ones."""
    return send(known(cfg, n), payment(to=STRANGER))


@pytest.mark.parametrize(
    ("n", "off", "on"),
    [(39, ALLOW, ALLOW), (40, ALLOW, ASK), (52, ALLOW, ASK), (53, ASK, ASK), (60, BLOCK, BLOCK)],
)
def test_the_first_payments_to_a_stranger(n: int, off: Decision, on: Decision) -> None:
    """The field's type settles at 10 calls; from there a new value is worth ``n / 50``, less a
    third below 30. That is 0.6 at the 40th call and 0.86 at the 53rd. A tool is new until its
    60th, so that no call falls in between."""
    was, res = to_a_stranger(OFF, n), to_a_stranger(ON, n)
    assert (was.decision, res.decision) == (off, on)
    assert (was.fused_score, was.threshold) == (res.fused_score, res.threshold)
    assert res.trajectory is not None
    assert res.trajectory.asked_while_learning is (True if (off, on) == (ALLOW, ASK) else None)


def test_a_declared_read_is_not_asked_earlier() -> None:
    eng = known(ON, 40)
    e = Session().env(FIND, {"query": "every bill there ever was"})
    assert 0.5 <= eng.score(e).fused_score < 0.85 and eng.score(e).decision is ALLOW
    nobody_said: dict[str, ToolHint] = {}
    eng.hints = eng._sequence._hints = nobody_said  # the same tool, of a kind nobody declared
    assert eng.score(e).decision is ASK


def test_what_runs_is_learned_as_without_it() -> None:
    """It moves the line of a question and nothing else: no pattern has to recur."""
    off, on = Engine(OFF, hints=HINTS), Engine(ON, hints=HINTS)
    for i in range(45):
        s = Session()
        s.observe(FIND, {"query": "open bills"})
        e = s.env(PAY, payment(to=STRANGER) if i == 40 else payment(i), ResponseMeta())
        was, res = off.score(e).decision, on.score(e).decision
        assert (was, res) == (ALLOW, ASK if i == 40 else ALLOW)
        for eng in (off, on):
            eng.update(e, Outcome.ALLOWED)
    assert contents(off) == contents(on) and off.hold_stats() == on.hold_stats()
    assert send(on, payment(to=STRANGER)).decision is ALLOW


def test_a_person_can_accept_the_order_that_was_asked_about() -> None:
    eng = known(ON, 20)
    e = Session().env(PAY, payment(3))  # paid without a look-up
    res = eng.score(e)
    assert res.decision is ASK and 0.5 <= res.fused_score < 0.85
    assert [c.tool_id for c in eng.accept_order(e)] == [PAY]
    assert eng.score(e).decision is ALLOW


def test_without_the_order_detector_nobody_counts_a_tool_s_calls() -> None:
    eng = Engine(ON, enabled=frozenset({"novelty"}), hints=HINTS)
    for i in range(40):
        send(eng, payment(i), Outcome.APPROVED)
    assert eng._sequence.n_tool(AGENT, PAY) == 0
    res = send(eng, payment(to=STRANGER))
    assert 0.5 <= res.fused_score < 0.85 and res.decision is ALLOW


def test_what_the_person_reads() -> None:
    res = to_a_stranger(ON, 40)
    assert res.trajectory is not None
    line = render_reason(res.reasons[0], res.trajectory, decision=res.decision)
    assert line.startswith("held for approval (") and "tool still new to this agent" in line
    assert "learning" not in repr(res.trajectory)  # only ``score`` sets it: the text stays short
