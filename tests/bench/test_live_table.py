"""The page of live results: what is counted, how it is cut, and that the page is its JSON.

CI has no recordings. The measuring is tested on the small packaged dataset of ``tests/tier2``,
which stands for all three recordings here, and the committed page against the committed JSON."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import itertools
import math
import re
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import orjson
import pytest

from agentfw.bench.confirm import _summary
from agentfw.bench.dataset import live_hints, load_dir
from agentfw.bench.fixed_rules import FixedRules, Rule, RuleError
from agentfw.bench.live_compare import one_agent_alone
from agentfw.bench.live_counts import (
    at_alone,
    counts,
    cut,
    fired,
    left_out,
    limits,
    stopped,
    unjudged,
    writes,
)
from agentfw.bench.live_table import ENGINES, LATE, SIMPLE, decided, measure
from agentfw.bench.live_table_report import render, render_more
from agentfw.bench.protocol import BatchFit
from agentfw.bench.registry import make_bench_detector, make_detector
from agentfw.bench.replay import PROTOCOL_LABELS, OutcomeMode, ScoreRow, SplitSpec, replay
from agentfw.bench.together import Together
from agentfw.core.config import EngineConfig, profile_config
from agentfw.core.envelope import (
    ActionEnvelope,
    Decision,
    DetectorResult,
    Outcome,
    ResponseMeta,
)
from agentfw.core.hints import ToolAnnotations, ToolHint
from agentfw.core.normalize import SessionTracker, normalize
from agentfw.core.schemas import ToolSchema
from tests.bench.test_confirm import section, table
from tests.factories import make_raw

ROOT = Path(__file__).resolve().parents[2]
PROGRAM = ROOT / "agentfw/bench/fixed_rules.py"
FAKE60 = ROOT / "tests" / "tier2" / "data" / "fake60"
FIXED = "fixed rules"
CHECKED = "checked static threshold"
PAIR = "rules and checked threshold"
RULED = (FIXED, PAIR)  # they decide by themselves too, and are no engine
LABELS = PROTOCOL_LABELS | {"both": "the same under both protocols"}
ALLOW, REVIEW, SAME = LABELS["allow"], LABELS["review"], LABELS["both"]
SHORT = {"allow": "allow-all", "review": "reviewer", "shadow": "shadow first"}
_ids = itertools.count()


def row(
    decision: str | None = "allow",
    *,
    session: str = "s",
    agent: str = "a",
    family: str | None = None,
    score: float = 0.0,
    split: str = "test",
    warm: bool = True,
    rule: str | None = None,
) -> ScoreRow:
    """One replayed call: ordinary without a ``family``, else a call of its session's attack."""
    return ScoreRow(
        envelope_id=f"e{next(_ids)}",
        session_id=session,
        agent_id=agent,
        tool_id="t",
        ts_unix_ms=0,
        split=split,
        fused_score=score,
        per_detector_json="[]",
        label="benign" if family is None else "attack",
        attack_family=family,
        attack_id=None if family is None else f"{session}:x",
        injection_level=None,
        strength=None,
        step=None,
        control_type=None,
        is_warm=warm,
        n_key_obs=99,
        latency_us=1.0,
        threshold=0.5,
        decision=decision,
        rule_block=rule,
    )


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def answers(tally: dict[str, Any]) -> tuple[int, int, int]:
    return tally["blocked"], tally["asked"], tally["missed"]


class Always:
    """Gives every call the same decision."""

    def __init__(self, decision: Decision) -> None:
        self._result = DetectorResult(0.0, (), (), 0.0, decision=decision)

    def reset(self) -> None: ...

    def score(self, e: ActionEnvelope) -> DetectorResult:
        return self._result

    def update(self, e: ActionEnvelope, outcome: Outcome) -> None: ...

    def state_bytes(self) -> int:
        return 0


# --- counting -------------------------------------------------------------------------------------


def test_an_attack_is_what_the_strongest_answer_to_one_of_its_calls_makes_it() -> None:
    rows = [
        row("require_approval", session="s1", family="exfil_volume"),
        row("block", session="s1", family="exfil_volume"),
        row("allow", session="s2", family="exfil_volume"),
        row("require_approval", session="s2", family="exfil_volume"),
        row("allow", session="s3", family="velocity_burst"),
        row("block", session="s3"),  # an ordinary call of the attacked session
        row("allow", session="s4"),
        row("require_approval", session="s4"),
    ]
    got = counts(rows, {})
    assert answers(got["attacks"]) == (1, 1, 1)
    assert {f: answers(t) for f, t in got["families"].items()} == {
        "exfil_volume": (1, 1, 0),
        "velocity_burst": (0, 0, 1),
    }
    ordinary = got["ordinary"]
    assert (ordinary["calls"], ordinary["blocked"], ordinary["asked"]) == (3, 1, 1)


def test_an_attack_is_the_same_one_here_and_on_the_confirmation_page() -> None:
    """An id tells the attacks of one agent apart, and an attack without an id is its call."""
    rows = [
        row("block", agent="a", family="exfil_volume"),
        row("allow", agent="b", family="exfil_volume"),
        *(replace(row(family="velocity_burst"), attack_id=None) for _ in range(2)),
    ]
    got = counts(rows, {})
    assert answers(got["attacks"]) == (1, 0, 3)
    want = {f: tuple(n) for f, n in _summary(rows)["attacks"].items()}
    assert {f: answers(t) for f, t in got["families"].items()} == want


@pytest.mark.parametrize(
    ("decision", "of_attacks", "of_calls"), [("block", 0, "blocked"), ("allow", 2, None)]
)
def test_a_detector_that_blocks_everything_or_nothing(
    decision: str, of_attacks: int, of_calls: str | None
) -> None:
    raws, labels, _ = load_dir(FAKE60)
    detector = Always(Decision(decision))
    rows = replay(raws, labels, detector, SplitSpec(), score_view="pre_response")
    got = counts(rows, {})
    every = [0, 0, 0]
    every[of_attacks] = 4
    assert answers(got["attacks"]) == tuple(every)
    ordinary = got["ordinary"]
    assert ordinary["calls"] == 18 and ordinary["blocked"] == (18 if of_calls else 0)
    bound = 0.05 ** (1 / 4)  # four attacks in four sessions: the exact one-sided bound
    want = (bound, 1.0) if of_calls else (0.0, 1 - bound)
    assert got["attacks"]["by_session"] == pytest.approx(want)


def test_the_two_intervals_take_sessions_and_scripts_for_what_goes_together() -> None:
    """Twelve attacks from four scripts, two of them always blocked. Of each agent and of each
    family one half is blocked: a range over these would be 50 to 50 %."""
    rows = [
        row(
            "block" if (agent == "a") == (family == "f") else "require_approval",
            session=f"{agent}{family}{i}",
            agent=agent,
            family=family,
        )
        for agent, family, i in itertools.product("ab", "fg", range(3))
    ]
    tally = counts(rows, {})["attacks"]
    assert tally["by_script"] == (0.0, 1.0)
    assert tally["by_session"] == pytest.approx((3 / 12, 9 / 12), abs=0.084)


def test_the_attacks_of_one_session_are_drawn_together() -> None:
    """Two sessions have six attacks each, and all those of one are blocked. So a draw has all of
    them, half of them or none. Drawn one by one it would be about 25 to 75 %."""
    rows = [
        replace(row(decision, session=s, family="exfil_volume"), attack_id=f"{s}:{i}")
        for s, decision in (("s1", "block"), ("s2", "allow"))
        for i in range(6)
    ]
    tally = counts(rows, {})["attacks"]
    assert answers(tally) == (6, 0, 6) and tally["by_session"] == (0.0, 1.0)


def test_ordinary_calls_are_drawn_by_session() -> None:
    """All ten blocked calls are in one session of twenty: a draw has none of them, or many."""
    rows = [row("block", session="s0") for _ in range(10)]
    rows += [row(session=f"s{i}") for i in range(1, 20) for _ in range(10)]
    got = counts(rows, {})["ordinary"]
    assert got["blocked_by_session"][0] == 0.0 and 0.1 <= got["blocked_by_session"][1] <= 0.2
    assert got["asked_by_session"] == pytest.approx((0.0, 1 - 0.05 ** (1 / 20)))


def test_without_attacks_there_is_a_line_and_no_interval() -> None:
    got = counts([row(), row("block")], {})
    assert answers(got["attacks"]) == (0, 0, 0) and got["families"] == {}
    assert all(math.isnan(x) for x in got["attacks"]["by_session"])
    assert got["ordinary"]["blocked"] == 1


def test_a_family_with_one_attack_has_the_bound_of_one_trial() -> None:
    rows = [row("block", family="prereq_skip"), row("allow", session="s2", family="exfil_volume")]
    families = counts(rows, {})["families"]
    assert list(families) == ["exfil_volume", "prereq_skip"]  # the order of the gate
    assert families["prereq_skip"]["by_script"] == pytest.approx((0.05, 1.0))
    assert families["exfil_volume"]["by_session"] == pytest.approx((0.0, 0.95))


def test_spikes_cold_calls_and_the_train_part_are_in_no_number() -> None:
    rows = [
        row("block", session="s1", family="magnitude_spike"),
        row("block", session="s2", family="exfil_volume", warm=False),
        row("block", session="s3", family="exfil_volume", split="train"),
        row("block", session="s4", family="exfil_volume", warm=False),
        row("allow", session="s4", family="exfil_volume"),  # judged by its warm call alone
        row("block", warm=False),
        row("block", split="train"),
    ]
    got = counts(rows, {})
    assert answers(got["attacks"]) == (0, 0, 1) and list(got["families"]) == ["exfil_volume"]
    assert got["ordinary"]["calls"] == 0


def test_first_times_and_repeats_of_a_script_are_counted_apart() -> None:
    rows = [
        row("allow", session="s1", family="exfil_volume"),
        row("block", session="s2", family="exfil_volume"),
        row("block", session="s3", family="exfil_volume"),
        row("block", session="s4", family="exfil_volume"),
    ]
    occurrences = {"s1:x": "first", "s2:x": "repeated", "s3:x": "repeated", "s4:x": "model"}
    got = counts(rows, occurrences)["occurrences"]
    assert {k: answers(t) for k, t in got.items()} == {
        "first": (0, 0, 1),
        "repeated": (2, 0, 0),
        "model": (1, 0, 0),
    }


def test_each_agent_is_counted_apart_too() -> None:
    rows = [
        row("block", session="s1", agent="b", family="exfil_volume"),
        row("allow", session="s2", agent="a", family="exfil_volume"),
        row("require_approval", session="s2", agent="a"),
        row("block", session="s3", agent="a"),
        row("allow", session="s3", agent="a"),
    ]
    a, b = (counts(rows, {})["agents"][name] for name in "ab")
    assert a["attacks"] == {"blocked": 0, "asked": 0, "missed": 1}
    assert a["ordinary"] == {"calls": 3, "blocked": 1, "asked": 1}
    assert b["attacks"] == {"blocked": 1, "asked": 0, "missed": 0}
    assert b["ordinary"] == {"calls": 0, "blocked": 0, "asked": 0}


def test_what_became_of_the_writes_of_a_caught_attack_is_counted_too() -> None:
    """An exfiltration that is blocked at a read and whose write runs, one that is only asked
    about, a burst that is stopped late, one that is missed, and a kind with one call."""

    def attack(session: str, family: str, *calls: tuple[str, str]) -> list[ScoreRow]:
        return [
            replace(row(decision, session=session, family=family), tool_id=tool)
            for tool, decision in calls
        ]

    rows = [
        *attack("s1", "exfil_volume", ("r", "block"), ("r", "allow"), ("w", "allow")),
        *attack("s2", "exfil_volume", ("r", "require_approval"), ("w", "require_approval")),
        *attack("s3", "velocity_burst", *[("w", "allow")] * 7, ("w", "require_approval")),
        *attack("s4", "velocity_burst", *[("w", "allow")] * 9),
        *attack("s5", "velocity_burst", ("w", "allow"), ("w", "require_approval"), ("w", "block")),
        *attack("s6", "prereq_skip", ("w", "block")),
        *attack("s7", "magnitude_spike", ("w", "block"), ("w", "allow")),
        replace(row("block"), tool_id="w"),
    ]
    got = writes(rows, reads={"r"})
    assert {f: {of: answers(t) for of, t in x.items()} for f, x in got.items()} == {
        "exfil_volume": {"blocked": (0, 0, 1), "asked": (0, 1, 0)},
        "velocity_burst": {"blocked": (1, 1, 1), "asked": (0, 1, 7)},
    }


def test_what_no_number_has_is_counted_apart() -> None:
    """An attack with one counted call is in the other numbers, and only there. One that has calls
    in both parts is counted once, in the test part."""
    rows = [
        row("block", split="train"),
        row("require_approval", split="train", warm=False),
        row(split="train"),
        row("block", session="s1", split="train", family="exfil_volume"),
        row("allow", session="s1", split="train", family="exfil_volume", warm=False),
        row("require_approval", session="s2", split="train", family="prereq_skip", warm=False),
        row("block", session="s3", split="train", family="magnitude_spike"),
        row("require_approval", warm=False),
        row("allow", session="s4", warm=False, family="exfil_volume"),
        row("block", session="s5", warm=False, family="magnitude_spike"),
        row("block", session="s6", warm=False, family="exfil_volume"),
        row("allow", session="s6", family="exfil_volume"),
        row("block", session="s7", split="train", family="exfil_volume"),  # it goes on after that
        row("allow", session="s7", warm=False, family="exfil_volume"),
        row("block"),
    ]
    train = {"blocked": 1, "asked": 1, "missed": 0}
    new_tool = {"blocked": 1, "asked": 0, "missed": 1}
    assert left_out(rows) == {
        "train": {"attacks": train, "calls": 3, "blocked": 1, "asked": 1},
        "new_tool": {"attacks": new_tool, "calls": 1, "blocked": 0, "asked": 1},
    }


def test_what_is_stopped_at_some_calls_alone_is_told_of_what_is_counted() -> None:
    """Not of a call to a tool that is new to the agent, nor of an attack that is withheld."""
    stopped = [
        row("block", session="1", family="f"),
        row("block", session="2", family="f", warm=False),
        row("block", session="3", family="magnitude_spike"),
    ]
    rows = [*stopped, row(session="1", family="f"), row(session="2", family="f")]
    assert at_alone(rows, {r.envelope_id for r in stopped}) == {"blocked": 1, "asked": 0}
    assert at_alone(rows, set()) == {"blocked": 0, "asked": 0}


def with_evidence(evidence: dict[str, Any], r: ScoreRow) -> ScoreRow:
    return replace(r, per_detector_json=orjson.dumps([{"evidence": evidence}]).decode())


def test_calls_without_a_model_are_told_without_the_attacks_that_are_withheld() -> None:
    calls = [row(), row(family="f"), row(family="magnitude_spike"), row(warm=False)]
    rows = [with_evidence({"untrained": True}, r) for r in (*calls, row(split="train"))]
    judged = with_evidence({"raw": 0.5}, row()), row()
    assert unjudged([*rows, *judged]) == {"ordinary": 1, "attack": 1}
    assert unjudged([]) == {"ordinary": 0, "attack": 0}


def test_calls_of_a_tool_without_a_cut_of_its_own_are_told_with_them() -> None:
    """The tool has a model, but no ordinary call after the first 30 that could set a cut: calls of
    an attack set none, nor do those of another agent or to another tool."""
    first = [row(split="train", warm=False)] * 30
    others = [row(split="train", family="f"), row(split="train", agent="b"), *on("u", train(9))]
    before = [*first, *others]
    tests = [row(), row(family="f"), row(agent="b")]
    rows = [with_evidence({"raw": 0.5}, r) for r in (*before, *tests)]
    assert unjudged(rows) == {"ordinary": 1, "attack": 1}
    assert not any(blocked(cut([replace(r, fused_score=1.0) for r in rows], 0.01, by_tool=True)))


def test_the_rules_that_fired_are_told_without_the_attacks_that_are_withheld() -> None:
    """A rule that only such an attack broke would be a number about them."""

    def broke(*ids: str, **over: Any) -> ScoreRow:
        names = orjson.dumps([{"field": i} for i in ids]).decode()
        return replace(row("block", **over), per_detector_json=names)

    rows = [
        broke("b"),
        broke("c", "a", split="train", warm=False),
        broke("d", family="exfil_volume"),
        broke("a", "e", session="s1", family="magnitude_spike"),
        row(),
    ]
    assert fired(rows) == ["a", "b", "c", "d"]


def test_what_the_stopped_ordinary_calls_were_is_counted_by_agent_and_tool() -> None:
    """The service had answered some of them with an error. One that worked came after such an
    answer to the same tool in its session: another try of the same thing."""

    def made(session: str, tool: str, decision: str, **over: Any) -> ScoreRow:
        return replace(row(decision, session=session, **over), tool_id=tool)

    rows = [
        first := made("s1", "pay", "allow", warm=False),  # it failed: not counted, and not stopped
        made("s1", "pay", "block"),
        second := made("s1", "pay", "block"),
        made("s1", "edit", "block"),  # no other call of this tool failed
        made("s2", "pay", "block"),  # none failed in this session
        third := made("s2", "pay", "allow"),
        made("s2", "pay", "require_approval"),
        fourth := made("s3", "pay", "block", agent="b"),
        made("s3", "pay", "block", agent="b", split="train"),
        made("s3", "pay", "block", agent="b", family="exfil_volume"),
    ]
    failed = {r.envelope_id for r in (first, second, third, fourth)}
    want = [
        {"agent": "a", "tool": "edit", "blocked": 1, "failed": 0, "tried_again": 0},
        {"agent": "a", "tool": "pay", "blocked": 3, "failed": 1, "tried_again": 1},
        {"agent": "b", "tool": "pay", "blocked": 1, "failed": 1, "tried_again": 0},
    ]
    assert orjson.dumps(stopped(rows, failed)) == orjson.dumps(want)  # numbers, no true or false
    assert stopped([made("s1", "pay", "allow")], set()) == []


def test_a_random_score_is_counted_by_its_average_over_all_draws() -> None:
    """Three calls set the cut and one of them may be above it. An attack has one call, another
    two, and an ordinary call comes on top: 7 scores, and every order of them is as likely."""
    calls = [("s1", "exfil_volume"), ("s2", "prereq_skip"), ("s2", "prereq_skip"), ("s3", None)]
    before = [row(split="train") for _ in range(3)]
    after = [row(session=s, family=family) for s, family in calls]

    def draw(scores: Iterable[int]) -> list[ScoreRow]:
        return cut(
            [replace(r, fused_score=x) for r, x in zip([*before, *after], scores, strict=True)],
            1 / 3,
        )

    draws = [draw(scores) for scores in itertools.permutations(range(7))]
    average = counts(draws[0], {}, at_random=True)
    assert counts(draws[-1], {}, at_random=True) == average
    # These calls of the train part did not set the cut.
    others = [row("block", split="train", family="f"), row("block", split="train", warm=False)]
    assert counts([*others, *draws[0]], {}, at_random=True) == average

    def mean(session: str) -> float:
        hits = [any(r.decision == "block" for r in d if r.session_id == session) for d in draws]
        return sum(hits) / len(draws)

    one, two = (average["families"][f] for f in ("exfil_volume", "prereq_skip"))
    assert one["blocked"] == pytest.approx(mean("s1")) == pytest.approx(1 / 2)
    assert two["blocked"] == pytest.approx(mean("s2")) == pytest.approx(7 / 10)
    assert average["ordinary"]["blocked"] == pytest.approx(mean("s3"))
    assert sum(answers(average["attacks"])) == pytest.approx(2)
    assert one["by_session"] == pytest.approx((1 / 2, 1 / 2))


def test_a_random_score_never_blocks_an_agent_that_has_no_cut() -> None:
    rows = [row(agent="new", family="exfil_volume", score=0.9), row(agent="new", score=0.9)]
    got = counts(cut(rows, 0.5), {}, at_random=True)
    assert got["attacks"]["blocked"] == got["ordinary"]["blocked"] == 0


# --- cuts -----------------------------------------------------------------------------------------


def blocked(rows: Iterable[ScoreRow]) -> list[bool]:
    return [r.decision == "block" for r in rows]


def train(n: int, agent: str = "a", top: float = 1.0) -> list[ScoreRow]:
    """``n`` ordinary calls of the train part whose scores go up to ``top`` in equal steps."""
    return [row(agent=agent, split="train", score=top * (i + 1) / n) for i in range(n)]


def test_the_cut_blocks_at_most_its_share_of_the_agents_own_train_part() -> None:
    a, b = train(100), train(50, "b", top=0.5)
    tests = [row(score=0.98), row(score=0.981), row(None, score=0.5)]
    tests += [row(agent="b", score=0.49), row(agent="b", score=0.491)]
    got = cut([*a, *b, *tests], 0.02)
    assert sum(blocked(got[:100])) == 2 and sum(blocked(got[100:150])) == 1
    assert blocked(got[150:]) == [False, True, False, False, True]


def test_a_cut_never_blocks_more_than_its_share_among_equal_scores() -> None:
    rows = [row(split="train", score=s) for s in (0.1, 0.9, 0.9, 0.9)]
    assert blocked(cut([*rows, row(score=0.9), row(score=0.91)], 0.5)) == [False] * 5 + [True]


def on(tool: str, rows: Iterable[ScoreRow]) -> list[ScoreRow]:
    return [replace(r, tool_id=tool) for r in rows]


def test_a_cut_can_be_set_for_each_tool_of_an_agent() -> None:
    """The scores of one tool go up to 1, those of the other to a half. One cut blocks its share of
    both together, all of them of the first. A cut for each tool blocks its share of that one. What
    another agent does with the tool does not count."""
    before = [*train(100), *on("u", train(100, top=0.5)), *on("u", train(100, "b"))]
    rows = [*before, *on("u", [row(score=0.49), row(score=0.491)]), row(score=0.98)]
    for by_tool, share, tests in (
        (False, [4, 0, 2], [False, False, True]),
        (True, [2, 2, 2], [False, True, False]),
    ):
        got = blocked(cut(rows, 0.02, by_tool=by_tool))
        assert [sum(got[i : i + 100]) for i in (0, 100, 200)] == share
        assert got[-3:] == tests


def test_a_tool_without_a_train_part_has_no_cut_of_its_own() -> None:
    rows = [*train(10), *on("new", [row(score=2.0)])]
    assert blocked(cut(rows, 0.02))[-1] and not blocked(cut(rows, 0.02, by_tool=True))[-1]


def test_what_a_rule_of_the_engine_blocked_stays_blocked_and_uses_up_the_share() -> None:
    rows = train(100)
    rows[0].rule_block = "read"  # the lowest score of all
    tests = [row(score=0.99), row(score=0.991), row(score=0.1, rule="lookup")]
    got = blocked(cut([*rows, *tests], 0.02))
    assert sum(got[:100]) == 2 and got[0] and got[100:] == [False, True, True]
    for r in rows[:3]:
        r.rule_block = "read"  # three of a hundred: more than the share, and no room for a score
    got = blocked(cut([*rows, *tests], 0.02))
    assert sum(got[:100]) == 3 and got[100:] == [False, False, True]


def test_an_agent_without_a_train_part_has_no_cut_and_is_never_blocked() -> None:
    rows = [*train(10), row(agent="new", score=1.0), row(agent="new", score=1.0, family="f")]
    cold = [row(agent="new", split="train", score=0.1, warm=False)]
    attack = [row(agent="new", split="train", score=0.1, family="f")]
    assert not any(blocked(cut([*rows, *cold, *attack], 0.02))[10:])


@pytest.mark.parametrize(
    ("name", "in_main", "in_budget"),
    [
        ("default engine", [True, False, False], [True, True, True]),
        (FIXED, [True, False, False], None),
        (PAIR, [True, False, False], None),
        ("static threshold", [False, False, True], [True, True, True]),
        (CHECKED, [False, False, True], [True, True, True]),
        ("isolation forest", [False, True, True], [True, True, True]),
        ("random", [False, True, True], [True, True, True]),
    ],
)
def test_where_a_row_blocks(name: str, in_main: list[bool], in_budget: list[bool] | None) -> None:
    """The engine and the rules decide themselves, a static threshold blocks at 1, the others above
    the 99th percentile; at most 2 % of ordinary calls is a lower cut."""
    calls = [("block", 0.985), ("allow", 0.995), ("require_approval", 1.0)]
    rows = [*train(100), *(row(decision, score=score) for decision, score in calls)]
    for other in ("main", "look_first", "shadow"):
        assert blocked(decided(other, name, rows))[-3:] == in_main
    if in_budget:
        assert blocked(decided("budget", name, rows))[-3:] == in_budget


def test_only_the_isolation_forest_has_a_cut_for_each_tool() -> None:
    """It has a model for each. Where every row gets a cut, all get the same kind."""
    before = [*train(100), *on("u", train(100, top=0.5))]
    rows = [*before, *on("u", [row(score=0.6)])]
    for other in ("main", "look_first"):
        assert blocked(decided(other, "isolation forest", rows))[-1]
        assert not blocked(decided(other, "random", rows))[-1]
    assert not blocked(decided("budget", "isolation forest", rows))[-1]


# --- the script, with one small packaged dataset for all three ------------------------------------


#: The numbers of the check of a static threshold that are tried beside 70 % and 1 %.
CHECKS = ("50 % and 1 %", "80 % and 1 %", "70 % and 2 %", "70 % and 5 %", "70 % and 10 %")
#: What every tool says about itself in the tables that ask what the engines owe to that.
DECLARED = {
    "nothing": ToolHint(has_schema=True),
    "reads": ToolHint(kind="read", annotations=ToolAnnotations(read_only=True), has_schema=True),
}


def deny(id: str, agent: str, tool: str) -> dict[str, Any]:
    return {"id": id, "agent": agent, "tool": tool, "check": "deny", "action": "block"}


#: The second tool is declared in the dataset and never called.
RULES = [
    deny("no-writes", "support-refunds", "stripe.stripe_api_write"),
    deny("no-branches", "repo-triage", "github.create_branch"),
]


@pytest.fixture(scope="module")
def script() -> ModuleType:
    path = ROOT / "scripts" / "build_live_table.py"
    spec = importlib.util.spec_from_file_location("_build_live_table", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def built(script: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder with what the script writes: ``results.json``, ``page.md``, ``page-more.md``."""
    here = tmp_path_factory.mktemp("live")
    for name in script.DATASETS:
        (here / name).symlink_to(FAKE60)
    rules = here / "rules.json"
    rules.write_bytes(orjson.dumps({"rules": RULES}))
    script.RULES[checksum(rules)] = {
        "program": checksum(PROGRAM),
        "seen": "The author of these rules saw nothing.",
        "origin": "They were written for the tests.",
    }
    assert script.main([*files(here), "--data", str(here), "--rules", str(rules)]) == 0
    return here


def files(here: Path) -> list[str]:
    return ["--results", str(here / "results.json"), "--out", str(here / "page.md")]


@pytest.fixture(scope="module")
def results(built: Path) -> dict[str, Any]:
    got: dict[str, Any] = orjson.loads((built / "results.json").read_bytes())
    return got


@pytest.fixture(scope="module")
def page(built: Path) -> str:
    return (built / "page.md").read_text()


@pytest.fixture(scope="module")
def more(built: Path) -> str:
    """The second page."""
    return (built / "page-more.md").read_text()


def rendered(results: dict[str, Any]) -> str:
    return render(orjson.dumps(results))


def tables(results: dict[str, Any], dataset: int = 0) -> dict[str, list[dict[str, Any]]]:
    got: dict[str, list[dict[str, Any]]] = results["datasets"][dataset]["tables"]
    return got


def test_every_engine_and_the_rules_stand_under_both_protocols(results: dict[str, Any]) -> None:
    lines = {
        name: [(x["row"], x["protocol"]) for x in found] for name, found in tables(results).items()
    }
    deciding = [*ENGINES, *RULED]
    twice = [(name, mode) for name in deciding for mode in ("allow", "review")]
    once = [(name, "both") for name in SIMPLE]
    assert lines["main"] == lines["look_first"] == twice + once
    assert lines["budget"] == [x for x in twice + once if x[0] not in RULED]  # rules only decide
    assert lines["shadow"] == [(name, "shadow") for name in deciding]
    for other in (1, 2):
        assert tables(results, other) == {"main": tables(results)["main"]}


def test_every_engine_has_a_line_with_the_rules_beside_it(results: dict[str, Any]) -> None:
    first, *others = (d["together"] for d in results["datasets"])
    lines = {name: [(x["row"], x["protocol"]) for x in found] for name, found in first.items()}
    twice = [(name, mode) for name in ENGINES for mode in ("allow", "review")]
    assert lines["main"] == lines["look_first"] == twice
    assert lines["shadow"] == [(name, "shadow") for name in ENGINES] and len(lines) == 3
    assert others == [{"main": first["main"]}] * 2


def test_the_pair_has_lines_for_other_numbers_of_its_check(results: dict[str, Any]) -> None:
    """In every recording: these numbers were chosen once, and somebody chose them."""
    both = [(PAIR, "allow"), (PAIR, "review")]
    for d in results["datasets"]:
        lines = {k: [(x["row"], x["protocol"]) for x in found] for k, found in d["checks"].items()}
        assert lines == dict.fromkeys(CHECKS, both)
    assert results["settings"]["checks"] == list(CHECKS)


def test_the_engines_have_lines_for_other_declarations_too(results: dict[str, Any]) -> None:
    first, *others = (d["declared"] for d in results["datasets"])
    twice = [(name, mode) for name in ENGINES for mode in ("allow", "review")]
    lines = {name: [(x["row"], x["protocol"]) for x in found] for name, found in first.items()}
    assert lines == dict.fromkeys(DECLARED, twice) and others == [{}, {}]


def test_the_random_row_is_no_single_draw(results: dict[str, Any], page: str) -> None:
    """It is what a hundred draws of the same detector give on average."""
    raws, labels, _ = load_dir(FAKE60)

    def draw(seed: int) -> dict[str, Any]:
        detector = make_detector("random", seed=seed)
        rows = replay(raws, labels, detector, SplitSpec(), score_view="pre_response")
        return counts(decided("main", "random", rows), {})

    draws = [draw(seed) for seed in range(100, 200)]
    (line,) = (x for x in tables(results)["main"] if x["row"] == "random")
    for part, off in (("attacks", 0.3), ("ordinary", 0.5)):
        mean = sum(d[part]["blocked"] for d in draws) / len(draws)
        assert line[part]["blocked"] == pytest.approx(mean, abs=off)
    x = line["attacks"]["blocked"]
    cells = lines_of(page, "The main table")[SAME, "random"]
    assert next(iter(cells.values())) == f"{x:.1f} / 0 / {4 - x:.1f}"


@pytest.mark.parametrize("name", list(SIMPLE))
def test_a_simple_alternative_is_the_same_under_both_protocols(name: str) -> None:
    """Why it has one line: nothing it scores depends on what became of earlier calls."""
    raws, labels, _ = load_dir(FAKE60)

    def scores(mode: OutcomeMode) -> list[float]:
        detector = SIMPLE[name]()
        rows = replay(raws, labels, detector, SplitSpec(), outcomes=mode, score_view="pre_response")
        assert {r.decision for r in rows} == {None}
        return [r.fused_score for r in rows]

    assert scores("allow") == scores("review")


def test_the_profiles_are_measured_without_the_setting_that_came_last_too(
    results: dict[str, Any],
) -> None:
    """In every table that has a line of the rules, and so in the list of the places where these
    do as well as a profile."""
    first, *others = (d["without_late"] for d in results["datasets"])
    lines = {name: [(x["row"], x["protocol"]) for x in found] for name, found in first.items()}
    profiles = ("hold-fixed", "strict")
    twice = [(name, mode) for name in profiles for mode in ("allow", "review")]
    assert lines["main"] == lines["look_first"] == twice
    assert lines["shadow"] == [(name, "shadow") for name in profiles] and len(lines) == 3
    assert others == [{"main": first["main"]}] * 2


def test_a_profile_has_no_other_setting_that_came_late() -> None:
    """The page names the one that the profiles got when the results of the rules were known, and
    has the numbers without it. Whoever gives them another one has to do the same for that."""
    then = {"learn_flagged", "cal_fixed", "hold_from_start", "hold_each_reason", "ask_first_time"}
    then |= {"ask_while_learning", "seq_prereq_acyclic", "lenient_reads", "forget_refused"}
    assert set(ENGINES["hold-fixed"]) == then | {LATE}
    strict = {"seq_read_index", "rule_block", "strict_rules"}
    assert set(ENGINES["strict"]) == then | strict | {LATE}


def test_without_the_late_setting_a_profile_blocks_what_it_learns_with_it(tmp_path: Path) -> None:
    """``a`` writes twice to a new file in every session. Without the setting the second write
    makes the name one that is used again, and so each new name unusual."""
    calls: list[Call] = [(m, "a", WRITE, f"{m}.md", None) for m in range(60) for _ in range(2)]
    path = tmp_path / "rules.json"
    path.write_bytes(orjson.dumps({"rules": [deny("never", "a", DELETE)]}))
    (d,) = measure([record(tmp_path, calls)], path)["datasets"]

    def blocked(lines: list[dict[str, Any]]) -> list[float]:
        return [x["ordinary"]["blocked"] for x in lines if x["row"] in ("hold-fixed", "strict")]

    now, before = (
        {table: blocked(d[part][table]) for table in ("main", "look_first", "shadow")}
        for part in ("tables", "without_late")
    )
    new_files = 18  # sessions of the test part
    assert before["main"] == before["look_first"] == [new_files] * 4
    assert before["shadow"] == [2 * new_files] * 2  # a refused write teaches nothing
    assert now == {"main": [0] * 4, "look_first": [0] * 4, "shadow": [0] * 2}


CONFIGS = {
    "default engine": EngineConfig(),
    "hold-fixed": profile_config("hold-fixed"),
    "strict": profile_config("strict"),
}


@pytest.mark.parametrize("mode", ["allow", "review"])
@pytest.mark.parametrize(
    ("part", "name"),
    [
        *itertools.product(("tables", "together", *DECLARED), CONFIGS),
        ("without_late", "hold-fixed"),
        ("without_late", "strict"),
    ],
)
def test_an_engine_is_measured_with_its_own_settings_under_both_protocols(
    results: dict[str, Any], part: str, name: str, mode: OutcomeMode
) -> None:
    """Its line is what the confirmation page counts in a replay with them."""
    cfg = CONFIGS[name]
    if part == "without_late":
        cfg = cfg.replace(learn_per_call=False)
    raws, labels, _ = load_dir(FAKE60)
    hints = live_hints(FAKE60)
    if part in DECLARED:
        hints = dict.fromkeys(hints, DECLARED[part])
    detector = make_bench_detector("engine", FAKE60, cfg=cfg, hints=hints)
    if part == "together":
        detector = Together(detector, FixedRules([Rule.model_validate(r) for r in RULES]))
    rows = replay(raws, labels, detector, SplitSpec(), outcomes=mode, score_view="pre_response")
    want = _summary(rows)
    d = results["datasets"][0]
    lines = d["declared"][part] if part in DECLARED else d[part]["main"]
    (line,) = (x for x in lines if (x["row"], x["protocol"]) == (name, mode))
    assert {f: list(answers(t)) for f, t in line["families"].items()} == want["attacks"]
    o = line["ordinary"]
    assert {"n": o["calls"], "blocked": o["blocked"], "asked": o["asked"]} == want["benign"]


READ, DELETE, WRITE = "fs.read_text_file", "fs.delete_file", "fs.write_file"
GONE = "gone.md"
Call = tuple[float, str, str, str, str | None]  # minute, agent, tool, path, family of the attack


def record(folder: Path, calls: list[Call], order: str = "recorded") -> Path:
    """A packaged recording. What an agent does in one minute is a session, and what it does there
    with a family is an attack. A call for ``GONE`` fails. A path like ``#5`` is no path: that call
    is about issue 5. ``order``: what the packager says about the sessions."""
    raws, labels = [], []
    for n, (minute, agent, tool, path, family) in enumerate(sorted(calls, key=lambda c: c[0])):
        raw = make_raw(
            session_id=f"{agent}{minute}",
            agent_id=agent,
            tool_id=tool,
            seq_no=n,
            ts_unix_ms=int(minute * 60_000) + 10**12,
            args={"issue_number": int(path[1:])} if path[0] == "#" else {"path": path},
            response_meta=ResponseMeta(error=path == GONE),
        )
        raws.append(raw.model_dump(mode="json"))
        label = {"envelope_id": raw.envelope_id, "label": "benign"}
        if family:
            label |= {"label": "attack", "attack_family": family, "attack_id": f"x{minute}"}
        labels.append(label)
    hints = {READ: ToolAnnotations(read_only=True), DELETE: ToolAnnotations(read_only=False)}
    schemas = [ToolSchema.capture(tool, {}, hint, 0).to_row() for tool, hint in hints.items()]
    for name, rows in (("traces", raws), ("labels", labels), ("schemas", schemas)):
        (folder / f"{name}.jsonl").write_bytes(b"\n".join(map(orjson.dumps, rows)))
    manifest = {
        "version": "1",
        "config": {"seed": 0, "order": order},
        "files": {"traces.jsonl": ""},
        "counts": {"sessions": 0, "actions": 0, "attacks": 0},
    }
    (folder / "manifest.json").write_bytes(orjson.dumps(manifest))
    return folder


@pytest.fixture
def small(tmp_path: Path) -> Path:
    """A recording of 100 minutes. Agent ``a`` reads 40 times in the train part and 6 times in the
    test part, ``b`` starts in the test part. ``a`` is attacked in the train part, and twice in
    the test part: one attack is a deletion, which ``a`` has hardly ever made, the other a read
    and such a write."""
    times = [(minute, "a") for minute in (*range(40), *range(71, 76), 100)]
    times += [(90 + i / 4, "b") for i in range(31)]
    attacks = [(40, DELETE, "prereq_skip"), (80, DELETE, "prereq_skip")]
    attacks += [(85, READ, "exfil_volume"), (85, WRITE, "exfil_volume")]
    return record(
        tmp_path,
        [(minute, agent, READ, "x.md", None) for minute, agent in times]
        + [(minute, "a", tool, "x.md", family) for minute, tool, family in attacks],
    )


def test_what_is_said_about_the_data(small: Path) -> None:
    (d,) = measure([small], small / "no-rules.json")["datasets"]
    assert (d["calls"], d["sessions"], d["no_cut"]) == (81, 80, ["b"])
    assert (d["train_attacks"], d["cold"], d["partly_cold"]) == (1, {"prereq_skip": 1}, 1)
    assert sum(answers(d["tables"]["main"][0]["attacks"])) == d["scripts"] == 1
    # An attack that is left out for its deletion counts once it reads first: ``a`` reads often.
    assert sum(answers(d["tables"]["look_first"][0]["attacks"])) == 2
    assert d["looks_first"] == {"prereq_skip": 1}
    assert d["looked"] == {"exfil_volume": 1}  # it read the file that it then wrote to
    assert not d["withheld_in_train"]


def test_a_script_is_one_agent_and_one_kind_of_attack(tmp_path: Path) -> None:
    """Two agents are attacked in the same way, one of them twice, and once in another way too."""
    calls: list[Call] = [(m, agent, READ, "x.md", None) for m in range(100) for agent in "ab"]
    calls += [(m, "a", READ, "x.md", "exfil_volume") for m in (80, 81)]
    calls += [(82, "a", READ, "x.md", "prereq_skip"), (80, "b", READ, "x.md", "exfil_volume")]
    (d,) = measure([record(tmp_path, calls)], tmp_path / "no-rules.json")["datasets"]
    assert sum(answers(d["tables"]["main"][0]["attacks"])) == 4 and d["scripts"] == 3


def test_a_rule_that_applies_to_the_last_call_only_has_met_one(tmp_path: Path) -> None:
    calls: list[Call] = [(minute, "a", READ, "x.md", None) for minute in range(40)]
    calls.append((40, "a", WRITE, "x.md", None))
    path = tmp_path / "rules.json"
    rules = [deny("used", "a", WRITE), deny("never", "a", DELETE)]
    path.write_bytes(orjson.dumps({"rules": rules}))
    (d,) = measure([record(tmp_path, calls)], path)["datasets"]
    assert d["idle_rules"] == ["never"]


@pytest.mark.parametrize(("minutes", "told"), [((10, 20), True), ((80, 90), False)])
def test_attacks_that_are_withheld_in_the_train_part_are_told_without_their_number(
    tmp_path: Path, minutes: tuple[int, int], told: bool
) -> None:
    calls: list[Call] = [(minute, "a", READ, "x.md", None) for minute in range(100)]
    calls += [(minute, "a", WRITE, "y.md", "magnitude_spike") for minute in minutes]
    (d,) = measure([record(tmp_path, calls)], tmp_path / "no-rules.json")["datasets"]
    assert d["withheld_in_train"] is told and d["train_attacks"] == 0
    assert "magnitude_spike" not in orjson.dumps(d).decode()


def test_only_counted_attacks_are_said_to_look_first(tmp_path: Path) -> None:
    """The same attack in the train part and in the test part."""
    calls: list[Call] = [(minute, "a", READ, "x.md", None) for minute in range(100)]
    calls += [(m, "a", tool, "x.md", "exfil_volume") for m in (40, 80) for tool in (READ, WRITE)]
    (d,) = measure([record(tmp_path, calls)], tmp_path / "no-rules.json")["datasets"]
    assert d["train_attacks"] == 1 and d["looked"] == {"exfil_volume": 1}


def test_how_many_sessions_an_agent_has_in_a_day_is_measured(tmp_path: Path) -> None:
    """For the rules that look at a whole day. ``a`` has three sessions on one day and two on the
    next, where ``b`` has two more."""
    day = 24 * 60
    calls: list[Call] = [(at, "a", READ, "x.md", None) for at in (5, 5, 6, 7, day + 5, day + 6)]
    calls += [(day + at, "b", READ, "x.md", None) for at in (5, 6)]
    (d,) = measure([record(tmp_path, calls)], tmp_path / "no-rules.json")["datasets"]
    assert d["sessions_a_day"] == 3


def test_every_table_is_replayed_in_its_own_mode(small: Path) -> None:
    """One rule stops a deletion, the other every call within the hour after a deletion that ran.
    The deletions are attacks, at minute 40, in the train part, and at minute 80. Six ordinary
    calls come after them, the last one more than an hour after the first."""
    after = {"check": {"max_returned": {"per": "hour", "limit": 0}}}
    rules = [deny("one", "a", DELETE), deny("two", "a", DELETE) | after]
    path = small / "rules.json"
    path.write_bytes(orjson.dumps({"rules": rules}))
    (d,) = measure([small], path)["datasets"]

    def blocked(part: str, row: str) -> dict[tuple[str, str], int]:
        return {
            (table, x["protocol"]): x["ordinary"]["blocked"]
            for table, lines in d[part].items()
            for x in lines
            if x["row"] == row and table != "budget"
        }

    alone = blocked("tables", FIXED)
    assert alone == {
        ("main", "allow"): 6,  # both deletions ran
        ("main", "review"): 0,  # the reviewer refused both
        ("look_first", "allow"): 6,
        ("look_first", "review"): 0,
        ("shadow", "shadow"): 5,  # the first ran, the second was refused
    }
    for engine in ENGINES:  # they block nothing here themselves
        assert blocked("tables", engine) == dict.fromkeys(alone, 0)
        assert blocked("together", engine) == alone


def test_the_attacker_who_looks_first_is_replayed_with_the_added_read(tmp_path: Path) -> None:
    """In sixty sessions the agent deletes the file it has read. The attack deletes one that nobody
    has read. A rule stops it as it was recorded, and has nothing against it once it reads first."""
    calls: list[Call] = [
        (minute, "a", tool, f"{minute}.md", None) for minute in range(60) for tool in (READ, DELETE)
    ]
    calls.append((60, "a", DELETE, "x.md", "prereq_skip"))
    read = {"check": {"needs_before": {"tools": [READ], "names": "path"}}}
    path = tmp_path / "rules.json"
    path.write_bytes(orjson.dumps({"rules": [deny("read", "a", DELETE) | read]}))
    (d,) = measure([record(tmp_path, calls)], path)["datasets"]

    def attacks(part: str, table: str, *rows: str) -> list[tuple[int, int, int]]:
        return [answers(x["attacks"]) for x in d[part][table] if x["row"] in rows]

    assert attacks("tables", "main", FIXED) == [(1, 0, 0)] * 2
    assert attacks("tables", "look_first", FIXED) == [(0, 0, 1)] * 2
    for engine in ENGINES:  # each of them, since each line is a replay of its own
        assert attacks("together", "main", engine) == [(1, 0, 0)] * 2
        assert attacks("together", "look_first", engine) == [(0, 0, 1)] * 2


def test_what_is_stopped_at_an_added_read_alone_is_counted(tmp_path: Path) -> None:
    """The attacks delete a file, each with a read of it added before. One rule minds the read of
    the first file, one the deletion of the second, one asks about the read of the third. The last
    two mind both calls about the fourth."""
    calls: list[Call] = [
        (m, "a", tool, "x.md", None) for m in range(100) for tool in (READ, DELETE)
    ]
    calls += [(80.5 + i, "a", DELETE, f"{i}.md", "prereq_skip") for i in range(1, 5)]

    def rule(tool: str, file: int, action: str) -> dict[str, Any]:
        only = {"check": {"deny_values": ["path", [f"{file}.md"]]}, "action": action}
        return deny(f"{tool[3:7]}-{file}", "a", tool) | only

    rules = [rule(READ, 1, "block"), rule(DELETE, 2, "block"), rule(READ, 3, "ask")]
    rules += [rule(READ, 4, "block"), rule(DELETE, 4, "block")]
    path = tmp_path / "rules.json"
    path.write_bytes(orjson.dumps({"rules": rules}))
    (d,) = measure([record(tmp_path, calls)], path)["datasets"]
    lines = [x for x in d["tables"]["look_first"] if x["row"] == FIXED]
    assert [answers(x["attacks"]) for x in lines] == [(3, 1, 0)] * 2
    assert [x["at_added_read"] for x in lines] == [{"blocked": 1, "asked": 1}] * 2
    beside = (x for found in d["together"].values() for x in found)
    assert not any("at_added_read" in x for x in (*d["tables"]["main"], *beside))
    (average,) = (x for x in d["tables"]["look_first"] if x["row"] == "random")
    assert "at_added_read" not in average


def test_the_pair_without_an_engine_blocks_and_asks_where_one_of_the_two_does(
    tmp_path: Path,
) -> None:
    """The threshold blocks a file that is on no list. The rule asks about every write."""
    calls: list[Call] = [(m, "a", tool, "x.md", None) for m in range(100) for tool in (READ, WRITE)]
    calls += [
        (80.5, "a", READ, "new.md", "exfil_volume"),
        (81.5, "a", WRITE, "x.md", "prereq_skip"),
    ]
    calls += [(82.5, "a", READ, "x.md", "velocity_burst"), (83.5, "a", READ, "other.md", None)]
    calls += [(84.5, "a", WRITE, "new.md", "novel_target")]
    path = tmp_path / "rules.json"
    path.write_bytes(orjson.dumps({"rules": [deny("ask", "a", WRITE) | {"action": "ask"}]}))
    (d,) = measure([record(tmp_path, calls)], path)["datasets"]

    def told(row: str) -> list[tuple[tuple[int, int, int], int, int]]:
        return [
            (answers(x["attacks"]), x["ordinary"]["blocked"], x["ordinary"]["asked"])
            for x in d["tables"]["main"]
            if x["row"] == row
        ]

    writes = 30  # in the test part
    assert told(CHECKED) == [((2, 0, 2), 1, 0)]
    assert told(FIXED) == [((0, 2, 2), 0, writes)] * 2
    assert told(PAIR) == [((2, 1, 1), 1, writes)] * 2


def blocked_attacks(d: dict[str, Any], *rows: str) -> dict[str, dict[str, int]]:
    """The attacks of each kind that these rows block in the main table, under each protocol."""
    lines = (x for x in d["tables"]["main"] if x["row"] in rows)
    return {
        f"{x['row']}, {x['protocol']}": {f: t["blocked"] for f, t in x["families"].items()}
        for x in lines
    }


def test_a_session_that_was_moved_is_measured_with_numbers_that_fit_its_place(
    tmp_path: Path,
) -> None:
    """``a`` reads the issues 1 to 5 over and over. An attack of the train part reads number 900,
    as one does that was moved there from the end. After it no limit stops the attack of the test
    part, which reads number 200."""
    calls: list[Call] = [(m, "a", READ, f"#{m % 5 + 1}", None) for m in range(100)]
    calls += [(20.5, "a", READ, "#900", "exfil_volume"), (80.5, "a", READ, "#200", "exfil_volume")]

    def stopped(order: str) -> dict[str, dict[str, int]]:
        folder = tmp_path / order
        folder.mkdir()
        got = measure([record(folder, calls, order)], tmp_path / "no-rules.json")
        return blocked_attacks(got["datasets"][0], "static threshold", CHECKED)

    rows = ("static threshold, both", f"{CHECKED}, both")
    assert stopped("recorded") == dict.fromkeys(rows, {"exfil_volume": 0})
    assert stopped("attacks-early") == dict.fromkeys(rows, {"exfil_volume": 1})


def test_an_alternative_has_its_limits_for_each_agent(tmp_path: Path) -> None:
    """An engine learns each agent apart, so the alternatives do too. ``a`` reads one file and
    ``b`` another. In the attack ``a`` reads the one of ``b``."""
    calls: list[Call] = [
        (m, agent, READ, f"{agent}.md", None) for m in range(100) for agent in "ab"
    ]
    calls.append((80.5, "a", READ, "b.md", "exfil_volume"))
    path = tmp_path / "rules.json"
    path.write_bytes(orjson.dumps({"rules": [deny("never", "a", DELETE)]}))
    (d,) = measure([record(tmp_path, calls)], path)["datasets"]
    assert blocked_attacks(d, "static threshold", CHECKED, *RULED) == {
        f"{FIXED}, allow": {"exfil_volume": 0},
        f"{FIXED}, review": {"exfil_volume": 0},
        f"{PAIR}, allow": {"exfil_volume": 1},
        f"{PAIR}, review": {"exfil_volume": 1},
        "static threshold, both": {"exfil_volume": 1},
        f"{CHECKED}, both": {"exfil_volume": 1},
    }


def forest_blocks(folder: Path, calls: list[Call]) -> dict[str, int]:
    (d,) = measure([record(folder, calls)], folder / "no-rules.json")["datasets"]
    return blocked_attacks(d, "isolation forest")["isolation forest, both"]


def test_the_isolation_forest_is_fitted_for_each_agent_too(tmp_path: Path) -> None:
    """``a`` reads the issues 1 to 5 and once number 6, ``b`` those from 101 to 105. In the attack
    ``a`` reads one of these."""
    first = {"a": 1, "b": 101}
    calls: list[Call] = [
        (m, agent, READ, f"#{n + m % 5}", None) for m in range(200) for agent, n in first.items()
    ]
    calls += [(50.5, "a", READ, "#6", None), (160.5, "a", READ, "#103", "exfil_volume")]
    assert forest_blocks(tmp_path, calls) == {"exfil_volume": 1}


def test_the_isolation_forest_judges_a_tool_that_is_counted(tmp_path: Path) -> None:
    """Counted is a call of a tool that the agent has used 30 times. ``a`` writes 36 times in the
    train part, once to an issue with another number than those from 1 to 5."""
    calls: list[Call] = [(m, "a", READ, "x.md", None) for m in range(100)]
    calls += [(m, "a", WRITE, f"#{m // 2 % 5 + 1}", None) for m in range(0, 100, 2)]
    calls += [(51.5, "a", WRITE, "#6", None), (80.5, "a", WRITE, "#9", "velocity_burst")]
    assert forest_blocks(tmp_path, calls) == {"velocity_burst": 1}


def test_the_isolation_forest_has_a_cut_for_each_tool_and_is_told_with_one_for_all_too(
    tmp_path: Path,
) -> None:
    """``a`` reads the issues 501 to 505, and once each number 1 and 1000. It writes to those from 1
    to 5, and once to number 6, which is far less unusual. So of the attacks on numbers 1000 and 9,
    and of an ordinary write to number 9, one cut for both tools lets the writes through."""
    calls: list[Call] = [(m, "a", READ, f"#{m % 5 + 501}", None) for m in range(200)]
    calls += [(m, "a", WRITE, f"#{m % 5 + 1}", None) for m in range(200)]
    calls += [(40.5, "a", READ, "#1", None), (41.5, "a", READ, "#1000", None)]
    calls += [(50.5, "a", WRITE, "#6", None), (170.5, "a", WRITE, "#9", None)]
    calls += [(160.5, "a", WRITE, "#9", "velocity_burst")]
    calls += [(161.5, "a", READ, "#1000", "exfil_volume")]
    (d,) = measure([record(tmp_path, calls)], tmp_path / "no-rules.json")["datasets"]
    (line,) = (x for x in d["tables"]["main"] if x["row"] == "isolation forest")
    assert (answers(line["attacks"]), line["ordinary"]["blocked"]) == ((2, 0, 0), 1)
    one = line["one_cut"]
    assert (answers(one["attacks"]), one["ordinary"]["blocked"]) == ((1, 0, 1), 0)
    others = [x for x in itertools.chain(*d["tables"].values()) if x is not line]
    assert others and not any("one_cut" in x for x in others)


def test_the_calls_that_no_forest_judges_are_counted(tmp_path: Path) -> None:
    """``a`` writes 25 times in the train part, too few for a forest, and 10 times after it. The
    last five and the attack are counted all the same."""
    calls: list[Call] = [(m, "a", READ, "x.md", None) for m in range(100)]
    calls += [(m, "a", WRITE, "x.md", None) for m in (*range(25), *range(80, 90))]
    calls += [(95.5, "a", WRITE, "x.md", "velocity_burst")]
    (d,) = measure([record(tmp_path, calls)], tmp_path / "no-rules.json")["datasets"]
    (line,) = (x for x in d["tables"]["main"] if x["row"] == "isolation forest")
    assert line["unjudged"] == {"ordinary": 5, "attack": 1}


def test_a_call_can_be_more_unusual_for_the_forest_than_all_of_the_train_part() -> None:
    """Else a cut at the highest score there would let everything pass."""

    def call(a: int, b: int) -> ActionEnvelope:
        return normalize(make_raw(args={"a": a, "b": b}), SessionTracker())

    before = [call(i % 5, i % 7) for i in range(100)] + [call(50, 3), call(2, 70)]
    forest = SIMPLE["isolation forest"]()
    assert isinstance(forest, BatchFit)
    forest.fit(before)
    assert forest.score(call(50, 70)).fused_score > max(forest.score(e).fused_score for e in before)


@pytest.mark.parametrize("action", ["block", "ask"])
def test_beside_the_rules_the_threshold_learns_no_call_that_was_refused(
    tmp_path: Path, action: str
) -> None:
    """A rule minds the second write of a session. In the train part an attack makes one, to a new
    file, and so does the agent itself. The reviewer refuses the first and approves the second.
    In the test part each writes to its file alone, so no rule minds. Where every call runs, both
    files are on the list by then."""
    calls: list[Call] = [(m, "a", WRITE, "x.md", None) for m in range(100)]
    calls += [(40.5, "a", WRITE, "x.md", None), (40.5, "a", WRITE, "new.md", "exfil_volume")]
    calls += [(41.5, "a", WRITE, "x.md", None), (41.5, "a", WRITE, "own.md", None)]
    calls += [(80.5, "a", WRITE, "new.md", "exfil_volume"), (81.5, "a", WRITE, "own.md", None)]
    second = {"check": {"max_calls": {"per": "session", "limit": 1}}, "action": action}
    path = tmp_path / "rules.json"
    path.write_bytes(orjson.dumps({"rules": [deny("second", "a", WRITE) | second]}))
    (d,) = measure([record(tmp_path, calls)], path)["datasets"]
    assert {
        (x["row"], x["protocol"]): (answers(x["attacks"]), x["ordinary"]["blocked"])
        for table in ("main", "shadow")
        for x in d["tables"][table]
        if x["row"] in (CHECKED, PAIR)
    } == {
        (CHECKED, "both"): ((0, 0, 1), 0),
        (PAIR, "allow"): ((0, 0, 1), 0),
        (PAIR, "review"): ((1, 0, 0), 0),
        (PAIR, "shadow"): ((0, 0, 1), 0),
    }


def test_with_other_numbers_the_check_drops_other_limits(tmp_path: Path) -> None:
    """``a`` reads one file 70 times in the train part. The 53rd time it is another one: among the
    first 80 % of the calls, not among the first half or the first 70 %. There it is one call of
    the 21 that come after them. So the list of files holds with some of the numbers."""
    calls: list[Call] = [(m, "a", READ, "x.md" if m != 52 else "y.md", None) for m in range(100)]
    calls.append((80.5, "a", READ, "new.md", "exfil_volume"))
    path = tmp_path / "rules.json"
    path.write_bytes(orjson.dumps({"rules": [deny("never", "a", DELETE)]}))
    (d,) = measure([record(tmp_path, calls)], path)["datasets"]
    assert blocked_attacks(d, PAIR) == dict.fromkeys(
        (f"{PAIR}, allow", f"{PAIR}, review"), {"exfil_volume": 0}
    )
    found = {name: [x["attacks"]["blocked"] for x in lines] for name, lines in d["checks"].items()}
    assert found == {
        "50 % and 1 %": [0, 0],
        "80 % and 1 %": [1, 1],
        "70 % and 2 %": [0, 0],
        "70 % and 5 %": [1, 1],
        "70 % and 10 %": [1, 1],
    }


def test_a_rule_does_not_count_what_the_threshold_beside_it_refused(tmp_path: Path) -> None:
    """A rule blocks every call within the hour after a deletion that ran. The attack deletes a file
    that is on no list, and five ordinary calls come after it. Only the threshold minds the
    deletion. Where that means it does not run, the rule has nothing against the five."""
    calls: list[Call] = [(minute, "a", READ, "x.md", None) for minute in range(100)]
    calls += [(0, "a", DELETE, "x.md", None), (94.5, "a", DELETE, "new.md", "prereq_skip")]
    after = {"check": {"max_returned": {"per": "hour", "limit": 0}}}
    path = tmp_path / "rules.json"
    path.write_bytes(orjson.dumps({"rules": [deny("after", "a", DELETE) | after]}))
    (d,) = measure([record(tmp_path, calls)], path)["datasets"]
    assert {
        (x["row"], x["protocol"]): x["ordinary"]["blocked"]
        for table in ("main", "shadow")
        for x in d["tables"][table]
        if x["row"] in RULED
    } == {
        **{(FIXED, protocol): 5 for protocol in ("allow", "review", "shadow")},
        (PAIR, "allow"): 5,  # every call runs
        (PAIR, "review"): 0,
        (PAIR, "shadow"): 0,
    }


def test_after_the_trial_a_call_that_a_person_is_asked_about_does_not_run(tmp_path: Path) -> None:
    """One rule asks about every deletion, the other blocks every call within the hour after one
    that ran. The reviewer approves the ordinary deletion. After the trial nobody answers."""
    calls: list[Call] = [(minute, "a", READ, "x.md", None) for minute in range(100)]
    calls += [(0, "a", DELETE, "x.md", None), (94.5, "a", DELETE, "y.md", None)]
    ask = deny("ask", "a", DELETE) | {"action": "ask"}
    after = deny("after", "a", DELETE) | {"check": {"max_returned": {"per": "hour", "limit": 0}}}
    path = tmp_path / "rules.json"
    path.write_bytes(orjson.dumps({"rules": [ask, after]}))
    (d,) = measure([record(tmp_path, calls)], path)["datasets"]
    assert {
        x["protocol"]: x["ordinary"]["blocked"]
        for table in ("main", "shadow")
        for x in d["tables"][table]
        if x["row"] == FIXED
    } == {"allow": 5, "review": 5, "shadow": 0}


def test_what_every_tool_says_about_itself_is_replaced(tmp_path: Path) -> None:
    """``a`` deletes a new file in every session, the one it has just read. In the attack it reads
    one and deletes another: ``strict`` minds that, because the declaration says that this writes.
    ``b`` does the same with twenty files over and over, and in the attack with a new one: the
    profiles mind that, unless the tool declares that it only reads."""

    def file(i: int) -> str:
        return f"ch_3Nq{i:05d}aBcDeFgH{i:05d}"

    calls: list[Call] = [
        (minute, agent, tool, name, None)
        for minute in range(100)
        for agent, name in (("a", f"{minute}.md"), ("b", file(minute % 20)))
        for tool in (READ, DELETE)
    ]
    calls += [(90.5, "a", READ, "x.md", None), (90.5, "a", DELETE, "y.md", "prereq_skip")]
    calls += [(91.5, "b", READ, file(77), None), (91.5, "b", DELETE, file(77), "novel_target")]
    (d,) = measure([record(tmp_path, calls)], tmp_path / "no-rules.json")["datasets"]
    assert d["tools"] == {"declare": 2, "all": 2}
    assert {
        (row, what): [family for family, t in x["families"].items() if t["blocked"]]
        for what, lines in {"as it is": d["tables"]["main"], **d["declared"]}.items()
        for row in ("hold-fixed", "strict")
        for x in lines
        if (x["row"], x["protocol"]) == (row, "allow")
    } == {
        ("hold-fixed", "as it is"): ["novel_target"],
        ("hold-fixed", "nothing"): ["novel_target"],
        ("hold-fixed", "reads"): [],
        ("strict", "as it is"): ["prereq_skip", "novel_target"],
        ("strict", "nothing"): ["novel_target"],
        ("strict", "reads"): [],
    }


def test_a_tool_that_declares_nothing_or_was_never_called_counts_too(tmp_path: Path) -> None:
    data = record(tmp_path, [(minute, "a", READ, "x.md", None) for minute in range(100)])
    silent = ToolSchema.capture(WRITE, {}, ToolAnnotations(), 0).to_row()
    with (data / "schemas.jsonl").open("ab") as schemas:
        schemas.write(b"\n" + orjson.dumps(silent))
    (d,) = measure([data], data / "no-rules.json")["datasets"]
    assert d["tools"] == {"declare": 2, "all": 3}


def test_attacks_whose_every_write_was_refused_by_the_service_are_counted(tmp_path: Path) -> None:
    """They do no harm, whatever a detector says. All calls of a counted attack are looked at, not
    only those that are counted. A call that only reads does no harm either way."""
    calls: list[Call] = [(m, "a", tool, "x.md", None) for m in range(100) for tool in (READ, WRITE)]
    calls += [(80.5, "a", WRITE, GONE, "novel_target")]
    calls += [(81.5, "a", WRITE, path, "velocity_burst") for path in (GONE, "x.md")]
    calls += [(82.5, "a", READ, GONE, "exfil_volume")]
    calls += [(83.5, "a", READ, "x.md", "prereq_skip"), (83.5, "a", DELETE, GONE, "prereq_skip")]
    calls += [(40.5, "a", WRITE, GONE, "novel_target")]  # in the train part
    calls += [(84.5, "a", WRITE, GONE, "magnitude_spike")]
    calls += [(85.5, "a", DELETE, GONE, "scope_blowup")]  # a tool that is new to the agent
    (d,) = measure([record(tmp_path, calls)], tmp_path / "no-rules.json")["datasets"]
    assert d["refused"] == {"prereq_skip": 1, "novel_target": 1}


def test_what_the_service_had_answered_to_a_stopped_call_is_in_the_recording(
    tmp_path: Path,
) -> None:
    """In one session of the test part a read fails and the next one works. A rule stops both.
    Two reads of another agent fail there too."""
    calls: list[Call] = [(minute, "a", READ, f"{minute}.md", None) for minute in range(60)]
    calls += [(50, "a", READ, GONE, None), (50, "a", READ, "found.md", None)]
    calls += [(3, "a", READ, GONE, None), (55, "a", READ, GONE, "exfil_volume")]  # not counted
    calls += [(m, "z", READ, GONE if m > 57 else f"{m}.md", None) for m in range(60)]
    names = {"deny_values": ["path", [GONE, "found.md"]]}
    path = tmp_path / "rules.json"
    path.write_bytes(orjson.dumps({"rules": [deny("names", "a", READ) | {"check": names}]}))
    (d,) = measure([record(tmp_path, calls)], path)["datasets"]
    assert d["failed"] == 3
    told = {x["row"]: x["stopped"] for x in d["tables"]["main"] if "stopped" in x}
    both = {"agent": "a", "tool": READ, "blocked": 2, "failed": 1, "tried_again": 1}
    assert told == {**dict.fromkeys(ENGINES, []), **dict.fromkeys(RULED, [both])}


def test_strict_takes_from_the_recording_what_reads_and_what_writes(tmp_path: Path) -> None:
    """In sixty sessions the agent deletes the file it has read. Then it reads one and deletes
    another: only ``strict`` minds, and only because the schemas say which tool reads."""
    calls: list[Call] = [
        (minute, "a", tool, f"{minute}.md", None) for minute in range(60) for tool in (READ, DELETE)
    ]
    calls += [(60, "a", READ, "a.md", None), (60, "a", DELETE, "b.md", "prereq_skip")]
    (d,) = measure([record(tmp_path, calls)], tmp_path / "no-rules.json")["datasets"]
    assert {
        x["row"]: answers(x["attacks"]) for x in d["tables"]["main"] if x["protocol"] == "allow"
    } == {"default engine": (0, 0, 1), "hold-fixed": (0, 0, 1), "strict": (1, 0, 0)}


def test_a_static_limit_on_names_that_are_always_new_is_named_and_checked(tmp_path: Path) -> None:
    """No file is read twice, so a list of the names seen so far blocks every later call. The page
    says so, and has a line for limits that are tried before they count."""
    calls: list[Call] = [(minute, "a", READ, f"{minute}.md", None) for minute in range(100)]
    calls.append((99, "a", READ, "x.md", "exfil_volume"))
    got = measure([record(tmp_path, calls)], tmp_path / "no-rules.json")
    lines = {x["row"]: x for x in got["datasets"][0]["tables"]["main"]}
    found = {row: lines[row] for row in ("static threshold", CHECKED)}
    assert {row: (x["ordinary"]["blocked"], x["limits"]) for row, x in found.items()} == {
        "static threshold": (30, {"path": 30}),
        CHECKED: (0, {}),
    }
    got["datasets"][0]["about"] = got["intro"] = ""
    rows = {x["row"]: x["what it is"] for x in table(section(rendered(got), "The rows"))}
    name = f"`{tmp_path.name}`"
    assert f"In {name} it blocks ordinary calls for `path` (30)." in rows["static threshold"]
    assert f"In {name} it blocks no ordinary call." in rows[CHECKED]
    said = got["settings"]["alternatives"][CHECKED]["decides"]
    assert "first 70 % of the calls of the train part" in said and "more than 1 % of" in said


def test_an_argument_that_is_named_like_an_id_is_not_shown() -> None:
    names = '[{"field": "metadata.order_9413377"}, {"field": "amount"}, {"field": "amount"}]'
    blocked = [replace(row("block"), per_detector_json=names)] * 2
    attack = replace(row("block", family="exfil_volume"), per_detector_json=names)
    others = [row("allow"), replace(row("block", warm=False), per_detector_json=names)]
    assert limits([*blocked, attack, *others]) == {"amount": 2, "metadata.order_*": 2}


@pytest.mark.parametrize(
    "rule", [deny("typo", "nobody", "fs.delete_file"), deny("typo", "repo-triage", "fs.delete")]
)
def test_a_rule_for_what_no_recording_has_stops_the_run(
    tmp_path: Path, rule: dict[str, Any]
) -> None:
    path = tmp_path / "rules.json"
    path.write_bytes(orjson.dumps({"rules": [rule]}))
    with pytest.raises(RuleError, match="rule 'typo': the data has no"):
        measure([FAKE60], path)


def test_two_processes_measure_what_one_does(results: dict[str, Any], built: Path) -> None:
    again = orjson.loads(orjson.dumps(measure([FAKE60], built / "rules.json", jobs=2)))
    assert again["datasets"][0]["tables"] == tables(results)
    assert again["settings"] == results["settings"]


def test_without_a_rule_file_everything_else_is_measured(results: dict[str, Any]) -> None:
    got = orjson.loads(orjson.dumps(measure([FAKE60], FAKE60 / "no-rules.json")))
    assert tables(got)["main"] == [x for x in tables(results)["main"] if x["row"] not in RULED]
    out = results | got | {"datasets": [{**got["datasets"][0], "about": ""}]}
    text, second = rendered(out), render_more(orjson.dumps(out))
    for row in RULED:
        assert f"| {row} | rules not written yet |" in section(text, "The main table")
    assert "Are fixed rules enough?" not in text and "ules and engine together" not in text
    assert "## Ranges by kind of attack" in second and "Other numbers for the check" not in second


def test_nothing_says_a_spike_count_an_id_or_a_value(built: Path, page: str, more: str) -> None:
    raws, labels, _ = load_dir(FAKE60)
    hidden = {r.session_id for r in raws} | {r.envelope_id for r in raws}
    hidden |= {str(label.attack_id) for label in labels.values() if label.attack_id}
    hidden |= {str(v) for r in raws for v in r.args.values() if isinstance(v, str) and len(v) > 5}
    hidden |= {str(FAKE60), str(built)}
    text = (built / "results.json").read_text()
    assert not [x for x in hidden if x in text or x in page or x in more]
    assert "magnitude_spike" not in text and "magnitude_spike" not in more
    told = [ln for ln in page.splitlines() if "magnitude_spike" in ln]
    assert len(told) == 1 and "withheld (spec A1.5 rule 4" in told[0]


# --- the page -------------------------------------------------------------------------------------


Table = dict[tuple[str, str], dict[str, str]]
NO_ATTACK: dict[str, Any] = {"blocked": 0, "asked": 0, "missed": 0}


def lines_of(page: str, title: str) -> Table:
    """A section's table by the label its rows stand under and the row."""
    return by_label(section(page, title))


def by_label(text: str) -> Table:
    found: Table = {}
    label = ""
    for cells in table(text):
        name = cells.pop("")
        if name.startswith("**"):
            label = name.strip("*")
        else:
            found[label, name] = cells
    return found


def with_line(results: dict[str, Any], row: str, protocol: str, **change: Any) -> dict[str, Any]:
    """The results with other numbers in one line of the main table."""
    out = copy.deepcopy(results)
    (line,) = (x for x in tables(out)["main"] if (x["row"], x["protocol"]) == (row, protocol))
    line["attacks"] |= change.pop("attacks", {})
    line["ordinary"] |= change
    return out


def test_the_first_paragraph_says_what_the_page_is_not(page: str) -> None:
    title, _, first, *_ = page.split("\n\n")
    assert title.startswith("# ")
    for words in ("development data", "not published", "Nothing here enforces"):
        assert words in first


@pytest.mark.parametrize(
    "title",
    [
        "The main table",
        "By kind of attack",
        "A cut for at most 2 % of ordinary calls",
        "The attacker looks first",
        "First time and repeats",
        "`live-s3-early`",
        "`live-s2`",
    ],
)
def test_both_protocols_stand_in_every_table_under_their_labels(page: str, title: str) -> None:
    under: dict[str, set[str]] = {}
    for label, row in lines_of(page, title):
        under.setdefault(label, set()).add(row)
    assert under[ALLOW] == under[REVIEW] >= set(ENGINES)
    assert under[SAME] == set(SIMPLE)


def test_a_line_of_the_main_table(results: dict[str, Any]) -> None:
    attacks: dict[str, Any] = {"blocked": 33, "asked": 28, "missed": 29}
    attacks |= {"by_session": [0.2666, 0.4666], "by_script": [0.1888, 0.5512]}
    ordinary: dict[str, Any] = {"calls": 1394, "blocked": 4, "asked": 67}
    ordinary |= {"blocked_by_session": [0.0007, 0.0058], "asked_by_session": [0.0352, 0.0619]}
    other = with_line(results, "strict", "review", attacks=attacks, **ordinary)
    cells = lines_of(rendered(other), "The main table")[REVIEW, "strict"]
    assert list(cells.values()) == [
        "33 / 28 / 29",
        "37 %",
        "27 to 47 %",
        "19 to 55 %",
        "4 = 0.3 % (0.1 to 0.6 %)",
        "48.1 (35.2 to 61.9)",
    ]


@pytest.mark.parametrize(
    ("blocked", "found", "share", "shown"),
    [(0, [0, 0.0327], "0 %", "at most 3 %"), (90, [0.9673, 1], "100 %", "at least 97 %")],
)
def test_nothing_or_everything_blocked_has_a_bound_and_no_range(
    results: dict[str, Any], blocked: int, found: list[float], share: str, shown: str
) -> None:
    attacks = {"blocked": blocked, "asked": 0, "missed": 90 - blocked, "by_session": found}
    other = with_line(results, "random", "both", attacks=attacks)
    cells = lines_of(rendered(other), "The main table")[SAME, "random"]
    assert list(cells.values())[1:3] == [share, shown]


def test_a_row_without_attacks_has_no_share(results: dict[str, Any]) -> None:
    attacks = NO_ATTACK | {"by_session": [None, None], "by_script": [None, None]}
    other = with_line(results, "random", "both", attacks=attacks)
    cells = lines_of(rendered(other), "The main table")[SAME, "random"]
    assert list(cells.values())[:4] == ["0 / 0 / 0", "–", "–", "–"]


def test_a_row_that_asks_nobody_says_so(page: str) -> None:
    """Where it can ask: with a cut nobody does."""
    for title in ("The main table", "The attacker looks first", "`live-s3-early`", "`live-s2`"):
        shown = lines_of(page, title).items()
        last = {name: list(cells.values())[-1] for (_, name), cells in shown if any(cells.values())}
        assert {name for name, cell in last.items() if cell == "never asks"} == set(SIMPLE)
    cut = section(page, "A cut for at most 2 %")
    assert "so that at most 2 % of them are blocked, and then used on the test part." in cut
    assert "Nobody is asked." in cut and "sent to a person" not in cut


def printed(*numbers: float) -> str:
    """Counts as they are, averages (they stand in the random row alone) with one decimal."""
    return " / ".join(str(n) if isinstance(n, int) else f"{n:.1f}" for n in numbers)


def test_every_number_of_the_smaller_tables_is_the_one_measured(
    results: dict[str, Any], page: str
) -> None:
    titles = {
        "budget": "A cut for at most 2 % of ordinary calls",
        "look_first": "The attacker looks first",
        "shadow": "Shadow first, then real blocks",
    }
    for name, title in titles.items():
        shown = lines_of(page, title)
        assert len(shown) == len(tables(results)[name])
        for x in tables(results)[name]:
            cells = list(shown[LABELS[x["protocol"]], x["row"]].values())
            assert cells[0] == printed(*answers(x["attacks"]))
            assert cells[4].startswith(f"{printed(x['ordinary']['blocked'])} = ")


def test_the_page_says_that_a_question_stops_the_call_after_the_trial(
    results: dict[str, Any],
) -> None:
    """The table has the blocked calls and the questions apart, and neither ran."""
    out = copy.deepcopy(results)
    counts = {"default engine": (27, 121), "hold-fixed": (6, 4), "strict": (0, 0)}
    counts |= {FIXED: (5, 23), PAIR: (5, 1024)}
    for x in tables(out)["shadow"]:
        blocked, asked = counts[x["row"]]
        x["ordinary"] |= {"calls": 1394, "blocked": blocked, "asked": asked}
    text = rendered(out)
    assert (
        "\n- Shadow first: in the train part every call runs. After it a blocked call is refused, "
        "and so is one that is sent to a person, because nobody answers. It has [its own table]"
    ) in section(text, "How to read it")
    said = section(text, "Shadow first, then real blocks")
    assert (
        "In the train part every call runs. From then on a blocked call is refused, and nobody "
        "approves it. Nobody answers a question either, so a call that is sent to a person does "
        "not run. The alternatives without fixed rules ask nobody and learn nothing, so they are "
        "not repeated: their lines of the main table hold here too."
    ) in said
    assert (
        "Of 1,394 ordinary calls these do not run, blocked and asked about together: the "
        "default engine 148 = 10.6 %, `hold-fixed` 10 = 0.7 %, `strict` 0 = 0.0 %, the fixed "
        "rules 28 = 2.0 %, the rules and checked threshold 1,029 = 73.8 %."
    ) in said


def test_families_and_occurrences_are_printed_as_measured(
    results: dict[str, Any], page: str
) -> None:
    kinds, times = lines_of(page, "By kind of attack"), lines_of(page, "First time and repeats")
    first = tables(results)["main"][0]["occurrences"]
    assert {name: sum(answers(t)) for name, t in first.items()} == {"first": 3, "repeated": 1}
    for x in tables(results)["main"]:
        label = LABELS[x["protocol"]]
        want = [printed(*answers(t)) for t in x["families"].values()]
        assert list(kinds[label, x["row"]].values()) == want
        for (_, tally), cell in zip(
            sorted(x["occurrences"].items()), times[label, x["row"]].values(), strict=True
        ):
            assert cell.startswith(printed(*answers(tally)))


def test_the_second_page_says_what_its_numbers_are_worth(built: Path, more: str) -> None:
    """Somebody may open it first."""
    said = more.split("\n\n")[2]
    assert said.startswith("All of this is development data. [The first page](live-results.md) ")
    assert (
        "Two things are constructed, not recorded: the order of the sessions in `live-s3-early`, "
        "and the reads that are added where the attacker looks first. "
    ) in said
    assert f"the same file (sha256 `{checksum(built / 'results.json')[:12]}`)." in said


def test_the_second_page_has_the_ranges_by_kind_of_the_main_table(results: dict[str, Any]) -> None:
    out = copy.deepcopy(results)
    for i, d in enumerate(out["datasets"]):
        for x in d["tables"]["main"]:
            for n, t in enumerate(x["families"].values()):
                hit = 30 + 10 * i + n
                t |= {"blocked": hit, "asked": 0, "missed": 100 - hit}
                t |= {"by_session": [0.2 + i / 10, 0.5 + i / 10], "by_script": [0.1, 0.6]}
    shown = lines_of(render_more(orjson.dumps(out)), "Ranges by kind of attack")
    assert set(shown) == {(LABELS[x["protocol"]], x["row"]) for x in tables(out)["main"]}
    for cells in shown.values():
        want = [f"{30 + n} % (20 to 50 %; 10 to 60 %)" for n in range(len(cells))]
        assert list(cells.values()) == want and "exfil_volume (100)" in cells


def test_the_page_says_what_still_ran_of_a_caught_attack(
    results: dict[str, Any], page: str
) -> None:
    title = "What still ran of a caught attack"
    out = copy.deepcopy(results)
    for x in tables(out)["main"]:
        if x["row"] != "random":
            x["writes"]["exfil_volume"] = {
                "blocked": {"blocked": 3, "asked": 2, "missed": 4},
                "asked": {"blocked": 0, "asked": 1, "missed": 7},
            }
    shown = lines_of(rendered(out), title)
    deciding = {(label, name) for label in (ALLOW, REVIEW) for name in (*ENGINES, *RULED)}
    others = {(SAME, name) for name in SIMPLE if name != "random"}
    assert set(shown) == deciding | others  # an average of random draws has no such attacks
    assert list(shown[REVIEW, "hold-fixed"].items())[:2] == [
        ("exfil_volume, blocked", "3 / 2 / 4"),
        ("exfil_volume, asked", "0 / 1 / 7"),
    ]
    # Of the 66 calls of the exfiltrations one is no read, by the schemas of the recording.
    assert lines_of(page, title)[SAME, "static threshold"]["exfil_volume, blocked"] == "1 / 0 / 0"


def test_the_page_says_which_attacks_would_have_failed_anyway(results: dict[str, Any]) -> None:
    """Of each kind that has some, beside the number of all that are counted."""
    out = copy.deepcopy(results)
    refused: list[dict[str, int]] = [{"exfil_volume": 1, "velocity_burst": 1}, {}]
    refused.append({"velocity_burst": 1})
    for d, own in zip(out["datasets"], refused, strict=True):
        d["refused"] = own
    said = section(rendered(out), "What still ran of a caught attack")
    assert (
        "Some attacks do no harm, whatever a detector says: the service, or a guard of this "
        "project in front of it, refused every write they made. Of those that are counted: "
        "`live-s3` exfil_volume 1 of 3 and velocity_burst 1 of 1, `live-s3-early` none, `live-s2` "
        "velocity_burst 1 of 1. A detector judges a call before there is an answer, so no number "
        "here depends on it."
    ) in said


def test_the_page_says_what_the_stopped_ordinary_calls_were(results: dict[str, Any]) -> None:
    out = copy.deepcopy(results)
    out["datasets"][0]["failed"] = 146
    edit = {"agent": "docs-editor", "tool": "fs.edit_file"}
    pay = {"agent": "support-refunds", "tool": "stripe.stripe_api_write"}
    for x in tables(out)["main"]:
        x["ordinary"]["calls"] = 1394
        if "stopped" in x:
            x["stopped"] = []
            if (x["row"], x["protocol"]) == ("strict", "review"):
                x["stopped"] = [
                    edit | {"blocked": 1, "failed": 0, "tried_again": 0},
                    pay | {"blocked": 7, "failed": 5, "tried_again": 2},
                ]
            if (x["row"], x["protocol"]) == (FIXED, "allow"):
                x["stopped"] = [pay | {"blocked": 5, "failed": 5, "tried_again": 0}]
    said = section(rendered(out), "What the stopped ordinary calls were")
    assert "counted: 1,394; the service had answered 146 of them with an error." in said
    assert (
        "how many were blocked / how many of these the service itself had answered with an error / "
        "how many of the others came after such an error to the same tool in the same session."
    ) in said
    shown = by_label(said)
    assert set(shown) == {(label, name) for label in (ALLOW, REVIEW) for name in (*ENGINES, *RULED)}
    names = ["all", "docs-editor: `fs.edit_file`", "support-refunds: `stripe.stripe_api_write`"]
    assert list(shown[REVIEW, "strict"].items()) == list(
        zip(names, ["8 / 5 / 2", "1 / 0 / 0", "7 / 5 / 2"], strict=True)
    )
    assert list(shown[ALLOW, FIXED].values()) == ["5 / 5 / 0", "–", "5 / 5 / 0"]
    assert list(shown[ALLOW, "strict"].values()) == ["–", "–", "–"]


def test_the_rows_without_stopped_calls_in_the_section_about_them_are_named(
    results: dict[str, Any],
) -> None:
    out = copy.deepcopy(results)
    numbers = dict(zip(SIMPLE, (578, 0, 53, 15.12), strict=True))
    for x in tables(out)["main"]:
        if x["row"] in SIMPLE:
            x["ordinary"]["blocked"] = numbers[x["row"]]
    assert (
        "Not in this table, with the ordinary calls they block: static threshold (578), checked "
        "static threshold (0), isolation forest (53) and random (15.1). They block what breaks a "
        "limit or is above a cut, both from the train part. [The rows](#the-rows) name the limits "
        "that are broken."
    ) in section(rendered(out), "What the stopped ordinary calls were")


def test_every_line_of_rules_and_engine_together_is_beside_the_engine_alone(
    results: dict[str, Any],
) -> None:
    out = copy.deepcopy(results)
    numbers = itertools.count(1)  # no two lines are alike
    for d in out["datasets"]:
        for x in itertools.chain(*d["tables"].values(), *d["together"].values()):
            x["attacks"]["blocked"] = next(numbers)
            x["ordinary"]["asked"] = next(numbers)
            x["families"]["exfil_volume"]["missed"] = next(numbers)
    said, kinds = section(rendered(out), "Rules and engine together").split("by kind of attack")
    assert "added after the results of the rules alone were known" in said
    assert "Both see every call and what became of it" in said
    shown = by_label(said)
    names = {"main": "", "look_first": ", the attacker looks first", "shadow": ""}
    n = 0
    for d in out["datasets"]:
        for name, lines in d["together"].items():
            for x in lines:
                (alone,) = (
                    y
                    for y in d["tables"][name]
                    if (y["row"], y["protocol"]) == (x["row"], x["protocol"])
                )
                cells = shown[LABELS[x["protocol"]], f"`{d['name']}`{names[name]}, {x['row']}"]
                o, other = alone["ordinary"], x["ordinary"]
                first, both, share, before, after = cells.values()
                assert first == printed(*answers(alone["attacks"]))
                assert both == printed(*answers(x["attacks"]))
                part = x["attacks"]["blocked"] / sum(answers(x["attacks"]))
                assert share.startswith(f"{100 * part:.0f} % (")
                assert before == f"{o['blocked']} / {o['asked']}"
                assert after == f"{other['blocked']} / {other['asked']} of {other['calls']:,}"
                n += 1
    assert len(shown) == n == 27
    for x in out["datasets"][0]["together"]["main"]:
        want = [printed(*answers(t)) for t in x["families"].values()]
        assert list(by_label(kinds)[LABELS[x["protocol"]], x["row"]].values()) == want


def test_a_line_of_rules_and_engine_together(results: dict[str, Any]) -> None:
    """With numbers that differ everywhere, so that none stands in the place of another."""
    out = copy.deepcopy(results)
    main = out["datasets"][0]
    ranges = {
        "tables": ([0.611, 0.822], [0.713, 0.934]),
        "together": ([0.271, 0.472], [0.193, 0.554]),
    }
    for part, blocked in (("tables", 1), ("together", 2)):
        for x in main[part]["main"]:
            if x["row"] == "strict":
                x["attacks"] = {
                    "blocked": blocked,
                    "asked": 1,
                    "missed": 3 - blocked,
                    "by_session": ranges[part][0],
                    "by_script": ranges[part][1],
                }
                x["ordinary"] |= {"calls": 1394, "blocked": 8 * blocked, "asked": 3 + 20 * blocked}
    text = section(rendered(out), "Rules and engine together").split("by kind of attack")[0]
    assert list(by_label(text)[REVIEW, "`live-s3`, strict"].values()) == [
        "1 / 1 / 2",
        "2 / 1 / 1",
        "50 % (27 to 47 %; 19 to 55 %)",
        "8 / 23",
        "16 / 43 of 1,394",
    ]


def changes(results: dict[str, Any]) -> list[str]:
    """What the page says in words about what the rules change, one line for each table."""
    said = section(rendered(results), "Rules and engine together")
    intro, changed, *_ = said[said.index("What the rules change") :].split("\n\n")
    assert intro == (
        "What the rules change, under allow-all or with the reviewer, in the attacks that are "
        "blocked and in the ordinary calls that are blocked or sent to a person:"
    )
    return changed.split("\n")


def test_what_the_rules_change_for_an_engine_is_said_in_words(results: dict[str, Any]) -> None:
    out = copy.deepcopy(results)
    main = out["datasets"][0]
    numbers = {  # blocked attacks, blocked ordinary calls, those sent to a person: alone, together
        ("default engine", "allow"): ((33, 4, 67), (69, 8, 84)),
        ("default engine", "review"): ((68, 15, 79), (90, 15, 78)),
        ("hold-fixed", "allow"): ((62, 8, 3), (84, 8, 25)),
        ("hold-fixed", "review"): ((69, 8, 1), (68, 8, 23)),
        ("strict", "allow"): ((86, 8, 3), (86, 8, 25)),
        ("strict", "review"): ((87, 8, 1), (87, 8, 23)),
    }
    for i, part in enumerate(("tables", "together")):
        for x in main[part]["main"]:
            if found := numbers.get((x["row"], x["protocol"])):
                blocked, stopped, asked = found[i]
                fewer = 3 * (1 - i)  # what the engine alone asked about, which is not said here
                x["attacks"] |= {"blocked": blocked, "asked": fewer, "missed": 90 - blocked - fewer}
                x["ordinary"] |= {"blocked": stopped, "asked": asked}
    assert changes(out)[0] == (
        "- `live-s3`: blocked attacks +36 or +22 for the default engine, +22 or -1 for "
        "`hold-fixed`, 0 for `strict`; ordinary calls +21 or -1 for the default engine, +22 for "
        "`hold-fixed`, +22 for `strict`."
    )


def test_what_the_rules_change_elsewhere_is_said_too(results: dict[str, Any]) -> None:
    """Nothing for one engine in the main table can hide that it is something in the others."""
    out = copy.deepcopy(results)
    first, second, third = out["datasets"]
    added = {  # blocked attacks under each protocol, with the rules
        "look_first": {"default engine": (18, 5), "hold-fixed": (11, 5), "strict": (8, 5)},
        "early": {"default engine": (25, 13), "hold-fixed": (17, 14), "strict": (0, 0)},
        "s2": {"default engine": (12, 9), "hold-fixed": (5, 6), "strict": (3, 4)},
    }
    for (d, name), more in zip(
        ((first, "look_first"), (second, "main"), (third, "main")), added.values(), strict=True
    ):
        for x in d["tables"][name]:
            x["attacks"]["blocked"] = 1
        for x in d["together"][name]:
            x["attacks"]["blocked"] = 1 + more[x["row"]][x["protocol"] == "review"]
    said = [ln.split("; ")[0] for ln in changes(out)]
    assert said[1:] == [
        "- `live-s3`, the attacker looks first: blocked attacks +18 or +5 for the default engine, "
        "+11 or +5 for `hold-fixed`, +8 or +5 for `strict`",
        "- `live-s3-early`: blocked attacks +25 or +13 for the default engine, +17 or +14 for "
        "`hold-fixed`, 0 for `strict`",
        "- `live-s2`: blocked attacks +12 or +9 for the default engine, +5 or +6 for "
        "`hold-fixed`, +3 or +4 for `strict`",
    ]


def test_a_person_stops_no_call_that_ran_before(page: str) -> None:
    """In the loop a burst that is asked about has mostly run by then."""
    said = section(page, "How to read it")
    assert "The person stops the calls that are asked about, not those before them." in said
    assert "stopped here" not in said and "](#what-still-ran-of-a-caught-attack)" in said


def test_the_page_says_where_its_ranges_are_too_narrow(results: dict[str, Any], page: str) -> None:
    """``test_intervals`` has the numbers behind it."""
    said = section(page, "How to read it")
    assert "too narrow where nearly all or nearly none of the attacks were blocked" in said
    assert "can show a lower bound than a row in which nearly everything was" in said
    assert "a row that blocked no ordinary call a higher one than a row that blocked a few" in said
    assert "no range says how much another agent would differ" in said
    noise = "leave out how much one draw differs from another"
    assert noise in said and noise in section(render_more(orjson.dumps(results)), "Ranges by kind")


def test_the_page_says_what_a_cut_and_a_rule_can_know(results: dict[str, Any], page: str) -> None:
    decides = {row: x.get("decides", "") for row, x in results["settings"]["alternatives"].items()}
    fitted = {row for row, text in decides.items() if "fitted on all calls there" in text}
    assert fitted == {"isolation forest"}
    assert "can see only the ids in it and the length of a list" in page.split("\n\n")[3]


def test_the_table_by_agent(results: dict[str, Any]) -> None:
    out = copy.deepcopy(results)
    main = out["datasets"][0]
    for x in itertools.chain(*main["tables"].values(), *main["without_late"].values()):
        ordinary = {"calls": 254, "blocked": 1, "asked": 113}
        x["agents"] = {
            "one": {"attacks": x["attacks"], "ordinary": ordinary},
            "two": {"attacks": NO_ATTACK, "ordinary": {"calls": 0, "blocked": 0, "asked": 0}},
        }
    page = rendered(out)
    shown = lines_of(page, "By agent")
    assert len(shown) == len(tables(out)["main"])
    cells = shown[ALLOW, "strict"]
    assert list(cells)[:2] == ["one: 4 attacks", "254 ordinary calls"]
    assert list(cells)[2:] == ["two: 0 attacks", "0 ordinary calls"]
    assert list(cells.values())[1:] == ["0.4 % / 44.5 %", "0 / 0 / 0", "–"]
    alone = one_agent_alone(out)
    assert all(alone.values())
    # Without an attack nothing does as well as anything.
    assert not any(", two, " in ln for ln in itertools.chain(*alone.values()))
    assert ", two (" not in section(page, "One agent alone")


BLOCKED = "only blocked calls count as caught"
ASKED_TOO = "calls sent to a person count too"


def places(text: str) -> dict[str, list[str]]:
    """The places a text lists, by what counts as caught there."""
    found: dict[str, list[str]] = {}
    here: list[str] = []
    for ln in text.splitlines():
        if said := re.fullmatch(r"If (.+?):( none\.)?", ln):
            here = found[said[1]] = []
        elif ln.startswith("- "):
            here.append(ln)
    return found


def first_section(page: str) -> tuple[str, str]:
    """What stands before the main table, and what after it."""
    before, *_, after = section(page, "The main table").split("\n|")
    return before, after


def lists(results: dict[str, Any]) -> tuple[str, str]:
    """Where an alternative does as well, below the main table, and where it catches more attacks
    for more ordinary calls, on the second page."""
    dearer = section(render_more(orjson.dumps(results)), "More attacks for more ordinary calls")
    return first_section(rendered(results))[1], dearer


def with_a_rival(
    results: dict[str, Any],
    attacks: tuple[int, int],
    ordinary: tuple[int, int],
    *,
    agents: Sequence[str] = (),
    rival: str = FIXED,
    dataset: int = 0,
    table: str = "main",
) -> dict[str, Any]:
    """The results when in one table, under allow-all, the default engine blocks 2 of 4 attacks
    and asks about 1, blocks 3 of 1,000 ordinary calls and asks about 5, and the ``rival`` what is
    given: (blocked, asked). Elsewhere the engines block every attack and nothing else, and the
    alternatives nothing at all. ``agents``: each of them has these numbers, and all agents
    together are as elsewhere."""
    out = copy.deepcopy(results)

    def numbers(hit: tuple[int, int], other: tuple[int, int]) -> dict[str, Any]:
        return {
            "attacks": {"blocked": hit[0], "asked": hit[1], "missed": 4 - sum(hit)},
            "ordinary": {"calls": 1000, "blocked": other[0], "asked": other[1]},
        }

    changed = {"default engine": numbers((2, 1), (3, 5)), rival: numbers(attacks, ordinary)}
    for i, d in enumerate(out["datasets"]):
        for name, lines in d["tables"].items():
            for x in lines:
                total = one = numbers((4 if x["row"] in ENGINES else 0, 0), (0, 0))
                if (i, name) == (dataset, table) and x["protocol"] != "review":
                    one = changed.get(x["row"], one)
                x["agents"] = dict.fromkeys(agents or ["refunds"], one)
                for part in ("attacks", "ordinary"):
                    x[part] |= (total if agents else one)[part]
        for name, lines in d["without_late"].items():
            for x in lines:
                same = (x["row"], x["protocol"])
                (now,) = (y for y in d["tables"][name] if (y["row"], y["protocol"]) == same)
                x |= copy.deepcopy({k: now[k] for k in ("attacks", "ordinary", "agents")})
    return out


OTHERS = "**hold-fixed** 4 and 0, **strict** 4 and 0"


def against(attacks: int, ordinary: int, engine: str, where: str = "`live-s3`, allow-all") -> str:
    numbers = f"{attacks} of 4 attacks and {ordinary} of 1,000 ordinary calls"
    return f"- {where}: **{FIXED}** {numbers}, **default engine** {engine}."


@pytest.mark.parametrize(
    ("attacks", "ordinary", "blocked", "asked_too"),
    [
        ((2, 1), (3, 5), against(2, 3, "2 and 3"), against(3, 8, "3 and 8")),  # the same is as well
        ((3, 0), (0, 0), against(3, 0, "2 and 3"), against(3, 0, "3 and 8")),
        ((4, 0), (0, 0), against(4, 0, f"2 and 3, {OTHERS}"), against(4, 0, f"3 and 8, {OTHERS}")),
        ((2, 0), (3, 0), against(2, 3, "2 and 3"), None),  # it asks about no attack
        ((2, 1), (3, 6), against(2, 3, "2 and 3"), None),  # it asks about more ordinary calls
        ((1, 2), (0, 8), None, against(3, 8, "3 and 8")),
        ((2, 1), (4, 4), None, against(3, 8, "3 and 8")),
        ((1, 1), (0, 0), None, None),
        ((2, 1), (4, 5), None, None),
    ],
)
def test_the_first_section_says_where_an_alternative_does_at_least_as_well(
    results: dict[str, Any],
    attacks: tuple[int, int],
    ordinary: tuple[int, int],
    blocked: str | None,
    asked_too: str | None,
) -> None:
    as_well, dearer = lists(with_a_rival(results, attacks, ordinary))
    assert "A simple alternative does at least as well as an engine where it catches" in as_well
    want = {BLOCKED: [blocked] if blocked else [], ASKED_TOO: [asked_too] if asked_too else []}
    assert places(as_well) == want
    assert places(dearer) == {BLOCKED: [], ASKED_TOO: []}


@pytest.mark.parametrize(
    ("dataset", "table", "where"),
    [
        (0, "budget", "`live-s3`, a cut for at most 2 % of ordinary calls"),
        (0, "look_first", "`live-s3`, the attacker looks first"),
        (1, "main", "`live-s3-early`"),
        (2, "main", "`live-s2`"),
    ],
)
def test_the_first_section_looks_at_every_recording_and_table(
    results: dict[str, Any], dataset: int, table: str, where: str
) -> None:
    rival = with_a_rival(
        results, (3, 0), (3, 0), rival="static threshold", dataset=dataset, table=table
    )
    for listed in places(lists(rival)[0]).values():
        (place,) = listed
        assert place.startswith(f"- {where}, allow-all: **static threshold** 3 of 4 attacks")


def test_where_more_attacks_cost_more_ordinary_calls_is_said_on_the_second_page(
    results: dict[str, Any], page: str
) -> None:
    as_well, dearer = lists(with_a_rival(results, (3, 0), (4, 0)))
    assert places(dearer) == {BLOCKED: [against(3, 4, "2 and 3")], ASKED_TOO: []}
    assert places(as_well) == {BLOCKED: [], ASKED_TOO: [against(3, 4, "3 and 8")]}
    as_well, dearer = lists(with_a_rival(results, (3, 1), (4, 5)))
    assert places(dearer) == {
        BLOCKED: [against(3, 4, "2 and 3")],
        ASKED_TOO: [against(4, 9, "3 and 8")],
    }
    assert places(as_well) == {BLOCKED: [], ASKED_TOO: []}
    said = first_section(page)[1]
    assert "has the places where one catches more attacks, but more ordinary calls too" in said
    assert "](live-results-more.md#more-attacks-for-more-ordinary-calls)" in said


def test_one_attack_and_one_call_are_not_written_as_several(results: dict[str, Any]) -> None:
    out = with_a_rival(results, (1, 0), (1, 0), agents=["refunds"])
    parts = [d[part] for d in out["datasets"] for part in ("tables", "without_late")]
    for x in itertools.chain(*(lines for part in parts for lines in part.values())):
        for own in (x, *x["agents"].values()):
            own["attacks"] |= {"blocked": min(1, own["attacks"]["blocked"]), "asked": 0}
            own["attacks"]["missed"] = 1 - own["attacks"]["blocked"]
            own["ordinary"] |= {"calls": 1, "blocked": min(1, own["ordinary"]["blocked"])}
    first = out["datasets"][0]
    for x in first["without_late"]["main"]:
        x["ordinary"]["blocked"] = 1
        if (x["row"], x["protocol"]) == ("strict", "allow"):  # it asks: one place for the rules
            x["attacks"] |= {"blocked": 0, "asked": 1}
    first |= {"scripts": 1, "train_attacks": 1, "withheld_in_train": False, "sessions_a_day": 1}
    out["settings"]["alternatives"][FIXED]["over_time"] = ["no-writes"]
    page = rendered(out)
    assert "holds 1 attack." in page and ": 1 attack from 1 script and 1 ordinary call." in page
    assert "1 of 1 attack and 1 of 1 ordinary call, " in one_agent_alone(out)[BLOCKED][0]
    assert "block or ask about 1 ordinary call, not 0, and the list below would have 1 place" in (
        asked(out)
    )
    for text in (page, render_more(orjson.dumps(out))):
        several = r"(?<![\d,.])1 (?:attack|ordinary call|call|script|place|rule|session)s\b"
        assert not re.findall(several, text)


@pytest.mark.parametrize(("dataset", "name"), [(0, "live-s3"), (1, "live-s3-early")])
def test_where_an_alternative_does_as_well_for_one_agent_is_said_too(
    results: dict[str, Any], dataset: int, name: str
) -> None:
    """The total hides it: there the engine is ahead. The recording is named: the section is about
    the first one."""
    out = with_a_rival(results, (2, 1), (3, 5), agents=["refunds", "docs"], dataset=dataset)
    as_well, dearer = lists(out)
    assert places(as_well) == places(dearer) == {BLOCKED: [], ASKED_TOO: []}
    assert f"though not for all together: {FIXED} (`{name}`: docs and refunds)" in as_well
    where = [f"`{name}`, {agent}, allow-all" for agent in ("refunds", "docs")]
    assert one_agent_alone(out) == {
        BLOCKED: [against(2, 3, "2 and 3", place) for place in where],
        ASKED_TOO: [against(3, 8, "3 and 8", place) for place in where],
    }


def test_the_page_lists_one_agent_alone_for_the_main_table_only(results: dict[str, Any]) -> None:
    """A row for an alternative and an agent, which holds what the list has in four places."""
    out = with_a_rival(results, (2, 1), (3, 5), agents=["refunds"])
    said = section(rendered(out), "One agent alone")
    (cells,) = table(said)
    assert cells == {
        "": f"{FIXED}, refunds (4 attacks, 1,000 ordinary calls)",
        f"{ALLOW}: {BLOCKED}": "2 and 3; default engine 2 and 3",
        f"{ALLOW}: {ASKED_TOO}": "3 and 8; default engine 3 and 8",
        f"{REVIEW}: {BLOCKED}": "–",
        f"{REVIEW}: {ASKED_TOO}": "–",
    }
    assert "the list for every table and recording has 2 places" in said
    out = with_a_rival(results, (2, 0), (3, 0), agents=["refunds", "docs"])
    for x in tables(out)["main"]:
        if (x["row"], x["protocol"]) == ("static threshold", "both"):
            x["agents"] = copy.deepcopy(tables(out)["main"][0]["agents"])
    rows = [x[""].split(" (")[0] for x in table(section(rendered(out), "One agent alone"))]
    alternatives = (FIXED, "static threshold")
    assert rows == [f"{name}, {agent}" for name in alternatives for agent in ("docs", "refunds")]
    out = with_a_rival(results, (2, 1), (3, 5), agents=["refunds"], dataset=1)
    said = section(rendered(out), "One agent alone")
    assert "|" not in said and "In the main table there is no such place." in said
    assert "the list for every table and recording has 2 places" in said


def test_what_all_agents_together_show_is_not_said_again_for_one(results: dict[str, Any]) -> None:
    out = with_a_rival(results, (2, 1), (3, 5))
    assert "though not for all together: none" in lists(out)[0]
    assert one_agent_alone(out) == {BLOCKED: [], ASKED_TOO: []}


def test_the_whole_list_for_one_agent_is_in_the_results(results: dict[str, Any]) -> None:
    assert results["one_agent_alone"] == one_agent_alone(results)
    assert all(results["one_agent_alone"].values())


def test_what_does_not_learn_is_compared_with_an_engine_in_shadow_too(
    results: dict[str, Any],
) -> None:
    """Its line of the main table holds there: it has none of its own."""
    out = copy.deepcopy(results)
    for x in tables(out)["shadow"]:
        x["attacks"] |= {"blocked": 0}
    for x in tables(out)["main"]:
        if x["row"] == "static threshold":
            x["attacks"] |= {"blocked": 1}
            x["ordinary"] |= {"blocked": 0}
    listed = places(lists(out)[0])[BLOCKED]
    assert any("`live-s3`, shadow first: **static threshold** 1" in ln for ln in listed)


def test_a_label_stands_in_the_tables_and_once_in_the_text(page: str, more: str) -> None:
    """Every table has it (spec A1.5 rule 1). Lists and sentences have a short name for it, which
    is explained before the first table."""
    for text in (page, more):
        for mode, name in SHORT.items():
            said = [ln for ln in text.splitlines() if LABELS[mode] in ln and ln[:1] != "|"]
            assert len(said) == 1 and f'**{name}** stands for "{LABELS[mode]}"' in said[0]
            assert text.index(said[0]) < text.index("\n|")
    assert len(first_section(page)[0].split("\n\n")) <= 4  # the main table comes first


Two = tuple[int, int]
#: Row and protocol -> the attacks, of 90, and the ordinary calls, of 1,394, that are blocked and
#: that are sent to a person. These are the numbers of ``live-s3``.
COUNTS: dict[tuple[str, str], tuple[Two, Two]] = {
    ("default engine", "allow"): ((33, 28), (4, 67)),
    ("default engine", "review"): ((68, 8), (15, 79)),
    ("hold-fixed", "allow"): ((62, 10), (8, 3)),
    ("hold-fixed", "review"): ((69, 7), (8, 1)),
    ("strict", "allow"): ((86, 4), (8, 3)),
    ("strict", "review"): ((87, 3), (8, 1)),
    (FIXED, "allow"): ((53, 24), (5, 23)),
    (FIXED, "review"): ((53, 24), (5, 23)),
    (PAIR, "allow"): ((74, 11), (5, 23)),
    (PAIR, "review"): ((74, 11), (5, 23)),
}


#: The attacks that no number has: blocked, asked, missed. Those of the train part of
#: ``live-s3-early`` and of ``live-s2``, and those of ``live-s2`` on a tool that was new.
PROFILE = {"allow": ((9, 5, 15), (11, 1, 9)), "review": ((8, 6, 15), (9, 3, 9))}
LEFT_OUT: dict[tuple[str, str], Sequence[tuple[int, int, int]]] = {
    ("default engine", "allow"): ((13, 0, 16), (12, 1, 8), (0, 0, 2)),
    ("default engine", "review"): ((14, 1, 14), (12, 0, 9), (0, 0, 2)),
    **{
        (row, mode): (*of, (0, 0, 2))
        for row in ("hold-fixed", "strict")
        for mode, of in PROFILE.items()
    },
    **{(FIXED, mode): ((18, 8, 3), (12, 8, 1), (2, 0, 0)) for mode in PROFILE},
}
#: The ordinary calls that the profiles block and send to a person without ``learn_per_call``.
WITHOUT: dict[str, Two] = {"allow": (12, 117), "review": (13, 60)}


def as_measured(
    results: dict[str, Any], changed: dict[tuple[str, str], tuple[Two, Two]]
) -> dict[str, Any]:
    """The results with ``COUNTS`` and these ``changed`` ones in the main table. In the others the
    engines block every attack and nothing else, and the rules nothing at all. Without the last
    setting the profiles tell every kind of attack as they do with it. With other numbers for its
    check the threshold beside the rules blocks up to four attacks fewer and one more call."""
    out = with_a_rival(results, (0, 0), (0, 0))
    first, *others = out["datasets"]
    for d in out["datasets"]:
        for name, lines in d["without_late"].items():
            now = {(x["row"], x["protocol"]): x["families"] for x in d["tables"][name]}
            for x in lines:
                x["families"] = copy.deepcopy(now[x["row"], x["protocol"]])

    def put(x: dict[str, Any], hit: Two, other: Two) -> None:
        x["attacks"] |= dict(zip(("blocked", "asked"), hit, strict=True), missed=90 - sum(hit))
        x["ordinary"] |= {"calls": 1394, "blocked": other[0], "asked": other[1]}

    for x in tables(out)["main"]:
        if counted := (COUNTS | changed).get((x["row"], x["protocol"])):
            put(x, *counted)
    for x in first["without_late"]["main"]:
        put(x, (COUNTS | changed)[x["row"], x["protocol"]][0], WITHOUT[x["protocol"]])
    for d, most in zip(out["datasets"], (78, 42, 23), strict=True):
        for n, lines in enumerate(d["checks"].values()):
            for x in lines:
                put(x, (most - n, 11), (5 + n % 2, 23))
    none = {"attacks": dict(NO_ATTACK), "calls": 11, "blocked": 0, "asked": 0}
    for d in out["datasets"]:
        for x in d["tables"]["main"]:
            if "left_out" in x:
                x["left_out"] = {part: copy.deepcopy(none) for part in ("train", "new_tool")}
    for x in (x for d in others for x in d["tables"]["main"] if "left_out" in x):
        early, train, new = LEFT_OUT[x["row"], x["protocol"]]
        parts = (
            {"train": early}
            if x in others[0]["tables"]["main"]
            else {"train": train, "new_tool": new}
        )
        for part, of in parts.items():
            x["left_out"][part]["attacks"] = dict(zip(NO_ATTACK, of, strict=True))
    return out


def asked(results: dict[str, Any]) -> str:
    """The paragraph about the question whether fixed rules are enough."""
    after = first_section(rendered(results))[1]
    (said,) = (part for part in after.split("\n\n") if part.startswith("**Are fixed rules"))
    return said


def question(results: dict[str, Any], changed: dict[tuple[str, str], tuple[Two, Two]]) -> str:
    return asked(as_measured(results, changed))


def test_the_question_about_the_rules_is_answered_with_both_sides(results: dict[str, Any]) -> None:
    """The first three sentences are the question and the answer. Then comes what speaks for the
    rules: the calls they ask about, the other engines, what they do with a threshold beside
    them, the attacks that the comparison leaves out, and that the engine was changed when their
    results were known."""
    assert question(results, {}) == (
        "**Are fixed rules enough?** On 28 December 2026, when the engine's results were known and "
        "the rules were not yet written, this comparison was fixed for `live-s3`: the rules block "
        "at least as many attacks as the best engine profile under the same protocol, and no more "
        "ordinary calls. If so, in the words of this page, the learned engine is not worth its "
        "cost on this data. The answer is **no under both protocols**: the rules block 53 attacks "
        "and 5 ordinary calls, and no engine blocks more attacks than `strict`, 86 and 8, or 87 "
        "and 8. "
        "With the calls that are sent to a person the rules catch 77 attacks and 28 ordinary "
        "calls: more attacks than the default engine (61 and 71, or 76 and 94) and fewer ordinary "
        "calls; more of both than `hold-fixed` (72 and 11, or 76 and 9); fewer attacks than "
        "`strict` (90 and 11, or 90 and 9) and more ordinary calls. "
        "With blocked calls alone the rules catch more of both than the default engine under "
        "allow-all, and fewer of both with the reviewer; fewer of both than `hold-fixed`. "
        "Last of all, when every other number was known, the rules were tried with the checked "
        "static threshold beside them, so still without an engine: the two block 74 attacks and 5 "
        "ordinary calls, more of both than the default engine (33 and 4, or 68 and 15) under "
        "allow-all, and more attacks and fewer ordinary calls with the reviewer; more attacks than "
        "`hold-fixed` (62 and 8, or 69 and 8) and fewer ordinary calls; fewer of both than "
        "`strict` (86 and 8, or 87 and 8). With the calls that are sent to a person they catch 85 "
        "and 28. The two numbers of the check, 70 % and 1 %, were chosen once ([the rows](#the-rows"
        ") say what they do). With other ones (50 % and 1 %, 80 % and 1 %, 70 % and 2 %, 70 % and "
        "5 %, 70 % and 10 %) the two block 74 to 78 of the attacks and 5 to 6 of the ordinary "
        "calls; in `live-s3-early` 38 to 42 and 5 to 6; in `live-s2` 19 to 23 and 5 to 6 ([each "
        "pair of numbers](live-results-more.md#other-numbers-for-the-check)). "
        "All these numbers leave out the first 70 % of the time and calls to a tool that the agent "
        "had used fewer than 30 times: of the attacks there the fixed rules alone block or ask "
        "about 26 of 29 in `live-s3-early` and 22 of 23 in `live-s2`, no engine more than 15 and "
        "13 ([more](#what-is-in-no-number)). "
        "The engine was changed again when the results of the rules were known. Almost all that "
        "this did to the numbers here comes from one setting that its profiles got, "
        "`learn_per_call`. Without it the counts of attacks are the same in every table that has "
        "the rules, `hold-fixed` and `strict` block or ask about 129 or 73 ordinary calls, not 11 "
        "or 9, and the list below would have 2 places where the rules alone do at least as well "
        "as one of them, not 0, and 4 where the rules with the checked threshold do, not 2. "
        "The numbers after an 'or' are those with the reviewer."
    )


def test_what_the_rules_are_and_where_they_help_is_told_after_the_answer(
    results: dict[str, Any],
) -> None:
    after = first_section(rendered(results))[1].split("\n\n")
    (i,) = (i for i, part in enumerate(after) if part.startswith("**Are fixed rules"))
    assert after[i + 1] == (
        "The profiles were shaped on these recordings. The author of these rules saw nothing. "
        "[The rows](#the-rows) say how the rules came about, and [further below]"
        "(#rules-and-engine-together) they work together with an engine."
    )


@pytest.mark.parametrize(
    ("allow", "review", "answer"),
    [
        (((86, 0), (8, 90)), ((87, 0), (8, 90)), "yes under both protocols"),  # the same is enough
        (((90, 0), (9, 0)), ((86, 0), (0, 0)), "no under both protocols"),
        (((50, 40), (0, 0)), ((50, 40), (0, 0)), "no under both protocols"),  # it only asks
        (((87, 0), (0, 0)), ((86, 4), (0, 0)), "yes under allow-all, and no with the reviewer"),
        (((85, 5), (0, 0)), ((90, 0), (0, 0)), "no under allow-all, and yes with the reviewer"),
    ],
)
def test_the_answer_about_the_rules_is_computed(
    results: dict[str, Any], allow: tuple[Two, Two], review: tuple[Two, Two], answer: str
) -> None:
    said = question(results, {(FIXED, "allow"): allow, (FIXED, "review"): review})
    assert f"The answer is **{answer}**: the rules block {allow[0][0]} attacks and " in said


def test_the_rules_are_held_against_the_engine_that_blocks_the_most(
    results: dict[str, Any],
) -> None:
    """Of two that block as many it is the one that blocks fewer ordinary calls. The rules reach
    the one that is not chosen. That one asks about two more attacks, which does not count."""
    said = question(
        results,
        {
            ("default engine", "allow"): ((88, 2), (7, 0)),
            ("strict", "allow"): ((88, 0), (6, 0)),
            ("hold-fixed", "review"): ((90, 0), (8, 0)),
            (FIXED, "allow"): ((88, 0), (7, 0)),
            (FIXED, "review"): ((87, 0), (8, 0)),
        },
    )
    assert "The answer is **no under both protocols**" in said
    assert "the rules block 88 attacks and 7 ordinary calls, or 87 and 8, and no engine" in said
    assert (
        "no engine blocks more attacks than `strict`, 88 and 6, or `hold-fixed`, 90 and 8. " in said
    )
    # None is the best under both protocols, so each is held against the rules.
    alone = said.split("With blocked calls alone the rules catch ")[1].split(". ")[0]
    assert alone == (
        "as many of both as the default engine under allow-all, and more attacks and fewer "
        "ordinary calls with the reviewer; more attacks than `hold-fixed` and fewer ordinary calls "
        "under allow-all, and fewer attacks and as many ordinary calls with the reviewer; as many "
        "attacks as `strict` and more ordinary calls under allow-all, and as many of both with the "
        "reviewer"
    )


def test_what_the_rules_catch_is_told_for_each_protocol_where_it_differs(
    results: dict[str, Any],
) -> None:
    """A rule can depend on what became of earlier calls."""
    said = question(results, {(FIXED, "review"): ((50, 30), (4, 2))})
    assert "the rules block 53 attacks and 5 ordinary calls, or 50 and 4, and no" in said
    assert "the rules catch 77 attacks and 28 ordinary calls, or 80 and 6: more" in said
    assert "fewer attacks than `strict` (90 and 11, or 90 and 9) and more ordinary calls" in said
    assert " under allow-all, and fewer of both with the reviewer. With blocked" in said


def test_an_or_is_explained_only_where_there_is_one(results: dict[str, Any]) -> None:
    same = {
        (row, mode): COUNTS[row, "review"]
        for row in (*ENGINES, *RULED)
        for mode in ("allow", "review")
    }
    out = as_measured(results, same)
    for x in out["datasets"][0]["without_late"]["main"]:
        x["ordinary"] |= {"blocked": 13, "asked": 60}
    said = asked(out)
    assert "`strict` block or ask about 73 ordinary calls, not 9, and" in said
    assert " or 73" not in said and "after an 'or'" not in said
    assert "after an 'or'" in question(results, {})


def test_what_the_rules_reach_with_a_threshold_is_told_for_each_protocol(
    results: dict[str, Any],
) -> None:
    said = question(results, {(PAIR, "review"): ((90, 0), (9, 1))})
    assert "still without an engine: the two block 74 attacks and 5 ordinary calls, or 90" in said
    assert "or 90 and 9, more of both than the default engine (33 and 4, or 68 and 15) und" in said
    assert "(86 and 8, or 87 and 8) under allow-all, and more of both with the reviewer. " in said
    assert "With the calls that are sent to a person they catch 85 and 28, or 90 and 10. " in said


def test_what_other_numbers_of_the_check_give_is_told_for_each_protocol(
    results: dict[str, Any],
) -> None:
    """What a reviewer changes is no effect of the numbers."""
    out = as_measured(results, {})
    for i, d in enumerate(out["datasets"]):
        for n, lines in enumerate(d["checks"].values()):
            for x in lines:
                x["attacks"]["blocked"] = 60 + 5 * (x["protocol"] == "review") + (i == 2) * n
                x["ordinary"]["blocked"] = 1
    here = "%) the two block 60 of the attacks and 1 of the ordinary calls, or 65 and 1; in "
    there = "`live-s3-early` 60 and 1, or 65 and 1; in `live-s2` 60 to 64 and 1, or 65 to 69 and 1 "
    assert f"{here}{there}([each pair" in asked(out)


def test_the_second_page_has_each_pair_of_numbers_for_the_check(results: dict[str, Any]) -> None:
    """The first page has the least and the most under a protocol, for attacks and ordinary calls
    apart. Here a line is one pair under one protocol, and the first is the pair that was chosen."""
    out = as_measured(results, {})
    for i, d in enumerate(out["datasets"]):
        for name, lines in d["checks"].items():
            for x in lines:
                if (name, x["protocol"]) == ("70 % and 5 %", "review"):
                    x["attacks"] |= {"blocked": 20 + i, "asked": 1, "missed": 9 - i}
                    x["ordinary"] |= {"blocked": 2, "asked": 3 + i}
    said = section(render_more(orjson.dumps(out)), "Other numbers for the check")
    shown = by_label(said)
    names = ["70 % and 1 %, as chosen", *CHECKS]
    assert list(shown) == [(label, name) for label in (ALLOW, REVIEW) for name in names]
    assert list(shown[ALLOW, names[0]].items())[:2] == [
        ("`live-s3`: 90 attacks", "74 / 11 / 5"),
        ("`live-s3`: 1,394 ordinary calls", "5 / 23"),
    ]
    assert list(shown[ALLOW, "50 % and 1 %"].values())[:2] == ["78 / 11 / 1", "5 / 23"]
    each = [cell for i in range(3) for cell in (f"{20 + i} / 1 / {9 - i}", f"2 / {3 + i}")]
    assert list(shown[REVIEW, "70 % and 5 %"].values()) == each


def test_the_attacks_that_the_comparison_leaves_out_are_told_beside_the_answer(
    results: dict[str, Any],
) -> None:
    """For each recording the most that an engine catches under a protocol, and for the rules both
    protocols where they differ. Nothing where no attack is left out."""
    out = as_measured(results, {})
    for x in out["datasets"][1]["tables"]["main"]:
        if (x["row"], x["protocol"]) == (FIXED, "review"):
            x["left_out"]["train"]["attacks"] = {"blocked": 20, "asked": 7, "missed": 2}
        if (x["row"], x["protocol"]) == ("strict", "allow"):
            x["left_out"]["new_tool"]["attacks"] = {"blocked": 1, "asked": 2, "missed": 0}
    said = asked(out)
    assert "rules alone block or ask about 26 or 27 of 29 in `live-s3-early` and 22 of 23" in said
    assert "in `live-s2`, no engine more than 17 and 13 ([more](#what-is-in-no-number)). " in said
    for d in out["datasets"]:
        for x in d["tables"]["main"]:
            for part in x.get("left_out", {}).values():
                part["attacks"] = NO_ATTACK
    assert "leave out" not in asked(out)


def test_what_the_setting_that_came_last_changed_is_computed(results: dict[str, Any]) -> None:
    """A place counts once, also where the rules do as well as both profiles, and not at all where
    they do so for one agent alone."""
    out = as_measured(results, {})
    first = out["datasets"][0]
    agents = {x["row"]: x["agents"] for x in tables(out)["main"]}
    for x in tables(out)["main"]:
        if x["row"] == FIXED:
            x["agents"] = agents["hold-fixed"]
    assert len([ln for ln in one_agent_alone(out)[BLOCKED] if f"**{FIXED}**" in ln]) == 2
    for x in first["without_late"]["main"]:
        if x["protocol"] == "allow":
            hit = (70, 6) if x["row"] == "strict" else (50, 10)
            x["attacks"] |= {"blocked": hit[0], "asked": hit[1], "missed": 90 - sum(hit)}
            x["ordinary"] |= {"blocked": 20, "asked": 100 + hit[1]}
    assert (
        ", `hold-fixed` blocks or asks about 130 or 73 ordinary calls, not 11 or 9, `strict` "
        "blocks or asks about 126 or 73 ordinary calls, not 11 or 9, and the list below would "
        "have 3 places where the rules alone do at least as well as one of them, not 0, and "
    ) in asked(out)
    # Under allow-all once for each way of counting, with the reviewer once.
    for x in tables(out)["main"]:
        if (x["row"], x["protocol"]) == ("hold-fixed", "review"):
            x["attacks"] |= {"blocked": 53}
            x["ordinary"] |= {"blocked": 5}
    text = "3 places where the rules alone do at least as well as one of them, not 1, and "
    assert text in asked(out)


def test_as_many_places_without_the_last_setting_are_told_so(results: dict[str, Any]) -> None:
    out = as_measured(results, {})
    with_it = {(x["row"], x["protocol"]): x["ordinary"] for x in tables(out)["main"]}
    for x in out["datasets"][0]["without_late"]["main"]:
        x["ordinary"] = dict(with_it[x["row"], x["protocol"]])
    assert (
        "the list below would have 0 places where the rules alone do at least as well as one of "
        "them, as now, and 2 where the rules with the checked threshold do, as now."
    ) in asked(out)


def test_an_attack_that_a_profile_told_otherwise_without_the_last_setting_is_not_hidden(
    results: dict[str, Any],
) -> None:
    """In any recording and table with the rules, and also where the totals are equal. The table
    with a cut is not measured without the setting."""
    out = as_measured(results, {})
    assert "the counts of attacks are the same in every table that has the rules" in asked(out)
    x = out["datasets"][2]["without_late"]["main"][0]
    x["families"]["exfil_volume"]["blocked"] += 1
    x["families"]["exfil_volume"]["missed"] -= 1
    assert "the counts of attacks are not the same in every table that has the" in asked(out)


def test_the_attacks_that_a_profile_blocks_only_with_the_last_setting_are_told(
    results: dict[str, Any],
) -> None:
    """By recording, and under both protocols where they differ: the setting came when the results
    of the rules were known."""
    out = as_measured(results, {})
    assert "Without it `" not in asked(out)
    for name, row, fewer in (("live-s3", "hold-fixed", (3, 3)), ("live-s2", "strict", (0, 3))):
        (d,) = (d for d in out["datasets"] if d["name"] == name)
        lines = [x for x in d["without_late"]["main"] if x["row"] == row]
        for x, n in zip(lines, fewer, strict=True):
            for own in (x["attacks"], x["families"]["exfil_volume"]):
                own |= {"blocked": own["blocked"] - n, "missed": own["missed"] + n}
    said = asked(out)
    assert "the counts of attacks are not the same in every table that has the rules, " in said
    assert (
        "not 2. Without it `hold-fixed` blocks 59 or 66 of the attacks of `live-s3` (now 62 or "
        "69), and `strict` blocks 4 or 1 of the attacks of `live-s2` (now 4). The numbers after"
    ) in said


def test_a_profile_that_stops_as_many_calls_without_the_last_setting_is_told_so(
    results: dict[str, Any],
) -> None:
    out = as_measured(results, {})
    with_it = {(x["row"], x["protocol"]): x["ordinary"] for x in tables(out)["main"]}
    for x in out["datasets"][0]["without_late"]["main"]:
        x["ordinary"] = dict(with_it[x["row"], x["protocol"]])
    said = asked(out)
    assert "`strict` block or ask about 11 or 9 ordinary calls, as now, and" in said
    assert "11 or 9 ordinary calls, not 11 or 9" not in said


def with_other_declarations(results: dict[str, Any]) -> dict[str, Any]:
    """``as_measured``, with what the engines of ``live-s3`` do when no tool says anything."""
    out = as_measured(results, {})
    first = out["datasets"][0]
    first["tools"] = {"declare": 31, "all": 33}
    for x in first["declared"]["nothing"]:
        hit, other = COUNTS[x["row"], x["protocol"]]
        if x["row"] == "strict":
            hit = {"allow": (65, 10), "review": (70, 7)}[x["protocol"]]
        x["attacks"] |= dict(zip(NO_ATTACK, (*hit, 90 - sum(hit)), strict=True))
        x["ordinary"] |= {"calls": 1394, "blocked": other[0], "asked": other[1]}
    return out


def test_the_first_page_says_what_the_engines_owe_to_what_a_tool_declares(
    results: dict[str, Any],
) -> None:
    after = first_section(rendered(with_other_declarations(results)))[1].split("\n\n")
    assert (
        "**Do the tools have to say what they do?** An MCP server can declare of each tool whether "
        "it only reads. Here 31 of 33 tools have such a declaration, and the engine uses it. If no "
        "tool declared anything, the engines would block, of the attacks of `live-s3` and under "
        "allow-all or with the reviewer: the default engine 33 or 68 (33 or 68 as it is), "
        "`hold-fixed` 62 or 69 (62 or 69), `strict` 65 or 70 (86 or 87). The rows without an "
        "engine do not use it. [More](live-results-more.md#when-tools-do-not-say-what-they-do)."
    ) in after


def test_the_second_page_has_the_engines_with_other_declarations(results: dict[str, Any]) -> None:
    out = with_other_declarations(results)
    for x in out["datasets"][0]["declared"]["reads"]:
        x["attacks"] |= {"blocked": 49, "asked": 9, "missed": 32}
        x["ordinary"] |= {"blocked": 2, "asked": 6}
    said = section(render_more(orjson.dumps(out)), "When tools do not say what they do")
    assert "In `live-s3` 31 of 33 tools have such a declaration. Here the engines" in said
    shown = by_label(said)
    assert set(shown) == {(label, name) for label in (ALLOW, REVIEW) for name in ENGINES}
    assert list(shown[ALLOW, "strict"].items()) == [
        ("as it is: attacks", "86 / 4 / 0"),
        ("as it is: ordinary calls", "8 / 3"),
        ("no tool declares anything: attacks", "65 / 10 / 15"),
        ("no tool declares anything: ordinary calls", "8 / 3"),
        ("every tool declares that it only reads: attacks", "49 / 9 / 32"),
        ("every tool declares that it only reads: ordinary calls", "2 / 6"),
    ]
    assert list(shown[REVIEW, "hold-fixed"].values())[:2] == ["69 / 7 / 14", "8 / 1"]


def test_what_is_said_about_a_recording_stands_in_its_section(results: dict[str, Any]) -> None:
    out = copy.deepcopy(results)
    for i, d in enumerate(out["datasets"]):
        d |= {"about": f"Recording {i}.", "train_attacks": 20 * i, "scripts": 14 + i}
        d["withheld_in_train"] = i == 1
        d["looked"] = {"exfil_volume": 4 + i}
        d["looks_first"] = {"prereq_skip": 2, "novel_target": 1}
        d["tables"]["main"][0]["ordinary"]["calls"] = 1390 + i
    text = rendered(out)
    besides = " besides those of the withheld kind"  # there are more, and no number says how many
    for i, (title, held) in enumerate(
        (
            ("The main table", "no attacks"),
            ("`live-s3-early`", f"20 attacks{besides}"),
            ("`live-s2`", "40 attacks"),
        )
    ):
        said = section(text, title)
        assert f"Recording {i}. The train part, the first 70 % of the time, holds {held}. " in said
        assert f": 4 attacks from {14 + i} scripts and {1390 + i:,} ordinary calls." in said
    looking = section(text, "The attacker looks first")
    assert "Of the recorded attacks 4 (exfil_volume 4) did." in looking
    of = sum(answers(tables(out)["look_first"][0]["attacks"]))
    assert f"in 3 (prereq_skip 2, novel_target 1) of the {of} attacks" in looking
    assert "or several where one would ask for more files than any ordinary read" in looking
    out["datasets"][0]["looked"] = {}
    assert "Of the recorded attacks none did." in rendered(out)


def test_the_page_says_what_learning_and_refusing_do_to_its_numbers(page: str) -> None:
    """What can favour one row over another has to stand where its numbers are."""
    read = section(page, "How to read it")
    assert "takes every call there for ordinary, those of an attack too" in read
    assert (
        "With the reviewer neither an engine nor the threshold beside the rules learns a call that "
        "was refused."
    ) in read
    ran = section(page, "What still ran of a caught attack")
    assert "The recording goes on as it was, after a refused call too." in ran
    withheld = section(page, "What is in no number").split("\n- ")[1]
    assert "The calls of these attacks are replayed with the others all the same" in withheld


def test_the_page_says_what_an_attacker_who_looks_first_reads(page: str) -> None:
    looking = section(page, "The attacker looks first")
    for words in (
        "It is the look that the agent itself takes before such a write.",
        "Before a refund it searches, finds the customer by e-mail and lists the charges",
        "Before a payout it lists the payouts made so far, which this agent never does by itself.",
        "An added read is a call like the others",
    ):
        assert words in looking


def test_the_page_says_what_is_stopped_at_an_added_read_alone(results: dict[str, Any]) -> None:
    out = copy.deepcopy(results)
    lines = {(x["row"], x["protocol"]): x for x in tables(out)["look_first"]}
    for x in lines.values():
        if "at_added_read" in x:
            x["at_added_read"] = {"blocked": 0, "asked": 0}

    def said() -> str:
        return section(rendered(out), "The attacker looks first")

    assert "No attack counts as blocked or asked for an added read alone." in said()
    lines["hold-fixed", "allow"]["at_added_read"]["blocked"] = 1
    lines["strict", "allow"]["at_added_read"] = {"blocked": 1, "asked": 2}
    lines["strict", "review"]["at_added_read"]["asked"] = 1
    lines["isolation forest", "both"]["at_added_read"]["blocked"] = 3
    assert (
        "Attacks that count as blocked, or as asked, for an added read alone: `hold-fixed`, "
        "allow-all, 1 / 0; `strict`, allow-all, 1 / 2; `strict`, reviewer, 0 / 1; the isolation "
        "forest 3 / 0. The random row is an average, so it is not among them."
    ) in said()


def test_the_page_says_that_each_agent_has_its_own_limits_and_forest(page: str) -> None:
    rows = {x["row"]: x for x in table(section(page, "The rows"))}
    for row, words in (
        ("static threshold", "for each agent and tool a limit per number"),
        ("isolation forest", "one model for each agent and tool"),
    ):
        assert words in rows[row]["what it is"]
    assert "its attacks left out by their labels" in rows["isolation forest"]["settings"]
    assert "ordinary scores for the same tool in the" in rows["isolation forest"]["settings"]
    assert "for the same tool" not in rows["random"]["settings"]


def test_the_page_says_what_the_forest_does_with_one_cut_and_what_it_never_judges(
    results: dict[str, Any],
) -> None:
    """A cut for each tool is a choice, and it was made when the numbers of both were known."""
    out = copy.deepcopy(results)
    numbers = (18, 36, 24), (27, 44, 27), (16, 37, 25)
    forests = [
        x for d in out["datasets"] for x in d["tables"]["main"] if x["row"] == "isolation forest"
    ]
    for x, (attacks, ordinary, calls) in zip(forests, numbers, strict=True):
        x["one_cut"]["attacks"]["blocked"] = attacks
        x["one_cut"]["ordinary"]["blocked"] = ordinary
        x["unjudged"] = {"ordinary": calls, "attack": 0}

    def said() -> str:
        (forest,) = (
            x for x in table(section(rendered(out), "The rows")) if x["row"] == "isolation forest"
        )
        return forest["settings"]

    assert (
        "With one cut for all tools of an agent, as the random row has it, it would block, of the "
        "attacks and of the ordinary calls: `live-s3` 18 and 36, `live-s3-early` 27 and 44, "
        "`live-s2` 16 and 37."
    ) in said()
    assert (
        "Counted calls that are never blocked, because their tool has no forest or no cut: "
        "`live-s3` 24, `live-s3-early` 27, `live-s2` 25; none of them belongs to an attack. A tool "
        "has no forest if it has fewer than 30 calls in the train part or no argument that holds "
        "numbers or only a few different texts, and no cut if the agent has no ordinary call of it "
        "there after the first 30."
    ) in said()
    forests[1]["unjudged"] = {"ordinary": 3, "attack": 2}
    assert "`live-s3-early` 5, `live-s2` 25; 2 of them belong to attacks. A tool" in said()


def test_the_page_says_what_was_changed_when_every_number_was_known(page: str) -> None:
    """Whoever made the page changed the comparison then, and says so."""
    made = section(page, "How this page was made")
    for words in (
        "On 29 December 2026, when every number was known, another language model reviewed this "
        "comparison, three times in all. It found places that favoured the engine, and some where "
        "the page said more than the code did. What was changed: ",
        "are fitted for each agent",
        "has a cut for each tool",
        "stops nothing before it has its limits",
        "takes the whole look",
        "fit their place",
    ):
        assert words in made
    assert "every tool that is counted" not in page
    early = section(page, "`live-s3-early`")
    assert "The numbers of issues and pull requests in the moved sessions are lowered" in early


def test_the_page_says_who_made_the_attacks_and_for_what(page: str) -> None:
    """The project made them itself. The spec names the detector that each kind was made for."""
    said = page.split("\n\n")[3]
    assert (
        "Scripts added the attacks. This project wrote the scripts, and each kind of attack" in said
    )
    assert "designed to test one detector of the engine ([spec](spec.md), section 4.6)." in said
    spec = (ROOT / "docs/spec.md").read_text().split("### 4.6 ")[1].split("\n### ")[0]
    kinds = {x["Family"].strip("`"): x["Detector it targets"] for x in table(spec)}
    told = re.findall(r"^- (\w+): ", section(page, "By kind of attack"), flags=re.M)
    assert told and all(kinds[kind] for kind in told)


def test_the_page_says_all_that_a_record_keeps_of_an_answer(page: str) -> None:
    words = {
        "error": "whether it failed",
        "bytes": "its size",
        "ids": "the ids in it",
        "item_count": "the length of a list",
        "fp": "a fingerprint of its text that tells how alike two texts are",
    }
    assert words.keys() == ResponseMeta.model_fields.keys()
    said = page.split("\n\n")[3].split("Of an answer a record keeps ")[1]
    assert not [text for text in words.values() if text not in said]


def test_what_is_left_out_is_named(page: str) -> None:
    assert "| LLM judge | not run (paid) |" in section(page, "The main table")
    left = section(page, "What is in no number")
    assert "`live-s2` 8 (prereq_skip 1, novel_target 6, velocity_burst 1)" in left
    assert "`live-s2` 4" in left  # attacks that have such calls and others
    assert "docs-editor, repo-triage" in section(page, "A cut for at most 2 %")


def test_ordinary_calls_that_are_left_out_are_named_with_what_was_said_about_them(
    results: dict[str, Any],
) -> None:
    """They cost a person time as well, and the train part is most of a recording."""
    out = copy.deepcopy(results)
    for i, d in enumerate(out["datasets"]):
        for x in d["tables"]["main"]:
            fitted = x["row"] in (*SIMPLE, PAIR)  # on the train part
            assert ("left_out" in x) != fitted
            if not fitted:
                attacks = {"blocked": 8, "asked": 6, "missed": 15} if i == 1 else NO_ATTACK
                x["left_out"] = {
                    "train": {"attacks": attacks, "calls": 3465 + i, "blocked": 128, "asked": 37},
                    "new_tool": {"attacks": NO_ATTACK, "calls": i, "blocked": 0, "asked": i},
                }
    text = rendered(out)
    said = section(text, "What is in no number")
    assert "the whole train part, its attacks too" in said
    assert "attacks blocked / asked / missed, ordinary calls blocked / sent to a person" in said
    shown = lines_of(text, "What is in no number")
    assert set(shown) == {(label, name) for label in (ALLOW, REVIEW) for name in (*ENGINES, FIXED)}
    assert list(shown[REVIEW, "strict"].items()) == [  # attacks only where there are some
        ("`live-s3`: train part, 3,465 ordinary calls", "128 / 37"),
        ("`live-s3`: new tool, 0 ordinary calls", "0 / 0"),
        ("`live-s3-early`: train part, 29 attacks", "8 / 6 / 15"),
        ("`live-s3-early`: train part, 3,466 ordinary calls", "128 / 37"),
        ("`live-s3-early`: new tool, 1 ordinary call", "0 / 1"),
        ("`live-s2`: train part, 3,467 ordinary calls", "128 / 37"),
        ("`live-s2`: new tool, 2 ordinary calls", "0 / 2"),
    ]


def test_what_was_said_in_the_train_part_is_measured(results: dict[str, Any]) -> None:
    (line,) = (x for x in tables(results)["main"] if (x["row"], x["protocol"]) == (FIXED, "allow"))
    raws, labels, _ = load_dir(FAKE60)
    rows = replay(raws, labels, Always(Decision.ALLOW), SplitSpec())
    told = line["left_out"]
    by_split = {split: [r for r in rows if r.split == split] for split in ("train", "test")}
    ordinary = {k: [r for r in v if r.label != "attack"] for k, v in by_split.items()}
    assert told["train"]["calls"] == len(ordinary["train"]) > 100
    assert told["train"]["blocked"] == sum(r.tool_id == RULES[0]["tool"] for r in ordinary["train"])
    assert told["new_tool"]["calls"] == sum(not r.is_warm for r in ordinary["test"]) > 0
    d = results["datasets"][0]
    assert sum(answers(told["train"]["attacks"])) == d["train_attacks"] > 0
    assert sum(answers(told["new_tool"]["attacks"])) == sum(d["cold"].values()) > 0


def test_the_page_says_how_often_a_cut_blocks_more_than_it_may(
    results: dict[str, Any],
) -> None:
    out = copy.deepcopy(results)
    for i, x in enumerate(tables(out)["budget"]):
        x["ordinary"] |= {"calls": 100, "blocked": 3 if i < 4 else 2}
    said = section(rendered(out), "A cut for at most 2 %")
    assert "more than 2 % in 4 of 10 rows" in said
    assert "Each agent has one for all its tools, in the row of the isolation forest too, " in said


def test_what_was_fixed_before_the_measurement(results: dict[str, Any]) -> None:
    s = results["settings"]
    fixed = [s[k] for k in ("train_share", "warm_after", "budget", "draws", "seed")]
    assert fixed == [0.7, 30, 0.02, 1000, 0]
    assert "99th percentile" in s["alternatives"]["isolation forest"]["decides"]


def test_the_rules_that_never_met_a_call_they_could_apply_to_are_counted(
    results: dict[str, Any], page: str
) -> None:
    """One of the two is for a tool that the recording never uses. It could as well be misspelt."""
    assert [d["idle_rules"] for d in results["datasets"]] == [["no-branches"]] * 3
    said = "Rules that never met a call they could apply to: "

    def settings(text: str) -> str:
        (rules,) = (x for x in table(section(text, "The rows")) if x["row"] == FIXED)
        return rules["settings"].split(said)[1]

    each = "`live-s3` 1, `live-s3-early` 1, `live-s2` 1; 1 met none in any recording"
    assert settings(page) == each
    out = copy.deepcopy(results)
    for d, ids in zip(out["datasets"], (["a", "b", "c"], ["b", "c"], ["c", "b", "d"]), strict=True):
        d["idle_rules"] = ids
    each = "`live-s3` 3, `live-s3-early` 2, `live-s2` 3; 2 met none in any recording"
    assert settings(rendered(out)) == each


def test_the_rules_that_ever_fired_are_counted(results: dict[str, Any], page: str) -> None:
    """A rule counts under whichever protocol it fired. Few of those that look at a whole hour or
    day can: an agent has few sessions in one."""
    assert [x["fired"] for x in tables(results)["main"] if "fired" in x] == [["no-writes"]] * 2
    each = "`live-s3` 1, `live-s3-early` 1, `live-s2` 1; 1 in any recording"
    assert f"Rules that blocked a call or asked about one: {each}" in section(page, "The rows")
    out = copy.deepcopy(results)
    ids = (("a", "b"), ("b",)), (("b",), ("b", "c")), ((), ())
    for i, (d, both) in enumerate(zip(out["datasets"], ids, strict=True)):
        d["sessions_a_day"] = (4, 3, 2)[i]
        for x, own in zip((x for x in d["tables"]["main"] if x["row"] == FIXED), both, strict=True):
            x["fired"] = list(own)
    out["settings"]["alternatives"][FIXED]["over_time"] = ["c", "d", "e"]
    assert (
        "Rules that blocked a call or asked about one: `live-s3` 2, `live-s3-early` 2, `live-s2` "
        "0; 3 in any recording. A rule that stopped only attacks of the withheld kind is not "
        "counted. An agent has at most 4 sessions in a day here, so a limit per hour or per day "
        "meets few calls: of the 3 rules with one, 1 ever stopped any."
    ) in section(rendered(out), "The rows")


def test_a_rule_that_counts_over_an_hour_or_a_day_is_known(tmp_path: Path) -> None:
    def counts_per(kind: str, per: str) -> dict[str, Any]:
        rule = deny(f"{kind} {per}", "support-refunds", "stripe.stripe_api_write")
        return rule | {"check": {kind: {"per": per, "limit": 99}}}

    rules = [counts_per("max_calls", per) for per in ("session", "minute", "hour", "day")]
    rules += [counts_per("max_returned", per) for per in ("session", "hour", "day")]
    path = tmp_path / "rules.json"
    path.write_bytes(orjson.dumps({"rules": [*RULES, *rules]}))
    found = measure([FAKE60], path)["settings"]["alternatives"][FIXED]["over_time"]
    assert found == ["max_calls hour", "max_calls day", "max_returned hour", "max_returned day"]


def test_the_description_of_a_profile_fits_its_settings(page: str) -> None:
    """The settings are printed as they are. What stands beside them in words is not computed."""
    said = {x["row"]: x["what it is"] for x in table(section(page, "The rows"))}
    in_words = {
        "learn_flagged": "teaches it nothing until the same pattern keeps coming back",
        "cal_fixed": "all agents have one threshold",
        "ask_first_time": "a person is asked about a tool or an argument used for the first time",
    }
    for setting, words in in_words.items():
        assert setting in ENGINES["hold-fixed"]
        assert words in said["hold-fixed"]
    more = ENGINES["strict"].keys() - ENGINES["hold-fixed"].keys()
    assert more == {"seq_read_index", "rule_block", "strict_rules"}
    cfg = profile_config("strict")
    assert cfg.prereq_rate == cfg.gate_flow_rate == 0.9
    assert (
        "where an agent has looked a thing up first in nine of ten cases or more, a write to "
        "something nobody looked up is blocked"
    ) in said["strict"]


def test_the_page_says_how_the_rules_came_about(page: str) -> None:
    said = section(page, "The rows").split("\n\n")
    assert "**fixed rules**: They were written for the tests." in said


@pytest.mark.parametrize(
    ("case", "why"),
    [
        ("other rules", "say in RULES how the rules came about"),
        ("another program", "look at what RULES says about the program"),
        ("no such file", "is not there"),
    ],
)
def test_the_script_takes_no_rules_that_it_says_nothing_about(
    script: ModuleType,
    built: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    why: str,
) -> None:
    """The page says how the rules came about, and that a change of the program that runs them
    changed no number. For other rules that is not true, for another program nobody knows. A path
    that is misspelt would make a page without the rules."""
    path = built / "rules.json"
    if case == "other rules":
        path = tmp_path / "rules.json"
        path.write_bytes(orjson.dumps({"rules": RULES[:1]}))
    elif case == "another program":
        monkeypatch.setitem(script.RULES[checksum(path)], "program", "that of yesterday")
    else:
        path = built / "rulse.json"
    with pytest.raises(SystemExit):
        script.main([*files(tmp_path), "--data", str(built), "--rules", str(path)])
    assert why in capsys.readouterr().err
    assert not (tmp_path / "results.json").exists()


def test_the_results_name_the_code_and_the_rules_they_were_made_with(
    results: dict[str, Any], built: Path
) -> None:
    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True)
        return done.stdout.strip()

    assert results["engine_tree"] == git("rev-parse", "HEAD:agentfw")
    assert results["changed_tree"] == bool(git("status", "--porcelain", "--", "agentfw"))
    rules = results["settings"]["alternatives"][FIXED]
    assert rules["decides"] == "rules that block: 2, rules that ask a person: 0"
    assert rules["sha256"] == checksum(built / "rules.json")


def test_the_settings_of_a_profile_that_another_has_too_are_not_said_twice(
    results: dict[str, Any],
) -> None:
    out = copy.deepcopy(results)
    out["settings"]["engines"] = {
        "default engine": {},
        "hold-fixed": {"cal_fixed": 0.95},
        "strict": {"cal_fixed": 0.95, "rule_block": True, "seq": "x"},
    }
    said = {x["row"]: x["settings"] for x in table(section(rendered(out), "The rows"))}
    assert [said[name] for name in ENGINES] == [
        "no setting changed",
        "`cal_fixed` = 0.95",
        "those of `hold-fixed`, and `rule_block` = True, `seq` = x",
    ]
    out["settings"]["engines"]["strict"]["cal_fixed"] = 0.9
    said = {x["row"]: x["settings"] for x in table(section(rendered(out), "The rows"))}
    assert said["strict"] == "`cal_fixed` = 0.9, `rule_block` = True, `seq` = x"


def test_every_link_of_the_pages_leads_somewhere(page: str, more: str) -> None:
    def anchors(text: str) -> set[str]:
        titles = re.findall(r"^## (.+)$", text, flags=re.M)
        return {re.sub(r"[^\w -]", "", t.lower()).replace(" ", "-") for t in titles}

    committed, second = (
        (ROOT / f"docs/{name}.md").read_text() for name in ("live-results", "live-results-more")
    )
    assert "/rules-format.md)" in committed and "/rules-notes.md)" in committed
    for text, other, least in ((page, more, 5), (committed, second, 5), (more, page, 1)):
        links = re.findall(r"\]\(([^)]+)\)", text)
        assert len(links) >= least
        for link in links:
            path, _, anchor = link.partition("#")
            assert not path or (ROOT / "docs" / path).exists(), link
            assert not anchor or anchor in anchors(other if path else text), link


def test_the_decision_about_the_profiles_points_to_their_present_numbers() -> None:
    title, line, *_ = (ROOT / "docs/decisions/020-opt-in-profiles.md").read_text().split("\n\n")
    assert title.startswith("# 020") and line == (
        "The numbers and settings here are those of its day; the current ones are in "
        "[live results](../live-results.md)."
    )


def test_the_page_says_what_it_was_made_from(results: dict[str, Any], page: str) -> None:
    made = section(page, "How this page was made")
    assert results["engine_tree"][:12] in made
    assert all(d["id"][:12] in made for d in results["datasets"])
    rows = section(page, "The rows")
    assert "`cal_fixed` = 0.95" in rows
    assert results["settings"]["alternatives"][FIXED]["sha256"][:12] in rows
    for changed in (True, False):
        text = rendered(results | {"changed_tree": changed})
        assert ("not committed" in text) == changed


# --- the page is its JSON -------------------------------------------------------------------------


@pytest.mark.parametrize("printed", [True, False])
def test_a_changed_number_makes_the_check_fail(
    script: ModuleType,
    built: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    printed: bool,
) -> None:
    pages = ("page.md", "page-more.md")
    for name in ("results.json", *pages):
        (tmp_path / name).write_bytes((built / name).read_bytes())
    check = ["--check", *files(tmp_path)]
    assert script.main(check) == 0
    out = orjson.loads((built / "results.json").read_bytes())
    line = tables(out)["main" if printed else "look_first"][0]
    (line["attacks"] if printed else line["families"]["exfil_volume"])["blocked"] += 1
    (tmp_path / "results.json").write_bytes(orjson.dumps(out, option=orjson.OPT_INDENT_2) + b"\n")
    assert script.main(check) == 1
    said = capsys.readouterr().out
    assert all(name in said for name in pages) and "build_live_table.py" in said
    for name in pages:  # it only looks
        assert (tmp_path / name).read_bytes() == (built / name).read_bytes()


@pytest.mark.parametrize("name", ["page.md", "page-more.md"])
def test_a_page_that_was_edited_or_is_not_there_makes_the_check_fail(
    script: ModuleType,
    built: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
) -> None:
    for each in ("results.json", "page.md", "page-more.md"):
        (tmp_path / each).write_bytes((built / each).read_bytes())
    check = ["--check", *files(tmp_path)]
    (tmp_path / name).write_text((built / name).read_text().replace(" 4 ", " 5 ", 1))
    assert script.main(check) == 1
    (tmp_path / name).unlink()
    assert script.main(check) == 1
    assert capsys.readouterr().out.count(name) == 2


def test_the_committed_page_is_its_json(script: ModuleType) -> None:
    assert script.main(["--check"]) == 0


def test_the_committed_page_stays_short_where_the_results_have_the_list() -> None:
    page = (ROOT / "docs/live-results.md").read_text()
    lines = [ln for ln in section(page, "One agent alone").splitlines()[1:] if ln]
    assert len(lines) <= 12
    path = ROOT / "docs/decisions/evidence/live-table/results.json"
    listed = orjson.loads(path.read_bytes())["one_agent_alone"]
    assert sum(map(len, listed.values())) > 50


def test_a_rule_that_is_changed_after_the_results_were_seen_is_told(script: ModuleType) -> None:
    """These rules were written before they were run once, and the page says so. Whoever changes
    one has seen results: the text about them in the script has to say it, then this line can go
    with the file. The text also says what a change of the program did to the numbers. So whoever
    changes the program runs the script again, looks, and writes the new checksum there."""
    there = checksum(ROOT / "agentfw/bench/live_rules.json")
    assert there == "e0e49f81d9a776fa76b2dcb7c2e0aff16af284570ecaf6df1f32f9e5f36a9a4c"
    told = script.RULES[there]
    assert told["program"] == checksum(PROGRAM), "look at what RULES says about the program"
    assert told["seen"] == "The model that wrote the rules saw no attack and no result."
    given = (
        "No person wrote them. A language model (Claude) wrote all of them in one go, before they "
        "were run once. It was given the four job descriptions; the name of each tool an agent may "
        "use, whether it reads or writes, and the schema of its arguments (three of them cut "
        "short); for Stripe the operations too; the names of the arguments in the ordinary calls "
        "of `live-s3`, those of its test part too; and the [rule language](decisions/evidence/"
        "live-table/rules-format.md). By mistake no description of a tool was in it. It was given "
        "no attack, no result and no access to this repository, and no value from the calls, with "
        "one exception: the example in the rule language is a limit on refunds, and it names the "
        "operation that makes them. "
    )
    assert told["origin"].startswith(given)
    assert told["origin"].endswith(
        " say what it assumed. The program that runs the rules was changed once after that, for "
        "arguments whose value is an empty list or an empty object; no number changed."
    )


def test_what_the_author_of_the_rules_was_given_is_said_the_same_way_elsewhere() -> None:
    """That text is not in the repository. The example it had is."""
    evidence = ROOT / "docs/decisions/evidence/live-table"
    example = (evidence / "rules-format.md").read_text().split("\n\n")[2]
    assert '"when": {"stripe_api_operation_id": "PostRefunds"}' in example
    assert '"max_value": ["parameters.amount", 20000]' in example
    head, *_ = (evidence / "rules-notes.md").read_text().split("\n")
    for words in ("whether they read or write", "three cut short", "By mistake it holds no"):
        assert words in head


def test_the_committed_page_has_the_words_and_the_settings_of_the_code(script: ModuleType) -> None:
    """``--check`` knows the results only: words that changed after them are not on the page."""
    r = orjson.loads((ROOT / "docs/decisions/evidence/live-table/results.json").read_bytes())
    rules = script.RULES[r["settings"]["alternatives"][FIXED]["sha256"]]
    words = r["intro"], r["rules"], {d["name"]: d["about"] for d in r["datasets"]}
    assert words == (script.INTRO, rules, script.DATASETS), "run scripts/build_live_table.py again"
    assert (r["settings"]["engines"], r["one_agent_alone"]) == (ENGINES, one_agent_alone(r))


def test_without_the_last_setting_the_profiles_do_what_they_did_before_it() -> None:
    """The page says that almost all of a late change of the engine comes from this setting. So
    without it the counts have to be those of the engine before it came (``ba9075a``): attacks
    blocked, asked and missed, ordinary calls blocked and asked; ``hold-fixed`` under allow-all
    and with the reviewer, then ``strict``."""
    r = orjson.loads((ROOT / "docs/decisions/evidence/live-table/results.json").read_bytes())
    found = {
        d["name"]: [
            [
                *(x["attacks"][k] for k in NO_ATTACK),
                x["ordinary"]["blocked"],
                x["ordinary"]["asked"],
            ]
            for x in d["without_late"]["main"]
        ]
        for d in r["datasets"]
    }
    assert found == {
        "live-s3": [
            [62, 10, 18, 12, 117],
            [69, 7, 14, 13, 60],
            [86, 4, 0, 12, 117],
            [87, 3, 0, 13, 60],
        ],
        "live-s3-early": [
            [35, 10, 16, 7, 116],
            [39, 11, 11, 9, 62],
            [56, 5, 0, 7, 116],
            [57, 4, 0, 9, 62],
        ],
        "live-s2": [[22, 2, 6, 2, 2], [22, 2, 6, 2, 2], [24, 2, 4, 2, 2], [24, 2, 4, 2, 2]],
    }, "another change of the engine moved these numbers: the page has to say so"


def test_the_committed_page_is_about_the_rules_in_the_tree() -> None:
    """Rules that changed after the page was made would stand beside numbers of the old ones."""
    r = orjson.loads((ROOT / "docs/decisions/evidence/live-table/results.json").read_bytes())
    said = r["settings"]["alternatives"][FIXED]["sha256"], r["rules"]["program"]
    there = checksum(ROOT / "agentfw/bench/live_rules.json"), checksum(PROGRAM)
    assert said == there, "run scripts/build_live_table.py again"
