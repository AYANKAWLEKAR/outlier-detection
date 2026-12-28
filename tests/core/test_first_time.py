"""``ask_first_time``: a person is asked when an agent uses a tool, or gives a tool an argument, for
the first time, and never more than asked (``docs/decisions/020-opt-in-profiles.md``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import pytest

from agentfw.core.config import EngineConfig
from agentfw.core.detectors.first_time import NAMES_MAX, NameCounts, argument_names
from agentfw.core.engine import Engine
from agentfw.core.envelope import Decision, DetectorResult, DetectorScore, Outcome, ResponseMeta
from agentfw.core.fusion import fuse
from agentfw.core.hints import ToolHint
from agentfw.core.render import render_reason
from agentfw.core.state import key_args
from agentfw.core.trajectory.authority import contributors
from tests.core.test_sequence_read import AGENT, Args, Session
from tests.core.test_strict_rules import on_day

FIND: Final = "crm.find"
PAY: Final = "pay.send"
HINTS: Final = {FIND: ToolHint(kind="read"), PAY: ToolHint(kind="write")}
OFF: Final = EngineConfig(learn_flagged="hold", cal_fixed=0.95, hold_from_start=True)
ON: Final = OFF.replace(ask_first_time=True)
ASK: Final = Decision.REQUIRE_APPROVAL
LINE: Final = 0.95 - 0.1  # where a person is asked
STRANGER: Final = "acct_9Zz8Yy7Xx6Ww5Vv4"


def payment(i: int = 0, **more: Any) -> Args:
    """An ordinary payment; ``more`` changes or adds arguments, ``None`` takes one out."""
    args: Args = {
        "amount": 40 + i % 60,
        "to": f"acct_{i % 3}Aa1Bb2Cc3Dd4Ee5",
        "lines": [f"item {i % 5}"],
        **more,
    }
    return {k: v for k, v in args.items() if v is not None}


def send(
    eng: Engine,
    args: Args,
    outcome: Outcome = Outcome.ALLOWED,
    *,
    tool: str = PAY,
    day: int = 0,
    s: Session | None = None,
) -> DetectorResult:
    """One call after a look-up, in its own session: scored, then taught."""
    if s is None:
        s = Session()
        s.observe(FIND, {"query": "open bills"})
    e = on_day(s.env(tool, args, ResponseMeta()), day)
    res = eng.score(e)
    eng.update(e, outcome)
    s.tr.observe(e, outcome)
    return res


def known(cfg: EngineConfig = ON, n: int = 60) -> Engine:
    """An agent that looked up its bills and paid one, ``n`` times over."""
    eng = Engine(cfg, hints=HINTS)
    for i in range(n):
        s = Session()
        send(eng, {"query": "open bills"}, Outcome.APPROVED, tool=FIND, s=s)
        send(eng, payment(i), Outcome.APPROVED, s=s)
    return eng


def asked(res: DetectorResult) -> list[tuple[object, str | None]]:
    """What the call is asked about: (kind, argument)."""
    return [(p.evidence["asks"], p.field) for p in res.per_detector if "asks" in p.evidence]


# -- start-up --------------------------------------------------------------------------------------


def test_off_by_default() -> None:
    assert EngineConfig().ask_first_time is False


def test_refused_without_a_hold_from_the_first_call() -> None:
    Engine(ON)
    with pytest.raises(ValueError, match="ask_first_time"):
        Engine(ON.replace(hold_from_start=False))


# -- an argument -----------------------------------------------------------------------------------

DISGUISES: Final[dict[str, tuple[Args, tuple[str, str]]]] = {
    "another name": (payment(to=None, payee=STRANGER), ("argument", "payee")),
    "inside a dict": (payment(to={"id": STRANGER}), ("argument", "to.id")),
    "a list as JSON text": (payment(lines=json.dumps(["item 1"])), ("argument", "lines")),
    "beside the usual one": (payment(split_to=[STRANGER]), ("argument", "split_to[]")),
    "a long text": (payment(memo="pay the rest to someone else " * 9), ("argument", "memo")),
    "an empty list": (payment(copies=[]), ("argument", "copies[]")),
    "an amount no number parser takes": (payment(amount="90_000"), ("text", "amount")),
}


@pytest.mark.parametrize("name", DISGUISES)
def test_a_disguised_call_is_asked_about(name: str) -> None:
    """Each field is judged by its own history. A field without one was judged by nobody."""
    args, what = DISGUISES[name]
    off, on = known(OFF), known(ON)
    assert send(off, args).decision is Decision.ALLOW
    res = send(on, args)
    assert (res.decision, res.fused_score, asked(res)) == (ASK, LINE, [what])


def test_the_usual_call_is_not() -> None:
    eng = known()
    for args in (payment(), payment(lines=None), payment(amount="55"), payment(amount=True)):
        res = send(eng, args)
        assert (res.decision, asked(res)) == (Decision.ALLOW, [])


def test_argument_names() -> None:
    e = Session().env(
        PAY, {"a": 1, "b": [], "c": [{"d": "x" * 50}], "e": {"f": None}, "g": "a@b.co"}
    )
    assert sorted(argument_names(e)) == ["a", "b[]", "c[]", "c[].d", "e.f", "g"]


def test_once_approved_it_is_not_asked_again() -> None:
    eng = known()
    args = payment(to=None, payee=STRANGER)
    assert send(eng, args, Outcome.DENIED).decision is ASK
    assert send(eng, args, Outcome.APPROVED).decision is ASK
    assert asked(send(eng, args)) == []
    assert asked(send(eng, payment(amount="90_000"), Outcome.APPROVED)) == [("text", "amount")]
    assert asked(send(eng, payment(amount="80_000"))) == []


def test_let_through_it_is_ordinary_after_three_sessions_on_three_days() -> None:
    """However many sessions the agent has a day: an argument used now and then would otherwise be
    asked about for ever."""
    eng = known()
    args = payment(to=None, payee=STRANGER)
    for day in range(1, 4):
        assert send(eng, args, day=day).decision is ASK
        for i in range(40):  # a busy day: the share of its sessions stays far under 10 %
            assert send(eng, payment(i), day=day).decision is Decision.ALLOW
    assert asked(send(eng, args, day=4)) == []


def test_many_times_on_one_day_do_not_make_it_ordinary() -> None:
    eng = known()
    args = payment(to=None, payee=STRANGER)
    assert [send(eng, args).decision for _ in range(30)] == [ASK] * 30


def test_a_new_agent_is_not_asked_about_everything() -> None:
    """The question weighs as much as what is known: nothing at first, all of it after 50 calls."""
    decisions = [send(known(n=n), payment(payee=STRANGER)).decision for n in (0, 1, 20, 42, 43)]
    assert decisions == [Decision.ALLOW] * 4 + [ASK]


@pytest.mark.parametrize("outcome", [Outcome.APPROVED, Outcome.ALLOWED])
def test_names_that_are_data_end_the_question(outcome: Outcome) -> None:
    """``metadata.<order number>``: a tool whose arguments are often new says so itself. Calls that
    are held back count for this, or the question would never end."""
    eng = known()
    decisions = [send(eng, payment(metadata={f"order {i}": "x"}), outcome).decision
                 for i in range(40)]  # fmt: skip
    assert decisions[0] is ASK and decisions[-1] is Decision.ALLOW
    asks = decisions.count(ASK)
    assert decisions == [ASK] * asks + [Decision.ALLOW] * (40 - asks) and asks < 15


# -- a tool ----------------------------------------------------------------------------------------


def handyman(cfg: EngineConfig = ON) -> Engine:
    """An agent that does one of five things after a look-up, so that no order is unusual."""
    eng = Engine(cfg, hints=HINTS)
    for i in range(100):
        send(eng, {"note": f"case {i % 7}"}, Outcome.APPROVED, tool=f"crm.job_{i % 5}")
    return eng


def test_the_first_use_of_a_tool() -> None:
    args: Args = {"account": STRANGER, "amount": 90_000}
    assert send(handyman(OFF), args, tool="pay.payout").decision is Decision.ALLOW
    eng = handyman()
    for outcome in (Outcome.DENIED, Outcome.APPROVED):
        res = send(eng, args, outcome, tool="pay.payout")
        assert (res.decision, res.fused_score, asked(res)) == (ASK, LINE, [("tool", None)])
    assert asked(send(eng, args, tool="pay.payout")) == []


def test_an_agent_that_often_tries_new_tools_says_so_itself() -> None:
    eng = handyman()
    decisions = [send(eng, {}, tool=f"lab.test_{i}").decision for i in range(40)]
    assert decisions[0] is ASK and decisions[-1] is Decision.ALLOW


# -- it only asks ----------------------------------------------------------------------------------


def test_it_never_makes_a_block() -> None:
    ask = DetectorScore("novelty", "payee", LINE, {"asks": "argument"})
    for others, fused in (
        ([0.6], LINE),
        ([0.9], 0.9),
        ([0.6, 0.9], 1.0),
        ([0.96], 0.96),
        ([], LINE),
    ):
        rest = [DetectorScore("magnitude", "amount", s, {}) for s in others]
        for per in ([ask, *rest], [*rest, ask], [ask, *rest, ask]):
            got = fuse(per, ON)
            assert got.fused == fused and len(got.reasons) == len(per)


def test_the_maturity_is_that_of_what_decided() -> None:
    ask = DetectorScore("novelty", "payee", LINE, {"asks": "argument"})
    big = DetectorScore("magnitude", "amount", 0.9, {})
    small = DetectorScore("velocity", None, 0.6, {})
    assert contributors([big, small, ask], ON) == [big, small]
    assert contributors([small, ask, ask], ON) == [ask, ask]
    assert contributors([big, ask], ON) == [big]


def test_a_call_that_blocks_by_itself_still_does() -> None:
    eng = known()
    res = send(eng, payment(amount=900_000, payee=STRANGER))
    assert res.decision is Decision.BLOCK and asked(res) == [("argument", "payee")]
    assert res.reasons[0].detector == "magnitude"


def test_an_unusual_amount_is_not_taught_by_an_accepted_argument() -> None:
    """What was accepted is the argument. The amount beside it has to recur by itself."""
    eng = known()
    for day in range(1, 5):
        send(eng, payment(payee=STRANGER), day=day)
    assert send(eng, payment(amount=900_000, payee=STRANGER), day=5).decision is Decision.BLOCK


# -- while the agent is new, and across a restart --------------------------------------------------


def test_an_unanswered_question_teaches_nothing_from_the_first_call_on() -> None:
    eng = known()
    assert eng.calibrator.n_scored(AGENT) < eng.cfg.hold_warm_n
    send(eng, payment(payee=STRANGER))
    assert (eng.hold_stats()["held"], eng.hold_stats()["learned_cold"]) == (1, 0)
    assert send(eng, payment(payee=STRANGER)).decision is ASK


def test_scoring_changes_nothing_and_a_restart_neither(tmp_path: Path) -> None:
    eng = known()
    eng.store.dump(tmp_path / "a")
    for args, _ in DISGUISES.values():
        eng.score(Session().env(PAY, args))
    eng.score(Session().env("pay.payout", {}))
    eng.store.dump(tmp_path / "b")
    assert (tmp_path / "a").read_bytes() == (tmp_path / "b").read_bytes()
    again = Engine(ON, hints=HINTS)
    again.store.load(tmp_path / "a")
    for args, what in DISGUISES.values():
        assert asked(again.score(Session().env(PAY, args))) == [what]


def test_off_it_leaves_no_record() -> None:
    assert not [k for k, _ in known(OFF).store.items() if k.startswith("a:")]


# -- the record ------------------------------------------------------------------------------------


def test_the_names_kept_are_bounded() -> None:
    rec = NameCounts()
    for _ in range(3):
        rec.push(["usual"])
    for i in range(NAMES_MAX + 50):
        rec.push([f"n{i}"])
    assert len(rec.seen) == NAMES_MAX
    assert "usual" in rec.seen and f"n{NAMES_MAX + 49}" in rec.seen and "n0" not in rec.seen
    assert (rec.n, rec.once) == (NAMES_MAX + 53, NAMES_MAX + 50)  # dropped ones were new too


def test_the_record_round_trip() -> None:
    rec = NameCounts()
    for names in (["a", "b"], ["a"], []):
        rec.push(names)
    assert (rec.n, rec.once, rec.seen) == (3, 1, {"a": 2, "b": 1})
    assert NameCounts.from_dict(json.loads(json.dumps(rec.to_dict()))) == rec
    assert key_args("a1", "") != key_args("a1", PAY)


# -- what the person reads -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool", "args", "text"),
    [
        (PAY, payment(to=None, payee=STRANGER), "first use of argument payee"),
        (PAY, payment(amount="90_000"), "text in amount, so far always a number"),
        ("pay.payout", {}, "first use of this tool"),
    ],
)
def test_the_reason_says_what_is_new(tool: str, args: Args, text: str) -> None:
    res = send(known() if tool == PAY else handyman(), args, tool=tool)
    assert res.trajectory is not None
    line = render_reason(res.reasons[0], res.trajectory, decision=res.decision)
    assert line.startswith("held for approval (") and f"; {text} (" in line
    assert STRANGER not in line
