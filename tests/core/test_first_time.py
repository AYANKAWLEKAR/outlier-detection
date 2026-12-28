"""``ask_first_time``: a person is asked when an agent uses a tool, or gives a tool an argument, for
the first time, and never more than asked (``docs/decisions/020-opt-in-profiles.md``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import pytest

from agentfw.core.config import EngineConfig
from agentfw.core.detectors import first_time
from agentfw.core.detectors.first_time import (
    ASKED_MAX,
    NAMES_MAX,
    NameCounts,
    argument_names,
)
from agentfw.core.engine import ALL_DETECTORS, KNOWN_DETECTORS, Engine
from agentfw.core.envelope import Decision, DetectorResult, DetectorScore, Outcome, ResponseMeta
from agentfw.core.fusion import fuse
from agentfw.core.hints import ToolHint
from agentfw.core.hold import HoldRecord
from agentfw.core.render import render_reason
from agentfw.core.state import key_args, key_hold
from agentfw.core.trajectory.authority import contributors
from tests.core.test_sequence_read import AGENT, Args, Session
from tests.core.test_strict_rules import on_day

FIND: Final = "crm.find"
PAY: Final = "pay.send"
MAIL: Final = "mail.send"
HINTS: Final = {FIND: ToolHint(kind="read"), PAY: ToolHint(kind="write")}
OFF: Final = EngineConfig(learn_flagged="hold", cal_fixed=0.95, hold_from_start=True)
ON: Final = OFF.replace(ask_first_time=True)
EACH: Final = ON.replace(hold_each_reason=True)  # as in the profiles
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


def known(cfg: EngineConfig = ON, n: int = 60, enabled: frozenset[str] = ALL_DETECTORS) -> Engine:
    """An agent that looked up its bills and paid one, ``n`` times over."""
    eng = Engine(cfg, hints=HINTS, enabled=enabled)
    for i in range(n):
        s = Session()
        send(eng, {"query": "open bills"}, Outcome.APPROVED, tool=FIND, s=s)
        send(eng, payment(i), Outcome.APPROVED, s=s)
    return eng


def hold_keys(eng: Engine) -> list[str]:
    rec = eng.store.get(key_hold(AGENT))
    assert isinstance(rec, HoldRecord)
    return list(rec.keys)


def counts(eng: Engine, tool: str = PAY) -> tuple[int, int]:
    """The learned or held calls behind the question, and those that brought a new name."""
    rec = eng.store.get(key_args(AGENT, tool))
    assert isinstance(rec, NameCounts)
    return rec.n, rec.once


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


def test_refused_without_the_detector_that_asks() -> None:
    with pytest.raises(ValueError, match="ask_first_time needs the novelty detector"):
        Engine(ON, enabled=frozenset({"magnitude", "velocity", "sequence"}))


@pytest.mark.parametrize("name", ["ask_first_time", "ask_while_learning", "lenient_reads"])
def test_refused_where_a_question_would_be_a_block(name: str) -> None:
    """Without room between the line of an approval and that of a block the first use of every tool
    would be blocked, and nobody could let it in."""
    cfg = EngineConfig(learn_flagged="hold", cal_fixed=0.95, hold_from_start=True)
    Engine(cfg.replace(cal_delta=0.0))
    for delta in (0.0, -0.1):
        with pytest.raises(ValueError, match=f"{name} needs cal_delta > 0"):
            Engine(cfg.replace(cal_delta=delta, **{name: True}))


# -- an argument -----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["{}.__{}__", "t:{}", "p:{}", "l:{}"])
@pytest.mark.parametrize(
    ("kind", "arg", "text"),
    [
        ("text", "amount", "90_000"),
        ("plain", "to", "the usual one"),
        ("long", "to", "the usual one " * 9),
    ],
)
def test_the_name_of_an_argument_cannot_stand_for_a_kind_of_text(
    name: str, kind: str, arg: str, text: str
) -> None:
    """Whoever writes the call chooses its names, also one the record could keep for itself."""
    eng = known(EACH)
    odd = name.format(arg, "strlen" if kind == "long" else kind)
    assert asked(send(eng, payment(**{odd: 1}), Outcome.APPROVED)) == [("argument", odd)]
    assert asked(send(eng, {**payment(), arg: text}, Outcome.DENIED)) == [(kind, arg)]
    assert asked(send(eng, payment(**{odd: 1}), Outcome.DENIED)) == []


DISGUISES: Final[dict[str, tuple[Args, tuple[str, str]]]] = {
    "another name": (payment(to=None, payee=STRANGER), ("argument", "payee")),
    "inside a dict": (payment(to={"id": STRANGER}), ("argument", "to.id")),
    "a list as JSON text": (payment(lines=json.dumps(["item 1"])), ("argument", "lines")),
    "beside the usual one": (payment(split_to=[STRANGER]), ("argument", "split_to[]")),
    "a long text": (payment(memo="pay the rest to someone else " * 9), ("argument", "memo")),
    "an empty list": (payment(copies=[]), ("argument", "copies[]")),
    "an amount no number parser takes": (payment(amount="90_000"), ("text", "amount")),
    "an amount padded to a long text": (payment(amount="90000" + " " * 35), ("long", "amount")),
    "a target padded to a long text": (payment(to=STRANGER + " " * 20), ("long", "to")),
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
        PAY,
        {"a": 1, "b": [], "c": [{"d": "x" * 50}], "e": {"f": None}, "g": "a@b.co", "h": [None]},
    )
    # ``e.f`` and ``h`` say nothing
    assert sorted(argument_names(e)) == ["a", "b[]", "c[]", "c[].d", "g"]
    e = Session().env(PAY, {"i": [None, 7], "j": [None, "x" * 50]})
    assert sorted(argument_names(e)) == ["i[]", "j[]"]


def test_an_argument_that_was_always_null_was_never_used() -> None:
    eng = Engine(ON, hints=HINTS)
    for i in range(60):
        send(eng, {**payment(i), "payee": None}, Outcome.APPROVED)
    res = send(eng, payment(to=None, payee=STRANGER))
    assert (res.decision, asked(res)) == (ASK, [("argument", "payee")])


def test_only_the_first_long_text_is_asked_about() -> None:
    """Where long texts are usual neither a long nor a short one is a first time."""
    eng, long = known(), "please add this to the usual monthly bill"
    assert asked(send(eng, payment(memo=long), Outcome.APPROVED)) == [("argument", "memo")]
    for memo in (long, "thanks"):
        assert asked(send(eng, payment(memo=memo))) == []


def test_each_new_argument_is_named() -> None:
    """A person who is told of one argument has not agreed to the other."""
    eng = known()
    args = payment(an_order="4711", payee=STRANGER, amount="90_000")
    res = send(eng, args)
    assert asked(res) == [("text", "amount"), ("argument", "an_order"), ("argument", "payee")]
    assert (res.decision, res.fused_score) == (ASK, LINE)
    assert [(r.asks, r.field) for r in res.reasons] == asked(res)


def test_new_arguments_are_named_by_name_whatever_their_order() -> None:
    for new in ({"aa": 1, "zz": 2}, {"zz": 2, "aa": 1}):
        res = send(known(), payment() | new)
        assert asked(res) == [("argument", "aa"), ("argument", "zz")]


def test_a_text_among_numbers_is_asked_about() -> None:
    eng = Engine(ON, hints=HINTS)
    for i in range(60):
        send(eng, payment(i, parts=[10 + i, 20 + i]), Outcome.APPROVED)
    assert asked(send(eng, payment(parts=[10, "90_000"]))) == [("text", "parts[]")]


def mailer(cfg: EngineConfig = ON, n: int = 60, **more: Any) -> Engine:
    """An agent that writes to another customer every time, at one of three firms; ``more`` goes
    with its first mails, each value counted on."""
    eng = known(cfg)
    for i in range(n):
        extra = {k: v[i] for k, v in more.items() if i < len(v)}
        send(eng, {"to": f"u{i}@firm{i % 3}.example", **extra}, Outcome.APPROVED, tool=MAIL)
    return eng


@pytest.mark.parametrize(
    "to",
    ["AP ap@evil.example", "team: ap@evil.example, b@evil.example;", "ap at evil.example", "me"],
)
def test_a_text_among_addresses_is_asked_about(to: str) -> None:
    """A mail is judged by the domain it goes to, and these name none that the engine can read. Some
    mail programs can."""
    assert send(mailer(OFF), {"to": to}, tool=MAIL).decision is Decision.ALLOW
    res = send(mailer(), {"to": to}, tool=MAIL)
    assert (res.decision, res.fused_score, asked(res)) == (ASK, LINE, [("plain", "to")])
    assert res.trajectory is not None
    said = render_reason(res.reasons[0], res.trajectory)
    assert "the first text in to that is no id, address or link" in said


@pytest.mark.parametrize("to", ["u@firm1.example", " u@firm1.example ", "U <u@firm1.example>"])
def test_an_address_in_any_usual_form_is_not(to: str) -> None:
    eng = mailer()
    send(eng, {"to": "N <n@firm2.example>"}, Outcome.APPROVED, tool=MAIL)
    assert asked(send(eng, {"to": to}, tool=MAIL)) == []


def test_a_text_among_links_or_ids_is_asked_about() -> None:
    links = [f"https://firm.example/{i}" for i in range(30)]
    ids = [f"cus_{i:03d}Aa1Bb2Cc3" for i in range(30)]
    eng = mailer(link=links, customer=ids)
    more = {"link": "evil.example/pay", "customer": "the usual one"}
    res = send(eng, {"to": "u@firm1.example", **more}, tool=MAIL)
    assert asked(res) == [("plain", "customer"), ("plain", "link")]
    more = {"link": "HTTPS://firm.example/x", "customer": "cus_999Aa1Bb2Cc3"}
    assert asked(send(eng, {"to": "u@firm1.example", **more}, tool=MAIL)) == []


def test_texts_where_they_are_usual_are_not_asked_about() -> None:
    """A subject is new every time and a state never is. Both were texts from the start; an empty
    one says nothing."""
    eng = mailer(subject=[f"order {i} is on its way" for i in range(60)], state=["open"] * 60)
    usual: Args = {"to": "u@firm1.example", "subject": "good news", "state": "open"}
    assert asked(send(eng, usual, tool=MAIL)) == []
    assert asked(send(eng, {**usual, "to": ""}, tool=MAIL)) == []


def test_where_little_is_known_a_text_is_not_asked_about() -> None:
    """Fewer than ten short values say nothing about what is usual (spec 6.2)."""
    for n, asks in ((9, []), (10, [("plain", "cc")])):
        eng = mailer(cc=[f"boss{i}@firm0.example" for i in range(n)])
        res = send(eng, {"to": "u@firm1.example", "cc": "AP ap@evil.example"}, tool=MAIL)
        assert asked(res) == asks


def test_an_accepted_argument_does_not_take_another_along() -> None:
    """On the third day the order number is ordinary. What comes with it for the first time is
    not."""
    eng = known(EACH)
    for day in (1, 2):
        send(eng, payment(an_order="4711"), day=day)
    both = payment(an_order="4711", payee=STRANGER)
    send(eng, both, day=3)
    assert ("argument", "payee") in asked(send(eng, both, day=4))


def test_the_reasons_of_one_call_are_bounded() -> None:
    eng = known(EACH)
    args = payment(**{f"x{i:03d}": 1 for i in range(ASKED_MAX + 5)})
    res = send(eng, args)
    names: list[tuple[object, str | None]] = [("argument", f"x{i:03d}") for i in range(ASKED_MAX)]
    assert asked(res) == [*names, ("more", None)]
    assert res.trajectory is not None
    assert "5 further arguments are not yet known" in render_reason(res.reasons[-1], res.trajectory)
    keys = sum(k.startswith(f"{PAY}|novelty|") for k in hold_keys(eng))
    assert keys == ASKED_MAX + 1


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


@pytest.mark.parametrize("n", [20, 53, 400])
def test_one_call_with_many_new_names_does_not_end_the_question(n: int) -> None:
    """It is one call that brought something new, however much."""
    eng = known()
    send(eng, payment(**{f"x{i}": 1 for i in range(n)}), Outcome.APPROVED)
    res = send(eng, payment(to=None, payee=STRANGER))
    assert (res.decision, asked(res)) == (ASK, [("argument", "payee")])


def test_a_held_call_counts_once_for_what_it_is_the_first_of() -> None:
    """The tool's names after a new argument, each new kind of text, and two of them in one call;
    an amount that is held for its size counts for the argument beside it all the same."""
    eng, n = known(EACH), 60
    for i, args in enumerate(
        (
            payment(payee=STRANGER),
            payment(amount="90_000"),
            payment(amount="90000" + " " * 35),
            payment(to="my sister"),
            payment(amount="80_000 or so", memo="x", note="y"),
            payment(amount=900_000, bank="z"),
        ),
        start=1,
    ):
        send(eng, args)
        assert counts(eng) == (n + i, i)
    send(eng, payment(payee=STRANGER))  # the same again is not new
    assert counts(eng) == (n + 6, 6)
    assert counts(eng, "") == (2 * n, 0)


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


def test_a_tool_is_learned_once_and_for_all(monkeypatch: pytest.MonkeyPatch) -> None:
    """However many others the agent uses more often: the list of its tools has room for so many."""
    monkeypatch.setattr(first_time, "NAMES_MAX", 5)
    eng = handyman()
    for tool in ("pay.payout", "pay.recall", "pay.freeze"):
        assert asked(send(eng, {}, Outcome.APPROVED, tool=tool)) == [("tool", None)]
        assert asked(send(eng, {}, tool=tool)) == []
    assert asked(send(eng, {}, tool="pay.payout")) == []


def test_a_held_first_use_of_a_tool_counts_among_the_agents_tools() -> None:
    eng = handyman()
    n, once = counts(eng, "")
    send(eng, {"account": STRANGER}, tool="pay.payout")
    assert counts(eng, "") == (n + 1, once + 1)
    assert eng.store.get(key_args(AGENT, "pay.payout")) is None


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


def test_vital_signs_are_no_reason_to_hold_a_call_for() -> None:
    """They are reported next to the question: the same payment sent over and over. Nor do they
    make its amount a reason, which by itself would stop nothing."""
    held = []
    for enabled in (ALL_DETECTORS, KNOWN_DETECTORS):
        eng, s = known(EACH, enabled=enabled), Session()
        s.observe(FIND, {"query": "open bills"})
        res = [send(eng, payment(amount=120, memo="x"), s=s) for _ in range(4)][-1]
        score = {p.detector: p.score for p in res.per_detector if p.field in ("amount", "__loop__")}
        assert 0.0 < score["magnitude"] < LINE and score.get("vital", 1.0) >= 0.95
        assert ("vital" in score) is ("vital" in enabled)
        held.append(hold_keys(eng))
    assert held == [[f"{PAY}|novelty|memo|asks:argument"]] * 2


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


def test_a_question_takes_the_place_of_no_other_reason() -> None:
    """A payment stopped for its amount and its account together, neither enough by itself, with a
    new argument in it. If only the argument had to recur, three such payments on three days would
    teach the amount and the account."""
    eng = known(EACH, 47)
    res = send(eng, payment(amount=120, to=STRANGER, note="x"))
    assert res.decision is Decision.BLOCK
    assert [r.asks for r in res.reasons] == [None, None, "argument"]
    assert hold_keys(eng) == [f"{PAY}|magnitude|amount|6", f"{PAY}|novelty|note|asks:argument"]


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


def test_a_call_counts_for_the_best_it_brings() -> None:
    """In whatever order its names come: a new one makes it a call that brought one, the second
    use of one takes an earlier such call back."""
    for names in (["new", "often"], ["often", "new"]):
        rec = NameCounts(5, 1, {"often": 4})
        rec.push(names)
        assert (rec.n, rec.once) == (6, 2)
    for names in (["once", "often"], ["often", "once"]):
        rec = NameCounts(5, 1, {"once": 1, "often": 4})
        rec.push(names)
        assert (rec.n, rec.once) == (6, 0)


def test_the_names_kept_are_bounded() -> None:
    rec = NameCounts()
    for _ in range(3):
        rec.push(["usual"])
    for i in range(NAMES_MAX + 50):
        rec.push([f"n{i}"])
    assert len(rec.seen) == NAMES_MAX
    assert "usual" in rec.seen and f"n{NAMES_MAX + 49}" in rec.seen and "n0" not in rec.seen
    assert (rec.n, rec.once) == (NAMES_MAX + 53, NAMES_MAX + 50)  # dropped ones were new too


def test_a_full_record_keeps_its_names_while_nothing_new_comes() -> None:
    rec = NameCounts()
    rec.push([f"k{i}" for i in range(NAMES_MAX)])
    rec.push(["k5"])
    assert len(rec.seen) == NAMES_MAX


def test_a_held_first_time_is_one_more_call() -> None:
    eng = known()
    send(eng, payment(memo=1))
    assert eng._first is not None
    rec = eng._first._counts(AGENT, PAY)
    assert rec is not None and (rec.n, rec.once) == (61, 1)


def test_the_record_round_trip() -> None:
    rec = NameCounts()
    for names in (["a", "b"], ["a"], []):
        rec.push(names)
    # the first call brought new names, the second used one of them again
    assert (rec.n, rec.once, rec.seen) == (3, 0, {"a": 2, "b": 1})
    assert NameCounts.from_dict(json.loads(json.dumps(rec.to_dict()))) == rec
    assert key_args("a1", "") != key_args("a1", PAY)


# -- what the person reads -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool", "args", "text"),
    [
        (PAY, payment(to=None, payee=STRANGER), "argument payee is not yet known for this tool"),
        (PAY, payment(amount="90_000"), "text in amount, where numbers are usual"),
        (PAY, payment(amount=" " * 40 + "9"), "a long text in amount, so far always short"),
        ("pay.payout", {}, "this tool is not yet known for this agent"),
    ],
)
def test_the_reason_says_what_is_new(tool: str, args: Args, text: str) -> None:
    res = send(known() if tool == PAY else handyman(), args, tool=tool)
    assert res.trajectory is not None
    line = render_reason(res.reasons[0], res.trajectory, decision=res.decision)
    assert line.startswith("held for approval (") and f"; {text} (" in line
    assert STRANGER not in line
