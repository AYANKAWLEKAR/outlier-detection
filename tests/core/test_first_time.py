"""``ask_first_time``: a person is asked when an agent uses a tool, or gives a tool an argument, for
the first time, and never more than asked (``docs/decisions/020-opt-in-profiles.md``)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import pytest

from agentfw.core.by_session import SESSIONS_MIN
from agentfw.core.config import EngineConfig
from agentfw.core.detectors import first_time
from agentfw.core.detectors.first_time import (
    ASKED_MAX,
    NAMES_MAX,
    TEXTS_MAX,
    NameCounts,
    Use,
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


def counts(eng: Engine, tool: str = PAY) -> NameCounts:
    rec = eng.store.get(key_args(AGENT, tool))
    assert isinstance(rec, NameCounts)
    return rec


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
        ("long", "note", "the usual one " * 9),
    ],
)
def test_the_name_of_an_argument_cannot_stand_for_a_kind_of_text(
    name: str, kind: str, arg: str, text: str
) -> None:
    """Whoever writes the call chooses its names, also one the record could keep for itself."""
    eng = known(EACH)
    send(eng, payment(note="as usual"), Outcome.APPROVED)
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
    "an amount padded to a long text": (payment(amount="90000" + " " * 35), ("text", "amount")),
    "a target padded to a long text": (payment(to=STRANGER + " " * 20), ("plain", "to")),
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
    # ``e.f`` and ``h`` say nothing; ``b`` and ``c`` are there, without a value of their own
    assert argument_names(e) == {"a": True, "b[]": False, "c[]": False, "c[].d": True, "g": True}
    e = Session().env(PAY, {"i": [None, 7], "j": [None, "x" * 50], "k": [{}, "x"]})
    assert argument_names(e) == {"i[]": True, "j[]": True, "k[]": True}
    assert argument_names(replace(e, flat_args={"m": ()}, derived={})) == {}


def test_an_argument_that_was_always_null_was_never_used() -> None:
    eng = Engine(ON, hints=HINTS)
    for i in range(60):
        send(eng, {**payment(i), "payee": None}, Outcome.APPROVED)
    res = send(eng, payment(to=None, payee=STRANGER))
    assert (res.decision, asked(res)) == (ASK, [("argument", "payee")])


def test_a_value_in_a_list_that_held_none_is_a_first_time() -> None:
    """Where a list of objects was usual, addresses in it say something else: none was seen there,
    so nobody judges where they lead."""
    usual: Args = {"to": [{"mail": "u@firm1.example"}]}
    empty: Args = {"to": []}
    eng = known(EACH)
    for _ in range(60):
        send(eng, usual, Outcome.APPROVED, tool=MAIL)
    news: list[Args] = [{"to": ["x@evil.example"]}, {"to": ["x" * 50]}, {"to": [7]}]
    for args in news:
        res = send(eng, args, Outcome.DENIED, tool=MAIL)
        assert (res.decision, asked(res)) == (ASK, [("argument", "to[]")])
    for args in (usual, empty):
        assert asked(send(eng, args, tool=MAIL)) == []
    send(eng, {"to": ["x@firm1.example"]}, Outcome.APPROVED, tool=MAIL)
    assert asked(send(eng, {"to": ["y@firm1.example"]}, tool=MAIL)) == []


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


def test_a_word_for_yes_or_no_is_a_text_like_any_other() -> None:
    """Only where the value was always one of the two is it a switch."""
    res = send(known(), payment(amount="true", to="False"))
    assert asked(res) == [("text", "amount"), ("plain", "to")]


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
    assert 'unusual text in "to": not just an id, address or link' in said


@pytest.mark.parametrize(
    "to",
    [
        "u@firm1.example",
        " u@firm1.example ",
        "U <u@firm1.example>",
        "u@firm1.example, n@firm2.example",
        '"N, A" <n@firm2.example>',
    ],
)
def test_an_address_in_any_usual_form_is_not(to: str) -> None:
    """It is judged by where it leads, so nobody has to say yes to the form. A yes would let every
    other text in."""
    assert asked(send(mailer(), {"to": to}, tool=MAIL)) == []
    evil = to.replace("firm1", "evil").replace("firm2", "evil")
    assert send(mailer(), {"to": evil}, tool=MAIL).decision is Decision.BLOCK


@pytest.mark.parametrize(
    ("kind", "arg", "yes", "later"),
    [
        ("text", "amount", "1,200", "900,000"),
        ("text", "amount", "1,200", "EUR 9.000.000"),
        ("text", "amount", "1200" + " " * 36, "900000" + " " * 34),
        ("plain", "to", "AP ap@firm1.example", "team: x@evil.example, u3@firm1.example;"),
        ("plain", "to", "AP ap@firm1.example", "u@firm1.example\r\nBcc: x@evil.example"),
        ("plain", "to", "the usual one " * 3, "x at evil.example" + " " * 25),
    ],
)
def test_a_yes_to_one_text_is_no_yes_to_the_next(kind: str, arg: str, yes: str, later: str) -> None:
    """Where numbers or addresses are usual no other check reads what a text says."""
    eng = mailer()
    mail: Args = {"to": "u@firm1.example"}
    usual, tool = (payment(), PAY) if arg == "amount" else (mail, MAIL)
    assert asked(send(eng, {**usual, arg: yes}, Outcome.APPROVED, tool=tool)) == [(kind, arg)]
    for _ in range(3):
        res = send(eng, {**usual, arg: later}, Outcome.DENIED, tool=tool)
        assert (res.decision, asked(res)) == (ASK, [(kind, arg)])
    assert asked(send(eng, usual, tool=tool)) == []


def test_the_very_text_that_was_let_through_is_known() -> None:
    """``"all"`` where a number is usual, ``"me"`` where an id is."""
    eng = mailer()
    cases: list[tuple[Args, str, tuple[str, str]]] = [
        (payment(amount="all"), PAY, ("text", "amount")),
        ({"to": "me"}, MAIL, ("plain", "to")),
    ]
    for args, tool, what in cases:
        assert asked(send(eng, args, Outcome.APPROVED, tool=tool)) == [what]
        assert asked(send(eng, args, tool=tool)) == []


def test_let_through_a_text_is_ordinary_after_three_sessions_on_three_days() -> None:
    eng = known(EACH)
    for day in range(1, 4):
        assert asked(send(eng, payment(amount="all"), day=day)) == [("text", "amount")]
    assert asked(send(eng, payment(amount="all"), day=4)) == []
    assert asked(send(eng, payment(amount="all of it"), day=4)) == [("text", "amount")]


def test_texts_that_keep_coming_end_the_question() -> None:
    """More than 15 % of the latest fifty calls with the argument, however many came before: then
    the agent writes its amounts that way."""
    eng = known(n=200)
    asks = [asked(send(eng, payment(amount=f"{i},000"), Outcome.APPROVED)) for i in range(1, 21)]
    assert asks == [[("text", "amount")]] * 8 + [[]] * 12


def test_now_and_then_a_text_stays_a_question() -> None:
    """One call in ten: the engine cannot judge them, and they are not what is usual."""
    eng, n = known(), 0
    for i in range(300):
        text = i % 10 == 0
        res = send(eng, payment(i, **({"amount": f"{i},000"} if text else {})), Outcome.APPROVED)
        assert bool(asked(res)) is text, i
        n += text
    assert n == 30


def test_the_texts_kept_are_bounded() -> None:
    """The latest of them, and none where texts are usual anyway."""
    eng = known()
    for i in range(12 * (TEXTS_MAX + 5)):
        amount: object = 50 if i % 12 else f"{i},000"
        send(eng, payment(i, amount=amount, memo=f"bill {i}"), Outcome.APPROVED)
    seen = counts(eng).seen
    assert len(seen["amount"].texts) == TEXTS_MAX and "0,000" not in seen["amount"].texts
    assert len(seen["memo"].texts) < 10


def test_a_text_that_keeps_coming_is_kept() -> None:
    use = Use()
    for i in range(TEXTS_MAX):
        use.push({"text": ["n/a", f"{i},000"]}, rare=1.0)
    assert len(use.texts) == TEXTS_MAX and "n/a" in use.texts and "0,000" not in use.texts


def test_a_long_text_is_ordinary_where_words_or_a_link_say_what_it_is() -> None:
    """A note is short or long, and a long link is judged by where it leads: one yes is enough.
    Padded with blanks an account is neither."""
    words = "please add this to the usual monthly bill"
    link = "https://firm.example/bills/2026/12/ap/4711"
    eng = mailer(note=[f"note {i}" for i in range(60)], link=[f"https://firm.example/{i}"
                 for i in range(60)])  # fmt: skip
    for more, what in (({"note": words}, "note"), ({"link": link}, "link")):
        args: Args = {"to": "u@firm1.example", **more}
        assert asked(send(eng, args, Outcome.APPROVED, tool=MAIL)) == [("long", what)]
        assert asked(send(eng, args, tool=MAIL)) == []


LONG: Final = {
    "to": ("Accounts Payable Department {}<u{}@firm1.example>", "of the Firm "),
    "link": ("https://firm.example/services/{}incoming/{:05d}", "bills/"),
}


def usually_long(arg: str, i: int) -> str:
    text, more = LONG[arg]
    return text.format(more * (i % 5), i)


@pytest.mark.parametrize(
    ("arg", "strange"),
    [
        (
            "to",
            ["Accounts Payable Department <x@evil.example> thanks", "AP <x@evil.example> thanks"],
        ),
        ("link", ["//evil.example/services/bills/incoming/00007", "evil.example/in/7"]),
    ],
)
def test_where_long_texts_name_a_place_one_that_does_not_is_asked_about(
    arg: str, strange: list[str]
) -> None:
    """A long text is kept by its length, so the length was all that spoke for these: links and
    recipients with a name to them mostly are that long. Each is asked about, whatever a person said
    to the last."""
    off, eng = known(OFF), known()
    for i in range(60):
        for each in (off, eng):
            send(each, {arg: usually_long(arg, i)}, Outcome.APPROVED, tool=MAIL)
    for text in strange:
        assert send(off, {arg: text}, Outcome.DENIED, tool=MAIL).decision is Decision.ALLOW
        res = send(eng, {arg: text}, Outcome.DENIED, tool=MAIL)
        assert (res.decision, asked(res)) == (ASK, [("plain", arg)])
    for _ in range(3):
        assert asked(send(eng, {arg: strange[0]}, Outcome.APPROVED, tool=MAIL)) == [("plain", arg)]
    assert asked(send(eng, {arg: usually_long(arg, 61)}, tool=MAIL)) == []


def test_a_recipient_that_can_be_read_does_not_speak_for_the_next() -> None:
    eng = known()
    for i in range(60):
        send(eng, {"to": [usually_long("to", i)]}, Outcome.APPROVED, tool=MAIL)
    two: Args = {
        "to": [usually_long("to", 3), "Accounts Payable Department <x@evil.example> thanks"]
    }
    assert asked(send(eng, two, tool=MAIL)) == [("plain", "to[]")]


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
    """Fewer than ten values say nothing about what is usual (spec 6.2)."""
    for boss in ("boss{}@firm0.example", "The Head of the Department <boss{}@firm0.example>"):
        for n, asks in ((9, []), (10, [("plain", "cc")])):
            eng = mailer(cc=[boss.format(i) for i in range(n)])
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
    assert "5 further things in its arguments are new or unusual" in render_reason(
        res.reasons[-1], res.trajectory
    )
    keys = sum(k.startswith(f"{PAY}|novelty|") for k in hold_keys(eng))
    assert keys == ASKED_MAX + 1


def test_what_is_beyond_the_bound_may_be_a_text_in_a_known_argument() -> None:
    """The line for the rest speaks of all of them, so it does not call them unknown arguments."""
    names = [f"n{i:03d}" for i in range(ASKED_MAX + 2)]
    numbers: dict[str, Any] = {name: range(60) for name in names}
    eng = mailer(EACH, **numbers)
    usual: Args = {"to": "u@firm1.example"} | dict.fromkeys(names, 7)
    assert asked(send(eng, usual, tool=MAIL)) == []
    res = send(eng, usual | dict.fromkeys(names, "ask Bob"), tool=MAIL)
    assert asked(res) == [*(("text", n) for n in names[:ASKED_MAX]), ("more", None)]
    assert res.trajectory is not None
    said = render_reason(res.reasons[-1], res.trajectory)
    assert "2 further things in its arguments are new or unusual" in said


def test_a_range_of_lines_is_no_switch() -> None:
    eng = mailer(EACH.replace(learn_per_call=True), lines=[[1, 20 + i] for i in range(60)])
    assert asked(send(eng, {"to": "u@firm1.example", "lines": [0, 40]}, tool=MAIL)) == []


def test_once_approved_it_is_not_asked_again() -> None:
    eng = known()
    args = payment(to=None, payee=STRANGER)
    assert send(eng, args, Outcome.DENIED).decision is ASK
    assert send(eng, args, Outcome.APPROVED).decision is ASK
    assert asked(send(eng, args)) == []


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


@pytest.mark.parametrize("times", [2, 3])
def test_so_do_names_that_are_each_used_a_few_times(times: int) -> None:
    """An order is made, changed and closed: every second or third call brings a new name."""
    eng = known()
    asks = [
        send(eng, payment(metadata={f"order {i // times}": "x"}), Outcome.APPROVED).decision is ASK
        for i in range(120)
    ]
    assert asks[0] and not any(asks[12 * times :])


@pytest.mark.parametrize("cfg", [ON, EACH.replace(learn_per_call=True)])
@pytest.mark.parametrize("outcome", [Outcome.APPROVED, Outcome.ALLOWED])
def test_names_that_are_data_say_nothing_about_another_place(
    cfg: EngineConfig, outcome: Outcome
) -> None:
    """Every payment has an order of its own in ``metadata``. A payee beside that object, or in
    another one, is as new as ever."""
    eng = known(cfg)
    usual: dict[str, Any] = {"labels": {"team": "a"}}
    order: dict[str, Any]
    for i in range(120):
        order = {} if i < 60 else {"metadata": {f"order {i}": "x"}}
        send(eng, payment(**usual, **order), Outcome.APPROVED if i < 60 else outcome)
    order = {"metadata": {"order 1000": "x"}}
    assert send(eng, payment(**usual, **order), Outcome.DENIED).decision is Decision.ALLOW
    for more, name in (
        ({**usual, "payee": STRANGER}, "payee"),
        ({"labels": {"team": "a", "payee": STRANGER}}, "labels.payee"),
        ({**usual, "pay_out": {"to": STRANGER}}, "pay_out.to"),
    ):
        res = send(eng, payment(**more, **order), Outcome.DENIED)
        assert res.decision is ASK
        assert [p.field for p in res.per_detector if p.score >= LINE] == [name]


def test_what_was_new_long_ago_does_not_count() -> None:
    """A tool whose arguments were all new at first, and are all known by now."""
    eng = Engine(ON, hints=HINTS)
    for i in range(300):
        send(eng, payment(i, **{f"x{i % 60}": 1}), Outcome.APPROVED)
    assert counts(eng).rate() < 0.01
    assert asked(send(eng, payment(payee=STRANGER))) == [("argument", "payee")]


@pytest.mark.parametrize("width", [128, 200, 255])
def test_a_record_with_many_texts_has_room_for_new_arguments(width: int) -> None:
    """A customer's record has two hundred fields, some thirty of them in a call."""
    eng = Engine(ON, hints=HINTS)
    for i in range(200):
        fields: Args = {f"f{(i * 30 + k) % width}": f"text {k}" for k in range(30)}
        send(eng, fields, Outcome.APPROVED)
    assert asked(send(eng, {"f1": "text", "payee": STRANGER})) == [("argument", "payee")]


@pytest.mark.parametrize("n", [20, 53, 400])
def test_one_call_with_many_new_names_does_not_end_the_question(n: int) -> None:
    """It is one call that brought something new, however much."""
    eng = known()
    send(eng, payment(**{f"x{i}": 1 for i in range(n)}), Outcome.APPROVED)
    res = send(eng, payment(to=None, payee=STRANGER))
    assert (res.decision, asked(res)) == (ASK, [("argument", "payee")])


def test_a_held_call_counts_once_for_the_names_it_brings() -> None:
    """However many they are, and beside an amount that is held for its size all the same. A text of
    a new kind brings no name."""
    eng, n = known(EACH), 60
    assert (counts(eng).n, counts(eng).rate()) == (n, 0.0)
    for i, args in enumerate(
        (payment(payee=STRANGER), payment(memo="x", note="y"), payment(amount=900_000, bank="z")),
        start=1,
    ):
        send(eng, args)
        assert (counts(eng).n, round(counts(eng).fresh[""][0])) == (n + i, i)
    send(eng, payment(payee=STRANGER))  # the same again is not new
    for args in (payment(amount="90_000"), payment(to="my sister"), payment(to="x" * 50)):
        assert asked(send(eng, args)) != []
    assert counts(eng).n == n + 3
    assert counts(eng, "").n == 2 * n
    assert "payee" not in counts(eng).seen


def test_a_held_call_counts_where_its_names_are_new() -> None:
    """The first order brings the object they stand in. The next two are new in there only."""
    eng = known(EACH)
    send(eng, payment(metadata={"order 1": "x"}), Outcome.APPROVED)
    assert counts(eng).fresh == {"": (1.0, 61), "metadata": (1.0, 61)}
    assert asked(send(eng, payment(metadata={"order 2": "x", "order 3": "x"}))) != []
    assert counts(eng).n == 62 and counts(eng).fresh[""] == (1.0, 61)
    assert round(counts(eng).fresh["metadata"][0]) == 2


def test_names_past_those_a_person_reads_count_as_well() -> None:
    """Sixteen known arguments with a strange text in each, and after them one with a new name."""
    eng, usual = Engine(EACH, hints=HINTS), [f"part_{i:02d}" for i in range(ASKED_MAX)]
    for i in range(60):
        send(eng, dict.fromkeys(usual, i % 50 + 40), Outcome.APPROVED)
    res = send(eng, {**dict.fromkeys(usual, "90_000"), "payee": STRANGER})
    assert asked(res) == [*(("text", x) for x in usual), ("more", None)]
    assert (counts(eng).n, round(counts(eng).fresh[""][0])) == (61, 1)


def test_more_than_a_person_reads_and_no_new_name_counts_nothing() -> None:
    """Else each held call of that kind makes a new name look rarer than it is."""
    eng, usual = Engine(EACH, hints=HINTS), [f"part_{i:02d}" for i in range(ASKED_MAX + 2)]
    for i in range(60):
        send(eng, dict.fromkeys(usual, i % 50 + 40), Outcome.APPROVED)
    assert asked(send(eng, dict.fromkeys(usual, "90_000")))[-1] == ("more", None)
    assert counts(eng).n == 60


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
    n, rate = counts(eng, "").n, counts(eng, "").rate()
    send(eng, {"account": STRANGER}, tool="pay.payout")
    assert counts(eng, "").n == n + 1
    assert counts(eng, "").rate() > rate + 0.01
    assert eng.store.get(key_args(AGENT, "pay.payout")) is None


def test_an_agent_that_often_tries_new_tools_says_so_itself() -> None:
    eng = handyman()
    decisions = [send(eng, {}, tool=f"lab.test_{i}").decision for i in range(40)]
    assert decisions[0] is ASK and decisions[-1] is Decision.ALLOW


# -- a switch --------------------------------------------------------------------------------------

SHARE: Final = "files.share"


def sharer(value: bool | int | str = False, n: int = 60) -> Engine:
    """An agent that shares files, always with ``public`` as given."""
    eng = Engine(EACH, hints={SHARE: ToolHint(kind="write")})
    for i in range(n):
        send(eng, {"note": f"file {i % 7}", "public": value}, Outcome.APPROVED, tool=SHARE)
    return eng


@pytest.mark.parametrize(
    ("usual", "other"),
    [(False, True), (True, False), (0, 1), ("false", "True"), (False, "true"), (False, 1)],
)
def test_a_switch_turned_the_other_way_is_asked_about_once(
    usual: bool | int | str, other: bool | int | str
) -> None:
    eng = sharer(usual)
    assert asked(send(eng, {"note": "file 1", "public": usual}, tool=SHARE)) == []
    turned: Args = {"note": "file 1", "public": other}
    for outcome in (Outcome.DENIED, Outcome.APPROVED):
        res = send(eng, turned, outcome, tool=SHARE)
        assert (res.decision, asked(res)) == (ASK, [("switch", "public")])
    assert res.trajectory is not None
    line = render_reason(res.reasons[0], res.trajectory)
    assert '"public" is turned the other way for the first time' in line
    assert asked(send(eng, turned, tool=SHARE)) == []


def test_a_switch_that_goes_both_ways_is_not_asked_about() -> None:
    eng = sharer()
    for i in range(20):
        send(eng, {"note": "file 1", "public": i == 3}, Outcome.APPROVED, tool=SHARE)
    for public in (False, True):
        assert asked(send(eng, {"note": "file 1", "public": public}, tool=SHARE)) == []


def test_where_little_is_known_a_switch_is_not_asked_about() -> None:
    """Fewer than ten values do not make it one (spec 6.2). What came among them is remembered."""
    eng = sharer(n=0)
    for i in range(60):
        more = {"public": i == 0} if i < 10 else {}
        send(eng, {"note": f"file {i % 7}", **more}, Outcome.APPROVED, tool=SHARE)
    assert asked(send(eng, {"note": "file 1", "public": True}, tool=SHARE)) == []
    for n, asks in ((9, []), (10, [("switch", "public")])):
        eng = sharer(n=0)
        for i in range(60):
            more = {"public": False} if i < n else {}
            send(eng, {"note": f"file {i % 7}", **more}, Outcome.APPROVED, tool=SHARE)
        assert asked(send(eng, {"note": "file 1", "public": True}, tool=SHARE)) == asks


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


def push(rec: NameCounts, *names: str) -> None:
    rec.push({x: {} for x in names})


def test_the_rate_is_that_of_the_latest_calls() -> None:
    """Of all calls while they are few. The first has only new names, which says nothing."""
    rec = NameCounts()
    assert rec.rate() == 0.0
    for i in range(9):
        push(rec, "often", *(["a", "b"] if i == 4 else []))
        assert (rec.rate() > 0.0) is (i >= 4)
    assert rec.rate() == pytest.approx(1 / 8, abs=0.01)
    for i in range(1000):
        push(rec, "often", *([f"n{i}"] if i % 4 == 0 else []))
    assert rec.rate() == pytest.approx(0.25, abs=0.02)
    for _ in range(500):
        push(rec, "often")
    assert rec.rate() < 1e-4 and rec.n == 1509


def test_a_name_is_new_until_it_holds_a_value() -> None:
    """A call is asked about for its first value, so that is what counts."""
    rec = NameCounts()
    for _ in range(9):
        rec.push({"a": {}, "copies[]": None})
    assert rec.rate() == 0.0 and rec.is_new("copies[]", holds=True)
    assert not rec.is_new("copies[]", holds=False) and rec.is_new("b", holds=False)
    rec.push({"a": {}, "copies[]": {}})
    assert rec.fresh == {"": (1.0, 10)} and not rec.is_new("copies[]", holds=True)
    rec.push({"a": {}, "copies[]": {}})
    assert rec.fresh == {"": (1.0, 10)}


def test_a_name_is_new_in_the_part_of_it_that_is_known() -> None:
    """The next order is new among the orders and not among the arguments. An object nobody had is
    new where it stands, and so is all that is in it."""
    rec = NameCounts()
    push(rec, "to", "metadata.order 1", "lines[].amount", "lines[].tax.rate", "x.y.z")
    new = ["cc", "metadata.order 2", "lines[].tax.sum", "lines[].fee.sum", "to.id", "a.b.c", "x.z"]
    assert rec.places(new) == {
        "cc": [""],
        "metadata.order 2": ["metadata"],
        "lines[].tax.sum": ["lines[].tax"],
        "lines[].fee.sum": ["lines[]", "lines[].fee"],
        "to.id": ["", "to"],
        "a.b.c": ["", "a", "a.b"],
        "x.z": ["x"],
    }


def test_each_place_has_its_own_rate() -> None:
    rec = NameCounts()
    for i in range(101):
        push(rec, "to", *([f"orders.{i}"] if i % 4 == 0 else []), *(["cc"] if i == 60 else []))
    assert rec.rate("orders") == pytest.approx(0.25, abs=0.03)
    assert rec.rate() == pytest.approx(0.98**40 * (1 - 0.98) / (1 - 0.98**100), rel=0.01)
    assert rec.rate("lines[]") == 0.0


def test_a_new_object_counts_in_itself_as_well() -> None:
    """Or its first name would be missing from the names it brings."""
    rec = NameCounts()
    push(rec, "to")
    push(rec, "to", "orders.1")
    assert rec.rate() == rec.rate("orders") == 1.0
    push(rec, "to", "orders.2")
    assert rec.rate() < 0.5 < rec.rate("orders") == pytest.approx(1.0)


def test_the_dots_of_a_tools_id_are_no_place() -> None:
    rec = NameCounts()
    for i in range(20):
        rec.push({"crm.find": {}, f"lab.test_{i}": {}}, nested=False)
    assert list(rec.fresh) == [""] and rec.rate() == pytest.approx(1.0)


def test_the_share_of_a_kind_is_that_of_the_latest_uses() -> None:
    use = Use()
    for i in range(400):
        use.push({"plain": ()} if i >= 380 else {})
    assert use.share("plain") == pytest.approx(1 - 0.98**20, abs=0.001)
    assert use.share("long") == 0.0
    for _ in range(200):
        use.push({})
    assert use.share("plain") < 0.01 and use.n == 600


def test_the_names_kept_are_bounded() -> None:
    rec = NameCounts()
    for _ in range(3):
        push(rec, "usual")
    for i in range(NAMES_MAX + 50):
        push(rec, f"n{i}")
    assert len(rec.seen) == NAMES_MAX
    assert "usual" in rec.seen and f"n{NAMES_MAX + 49}" in rec.seen and "n0" not in rec.seen
    assert rec.n == NAMES_MAX + 53 and rec.rate() > 0.99  # dropped ones were new too


def test_the_places_kept_are_bounded() -> None:
    """Also those of one session. What went longest without a new name goes first, so the arguments
    themselves are always among them."""
    rec = NameCounts()
    for i in range(SESSIONS_MIN):
        rec.push({"usual": {}}, session=f"s{i}")
    for i in range(NAMES_MAX + 20):
        rec.push({f"object {i}.x": {}}, session="busy")
    assert len(rec.fresh) == NAMES_MAX
    assert {"", f"object {NAMES_MAX + 19}"} < set(rec.fresh) and "object 0" not in rec.fresh
    assert rec.rate() == pytest.approx(1.0, abs=0.01)
    *first, busy = rec.sessions.values()
    assert not any(first) and len(busy) == NAMES_MAX and "" in busy


def test_a_full_record_keeps_its_names_while_nothing_new_comes() -> None:
    rec = NameCounts()
    push(rec, *(f"k{i}" for i in range(NAMES_MAX)))
    push(rec, "k5")
    assert len(rec.seen) == NAMES_MAX


def test_the_record_round_trip() -> None:
    rec = NameCounts()
    rec.push({"a": {}, "b": {}})
    for _ in range(9):
        push(rec, "a")
    rec.push({"a": {"text": ["1,200"], "plain": ["1,200"]}, "c": {"true": []}}, 0.15)
    assert (rec.n, {k: u.n for k, u in rec.seen.items()}) == (11, {"a": 11, "b": 1, "c": 1})
    assert rec.rate() > 0.0 and list(rec.seen["a"].texts) == ["1,200"]
    push(rec, "d.x.y")
    assert set(rec.fresh) == {"", "d", "d.x"}
    assert NameCounts.from_dict(json.loads(json.dumps(rec.to_dict()))) == rec
    assert key_args("a1", "") != key_args("a1", PAY)


# -- what the person reads -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool", "args", "text"),
    [
        (PAY, payment(to=None, payee=STRANGER), 'argument "payee" is not yet known for this tool'),
        (PAY, payment(amount="90_000"), 'text in "amount", where numbers are usual'),
        (PAY, payment(amount=" " * 40 + "9"), 'text in "amount", where numbers are usual'),
        (MAIL, {"to": "u@firm1.example", "note": "x " * 25}, 'unusually long text in "note"'),
        ("pay.payout", {}, "this tool is not yet known for this agent"),
    ],
)
def test_the_reason_says_what_is_new(tool: str, args: Args, text: str) -> None:
    of = {PAY: known, MAIL: lambda: mailer(note=["as usual"] * 60)}
    res = send(of.get(tool, handyman)(), args, tool=tool)
    assert res.trajectory is not None
    line = render_reason(res.reasons[0], res.trajectory, decision=res.decision)
    assert line.startswith("held for approval (") and f"; {text} (" in line
    assert STRANGER not in line
