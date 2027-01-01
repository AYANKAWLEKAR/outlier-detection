"""What docs/replay-report.md and the help say of the firewall, seen on small logs. The numbers in
the guide are checked in test_sample.py."""

from __future__ import annotations

import re
from collections.abc import Collection
from pathlib import Path
from typing import Any, Final

import pytest

from tests.replay_log.logs import (
    DAY,
    MINUTE,
    REFUND,
    T0,
    TOOLS,
    accounts,
    call,
    charge,
    late,
    odd,
    pay_back,
    refunds,
    report,
    word,
)

LISTED: Final = {"result_ids": [charge(1)]}
BUSY: Final = "far more new values of `account` in one day than were learned on the days before"


def refund(**args: Any) -> dict[str, Any]:
    return {"tool": REFUND, "args": {"charge": charge(1), "amount": 41} | args}


# -- what is unusual ------------------------------------------------------------------------------


@pytest.mark.parametrize("times", [4, 10])
def test_a_case_that_only_its_own_session_names(times: int, tmp_path: Path) -> None:
    """No case is ever in two sessions, so a new one is usual, however often it is named."""
    lines = [
        call(ts=T0 + i * 360 * MINUTE + n * MINUTE, session=i, args={"case": f"case-{i}"})
        for i in range(700 // times)
        for n in range(times)
    ]
    text = late(report(tmp_path, lines))
    assert text.endswith("0 of 200 calls blocked, 0 sent to a person.")


def test_one_case_after_the_other_in_a_session_that_never_ends(tmp_path: Path) -> None:
    lines = [
        call(ts=T0 + i * 360 * MINUTE + n * MINUTE, args={"case": f"case-{i}"})
        for i in range(140)
        for n in range(10)
    ]
    text = late(report(tmp_path, lines))
    assert "the value of `case` is not one of the usual ones. 0 blocked, 900 sent to a pers" in text


def test_an_argument_that_each_session_names_in_its_own_way(tmp_path: Path) -> None:
    """The name of a file or a flag, say. Once three sessions brought one, nobody is asked."""
    lines = [
        call(ts=T0 + i * 360 * MINUTE + n * MINUTE, session=i, args={f"set_{word(i)}": n % 3})
        for i in range(140)
        for n in range(5)
    ]
    assert late(report(tmp_path, lines)).endswith("0 of 200 calls blocked, 0 sent to a person.")


def test_the_day_after_a_busy_one(tmp_path: Path) -> None:
    """Twenty new accounts a day, then two hundred: 140 are flagged and not learned. So on the next
    day, with 190, a person is asked from the 181st on, although the day before had more."""
    text = late(report(tmp_path, accounts(*[20] * 30, 200, 190)))
    assert f"{BUSY}. 0 blocked, {140 + 10} sent to a person" in text


@pytest.mark.parametrize("profile", ["default", "hold-fixed", "strict"])
def test_a_busy_day_of_a_tool_that_is_said_to_read_and_of_another_one(
    profile: str, tmp_path: Path
) -> None:
    for tools in (TOOLS, None):
        text = report(tmp_path, accounts(*[20] * 30, 200), "--profile", profile, tools=tools)
        assert (BUSY in late(text)) == (tools is not None and profile != "default")
        said = "does not notice when far more is read in one day than before"
        assert (said in text) == (tools is None and profile != "default")


@pytest.mark.parametrize(("days", "new_again"), [(110, False), (111, True)])
def test_a_value_that_ten_thousand_others_came_after(
    days: int, new_again: bool, tmp_path: Path
) -> None:
    """One call a day with a hundred accounts each, those of the first ten calls are not kept. Then
    the four calls after them come again in one day."""
    lines = [call(ts=T0 - DAY + i, session="before", tool="Bash") for i in range(500)]
    for n, k in enumerate([*range(days), 10, 11, 12, 13]):
        ids = [f"cus_{100 * k + i:08d}" for i in range(100)]
        ts = T0 + min(n, days) * DAY + n * MINUTE
        lines.append(call(ts=ts, session=n, args={"account": ids}))
    text = late(report(tmp_path, lines))
    assert (BUSY.replace("account", "account[]") in text) == new_again


@pytest.mark.parametrize("profile", ["default", "hold-fixed", "strict"])
def test_a_sum_leaves_out_what_was_flagged_and_not_learned(profile: str, tmp_path: Path) -> None:
    """Four refunds of 900 within a minute, and then one of a usual size."""
    run = [x for a in (900, 900, 900, 900, 44) for x in (LISTED, refund(amount=a))]
    lines = [*refunds(320), *odd(*run, gap=5000)]
    text = late(report(tmp_path, lines, "--profile", profile))
    assert "`amount` is higher than usual. 4 blocked, 0 sent to a person" in text
    said = "`amount` adds up to more in a short time than usual. 1 blocked, 0 sent to a person"
    assert (said in text) == (profile == "default")


# -- what comes before it -------------------------------------------------------------------------


def test_sessions_that_all_begin_with_the_step_too_far_back(tmp_path: Path) -> None:
    """Each has an approval, five looks and a payment, and then an approval before every payment.
    Once ten have shown how a session begins, the first payment of each is blocked. The rule has no
    second share."""
    steps = ["approve", *(f"look_{x}" for x in "abcde"), "pay", *["approve", "pay"] * 30]
    lines = [
        call(ts=T0 + i * 360 * MINUTE + n * MINUTE, session=i, tool=f"desk.{step}")
        for i in range(20)
        for n, step in enumerate(steps)
    ]
    text = report(tmp_path, lines, tools=None)
    said = "`desk.approve` was not one of the last 4 calls that ran before it in the session"
    assert f"`desk.pay`: {said}; it usually is. 10 blocked, 0 sent to a person" in late(text)
    assert "after `desk.approve`, at most 4 calls later, in 97 % of 615 calls.\n" in text


@pytest.mark.parametrize("profile", ["default", "hold-fixed", "strict"])
def test_a_failed_call_is_a_step(profile: str, tmp_path: Path) -> None:
    """A refused one only with the default profile, also where it came too early."""
    lines = [
        call(ts=T0 + i * 180 * MINUTE + n * MINUTE, session=i, tool=f"desk.{step}")
        for i in range(300)
        for n, step in enumerate(("approve", "pay"))
    ]
    never = "no call of `desk.approve` ran before it in the session; one usually does"
    ran = "" if profile == "default" else " that ran"
    far = f"`desk.approve` was not one of the last 4 calls{ran} before it in the session; it"
    look, pay = {"tool": "desk.look"}, {"tool": "desk.pay"}
    for how, is_step in ({"ok": False}, True), ({"refused": True}, profile == "default"):
        step: dict[str, Any] = {"tool": "desk.approve"} | how
        for run, said in (odd(look, step, pay), []), (odd(step, *[look] * 4, pay), [far]):
            text = late(report(tmp_path, [*lines, *run], "--profile", profile, tools=None))
            named = [x for x in (never, far) if f"`desk.pay`: {x}" in text]
            assert named == (said if is_step else [never])


OPEN: Final = [
    {"name": "open", "annotations": {"readOnlyHint": True}},
    {"name": "save", "annotations": {"readOnlyHint": False}},
]
ALL: Final = ("default", "hold-fixed", "strict")


@pytest.mark.parametrize(
    ("form", "from_argument", "from_result", "from_ids"),
    [
        (lambda i: f"CASE#{1000 + i}", ("strict",), (), ALL),
        (lambda i: 70000 + i, ("strict",), (), ()),
        (lambda i: str(70000 + i), ("strict",), (), ()),
        (lambda i: str(700_000_000_000_000_000 + i), ALL, ALL, ALL),
    ],
)
def test_which_ids_lead_to_a_rule(
    form: Any, from_argument: Collection[str], from_result: Collection[str],
    from_ids: Collection[str], tmp_path: Path,
) -> None:  # fmt: skip
    """As the help says. A case is opened before it is saved: the call that opens it is given the
    case, or returns it, or the log has it in ``result_ids``."""
    ways = (
        (lambda v: {"args": {"case": v}}, from_argument),
        (lambda v: {"result": [{"case": v}]}, from_result),
        (lambda v: {"result_ids": [v]}, from_ids),
    )
    for opened, profiles in ways:
        lines = [
            call(ts=T0 + i * 60 * MINUTE + n, session=i, tool=f"desk.{tool}", **what)
            for i in range(150)
            for n, (tool, what) in enumerate(
                (("open", opened(form(i))), ("save", {"args": {"case": form(i)}}))
            )
        ]
        for profile in ALL:
            text = report(tmp_path, lines, "--profile", profile, tools=OPEN)
            rule = re.search("`case` of `desk.save` (names )?was (looked up|read) earlier", text)
            assert (rule is not None) == (profile in profiles), (profile, profiles)


@pytest.mark.parametrize(
    ("unlisted", "share", "hold_fixed", "strict"),
    [(5, 97, "1 blocked, 0", "1 blocked, 0"), (19, 92, "0 blocked, 1", "1 blocked, 0"),
     (31, 87, "0 blocked, 1", "0 blocked, 1")],
)  # fmt: skip
def test_how_often_something_was_looked_up_decides_what_happens(
    unlisted: int, share: int, hold_fixed: str, strict: str, tmp_path: Path
) -> None:
    """Every second one of the first refunds is of a charge that nobody listed, so many in all. The
    last one is as well."""
    lines = list(refunds(250))
    for x in lines[21::4][:unlisted]:
        x["args"]["charge"] = charge(9999)
    for profile, said in (("hold-fixed", hold_fixed), ("strict", strict)):
        text = report(tmp_path, [*lines, *odd(LISTED, pay_back(9998))], "--profile", profile)
        assert f"`charge` of `{REFUND}` was looked up earlier in the session {share} % of" in text
        words = "the value of `charge` was not looked up earlier in the session; it usually is"
        assert f"{words}. {said} sent to a person, in 1 session, first at line 502" in late(text)


def in_parts(looked_up: bool) -> list[dict[str, Any]]:
    """Two hundred sessions that each refund a charge of their own in ten parts."""
    first = {"result_ids": [charge(1)]}
    return [
        call(ts=T0 + i * 72 * MINUTE + n * MINUTE, session=i)
        | (refund(charge=charge(i), amount=40 + (i + n) % 9) if n else first)
        | ({"result_ids": [charge(i)]} if looked_up and not n else {})
        for i in range(200)
        for n in range(11)
    ]


@pytest.mark.parametrize(
    ("profile", "looked_up", "given"),
    [
        ("default", "100 % of the time (1,990 cases)", "90 % of the time (1,990 cases)"),
        ("hold-fixed", "100 % of the time (199 cases)", None),
        ("strict", "100 % of the time (199 cases)", None),
    ],
)
def test_a_session_that_names_an_id_ten_times_is_one_case(
    profile: str, looked_up: str, given: str | None, tmp_path: Path
) -> None:
    """One that was given its charge did not look it up nine times."""
    for way, words in ((True, looked_up), (False, given)):
        text = report(tmp_path, in_parts(way), "--profile", profile)
        rule = re.search(f"`charge` of `{REFUND}` was looked up earlier in the session (.*).", text)
        assert (rule and rule[1]) == words
        if profile != "default":
            assert late(text).endswith("0 of 1,700 calls blocked, 0 sent to a person.")


# -- what is learned ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("made", "flagged", "learned"),
    [
        (lambda day: pay_back(9000 + day), 5, 3),  # of a charge that nobody listed
        (lambda day: refund(note=10**day), 3, 1),  # a new argument
        (lambda day: refund(amount=600 + 90 * day), 5, 3),
        (lambda day: refund(amount=500 * 10**day), 5, 0),
        (lambda day: refund(amount="about 40"), 3, 1),
        (lambda day: refund(amount=f"about 4{day}"), 5, 3),
        (lambda day: {"args": {"customer": "somebody"}}, 3, 1),
        (lambda day: {"args": {"customer": f"somebody {day}"}}, 5, 0),
        (lambda day: {"args": {"customer": f"somebody {day} " + "and somebody else " * 3}}, 3, 1),
    ],
)  # fmt: skip
def test_what_is_the_same_on_another_day(
    made: Any, flagged: int, learned: int, tmp_path: Path
) -> None:
    """On five days, in one session each: how often it is flagged and how often learned."""
    lines = list(refunds(320))
    for day in range(5):
        at = {"ts": T0 + (60 + day) * DAY, "session": f"odd-{day}"}
        listed, call_ = odd(LISTED, made(day))
        lines += [listed | at, call_ | at]
    said = re.findall(
        r"(\d) blocked, (\d) sent[^.]*\.(?: (\d) of them)?", late(report(tmp_path, lines))
    )
    ((blocked, asked, kept),) = said
    assert (int(blocked) + int(asked), int(kept or 0)) == (flagged, learned)
