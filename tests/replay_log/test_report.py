"""The report, as somebody reads it who has never heard of the engine."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Iterator
from pathlib import Path
from typing import Any, Final, get_args

import orjson
import pytest

from agentfw import __version__
from agentfw.replay_log.monitor import Kind
from agentfw.replay_log.report import SAYS
from tests.replay_log.logs import (
    DAY,
    FLAGGED,
    KNOWN,
    LEARNING,
    LIST,
    MINUTE,
    REFUND,
    T0,
    TOOLS,
    call,
    charge,
    late,
    odd,
    pay_back,
    refunds,
    report,
    section,
)

LIMITS, LEARNED, NEW = "What this log cannot show", "What it learned", "New things"


def test_a_whole_report(tmp_path: Path) -> None:
    """Three hundred refunds, one of a charge that nobody listed, and a tool it never used."""
    end = T0 + 15 * DAY
    lines = [
        *refunds(300),
        call(ts=end, session="odd", args={"customer": "case 1"}, result_ids=[charge(1)]),
        call(ts=end + 1, session="odd", tool=REFUND, args={"charge": charge(9999), "amount": 41}),
        call(ts=end + 2, session="odd", tool="mcp__crm__close_case", args={"case": 1}),
        "x",
    ]
    assert report(tmp_path, lines) == EXAMPLE.format(version=__version__)


EXAMPLE: Final = """\
# What the firewall would have said

agentfw {version}, profile `hold-fixed`: 603 calls, 301 sessions, 1 agent, 2025-03-03 to \
2025-03-18 (UTC).

Nothing was stopped. This is what the firewall would have said.

## What this log cannot show

- 1 of 604 lines was left out: not JSON (line 604). A call after such a line can look as if a \
step or a look-up was missing.
- For 1 of 3 tools nothing says whether they read or write. The firewall guesses it. It then \
judges a look-up as strictly as a change, which can mean more flags, and does not notice when far \
more is read in one day than before.
- No result has a number of records, so it was not checked whether one holds more than usual. \
`result_items` can say how many there are.
- The log covers 16 days. With fewer than 30, what an agent does once a month looks new.

## What it learned

| Agent | Calls | Sessions | Days | Still learning | Flagged but learned |
| --- | --- | --- | --- | --- | --- |
| `support-bot` | 603 | 301 | 16 | no | 0 |

The firewall is still learning an agent for about its first 500 calls, not counting refused ones \
and some repeats of a flagged one in the same session. The last column counts the calls that were \
flagged in this time and learned as normal all the same.

A flagged call is learned when the same has come up in 3 sessions and on 3 days. For most reasons \
a day counts only once the same came up in at least 1 in 10 of the agent's sessions so far that \
day, or of the day before if it had more. Some are learned at once, while the agent or the tool is \
new.

The rules below are those at the end of the log. Their numbers count what was learned as normal.

Rules of `support-bot`:

- The `charge` of `mcp__pay__create_refund` was looked up earlier in the session 100 % of the time \
(290 cases).
- `mcp__pay__create_refund` comes after `mcp__pay__list_charges`, at most 4 calls later, in 100 % \
of 300 calls.

## What it would have stopped or asked about

Once the firewall knew the agent: 1 of 103 calls blocked, 1 sent to a person, 1 of them only \
because the tool was still new to the agent.

1. `support-bot`, `mcp__pay__create_refund`: the value of `charge` was not looked up earlier in \
the session; it usually is. 1 blocked, 0 sent to a person, in 1 session, first at line 602.
2. `support-bot`, `mcp__crm__close_case`: this tool is new to the agent. 0 blocked, 1 sent to a \
person, in 1 session, first at line 603.

While it was still learning the agent: 0 of 500 calls blocked, 0 sent to a person.

## New things

Used for the first time once the firewall knew the agent:

- `support-bot`: the tool `mcp__crm__close_case` (line 603)

## How to read this

A flag is not proof of a problem. No flag is not proof of safety. In the agentfw repository, \
`docs/replay-report.md` says what each reason and each profile means.

Names of agents, tools and arguments are shown as the log has them where they look like names. \
Some tools take data as the name of an argument, such as the id of a record or a user's name, and \
that can look like a name as well: read them through before you pass this report on.
"""


# -- what the log cannot show ---------------------------------------------------------------------


def complete() -> Iterator[Any]:
    """Refunds over forty days. Every list says how many charges it has."""
    for x in refunds(320, per_day=8):
        yield x | {"result_items": 1} if "result_ids" in x else x


def limits(folder: Path, lines: Iterable[object], *flags: str, **kw: Any) -> str:
    return section(report(folder, lines, *flags, **kw), LIMITS)


def test_a_log_without_gaps(tmp_path: Path) -> None:
    assert limits(tmp_path, complete()) == (
        "- No gap was found in the log as a whole. A check can still be off for a single tool or "
        "argument."
    )


def test_lines_left_out_repeated_and_out_of_order(tmp_path: Path) -> None:
    lines = [*complete(), "x", "x", call(args=...), "x", "x", call(ts=T0, id=1), call(ts=T0, id=1)]
    assert limits(tmp_path, [*lines, call(), call()]).splitlines() == [
        "- 5 of 649 lines were left out: not JSON (lines 641, 642, 644 and 1 more); "
        "`args` is missing (line 643). A call after such a line can look as if a step or a look-up "
        "was missing.",
        "- 1 line with the id of an earlier call of the same session was not counted (line 647).",
        "- Exact copies of earlier lines, without an `id`: 1 (line 649). Each was counted as a "
        "call of its own.",
        "- The lines were not in the order of their times, so they were sorted.",
    ]


@pytest.mark.parametrize(
    ("profile", "words"),
    [
        ("default", "The firewall guesses it."),
        (
            "hold-fixed",
            "a change, which can mean more flags, and does not notice when far more is read in one "
            "day than before.",
        ),
        (
            "strict",
            "a change, cannot check that what is changed was read before, and does not notice when "
            "far more is read in one day than before.",
        ),
    ],
)
def test_no_kinds(profile: str, words: str, tmp_path: Path) -> None:
    text = limits(tmp_path, complete(), "--profile", profile, tools=None)
    assert text.startswith("- Nothing says which tools read and which ones write (`--tools`).")
    assert text.endswith(words) and len(text.splitlines()) == 1


NO_RULE: Final = (
    "- At the end of the log no look-up rule holds for {}, so a change of something that nobody "
    "looked up can go unnoticed there."
)


def test_no_results(tmp_path: Path) -> None:
    bare = [{k: v for k, v in x.items() if "result" not in k} for x in complete()]
    assert limits(tmp_path, bare).splitlines() == [
        "- No call has a result. Without one, the number of records a call returns is not checked, "
        "and an id counts as looked up only if an earlier call of the session named it.",
        NO_RULE.format("1 of 1 agent"),
    ]
    some = [*bare[:-9], *list(complete())[-9:]]
    assert limits(tmp_path, some).startswith("- Only 9 of 640 calls have a result.")


def test_refused_calls_and_results(tmp_path: Path) -> None:
    """After each call come two that were refused. That they have no result is no gap. If they do,
    it is not used, so it says nothing of the others."""
    full = list(complete())
    bare = [{k: v for k, v in x.items() if "result" not in k} for x in full]

    def with_refused(lines: Iterable[Any], **said: Any) -> list[str]:
        no = [{"refused": True, "id": f"{x['tool']} {n}"} | x | said for x in bare for n in (1, 2)]
        every = [y for i, x in enumerate(lines) for y in (x, *no[2 * i : 2 * i + 2])]
        return limits(tmp_path, every).splitlines()

    assert with_refused(full) == limits(tmp_path, full).splitlines()
    rows = {"rows": [{"id": charge(i)} for i in range(300)]}
    assert with_refused(bare, result=rows) == [
        "- No call that ran has a result. Without one, the number of records a call returns is not "
        "checked, and an id counts as looked up only if an earlier call of the session named it.",
        NO_RULE.format("1 of 1 agent"),
    ]
    some, *_ = with_refused([*bare[:-9], *full[-9:]], result=rows)
    assert some.startswith("- Only 9 of 640 calls that ran have a result.")
    none = limits(tmp_path, [x | {"refused": True} for x in full])
    assert "- No call that ran has a result." in none and "No result " not in none


@pytest.mark.parametrize("said", ["Found 1 charge: {}", '{{"content": "charge {}"}}'])
def test_results_that_name_no_id(said: str, tmp_path: Path) -> None:
    """Each list names its charge in running text, so a refund of a charge that was in no list
    passes. The report says that this can happen."""
    lines = list(complete())
    for x in lines:
        if "result_ids" in x:
            x["result"] = said.format(*x.pop("result_ids"))
    lines += odd({}, {"tool": REFUND, "args": {"charge": charge(9999), "amount": 41}})
    text = report(tmp_path, lines)
    assert section(text, LIMITS).splitlines() == [
        "- No result holds an id in a form that the firewall knows (`agentfw replay --help`), so "
        "an id counts as looked up only if an earlier call of the session named it.",
        NO_RULE.format("1 of 1 agent"),
    ]
    assert f"{KNOWN}0 of 142 calls blocked, 0 sent" in text


@pytest.mark.parametrize("profile", ["default", "hold-fixed", "strict"])
def test_results_that_name_an_id_only_where_the_call_failed(profile: str, tmp_path: Path) -> None:
    """Each list names its charge in running text, and one call failed with the id of its request.
    Only the default profile takes an id from a call that failed."""
    lines = list(complete())
    for x in lines:
        if "result_ids" in x:
            x["result"] = f"Found 1 charge: {x.pop('result_ids')[0]}"
    lines.append(call(ts=T0 + 41 * DAY, ok=False, result={"request_id": "req_011CSHoEeqs5C35K2"}))
    words = (
        "- No result of a call that did not fail holds an id in a form that the firewall knows "
        "(`agentfw replay --help`), so an id counts as looked up only if an earlier call of the "
        "session named it."
    )
    said = limits(tmp_path, lines, "--profile", profile).splitlines()
    assert (words in said) == (profile != "default")
    ran = lines[-1] | {"ts": T0 + 42 * DAY, "ok": True}
    lines = [*lines[:-1], lines[-1] | {"result": "no"}, ran]
    assert "holds an id in a form" not in limits(tmp_path, lines, "--profile", profile)


def test_look_ups_that_cannot_be_checked_for_another_reason(tmp_path: Path) -> None:
    """Results name an id, but the charge is a plain number; and then every call has a session of
    its own."""
    lines = [x | {"result": {"by": "clerk@example.com"}} for x in complete()]
    for i, x in enumerate(lines):
        x.pop("result_ids", None)
        if "charge" in x["args"]:
            x["args"]["charge"] = 70_000 + i
    assert limits(tmp_path, lines) == NO_RULE.format("1 of 1 agent")
    lines = [x | {"session": i} for i, x in enumerate(complete())]
    assert limits(tmp_path, lines) == (
        "- No session has more than one call, so steps and look-ups are not checked. `session` is "
        "meant to name one run of an agent."
    )


def test_a_look_up_rule_that_ended(tmp_path: Path) -> None:
    """From the 301st session on nobody lists what is refunded. That is flagged until it has come
    back often enough, and at the end there is no rule any more."""
    lines = list(refunds(420))
    for i, x in enumerate(lines[601::2]):
        x["args"]["charge"] = charge(9000 + i)
    text = report(tmp_path, lines)
    assert NO_RULE.format("1 of 1 agent") in section(text, LIMITS).splitlines()
    assert ODD["lookup"][1].replace("ref", "charge") in late(text)
    assert "looked up earlier" not in section(text, LEARNED)


@pytest.mark.parametrize("key", ["result", "result_ids"])
@pytest.mark.parametrize("n", [256, 257])
def test_a_result_with_more_ids_than_are_read(n: int, key: str, tmp_path: Path) -> None:
    """The refund is of the last charge in the list."""
    lines = [*complete(), *odd({key: [charge(i) for i in range(n)]}, pay_back(n - 1))]
    text = report(tmp_path, lines)
    words = (
        "- Results with more than 256 ids: 1 (line 641). Only the first 256 of each were read, so "
        "one further down can count as not looked up."
    )
    assert (words in section(text, LIMITS)) == (n > 256)
    assert ("was not looked up" in late(text)) == (n > 256)


@pytest.mark.parametrize("told", [True, False])
def test_ids_without_the_number_of_records(told: bool, tmp_path: Path) -> None:
    """Two hundred charges where there was always one: the ids alone do not say so."""
    ids = [charge(i) for i in range(200)]
    lines = [*complete(), *odd({"result_ids": ids, "result_items": 200}, pay_back(1))]
    if not told:
        lines = [{k: v for k, v in x.items() if k != "result_items"} for x in lines]
    text = report(tmp_path, lines)
    words = (
        "- No result has a number of records, so it was not checked whether one holds more than "
        "usual. `result_items` can say how many there are."
    )
    assert (words in section(text, LIMITS).splitlines()) == (not told)
    assert ("returned more records than usual" in late(text)) == told


@pytest.mark.parametrize("key", ["charges", "data"])
def test_a_list_whose_length_nobody_knows(key: str, tmp_path: Path) -> None:
    """Nine hundred records in place of one. The firewall counts a list under some keys only, and
    where it does not, a number in the log helps."""
    lines = []
    for x in complete():
        ids, _ = x.pop("result_ids", None), x.pop("result_items", None)
        lines.append(x if ids is None else x | {"result": {key: [{"charge": y} for y in ids]}})
    lines += odd({"result": {key: [{"charge": charge(1)}] * 900}}, pay_back(1))
    words = (
        "- Results with a list under a key that the firewall does not know: 321 (lines 1, 3, 5 and "
        "318 more). It was not checked whether they hold more records than usual. `result_items` "
        "can say how many there are."
    )
    text = report(tmp_path, lines)
    assert (words in section(text, LIMITS).splitlines()) == (key == "charges")
    assert "No result has a number of records" not in text
    assert ("returned more records than usual" in late(text)) == (key == "data")
    for x in lines[::2]:
        x["result_items"] = len(x["result"][key])
    text = report(tmp_path, lines)
    assert "a key that the firewall does not know" not in text
    assert "returned more records than usual" in late(text)


def test_results_in_a_form_that_the_firewall_does_not_know(tmp_path: Path) -> None:
    """The charges are in a text, next to an id of the call."""
    lines: list[Any] = []
    for x in complete():
        ids, _ = x.pop("result_ids", None), x.pop("result_items", None)
        said = {"id": f"call_{len(lines):012d}", "said": orjson.dumps(ids).decode()}
        lines.append(x if ids is None else x | {"result": said})
    text = report(tmp_path, lines)
    words = (
        "- Results with JSON where the firewall does not look, such as in a text inside the "
        "result: 320 (lines 1, 3, 5 and 317 more). An id there counts as not looked up, and "
        "records there are not counted. `result_ids` and `result_items` can give both."
    )
    assert words in section(text, LIMITS).splitlines()
    for x in lines:
        x.pop("result", None)
    assert "where the firewall does not look" not in report(tmp_path, lines)


def test_a_session_name_that_two_agents_share(tmp_path: Path) -> None:
    """One of them lists the charge, the other one makes the refund."""
    look_, refund = odd({"result_ids": [charge(1)]}, pay_back(1))
    lines = [*complete(), look_ | {"agent": "planner"}, refund]
    text = report(tmp_path, lines)
    words = (
        "- Session names used by more than one agent: 1. Each agent has a session of its own "
        "there, so what one of them looked up counts as not looked up for the other."
    )
    assert words in section(text, LIMITS).splitlines()
    assert "was not looked up" in late(text) and ": 642 calls, 322 sessions, 2 agents," in text
    assert "used by more than one" not in report(tmp_path, [*complete(), look_, refund])


TOO_FEW: Final = (
    "- {} fewer than 3 sessions or 3 days: too few for a flagged call to be learned because the "
    "same keeps coming back."
)


def test_little_time_few_sessions(tmp_path: Path) -> None:
    """Of the others one has a single session, one five in a day, one two on two days, and one a
    session that goes on for days."""
    lines = [*complete(), call(ts=T0 + 60 * DAY, agent="once")]
    assert TOO_FEW.format("1 of 2 agents has") in limits(tmp_path, lines).splitlines()
    lines += [call(ts=T0 + 60 * DAY, session=i, agent="a day") for i in range(5)]
    lines += [call(ts=T0 + i * DAY, session=i, agent="two days") for i in (60, 61)]
    lines += [call(ts=T0 + i * DAY, agent="for days") for i in range(56, 62)]
    assert TOO_FEW.format("4 of 5 agents have") in limits(tmp_path, lines).splitlines()
    assert "coming back" not in limits(tmp_path, lines, "--profile", "default")
    assert "covers 21 days" in limits(tmp_path, refunds(300, per_day=15))
    now = [x | {"ts": T0} for x in complete()]
    assert "Every call has the same time" in limits(tmp_path, now)


def test_one_session_for_each_agent(tmp_path: Path) -> None:
    """The one log, or the name of the run where the kind of agent belongs."""
    words = (
        "- No agent has more than one session, so what was looked up once counts as looked up from "
        "then on. A new value can be flagged less often as well: it takes two sessions to show "
        "that values come back. `agent` is meant to name a kind of agent, and `session` one run of "
        "it."
    )
    one = [x | {"session": "run"} for x in complete()]
    each = [x | {"agent": x["session"]} for x in complete()]
    for lines in (one, each):
        assert words in limits(tmp_path, lines).splitlines()
    assert words not in limits(tmp_path, [*one, call()]).splitlines()


@pytest.mark.parametrize(
    ("profile", "sessions", "flagged"),
    [
        ("hold-fixed", 1, False),
        ("strict", 1, False),
        ("default", 1, True),
        ("hold-fixed", 321, True),
    ],
)
def test_in_a_single_session_a_new_value_is_flagged_less_often(
    profile: str, sessions: int, flagged: bool, tmp_path: Path
) -> None:
    """Eighty queues, each used eight times, and then a new one. The profiles take a value for one
    that comes back once two sessions used it."""
    lines = [
        x | {"args": x["args"] | {"to": f"queue {i // 2 % 80}"}} for i, x in enumerate(refunds(320))
    ]
    lines.append(call(ts=T0 + 80 * DAY, session="new", args={"customer": "case 1", "to": "new"}))
    if sessions == 1:
        lines = [x | {"session": "run"} for x in lines]
    text = report(tmp_path, lines, "--profile", profile)
    late = section(text, FLAGGED).split(LEARNING)[0]
    assert ("the value of `to` is not one of the usual ones" in late) == flagged
    words = "A new value can be flagged less often as well: it takes two sessions to show that"
    assert (words in section(text, LIMITS)) == (not flagged)


def test_in_a_single_session_the_strict_profile_wants_a_page_to_be_read(tmp_path: Path) -> None:
    """A page that nobody opened is saved three times. That it was named before is no look-up."""
    save = {"tool": "wiki/save", "args": {"page": "p-9999"}}
    lines = [x | {"session": "run"} for x in [*pages()[:-2], *odd(save, save, save)]]
    text = report(tmp_path, lines, "--profile", "strict", tools=WIKI)
    assert "was not read earlier in the session; it usually is. 3 blocked, 0 sent" in late(text)
    assert "so what was looked up once counts as looked up from then on." in section(text, LIMITS)


def test_a_long_text_is_seen_by_its_length_only(tmp_path: Path) -> None:
    """A text that is a link or a mail address is not counted, because its host is read. A link
    among other words is."""
    shell, long, end = {"tool": "Bash", "session": "s", "agent": "coder"}, "a" * 40, T0 + 40 * DAY
    lines = [
        *complete(),
        *(call(ts=end + i, args={"command": f"grep -rn x{i} {long}"}, **shell) for i in range(3)),
        call(ts=end + 3, args={"command": "ls", "description": "Lists files " * 4}, **shell),
        call(ts=end + 4, args={"command": f"curl https://a.example/{long}"}, **shell),
        call(ts=end + 5, args={"command": f"https://a.example/{long}"}, **shell),
    ]
    first, *_ = limits(tmp_path, lines).splitlines()
    assert first == (
        "- 5 of 646 calls hold a text of 40 characters or more of which the firewall sees only the "
        "length. What a command, a query or a message says there was not checked: `command` of "
        "`Bash` (4 calls), `description` of `Bash` (1 call)."
    )


def test_the_same_log_has_the_same_report(tmp_path: Path) -> None:
    """The argument that holds the most long texts stands first, and those that hold as many as
    each other in the order of their names. By chance they stood in another one each time."""
    names = ("prompt", "query", "body", "notes", "comment")
    long = call(ts=T0 + 40 * DAY, tool="t", args=dict.fromkeys(names, "a b " * 20))
    more = call(ts=T0 + 41 * DAY, tool="t", args={"query": "a b " * 20})
    first, *_ = limits(tmp_path, [*complete(), long, more]).splitlines()
    rest = (f"`{name}` of `t` (1 call)" for name in sorted(names) if name != "query")
    places = ", ".join(("`query` of `t` (2 calls)", *rest))
    assert first.endswith(f"was not checked: {places}.")


def test_tools_with_as_many_long_texts_stand_in_the_order_of_their_names(tmp_path: Path) -> None:
    """As they are shown: inside, a tool without a server has another name."""
    long = {"ts": T0 + 40 * DAY, "args": {"text": "a b " * 20}}
    lines = [*complete(), *(call(tool=tool, **long) for tool in ("zendesk", "aws.s3"))]
    first, *_ = limits(tmp_path, lines).splitlines()
    assert first.endswith(": `text` of `aws.s3` (1 call), `text` of `zendesk` (1 call).")


def test_two_hidden_names_of_one_call_are_one_call(tmp_path: Path) -> None:
    keys = {f"{x}{'0f3a9c' * 8}": "a b " * 20 for x in "xy"}
    first, *_ = limits(tmp_path, [*complete(), call(ts=T0 + 40 * DAY, args=keys)]).splitlines()
    assert first.startswith("- 1 of 641 calls holds a text of 40 characters or more")
    assert first.endswith(": `*` of `mcp__pay__list_charges` (1 call).")


def test_sessions_that_another_one_started(tmp_path: Path) -> None:
    lines = [
        *complete(),
        call(session="child", parent_session="run-1"),
        call(session="child", parent_session="run-1", ts=T0 + 1),
        call(session="late", ts=T0),
        call(session="late", parent_session=17, ts=T0 + 1),
    ]
    text = report(tmp_path, lines)
    assert (
        "- 2 of 322 sessions were started by another session. Nothing is judged across sessions: "
        "a step or a look-up that was made in the other one counts as missing."
    ) in section(text, LIMITS).splitlines()
    assert "run-1" not in text


# -- what it learned ------------------------------------------------------------------------------


def test_an_agent_is_learning_for_five_hundred_calls(tmp_path: Path) -> None:
    lines = [*refunds(250), *refunds(249, start=250, agent="new-bot")]
    text = report(tmp_path, lines)
    assert section(text, LEARNED).splitlines()[2:4] == [
        "| `support-bot` | 500 | 250 | 13 | no | 0 |",
        "| `new-bot` | 498 | 249 | 14 | yes | 0 |",
    ]
    assert f"{KNOWN}no calls." in section(text, FLAGGED)


def test_refused_calls_are_not_counted_among_the_first(tmp_path: Path) -> None:
    """Of nine hundred calls one in nine ran: the firewall still knows little of the agent."""
    lines = [x | {"refused": i % 9 > 0} for i, x in enumerate(refunds(450))]
    text = report(tmp_path, lines)
    assert text.splitlines()[2].endswith(
        " This log has 100 that were not refused, so what it would have said is not shown."
    )
    assert "| `support-bot` | 900 | 450 | 23 | yes | 0 |" in text
    lines += refunds(210, start=450)
    text = report(tmp_path, [*lines, call(ts=T0 + 80 * DAY, tool="mail.send")])
    assert "| `support-bot` | 1,321 | 660 | 35 | no | 0 |" in text
    assert f"{KNOWN}0 of 21 calls blocked, 1 sent" in text
    assert f"{LEARNING}0 of 1,300 calls blocked, 0 sent" in text


@pytest.mark.parametrize("profile", ["default", "hold-fixed", "strict"])
def test_repeats_of_a_flagged_call_are_not_counted_among_the_first(
    profile: str, tmp_path: Path
) -> None:
    """A session refunds a charge that nobody listed a hundred times. The firewall takes only the
    first of them for a call that it learns the agent from, but with the default profile each. Then
    a value is new, and as long as it is learning the agent it learns that at once."""
    lines = [x | {"args": x["args"] | {"to": "usual"}} for x in refunds(230, per_day=8)]
    for n in range(100):
        again = pay_back(9999) | {"ts": T0 + 200 * DAY // 8 + n * MINUTE, "session": "again"}
        lines.append(call(**again))
    lines += odd({"args": {"customer": "case 1", "to": "new"}})
    text = report(tmp_path, lines, "--profile", profile)
    said = "`mcp__pay__list_charges`: the value of `to` is not one of the usual ones. 1 blocked"
    if profile == "default":
        assert "| `support-bot` | 561 | 232 | 31 | no | " in text and said in late(text)
        assert " calls, not counting refused ones. The last column " in text
        return
    assert "| `support-bot` | 561 | 232 | 31 | yes | 1 |" in text
    late_, early = section(text, FLAGGED).split(f"\n\n{LEARNING}")
    assert late_ == f"{KNOWN}no calls." and early.startswith("101 of 561 calls blocked, 0 sent")
    assert said in early


def test_flagged_calls_that_were_learned_while_the_agent_was_new(tmp_path: Path) -> None:
    """The default profile learns whatever runs: three refunds of an unlisted charge are now part
    of what it calls normal. The same later is not counted here."""
    lines = list(refunds(300))
    for line in (301, 303, 305, 501):
        lines[line]["args"]["charge"] = charge(9000 + line)
    for profile, n in (("default", 3), ("hold-fixed", 0)):
        rows = section(report(tmp_path, lines, "--profile", profile), LEARNED).splitlines()
        assert rows[2].endswith(f"| no | {n} |")


@pytest.mark.parametrize(
    ("profile", "words"),
    [
        ("default", "With this profile every call that ran is learned as normal, flagged or not."),
        ("hold-fixed", "Some are learned at once, while the agent or the tool is new."),
        (
            "strict",
            " Where a look-up or read comes first in at least 9 of 10 cases, a change without it "
            "is never learned, except in a session with more than 2,000 different values or 64 "
            "tools.",
        ),
    ],
)
def test_when_a_flagged_call_is_learned(profile: str, words: str, tmp_path: Path) -> None:
    for lines in (refunds(300), refunds(20)):
        text = section(report(tmp_path, lines, "--profile", profile), LEARNED).split("\n\n")[2]
        assert text.endswith(words)
        assert ("in 3 sessions and on 3 days" in text) == (profile != "default")


@pytest.mark.parametrize(("more_than_it_keeps", "learned"), [("", 0), ("values", 3), ("tools", 3)])
def test_what_the_strict_profile_never_learns(
    more_than_it_keeps: str, learned: int, tmp_path: Path
) -> None:
    """As the report says. On five days a page is saved that was not opened. In the last two cases
    the session has more values, or more tools, than the firewall keeps apart."""
    lines = pages()[:-2]
    tags = {"tags": [f"t{i}" for i in range(2100)]} if more_than_it_keeps == "values" else {}
    others = [{"tool": f"at.{i}", "args": {"n": i}} for i in range(70)]
    for day in range(20, 25):
        opened = {"tool": "wiki/open", "args": {"page": "p-8"} | tags}
        save = {"tool": "wiki/save", "args": {"page": f"x-{day}"}}
        run = odd(*others[: 70 * (more_than_it_keeps == "tools")], opened, save)
        at = {"session": f"odd-{day}"}
        lines += [x | at | {"ts": T0 + day * DAY + i * MINUTE} for i, x in enumerate(run)]
    text = report(tmp_path, lines, "--profile", "strict", tools=WIKI)
    (line,) = (x for x in late(text).splitlines() if "what `page` names was not read" in x)
    assert (f"{learned} of them were learned as normal" in line) == (learned > 0), line
    assert ("learned as normal" in line) == (learned > 0)


def test_the_strict_profile_learns_what_is_not_nearly_always_done(tmp_path: Path) -> None:
    """In the first sixty refunds one in seven is of a charge that nobody listed. A person is asked,
    and the call is learned at once. Later nine in ten were listed."""
    lines = list(refunds(300))
    for i, x in enumerate(lines[1::2]):
        x["args"]["charge"] = charge(9000 + i) if i in (12, 14) or i % 8 == 7 else charge(i)
    text = report(tmp_path, lines, "--profile", "strict")
    early = section(text, FLAGGED).split(f"\n\n{LEARNING}")[1]
    words = ODD["lookup"][1].replace("ref", "charge")
    assert f"`{REFUND}`: {words}. " in early and "4 of them were learned as normal" in early
    assert words in late(text) and "learned as normal" not in late(text)


@pytest.mark.parametrize(("nth", "learned"), [(0, True), (9, True), (10, False), (39, False)])
def test_a_day_counts_by_the_sessions_it_had_so_far(
    nth: int, learned: bool, tmp_path: Path
) -> None:
    """As the report says. Forty sessions a day, and none on every second day. On three days one of
    them has a new queue: the first of the day is one of one, the eleventh one of eleven."""
    lines = []
    for day in range(0, 24, 2):
        for i in range(40):
            queue = "new" if day >= 18 and i == nth else "usual"
            listed, refund = refunds(1, start=20 * day + i)
            ts = T0 + day * DAY + i * 15 * MINUTE
            lines += [
                listed | {"ts": ts, "args": listed["args"] | {"queue": queue}},
                refund | {"ts": ts + 1},
            ]
    line = next(x for x in late(report(tmp_path, lines)).splitlines() if "`queue`" in x)
    assert ("1 of them was learned as normal" in line) == learned


def test_at_most_five_rules_and_none_where_there_is_none(tmp_path: Path) -> None:
    steps = [f"desk.step_{x}" for x in "abcdefg"]
    lines = [
        call(ts=T0 + i * DAY // 9 + n, session=i, tool=tool)
        for i in range(100)
        for n, tool in enumerate(steps)
    ]
    text = section(report(tmp_path, lines), LEARNED)
    assert text.count("comes after") == 5 and text.endswith("- and 16 more")
    assert "`desk.step_b` comes after `desk.step_a`, at most 4 calls later, in 100 % of" in text
    lines = [call(ts=T0 + i * DAY // 9, session=i, tool=steps[i % 7]) for i in range(600)]
    assert "\n\nNo rule holds at the end of the log. " in section(report(tmp_path, lines), LEARNED)


def rules(text: str) -> list[str]:
    return [x for x in section(text, LEARNED).splitlines() if x.startswith("- ")]


FEW: Final = (
    "No rule holds at the end of the log. That takes at least 50 calls of a tool that nearly "
    "always come after the same other tool,{sessions} or at least 20 calls with an id that was "
    "mostly looked up before{known}."
)
SESSIONS: Final = " at least 20 sessions that nearly all called the same other tool first,"
KNOWN_TOOL: Final = ", and nearly always once the tool is no longer new to the agent"
LOOKED_UP: Final = f"- The `charge` of `{REFUND}` was looked up earlier in the session"
AFTER: Final = f"- `{REFUND}` comes after `{LIST}`, at most 4 calls later, in"
FIRST: Final = f"- A session's first call of `{REFUND}` comes after one of `{LIST}` in"


@pytest.mark.parametrize(
    ("sessions", "profile", "said"),
    [
        (19, "hold-fixed", []),
        (20, "hold-fixed", [f"{FIRST} 100 % of 20 sessions."]),
        (30, "hold-fixed", [f"{LOOKED_UP} 100 % of the time (20 cases).",
                            f"{FIRST} 100 % of 30 sessions."]),
        (50, "hold-fixed", [f"{LOOKED_UP} 100 % of the time (40 cases).",
                            f"{AFTER} 100 % of 50 calls."]),
        (29, "default", []),
        (30, "default", [f"{LOOKED_UP} 100 % of the time (20 cases)."]),
        (50, "default", [f"{LOOKED_UP} 100 % of the time (40 cases).",
                         f"{AFTER} 100 % of 50 calls."]),
    ],
)  # fmt: skip
def test_how_much_a_rule_takes(
    sessions: int, profile: str, said: list[str], tmp_path: Path
) -> None:
    """The first ten refunds show only that a charge is an id."""
    text = report(tmp_path, refunds(sessions), "--profile", profile)
    assert rules(text) == said
    own = profile == "default"
    none = FEW.format(sessions="" if own else SESSIONS, known="" if own else KNOWN_TOOL)
    assert section(text, LEARNED).endswith(none) == (not said)


@pytest.mark.parametrize(
    ("sessions", "profile", "said"),
    [
        (59, "hold-fixed", [f"{LOOKED_UP} 81 % of the time (49 cases)."]),
        (60, "hold-fixed", []),
        (60, "default", [f"{LOOKED_UP} 80 % of the time (50 cases)."]),
    ],
)
def test_an_id_that_was_mostly_looked_up_but_not_nearly_always(
    sessions: int, profile: str, said: list[str], tmp_path: Path
) -> None:
    """Four times in five, and by three tools in turn, so that there is no step. That is enough
    while the refund is new to the agent. The default profile has a line of its own."""
    lines = list(refunds(sessions, per_day=9))
    for i, (look, pay) in enumerate(zip(lines[::2], lines[1::2], strict=True)):
        look["tool"] = f"crm.look_{'abc'[i % 3]}"
        if i % 5 == 4:
            pay["args"] = {**pay["args"], "charge": charge(9000 + i)}
    text = report(tmp_path, lines, "--profile", profile)
    assert rules(text) == said
    none = FEW.format(sessions=SESSIONS, known=KNOWN_TOOL)
    assert section(text, LEARNED).endswith(none) == (not said)


@pytest.mark.parametrize(("sessions", "held"), [(49, False), (50, True)])
def test_strict_has_rules_of_what_was_read_as_well(
    sessions: int, held: bool, tmp_path: Path
) -> None:
    """Three tools read the pages in turn, so there is no step, and a title is no id. If no rule
    holds, the report names what each kind of rule takes, and this profile has two kinds more."""
    kinds = {"wiki.get": True, "wiki.find": True, "wiki.open": True, "wiki.edit": False}
    tools = {"tools": [{"name": k, "annotations": {"readOnlyHint": v}} for k, v in kinds.items()]}
    lines = []
    for i in range(sessions):
        at = {"ts": T0 + i * 72 * MINUTE, "session": i, "args": {"title": f"Notes on case {i}"}}
        lines += [call(tool=list(kinds)[i % 3], **at), call(tool="wiki.edit", **at)]
    text = report(tmp_path, lines, "--profile", "strict", tools=tools)
    read = "- What the `title` of `wiki.edit` names was read earlier in the session"
    assert rules(text) == [f"{read} 100 % of the time (50 cases)."] * held
    ways = (
        " at least 50 calls of a tool that by `--tools` changes what was nearly always read before,"
        " at least 20 calls of a tool that changes something, nearly all of them with something "
        "that was looked up before,"
    )
    assert (FEW.format(sessions=SESSIONS + ways, known=KNOWN_TOOL) in text) != held


@pytest.mark.parametrize(
    ("sessions", "times", "said"),
    [
        (5, 5, None),  # of the calls with something that is known to be an id there are 15
        (6, 5, "80 % of the time (4 cases)"),
        (12, 5, "90 % of the time (10 cases)"),
        (21, 5, "95 % of the time (19 cases)"),
        (22, 5, "100 % of the time (20 cases)"),
        (2, 20, "50 % of the time (1 case)"),
    ],
)
def test_a_rule_with_few_cases_counts_one_more_that_broke_it(
    sessions: int, times: int, said: str | None, tmp_path: Path
) -> None:
    """Each session lists a charge and refunds it in so many parts. That is one case, and the calls
    are enough for a rule long before the cases are."""
    lines = [
        call(ts=T0 + i * 180 * MINUTE + n * 20 * MINUTE, session=i)
        | (
            {"tool": REFUND, "args": {"charge": charge(i), "amount": 40 + (i + n) % 9}}
            if n
            else {"result_ids": [charge(i)]}
        )
        for i in range(sessions)
        for n in range(times + 1)
    ]
    found = [x for x in rules(report(tmp_path, lines)) if x.startswith(LOOKED_UP)]
    assert found == ([f"{LOOKED_UP} {said}."] if said else [])


def test_a_share_is_never_rounded_up(tmp_path: Path) -> None:
    """One refund of 300 was of a charge that nobody listed: 99.7 %."""
    lines = list(refunds(300))
    lines[301]["args"]["charge"] = charge(9000)
    text = section(report(tmp_path, lines, "--profile", "default"), LEARNED)
    assert f"{LOOKED_UP} 99 % of the time (290 cases)." in text.splitlines()


@pytest.mark.parametrize(
    ("profile", "words"),
    [
        ("default", "87 % of the time (470 cases)"),
        ("hold-fixed", "88 % of the time (463 cases)"),
        ("strict", "99 % of the time (412 cases)"),
    ],
)
def test_a_look_up_is_listed_where_a_call_without_it_is_flagged(
    profile: str, words: str, tmp_path: Path
) -> None:
    """One refund in eight is of a charge that nobody listed. That is no reason to stop one, but a
    person is asked. The strict profile stops them, so it does not learn any."""
    lines = list(refunds(480))
    for i, x in enumerate(lines[15::16]):
        x["args"]["charge"] = charge(9000 + i)
    text = report(tmp_path, lines, "--profile", profile)
    assert f"{LOOKED_UP} {words}." in rules(text)
    assert f"`{REFUND}`: {ODD['lookup'][1].replace('ref', 'charge')}" in late(text)
    assert "no look-up rule" not in text


def test_the_rule_that_something_is_looked_up(tmp_path: Path) -> None:
    """It holds for all arguments together, and comes after the others."""
    text = report(tmp_path, bare_mail(), "--profile", "strict", tools=KINDS)
    rule = (
        f"`{SEND}` named something that was looked up earlier in the session 100 % of the time (6"
    )
    items = rules(text)
    assert items[-1].startswith(f"- {rule}") and len(items) == 3


NOT_APPROVED: Final = "no call of `desk.approve` ran before it in the session; one usually does"


def payments(unasked: Collection[int], long_after: Collection[int] = ()) -> list[dict[str, Any]]:
    """A hundred sessions of five payments, each after its approval. Those in ``unasked`` begin with
    one more, that nobody approved, and those in ``long_after`` end with one more, five calls after
    the last approval."""
    return [
        call(ts=T0 + i * 180 * MINUTE + n * 10 * MINUTE, session=i, tool=f"desk.{step}", args=args)
        for i in range(100)
        for n, step in enumerate(
            ["pay"] * (i in unasked)
            + ["approve", "pay"] * 5
            + ["look", "look", "look", "look", "pay"] * (i in long_after)
        )
        for args in ({"amount": 40 + (i + n) % 9} if step == "pay" else {},)
    ]


@pytest.mark.parametrize(
    ("unasked", "words", "first", "later"),
    [
        ((), "100 % of 500 calls.", (1, 0), (2, 0)),
        (range(2), "99 % of 502 calls.", (1, 0), (2, 0)),  # and the first in 98 %: no other answer
        (range(8), "98 % of 508 calls, but before the first one of a session only in 92 %.", (0, 1),
         (1, 1)),
        (range(13), "97 % of 513 calls, but before the first one of a session only in 87 %.",
         (0, 1), (1, 1)),
        (range(0, 100, 5), "96 % of 520 calls, but before the first one of a session only in 80 %.",
         (0, 0), (1, 0)),
        ([i * 100 // 42 for i in range(42)],  # 0.58 times 100 is a little less than 58
         "92 % of 542 calls, but before the first one of a session only in 58 %.", (0, 0), (0, 1)),
    ],
)  # fmt: skip
def test_a_step_that_the_first_call_of_a_session_is_held_to_less(
    unasked: Collection[int],
    words: str,
    first: tuple[int, int],
    later: tuple[int, int],
    tmp_path: Path,
) -> None:
    """The report says so where it leads to another answer. ``first``: how many are blocked and how
    many sent to a person when a session begins with a payment that nobody approved; ``later``: when
    it makes another one."""
    lines = payments(unasked)
    text = section(report(tmp_path, lines, tools=None), LEARNED)
    assert f"`desk.pay` comes after `desk.approve`, at most 4 calls later, in {words}" in text
    pay = {"tool": "desk.pay", "args": {"amount": 44}}
    for calls, (blocked, asked) in (([pay], first), ([pay, pay], later)):
        text = section(report(tmp_path, [*lines, *odd(*calls)], tools=None), FLAGGED)
        n = len(lines) + len(calls) - 500
        said = f"{blocked} of {n} calls blocked, {asked} sent to a person."
        assert text.startswith(f"{KNOWN}{said}")
        assert (NOT_APPROVED in text.split(LEARNING)[0]) == (blocked + asked > 0)


def test_a_first_call_that_gets_the_same_answer_is_not_told_apart(tmp_path: Path) -> None:
    """The first payment of a session was approved in 87 % of them, and of all payments 93 % were. A
    person is asked about one that is not, wherever it comes."""
    lines = payments(range(13), long_after=range(0, 100, 4))
    text = report(tmp_path, lines, tools=None)
    rule = "- `desk.pay` comes after `desk.approve`, at most 4 calls later, in 93 % of 534 calls."
    assert rule in section(text, LEARNED).splitlines()
    pay = {"tool": "desk.pay", "args": {"amount": 44}}
    said = [late(report(tmp_path, [*lines, *odd(*[pay] * n)], tools=None)) for n in range(3)]
    assert [x.split(" to a person")[0].split(": ")[1] for x in said] == [
        f"0 of {638 + n} calls blocked, {11 + n} sent" for n in range(3)
    ]


def test_a_first_call_that_is_held_to_more_than_the_later_ones(tmp_path: Path) -> None:
    """Forty sessions of a hundred end with a payment that comes too long after the last approval,
    so of the later payments 92 % had one: a person is asked about the next that has none. But only
    two sessions began without an approval, so a first payment without one is blocked."""
    lines = payments(range(2), long_after=range(0, 80, 2))
    text = report(tmp_path, lines, tools=None)
    rule = "- `desk.pay` comes after `desk.approve`, at most 4 calls later, in 9"
    (found,) = [x for x in rules(text) if x.startswith(rule)]
    assert found.endswith(" calls, and before the first one of a session in 98 %.")
    assert NOT_APPROVED not in late(text)
    pay = {"tool": "desk.pay", "args": {"amount": 44}}
    for calls, said in (([pay], "1 blocked, 0"), ([pay, pay], "1 blocked, 1")):
        text = late(report(tmp_path, [*lines, *odd(*calls)], tools=None))
        assert f"`desk.pay`: {NOT_APPROVED}. {said} sent to a person" in text


def opened(begins: Iterable[str], replies: int = 1) -> list[dict[str, Any]]:
    """A session for each, that begins in this way and looks at five things. One in so many
    ``replies``."""
    return [
        call(ts=T0 + i * 180 * MINUTE + n, session=i, tool=f"desk.{tool}")
        for i, begin in enumerate(begins)
        for n, tool in enumerate(
            (begin, *(f"look{(i + k) % 8}" for k in range(5)), *["reply"] * (i % replies == 0))
        )
    ]


def test_a_step_that_only_the_first_call_of_a_session_is_held_to(tmp_path: Path) -> None:
    """A case is opened, looked at five times and then answered. So the opening is never among the
    four calls before an answer, but every session has one, and one without it is stopped."""
    lines = opened(["open"] * 120)
    text = report(tmp_path, lines, tools=None)
    first = (
        "- A session's first call of `desk.reply` comes after one of `desk.open` in 100 % of 120"
    )
    assert f"{first} sessions." in rules(text)
    assert "`desk.reply` comes after `desk.open`" not in text
    text = late(report(tmp_path, [*lines, *odd({"tool": "desk.reply"})], tools=None))
    said = (
        "`desk.reply`: no call of `desk.open` ran before it in the session; one usually does. 1 b"
    )
    assert said in text
    looks = [{"tool": f"desk.look{k}"} for k in range(6)]
    run = odd({"tool": "desk.open"}, *looks, {"tool": "desk.reply"})
    assert "`desk.reply`" not in late(report(tmp_path, [*lines, *run], tools=None))


def test_many_agents(tmp_path: Path) -> None:
    """Fourteen that make as many calls each, with a rule each."""
    lines = [
        x | {"agent": f"bot-{name}", "session": f"{name}-{x['session']}"}
        for name in "abcdefghijklmn"
        for x in refunds(60)
    ]
    text = section(report(tmp_path, lines), LEARNED)
    assert text.count("| yes |") == 10 and "\n\nAnd 4 more agents.\n" in text
    assert text.count("\nRules of ") == 5 and text.endswith("\n\nAnd rules of 9 more agents.")


# -- what it would have stopped -------------------------------------------------------------------

SEND: Final = "mcp__mail__send"
NOTE: Final = "mcp__desk__add_note"
KINDS: Final = [
    *TOOLS,
    {"name": "send", "annotations": {"readOnlyHint": False}},
    {"name": "add_note", "annotations": {"readOnlyHint": False}},
]
BODY: Final = "A text that is long enough not to be kept word for word"


def mail(i: int, **over: Any) -> dict[str, Any]:
    """The arguments of a usual mail."""
    args = {
        "to": f"clerk-{i}@example.com",
        "box": f"team {'abc'[i % 3]}",
        "link": f"https://desk.example.com/{i}",
        "ref": f"ref_{i:010d}",
        "level": 100 + i % 21,
        "total": 5 + i % 9,
        "body": BODY + "." * (i % 9),
        "tags": ["x"] * (1 + i % 3),
        "urgent": False,
    }
    return args | over


def mails() -> list[dict[str, Any]]:
    """One in each of 600 sessions, after a list of charges that names what the mail refers to.
    Every fourth session begins with a note."""
    return [
        x
        for i in range(600)
        for x in (
            *([call(ts=T0 + i * 180 * MINUTE, session=i, tool=NOTE)] if i % 4 == 0 else []),
            call(ts=T0 + i * 180 * MINUTE + 1, session=i, result=[f"ref_{i:010d}"]),
            call(ts=T0 + i * 180 * MINUTE + MINUTE, session=i, tool=SEND, args=mail(i), result={}),
        )
    ]


def look(i: int = 0, **over: Any) -> dict[str, Any]:
    return {"result": [f"ref_{i:010d}"]} | over


def send(i: int = 0, **over: Any) -> dict[str, Any]:
    return {"tool": SEND, "args": mail(i, **over)}


ODD: Final[dict[str, tuple[list[dict[str, Any]], str]]] = {
    "lookup": (
        odd(look(1), send(2)),
        "the value of `ref` was not looked up earlier in the session; it usually is",
    ),
    "form": (
        odd(look(1), send(ref="REF 17")),
        "the value of `ref` is usually looked up earlier in the session; this one is in a form "
        "that the firewall does not know as an id, so it cannot tell",
    ),
    "never": (
        odd({"tool": NOTE, "result": ["ref_0000000001"]}, send(1)),
        "no call of `mcp__pay__list_charges` ran before it in the session; one usually does",
    ),
    "step": (  # it was called, five calls earlier
        odd(look(2), *[{"tool": NOTE}] * 4, send(2)),
        "`mcp__pay__list_charges` was not one of the last 4 calls that ran before it in the "
        "session; it usually is",
    ),
    "order": (
        odd(look(), {"tool": NOTE}),
        "it does not usually come at this point of a session",
    ),
    "tool": (odd(look(), {"tool": "mail.purge"}), "this tool is new to the agent"),
    "argument": (odd(look(), send(bcc="x")), "the argument `bcc` is new"),
    "text": (
        odd(look(), send(level="90_000")),
        "`level` holds a text where a number is usual",
    ),
    "plain": (
        odd(look(), send(to="the new clerk")),
        "`to` holds a text that is no id, address or link, which is rare there",
    ),
    "long": (odd(look(), send(box=BODY)), "`box` holds a long text for the first time"),
    "switch": (
        odd(look(), send(urgent=True)),
        "the switch `urgent` is turned the other way for the first time",
    ),
    "value": (odd(look(), send(box="else")), "the value of `box` is not one of the usual ones"),
    "domain": (
        odd(look(), send(to="clerk-601@example.org")),
        "the mail domain in `to` is not one of the usual ones",
    ),
    "host": (
        odd(look(), send(link="https://example.org/a")),
        "the web address in `link` is not on one of the usual hosts",
    ),
    "id": (
        odd({"result": ["cus_0000000001"]}, send(ref="cus_0000000001")),
        "`ref` is an id of an unusual kind",
    ),
    "higher": (odd(look(), send(level=9e6)), "`level` is higher than usual"),
    "lower": (odd(look(), send(level=0)), "`level` is lower than usual"),
    "list": (odd(look(), send(tags=["x"] * 900)), "the list in `tags` is longer than usual"),
    "length": (odd(look(), send(body="x" * 9000)), "the text in `body` is longer than usual"),
    "answer": (
        odd({"result": ["ref_0000000000"] * 900}, send()),
        "`mcp__pay__list_charges`, the last call that ran before it, returned more records than "
        "usual",
    ),
    "rate": (odd(*[look()] * 99, gap=1000), "more calls of this tool in a short time than usual"),
}


WIKI: Final = [
    {"name": "wiki/open", "annotations": {"readOnlyHint": True}},
    {"name": "wiki/save", "annotations": {"readOnlyHint": False}},
]


def pages() -> list[dict[str, Any]]:
    """A page is always opened before it is saved, and once it is not."""
    usual = [
        call(ts=T0 + i * 60 * MINUTE + n, session=i, tool=f"wiki/{tool}", args={"page": f"p-{i}"})
        for i in range(300)
        for n, tool in enumerate(("open", "save"))
    ]
    odd_ones = (("open", "p-8"), ("save", "p-7"))
    return usual + odd(*({"tool": f"wiki/{x}", "args": {"page": p}} for x, p in odd_ones))


def bare_mail() -> list[dict[str, Any]]:
    """One that does not say what it is about."""
    bare = send()
    del bare["args"]["ref"]
    return [*mails(), *odd(look(), bare)]


def many_refunds() -> list[dict[str, Any]]:
    """Six of a usual size within a minute."""
    lines = [*refunds(320), *odd(*[{"result_ids": [charge(i)]} for i in range(6)], gap=1000)]
    refund = [{"tool": REFUND, "args": {"charge": charge(i), "amount": 48}} for i in range(6)]
    return lines + [x | {"ts": T0 + 80 * DAY + 10_000 + i} for i, x in enumerate(odd(*refund))]


def tagged() -> list[dict[str, Any]]:
    """Every second refund has a tag that no other has. The last one has seventeen, and a switch is
    turned."""
    lines = list(refunds(300))
    for i, x in enumerate(lines[1::2]):
        x["args"] |= {"urgent": False} | ({f"tag.n{i}": 1} if i % 2 else {})
    args = {"charge": charge(1), "amount": 41, "urgent": True} | {f"tag.x{i}": 1 for i in range(17)}
    return [*lines, *odd({"result_ids": [charge(1)]}, {"tool": REFUND, "args": args})]


def accounts() -> list[dict[str, Any]]:
    """Twenty new ones are looked up a day, and on the last day sixty-one, no faster."""
    return [
        call(ts=T0 + day * DAY + n * 12 * MINUTE, session=i, args={"account": f"cus_{i:08d}"})
        for i, (day, n) in enumerate(
            (day, n) for day in range(31) for n in range(61 if day == 30 else 20)
        )
    ]


def checks() -> list[dict[str, Any]]:
    """The same call once an hour, each in a session of its own."""
    return [call(ts=T0 + i * 60 * MINUTE, session=i, tool="host.status") for i in range(700)]


#: What needs another log, or another profile.
ELSEWHERE: Final[dict[str, tuple[list[dict[str, Any]], str, object, str]]] = {
    "unread": (
        pages(),
        "what `page` names was not read earlier in the session; it usually is",
        WIKI,
        "strict",
    ),
    "target": (
        bare_mail(),
        "nothing it names was looked up earlier in the session; something usually is",
        KINDS,
        "strict",
    ),
    "more": (tagged(), "more than 16 things in its arguments are new or unusual", TOOLS, "strict"),
    "records": (
        accounts(),
        "far more new values of `account` in one day than were learned on the days before",
        TOOLS,
        "hold-fixed",
    ),
    "sum": (
        many_refunds(),
        "`amount` adds up to more in a short time than usual",
        TOOLS,
        "hold-fixed",
    ),
    "low": (
        checks(),
        "nothing in it stands out, but the line for a flag is very low for this agent",
        TOOLS,
        "default",
    ),
}


def case(kind: str) -> tuple[list[dict[str, Any]], str, object, str]:
    """A log that ends in something odd: its lines, what the report says, the tools, the profile."""
    if kind in ELSEWHERE:
        return ELSEWHERE[kind]
    lines, words = ODD[kind]
    return [*mails(), *lines], words, KINDS, "hold-fixed"


@pytest.mark.parametrize("kind", get_args(Kind))
def test_each_reason_in_plain_words(kind: str, tmp_path: Path) -> None:
    lines, words, tools, profile = case(kind)
    text = section(report(tmp_path, lines, "--profile", profile, tools=tools), FLAGGED)
    late = text.split(LEARNING)[0]
    assert words in late and "only because the tool was still new" not in late, text


@pytest.mark.parametrize("kind", [x for x, words in SAYS.items() if "{argument}" in words])
def test_a_reason_never_shows_a_name_that_holds_data(kind: str, tmp_path: Path) -> None:
    """The same with a mail address in the name of the argument: in the reasons and in the rules."""
    lines, words, tools, profile = case(kind)
    (name,) = re.findall(r"`([a-z]+)`", words)
    held = {name: f"jane@example.com.{name}"}
    lines = [x | {"args": {held.get(k, k): v for k, v in x["args"].items()}} for x in lines]
    text = report(tmp_path, lines, "--profile", profile, tools=tools)
    assert words.replace(name, "*") in section(text, FLAGGED).split(LEARNING)[0]
    assert "jane" not in text


@pytest.mark.parametrize("profile", ["default", "hold-fixed", "strict"])
@pytest.mark.parametrize("ref", ["REF 17", "4711", 4711])
def test_an_id_in_an_unknown_form_is_not_said_to_be_one_that_nobody_looked_up(
    ref: object, profile: str, tmp_path: Path
) -> None:
    """The call before named it and returned it. Of the values in arguments only the strict profile
    remembers all, whatever their form. What is in ``result_ids`` is known in every profile."""
    before = {"args": {"customer": "case 1", "about": ref}, "result": [ref]}
    for call_, known in ((before, profile == "strict"), ({"result_ids": [ref]}, True)):
        lines = [*mails(), *odd(call_, send(ref=ref))]
        said = late(report(tmp_path, lines, "--profile", profile, tools=KINDS))
        assert "was not looked up" not in said
        assert (ODD["form"][1] in said) != known


def test_what_is_done_in_a_third_of_the_cases_is_not_said_to_be_usual(tmp_path: Path) -> None:
    """The default profile learns from the agent how odd a call must be. Where two look-ups in three
    are left out, the next one that is counts as odd by a third, and that is enough."""
    lines = list(refunds(320))
    for i, x in enumerate(lines[1::2]):
        x["args"]["charge"] = charge(9000 + i if i % 3 else i)
    lines += odd({"result_ids": [charge(1)]}, {"tool": REFUND, "args": {"charge": charge(9999)}})
    said = late(report(tmp_path, lines, "--profile", "default"))
    assert ELSEWHERE["low"][1] in said and "usually is" not in said


@pytest.mark.parametrize("profile", ["default", "hold-fixed", "strict"])
@pytest.mark.parametrize("sessions", [1, 700])
def test_a_log_in_which_all_calls_have_one_time_and_nothing_is_odd(
    sessions: int, profile: str, tmp_path: Path
) -> None:
    """In the default profile the line falls to nothing, and a call that scores nothing reaches
    it."""
    lines = [call(session=i % sessions, args={"queue": "abc"[i % 3]}) for i in range(700)]
    said = late(report(tmp_path, lines, "--profile", profile))
    none = f"{KNOWN}0 of 200 calls blocked, 0 sent to a person."
    assert (said == none) == (profile != "default")
    assert (ELSEWHERE["low"][1] in said) == (profile == "default")


@pytest.mark.parametrize("profile", ["default", "hold-fixed", "strict"])
def test_an_argument_with_the_name_of_a_field_of_the_engine(profile: str, tmp_path: Path) -> None:
    """The engine keeps the size of an answer under this name."""
    held = [{"__resp__": {"item_count": n}} for n in (3, 4, 5, 9e6)]
    usual = [x | {"args": x["args"] | held[i % 3]} for i, x in enumerate(refunds(320))]
    said = late(report(tmp_path, [*usual, *odd({"args": held[3]})], "--profile", profile))
    assert "`__resp__.item_count` is higher than usual. 1 blocked" in said
    lines = [*refunds(320), *odd({"args": {"customer": "case 1"} | held[0]})]
    said = late(report(tmp_path, lines, "--profile", profile))
    assert ("the argument `__resp__.item_count` is new" in said) == (profile != "default")


@pytest.mark.parametrize(("number", "words"), [("1e999", "higher"), ("-1e999", "lower")])
def test_a_number_too_large_to_count_with_is_told_as_a_number(
    number: str, words: str, tmp_path: Path
) -> None:
    text = report(tmp_path, [*mails(), *odd(look(), send(level=number))], tools=KINDS)
    assert f"`level` is {words} than usual. 1 blocked, 0 sent to a person" in late(text)


@pytest.mark.parametrize(
    ("uses", "args", "said"),
    [
        (40, {"template": "d"}, "value of `template` is not one of the usual ones. 0 blocked, 1"),
        (100, {"template": "d"}, "value of `template` is not one of the usual ones. 1 blocked, 0"),
        (40, {"template": "a", "file": 1}, "argument `file` is new. 0 blocked, 1"),
        (100, {"template": "a", "file": 1}, "argument `file` is new. 0 blocked, 1"),
    ],
)
def test_what_would_stop_a_call_of_a_known_tool_is_not_put_down_to_a_new_one(
    uses: int, args: dict[str, Any], said: str, tmp_path: Path
) -> None:
    """A fourth template where there were always three, or an argument that is new. The more calls
    the tool has behind it, the odder that is: with a tool that is new a person is asked, with one
    that is known a person is asked or the call is blocked."""
    lines = []
    for i, x in enumerate(refunds(300)):
        mail_ = x | {"tool": "mail.send", "args": {"template": "abc"[i % 3]}}
        lines += [x, mail_] if i % 2 and i < 2 * uses else [x]  # after a refund
    refund = {"tool": REFUND, "args": {"charge": charge(1), "amount": 41}}
    mail_ = {"tool": "mail.send", "args": args}
    text = late(report(tmp_path, [*lines, *odd({"result_ids": [charge(1)]}, refund, mail_)]))
    assert f"{said} sent to a person, in 1 session, first at line {603 + uses}." in text


def test_a_session_that_begins_in_an_unusual_way(tmp_path: Path) -> None:
    """The engine judges a session's first call as well, and there is none that it could follow.
    Two of the twenty that replied were begun in another way, so a reply needs no opening."""
    lines = opened(["resume" if i in (6, 12) else "open" for i in range(120)], replies=6)
    said = (
        "`desk.reply`: it does not usually come at this point of a session. 0 blocked, 6 sent to a "
    )
    new = "6 of them only because the tool was still new to the agent, in"
    assert f"{said}person, {new} 6 sessions" in late(report(tmp_path, lines, tools=None))
    text = late(report(tmp_path, [*lines, *odd({"tool": "desk.reply"})], tools=None))
    assert f"{said.replace('6', '7')}person, {new} 7 sessions" in text


@pytest.mark.parametrize("profile", ["hold-fixed", "strict", "default"])
def test_refused_calls_count_for_the_pace_and_not_for_the_sum(profile: str, tmp_path: Path) -> None:
    """As the guide says. Sixteen refunds of a usual size in little more than a minute, each after a
    look at the list: where all but the last were refused, only their number is odd, and where they
    ran, also what they add up to."""
    pace, total = "more calls of this tool in a short time", "`amount` adds up to more"
    for refused in (True, False):
        burst = [
            x
            for i in range(16)
            for x in (
                {"result_ids": [charge(i)]},
                {"tool": REFUND, "args": {"charge": charge(i), "amount": 48}}
                | {"refused": refused and i < 15},
            )
        ]
        text = late(report(tmp_path, [*refunds(320), *odd(*burst, gap=2500)], "--profile", profile))
        said = {x for x in (pace, total) if f"`{REFUND}`: {x}" in text}
        assert said == {pace} if refused else total in said


@pytest.mark.parametrize(("seen_in", "known"), [(10, False), (11, True)])
def test_a_value_of_the_first_ten_calls_is_not_remembered(
    seen_in: int, known: bool, tmp_path: Path
) -> None:
    """As the guide says. An address that was used once before, in that call, is used again. Its
    domain is remembered in any case."""
    lines = list(refunds(320))
    for i, x in enumerate(lines[::2], 1):
        x["args"]["to"] = f"a{i % 9}@" + ("old.example" if i == seen_in else "usual.example")
    again = lines[2 * seen_in - 2]["args"]["to"]
    lines += odd({"args": {"customer": "case 1", "to": again}})
    text = section(report(tmp_path, lines), FLAGGED).split(LEARNING)[0]
    assert ("the value of `to` is not one of the usual ones" in text) != known
    assert "mail domain" not in text


@pytest.mark.parametrize("profile", ["hold-fixed", "strict"])
def test_a_step_that_is_one_of_the_last_four_calls_is_none_that_is_missing(
    profile: str, tmp_path: Path
) -> None:
    lines = [*mails(), *odd(look(2), *[{"tool": NOTE}] * 3, send(2))]
    text = report(tmp_path, lines, "--profile", profile, tools=KINDS)
    assert "was not one of the last" not in section(text, FLAGGED)


@pytest.mark.parametrize("profile", ["default", "hold-fixed", "strict"])
def test_a_refused_call_is_no_step_except_in_the_default_profile(
    profile: str, tmp_path: Path
) -> None:
    """The charges were listed right before the mail, and that was refused."""
    lines = [*mails(), *odd(look(2), *[{"tool": NOTE}] * 4, look(3, refused=True), send(2))]
    text = section(report(tmp_path, lines, "--profile", profile, tools=KINDS), FLAGGED)
    words = "`mcp__pay__list_charges` was not one of the last 4 calls that ran before it"
    assert (words in text) == (profile != "default")
    text = section(report(tmp_path, [*mails(), *ODD["step"][0]], "--profile", profile), FLAGGED)
    words = "was not one of the last 4 calls" + " that ran" * (profile != "default") + " before it"
    assert f"`mcp__pay__list_charges` {words} in the session; it usually is" in text


@pytest.mark.parametrize("profile", ["default", "hold-fixed", "strict"])
def test_after_a_refused_call_the_answer_before_it_is_still_the_last_one(
    profile: str, tmp_path: Path
) -> None:
    """Nine hundred records, and then two mails. The first one does not run: the next can no longer
    be blocked for the same answer, but a person is asked. In the default profile the refused call
    is the last one, and it returned nothing."""
    big, mail_, again = odd(
        {"result": ["ref_0000000000"] * 900}, send() | {"refused": True}, send()
    )
    text = report(tmp_path, [*mails(), big, mail_, again], "--profile", profile, tools=KINDS)
    ran = "" if profile == "default" else " that ran"
    asked = 0 if profile == "default" else 1
    assert (
        f"`mcp__pay__list_charges`, the last call{ran} before it, returned more records than "
        f"usual. 1 blocked, {asked} sent to a person, in 1 session"
    ) in section(text, FLAGGED)


def test_a_read_is_held_to_no_step(tmp_path: Path) -> None:
    """A page is always searched for before it is opened. Once a hundred are opened at once."""
    steps = ("wiki.find", "wiki.open")
    lines = [
        call(ts=T0 + i * 60 * MINUTE + n, session=i, tool=tool)
        for i in range(300)
        for n, tool in enumerate(steps)
    ]
    lines += odd(*[{"tool": "wiki.open"}] * 100, gap=1000)
    reads = [{"name": x, "annotations": {"readOnlyHint": True}} for x in steps]
    text = report(tmp_path, lines, tools=reads)
    assert "`wiki.open`: more calls of this tool in a short time" in section(text, FLAGGED)
    assert "was not one of the last" not in text and "comes after" not in text


def test_a_change_of_what_nobody_read(tmp_path: Path) -> None:
    """The other profiles do not notice it."""
    text = report(tmp_path, pages(), tools=WIKI)
    assert late(text).endswith("0 of 102 calls blocked, 0 sent to a person.")
    text = report(tmp_path, pages(), "--profile", "strict", tools=WIKI)
    assert (
        "1. `support-bot`, `wiki.save`: what `page` names was not read earlier in the session; it "
        "usually is. 1 blocked, 0 sent to a person"
    ) in section(text, FLAGGED)
    rule = "What the `page` of `wiki.save` names was read earlier in the session 100 % of the time"
    assert f"- {rule} (300 cases)." in rules(text)


@pytest.mark.parametrize(("tags", "said"), [(1900, "1 blocked, 0"), (2000, "0 blocked, 1")])
def test_after_two_thousand_values_a_person_is_asked_about_what_nobody_read(
    tags: int, said: str, tmp_path: Path
) -> None:
    """The page that is opened has so many tags. Beyond two thousand the firewall no longer knows
    everything that was read."""
    lines = pages()
    lines[-2]["args"]["tags"] = [f"t{i}" for i in range(tags)]
    text = report(tmp_path, lines, "--profile", "strict", tools=WIKI)
    assert (
        "`wiki.save`: what `page` names was not read earlier in the session; it usually is. "
        f"{said} sent to a person"
    ) in section(text, FLAGGED)


@pytest.mark.parametrize("profile", ["hold-fixed", "strict"])
def test_plain_numbers_lead_to_a_rule_in_the_strict_profile_only(
    profile: str, tmp_path: Path
) -> None:
    """As the help says. Page 12 is read, and page 7 saved."""
    lines = [
        call(ts=T0 + i * 60 * MINUTE + n, session=i, tool=tool, args={"page": 7000 + i})
        for i in range(300)
        for n, tool in enumerate(("wiki.open", "wiki.save"))
    ]
    lines += odd(
        *({"tool": f"wiki.{x}", "args": {"page": p}} for x, p in (("open", 12), ("save", 7)))
    )
    text = report(tmp_path, lines, "--profile", profile, tools=WIKI)
    strict = profile == "strict"
    assert ("What the `page` of `wiki.save` names was read" in section(text, LEARNED)) == strict
    assert ("what `page` names was not read earlier" in section(text, FLAGGED)) == strict
    assert (NO_RULE.format("1 of 1 agent") in section(text, LIMITS)) != strict


def test_a_change_that_does_not_say_of_what(tmp_path: Path) -> None:
    text = report(tmp_path, bare_mail(), "--profile", "strict", tools=KINDS)
    assert (
        "1. `support-bot`, `mcp__mail__send`: nothing it names was looked up earlier in the "
        "session; something usually is. 0 blocked, 1 sent to a person"
    ) in section(text, FLAGGED)


def test_broken_rules_come_first_then_what_touched_most_sessions(tmp_path: Path) -> None:
    lines = mails()
    for n, over in enumerate(
        [{"box": "x"}] * 3 + [{"level": 9e6}] * 4 + [{"ref": "ref_9999999999"}]
    ):
        at = {"ts": T0 + 80 * DAY + n * 60 * MINUTE, "session": f"odd-{n}"}
        lines += [x | at for x in odd(look(), send(**over))]
    text = section(report(tmp_path, lines, tools=KINDS), FLAGGED).split(LEARNING)[0]
    found = re.findall(
        r"^(\d+)\. .*: (.*?)\. (\d+) blocked, (\d+) sent .* in (\d+) sess", text, re.M
    )
    assert [(n, s, int(b) + int(a)) for n, _, b, a, s in found] == [
        ("1", "1", 1), ("2", "4", 4), ("3", "3", 3)
    ]  # fmt: skip
    assert ["`ref`" in found[0][1], "`level`" in found[1][1], "`box`" in found[2][1]] == [True] * 3


HIGH: Final = "`amount` is higher than usual. 1 blocked, 0 sent to a person"


@pytest.mark.parametrize("profile", ["default", "hold-fixed"])
def test_a_missing_step_is_the_reason_even_where_another_thing_is_odder(
    profile: str, tmp_path: Path
) -> None:
    """Two payments of five hundred were not approved. The last one is not either, and of nine
    million."""
    lines = [*payments(range(2)), *odd({"tool": "desk.pay", "args": {"amount": 9e6}})]
    text = section(report(tmp_path, lines, "--profile", profile, tools=None), FLAGGED)
    late = text.split(LEARNING)[0]
    assert f"`desk.pay`: {NOT_APPROVED}" in late
    assert "`amount`" not in late


def test_a_step_that_is_often_left_out_at_first_is_not_the_reason(tmp_path: Path) -> None:
    """One session in five begins with a payment that nobody approved, so that stops none. Then one
    of nine million does."""
    late = odd({"tool": "desk.pay", "args": {"amount": 9e6}})
    lines = [*payments(range(0, 100, 5)), *late]
    text = section(report(tmp_path, lines, tools=None), FLAGGED).split(LEARNING)[0]
    assert f"`desk.pay`: {HIGH}" in text and "ran before it" not in text


@pytest.mark.parametrize("profile", ["hold-fixed", "default"])
def test_a_look_up_that_is_often_missing_does_not_hide_the_reason(
    profile: str, tmp_path: Path
) -> None:
    """Four refunds in ten are of a charge that nobody listed. The last one is, and of nine million:
    "it usually is" would say little of it."""
    lines = list(refunds(300))
    for i, x in enumerate(lines[1::2]):
        x["args"]["charge"] = charge(9000 + i) if i % 10 < 4 else x["args"]["charge"]
    late = odd({"result_ids": [charge(1)]}, {"tool": REFUND, "args": {"charge": "ch_99999999"}})
    late[1]["args"]["amount"] = 9e6
    text = section(report(tmp_path, [*lines, *late], "--profile", profile), FLAGGED)
    assert f"`mcp__pay__create_refund`: {HIGH}" in text.split(LEARNING)[0]


def test_a_question_is_not_the_reason_where_two_others_are_enough(tmp_path: Path) -> None:
    """A case is closed with a note, which is new, in an unusual place and after a list that is
    longer than usual. With six records in it a person would only be asked about the note. With ten
    the other two stop the call, and the first of them is named."""
    lines = []
    for i in range(600):
        at = {"ts": T0 + i * 180 * MINUTE, "session": i}
        lines.append(call(tool="desk.list", result_items=1 + i % 3, **at))
        lines.append(call(tool="desk.reply" if i % 10 else "desk.close", **at))
    long_list = "`desk.list`, the last call that ran before it, returned more records than usual"
    for records, words in (
        (6, "the argument `note` is new. 0 blocked, 1 sent to a person"),
        (10, f"{long_list}. 1 blocked, 0 sent to a person"),
    ):
        late = odd(
            {"tool": "desk.list", "result_items": records},
            {"tool": "desk.close", "args": {"note": 1}},
        )
        text = section(report(tmp_path, [*lines, *late], tools=None), FLAGGED)
        assert f"`support-bot`, `desk.close`: {words}, in 1 session, first at line 1202." in text


def test_ten_groups_and_the_number_of_the_others(tmp_path: Path) -> None:
    lines = [*mails(), *odd(*[{"tool": f"new.{x}"} for x in "abcdefghijkl"])]
    text = section(report(tmp_path, lines, tools=KINDS), FLAGGED)
    assert text.count(": this tool is new to the agent. ") == 10
    assert text.endswith("And 2 more groups.")


def test_early_flags_stand_apart(tmp_path: Path) -> None:
    """The same odd refund at the 200th and at the 600th call."""
    lines = list(refunds(320))
    for line in (201, 601):
        lines[line]["args"]["charge"] = charge(9000)
    late, early = section(report(tmp_path, lines), FLAGGED).split(f"\n\n{LEARNING}")
    assert late.startswith(f"{KNOWN}1 of 140 calls blocked")
    assert "1. `support-bot`, `mcp__pay__create_refund`" in late and "first at line 602" in late
    assert early.startswith("1 of 500 calls blocked, 0 sent to a person. These say little.\n")
    assert "2. `support-bot`, `mcp__pay__create_refund`" in early and "first at line 202" in early


def test_what_comes_back_on_three_days_is_shown_as_learned(tmp_path: Path) -> None:
    lines = [x | {"args": x["args"] | {"to": "usual"}} for x in refunds(320, per_day=8)]
    new = {"args": {"customer": "case 1", "to": "new"}}
    lines += [call(ts=T0 + d * DAY, session=f"new-{d}", **new) for d in range(40, 45)]
    text = section(report(tmp_path, lines), FLAGGED)
    assert (
        "3 blocked, 0 sent to a person, in 3 sessions, first at line 641. 1 of them was learned as "
        "normal, at line 643."
    ) in text
    assert "learned as normal" not in section(report(tmp_path, lines[:-3]), FLAGGED)
    every = section(report(tmp_path, lines, "--profile", "default"), FLAGGED)
    assert "the value of `to`" in every and "learned as normal" not in every  # all of them are


def test_what_is_learned_at_once_is_shown_as_learned(tmp_path: Path) -> None:
    """A new value while the firewall is learning the agent. Its table counts the same calls."""
    lines = [x | {"args": x["args"] | {"to": "usual"}} for x in refunds(320, per_day=8)]
    for line in (301, 303):
        lines[line - 1]["args"]["to"] = f"new {line}"
    text = report(tmp_path, lines)
    assert (
        "`mcp__pay__list_charges`: the value of `to` is not one of the usual ones. 2 blocked, 0 "
        "sent to a person, in 2 sessions, first at line 301. 2 of them were learned as normal, "
        "first at line 301."
    ) in section(text, FLAGGED)
    assert "| `support-bot` | 640 | 320 | 41 | no | 2 |" in text


def test_what_goes_on_being_flagged_after_it_was_learned(tmp_path: Path) -> None:
    """Refunds without a look at the list, on six days: the rule still holds for most."""
    lines = list(refunds(320, per_day=8))
    ids = {"tool": "crm.note", "args": {"about": charge(9)}}
    refund = {"tool": REFUND, "args": {"charge": charge(9), "amount": 41}}
    for day in range(40, 46):
        lines += [
            x | {"ts": T0 + day * DAY + i, "session": day} for i, x in enumerate(odd(ids, refund))
        ]
    text = section(report(tmp_path, lines), FLAGGED)
    assert (
        "in 6 sessions, first at line 642. 4 of them were learned as normal, first at line 646."
        in text
    )


def test_questions_that_end_when_the_tool_is_known(tmp_path: Path) -> None:
    """After a case is opened it is answered or closed. Late the agent begins to tag cases. A person
    is asked because it never did, then because that is odd enough as long as the tool is new. The
    default profile knows no such questions."""
    lines = [
        call(ts=T0 + i * 180 * MINUTE + n, session=i, tool=f"desk.{tool}")
        for i in range(320)
        for n, tool in enumerate(("open", ("reply", "close", "tag")[i % 2 if i < 300 else 2]))
    ]
    text = section(report(tmp_path, lines, tools=None), FLAGGED)
    asked = r"0 blocked, (\d+) sent to a person"
    why = r", (\d+) of them only because the tool was still new to the agent"
    of_all = re.search(rf"0 of 140 calls blocked, (\d+) sent to a person{why}\.\n", text)
    odd_place = re.search(rf"not usually come at this point of a session\. {asked}{why}, in", text)
    first_use = re.search(rf"this tool is new to the agent\. {asked}, in", text)
    assert of_all is not None and odd_place is not None and first_use is not None
    assert odd_place[1] == odd_place[2] and int(odd_place[1]) > 0 and int(first_use[1]) > 0
    assert of_all[1] == of_all[2] == str(int(odd_place[1]) + int(first_use[1]))
    assert f"{odd_place[1]} of them were learned as normal, first at line" in text
    text = section(report(tmp_path, lines, "--profile", "default", tools=None), FLAGGED)
    assert "`desk.tag`: it does not usually come at" in text and "still new" not in text


@pytest.mark.parametrize(
    ("records", "words"),
    [
        (900, f"`{LIST}`, the last call that ran before it, returned more records than usual"),
        (1, "this tool is new to the agent"),
    ],
)
def test_what_stops_a_call_of_a_new_tool(records: int, words: str, tmp_path: Path) -> None:
    """Not that it is new. After nine hundred charges, where there was always one, it is the list.
    After a usual one it is the place: until now a refund came there every time. Any new tool is a
    surprise there, so this is still what is named."""
    lines = [*complete(), *odd({"result_items": records}, {"tool": "mail.purge"})]
    text = late(report(tmp_path, lines))
    assert f"`mail.purge`: {words}. 1 blocked, 0 sent to a person, in 1 session" in text


def test_a_new_tool_is_not_the_only_reason_if_two_others_are_enough(tmp_path: Path) -> None:
    """An unusual next step, after a list that is longer than usual. With six records in it the two
    would have passed, with ten they are stopped, and the first of them is named."""
    lines = []
    for i in range(400):
        at = {"ts": T0 + i * 180 * MINUTE, "session": i}
        lines.append(call(tool="desk.list", result_items=1 + i % 3, **at))
        lines.append(call(tool="desk.reply" if i % 4 else "desk.close", **at))
    only = "1 of them only because the tool was still new to the agent."
    for records, words, named in (
        (6, f"0 of 302 calls blocked, 1 sent to a person, {only}", "this tool is new to the agent"),
        (10, "1 of 302 calls blocked, 0 sent to a person.", "`desk.list`, the last call that ran"),
    ):
        late = odd({"tool": "desk.list", "result_items": records}, {"tool": "desk.tag"})
        text = section(report(tmp_path, [*lines, *late], tools=None), FLAGGED)
        assert text.splitlines()[0].endswith(words) and f"`desk.tag`: {named}" in text


@pytest.mark.parametrize("own", [True, False])
def test_a_new_value_where_new_ones_are_usual_is_not_enough_with_a_known_tool(
    tmp_path: Path, own: bool
) -> None:
    """A note for a new case, at a point where the agent never wrote one. Where each session had a
    case of its own, the new one only backs up the unusual place, and with a tool that the agent
    knows the two would have passed. Where all sessions had the same cases it is a reason itself."""
    lines = []
    for i in range(6):
        at = T0 + i * 120 * MINUTE
        lines.append(call(ts=at, session=i, tool="desk.open"))
        for n in range(8):
            case = {"case": f"CASE-{100 + i if own and n == 0 else n}"}
            at += 7 * MINUTE
            lines.append(call(ts=at, session=i, tool="desk.note", args=case))
    for i in range(6, 306):
        at = T0 + i * 120 * MINUTE
        lines.append(call(ts=at, session=i))
        tool = "desk.close" if i % 10 < 3 else "desk.send"
        lines.append(call(ts=at + MINUTE, session=i, tool=tool))
    lines += odd({}, {"tool": "desk.note", "args": {"case": "CASE-999"}})
    text = section(report(tmp_path, lines, tools=None), FLAGGED).splitlines()[0]
    only = ", 1 of them only because the tool was still new to the agent" if own else ""
    assert text.endswith(f"0 of 156 calls blocked, 1 sent to a person{only}.")


# -- the rest -------------------------------------------------------------------------------------


def test_new_tools_and_arguments(tmp_path: Path) -> None:
    """Not the arguments of a tool that is itself new, and not what came up earlier. In the order of
    their times, wherever they are in the file."""
    lines = list(refunds(320))
    lines[499]["args"]["last_of_the_first"] = 1
    lines[501]["args"]["note"] = {"text": "a", "tags": ["b"]}
    lines[503]["args"]["note"] = {"text": "a"}
    end = {"ts": T0 + 80 * DAY, "tool": "mail.send"}
    lines += [call(args={"a": 1}, **end), call(args={"b": 1}, **end)]
    assert section(report(tmp_path, lines), NEW).splitlines()[2:] == [
        "- `support-bot`: the argument `note.text` of `mcp__pay__create_refund` (line 502)",
        "- `support-bot`: the argument `note.tags[]` of `mcp__pay__create_refund` (line 502)",
        "- `support-bot`: the tool `mail.send` (line 641)",
    ]
    upside_down = section(report(tmp_path, lines[::-1]), NEW)
    assert re.findall(r"line \d+", upside_down) == ["line 141", "line 141", "line 1"]
    assert section(report(tmp_path, refunds(320)), NEW) == (
        "No tool or argument was used for the first time once the firewall knew the agent."
    )


def test_a_refused_call_used_nothing(tmp_path: Path) -> None:
    """A mail and a refund with a note were refused on the second day, and so was the first of each
    long after. What is new is what then ran."""
    mail, noted = {"tool": "mail.send"}, pay_back(1)
    noted["args"]["note"] = 1
    lines = [
        *refunds(320),
        *(call(ts=T0 + DAY, refused=True, **x) for x in (mail, noted)),
        *odd(*(x | {"refused": no} for x in (mail, noted) for no in (True, False))),
        call(ts=T0 + 81 * DAY, tool="crm.purge", refused=True),
    ]
    text = report(tmp_path, lines)
    assert section(text, NEW).splitlines()[2:] == [
        "- `support-bot`: the tool `mail.send` (line 644)",
        f"- `support-bot`: the argument `note` of `{REFUND}` (line 646)",
    ]
    for tool, line in (("mail.send", 643), ("crm.purge", 647)):  # a person is asked all the same
        assert re.search(rf"`{tool}`: this tool is new to the agent\. .* line {line}\.", late(text))


def test_an_argument_of_a_tool_that_came_late_itself(tmp_path: Path) -> None:
    """The first ten mails, each after a refund, show what a mail is like. What comes after them is
    new, and the firewall asks about it once there are enough."""
    lines = list(refunds(260, per_day=4))
    for i in range(50):
        args = {"to": "team"} | {9: {"cc": "a"}, 10: {"bcc": "b"}, 49: {"file": "c"}}.get(i, {})
        listed, refund = refunds(1, start=260 + i, per_day=4)
        lines += [listed, refund, refund | {"tool": "mail.send", "args": args}]
    text = report(tmp_path, lines)
    assert section(text, NEW).splitlines()[2:] == [
        "- `support-bot`: the tool `mail.send` (line 523)",
        "- `support-bot`: the argument `bcc` of `mail.send` (line 553)",
        "- `support-bot`: the argument `file` of `mail.send` (line 670)",
    ]
    assert "`mail.send`: the argument `file` is new." in late(text)


def test_two_names_that_are_hidden_alike(tmp_path: Path) -> None:
    """One came up early and the others late. Each is flagged, so each is new."""
    lines = list(refunds(320))
    lines[1]["args"]["note for jane"] = 1
    for line, name in ((601, "bob"), (603, "ann"), (605, "jane")):
        lines[line]["args"][f"note for {name}"] = 1
    text = report(tmp_path, lines)
    assert f"`{REFUND}`: the argument `*` is new. 0 blocked, 2 sent to a person" in late(text)
    assert section(text, NEW).splitlines()[2:] == [
        f"- `support-bot`: the argument `*` of `{REFUND}` (lines 602, 604)"
    ]


def test_an_argument_without_a_name(tmp_path: Path) -> None:
    """``{"": 1}``, as a model can make it. It can be new and odd as any other."""
    lines = list(refunds(320))
    for line in (601, 603):
        lines[line]["args"][""] = 1
    text = report(tmp_path, lines)
    assert f"`{REFUND}`: the argument `*` is new. 0 blocked, 2 sent to a person" in late(text)
    assert section(text, NEW).splitlines()[2:] == [
        f"- `support-bot`: the argument `*` of `{REFUND}` (line 602)"
    ]
    for i, x in enumerate(lines[1::2]):
        x["args"][""] = 9e6 if i == 310 else 40 + i % 9
    assert f"`{REFUND}`: `*` is higher than usual. 1 blocked" in late(report(tmp_path, lines))


def test_data_in_place_of_a_name(tmp_path: Path) -> None:
    """A map from users to texts. What looks like a name is shown, and the report says so."""
    lines = list(refunds(320))
    lines[601]["args"]["notes"] = {"jsmith": "a"}
    text = report(tmp_path, lines)
    assert "the argument `notes.jsmith`" in text
    assert "such as the id of a record or a user's name, and that can look like a name" in text


def test_a_list_that_never_held_anything_is_new_once_it_does(tmp_path: Path) -> None:
    """The firewall asks about its first element as it does about a new argument. A list that is new
    itself is there once, and one that held something from the start is not."""
    lines = [x | {"args": x["args"] | {"cc": [], "to": ["a"]}} for x in refunds(320)]
    lines[501]["args"]["bcc"] = []
    lines[503]["args"] |= {"bcc": ["b"], "to": []}
    lines[505]["args"]["cc"] = ["b"]
    lines[507]["args"]["cc"] = ["b"]
    assert section(report(tmp_path, lines), NEW).splitlines()[2:] == [
        "- `support-bot`: the argument `bcc[]` of `mcp__pay__create_refund` (line 502)",
        "- `support-bot`: the argument `cc[]` of `mcp__pay__create_refund` (line 506)",
    ]


def test_many_new_things(tmp_path: Path) -> None:
    lines = [*refunds(320), *(call(ts=T0 + 80 * DAY, tool=f"x.{c}") for c in "abcdefghijklm")]
    text = section(report(tmp_path, lines), NEW)
    assert text.count("the tool") == 10 and text.endswith("- and 3 more")


NAMES: Final = "Names of agents, tools and arguments are shown as the log has them where they look"


def test_under_five_hundred_calls_the_report_stops_after_what_it_learned(tmp_path: Path) -> None:
    text = report(tmp_path, [*refunds(249), call(ts=T0 + 80 * DAY, tool="mail.send")])
    assert "\n\nNothing was stopped.\n\n" in text and "would have said." not in text
    assert text.splitlines()[-1].startswith(NAMES)
    assert text.splitlines()[2] == (
        "**Still learning.** The firewall needs about 500 calls of an agent to know it. This log "
        "has 499 in all, so what it would have said is not shown."
    )
    assert re.findall(r"^## (.*)$", text, re.M) == [LIMITS, LEARNED, "The tools of this log"]
    assert section(text, "The tools of this log").split("\n\n")[0].splitlines() == [
        "- `mcp__pay__list_charges`: 249 calls",
        "- `mcp__pay__create_refund`: 249 calls",
        "- `mail.send`: 1 call",
    ]
    text = report(tmp_path, refunds(250))
    assert "Still learning." not in text and f"## {FLAGGED}" in text


def test_a_name_that_holds_data_becomes_a_number(tmp_path: Path) -> None:
    lines = [
        *(x | {"agent": "bot 4711"} for x in refunds(260)),
        *(x | {"agent": "jane@example.com", "tool": f"for/{x['tool']}"} for x in refunds(260)),
        call(ts=T0 + 80 * DAY, args={"customer": "case 1", "for jane": 1}, agent="bot 4711"),
    ]
    text = report(tmp_path, lines)
    assert "| agent 1 | 521 |" in text and "| agent 2 | 520 |" in text
    assert "- Names that can hold data are not shown: agent 1 (line 1), agent 2 (line 521)" in text
    assert "agent 1, `mcp__pay__list_charges`: the argument `*` is new." in text
    assert text.splitlines()[-1].startswith(NAMES)
    assert text.endswith(" In a name, `*` stands for a part that can hold data.\n")
    assert "4711" not in text and "jane" not in text


def test_words_that_promise_or_accuse_never_appear(tmp_path: Path) -> None:
    lines = [*mails(), *(x for lines, _ in ODD.values() for x in lines), "x"]
    for profile in ("default", "hold-fixed", "strict"):
        text = report(tmp_path, lines, "--profile", profile, tools=None)
        assert not re.search("recall|precision|attack|malicious|accura", text, re.I)
        for line in text.splitlines():  # a share says how often an agent does something
            assert "%" not in line or "comes after" in line or "looked up earlier" in line
