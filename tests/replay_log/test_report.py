"""The report, as somebody reads it who has never heard of the engine."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Final, get_args

import pytest

from agentfw import __version__
from agentfw.replay_log.monitor import Kind
from agentfw.replay_log.report import SAYS
from tests.replay_log.logs import (
    DAY,
    MINUTE,
    REFUND,
    T0,
    TOOLS,
    call,
    charge,
    refunds,
    report,
    section,
)

LIMITS, LEARNED = "What this log cannot show", "What it learned"
FLAGGED, NEW = "What it would have stopped or asked about", "New things"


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
judges a look-up as strictly as a change, so expect more flags.
- The log covers 16 days. With fewer than 30, what an agent does once a month looks new.

## What it learned

| Agent | Calls | Sessions | Days | Still learning | Flagged but learned |
| --- | --- | --- | --- | --- | --- |
| `support-bot` | 603 | 301 | 16 | no | 0 |

The firewall is still learning an agent for about its first 500 calls. The last column counts the \
calls among these 500 that were flagged and learned as normal all the same.

A flagged call is learned when the same has come up in 3 sessions on 3 days or more. Some are \
learned at once, while the agent or the tool is new.

The rules below are those at the end of the log. Their numbers count the calls that were learned.

Rules of `support-bot`:

- The `charge` of `mcp__pay__create_refund` was looked up earlier in the session in 100 % of 290 \
cases.
- `mcp__pay__create_refund` comes after `mcp__pay__list_charges`, at most 4 calls later, in 100 % \
of 300 calls.

## What it would have stopped or asked about

After the first 500 calls of an agent: 1 of 103 calls blocked, 1 sent to a person, 1 of them only \
because the tool was still new to the agent.

1. `support-bot`, `mcp__pay__create_refund`: the value of `charge` was not looked up earlier in \
the session; it usually is. 1 blocked, 0 sent to a person, in 1 session, first at line 602.
2. `support-bot`, `mcp__crm__close_case`: this tool is new to the agent. 0 blocked, 1 sent to a \
person, in 1 session, first at line 603.

Among the first 500 calls of an agent: 0 of 500 calls blocked, 0 sent to a person.

## New things

First seen after an agent's 500th call:

- `support-bot`: the tool `mcp__crm__close_case` (line 603)

## How to read this

A flag is not proof of a problem. No flag is not proof of safety. In the agentfw repository, \
`docs/replay-report.md` says what each reason and each profile means.

Names of agents, tools and arguments are shown as the log has them where they look like names: \
read them through before you pass this report on.
"""


# -- what the log cannot show ---------------------------------------------------------------------


def complete() -> Iterator[Any]:
    """Refunds over forty days."""
    return refunds(320, per_day=8)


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
        ("hold-fixed", "as strictly as a change, so expect more flags."),
        ("strict", "It cannot check that what is changed was read before."),
    ],
)
def test_no_kinds(profile: str, words: str, tmp_path: Path) -> None:
    text = limits(tmp_path, complete(), "--profile", profile, tools=None)
    assert text.startswith("- Nothing says which tools read and which ones write (`--tools`).")
    assert text.endswith(words) and len(text.splitlines()) == 1


NO_RULE: Final = (
    "- No look-up rule was formed for {}, so a change of something that nobody looked up can go "
    "unnoticed there."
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
    assert "After the first 500 calls of an agent: 0 of 142 calls blocked, 0 sent" in text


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
        "- No agent has more than one session, so an id that came up once counts as looked up from "
        "then on. `agent` is meant to name a kind of agent, and `session` one run of it."
    )
    one = [x | {"session": "run"} for x in complete()]
    each = [x | {"agent": x["session"]} for x in complete()]
    for lines in (one, each):
        assert words in limits(tmp_path, lines).splitlines()
    assert words not in limits(tmp_path, [*one, call()]).splitlines()


# -- what it learned ------------------------------------------------------------------------------


def test_an_agent_is_learning_for_five_hundred_calls(tmp_path: Path) -> None:
    lines = [*refunds(250), *refunds(249, start=250, agent="new-bot")]
    text = report(tmp_path, lines)
    assert section(text, LEARNED).splitlines()[2:4] == [
        "| `support-bot` | 500 | 250 | 13 | no | 0 |",
        "| `new-bot` | 498 | 249 | 14 | yes | 0 |",
    ]
    assert "After the first 500 calls of an agent: there are none." in section(text, FLAGGED)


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
        ("default", "This profile learns every call that ran as normal, flagged or not."),
        ("hold-fixed", "Some are learned at once, while the agent or the tool is new."),
        ("strict", "A call that breaks a look-up rule is never learned."),
    ],
)
def test_when_a_flagged_call_is_learned(profile: str, words: str, tmp_path: Path) -> None:
    for lines in (refunds(300), refunds(20)):
        text = section(report(tmp_path, lines, "--profile", profile), LEARNED).split("\n\n")[2]
        assert text.endswith(words)
        assert ("in 3 sessions on 3 days" in text) == (profile != "default")


def test_at_most_five_rules_and_none_where_there_is_none(tmp_path: Path) -> None:
    steps = [f"desk.step_{x}" for x in "abcdefg"]
    lines = [
        call(ts=T0 + i * DAY // 9 + n, session=i, tool=tool)
        for i in range(100)
        for n, tool in enumerate(steps)
    ]
    text = section(report(tmp_path, lines), LEARNED)
    assert text.count("comes after") == 5 and text.endswith("- and 13 more")
    assert "`desk.step_b` comes after `desk.step_a`, at most 4 calls later, in 100 % of" in text
    lines = [call(ts=T0 + i * DAY // 9, session=i, tool=steps[i % 7]) for i in range(600)]
    assert "\n\nNo rule was formed. " in section(report(tmp_path, lines), LEARNED)


def test_how_many_calls_a_rule_takes(tmp_path: Path) -> None:
    none, look_up, both = (section(report(tmp_path, refunds(n)), LEARNED) for n in (29, 30, 50))
    assert none.endswith(
        "No rule was formed. That takes at least 50 calls of a tool that nearly always come after "
        "the same other tool, or at least 20 whose ids were nearly always looked up before."
    )
    assert "in 100 % of 20 cases." in look_up and "comes after" not in look_up
    assert "in 100 % of 50 calls." in both


def test_a_share_is_never_rounded_up(tmp_path: Path) -> None:
    """One refund of 300 was of a charge that nobody listed: 99.7 %."""
    lines = list(refunds(300))
    lines[301]["args"]["charge"] = charge(9000)
    text = section(report(tmp_path, lines, "--profile", "default"), LEARNED)
    assert "`mcp__pay__create_refund` was looked up earlier in the session in 99 % of 290" in text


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


def odd(*calls: dict[str, Any], gap: int = MINUTE) -> list[dict[str, Any]]:
    """A session after all others."""
    ts = T0 + 80 * DAY
    return [call(ts=ts + n * gap, session="odd") | x for n, x in enumerate(calls)]


def look(i: int = 0, **over: Any) -> dict[str, Any]:
    return {"result": [f"ref_{i:010d}"]} | over


def send(i: int = 0, **over: Any) -> dict[str, Any]:
    return {"tool": SEND, "args": mail(i, **over)}


ODD: Final[dict[str, tuple[list[dict[str, Any]], str]]] = {
    "lookup": (
        odd(look(1), send(2)),
        "the value of `ref` was not looked up earlier in the session; it usually is",
    ),
    "step": (  # it was called, five calls earlier
        odd(look(2), *[{"tool": NOTE}] * 4, send(2)),
        "`mcp__pay__list_charges` was not one of the last 4 calls before it in the session; it "
        "usually is",
    ),
    "order": (odd(look(), {"tool": NOTE}), "it does not usually follow the calls before it"),
    "tool": (odd(look(), {"tool": "mail.purge"}), "this tool is new to the agent"),
    "argument": (odd(look(), send(bcc="x")), "the argument `bcc` is new"),
    "text": (odd(look(), send(level="90_000")), "`level` is a text, and so far it was a number"),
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
    "higher": (odd(look(), send(level=9e6)), "`level` is far higher than usual"),
    "lower": (odd(look(), send(level=0)), "`level` is far lower than usual"),
    "list": (odd(look(), send(tags=["x"] * 900)), "the list in `tags` is far longer than usual"),
    "length": (odd(look(), send(body="x" * 9000)), "the text in `body` is far longer than usual"),
    "records": (
        odd({"result": ["ref_0000000000"] * 900}, send()),
        "`mcp__pay__list_charges`, the call before it, returned far more records than usual",
    ),
    "rate": (odd(*[look()] * 99, gap=1000), "far more calls of this tool in a short time"),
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
    "sum": (
        many_refunds(),
        "`amount` adds up to far more in a short time than usual",
        TOOLS,
        "hold-fixed",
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
    late = text.split("Among the first")[0]
    assert words in late and "only because the tool was still new" not in late, text


@pytest.mark.parametrize("kind", [x for x, words in SAYS.items() if "{argument}" in words])
def test_a_reason_never_shows_a_name_that_holds_data(kind: str, tmp_path: Path) -> None:
    """The same with a mail address in the name of the argument: in the reasons and in the rules."""
    lines, words, tools, profile = case(kind)
    (name,) = re.findall(r"`([a-z]+)`", words)
    held = {name: f"jane@example.com.{name}"}
    lines = [x | {"args": {held.get(k, k): v for k, v in x["args"].items()}} for x in lines]
    text = report(tmp_path, lines, "--profile", profile, tools=tools)
    assert words.replace(name, "*") in section(text, FLAGGED).split("Among the first")[0]
    assert "jane" not in text


@pytest.mark.parametrize("profile", ["hold-fixed", "strict"])
def test_a_step_that_is_one_of_the_last_four_calls_is_none_that_is_missing(
    profile: str, tmp_path: Path
) -> None:
    lines = [*mails(), *odd(look(2), *[{"tool": NOTE}] * 3, send(2))]
    text = report(tmp_path, lines, "--profile", profile, tools=KINDS)
    assert "was not one of the last" not in section(text, FLAGGED)


def test_a_refused_call_is_no_step_in_the_strict_profile(tmp_path: Path) -> None:
    """The charges were listed right before the mail, and that was refused."""
    lines = [*mails(), *odd(look(2), *[{"tool": NOTE}] * 4, look(3, refused=True), send(2))]
    strict, other = (
        section(report(tmp_path, lines, "--profile", x, tools=KINDS), FLAGGED)
        for x in ("strict", "hold-fixed")
    )
    assert (
        "`mcp__pay__list_charges` was not one of the last 4 calls that ran before it in the "
        "session; it usually is"
    ) in strict
    assert "was not one of the last" not in other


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
    assert "`wiki.open`: far more calls of this tool in a short time" in section(text, FLAGGED)
    assert "was not one of the last" not in text and "comes after" not in text


def test_a_change_of_what_nobody_read(tmp_path: Path) -> None:
    text = report(tmp_path, pages(), "--profile", "strict", tools=WIKI)
    assert (
        "1. `support-bot`, `wiki.save`: what `page` names was not read earlier in the session; it "
        "usually is. 1 blocked, 0 sent to a person"
    ) in section(text, FLAGGED)
    rule = "What the `page` of `wiki.save` names was read earlier in the session in 100 % of 300"
    assert rule in section(text, LEARNED)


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
    text = section(report(tmp_path, lines, tools=KINDS), FLAGGED).split("Among the first")[0]
    found = re.findall(
        r"^(\d+)\. .*: (.*?)\. (\d+) blocked, (\d+) sent .* in (\d+) sess", text, re.M
    )
    assert [(n, s, int(b) + int(a)) for n, _, b, a, s in found] == [
        ("1", "1", 1), ("2", "4", 4), ("3", "3", 3)
    ]  # fmt: skip
    assert ["`ref`" in found[0][1], "`level`" in found[1][1], "`box`" in found[2][1]] == [True] * 3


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
    late, early = section(report(tmp_path, lines), FLAGGED).split("\n\nAmong the first 500 calls")
    assert "After the first 500 calls of an agent: 1 of 140 calls blocked" in late
    assert "1. `support-bot`, `mcp__pay__create_refund`" in late and "first at line 602" in late
    assert early.startswith(" of an agent: 1 of 500 calls blocked, 0 sent to a person.")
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
    odd_place = re.search(rf"does not usually follow the calls before it\. {asked}{why}, in", text)
    first_use = re.search(rf"this tool is new to the agent\. {asked}, in", text)
    assert of_all is not None and odd_place is not None and first_use is not None
    assert odd_place[1] == odd_place[2] and int(odd_place[1]) > 0 and int(first_use[1]) > 0
    assert of_all[1] == of_all[2] == str(int(odd_place[1]) + int(first_use[1]))
    assert f"{odd_place[1]} of them were learned as normal, first at line" in text
    text = section(report(tmp_path, lines, "--profile", "default", tools=None), FLAGGED)
    assert "`desk.tag`: it does not usually follow" in text and "still new" not in text


def test_a_new_tool_is_not_the_only_reason_if_two_others_are_enough(tmp_path: Path) -> None:
    """An unusual next step, after a list that is longer than usual. With six records in it the two
    would have passed, with ten they are stopped."""
    lines = []
    for i in range(400):
        at = {"ts": T0 + i * 180 * MINUTE, "session": i}
        lines.append(call(tool="desk.list", result_items=1 + i % 3, **at))
        lines.append(call(tool="desk.reply" if i % 4 else "desk.close", **at))
    only = "1 of them only because the tool was still new to the agent."
    for records, words in (
        (6, f"0 of 302 calls blocked, 1 sent to a person, {only}"),
        (10, "1 of 302 calls blocked, 0 sent to a person."),
    ):
        late = odd({"tool": "desk.list", "result_items": records}, {"tool": "desk.tag"})
        text = section(report(tmp_path, [*lines, *late], tools=None), FLAGGED)
        assert text.splitlines()[0].endswith(words) and "`desk.tag`: this tool is new" in text


# -- the rest -------------------------------------------------------------------------------------


def test_new_tools_and_arguments(tmp_path: Path) -> None:
    """Not the arguments of a tool that is itself new, and not what came up earlier."""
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
    assert section(report(tmp_path, refunds(320)), NEW) == (
        "No tool or argument was seen for the first time after an agent's 500th call."
    )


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
