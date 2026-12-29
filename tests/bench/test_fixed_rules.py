"""Fixed rules, driven by the replay (``agentfw.bench.fixed_rules``)."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import orjson
import pytest

from agentfw.bench.fixed_rules import Check, FixedRules, RuleError, idle, load_rules
from agentfw.bench.replay import OutcomeMode, ScoreRow, SplitSpec, replay
from agentfw.core.envelope import Label, RawCall, ResponseMeta
from agentfw.core.normalize import flatten
from tests.factories import make_raw

ROOT = Path(__file__).resolve().parents[2]
READ, WRITE = "box.read", "box.write"
AGENTS, TOOLS = ("a1", "a2"), (READ, WRITE)
SECOND, MINUTE, HOUR, DAY = 1_000, 60_000, 3_600_000, 86_400_000
T0 = 1_700_000_000_000

Rows = Callable[..., list[ScoreRow]]


def rule(check: object, **over: Any) -> dict[str, Any]:
    return {"id": "r1", "agent": "a1", "tool": "*", "check": check, "action": "block"} | over


def call(at: int = 0, tool: str = WRITE, /, session: str = "s1", **over: Any) -> RawCall:
    """A call ``at`` milliseconds after the first; ``over``: other fields of ``RawCall``."""
    fields = {"args": {}, "response_meta": ResponseMeta()} | over
    return make_raw(ts_unix_ms=T0 + at, tool_id=tool, session_id=session, seq_no=at, **fields)


@pytest.fixture
def rows(tmp_path: Path) -> Rows:
    """Writes the rules to a file, replays the calls and returns the rows in the order of time.
    ``strict``: a score that changes the detector's state is an error."""

    def run(
        rules: list[dict[str, Any]],
        *calls: RawCall,
        outcomes: OutcomeMode = "allow",
        attacks: tuple[RawCall, ...] = (),
    ) -> list[ScoreRow]:
        path = tmp_path / "rules.json"
        path.write_bytes(orjson.dumps({"rules": rules}))
        detector = FixedRules(load_rules(path, AGENTS, TOOLS))
        labels = {
            c.envelope_id: Label(
                envelope_id=c.envelope_id, label="attack", attack_family="f", attack_id="x"
            )
            for c in attacks
        }
        return replay(
            calls,
            labels,
            detector,
            SplitSpec(),
            outcomes=outcomes,
            score_view="pre_response",
            strict=True,
        )

    return run


@pytest.fixture
def stopped(rows: Rows) -> Callable[..., list[bool]]:
    def run(*args: Any, **kw: Any) -> list[bool]:
        return [r.decision == "block" for r in rows(*args, **kw)]

    return run


Stopped = Callable[..., list[bool]]


@pytest.mark.parametrize(
    ("check", "broken", "kept"),
    [
        ({"max_value": ["p.amount", 100]}, {"p": {"amount": 100.5}}, {"p": {"amount": 100}}),
        ({"max_value": ["p.amount", 100]}, {"p": {"amount": "250"}}, {"p": {"amount": "9 lives"}}),
        ({"max_value": ["n[]", 5]}, {"n": [1, 6]}, {"n": [1, 5]}),
        ({"max_length": ["body", 50]}, {"body": "x" * 51}, {"body": "x" * 50}),
        ({"max_length": ["body", 2]}, {"body": "123"}, {"body": 123}),
        ({"max_items": ["files[]", 2]}, {"files": [{}, {}, {}]}, {"files": [{}, {}]}),
        ({"max_items": ["a[].b[]", 1]}, {"a": [{"b": []}, {"b": [1, 2]}]}, {"a": [{"b": [1]}] * 3}),
        ({"allow_values": ["to", ["*@home", "x?"]]}, {"to": "me@away"}, {"to": "ME@HOME"}),
        ({"allow_values": ["to[]", ["a"]]}, {"to": ["a", "b"]}, {"to": ["a", "a"]}),
        ({"allow_values": ["n", ["412", "true"]]}, {"n": 41}, {"n": 412.0}),
        ({"deny_values": ["path", ["/etc/*"]]}, {"path": "/ETC/x" + "y" * 60}, {"path": "/x/etc/"}),
        ({"deny_values": ["on", ["true", "null"]]}, {"on": True}, {"on": "yes"}),
        ({"deny_values": ["body", ["a*c"]]}, {"body": "a\nb\nc"}, {"body": "a\nb"}),
        ({"deny_values": ["a.b", ["*"]]}, {"a": {"b": None}}, {"a": {"c": 1}}),
        ({"allow_arguments": ["p.*", "f[].id"]}, {"p": {"x": 1}, "q": 2}, {"P": {"x": 1}}),
        ({"allow_arguments": ["f[].t[]"]}, {"f": [{"t": [1]}, {"n": 1}]}, {"f": [{"t": [1]}]}),
        ({"allow_arguments": ["to", "p"]}, {"to": "x", "force": {}}, {"to": "x", "p": {}}),
        ({"allow_arguments": ["to", "l[]"]}, {"to": "x", "who": []}, {"to": "x", "l": []}),
        ({"allow_arguments": ["f[].id", "p.*"]}, {"f": [{"id": 1}, {}]}, {"p": {"x": {"y": []}}}),
        ({"deny_values": ["p", ["*"]]}, {"p": ""}, {"p": {}}),
    ],
)
def test_a_check_on_the_arguments(
    stopped: Stopped, check: object, broken: dict[str, Any], kept: dict[str, Any]
) -> None:
    calls = call(0, args=broken), call(1, args=kept), call(2, args={})
    assert stopped([rule(check)], *calls) == [True, False, False]


def test_a_path_is_spelled_as_the_engine_spells_it(stopped: Stopped) -> None:
    """The engine names what is in a list. An empty one is named as if something were."""
    args = {"a": 1, "b": {"c": [{"d": "x"}, {"d": "y", "e": [[2]]}]}, "f": [None], "g": []}
    paths = [*flatten(args)[0], "g[]"]
    assert stopped([rule({"allow_arguments": paths})], call(args=args)) == [False]
    for path in paths:
        others = [p for p in paths if p != path]
        assert stopped([rule({"allow_arguments": others})], call(args=args)) == [True], path


def test_deny_looks_only_at_the_calls_of_its_agent_tool_and_when(stopped: Stopped) -> None:
    only = rule("deny", tool=[WRITE], when={"to": "*.example", "n": "?"})
    good = {"to": "a.EXAMPLE", "n": 7}
    assert stopped(
        [only],
        call(0, args=good),
        call(1, args=good | {"n": 70}),
        call(2, args={"to": "a.example"}),  # one of the named arguments is not there
        call(3, args=good | {"to": ["b", "c.example"]}),
        call(4, args=good | {"to": ["b", "c"]}),
        call(5, READ, args=good),
        call(6, args=good, agent_id="a2"),
    ) == [True, False, False, False, False, False, False]
    lists = rule("deny", when={"to[]": "*.example"})
    assert stopped(
        [lists], call(0, args={"to": ["b", "c.example"]}), call(1, args={"to": ["b"]})
    ) == [True, False]


def test_ask_sends_a_call_to_a_person_and_block_wins(rows: Rows) -> None:
    ask = rule({"max_value": ["n", 1]}, id="ask", action="ask")
    block = rule({"max_value": ["n", 5]}, id="block")
    got = rows([ask, block], *(call(i, args={"n": n}) for i, n in enumerate((1, 2, 6))))
    assert [r.decision for r in got] == ["allow", "require_approval", "block"]
    assert [r.fused_score for r in got] == [0.0, 1.0, 1.0]


def test_a_row_names_the_rules_that_were_broken_and_never_a_value(rows: Rows) -> None:
    rules = [
        rule({"deny_values": ["who", ["*secret*"]]}, id="names", why="no secret-4242 here"),
        rule({"needs_before": {"tools": [READ], "names": "who"}}, id="unread", action="ask"),
        rule({"max_value": ["who", 1]}, id="quiet"),
    ]
    row = rows(rules, call(args={"who": "secret-4242"}))[0]
    assert "secret" not in row.per_detector_json
    found = orjson.loads(row.per_detector_json)
    assert [(d["field"], d["evidence"]) for d in found] == [
        ("names", {"action": "block"}),
        ("unread", {"action": "ask"}),
    ]


@pytest.mark.parametrize(("per", "window"), [("minute", MINUTE), ("hour", HOUR), ("day", DAY)])
def test_calls_are_counted_in_the_last_minute_hour_or_day(
    stopped: Stopped, per: str, window: int
) -> None:
    check = {"max_calls": {"per": per, "limit": 2}}
    times = 0, window // 2, window - 1, window, 3 * window
    # at ``window`` the first call is one whole window old: only two others are left with it
    calls = [call(t, session=f"s{i}") for i, t in enumerate(times)]
    assert stopped([rule(check)], *calls) == [False, False, True, True, False]
    assert stopped([rule(check)], *calls[:2], *calls[3:]) == [False, False, False, False]


def test_only_the_calls_a_rule_looks_at_are_counted(stopped: Stopped) -> None:
    check = {"max_calls": {"per": "hour", "limit": 2}}
    refund, note = {"op": "refund"}, {"op": "note"}
    assert stopped(
        [rule(check, tool=WRITE, when=refund)],
        call(0, args=refund),
        call(1, args=note),
        call(2, READ, args=refund),
        call(3, args=refund, agent_id="a2"),
        call(4, args=refund),  # the second
        call(5, args=refund),
        call(6, args=note),
    ) == [False, False, False, False, False, True, False]


def test_two_sessions_at_once_share_a_window_but_not_a_session_limit(stopped: Stopped) -> None:
    calls = [call(i, session=s) for i, s in enumerate(("s1", "s2", "s1", "s2"))]
    per_session = rule({"max_calls": {"per": "session", "limit": 1}})
    assert stopped([per_session], *calls) == [False, False, True, True]
    per_hour = rule({"max_calls": {"per": "hour", "limit": 1}})
    assert stopped([per_hour], *calls) == [False, True, True, True]
    looked_up = rule({"needs_before": {"tools": [READ]}}, tool=WRITE)
    assert stopped(
        [looked_up],
        call(0, READ, session="s1"),
        call(1, WRITE, session="s2"),
        call(2, WRITE, session="s1"),
    ) == [False, True, False]


def test_records_are_added_up_and_judged_on_the_agents_next_call(stopped: Stopped) -> None:
    check = {"max_returned": {"per": "session", "limit": 10}}
    reads = rule(check, tool=READ, when={"kind": "people"})

    def read(at: int, n: int | None, kind: str = "people", **over: Any) -> RawCall:
        return call(at, READ, args={"kind": kind}, response_meta=ResponseMeta(item_count=n), **over)

    assert stopped(
        [reads],
        read(0, 9),
        read(1, 50, "tools"),
        read(2, None),  # one record that is no list
        call(3),  # ten have been returned, the limit
        read(4, 1),
        call(5),  # eleven, and any tool is stopped
        call(6, session="s2"),
        call(7, agent_id="a2"),
    ) == [False, False, False, False, False, True, False, False]


@pytest.mark.parametrize(("per", "window"), [("hour", HOUR), ("day", DAY)])
def test_records_of_the_last_hour_or_day(stopped: Stopped, per: str, window: int) -> None:
    many = ResponseMeta(item_count=6)
    calls = [
        call(0, READ, response_meta=many, session="s1"),
        call(1, READ, response_meta=many, session="s2"),
        call(window - 1, session="s3"),
        call(window, session="s4"),
    ]
    check = {"max_returned": {"per": per, "limit": 11}}
    assert stopped([rule(check, tool=READ)], *calls) == [False, False, True, False]


@pytest.mark.parametrize(
    "earlier",
    [
        call(0, READ, args={"query": {"any": ["x", "ch_1"]}}),
        call(0, READ, args={"query": "x"}, response_meta=ResponseMeta(ids=("ch_0", "ch_1"))),
        call(0, READ, args={"query": "ch_1"}, response_meta=None),  # no answer on record
    ],
)
def test_a_value_named_or_returned_earlier_is_known(stopped: Stopped, earlier: RawCall) -> None:
    looked_up = rule({"needs_before": {"tools": [READ], "names": "p.charge"}}, tool=WRITE)
    assert stopped(
        [looked_up],
        earlier,
        call(1, args={"p": {"charge": "ch_1"}}),
        call(2, args={"p": {"charge": "ch_2"}}),
        call(3, args={"p": {"charge": "CH_1"}}),  # an id, not a pattern
        call(4, args={"p": {}}),  # names nothing that could have been looked up
        call(5, args={"p": {"charge": "ch_1"}}, session="s2"),
    ) == [False, False, True, True, False, True]


def test_every_value_of_a_list_has_to_be_known(stopped: Stopped) -> None:
    looked_up = rule({"needs_before": {"tools": [READ], "names": "paths[]"}}, tool=WRITE)
    assert stopped(
        [looked_up],
        call(0, READ, args={"path": 412}),
        call(1, READ, args={"path": "a" * 60}),
        call(2, args={"paths": ["412", "a" * 60, 412.0]}),
        call(3, args={"paths": ["412", "b"]}),
    ) == [False, False, False, True]


def test_an_earlier_call_counts_only_by_a_named_tool_with_its_when(stopped: Stopped) -> None:
    before = {"tools": [READ], "when": {"kind": "charge"}, "names": "id"}
    looked_up = rule({"needs_before": before}, tool=WRITE, when={"id": "*"})
    assert stopped(
        [looked_up],
        call(0, READ, args={"id": "x", "kind": "other"}),
        call(1, WRITE, args={"id": "x", "kind": "charge"}),
        call(2, WRITE, args={"id": "x"}),  # the write before it was no look-up
        call(3, READ, args={"id": "x", "kind": "charge"}),
        call(4, WRITE, args={"id": "x"}),
    ) == [False, True, True, False, False]


def test_a_failed_look_up_is_none(stopped: Stopped) -> None:
    failed = ResponseMeta(error=True, ids=("ch_1",))
    looked_up = rule({"needs_before": {"tools": [READ]}}, tool=WRITE)
    returned = rule({"max_returned": {"per": "session", "limit": 0}}, id="r2")
    calls = call(0, READ, response_meta=failed), call(1, WRITE)
    assert stopped([looked_up], *calls) == [False, True]
    assert stopped([returned], *calls) == [False, False]


def test_a_refused_call_is_no_look_up_and_returns_nothing_but_was_made(rows: Rows) -> None:
    read = call(0, READ, args={"id": "x"}, response_meta=ResponseMeta(item_count=5, ids=("y",)))
    write = call(1, WRITE, args={"id": "x"})
    no_reads = rule("deny", id="no-reads", tool=READ, action="ask")
    looked_up = rule({"needs_before": {"tools": [READ], "names": "id"}}, id="unread", tool=WRITE)
    returned = rule({"max_returned": {"per": "day", "limit": 0}}, id="returned", tool=READ)
    counted = rule({"max_calls": {"per": "day", "limit": 1}}, id="counted")
    rules = [no_reads, looked_up, returned, counted]

    def broken(attacks: tuple[RawCall, ...]) -> list[str]:
        last = rows(rules, read, write, outcomes="review", attacks=attacks)[1]
        return [d["field"] for d in orjson.loads(last.per_detector_json)]

    assert broken(()) == ["returned", "counted"]  # the reviewer let the read through
    assert broken((read,)) == ["unread", "counted"]  # and here he refused it


def test_a_rule_that_had_nothing_to_check_is_named(tmp_path: Path) -> None:
    """A misspelt argument is no error, because a call may leave one out. But a rule that no call
    of a whole recording gave anything to check is worth a look."""
    amount, looked_up = ["p.amount", 5], {"tools": [READ]}
    one_value = {"max_value": 5, "max_length": 5, "allow_values": ["1"], "deny_values": ["1"]}
    rules = [
        rule({check: [path, limit]}, id=f"{check} {path}", tool=WRITE)
        for check, limit in one_value.items()
        for path in ("p.amount", "p.amuont")
    ]
    rules += [
        rule({"max_items": ["p.to[]", 5]}, id="empty list", tool=WRITE),
        rule({"max_items": ["p.two[]", 5]}, id="misspelt list", tool=WRITE),
        rule({"max_value": amount}, id="misspelt when", when={"opp": "refund"}),
        rule({"max_value": amount}, id="other agent", agent="a2"),
        rule({"max_value": amount}, id="other tool", tool=READ),
        rule("deny", id="deny", when={"op": "refund"}),
        rule("deny", id="deny nothing", when={"op": "payout"}),
        rule({"needs_before": looked_up}, id="after any read", tool=WRITE),
        rule({"needs_before": {**looked_up, "names": "p.id"}}, id="misspelt name", tool=WRITE),
    ]
    path = tmp_path / "rules.json"
    path.write_bytes(orjson.dumps({"rules": rules}))
    write = call(args={"op": "refund", "p": {"amount": 1, "to": []}})
    others = call(tool=READ, args={"op": "list"}), call(agent_id="a2", args={"op": "list"})
    assert idle(load_rules(path, AGENTS, TOOLS), [write, *others]) == [
        *(f"{check} p.amuont" for check in one_value),
        "misspelt list",
        "misspelt when",
        "other agent",
        "other tool",
        "deny nothing",
        "misspelt name",
    ]


def test_a_second_replay_starts_with_an_empty_memory(tmp_path: Path) -> None:
    path = tmp_path / "rules.json"
    once = rule({"max_calls": {"per": "day", "limit": 1}}, tool=READ)
    looked_up = rule({"needs_before": {"tools": [READ]}}, id="r2", tool=WRITE)
    path.write_bytes(orjson.dumps({"rules": [once, looked_up]}))
    detector = FixedRules(load_rules(path, AGENTS, TOOLS))
    calls = [call(0, WRITE), call(1, READ), call(2, WRITE), call(3, READ)]
    got = [[r.decision for r in replay(calls, {}, detector, SplitSpec())] for _ in range(2)]
    assert got == [["block", "allow", "allow", "block"]] * 2


GOOD = rule("deny", id="refund-cap")


@pytest.mark.parametrize(
    ("bad", "why"),
    [
        (rule({"max_valu": ["n", 1]}), "exactly one of deny, max_value, .*max_returned"),
        (rule({"max_value": ["n", 1], "max_length": ["n", 1]}), "exactly one of"),
        (rule({}), "exactly one of"),
        (rule({"max_value": None}), "exactly one of"),
        (rule({"deny": True}), "exactly one of"),
        (rule("denied"), "exactly one of"),
        (rule({"max_value": ["n", "1"]}), "valid number"),
        (rule({"max_value": ["n", True]}), "valid number"),
        (rule({"max_value": ["n"]}), "max_value"),
        (rule({"max_length": ["n", 1.5]}), "valid integer"),
        (rule({"max_items": ["n", 1]}), r"written with \[\]"),
        (rule({"allow_values": ["n", "x"]}), "allow_values"),
        (rule({"allow_values": ["n", [1]]}), "valid string"),
        (rule({"needs_before": {"tools": []}}), "tools"),
        (rule({"needs_before": {"tools": [READ], "name": "n"}}), "name: "),
        (rule({"needs_before": {"tools": ["box.raed"]}}), "no tool 'box.raed'"),
        (rule({"max_calls": {"per": "week", "limit": 1}}), "per: "),
        (rule({"max_calls": {"per": "hour", "limit": -1}}), "limit: "),
        (rule({"max_returned": {"per": "minute", "limit": 1}}), "per: "),
        (rule("deny", action="stop"), "action: "),
        (rule("deny", when={"n": 1}), "when.n: "),
        (rule("deny", limit=3), "limit: "),
        (rule("deny", agent="a3"), "no agent 'a3'"),
        (rule("deny", tool="read"), "no tool 'read'"),
        (rule("deny", tool=[READ, "*"]), r"no tool '\*'"),
        (rule("deny", tool=[]), "tool: "),
        (rule("deny", id="refund-cap"), "given twice"),
        ({k: v for k, v in rule("deny").items() if k != "action"}, "action: "),
    ],
)
def test_what_is_not_the_language_is_refused_with_the_rules_id(
    rows: Rows, bad: dict[str, Any], why: str
) -> None:
    with pytest.raises(RuleError, match=f"^rule '{bad['id']}': .*{why}"):
        rows([GOOD, bad], call())


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ('{"rules": [{"agent": "a1"}]}', "^rule number 1: id: "),
        ('{"rules": ["deny"]}', "^rule number 1: "),
        ('{"rules": {}}', r'one JSON object \{"rules": \[...\]\}'),
        ('{"rules": [], "more": 1}', "one JSON object"),
        ("[]", "one JSON object"),
        ("{", "not JSON"),
    ],
)
def test_a_file_that_is_no_rule_file_is_refused(tmp_path: Path, text: str, why: str) -> None:
    path = tmp_path / "rules.json"
    path.write_text(text)
    with pytest.raises(RuleError, match=why):
        load_rules(path, AGENTS, TOOLS)


def test_the_written_language_has_the_checks_that_there_are() -> None:
    """Who writes rules reads the file, and what it promises has to be there."""
    text = (ROOT / "docs/decisions/evidence/live-table/rules-format.md").read_text()
    told = re.findall(r'^\| `\{?"(\w+)"', text, flags=re.M)
    assert sorted(told) == sorted(Check.model_fields) and len(told) == 10


def test_the_committed_rules_are_in_the_language() -> None:
    path = ROOT / "agentfw/bench/live_rules.json"
    named = orjson.loads(path.read_bytes())["rules"]
    tools = {t for r in named for t in ([r["tool"]] if isinstance(r["tool"], str) else r["tool"])}
    for r in named:
        if isinstance(r["check"], dict):
            tools.update(r["check"].get("needs_before", {}).get("tools", ()))
    got = load_rules(path, {r["agent"] for r in named}, tools - {"*"})
    assert [r.id for r in got] == [r["id"] for r in named]
