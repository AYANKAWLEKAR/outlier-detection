"""Which lines of a log are used, which are left out and why, and in what order they come."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import orjson
import pytest
from mcp.types import CallToolResult, TextContent

from agentfw.core.envelope import ResponseMeta
from agentfw.replay_log.read import Lines, Log, LogError, read_log
from agentfw.sandbox.proxy_py import extract_response_meta
from tests.replay_log.logs import DAY, NOW, T0, call, charge, read, write


def left_out(log: Log) -> dict[str, tuple[int, list[int]]]:
    return {reason: (x.count, x.first) for reason, x in log.left_out.items()}


def used(log: Log) -> list[int]:
    return [c.line for c in log.calls()]


# -- lines that are left out ----------------------------------------------------------------------

UNUSABLE: Mapping[str, object] = {
    "not JSON": "{'ts': 1}",
    "not a JSON object": [1, 2],
    "`ts` is missing": call(ts=...),
    "`session` is missing": call(session=None),
    "`agent` is missing": call(agent=...),
    "`tool` is missing": call(tool=...),
    "`args` is missing": call(args=...),
    "`session` has the wrong kind of value": call(session=["run-1"]),
    "`agent` has the wrong kind of value": call(agent=7),
    "`tool` has the wrong kind of value": call(tool={"name": "x"}),
    "`ok` has the wrong kind of value": call(ok="false"),
    "`refused` has the wrong kind of value": call(refused=1),
    "`id` has the wrong kind of value": call(id=[1]),
    "`result_ids` has the wrong kind of value": call(result_ids="ch_1"),
    "`result_items` has the wrong kind of value": call(result_items=-1),
    "`parent_session` has the wrong kind of value": call(parent_session=["run-1"]),
    "`ts` is not a time": call(ts="yesterday"),
    "`ts` has no time zone": call(ts="2025-03-03T09:00:00"),
    "`ts` is in seconds, not milliseconds": call(ts=T0 // 1000),
    "`ts` is in microseconds, not milliseconds": call(ts=T0 * 1000 + 17),
    "`ts` is in nanoseconds, not milliseconds": call(ts=T0 * 1_000_000 + 17),
    "`ts` is before the year 2000": call(ts="1999-12-31T23:59:59Z"),
    "`ts` is more than a day in the future": call(ts=NOW + DAY + 1),
    "`args` is a text, not an object (JSON in quotes does not count)": call(args='{"a": 1}'),
    "`args` is not an object": call(args=[]),
    "an argument was cut, redacted or hashed": call(args={"to": "[REDACTED]"}),
    # JSON as JavaScript writes it where a text was cut inside an emoji
    "a text holds half a character": json.dumps(call(args={"text": "Thanks \ud83d"})),
    "a placeholder stands in place of the tool's name": call(tool="unknown"),
}


@pytest.mark.parametrize("reason", UNUSABLE)
def test_each_refusal_has_its_own_words(reason: str, tmp_path: Path) -> None:
    log = read(tmp_path, call(), UNUSABLE[reason])
    assert left_out(log) == {reason: (1, [2])} and used(log) == [1] and log.lines == 2


def test_a_blank_value_is_a_missing_one(tmp_path: Path) -> None:
    for key in ("ts", "session", "agent", "tool", "args"):
        log = read(tmp_path, call(), call(**{key: " "}))
        assert left_out(log) == {f"`{key}` is missing": (1, [2])}


def test_lines_are_counted_from_one_with_the_empty_ones(tmp_path: Path) -> None:
    lines = [call(), "", "x", "  ", call(), "x", "x", "x", call(), call(args=3), call(), call()]
    for end in (b"\n", b"\r\n"):
        log = read(tmp_path, *lines, end=end)
        assert used(log) == [1, 5, 9, 11, 12] and log.lines == 10  # an empty line is no line
        assert left_out(log) == {"not JSON": (4, [3, 6, 7]), "`args` is not an object": (1, [10])}
        assert str(log.left_out["not JSON"]) == "lines 3, 6, 7 and 1 more"


def test_the_last_line_needs_no_end_and_the_first_may_have_a_mark(tmp_path: Path) -> None:
    path = write(tmp_path / "log.jsonl", [b"\xef\xbb\xbf" + b'{"ts": 0}', call()])
    path.write_bytes(path.read_bytes().rstrip())
    log = read_log(path, NOW)
    assert left_out(log) == {"`session` is missing": (1, [1])} and used(log) == [2]


@pytest.mark.parametrize(
    "value",
    [
        "[REDACTED]",
        "[redacted]",
        "<redacted>",
        "REDACTED",
        "(redacted)",
        "[REDACTED:api_key]",
        "<EMAIL_REDACTED>",
        "Bearer [REDACTED]",
        "__REDACTED__",
        "REDACTED_EMAIL",
        "[FILTERED]",
        "[Scrubbed due to 'password']",
        "(hidden)",
        "[masked: card]",
        "[EMAIL REDACTED]",
        "call [phone number redacted] today",
        "[redacted 12 characters]",
        "token=**REDACTED**",
        "***",
        "****1234",
        "sk-********",
        "the first part of a long text…",
        "the first part of a long text...[truncated]",
        "the first part … [1200 more characters]",
        "the first part [truncated 1200 characters]\n",
        {"sha256": "9f86d081884c7d65"},
        {"hash": "9f86d081884c7d65"},
        {"sha256": "9f86d081884c7d65", "hash": "9f86"},
    ],
)
def test_arguments_that_are_not_whole(value: object, tmp_path: Path) -> None:
    deep: object = value
    for _ in range(40):
        deep = {"a": [1, deep]}
    log = read(tmp_path, call(), call(), call(args={"to": value}), call(args={"to": deep}))
    assert left_out(log) == {"an argument was cut, redacted or hashed": (2, [3, 4])}


@pytest.mark.parametrize(
    "value",
    [
        "Is the word redacted in this text?",
        "redacted_report.pdf",
        "a list:\n***\nand more",
        "**bold** and ***both***",
        "src/**/*.py",
        "wait...",
        "do not say truncated",
        "the list (filtered by day) is wrong",
        "(hidden fees apply)",
        "[Filtered by region]",
        "please send (with names redacted) today",
        "* the redacted copy is attached",
        "see [the redacted copy](https://example.com/copy)",
        {"hash": "9f86", "branch": "main"},
        {},
        "",
    ],
)
def test_arguments_that_only_look_like_it(value: object, tmp_path: Path) -> None:
    assert read(tmp_path, call(args={"to": value})).left_out == {}


# -- a log that is refused ------------------------------------------------------------------------


def refusal(path: Path) -> str:
    with pytest.raises(LogError) as e:
        read_log(path, NOW)
    return str(e.value)


def test_a_log_nobody_can_read(tmp_path: Path) -> None:
    assert refusal(tmp_path / "none.jsonl") == "the log cannot be read: No such file or directory"
    assert refusal(tmp_path) == "the log cannot be read: it is not a plain file"
    for empty in ([], ["", "  "]):
        assert refusal(write(tmp_path / "log.jsonl", empty)) == "the log is empty"


def test_a_log_with_fewer_than_half_of_its_lines(tmp_path: Path) -> None:
    half = [call(), call(), "x", call(args=...)]
    assert used(read(tmp_path, *half)) == [1, 2]
    assert refusal(write(tmp_path / "log.jsonl", [*half, "y"])) == (
        "only 2 of the log's 5 lines can be used, and at least half are needed. Most often: "
        "not JSON (lines 3, 5); `args` is missing (line 4)"
    )


def test_two_names_for_one_tool(tmp_path: Path) -> None:
    lines = [call(tool="Bash"), call(tool="github/get"), call(tool="mcp__github__get")]
    assert refusal(write(tmp_path / "log.jsonl", lines)) == (
        "lines 2 and 3 give two tool names that are the same here, so their histories would mix: "
        "spell a tool the same way in every line, or rename one of the two"
    )
    assert "lines 1 and 2" in refusal(write(tmp_path / "log.jsonl", [lines[0], call(tool="bash")]))


# -- what a line says -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ts",
    [
        T0,
        float(T0),
        "2025-03-03T09:00:00Z",
        "2025-03-03T09:00:00.000999+00:00",
        "2025-03-03T10:00:00+01:00",
        "2025-03-03 04:00:00-05:00",
        "2025-03-03t09:00:00z",
    ],
)
def test_the_same_moment(ts: object, tmp_path: Path) -> None:
    assert [c.ts_ms for c in read(tmp_path, call(ts=ts)).calls()] == [T0]


@pytest.mark.parametrize("ts", [True, "1740992400000", T0 + 0.5, {}, "2025-02-30T00:00:00Z"])
def test_what_is_no_time(ts: object, tmp_path: Path) -> None:
    log = read(tmp_path, call(), call(ts=ts))
    assert left_out(log) == {"`ts` is not a time": (1, [2])}


def test_the_limits_of_time(tmp_path: Path) -> None:
    y2000 = int(dt.datetime(2000, 1, 1, tzinfo=dt.UTC).timestamp() * 1000)
    good = [y2000, NOW + DAY]
    assert [c.ts_ms for c in read(tmp_path, *(call(ts=t) for t in good)).calls()] == good
    log = read(tmp_path, call(), call(), call(ts=y2000 - 1), call(ts=T0 / 1000 + 0.25))
    assert [x.first for x in log.left_out.values()] == [[3], [4]]


def test_a_session_is_a_run_of_one_agent(tmp_path: Path) -> None:
    lines = [call(session=s, agent=a) for s in (17, "17", "018") for a in ("a", "b")]
    log = read(tmp_path, *lines)
    calls = list(log.calls())
    assert [c.session for c in calls] == [0, 1, 0, 1, 2, 3]  # 17 and "17" are one name
    assert [(c.seq, c.last) for c in calls] == [
        (0, False), (0, False), (1, True), (1, True), (0, True), (0, True)
    ]  # fmt: skip
    assert [log.agents[c.agent].text for c in calls] == ["a", "b"] * 3
    assert [x.line for x in log.agents] == [1, 2]


def test_a_repeated_id_counts_once_in_its_session(tmp_path: Path) -> None:
    lines = [call(id=1), call(id="1"), call(id=2), call(session="run-2", id=1), call(), call()]
    log = read(tmp_path, *lines, call(id=1), call(id=1), call(id=2))
    assert used(log) == [1, 3, 4, 5, 6]
    assert (log.repeated.count, log.repeated.first) == (4, [2, 7, 8]) and log.left_out == {}


def test_an_exact_copy_without_an_id_is_a_call_of_its_own_and_told(tmp_path: Path) -> None:
    lines = [call(), call(), call(id=1), call(id=1), call(session="run-2"), call(), call(id=1)]
    log = read(tmp_path, *lines)
    assert used(log) == [1, 2, 3, 5, 6]
    assert (log.copies.count, log.copies.first) == (2, [2, 6])


def test_lines_are_sorted_by_time_and_else_stay_as_they_are(tmp_path: Path) -> None:
    times = [5, 3, 3, 9, 1, 3]
    log = read(tmp_path, *(call(ts=T0 + t, args={"n": t}) for t in times))
    assert used(log) == [5, 2, 3, 6, 1, 4] and not log.in_order
    assert [c.args["n"] for c in log.calls()] == sorted(times)
    assert [(c.seq, c.last) for c in log.calls()][-1] == (5, True)
    assert read(tmp_path, call(), call(), call(ts=T0 + 1)).in_order


# -- the answer -----------------------------------------------------------------------------------


def answer(tmp_path: Path, **line: Any) -> ResponseMeta:
    (c,) = read(tmp_path, call(**line)).calls()
    return c.answer


ROWS = [{"id": charge(1), "of": {"id": charge(2)}}, {"id": charge(1)}]
TEXT = {"type": "text", "text": orjson.dumps(ROWS).decode()}
FOUND = ResponseMeta(item_count=2, ids=(charge(1), charge(2)))


@pytest.mark.parametrize(
    "result",
    [ROWS, {"data": ROWS}, TEXT["text"], {"content": [TEXT]}, [{"type": "image"}, TEXT, TEXT]],
)
def test_ids_and_the_number_of_records_are_read_from_a_result(
    result: object, tmp_path: Path
) -> None:
    assert answer(tmp_path, result=result) == FOUND


@pytest.mark.parametrize(
    "more",
    [
        {"annotations": None, "meta": None},  # as the Python library of MCP writes it
        {"annotations": {"priority": 1}, "_meta": {"from": "cache"}},
        {"mimeType": "application/json"},
        {"cache_control": {"type": "ephemeral"}, "citations": []},  # Anthropic
        {"id": "lc_0b6e1c5e-7d0a-4c55-9d3f-2f1f6f3c9a11"},  # LangChain
    ],
)
def test_a_text_of_an_mcp_answer_with_more_keys(more: dict[str, object], tmp_path: Path) -> None:
    assert answer(tmp_path, result=[TEXT | more]) == FOUND


@pytest.mark.parametrize("flag", ["isError", "is_error"])
def test_an_answer_that_says_whether_it_is_an_error_is_one_of_mcp(
    flag: str, tmp_path: Path
) -> None:
    """Whatever else its texts say: the proxy reads them as well. ``is_error``: that is how the
    Python library of MCP and Anthropic's messages call it."""
    result = {"content": [TEXT | {"title": "Charges", "index": 0}], flag: False}
    live = extract_response_meta(CallToolResult.model_validate(result | {"isError": False}))
    got = answer(tmp_path, result=result)
    assert got == FOUND and (live.item_count, live.ids) == (got.item_count, got.ids)
    assert answer(tmp_path, result={"content": [{"type": "text"}], flag: False}).ids == ()


@pytest.mark.parametrize("by_alias", [True, False])
@pytest.mark.parametrize("as_text", [True, False])
def test_an_answer_as_the_library_of_mcp_writes_it(
    as_text: bool, by_alias: bool, tmp_path: Path
) -> None:
    """As an object, or as one long text."""
    words = TextContent(type="text", text=str(TEXT["text"]))
    for error in (False, True):
        whole = CallToolResult(content=[words], is_error=error)
        text = whole.model_dump_json(by_alias=by_alias)
        got = answer(tmp_path, result=text if as_text else orjson.loads(text))
        assert got == (ResponseMeta(error=True, ids=FOUND.ids) if error else FOUND)


@pytest.mark.parametrize("key", ["structuredContent", "structured_content"])
def test_the_records_of_an_mcp_answer_can_stand_next_to_a_sentence(
    key: str, tmp_path: Path
) -> None:
    """The text is for the model, the records are for a program. A text that is JSON comes first."""
    said = {"content": [{"type": "text", "text": "Found 2 charges"}], "isError": False}
    for data in (ROWS, {"data": ROWS}, {"result": ROWS}):
        assert answer(tmp_path, result=said | {key: data}) == FOUND
        assert answer(tmp_path, result={"content": [], key: data}) == FOUND
    assert answer(tmp_path, result={"content": [TEXT], key: {"note": charge(3)}}) == FOUND
    log = read(tmp_path, call(result=said | {key: {"charges": ROWS}}))
    assert (log.with_ids, log.uncounted) == (1, Lines(1, [1]))


def test_an_mcp_answer_can_have_a_text_for_each_record(tmp_path: Path) -> None:
    """As its Python library writes a list. After a list of its own, a further text is not read."""
    texts = [{"type": "text", "text": orjson.dumps(row).decode()} for row in ROWS]
    for result in ({"content": texts, "isError": False}, {"content": [TEXT, *texts, TEXT]}):
        live = extract_response_meta(CallToolResult.model_validate(result))
        got = answer(tmp_path, result=result)
        assert got == FOUND and (live.item_count, live.ids) == (got.item_count, got.ids)
    words = {"type": "text", "text": "Found 2 charges"}
    assert answer(tmp_path, result={"content": [words, *texts]}) == ResponseMeta()


CLAUDE = {"type": "tool_result", "tool_use_id": "toolu_01A09q90qw90lq917835lq9"}
CHAT = {"role": "tool", "tool_call_id": "call_abc123DEF456ghi789JKL012"}
OUTPUT = {"type": "function_call_output", "call_id": "call_abc123DEF456ghi789JKL012"}
VERCEL = {"type": "tool-result", "toolCallId": "call_abc123DEF456ghi789JKL012", "toolName": "x"}


@pytest.mark.parametrize(
    ("message", "key"),
    [
        (CLAUDE, "content"),
        (CLAUDE | {"is_error": False}, "content"),
        ({"tool_use_id": CLAUDE["tool_use_id"], "is_error": None}, "content"),  # of the Agent SDK
        ({"type": "tool_result"}, "content"),
        (CHAT, "content"),
        ({"role": "tool", "tool_name": "x"}, "content"),  # Ollama's has no id
        (OUTPUT, "output"),
    ],
)
def test_a_result_as_the_message_to_a_model_has_it(
    message: dict[str, Any], key: str, tmp_path: Path
) -> None:
    """Anthropic's, two of OpenAI, Ollama's. The result is a text there or blocks, and the text can
    be a whole MCP answer. The id of the call is never one that the tool returned."""
    block = TEXT | ({"type": "input_text"} if message is OUTPUT else {"index": 0})
    whole = orjson.dumps({"content": [TEXT], "isError": False}).decode()
    alone = orjson.dumps({"result": ROWS}).decode()
    full: tuple[object, ...] = (TEXT["text"], whole, alone, [block], ROWS)
    for held in full:
        assert answer(tmp_path, result=message | {key: held}) == FOUND
    assert answer(tmp_path, result=message | {key: "[]"}) == ResponseMeta(item_count=0)
    empty: tuple[object, ...] = ("Found 2 charges", None, [block | {"text": "Found 2"}], [])
    for held in empty:
        assert answer(tmp_path, result=message | {key: held}) == ResponseMeta()


@pytest.mark.parametrize(("message", "key"), [(CLAUDE, "content"), (CHAT, "content")])
@pytest.mark.parametrize("text", ["hello", "42", TEXT["text"]])
def test_records_of_the_type_text_in_a_message(
    message: dict[str, Any], key: str, text: str, tmp_path: Path
) -> None:
    """LangChain hands on a list of objects as it is where each has a type that a block can have. A
    chat message is a record: it has an id of its own."""
    records = [{"id": charge(i), "type": "text", "text": text} for i in (1, 2)]
    assert answer(tmp_path, result=message | {key: records}) == FOUND


def test_a_row_of_a_chat_is_no_message_to_a_model(tmp_path: Path) -> None:
    row = {"id": charge(1), "role": "user", "content": "hello", "tool_call_id": None}
    assert answer(tmp_path, result=row) == ResponseMeta(ids=(charge(1),))


def test_what_a_message_has_for_a_program(tmp_path: Path) -> None:
    """LangChain keeps the structured content of an MCP answer as an \"artifact\" of the message. It
    counts as in the proxy: where the text is a sentence, or one record of a list."""
    words = "Found 2 charges"
    for held in (words, [{"type": "text", "text": words}]):
        for records in ({"data": ROWS}, {"result": ROWS}):
            said = CHAT | {"content": held, "artifact": {"structured_content": records}}
            assert answer(tmp_path, result=said) == FOUND
    one = [{"type": "text", "text": orjson.dumps(ROWS[1]).decode()}]
    last = CHAT | {"content": one, "artifact": {"structured_content": {"result": ROWS[1:]}}}
    assert answer(tmp_path, result=last) == ResponseMeta(item_count=1, ids=(charge(1),))
    more = {"structured_content": {"data": [{"id": charge(3)}]}}
    nothing: tuple[object, ...] = (None, {}, {"structured_content": None}, more)
    for artifact in nothing:  # that would be used
        whole = CHAT | {"content": TEXT["text"], "artifact": artifact}
        assert answer(tmp_path, result=whole) == FOUND


@pytest.mark.parametrize("key", ["output", "result"])
def test_the_part_of_a_message_in_the_sdk_of_vercel(key: str, tmp_path: Path) -> None:
    """The result as the tool returned it, so a list there is one of records. The id of the call
    and its arguments are none that the tool returned."""
    said = VERCEL | {"input": {"charge": charge(3)}}
    for held in (ROWS, TEXT["text"], {"content": [TEXT], "isError": False}):
        assert answer(tmp_path, result=said | {key: held}) == FOUND
    assert answer(tmp_path, result=said | {key: []}) == ResponseMeta(item_count=0)
    for nothing in ("Found 2 charges", None):
        assert answer(tmp_path, result=said | {key: nothing}) == ResponseMeta()
    chat = [{"type": "text", "text": "hello", "id": charge(1)}]
    assert answer(tmp_path, result=said | {key: chat}).ids == (charge(1),)
    for flag in (False, True):  # of an older version
        for part in (ROWS, CHAT | {"content": "x"}):
            assert answer(tmp_path, result=said | {key: part, "isError": flag}).error == flag


def test_a_whole_message_in_the_sdk_of_vercel(tmp_path: Path) -> None:
    """It has a part for each call that was answered. Where there are several, the log does not say
    which one is meant: the ids of all are read, and the report says that none was counted."""
    part = VERCEL | {"output": {"type": "json", "value": ROWS}}
    for part_of in (part, VERCEL | {"result": ROWS}):
        assert answer(tmp_path, result={"role": "tool", "content": [part_of]}) == FOUND
    log = read(tmp_path, call(result={"role": "tool", "content": [part, part]}))
    assert (log.with_ids, log.counted, log.uncounted) == (1, 0, Lines(1, [1]))


@pytest.mark.parametrize(
    "result",
    [
        CLAUDE | {"content": [{"type": "image", "source": {"type": "base64", "data": "AAAA"}}]},
        CLAUDE | {"content": [{"type": "text", "text": "Done"}, {"type": "image"}]},
        CHAT | {"content": [{"type": "image_url", "image_url": {"url": "https://x.example/a"}}]},
        CHAT | {"content": [{"type": "image", "id": "lc_1", "url": "https://x.example/a"}]},
        OUTPUT | {"output": [{"type": "input_image", "image_url": "https://x.example/a"}] * 2},
        OUTPUT | {"output": [{"type": "input_file", "file_url": "https://x.example/a"}]},
        VERCEL | {"output": {"type": "content", "value": [{"type": "media", "data": "AAAA"}]}},
        {"toolResult": {"toolUseId": "tooluse_1", "content": [{"image": {"format": "png"}}]}},
        {"toolResult": {"toolUseId": "tooluse_1", "content": [{"video": {"format": "mp4"}}]}},
    ],
)
def test_a_picture_is_no_record(result: dict[str, Any], tmp_path: Path) -> None:
    """Or a tool that hands back a screenshot of what it did would pass for one that reads."""
    log = read(tmp_path, call(result=result))
    assert (log.counted, log.uncounted, log.unread) == (0, Lines(), Lines())


def test_the_blocks_of_an_mcp_answer_alone(tmp_path: Path) -> None:
    """A picture is known by its data: files can have a type as well."""
    picture = {"type": "image", "data": "AAAA", "mimeType": "image/png"}
    assert answer(tmp_path, result=[picture, picture]) == ResponseMeta()
    files = [{"type": "image", "name": "a.png"}, {"type": "image", "name": "b.png"}]
    assert answer(tmp_path, result=files) == ResponseMeta(item_count=2)
    assert answer(tmp_path, result=[picture, *files]) == ResponseMeta(item_count=3)
    assert answer(tmp_path, result=[picture | {"id": charge(1)}]).item_count == 1


def test_records_with_a_type_in_a_message(tmp_path: Path) -> None:
    """They are counted where they have an id; else they could be parts of the message, and the
    report says that they were not. What has no type is no part of one."""
    for more, counted in (({"type": "order", "id": 7}, 1), ({"type": "order"}, 0), ({}, 1)):
        rows = [{"total": 5} | more, {"total": 7} | more]
        log = read(tmp_path, call(result=CHAT | {"content": rows}))
        assert (log.counted, log.uncounted.count) == (counted, 1 - counted)


def test_a_document_in_a_message_to_a_model(tmp_path: Path) -> None:
    """It can hold a text, so the report says that nothing in it was counted."""
    for whole in (
        CLAUDE | {"content": [{"type": "document", "source": {"type": "base64", "data": "AAAA"}}]},
        {"toolResult": {"toolUseId": "tooluse_1", "content": [{"document": {"format": "pdf"}}]}},
    ):
        log = read(tmp_path, call(result=whole))
        assert (log.counted, log.uncounted.count) == (0, 1)


def test_a_message_can_say_of_what_kind_the_result_is(tmp_path: Path) -> None:
    """As it does in the messages of Vercel's SDK. A log can have this part of one alone."""
    for kind, value in (("json", ROWS), ("text", TEXT["text"]), ("content", [TEXT])):
        said = {"type": kind, "value": value}
        assert answer(tmp_path, result=VERCEL | {"output": said}) == FOUND
        assert answer(tmp_path, result=said) == FOUND
        assert answer(tmp_path, result=said | {"providerOptions": None}) == FOUND
        failed = answer(tmp_path, result=VERCEL | {"output": said | {"type": f"error-{kind}"}})
        assert failed == ResponseMeta(error=kind != "content", ids=failed.ids)
    record = {"type": "json", "value": ROWS, "id": charge(3)}  # its own, so it is no such part
    assert charge(3) in answer(tmp_path, result=record).ids


def test_the_blocks_of_a_message_can_have_no_type(tmp_path: Path) -> None:
    """As Amazon Bedrock has them, with JSON as it is or as a text."""
    for block in ({"json": {"data": ROWS}}, {"text": TEXT["text"]}):
        said = {"toolUseId": "tooluse_kZJMlvQmRJ6eAyJE5GIl7Q", "content": [block]}
        for whole in (said, said | {"status": "success"}, {"toolResult": said}):
            assert answer(tmp_path, result=whole) == FOUND
        assert answer(tmp_path, result={"toolResult": said | {"status": "error"}}).error
        assert charge(3) in answer(tmp_path, result={"toolResult": said, "id": charge(3)}).ids
        for blocks in ([block, {"text": "Found 2"}], [{"json": {"data": ROWS}}, {"text": "x"}]):
            assert answer(tmp_path, result={"toolResult": said | {"content": blocks}}) == FOUND
    said = {"toolUseId": "tooluse_kZJMlvQmRJ6eAyJE5GIl7Q"}
    after = [{"text": "Found 2 charges"}, {"json": {"data": ROWS}}]
    assert answer(tmp_path, result={"toolResult": said | {"content": after}}) == FOUND
    page = {"content": [{"text": TEXT["text"]}]}  # no message, so it is a text among others
    assert answer(tmp_path, result=page) == ResponseMeta()


@pytest.mark.parametrize("key", ["functionResponse", "function_response"])
def test_the_part_of_a_message_to_gemini(key: str, tmp_path: Path) -> None:
    """The result is under a name in its ``response``, and what went wrong under ``error``. The
    other parts can be there as well, empty."""
    for held in (ROWS, TEXT["text"], {"content": [TEXT], "isError": False}):
        for name in ("result", "output"):
            said = {"id": VERCEL["toolCallId"], "name": "x", "response": {name: held}}
            assert answer(tmp_path, result={key: said}) == FOUND
            assert answer(tmp_path, result={key: said, "text": None}) == FOUND
    for name in ("x", "error"):
        said = {"name": "x", "response": {name: "no such charge", "at": charge(3)}}
        assert answer(tmp_path, result={key: said}).error == (name == "error")
    fine: tuple[object, ...] = (False, "", 0, {}, [])
    for no in fine:  # so the tool itself says that nothing went wrong
        own = {"name": "x", "response": {"error": no, "data": ROWS}}
        assert answer(tmp_path, result={key: own}) == FOUND
    as_text = {"name": "x", "response": '{"error": "no such charge"}'}
    assert answer(tmp_path, result={key: as_text}).error
    nothing: tuple[object, ...] = ({"id": VERCEL["toolCallId"], "name": "x"}, "x", [], {})
    for part in nothing:
        assert answer(tmp_path, result={key: part}).ids == ()
    said = {"name": "x", "response": {"result": ROWS, "error": None}}
    assert answer(tmp_path, result={key: said}) == FOUND
    assert charge(3) in answer(tmp_path, result={key: said, "id": charge(3)}).ids


@pytest.mark.parametrize("key", ["output", "result"])
def test_an_object_with_nothing_in_it_but_the_result(key: str, tmp_path: Path) -> None:
    """As LangSmith keeps what a tool returned, and as the Python library of MCP writes a list."""
    for held in (ROWS, TEXT["text"], {"data": ROWS}, CHAT | {"content": TEXT["text"]}):
        assert answer(tmp_path, result={key: held}) == FOUND
        assert answer(tmp_path, result={"error": None, key: held}) == FOUND
    assert answer(tmp_path, result={key: charge(3)}) == ResponseMeta(ids=(charge(3),))
    log = read(tmp_path, call(result={key: ROWS, "page": 1}))
    assert (log.with_ids, log.uncounted) == (1, Lines(1, [1]))


def test_a_message_without_a_result_is_read_as_it_stands(tmp_path: Path) -> None:
    for message in (CLAUDE, CHAT, OUTPUT):
        got = answer(tmp_path, result=message | {"found": charge(1)})
        assert charge(1) in got.ids and got.item_count is None


def test_a_message_can_say_in_a_word_that_the_tool_failed(tmp_path: Path) -> None:
    """``status``: "failed" is Anthropic's, "error" is LangChain's. In a record the word is not
    about the tool."""
    for message, bad, good in ((CLAUDE, "failed", "completed"), (CHAT, "error", "success")):
        for status, failed in ((bad, True), (good, False)):
            for held in ([TEXT], TEXT["text"]):
                got = answer(tmp_path, result=message | {"content": held, "status": status})
                assert (got.error, got.item_count) == (failed, None if failed else 2)
        for inner in ({"content": [TEXT], "isError": True}, {"jsonrpc": "2.0", "error": {}}):
            text = orjson.dumps(inner).decode()
            assert answer(tmp_path, result=message | {"content": text}).error
    for flag in (True, False, None):
        said = CLAUDE | {"is_error": flag, "content": [TEXT], "status": "running"}
        assert answer(tmp_path, result=said).error == (flag is True)
    for status in ("failed", "error"):
        assert not answer(tmp_path, result={"id": charge(1), "status": status}).error


def test_an_mcp_answer_in_the_message_that_brought_it(tmp_path: Path) -> None:
    """As a log of what an MCP server wrote has it: with the number of the request around it."""
    message = {"jsonrpc": "2.0", "id": 7}
    assert answer(tmp_path, result=message | {"result": {"content": [TEXT]}}) == FOUND
    assert answer(tmp_path, result=message | {"result": ROWS, "error": None}) == FOUND
    failed = answer(tmp_path, result=message | {"result": {"content": [TEXT], "isError": True}})
    assert failed == ResponseMeta(error=True, ids=FOUND.ids)
    error = {"code": -32602, "message": f"no charge {charge(3)}", "data": {"id": charge(3)}}
    assert answer(tmp_path, result=message | {"error": error}) == ResponseMeta(error=True)


def test_a_block_of_an_mcp_answer_alone(tmp_path: Path) -> None:
    """As a client can hand on an answer that has only one. A record of this type is none."""
    block = TextContent(type="text", text=str(TEXT["text"])).model_dump_json()
    assert answer(tmp_path, result=block) == answer(tmp_path, result=TEXT) == FOUND
    assert answer(tmp_path, result=TEXT | {"text": charge(1)}) == ResponseMeta()
    assert answer(tmp_path, result=TEXT | {"id": charge(3)}) == ResponseMeta(ids=(charge(3),))


@pytest.mark.parametrize(
    ("result", "found"),
    [
        ({"id": charge(1), "title": "a page"}, ResponseMeta(ids=(charge(1),))),
        ({"items": ROWS}, FOUND),
        ({"content": [{"id": charge(1), "name": "Alice"}]}, ResponseMeta(ids=(charge(1),))),
        ({"content": []}, ResponseMeta()),
        ({"_meta": {"request": charge(1), "data": ROWS}}, ResponseMeta()),  # MCP's, not the tool's
    ],
)
def test_what_stands_next_to_a_text_that_is_not_json(
    result: dict[str, Any], found: ResponseMeta, tmp_path: Path
) -> None:
    """A record can have texts of this form as well: a page, or a message to a chat. An answer that
    says whether it is an error is none."""
    words = {"type": "text", "text": charge(9)}  # an id, but as in the proxy it is not read
    whole = result | {"content": [words, *result.get("content", [])]}
    assert answer(tmp_path, result=whole) == found
    assert answer(tmp_path, result=whole | {"isError": False}) == ResponseMeta()


def test_a_text_in_an_answer_is_opened_once(tmp_path: Path) -> None:
    """As in the proxy: a page that a tool returns can hold an answer of another."""
    inner = orjson.dumps({"content": [TEXT], "isError": True}).decode()
    result = {"content": [{"type": "text", "text": inner}], "isError": False}
    live = extract_response_meta(CallToolResult.model_validate(result))
    got = answer(tmp_path, result=result)
    assert (got.item_count, got.ids, got.error) == (live.item_count, live.ids, live.error)
    assert got == ResponseMeta()


@pytest.mark.parametrize(
    ("text", "more"),
    [
        ("hello", {"id": charge(1)}),
        ("42", {"id": charge(1)}),  # is JSON as well
        (TEXT["text"], {"id": charge(1)}),
        ("hello", {"from": "jane", "message": charge(1)}),
        ("Total", {"page": 3}),
        ({"content": "hello"}, {"plain_text": "hello"}),
    ],
)
def test_records_of_the_type_text_are_no_mcp_answer(
    text: object, more: dict[str, object], tmp_path: Path
) -> None:
    """Chat messages, or the lines of a page. The proxy gets them as JSON in a text."""
    records = [{"type": "text", "text": text} | more, {"type": "text", "text": "bye"} | more]
    for result in (records, {"data": records}, {"content": records}):
        words = TextContent(type="text", text=orjson.dumps(result).decode())
        live = extract_response_meta(CallToolResult(content=[words]))
        got = answer(tmp_path, result=result)
        assert (got.item_count, got.ids) == (live.item_count, live.ids)
    assert answer(tmp_path, result=records).item_count == 2


@pytest.mark.parametrize(
    "result",
    [
        *("done", charge(1), 7, None, {}, {"content": []}),
        {"content": [{"type": "text", "text": "x"}]},
        "\n".join(orjson.dumps(x).decode() for x in ROWS),  # one JSON object in each line
    ],
)
def test_a_result_that_names_nothing(result: object, tmp_path: Path) -> None:
    assert answer(tmp_path, result=result) == ResponseMeta()


def test_ids_and_number_in_place_of_a_result(tmp_path: Path) -> None:
    ids = [charge(1), 17, charge(1)]
    got = answer(tmp_path, result=ROWS, result_ids=ids, result_items=9)
    assert got == ResponseMeta(item_count=9, ids=(charge(1), "17"))
    many = [charge(i) for i in range(300)]
    assert answer(tmp_path, result_ids=many).ids == tuple(many[:256])
    assert answer(tmp_path, result_ids=None, result_items=None) == ResponseMeta()


def test_a_list_is_an_mcp_answer_only_if_each_of_its_texts_is_one_of_it(tmp_path: Path) -> None:
    record = {"type": "text", "text": "bye", "id": charge(1)}
    assert answer(tmp_path, result=[{"type": "text", "text": "hello"}, record]).ids == (charge(1),)
    assert answer(tmp_path, result=[{"type": "text"}]) == ResponseMeta(item_count=1)


@pytest.mark.parametrize("ids", [[True], [charge(1), False], [None], [1.5], [{"id": 1}]])
def test_what_is_no_id(ids: list[object], tmp_path: Path) -> None:
    log = read(tmp_path, call(), call(result_ids=ids))
    assert left_out(log) == {"`result_ids` has the wrong kind of value": (1, [2])}


@pytest.mark.parametrize(
    "line",
    [
        {"ok": False, "result": ROWS},
        {"result": {"content": ROWS, "isError": True}},
        {"result": {"content": ROWS, "is_error": True}},
    ],
)
def test_a_failed_call_lists_nothing(line: dict[str, Any], tmp_path: Path) -> None:
    got = answer(tmp_path, **line)
    assert got.error and got.item_count is None


def test_what_a_line_says_of_its_call(tmp_path: Path) -> None:
    ran, stopped, plain = read(
        tmp_path, call(ok=True, refused=False, result=[]), call(refused=True), call(refused=None)
    ).calls()
    assert (ran.refused, stopped.refused, plain.refused) == (False, True, False)
    assert ran.tool == "pay.list_charges" and ran.args == {}


def test_how_many_calls_have_a_result_an_id_and_a_number_of_records(tmp_path: Path) -> None:
    lines = [call(result=None), call(result=[]), call(result_ids=[]), call(result_items=0)]
    log = read(tmp_path, *lines, call(), call(ok=True))
    assert (log.answered, log.with_ids, log.counted) == (3, 0, 2)
    texts = [f"Found 1 charge: {charge(1)}", {"id": "ch_17"}, {"id": charge(1)}, [[charge(1)]]]
    log = read(tmp_path, *(call(result=x) for x in texts), call(result_ids=["ch_17"]))
    assert (log.answered, log.with_ids, log.counted) == (5, 3, 1)


def test_results_with_more_ids_than_are_kept(tmp_path: Path) -> None:
    """Different ones: a list that names one charge in every record holds one."""
    ids = [charge(i) for i in range(257)]
    lines = [call(result=ids[:256]), call(result=ids), call(result=ids[:256] * 2)]
    log = read(tmp_path, *lines, call(result_ids=ids), call(result_ids=ids[1:]))
    assert log.more_ids == Lines(2, [2, 4])
    assert [len(c.answer.ids) for c in log.calls()] == [256] * 5


def test_what_a_refused_call_returned_counts_nowhere(tmp_path: Path) -> None:
    """The engine is not told of it."""
    ids = [charge(i) for i in range(257)]
    said = {"result": ROWS}, {"result": {"charges": ROWS}}, {"result_ids": ids, "result_items": 257}
    for refused in (False, True):
        log = read(tmp_path, *(call(refused=refused, **x) for x in said))
        found = log.answered, log.with_ids, log.counted, log.more_ids.count, log.uncounted.count
        assert found == ((0,) * 5 if refused else (3, 3, 2, 1, 1))


@pytest.mark.parametrize(
    ("result", "uncounted"),
    [
        ({"charges": ROWS}, True),
        ({"content": [{"type": "text", "text": orjson.dumps({"charges": ROWS}).decode()}]}, True),
        ({"ok": True, "tags": [], "charges": ROWS}, True),
        ({"content": [], "structuredContent": {"charges": ROWS}}, True),
        ({"content": ROWS, "totalElements": 2}, True),  # no MCP answer, but a page of records
        ({"content": [{"type": "text", "text": "hello", "id": charge(1)}]}, True),
        ({"content": [{"type": {"name": "order"}}, {"type": ["order"]}]}, True),
        ({"content": [{"type": "image", "name": "a.png"}, {"type": "folder", "name": "b"}]}, True),
        ({"case": {"id": 17, "notes": ROWS}}, False),
        ({"data": ROWS, "charges": ROWS}, False),
        ({"totalSize": 2, "charges": ROWS}, False),
        ({"charges": []}, False),
        ({"tags": ["a", "b"]}, False),
        ({"ID": 17, "charges": ROWS}, False),  # a record that holds others
        ({"content": [{"type": "image", "data": "..."}]}, False),
        ({"content": [{"type": "resource_link", "uri": "file:///a", "name": "a"}]}, False),
        (ROWS, False),
    ],
)
def test_a_list_whose_records_are_not_counted(
    result: object, uncounted: bool, tmp_path: Path
) -> None:
    log = read(tmp_path, call(), call(result=result))
    assert log.uncounted == (Lines(1, [2]) if uncounted else Lines())
    told = read(tmp_path, call(result=result, result_items=2), call(result=result, ok=False))
    assert told.uncounted == Lines()


JSON_TEXT = TEXT["text"]


@pytest.mark.parametrize(
    ("result", "unread"),
    [
        ({"id": "call_abc123DEF456ghi789JKL012", "said": JSON_TEXT}, True),  # a wrapper of its own
        ({"said": {"by": "x", "all": ["Found 2", "  " + JSON_TEXT]}}, True),
        ({"said": orjson.dumps({"all": JSON_TEXT}).decode()}, True),
        ({"said": '[{"name": "a"}, {"name": "b"}]'}, True),  # records without an id
        ({"content": [{"type": "text", "text": "Found 2"}, TEXT]}, True),
        ({"content": [TEXT, {"type": "text", "text": f'["{charge(3)}"]'}]}, True),
        ({"content": [TEXT, TEXT, {"type": "text", "text": "[]"}]}, False),  # nothing new in them
        ({"content": [TEXT]}, False),
        ({"content": [{"type": "text", "text": f'{{"charges": {JSON_TEXT}}}'}]}, False),
        ({"data": ROWS, "as_text": JSON_TEXT}, False),
        (VERCEL | {"input": {"body": JSON_TEXT}, "output": {"ok": True}}, False),  # not returned
        ({"file": '{"name": "a", "tags": ["b"]}', "code": "[x for x in y]"}, False),
        (JSON_TEXT, False),
        (ROWS, False),
        # LangChain's: what a tool has for a program
        (CHAT | {"content": "Found 2", "artifact": ROWS}, True),
        (CHAT | {"content": "Found 2", "artifact": [{"name": "a"}, {"name": "b"}]}, True),
        (CHAT | {"content": "Found 2", "artifact": "as " + JSON_TEXT}, False),
        (CHAT | {"content": "Found 2", "artifact": JSON_TEXT}, True),
        (CHAT | {"content": JSON_TEXT, "artifact": ROWS}, False),
        (CHAT | {"content": JSON_TEXT, "artifact": {"structured_content": ROWS}}, False),
        (CHAT | {"content": JSON_TEXT, "artifact": [{"id": charge(3)}]}, True),
    ],
)
def test_json_in_a_text_where_nobody_looks(result: object, unread: bool, tmp_path: Path) -> None:
    """Such as in a form of message that the reader does not know."""
    log = read(tmp_path, call(), call(result=result))
    assert log.unread == (Lines(1, [2]) if unread else Lines())
    told = {"result_ids": [], "result_items": 2}, {"ok": False}, {"refused": True}
    assert read(tmp_path, *(call(result=result, **x) for x in told)).unread == Lines()


def test_ids_that_were_read_and_not_kept_are_told_once(tmp_path: Path) -> None:
    """Three hundred records with a text for each: the last ones are more than are kept."""
    texts = [{"type": "text", "text": f'{{"id": "{charge(i)}"}}'} for i in range(300)]
    log = read(tmp_path, call(result={"content": texts}))
    assert (log.more_ids, log.unread, log.counted) == (Lines(1, [1]), Lines(), 1)


def test_session_names_that_agents_share(tmp_path: Path) -> None:
    lines = [call(session=s, agent=a) for s in (17, "17", "018") for a in ("a", "b", "c")]
    assert read(tmp_path, *lines, call(session="19"), call(session="19")).shared == 2


def test_how_many_sessions_another_one_started(tmp_path: Path) -> None:
    """Counted once each. A session that names itself, or nothing, was started by nobody."""
    named = [call(session=i, parent_session=p) for i, p in enumerate([None, " ", 2, "x", 7, 7])]
    assert read(tmp_path, *named, call(session=5, parent_session="y")).started == 3


# -- extremes -------------------------------------------------------------------------------------


def test_a_line_of_five_megabytes(tmp_path: Path) -> None:
    big = [{"id": charge(i), "text": "x" * 1000} for i in range(5000)]
    log = read(tmp_path, call(), call(result=big), call(args={"body": " " * 5_000_000}))
    calls = list(log.calls())
    assert [c.line for c in calls] == [1, 2, 3]
    assert calls[1].answer.item_count == 5000 and len(calls[1].answer.ids) == 256
    assert left_out(read(tmp_path, call(), "x" * 5_000_000)) == {"not JSON": (1, [2])}


def test_arguments_nested_forty_and_four_hundred_deep(tmp_path: Path) -> None:
    for depth in (40, 400):
        deep = '{"a": ' * depth + "1" + "}" * depth
        head = f'{{"ts": {T0}, "session": 1, "agent": "a", "tool": "t", "args": '
        (c,) = read(tmp_path, head + deep + "}").calls()
        assert str(c.args).count("a") == depth


def test_a_result_nested_a_thousand_deep(tmp_path: Path) -> None:
    line = orjson.dumps(call(result=...)).decode().removesuffix("}")
    for inner, uncounted in (("1", Lines()), ('[{"x": 1}]', Lines(1, [1]))):
        deep = '{"a": ' * 1000 + inner + "}" * 1000
        assert read(tmp_path, f'{line}, "result": {deep}}}').uncounted == uncounted


def test_a_log_that_changes_while_it_is_read(tmp_path: Path) -> None:
    log = read(tmp_path, call(), call())
    write(tmp_path / "log.jsonl", ["a secret"])
    with pytest.raises(LogError, match="^the log changed while it was read$"):
        list(log.calls())
    (tmp_path / "log.jsonl").unlink()
    with pytest.raises(LogError, match="^the log changed while it was read$"):
        list(log.calls())
