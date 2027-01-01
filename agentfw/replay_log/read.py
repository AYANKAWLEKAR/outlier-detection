"""The log of ``agentfw replay``: one JSON object per line, one line per tool call
(``agentfw replay --help`` lists the keys).

The file is read twice. ``read_log`` checks every line and keeps four numbers of each that can be
used: its time, its place in the file, its number and its session; and its id, or a hash of it, to
know it again. ``Log.calls`` reads those lines again in the order of their times, so the arguments
and the result of one call at a time are in memory, however long the log is.

A line is used as it stands or left out and counted; nothing that is missing is filled in. No text
made here, not that of an error either, quotes a line: a log can hold secrets.
"""

from __future__ import annotations

import datetime as dt
import re
from array import array
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, NamedTuple

import orjson

from agentfw.core.envelope import JsonValue, ResponseMeta
from agentfw.core.hints import ToolHint, ToolKind
from agentfw.core.response import MAX_IDS, document, id_values, item_count, parsed

__all__ = [
    "DAY_MS",
    "Lines",
    "Log",
    "LogCall",
    "LogError",
    "Named",
    "most",
    "read_log",
    "read_tools",
    "split_name",
    "tool_id",
]

DAY_MS: Final = 86_400_000
_EPOCH: Final = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
_Y2000_MS: Final = 946_684_800_000
_BOM: Final = b"\xef\xbb\xbf"  # some editors put it in front of a file
_NEEDED: Final = ("ts", "session", "agent", "tool", "args")
#: Times in another unit, and how many of it there are in a millisecond.
_UNITS: Final = (("seconds", 1e-3), ("microseconds", 1e3), ("nanoseconds", 1e6))

#: What loggers leave behind in place of a value. In a longer text only "redacted" is looked for,
#: and not between round brackets: those, and the other words, are found in ordinary sentences.
_MASKED: Final = re.compile(
    r"[\[<](\w+[ -]){0,3}\w*redacted(?![a-z])[^\[\]<>\n]{0,60}[\]>](?!\()|\*redacted\*|"
    r"^\W*redacted\W*$|(?-i:^[A-Z_]*REDACTED[A-Z_]*$)|"
    r"^[\[<({](filtered|masked|hidden|scrubbed)((:| due to )[^\[\]<>(){}\n]{0,60})?[\]>)}]$",
    re.I,
)
_CUT: Final = re.compile(
    r"(…(\s*[\[<(][^\[\]<>()\n]{0,40}[\]>)])?|\.\.\.truncated|"
    r"[\[<(][^\[\]<>()\n]{0,40}truncated[^\[\]<>()\n]{0,40}[\]>)])$",
    re.I,
)
_DIGESTS: Final = frozenset({"sha256", "hash"})
_PLACEHOLDERS: Final = frozenset({"mcp_tool", "tool", "unknown"})
_ALONE: Final = "_"  # stands for the server of a tool whose name has none
#: What says of an MCP answer whether the tool failed: in the protocol, and as its Python library
#: and Anthropic's messages write it. Only such an answer has it.
_FAILED: Final = ("isError", "is_error")
_RECORDS: Final = ("structuredContent", "structured_content")  # what it has for a program
_TEXTS: Final = ("text", "input_text")  # its blocks that hold a text; the second is OpenAI's
#: Its other blocks, and those that OpenAI, Vercel's SDK and Amazon Bedrock have for a picture or a
#: file in a message.
_NO_TEXT: Final = (
    *("image", "audio", "resource", "resource_link"),
    *("image_url", "input_image", "input_file"),
    *("media", "image-data", "image-url", "file-data", "file-url", "video"),
)
#: What names the call in a message to a model that has the result under ``content``: Anthropic's,
#: the older one of OpenAI and LangChain's, Amazon Bedrock's.
_CALL: Final = frozenset({"tool_use_id", "tool_call_id", "toolUseId"})
_VERCEL: Final = ("text", "json", "content", "error-text", "error-json")  # its kinds of result
_GOOGLE: Final = ("functionResponse", "function_response")
#: What can have a result under it and nothing beside it: in LangSmith, in the Python library of
#: MCP, in a message of Amazon Bedrock and in one of Google's.
_AROUND: Final = ("output", "result", "toolResult", *_GOOGLE)


class LogError(Exception):
    """There will be no report; the text says why in one plain sentence."""


class _Unusable(Exception):
    """A line is left out; the text says why."""


@dataclass(slots=True)
class Lines:
    """How many lines have something in common, and the numbers of the first three."""

    count: int = 0
    first: list[int] = field(default_factory=list)

    def add(self, line: int) -> None:
        self.count += 1
        if len(self.first) < 3:
            self.first.append(line)

    def __str__(self) -> str:
        more = self.count - len(self.first)
        text = ", ".join(map(str, self.first)) + (f" and {more:,} more" if more else "")
        return f"line{'s' * (self.count > 1)} {text}"


class Named(NamedTuple):
    """A name as the log spells it, and the first line that has it."""

    text: str
    line: int


class LogCall(NamedTuple):
    """One call. ``agent`` and ``session`` are numbers: the engine never sees the names, so none
    can turn up in what it says. ``answer`` is what is known of the result of a call that ran."""

    line: int
    ts_ms: int
    agent: int
    session: int
    seq: int
    last: bool  # of its session
    tool: str
    args: dict[str, JsonValue]
    refused: bool
    answer: ResponseMeta


class _Said(NamedTuple):
    """What one line says."""

    ts_ms: int
    session: str
    agent: str
    tool: str
    args: dict[str, JsonValue]
    id: str | None
    refused: bool
    more_ids: bool  # in the result than are kept
    uncounted: bool  # a list that ``item_count`` does not know
    unread: bool  # JSON in a text where ``_opened`` does not look
    answer: ResponseMeta
    answered: bool
    started: bool  # by another session


@dataclass(slots=True)
class Log:
    """The lines of a log that can be used, and what was found out about the others."""

    path: Path
    now_ms: int
    lines: int = 0  # the empty ones are not counted
    left_out: defaultdict[str, Lines] = field(default_factory=lambda: defaultdict(Lines))
    repeated: Lines = field(default_factory=Lines)
    copies: Lines = field(default_factory=Lines)  # of an earlier line, without an id: calls as well
    in_order: bool = True
    # The next seven are of the calls that ran: what a refused one returned is not used.
    answered: int = 0  # with a result, or with ids or a number in its place
    with_ids: int = 0  # whose result names an id
    failed_ids: int = 0  # so many of these failed: only the default profile takes an id from them
    counted: int = 0  # whose result has a number of records
    more_ids: Lines = field(default_factory=Lines)  # than ``MAX_IDS``, in the result
    uncounted: Lines = field(default_factory=Lines)  # a list in the result, its length not known
    unread: Lines = field(default_factory=Lines)  # JSON in a text of the result, not looked at
    started: int = 0  # sessions that another one started
    shared: int = 0  # session names that more than one agent uses: a session for each
    agents: list[Named] = field(default_factory=list)
    tools: dict[str, Named] = field(default_factory=dict)  # by ``tool_id``
    # Four numbers per call (time, place in the file, line, session) and two per session (agent,
    # calls), flat: a log can have millions of calls.
    _index: array[int] = field(default_factory=lambda: array("q"))
    _sessions: array[int] = field(default_factory=lambda: array("q"))

    def calls(self) -> Iterator[LogCall]:
        """The calls by time; lines with the same time in the order of the file."""
        index, sessions = self._index, self._sessions
        done = [0] * (len(sessions) // 2)
        try:
            with self.path.open("rb") as f:
                for i in sorted(range(0, len(index), 4), key=index.__getitem__):
                    ts, place, line, session = index[i : i + 4]
                    f.seek(place)
                    said = _read_line(f.readline(), self.now_ms)
                    tool = tool_id(said.tool)
                    if said.ts_ms != ts or tool not in self.tools:
                        raise _Unusable
                    agent, calls = sessions[2 * session : 2 * session + 2]
                    seq = done[session]
                    done[session] += 1
                    last = seq + 1 == calls
                    args, refused, answer = said.args, said.refused, said.answer
                    yield LogCall(line, ts, agent, session, seq, last, tool, args, refused, answer)
        except (OSError, _Unusable):
            raise LogError("the log changed while it was read") from None


def read_log(path: Path, now_ms: int) -> Log:
    """Check every line. ``now_ms``: the time of day, for calls that lie in the future."""
    log = Log(path, now_ms)
    agents: dict[str, int] = {}
    sessions: dict[tuple[int, str], int] = {}
    ids: set[tuple[int, str]] = set()
    without_id: set[int] = set()
    started: set[int] = set()
    place = latest = 0
    try:
        if path.exists() and not path.is_file():  # a pipe can be read only once
            raise LogError("the log cannot be read: it is not a plain file")
        with path.open("rb") as f:
            for number, line in enumerate(f, 1):
                start, place = place, place + len(line)
                if not line.strip():
                    continue
                log.lines += 1
                try:
                    said = _read_line(line, now_ms)
                except _Unusable as e:
                    log.left_out[str(e)].add(number)
                    continue
                agent = agents.setdefault(said.agent, len(agents))
                if agent == len(log.agents):
                    log.agents.append(Named(said.agent, number))
                session = sessions.setdefault((agent, said.session), len(sessions))
                if session == len(log._sessions) // 2:
                    log._sessions.extend((agent, 0))
                if said.id is None:
                    if (same := hash(line.strip())) in without_id:
                        log.copies.add(number)
                    without_id.add(same)
                elif (session, said.id) in ids:
                    log.repeated.add(number)
                    continue
                else:
                    ids.add((session, said.id))
                tool = log.tools.setdefault(tool_id(said.tool), Named(said.tool, number))
                if tool.text != said.tool:
                    raise LogError(
                        f"lines {tool.line} and {number} give two tool names that are the same "
                        "here, so their histories would mix: spell a tool the same way in every "
                        "line, or rename one of the two"
                    )
                log._sessions[2 * session + 1] += 1
                log._index.extend((said.ts_ms, start, number, session))
                log.in_order &= said.ts_ms >= latest
                latest = max(latest, said.ts_ms)
                if said.started:
                    started.add(session)
                if said.refused:
                    continue
                log.answered += said.answered
                log.with_ids += bool(said.answer.ids)
                log.failed_ids += bool(said.answer.ids) and said.answer.error
                log.counted += said.answer.item_count is not None
                if said.more_ids:
                    log.more_ids.add(number)
                if said.uncounted:
                    log.uncounted.add(number)
                if said.unread:
                    log.unread.add(number)
    except OSError as e:
        raise LogError(f"the log cannot be read: {e.strerror}") from None
    if not log.lines:
        raise LogError("the log is empty")
    log.started = len(started)
    log.shared = sum(n > 1 for n in Counter(name for _, name in sessions).values())
    unusable = sum(x.count for x in log.left_out.values())
    if 2 * unusable > log.lines:
        why = "; ".join(f"{reason} ({x})" for reason, x in most(log.left_out)[:3])
        raise LogError(
            f"only {log.lines - unusable:,} of the log's {log.lines:,} lines can be used, and at "
            f"least half are needed. Most often: {why}"
        )
    return log


def most(lines: Mapping[str, Lines]) -> list[tuple[str, Lines]]:
    """The reason with the most lines first."""
    return sorted(lines.items(), key=lambda x: -x[1].count)


# -- one line -------------------------------------------------------------------------------------


def _read_line(line: bytes, now_ms: int) -> _Said:
    try:
        doc = orjson.loads(line.removeprefix(_BOM))
    except orjson.JSONDecodeError as e:
        half = "surrogate in string" in e.msg  # "\ud83d": JavaScript writes it for half an emoji
        raise _Unusable("a text holds half a character" if half else "not JSON") from None
    if not isinstance(doc, dict):
        raise _Unusable("not a JSON object")
    for key in _NEEDED:
        v = doc.get(key)
        if v is None or (isinstance(v, str) and not v.strip()):
            raise _Unusable(f"`{key}` is missing")
    ts_ms = _time(doc["ts"], now_ms)
    session = str(_value(doc, "session", str, int, float))
    agent: str = _value(doc, "agent", str)
    tool: str = _value(doc, "tool", str).strip()
    if split_name(tool)[1].lower() in _PLACEHOLDERS:
        raise _Unusable("a placeholder stands in place of the tool's name")
    args = doc["args"]
    if isinstance(args, str):
        raise _Unusable("`args` is a text, not an object (JSON in quotes does not count)")
    if not isinstance(args, dict):
        raise _Unusable("`args` is not an object")
    if _is_altered(args):
        raise _Unusable("an argument was cut, redacted or hashed")
    call_id = _value(doc, "id", str, int, float)
    parent = _value(doc, "parent_session", str, int, float)
    return _Said(
        ts_ms,
        session,
        agent,
        tool,
        args,
        None if call_id is None else str(call_id),
        _value(doc, "refused", bool) is True,
        *_answer(doc),
        any(doc.get(k) is not None for k in ("result", "result_ids", "result_items")),
        parent is not None and str(parent).strip() not in ("", session),
    )


def _value(doc: Mapping[str, Any], key: str, *kinds: type) -> Any:
    """The value of a key, ``None`` where there is none."""
    v = doc.get(key)
    if v is None or (isinstance(v, kinds) and (bool in kinds or not isinstance(v, bool))):
        return v
    raise _Unusable(f"`{key}` has the wrong kind of value")


def _time(v: object, now_ms: int) -> int:
    """Milliseconds since 1970 (UTC)."""
    if isinstance(v, str):
        try:
            t = dt.datetime.fromisoformat(v.upper())
        except ValueError:
            raise _Unusable("`ts` is not a time") from None
        if t.tzinfo is None:
            raise _Unusable("`ts` has no time zone")
        ms = (t - _EPOCH) // dt.timedelta(milliseconds=1)
    elif isinstance(v, bool) or not isinstance(v, int | float):
        raise _Unusable("`ts` is not a time")
    elif unit := next((u for u, n in _UNITS if _Y2000_MS <= v / n <= now_ms + DAY_MS), None):
        raise _Unusable(f"`ts` is in {unit}, not milliseconds")
    elif v != int(v):
        raise _Unusable("`ts` is not a time")
    else:
        ms = int(v)
    if ms < _Y2000_MS:
        raise _Unusable("`ts` is before the year 2000")
    if ms > now_ms + DAY_MS:
        raise _Unusable("`ts` is more than a day in the future")
    return ms


def _is_altered(args: object) -> bool:
    """Does a value, at any depth, say that it is not the one the tool was given?"""
    todo = [args]
    while todo:
        v = todo.pop()
        if isinstance(v, dict):
            if v and v.keys() <= _DIGESTS:
                return True
            todo.extend(v.values())
        elif isinstance(v, list):
            todo.extend(v)
        elif isinstance(v, str) and (
            _MASKED.search(v)
            or _CUT.search(v.rstrip()[-100:])
            or ("***" in v and len(v.split()) == 1)  # not a line of stars in a longer text
        ):
            return True
    return False


def _answer(doc: Mapping[str, Any]) -> tuple[bool, bool, bool, ResponseMeta]:
    """What the engine is told of a result: the ids it names and how many records it lists. Before
    it: does the result name more ids than are kept, does it hold a list that is not counted, and
    is there more in a text that was not looked at?"""
    result, whole, beside, says_so = _opened(doc.get("result"))
    failed = says_so or _value(doc, "ok", bool) is False
    count = _value(doc, "result_items", int)
    if count is not None and count < 0:
        raise _Unusable("`result_items` has the wrong kind of value")
    if count is None:
        count = item_count(result)
    uncounted = count is None and not failed and _lists(result)
    unread = False
    ids = _value(doc, "result_ids", list)
    if ids is None:
        ids = id_values(result, MAX_IDS + 1)
        if not failed and len(ids) <= MAX_IDS:
            unread = _overlooked(whole, beside, ids, count is not None or uncounted)
    elif all(isinstance(v, str | int) and not isinstance(v, bool) for v in ids):
        ids = tuple(dict.fromkeys(map(str, ids)))
    else:
        raise _Unusable("`result_ids` has the wrong kind of value")
    answer = ResponseMeta(item_count=None if failed else count, error=failed, ids=ids[:MAX_IDS])
    return len(ids) > MAX_IDS, uncounted, unread, answer


def _lists(result: object) -> bool:
    """Does the document hold a list of records? Not in an object that has an id: that is one
    record, and it can hold lists as well. Not under ``content`` where an MCP answer has it."""
    inside = [result]
    while inside:  # a loop: a document can be nested deeper than Python follows
        v = inside.pop()
        if isinstance(v, dict) and not any(k.lower() == "id" for k in v):
            blocks = v.get("content")
            mcp = isinstance(blocks, list) and all(map(_is_block, blocks))
            inside += (x for k, x in v.items() if not (mcp and k == "content"))
        elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            return True
    return False


def _overlooked(doc: object, beside: object, ids: Collection[str], counted: bool) -> bool:
    """Is there JSON in a text of the document, with an id that was not found, or with records where
    none were noticed? Then it is in a form of message that is not known here. Or is there such an
    id, or such records, in what stands beside the document?"""

    def missed(held: object) -> bool:
        return (_lists(held) and not counted) or not set(id_values(held)) <= set(ids)

    if missed(beside):
        return True
    inside = [doc, beside]
    while inside:
        v = inside.pop()
        if isinstance(v, dict):
            inside += v.values()
        elif isinstance(v, list):
            inside += v
        elif isinstance(v, str) and v.lstrip()[:1] in ("[", "{"):
            held = parsed(v)
            if missed(held):
                return True
            inside.append(held)
    return False


def _opened(result: object) -> tuple[object, object, object, bool]:
    """The document in a result, the answer that it is in, what the message has beside that for a
    program, and whether the result says that the tool failed.

    The document is what the tool returned. A log can have it as JSON or as a text that is JSON; in
    an MCP answer, in the blocks of one, or in its only block; and the answer in the message that
    brought it, from a server or to a model. An answer of MCP is opened once, as in the proxy: a
    page that a tool returns can hold an answer of another."""
    doc, failed = _unwrapped(parsed(result))
    sure, records, beside = False, None, None
    if isinstance(doc, dict) and (key := _held_under(doc)):  # a message to a model
        failed = failed or _says_failed(doc) or doc.get("status") in ("failed", "error")
        held, beside = doc[key] or None, doc.get("artifact")  # LangChain's
        if isinstance(beside, dict):
            records = beside.get("structured_content")  # what an MCP answer had for a program
        doc, says_so = _unwrapped(parsed(held))
        failed = failed or says_so
        if isinstance(held, list) and doc is held:  # blocks, or records: LangChain hands on both
            doc = [_typed(b) for b in held]
            sure = not any(map(_has_id, doc))
        else:
            doc, records = document((), records) if doc is None else doc, None
    said: dict[str, Any] = doc if isinstance(doc, dict) else {}
    failed = failed or _says_failed(said)
    records = next((said[k] for k in _RECORDS if k in said), records)
    sure = sure or any(k in said for k in _FAILED)
    blocks = said.get("content", [said]) if said else doc
    if not isinstance(blocks, list):
        return doc, doc, beside, failed
    texts = [b for b in blocks if _has_text(b)]
    if records is None and not (texts and (sure or all(map(_is_block, texts)))):
        if doc is blocks and doc and not any(map(_has_id, doc)):
            if sure and None not in map(_kind, doc):  # parts of a message, none of them a text
                return {"content": doc}, doc, beside, failed
            if all(_is_block(b) and "data" in b for b in doc):  # pictures in an MCP answer
                return None, doc, beside, failed
        return doc, doc, beside, failed
    in_texts = [b.get("text") for b in texts]
    in_texts.sort(key=lambda x: isinstance(x, str))  # what Bedrock has as JSON before a sentence
    found = document(in_texts, records)
    if found is None and not sure and "content" in said:  # or is it a record, with texts in it?
        found = {k: v for k, v in said.items() if k != "_meta"}  # which is of the protocol
        found["content"] = [b for b in blocks if not _has_text(b)]
    return found, doc, beside, failed


def _unwrapped(doc: object) -> tuple[object, bool]:
    """A document without what a program put around it, and whether that says that the tool failed.
    There can be more in the message of a server (JSON-RPC) and in the part of one in Vercel's AI
    SDK, but nothing that the tool returned."""
    failed = False
    if isinstance(doc, list) and len(doc) == 1 and _kind(doc[0]) == "tool-result":
        doc = doc[0]  # Vercel's whole message has one for each call
    while isinstance(doc, dict):
        full, kind = {k: v for k, v in doc.items() if v is not None}, doc.get("type")
        if "jsonrpc" in doc:
            failed, held = failed or "error" in full, doc.get("result")
        elif kind == "tool-result" and doc.keys() & {"output", "result"}:  # the older one last
            failed, held = failed or _says_failed(doc), doc.get("output", doc.get("result"))
        elif full.keys() == {"type", "value"} and kind in _VERCEL:
            failed, held = failed or kind.startswith("error-"), doc["value"]
        elif len(full) == 1 and (key := next(iter(full))) in _AROUND:
            held = full[key]
            if key in _GOOGLE and isinstance(held, dict):
                held = held.get("response")
                said = parsed(held)
                failed = failed or (isinstance(said, dict) and bool(said.get("error")))
        else:
            break
        inside = parsed(held)
        doc = held if inside is None else inside
    return doc, failed


def _typed(block: object) -> object:
    """Amazon Bedrock gives a block no type but as its only key, and one can hold JSON as it is."""
    if isinstance(block, dict) and len(block) == 1:
        ((kind, held),) = block.items()
        if kind in ("text", "json"):
            return {"type": "text", "text": held}
        if kind in ("image", "video", "document"):
            return {"type": kind, kind: held}
    return block


def _held_under(doc: Mapping[str, Any]) -> str | None:
    """The key that holds the result in a message to a model, ``None`` if it is no such message."""
    kind, key = doc.get("type"), "content"
    if kind == "function_call_output":  # OpenAI's newer one
        key = "output"
    elif not (kind == "tool_result" or doc.get("role") == "tool" or any(map(doc.get, _CALL))):
        return None
    return key if key in doc else None


def _says_failed(doc: Mapping[str, Any]) -> bool:
    return any(doc.get(k) is True for k in _FAILED)


def _has_id(x: object) -> bool:
    """One of its own. LangChain gives a block one as well (``lc_...``)."""
    return isinstance(x, dict) and not str(x.get("id", "lc_")).startswith("lc_")


def _kind(x: object) -> object:
    return x.get("type") if isinstance(x, dict) else None


def _has_text(x: object) -> bool:
    return _kind(x) in _TEXTS


def _is_block(x: object) -> bool:
    """Is it a block of an MCP answer? A record of the type "text", such as a chat message, is
    none: it has more to say than its text, an id, a time, a page."""
    if not isinstance(x, dict) or not _has_text(x):
        return _kind(x) in _NO_TEXT
    more = [v for k, v in x.items() if k not in ("type", "text", "mimeType")]
    return isinstance(x.get("text"), str) and not any(
        isinstance(v, str | int | float) and not str(v).startswith("lc_") for v in more
    )


# -- tools ----------------------------------------------------------------------------------------


def split_name(name: str) -> tuple[str, str]:
    """(server, tool) of a tool's name as the log spells it; the server is empty if it has none."""
    if name.lower().startswith("mcp__"):
        server, _, tool = name[5:].partition("__")
    else:
        server, _, tool = re.sub(r"__|[./:]+", "\0", name, count=1).partition("\0")
    return (server, tool) if server and tool else ("", name)


def tool_id(name: str) -> str:
    """The engine's id of a tool. ``mcp__github__create_issue``, ``github/create_issue`` and
    ``github.create_issue`` have the same one."""
    server, tool = split_name(name)
    return ".".join(re.sub(r"[^a-z0-9_]", "_", x.lower()) for x in (server or _ALONE, tool))


def read_tools(path: Path, tools: Collection[str]) -> dict[str, ToolHint]:
    """Which of ``tools`` (by ``tool_id``) are declared to read or to write, from the answer to an
    MCP ``tools/list`` request. A server lists its tools without its own name, so a name without a
    server stands for the only tool of the log that is called so."""
    try:
        doc = orjson.loads(path.read_bytes().removeprefix(_BOM))
    except OSError as e:
        raise LogError(f"the tools file cannot be read: {e.strerror}") from None
    except orjson.JSONDecodeError:
        raise LogError("the tools file is not JSON") from None
    if isinstance(doc, dict) and "result" in doc:  # the message the answer came in
        doc = doc["result"]
    if isinstance(doc, dict):
        doc = doc.get("tools")
    if not isinstance(doc, list) or not all(
        isinstance(t, dict) and isinstance(t.get("name"), str) for t in doc
    ):
        raise LogError(
            "the tools file is not the answer to tools/list: expected "
            '{"tools": [{"name": "..."}, ...]} or the list alone'
        )
    kinds: defaultdict[str, set[ToolKind | None]] = defaultdict(set)
    for t in doc:
        notes = t.get("annotations")
        reads = notes.get("readOnlyHint") if isinstance(notes, dict) else None
        said: ToolKind = "read" if reads is True else "write"
        kinds[tool_id(t["name"])].add(said if isinstance(reads, bool) else None)
    hints: dict[str, ToolHint] = {}
    namesakes = _namesakes(tools, kinds)
    for tool in tools:
        kind, *others = kinds.get(tool) or kinds.get(namesakes.get(tool, "")) or {None}
        if kind is not None and not others:  # listed twice, once as each: nobody knows
            hints[tool] = ToolHint(kind=kind)
    return hints


def _namesakes(tools: Iterable[str], listed: Iterable[str]) -> dict[str, str]:
    """For a tool the listed name that is the same but for a server that one of the two leaves out,
    where neither side has a second one like it."""
    sides: defaultdict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    for i, side in enumerate((tools, listed)):
        for t in side:
            sides[t.partition(".")[2]][i].append(t)
    return {
        here[0]: there[0]
        for name, (here, there) in sides.items()
        if len(here) == len(there) == 1 and f"{_ALONE}.{name}" in here + there
    }
