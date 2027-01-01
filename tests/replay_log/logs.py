"""Small logs for the tests of ``agentfw replay``, written line by line as a user would."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Final

import orjson

from agentfw.cli import main
from agentfw.replay_log.read import Log, read_log

DAY: Final = 86_400_000
MINUTE: Final = 60_000
T0: Final = 1_740_992_400_000  # 2025-03-03T09:00:00Z
NOW: Final = T0 + 1000 * DAY

LIST: Final = "mcp__pay__list_charges"
REFUND: Final = "mcp__pay__create_refund"
TOOLS: Final = [
    {"name": "list_charges", "annotations": {"readOnlyHint": True}},
    {"name": "create_refund", "annotations": {"readOnlyHint": False}},
]
FLAGGED: Final = "What it would have stopped or asked about"  # a heading of the report
# Below it the later calls of each agent come first.
KNOWN: Final = "Once the firewall knew the agent: "
LEARNING: Final = "While it was still learning the agent: "


def call(**over: Any) -> dict[str, Any]:
    """One usable line. A key set to ``...`` is left out."""
    line = {"ts": T0, "session": "run-1", "agent": "support-bot", "tool": LIST, "args": {}} | over
    return {k: v for k, v in line.items() if v is not ...}


def charge(i: int) -> str:
    return f"ch_3Nq{i:05d}aBcDeFgH{i:05d}"


def refunds(sessions: int, *, start: int = 0, per_day: int = 20, **over: Any) -> Iterator[Any]:
    """Sessions of a charge that is listed and then refunded, ``per_day`` of them a day."""
    for i in range(start, start + sessions):
        ts = T0 + i * (DAY // per_day)
        run = {"session": f"run-{i}"} | over
        yield call(ts=ts, args={"customer": f"case {i % 7}"}, result_ids=[charge(i)], **run)
        refund = {"charge": charge(i), "amount": 40 + i % 9}
        yield call(ts=ts + MINUTE, tool=REFUND, args=refund, result={"done": True}, **run)


def accounts(*days: int) -> Iterator[Any]:
    """So many look-ups on each day, all of an account and in a session of their own."""
    n = 0
    for day, new in enumerate(days):
        for i in range(new):
            ts = T0 - 540 * MINUTE + day * DAY + i * 7 * MINUTE
            yield call(ts=ts, session=n, args={"account": f"cus_{n:08d}"})
            n += 1


def pay_back(i: int) -> dict[str, Any]:
    return {"tool": REFUND, "args": {"charge": charge(i), "amount": 41}}


def odd(*calls: dict[str, Any], gap: int = MINUTE) -> list[dict[str, Any]]:
    """A session after all others."""
    ts = T0 + 80 * DAY
    return [call(ts=ts + n * gap, session="odd") | x for n, x in enumerate(calls)]


def word(i: int) -> str:
    """A name of its own for each number up to a thousand, without a digit in it."""
    parts = ("am", "ber", "cor", "del", "fin", "gar", "hol", "jun", "kel", "lum")
    return "".join(parts[i // 10**k % 10] for k in range(3))


def write(path: Path, lines: Iterable[object], end: bytes = b"\n") -> Path:
    """Text and bytes stand as they are, everything else as JSON."""
    raw = (x.encode() if isinstance(x, str) else x for x in lines)
    path.write_bytes(b"".join((x if isinstance(x, bytes) else orjson.dumps(x)) + end for x in raw))
    return path


def read(folder: Path, *lines: object, end: bytes = b"\n") -> Log:
    return read_log(write(folder / "log.jsonl", lines, end), NOW)


def report(folder: Path, lines: Iterable[object], *flags: str, tools: object = TOOLS) -> str:
    """What the command writes for these lines; ``tools=None``: without a tools file."""
    argv = ["replay", str(write(folder / "log.jsonl", lines)), "--out", str(folder / "report.md")]
    if tools is not None:
        argv += ["--tools", str(write(folder / "tools.json", [tools]))]
    assert main([*argv, *flags]) == 0
    return (folder / "report.md").read_text()


def section(text: str, title: str) -> str:
    """The part of a report under one heading."""
    return text.split(f"\n## {title}\n")[1].split("\n## ")[0].strip()


def late(text: str) -> str:
    """What the report says of the calls of an agent that the firewall knew."""
    return section(text, FLAGGED).split(f"\n\n{LEARNING}")[0]
