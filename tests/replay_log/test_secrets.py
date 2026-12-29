"""A log holds secrets, and its report is made to be passed on: nothing that somebody else must not
read may leave the log, in the report, in an error or in a warning."""

from __future__ import annotations

import logging
import re
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Final

import pytest

from agentfw.cli import main
from tests.replay_log.logs import DAY, LIST, MINUTE, REFUND, T0, call, charge, refunds, write

#: One for every place, each found by its first word: a value, an argument's name, a result, an id
#: and so on. All of them hold a word that must not come out. The key mixes letters and digits, as
#: keys do: a name that is words and a number (``customfield_10010``) is shown without the number.
WORD: Final = "zebra"
MAIL: Final = f"{WORD}.jones@example.com"
KEY: Final = f"sk_live_4{WORD}2eC39Hq"


def output(folder: Path, lines: Iterable[object], capfd: Any, *flags: str) -> str:
    """Everything the command says: on both streams, by logging and by warnings."""
    log = write(folder / f"{WORD}.jsonl", lines)
    said: list[str] = []

    class Listener(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            said.append(record.getMessage())

    listener = Listener()
    logging.getLogger().addHandler(listener)
    try:
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always")
            main(["replay", str(log), *flags])
    finally:
        logging.getLogger().removeHandler(listener)
    out, err = capfd.readouterr()
    return "\n".join([out, err, *said, *(str(w.message) for w in warned)])


def hide(what: str, line: dict[str, Any]) -> dict[str, Any]:
    """The line with a secret in one place."""
    args = line["args"]
    return (
        line
        | {
            "value": {"args": args | {"note": KEY, "to": MAIL}},
            "name": {"args": args | {MAIL: 1, KEY: 1, f"for {WORD}": {KEY: [{MAIL: 1}]}}},
            "result": {"result": {"id": KEY, "text": f"call {WORD}", MAIL: [KEY]}},
            "result_ids": {"result_ids": [KEY, MAIL]},
            "tool": {"tool": f"mcp__pay__{KEY}"},
            "agent": {"agent": MAIL},
            "session": {"session": f"{WORD}-{line['session']}"},
            "id": {"id": f"{KEY}-{line['session']}"},
        }[what]
    )


PLACES: Final = ("value", "name", "result", "result_ids", "tool", "agent", "session", "id")


@pytest.mark.parametrize("profile", ["default", "hold-fixed", "strict"])
@pytest.mark.parametrize("what", PLACES)
def test_a_secret_stays_in_the_log(
    what: str, profile: str, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """In every line, in one late line, and in every line of a log too short to judge."""
    usual = list(refunds(300))
    late = call(ts=T0 + 80 * DAY, session="late", args={"customer": "case 1"})
    for lines in (
        [hide(what, x) for x in usual],
        [*usual, hide(what, late), hide(what, late | {"tool": REFUND})],
        [hide(what, x) for x in usual[:100]],
    ):
        text = output(tmp_path, lines, capfd, "--profile", profile)
        assert text.startswith("# What the firewall") and WORD not in text


def test_a_broken_line_is_never_quoted(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    broken: list[object] = [
        f'{{"ts": {T0}, "session": "{WORD}", ',
        WORD,
        f'"{WORD}"',
        *(call(**{key: ...}) | {WORD: MAIL} for key in ("ts", "session", "agent", "tool", "args")),
        *(call(ts=ts) for ts in (WORD, f"2025-03-03T09:00:00 {WORD}")),
        *(call(args=args) for args in (WORD, [WORD], {MAIL: "[REDACTED]", "a": KEY})),
        *(call(**{key: {MAIL: KEY}}) for key in ("session", "agent", "tool", "ok", "refused")),
        *(call(**{key: {MAIL: KEY}}) for key in ("id", "result_ids", "result_items")),
        call(result_ids=[{MAIL: KEY}]),
    ]
    text = output(tmp_path, [*refunds(300), *broken], capfd)
    assert "lines were left out" in text and WORD not in text
    text = output(tmp_path, [call(), *broken], capfd)
    assert text.startswith("\nagentfw: only 1 of the log's 23 lines") and WORD not in text


def test_an_error_quotes_nothing(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    twice = [call(tool=f"mcp__{WORD}__{KEY}"), call(tool=f"{WORD}/{KEY}")]
    text = output(tmp_path, twice, capfd)
    assert "lines 1 and 2 give two tool names" in text and WORD not in text
    tools = write(tmp_path / f"{WORD}.json", [{MAIL: KEY}])
    text = output(tmp_path, [call()], capfd, "--tools", str(tools))
    assert "the tools file is not the answer" in text and WORD not in text


def test_a_session_with_thousands_of_ids(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    """The engine warns about it and names the session: it knows it by a number only."""
    ids = [{"result_ids": [charge(100 * i + n) for n in range(100)]} for i in range(60)]
    lines = [call(ts=T0 + i * MINUTE, session=WORD, tool=LIST, **x) for i, x in enumerate(ids)]
    assert WORD not in output(tmp_path, [*refunds(300), *lines], capfd)


def test_the_secrets_are_ones_that_would_be_seen(tmp_path: Path) -> None:
    """The same words where the report prints a name whole: this is how a leak would look."""
    lines = [x | {"agent": WORD} for x in refunds(300)]
    out = tmp_path / "report.md"
    assert main(["replay", str(write(tmp_path / "log.jsonl", lines)), "--out", str(out)]) == 0
    assert re.search(f"`{WORD}`", out.read_text())
