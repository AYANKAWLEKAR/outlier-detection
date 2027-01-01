"""``agentfw replay`` as a command: what it prints, where, and how it ends."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

from agentfw.cli import main
from agentfw.core.response import LIST_KEYS, MAX_IDS
from tests.replay_log.logs import DAY, T0, TOOLS, call, charge, refunds, write

ROOT: Final = Path(__file__).parents[2]
#: What only the other dependency groups install.
OPTIONAL: Final = (
    "anthropic", "anyio", "hypothesis", "mcp", "openai", "pandas", "pytest", "scipy",
    "simple_salesforce", "sklearn", "slack_sdk", "stripe",
)  # fmt: skip


def test_the_report_goes_to_standard_output_or_to_a_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = write(tmp_path / "log.jsonl", refunds(300))
    tools = write(tmp_path / "tools.json", [{"tools": TOOLS}])
    assert main(["replay", str(log), "--tools", str(tools)]) == 0
    printed = capsys.readouterr()
    assert printed.out.startswith("# What the firewall") and printed.err == ""
    out = tmp_path / "report.md"
    assert main(["replay", str(log), "--tools", str(tools), "--out", str(out)]) == 0
    assert out.read_text() == printed.out and capsys.readouterr() == ("", "")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["log.jsonl", "report.md", "tools.json"]


def test_the_profile_is_hold_fixed_unless_another_is_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = str(write(tmp_path / "log.jsonl", refunds(300)))
    for flags, name in (
        ([], "hold-fixed"),
        (["--profile", "strict"], "strict"),
        (["--profile", "default"], "default"),
    ):
        assert main(["replay", log, *flags]) == 0
        assert f"profile `{name}`" in capsys.readouterr().out


def test_a_refusal_is_one_sentence_and_code_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = str(write(tmp_path / "log.jsonl", [call()]))
    (tmp_path / "empty.jsonl").touch()
    cases = {
        "the log is empty": [str(tmp_path / "empty.jsonl")],
        "the log cannot be read: No such file or directory": [str(tmp_path / "none.jsonl")],
        "the tools file is not JSON": [log, "--tools", str(tmp_path / "empty.jsonl")],
        "the report cannot be written: No such file or directory": [
            *(log, "--out", str(tmp_path / "none" / "report.md"))
        ],
    }
    for words, argv in cases.items():
        assert main(["replay", *argv]) == 2
        assert capsys.readouterr() == ("", f"agentfw: {words}\n")


def test_the_report_never_replaces_what_it_is_made_from(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Whatever name the file is given: on some disks ``LOG`` and ``log`` are one as well."""
    log = write(tmp_path / "log.jsonl", [call()])
    tools = write(tmp_path / "tools.json", [TOOLS])
    (tmp_path / "soft").symlink_to(log)
    (tmp_path / "hard").hardlink_to(tools)
    before = log.read_bytes(), tools.read_bytes()
    for out, what in (("log.jsonl", "log"), ("soft", "log"), ("hard", "tools file")):
        argv = ["replay", str(log), "--tools", str(tools), "--out", str(tmp_path / out)]
        assert main(argv) == 2
        assert capsys.readouterr() == ("", f"agentfw: the report would replace the {what}\n")
    assert (log.read_bytes(), tools.read_bytes()) == before


def nested(depth: int) -> str:
    """A line whose argument lies that deep."""
    args = '{"a": [' * depth + "1" + "]}" * depth
    return f'{{"ts": {T0}, "session": {depth}, "agent": "a", "tool": "t", "args": {args}}}'


@pytest.mark.parametrize("profile", ["default", "hold-fixed", "strict"])
def test_odd_logs_have_a_report_as_well(profile: str, tmp_path: Path) -> None:
    """One line, one of five megabytes, arguments forty and four hundred levels deep, thousands of
    arguments, no end of line at the end."""
    usual = list(refunds(300))
    big = {"note": "x" * 5_000_000, "ids": [charge(i) for i in range(3000)]}
    many = {f"key_{i}": i for i in range(5000)}
    odd = [nested(20), nested(200), call(args=big, result=[big]), call(args=many)]
    for lines in ([call()], [nested(200)], [*usual, *odd]):
        log = write(tmp_path / "log.jsonl", lines)
        log.write_bytes(log.read_bytes().rstrip())
        out = tmp_path / "report.md"
        assert main(["replay", str(log), "--profile", profile, "--out", str(out)]) == 0
        assert f": {len(lines)} call" in out.read_text() and "left out" not in out.read_text()


@pytest.mark.parametrize("argv", [["--help"], ["replay", "--help"]])
def test_the_help_explains_the_whole_format(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as e:
        main(argv)
    text = capsys.readouterr().out
    assert e.value.code == 0
    for word in (
        *("ts", "session", "agent", "tool", "args", "ok", "refused", "result", "result_ids"),
        *("result_items", "id", "ISO 8601", "milliseconds since 1970", "readOnlyHint"),
        *("mcp__github__create_issue", "fewer than half", "exit code", "None is read out of a"),
        *("a UUID", "them through before you pass the report on", "parent_session"),
    ):
        assert word in text
    text = " ".join(text.split())
    for words in (
        "one run of one agent",
        "an MCP answer with JSON in its first text, in each of its texts or in structuredContent",
        'as a model gets it: tool_result, role "tool", function_call_output, tool-result (Vercel), '
        "toolResult (Amazon Bedrock), functionResponse (Google)",
        f"The first {MAX_IDS} ids in it",
        f"under {', '.join(LIST_KEYS[:-1])} or {LIST_KEYS[-1]}, or",
        "for a text with one JSON object in each line result_ids too",
        "the reason and the first line numbers",
        "It never holds an argument's value, a result, a session name or the id of a call.",
        "Some tools take data as the name of an argument",
        "2 the command, the log or the tools file was refused, or the report could not be written",
        "130 it was stopped with Ctrl-C",
    ):
        assert words in text


def test_the_help_says_how_the_profiles_differ(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["replay", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "keeps coming back (some at once, while an agent or a tool is new)" in text
    assert "looked up even if the call that named it was refused or failed" in text
    assert "is also blocked where hold-fixed would ask a person or not notice it" in text
    assert "Other plain numbers lead to no look-up rule, except with the profile strict" in text


def command(log: Path, *flags: str) -> list[str]:
    return [sys.executable, "-B", "-m", "agentfw.cli", "replay", str(log), *flags]


def test_ctrl_c_is_one_sentence_and_ends_a_loop_as_well(tmp_path: Path) -> None:
    """A shell calls it code 130. Only a command that ends by the signal ends the loop it runs in;
    after any other end the shell goes on with the next log. In a process of its own, or pytest
    would stop here as well."""
    log = write(tmp_path / "log.jsonl", [call()])
    code = (
        "import sys\n"
        "from agentfw import cli\n"
        "def summary(*_): raise KeyboardInterrupt\n"
        "cli.summary = summary\n"
        f"sys.exit(cli.main(['replay', {str(log)!r}]))\n"
    )
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert (done.returncode, done.stdout) == (-signal.SIGINT, "")
    assert done.stderr == "agentfw: stopped before the report was written\n"


def test_without_a_standard_output_nothing_could_be_written(tmp_path: Path) -> None:
    """As with ``>&-``. Python then has no standard output at all, and ``print`` says nothing."""
    log = write(tmp_path / "log.jsonl", [call()])
    for flags, code, words in (
        ((), 2, "agentfw: the report cannot be written: there is no standard output\n"),
        (("--out", str(tmp_path / "report.md")), 0, ""),
    ):
        done = subprocess.run(  # noqa: S603
            command(log, *flags),
            cwd=ROOT,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
            preexec_fn=lambda: os.close(1),
        )
        assert (done.returncode, done.stderr) == (code, words)


def test_without_a_standard_error_the_reason_is_not_in_place_of_the_report(tmp_path: Path) -> None:
    """As with ``2>&-``. Python then has no standard error at all, and ``print`` takes the standard
    output: a refused log, a wrong option, and Ctrl-C."""
    log = write(tmp_path / "log.jsonl", ["x"])
    code = (
        "from agentfw import cli\n"
        "def read_log(*_): raise KeyboardInterrupt\n"
        "cli.read_log = read_log\n"
        f"cli.main(['replay', {str(log)!r}])\n"
    )
    for argv, end in (
        (command(log), 2),
        (command(log, "--none"), 2),
        ([sys.executable, "-B", "-c", code], -signal.SIGINT),
    ):
        done = subprocess.run(  # noqa: S603
            argv,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            text=True,
            check=False,
            preexec_fn=lambda: os.close(2),
        )
        assert (done.returncode, done.stdout) == (end, "")


def test_whoever_stops_reading_early_gets_no_error(tmp_path: Path) -> None:
    """As ``agentfw replay ... | head`` does."""
    log = write(tmp_path / "log.jsonl", refunds(300))
    run = subprocess.Popen(  # noqa: S603
        command(log), cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    assert run.stdout is not None and run.stderr is not None
    run.stdout.close()
    assert (run.stderr.read(), run.wait()) == ("", 0)
    run.stderr.close()


def test_the_report_is_utf_8_wherever_it_goes(tmp_path: Path) -> None:
    """A long path is cut with a sign that a terminal in plain ASCII does not have."""
    names = (
        "a_long_name_for_an_argument",
        "with_another_one_inside",
        "and_a_third_one_in_that_one",
    )
    deep: object = 1
    for name in names:
        deep = {name: deep}
    late = call(ts=T0 + 20 * DAY, args={"customer": "case 1", "details": deep})
    log = write(tmp_path / "log.jsonl", [*refunds(300), late])
    ascii_only = os.environ | {"PYTHONIOENCODING": "ascii"}
    done = subprocess.run(  # noqa: S603
        command(log), cwd=ROOT, env=ascii_only, capture_output=True, check=False
    )
    assert (done.returncode, done.stderr) == (0, b"")
    assert main(["replay", str(log), "--out", str(tmp_path / "report.md")]) == 0
    assert done.stdout == (tmp_path / "report.md").read_bytes() and "…".encode() in done.stdout


def test_a_report_that_does_not_fit(tmp_path: Path) -> None:
    """As on a full disk: the shell allows files of 512 bytes."""
    log, out = write(tmp_path / "log.jsonl", refunds(300)), tmp_path / "report.md"
    small = ["/bin/sh", "-c", 'ulimit -f 1; exec "$@"', "sh"]
    for flags, stdout in (([], out), (["--out", str(out)], tmp_path / "printed")):
        with stdout.open("w") as f:
            done = subprocess.run(  # noqa: S603
                [*small, *command(log, *flags)], cwd=ROOT, stdout=f, stderr=subprocess.PIPE,
                text=True, check=False,
            )  # fmt: skip
        assert done.stderr == "agentfw: the report cannot be written: File too large\n"
        assert done.returncode == 2


def test_the_command_needs_the_base_packages_only(tmp_path: Path) -> None:
    """In a process of its own, where importing another package fails."""
    log = write(tmp_path / "log.jsonl", refunds(300))
    code = (
        "import sys\n"
        f"sys.modules.update(dict.fromkeys({OPTIONAL!r}))\n"
        "from agentfw.cli import main\n"
        f"assert main(['replay', {str(log)!r}]) == 0\n"
        "own = {m.split('.')[1] for m in sys.modules if m.startswith('agentfw.')}\n"
        "assert own == {'cli', 'core', 'replay_log'}, own\n"
    )
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("# What the firewall") and done.stderr == ""
