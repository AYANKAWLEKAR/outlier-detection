"""``agentfw replay`` as a command: what it prints, where, and how it ends."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

from agentfw.cli import main
from tests.replay_log.logs import T0, TOOLS, call, charge, refunds, write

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
        *("a UUID", "them through before you pass the report on"),
    ):
        assert word in text


def test_the_help_says_how_the_profiles_differ(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["replay", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "keeps coming back (some at once, while an agent or a tool is new)" in text
    assert "looked up even if the call that named it was refused or failed" in text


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
