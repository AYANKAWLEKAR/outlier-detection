"""The ``agentfw`` command. ``agentfw replay LOG.jsonl``: what the firewall would have said about a
log of an agent's tool calls. Offline: nothing is stopped and nothing is sent anywhere."""

from __future__ import annotations

import argparse
import io
import logging
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Literal

from agentfw.core.config import PROFILES, EngineConfig, ProfileName, profile_config
from agentfw.replay_log.monitor import summary
from agentfw.replay_log.read import LogError, read_log, read_tools
from agentfw.replay_log.report import render

__all__ = ["main"]

FORMAT: Final = """\
the log: one JSON object per line, one line per tool call.

  ts            needed  when: ISO 8601 with a zone ("2025-03-03T09:00:00Z", "...+01:00"),
                        or whole milliseconds since 1970
  session       needed  one run of one agent (text or number). Where two agents use the same name,
                        each has a session of its own
  agent         needed  the kind of agent, not the run
  tool          needed  the tool's name, always spelled the same way: mcp__github__create_issue,
                        github/create_issue, github.create_issue or Bash
  args          needed  the arguments, a JSON object, whole: not cut, redacted or hashed
  ok                    false when the call failed
  refused               true when the call did not run (somebody or something stopped it)
  result                what the tool returned: JSON, a text that is JSON, or an MCP answer with
                        JSON in its first text, in each of its texts or in structuredContent, also
                        just as a model gets it: tool_result, role "tool", function_call_output,
                        tool-result (Vercel), toolResult (Amazon Bedrock), functionResponse
                        (Google). The first 256 ids in it and the number of records are read, the
                        rest is dropped at once
  result_ids            in place of result: the list of the ids in it, the first 256 count
  result_items          in place of result: the number of records in it
  id                    the call's own id: the same one again in a session is counted once
  parent_session        the session that started this one, where an agent starts another. The
                        report counts these sessions; each is judged on its own

  {"ts": "2025-03-03T09:00:00Z", "session": "run-1", "agent": "support", \
"tool": "crm.get_case", "args": {"case": 17}, "result": {"customer": "cus_00000001"}}

  An id is known, in an argument and in a result, where it is a whole value in one of these forms:
  cus_00000001 (up to 6 letters, "_", 8 or more letters or digits), INV-000001 (up to 4 capitals,
  "-", 6 or more digits), a UUID, a mail address, a Salesforce id (15 or 18 letters and digits, a
  digit among the first three; a text of 15 or 18 digits looks like one as well).
  None is read out of a longer text. An id in another form counts as looked up only if it is in
  result_ids; with the profile strict also if another tool was given it that is not said to write.
  Other plain numbers lead to no look-up rule, except with the profile strict where a tool that
  only reads (--tools) was given the number first. The report says where no look-up rule holds.

  The records of a result are counted where it is a list, or an object with a list under data,
  records, items, messages, results or tickets, or with their number under totalSize. For any
  other list give result_items, and for a text with one JSON object in each line result_ids too.

  A line that cannot be used is left out and counted; the report gives the reason and the first
  line numbers. The log is refused when fewer than half of its lines can be used. The lines are
  sorted by ts; those with the same time stay in the order of the file.

the tools file: the answer to an MCP tools/list request, {"tools": [...]} or the list alone.
  annotations.readOnlyHint says whether a tool reads (true) or writes (false). With several
  servers, join their lists and put the server's name before each tool's: "github.create_issue".

the report: Markdown, in UTF-8. It never holds an argument's value, a result, a session name or the
  id of a call. Names of agents, tools and arguments are shown as the log has them where they look
  like names. Some tools take data as the name of an argument, such as the id of a record or a
  user's name, and that can look like a name as well:
  read them through before you pass the report on.

exit code: 0 the report was written; 2 the command, the log or the tools file was refused, or the
report could not be written, and standard error says why; 130 it was stopped with Ctrl-C.
"""


def _parser() -> argparse.ArgumentParser:
    form = argparse.RawDescriptionHelpFormatter
    about = "Learns how each AI agent normally calls its tools and stops calls that do not fit."
    p = argparse.ArgumentParser("agentfw", description=about, epilog=FORMAT, formatter_class=form)
    what = "say what the firewall would have said about a log of tool calls; nothing is stopped"
    r = p.add_subparsers(required=True, metavar="command").add_parser(
        "replay", help=what, description=what, epilog=FORMAT, formatter_class=form
    )
    r.add_argument("log", type=Path, metavar="LOG.jsonl")
    r.add_argument("--tools", type=Path, metavar="tools.json", help="which tools read, which write")
    r.add_argument(
        "--profile",
        choices=[*PROFILES, "default"],
        default="hold-fixed",
        help="hold-fixed, used if none is named: a flagged call is learned as normal only when the "
        "same keeps coming back (some at once, while an agent or a tool is new); strict: a change "
        "of what was not looked up or read, where that is nearly always done first, is also "
        "blocked where hold-fixed would ask a person or not notice it, and is never learned (needs "
        "--tools); default: the engine without a profile, which learns every call that ran and "
        "takes an id for looked up even if the call that named it was refused or failed",
    )
    r.add_argument("--out", type=Path, metavar="report.md", help="without it: standard output")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    if sys.stderr is None:  # closed from the start; ``print`` would take the standard output
        sys.stderr = io.StringIO()
    args = _parser().parse_args(argv)
    logging.getLogger("agentfw").addHandler(logging.NullHandler())  # the report says what matters
    try:
        _replay(args.log, args.tools, args.profile, args.out)
    except LogError as e:
        print(f"agentfw: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        # Raised on, so that Python ends by the signal: only then does a loop in a shell end too.
        said = "agentfw: stopped before the report was written"
        sys.excepthook = lambda *_: print(said, file=sys.stderr)
        raise
    return 0


def _replay(
    path: Path, tools: Path | None, profile: ProfileName | Literal["default"], out: Path | None
) -> None:
    for given, what in ((path, "log"), (tools, "tools file")):
        if out is not None and given is not None and _is_same(out, given):
            raise LogError(f"the report would replace the {what}")
    cfg = EngineConfig() if profile == "default" else profile_config(profile)
    log = read_log(path, int(time.time() * 1000))
    hints = {} if tools is None else read_tools(tools, log.tools)
    text = render(log, summary(log, cfg, hints), profile, cfg, hints)
    try:
        if out is None:
            _print(text)
        else:
            out.write_text(text, encoding="utf-8")
    except OSError as e:
        raise LogError(f"the report cannot be written: {e.strerror}") from None


def _print(text: str) -> None:
    """As UTF-8, whatever the terminal says it takes. Whoever closed the pipe (``| head``) has read
    enough: that is no error. The rest goes nowhere, or Python tries to write it again at exit."""
    if sys.stdout is None:  # closed from the start; ``print`` would say nothing
        raise LogError("the report cannot be written: there is no standard output")
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        print(text, end="", flush=True)
    except OSError as e:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        if not isinstance(e, BrokenPipeError):
            raise


def _is_same(a: Path, b: Path) -> bool:
    try:
        return a.samefile(b)
    except OSError:  # one of them is not there
        return False


if __name__ == "__main__":
    sys.exit(main())
