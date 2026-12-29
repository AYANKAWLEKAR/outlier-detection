"""The ``agentfw`` command. ``agentfw replay LOG.jsonl``: what the firewall would have said about a
log of an agent's tool calls. Offline: nothing is stopped and nothing is sent anywhere."""

from __future__ import annotations

import argparse
import logging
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
  session       needed  one run of the agent (text or number)
  agent         needed  the kind of agent, not the run
  tool          needed  the tool's name, always spelled the same way: mcp__github__create_issue,
                        github/create_issue, github.create_issue or Bash
  args          needed  the arguments, a JSON object, whole: not cut, redacted or hashed
  ok                    false when the call failed
  refused               true when the call did not run (somebody or something stopped it)
  result                what the tool returned: JSON, a text that is JSON, or an MCP answer with
                        such a text. The ids in it and the number of records are read, the rest
                        is dropped at once
  result_ids            in place of result: the list of the ids in it
  result_items          in place of result: the number of records in it
  id                    the call's own id: the same one again in a session is counted once

  {"ts": "2025-03-03T09:00:00Z", "session": "run-1", "agent": "support", \
"tool": "crm.get_case", "args": {"case": 17}, "result": {"customer": "cus_00000001"}}

  An id in a result is read where it is a whole value in one of these forms: cus_00000001 (up to 6
  letters, "_", 8 or more letters or digits), INV-000001 (up to 4 capitals, "-", 6 or more
  digits), a UUID, a mail address, a Salesforce id. None is read out of a longer text. Ids in
  another form can be given in result_ids, as text. The report says if no look-up rule was formed;
  ids that are plain numbers never lead to one.

  A line that cannot be used is left out and counted, with its number and the reason. The log is
  refused when fewer than half of its lines can be used. The lines are sorted by ts; those with
  the same time stay in the order of the file.

the tools file: the answer to an MCP tools/list request, {"tools": [...]} or the list alone.
  annotations.readOnlyHint says whether a tool reads (true) or writes (false). With several
  servers, join their lists and put the server's name before each tool's: "github.create_issue".

the report: Markdown. It never holds an argument's value, a result, a session name or an id. Names
  of agents, tools and arguments are shown as the log has them where they look like names: read
  them through before you pass the report on.

exit code: 0 the report was written; 2 the log or the tools file was refused, and a line on
standard error says why.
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
        "same keeps coming back (some at once, while an agent or a tool is new); strict: also "
        "blocks a change of what nobody looked up, and never learns it (needs --tools); default: "
        "the engine without a profile, which learns every call that ran and takes an id for "
        "looked up even if the call that named it was refused or failed",
    )
    r.add_argument("--out", type=Path, metavar="report.md", help="without it: standard output")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.getLogger("agentfw").addHandler(logging.NullHandler())  # the report says what matters
    try:
        _replay(args.log, args.tools, args.profile, args.out)
    except LogError as e:
        print(f"agentfw: {e}", file=sys.stderr)
        return 2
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
    if out is None:
        print(text, end="")
        return
    try:
        out.write_text(text, encoding="utf-8")
    except OSError as e:
        raise LogError(f"the report cannot be written: {e.strerror}") from None


def _is_same(a: Path, b: Path) -> bool:
    try:
        return a.samefile(b)
    except OSError:  # one of them is not there
        return False


if __name__ == "__main__":
    sys.exit(main())
