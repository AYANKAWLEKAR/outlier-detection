"""The sample log is what somebody tries first."""

from __future__ import annotations

import re
import runpy
import shutil
from pathlib import Path
from typing import Final

import pytest

from agentfw.cli import FORMAT, main
from agentfw.core.by_session import SESSIONS_MAX, SESSIONS_MIN
from agentfw.core.config import profile_config
from agentfw.core.detectors.first_time import ASKED_MAX
from agentfw.core.detectors.novelty import _FRESH_TIMES, FRESH_DAYS
from agentfw.core.detectors.sequence import _FIRST_MIN, _RULE_MIN
from agentfw.core.read_index import MAX_TOOLS, MAX_VALUES
from agentfw.core.response import MAX_IDS
from agentfw.core.trajectory.decide import ask_early_line
from agentfw.replay_log.report import SAYS
from tests.replay_log.logs import LEARNING, call, read, section

ROOT: Final = Path(__file__).parents[2]
EXAMPLES: Final = ROOT / "examples"
GUIDE: Final = (ROOT / "docs" / "replay-report.md").read_text()
HOLD: Final = profile_config("hold-fixed")
IN_WORDS: Final = {0.5: "half", 3: "three", 7: "seven", 10: "ten"}


def test_the_report_of_the_sample(capsys: pytest.CaptureFixture[str]) -> None:
    """Every part of it has something to show."""
    log, tools = EXAMPLES / "sample-log.jsonl", EXAMPLES / "sample-tools.json"
    assert log.stat().st_size < 250_000
    assert main(["replay", str(log), "--tools", str(tools)]) == 0
    text = capsys.readouterr().out
    assert "896 calls, 248 sessions, 2 agents, 2025-03-03 to 2025-03-08" in text
    limits = section(text, "What this log cannot show")
    assert "covers 6 days" in limits and "left out" not in limits and "nothing says" not in limits
    learned = section(text, "What it learned")
    assert "| `support-refunds` | 850 | 240 | 6 | no |" in learned
    assert "| `outreach` | 46 | 8 | 1 | yes |" in learned
    assert "- The `charge_id` of `stripe.create_refund` was looked up earlier in" in learned
    assert "`stripe.create_refund` comes after `stripe.retrieve_charge`, at most 4 calls" in learned
    late, early = section(text, "What it would have stopped or asked about").split(
        f"\n\n{LEARNING}"
    )
    assert re.search(r"1\. .* value of `charge_id` was not looked up .* 1 blocked, .* 771\.", late)
    assert "3. `support-refunds`, `stripe.create_refund`: no call of `stripe.retrieve_ch" in late
    assert "`mail.send_email`: the mail domain in `to[]` is not one of the usual ones. 2" in late
    asked = r"`zendesk.add_comment`: this tool is new to the agent. 0 blocked, 6 sent .* line 548\."
    assert re.search(asked + " 1 of them was learned as normal, at line 704", late)
    assert "`stripe.create_refund`: no call of `stripe.retrieve_charge` ran before it" in early
    assert "- `support-refunds`: the tool `slack.post_message` (line 550)" in text
    assert re.findall(r"`(docs/[^`]+)`", text) == ["docs/replay-report.md"]


def test_the_sample_is_what_its_script_makes(tmp_path: Path) -> None:
    """Byte for byte. The script writes next to its own folder."""
    script = tmp_path / "scripts" / "make_sample_log.py"
    for folder in (script.parent, tmp_path / "examples"):
        folder.mkdir()
    shutil.copy(ROOT / "scripts" / script.name, script)
    runpy.run_path(str(script))
    for made in (tmp_path / "examples").iterdir():
        assert made.read_bytes() == (EXAMPLES / made.name).read_bytes()
    assert {x.name for x in (tmp_path / "examples").iterdir()} == {
        x.name for x in EXAMPLES.iterdir()
    }


def test_the_guide_has_a_line_for_each_reason_as_the_report_words_it() -> None:
    names = {"argument": "`X`", "tool": "`T`", "ran": " that ran"}
    for words in SAYS.values():
        row = words.format(steps=HOLD.k_prior_tools, most=ASKED_MAX, **names)
        assert f"\n| {row} | " in GUIDE


def test_the_numbers_in_the_guide_are_those_of_the_engine() -> None:
    """Each is written out, so a changed setting would leave a wrong sentence behind."""
    c, top = HOLD, HOLD.cal_fixed
    assert top is not None and c.prereq_rate == c.gate_flow_rate
    ask, soon, minutes = top - c.cal_delta, ask_early_line(c), IN_WORDS[c.vel_short_min]
    many = f"more than {1 - ask:.0%} of the latest {SESSIONS_MAX} sessions, and at least"
    three = IN_WORDS[c.hold_min_sessions]
    for words in (
        f"where it comes first at least {c.gate_flow_rate:.0%} of the time, then what is most",
        f"at least {c.prereq_rate:.0%} of those calls, counted over at least {c.prereq_min_n}, or",
        f"in at least {top:.0%} of at least {c.flow_min_obs} sessions. Said",
        f"at least {c.gate_flow_rate:.0%} of the sessions, counted over at least {c.prereq_min_n}",
        f"at least {IN_WORDS[_RULE_MIN]} of the sessions, counted over at least {c.flow_min_obs}",
        f"first less than {IN_WORDS[_RULE_MIN]} of the time is not listed",
        f"fewer than {c.flow_min_obs} cases of a look-up, or fewer than {c.prereq_min_n} of a read",
        f"This takes {top:.0%} of at least {c.flow_min_obs} sessions",
        f"among the {c.k_prior_tools} calls before this tool, or nearly all",
        f"What the first {IN_WORDS[SESSIONS_MIN]} sessions brought does not count there",
        f"where {many} {three}, brought one",
        f"or of the latest {SESSIONS_MAX} sessions, if it was {three} or more. What",
        f"such a text, and of the latest {SESSIONS_MAX} sessions, if it was {three} or more",
        f"bring one, or of the latest {SESSIONS_MAX} sessions, if it is {three} or more",
        f"is new again once {c.novelty_lru:,} others have been used after it",
        f"the first {MAX_IDS} ids are read",
        f"holds an id that was looked up, and at least {c.gate_flow_rate:.0%} of the time one",
        f"If these two came up fewer than {c.trans_min_ctx} times",
        f"At most {1 - ask:.0%} of the latest calls with `X` brought such a text",
        f"{c.freetext_min_len} characters or more, where no text as long",
        f"Of texts of {c.freetext_min_len} characters or more",
        f"Only the first {ASKED_MAX} by name are looked at one by one",
        f"more than {IN_WORDS[_FRESH_TIMES]} times as many new values",
        f"any of the last {IN_WORDS[FRESH_DAYS]} days",
        f"the values of the first {IN_WORDS[c.type_min_obs]} calls with `X`",
        f"Counted over {minutes} minutes",
        f"added up over {minutes} minutes",
        f"or fewer than {c.type_min_obs + c.novelty_full_n} times",
        f"fewer than {c.type_min_obs + c.novelty_full_n} times;",
        f"once there are {_FIRST_MIN} of them",
        f"from {top:.0%} on it is blocked, from {ask:.0%} on",
        f"(from {soon:.0%} on while the tool is new to the agent)",
        f"`strict` blocks from {c.gate_flow_rate:.0%} on",
        f"(`hold-fixed` blocks the first from {top:.0%} on",
        f"in its first {IN_WORDS[c.type_min_obs]} calls is not listed one by one",
        f"is missing that comes first at least {c.gate_flow_rate:.0%} of the time",
        f"for about the first {c.hold_warm_n} calls",
        f"Once the firewall knows the agent none of that is learned: it takes {three}",
        f"in {IN_WORDS[c.hold_min_sessions]} sessions and on {IN_WORDS[c.hold_min_days]} days",
        f"in at least {c.hold_min_share:.0%} of the agent's sessions",
        f"about one of {c.freetext_min_len} characters or more every time",
        f"more than {1 - ask:.0%} of the latest calls",
        f"where that is done first at least {c.gate_flow_rate:.0%} of the time",
        f"With more than {MAX_VALUES:,} different values or {MAX_TOOLS} tools in a session",
        f"a session with more than {MAX_VALUES:,} different values or {MAX_TOOLS} tools",
        f"Once {IN_WORDS[c.type_min_obs]} calls have each brought it an id",
    ):
        assert words.replace("%", " %") in GUIDE, words


def test_the_line_in_the_help_can_be_used(tmp_path: Path) -> None:
    (line,) = [x for x in FORMAT.splitlines() if x.lstrip().startswith('{"ts"')]
    log = read(tmp_path, line, call())
    assert log.left_out == {} and log.answered == log.with_ids == 1
