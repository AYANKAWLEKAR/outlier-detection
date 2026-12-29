"""The sample log is what somebody tries first."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

import pytest

from agentfw.cli import FORMAT, main
from agentfw.core.config import EngineConfig
from agentfw.replay_log.report import SAYS
from tests.replay_log.logs import call, read, section

ROOT: Final = Path(__file__).parents[2]
EXAMPLES: Final = ROOT / "examples"


def test_the_report_of_the_sample(capsys: pytest.CaptureFixture[str]) -> None:
    log, tools = EXAMPLES / "sample-log.jsonl", EXAMPLES / "sample-tools.json"
    assert log.stat().st_size < 250_000
    assert main(["replay", str(log), "--tools", str(tools)]) == 0
    text = capsys.readouterr().out
    assert "902 calls, 230 sessions, 2 agents, 2025-03-03 to 2025-03-08" in text
    limits = section(text, "What this log cannot show")
    assert "covers 6 days" in limits and "left out" not in limits and "nothing says" not in limits
    learned = section(text, "What it learned")
    assert "| `support-refunds` | 795 | 217 | 6 | no |" in learned
    assert "| `outreach` | 107 | 13 | 1 | yes |" in learned
    assert "- The `charge_id` of `stripe.create_refund` was looked up earlier in" in learned
    assert "`stripe.create_refund` comes after `stripe.retrieve_charge`, at most 4 calls" in learned
    late, early = section(text, "What it would have stopped or asked about").split("\n\nAmong ")
    assert "1. `support-refunds`, `stripe.create_refund`: `stripe.retrieve_charge` was not" in late
    assert re.search(r"value of `charge_id` was not looked up .* 1 blocked, .* line 513\.", late)
    assert "`outreach`" not in late and "`outreach`, `mail.send_email`" in early
    assert "14 of them were learned as normal, first at line 684." in early
    assert re.findall(r"`(docs/[^`]+)`", text) == ["docs/replay-report.md"]


def test_the_guide_has_a_line_for_each_reason_as_the_report_words_it() -> None:
    guide = (ROOT / "docs" / "replay-report.md").read_text()
    steps = f"{EngineConfig().k_prior_tools} calls"
    for words in SAYS.values():
        assert f"\n| {words.format(argument='`X`', tool='`T`', steps=steps)} | " in guide


def test_the_line_in_the_help_can_be_used(tmp_path: Path) -> None:
    (line,) = [x for x in FORMAT.splitlines() if x.lstrip().startswith('{"ts"')]
    log = read(tmp_path, line, call())
    assert log.left_out == {} and log.answered == log.with_ids == 1
