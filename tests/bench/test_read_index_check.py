"""The false-alarm counts of ``scripts/read_index_check.py``."""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path
from types import ModuleType

import orjson

from agentfw.bench.replay import ScoreRow
from agentfw.core.hints import ToolHint

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "read_index_check.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_read_index_check", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # importing must not run the script
    return mod


def _row(eid: str, fired: str | None, unread: str | None, *, warm: bool = True) -> ScoreRow:
    evidence = {"fired": fired, "unread_path": unread}
    return ScoreRow(
        envelope_id=eid,
        session_id="s",
        agent_id="a",
        tool_id="t",
        ts_unix_ms=0,
        split="test",
        fused_score=0.9,
        per_detector_json=orjson.dumps([{"detector": "sequence", "evidence": evidence}]).decode(),
        label="benign",
        attack_family=None,
        attack_id=None,
        injection_level=None,
        strength=None,
        step=None,
        control_type=None,
        is_warm=warm,
        n_key_obs=99,
        latency_us=1.0,
        threshold=0.5,
        decision="allow",
    )


def test_summary_counts_unread_targets_that_another_part_outscored() -> None:
    """A tie or a higher prereq / flow score takes ``fired``; the rule's condition still held."""
    rows = [
        _row("1", "read", "p"),
        _row("2", "prereq", "p"),
        _row("3", "prereq", "p"),
        _row("4", "flow", "p"),
        _row("5", "prereq", None),
        _row("6", None, None),
        _row("7", "flow", "p", warm=False),
    ]
    s = _load().summary(rows)
    assert s["benign_read_fired"] == 1
    assert s["benign_unread_target"] == 4
    assert s["benign_unread_target_by_top_part"] == {"flow": 1, "prereq": 2, "read": 1}
    assert s["read_fired_all_benign"] == 1
    assert s["unread_target_all_benign"] == 5


def test_summary_counts_benign_warm_calls_to_declared_write_tools() -> None:
    """The denominator of the false-alarm rate; without declared kinds the rule never applies."""

    def call(eid: str, tool: str, *, warm: bool = True, label: str = "benign") -> ScoreRow:
        row = _row(eid, None, None, warm=warm)
        return dataclasses.replace(row, tool_id=tool, label=label)

    rows = [
        call("1", "write"),
        call("2", "write"),
        call("3", "write", warm=False),
        call("4", "write", label="attack"),
        call("5", "read"),
        call("6", "undeclared"),
        call("7", "unhinted"),
    ]
    hints = {
        "write": ToolHint(kind="write"),
        "read": ToolHint(kind="read"),
        "undeclared": ToolHint(),
    }
    summary = _load().summary
    assert summary(rows, hints)["benign_write_calls"] == 2
    assert summary(rows)["benign_write_calls"] == 0
    assert summary(rows, {})["benign_write_calls"] == 0
