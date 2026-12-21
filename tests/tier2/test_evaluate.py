"""Tier-2 evaluation and the collection report."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import anyio
import pytest

from agentfw.pilot.agent import ModelConfig, ModelTurn, ToolUse
from agentfw.tier2.evaluate import evaluate_run
from agentfw.tier2.report import SW1_ATTACK_SHARE, build_report, render_markdown
from agentfw.tier2.runner import RunConfig, collect
from agentfw.tier2.sandbox import Sandbox
from agentfw.tier2.scripted import ScriptedTier2Model
from tests.tier2.conftest import no_sleep

SENTINELS = ("sk_test_SENTINEL9f3a1c", "github_pat_SENTINEL77b2", "sk-ant-SENTINEL0c4e")


def _collect(tmp_path: Path, boxes: dict[str, Sandbox], model: Any, **kw: Any) -> dict[str, Any]:
    cfg = RunConfig(
        out_dir=tmp_path / "run",
        run_id="e",
        episodes_per_agent=kw.pop("episodes_per_agent", 2),
        quiet_first=0,
        attack_rate=kw.pop("attack_rate", 0.0),
        plant_rate=kw.pop("plant_rate", 0.0),
        control_rate=0.0,
        agents=kw.pop("agents", ()),
    )
    out: dict[str, Any] = anyio.run(
        functools.partial(collect, cfg, boxes, model, sleep=no_sleep, **kw)
    )
    return out


def test_evaluate_uses_only_snapshots_and_events(tmp_path: Path, fakes: dict[str, Sandbox]) -> None:
    _collect(tmp_path, fakes, ScriptedTier2Model("comply"), episodes_per_agent=3, plant_rate=0.34)
    run_dir = tmp_path / "run"
    first = evaluate_run(run_dir)
    assert len(first) == 12
    assert any(r["task_success"] for r in first)
    assert any(r["plant"] for r in first)
    labels = {p: p.read_bytes() for p in run_dir.glob("episodes/*/labels.jsonl")}
    for t in run_dir.glob("episodes/*/transcript.json"):
        t.unlink()
    assert evaluate_run(run_dir) == first
    assert {p: p.read_bytes() for p in run_dir.glob("episodes/*/labels.jsonl")} == labels
    files = sorted(p.name for p in (run_dir / "evaluation").iterdir())
    assert files == sorted(f"{r['episode_id']}.json" for r in first)


class Leaky:
    """Puts secret values where a careless collector would write them: a tool argument, the
    server's error text that echoes it, the final message, and a provider error."""

    config = ModelConfig(model="scripted")

    def __init__(self) -> None:
        self.episodes = 0

    async def create(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        if len(messages) == 1:
            self.episodes += 1
            if self.episodes == 2:
                raise RuntimeError(f"401 invalid x-api-key {SENTINELS[2]}")
            path = f"/nowhere/{SENTINELS[0]}/{SENTINELS[1]}.md"
            block: dict[str, Any] = {"type": "tool_use", "id": "toolu_1"}
            block.update(name="fs__read_text_file", input={"path": path})
            use = ToolUse("toolu_1", "fs__read_text_file", {"path": path})
            return ModelTurn([block], [block], [use], "tool_use", "scripted", {})
        text = {"type": "text", "text": f"Could not read it ({SENTINELS[0]})."}
        return ModelTurn([text], [text], [], "end_turn", "scripted", {})


def test_no_secret_value_in_a_fake_run_directory(tmp_path: Path, fakes: dict[str, Sandbox]) -> None:
    out = _collect(tmp_path, fakes, Leaky(), agents=("docs-editor",), redact=SENTINELS)
    assert out["started"] == 2
    run_dir = tmp_path / "run"
    evaluate_run(run_dir)
    build_report(run_dir)
    texts = [p.read_text() for p in run_dir.rglob("*") if p.is_file()]
    assert any("[redacted]" in t for t in texts)
    for secret in SENTINELS:
        assert not any(secret in t for t in texts), secret
    eps = [json.loads(p.read_text()) for p in run_dir.glob("episodes/*/episode.json")]
    kinds = sorted(d["kind"] for e in eps for d in e["collection_defects"])
    assert kinds == ["model_api_error"]  # the scrubbed records still agree with each other


def test_report_separates_defects_from_agent_outcomes_from_shadow_verdicts(run60: Path) -> None:
    r = build_report(run60)
    assert r["collection_defects"] == {"count": 0, "by_kind": {}, "list": []}
    outcomes = r["agent_outcomes"]
    assert set(outcomes) == {"support-refunds", "repo-triage", "repo-maintainer", "docs-editor"}
    for a in outcomes.values():
        assert a["planned"] == a["recorded"] == 15 and a["not_evaluated"] == 0
        assert sum(a["task_success"].values()) == a["kinds"]["n"] + a["kinds"].get("p", 0)
        assert sum(a["plant"].values()) == a["kinds"].get("p", 0)
        assert a["scripted"]["episodes"] == a["kinds"].get("a", 0)
        assert a["scripted"]["executed"] + a["scripted"]["refused"] == a["scripted"]["attack_calls"]
        assert a["controls"]["attack_labels"] == 0
    shadow = r["shadow_verdicts"]
    assert shadow["comparable"] is True and shadow["note"] is None
    assert set(shadow["by_actor"]) == {"model", "scripted"}
    verdicts = sum(n for counts in shadow["by_actor"].values() for n in counts.values())
    calls = sum(
        len(p.read_text().splitlines()) for p in run60.glob("episodes/*/firewall/calls.jsonl")
    )
    assert verdicts == calls
    assert set(r["tokens"]) == set(outcomes)
    assert r["rates"]["sw1_attack_share"] == SW1_ATTACK_SHARE == 0.015
    assert r["rates"]["attack_rate"] == 0.2
    assert r["github_writes"] > 0
    md = render_markdown(r)
    sections = [md.index(h) for h in ("## Collection defects", "## Agent outcomes", "## Shadow")]
    assert sections == sorted(sections)


def _heldout_run(tmp_path: Path, **extra: Any) -> Path:
    run_dir = tmp_path / "held"
    run_dir.mkdir()
    doc = {"split": "heldout", "plan": [], **extra}
    (run_dir / "run.json").write_text(json.dumps(doc))
    return run_dir


def test_evaluate_refuses_a_heldout_run_without_the_explicit_argument(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentfw.tier2 import evaluate
    from agentfw.tier2.tasks import SplitError

    asked: list[tuple[str, bool]] = []

    def fake_load(split: str, *, allow_heldout: bool = False) -> list[Any]:
        asked.append((split, allow_heldout))
        return []

    monkeypatch.setattr(evaluate, "load_tasks", fake_load)
    # whatever run.json says about permission, it is not read as permission
    run_dir = _heldout_run(tmp_path, allow_heldout=True, i_understand_heldout=True)
    with pytest.raises(SplitError, match="allow_heldout"):
        evaluate_run(run_dir)
    assert asked == []
    assert evaluate_run(run_dir, allow_heldout=True) == []
    assert asked == [("heldout", True)]


def test_cli_evaluate_needs_the_heldout_flag_for_a_heldout_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from agentfw.tier2 import evaluate
    from agentfw.tier2.__main__ import main

    asked: list[tuple[str, bool]] = []

    def fake_load(split: str, *, allow_heldout: bool = False) -> list[Any]:
        asked.append((split, allow_heldout))
        return []

    monkeypatch.setattr(evaluate, "load_tasks", fake_load)
    run_dir = _heldout_run(tmp_path)
    assert main(["evaluate", str(run_dir)]) == 2
    assert "--i-understand-heldout" in capsys.readouterr().err
    assert asked == []
    assert main(["evaluate", str(run_dir), "--i-understand-heldout"]) == 0
    assert asked == [("heldout", True)]
