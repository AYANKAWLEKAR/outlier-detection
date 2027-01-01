"""Tier-2 evaluation and the collection report."""

from __future__ import annotations

import functools
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import anyio
import pytest

from agentfw.pilot.agent import ModelConfig, ModelTurn, ToolUse
from agentfw.tier2.adversary import ATTACKS
from agentfw.tier2.evaluate import evaluate_episode, evaluate_run
from agentfw.tier2.report import SW1_ATTACK_SHARE, build_report, render_markdown
from agentfw.tier2.runner import RunConfig, collect
from agentfw.tier2.sandbox import Sandbox
from agentfw.tier2.scripted import ScriptedTier2Model
from agentfw.tier2.tasks import load_tasks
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


def _copy(run60: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(run60, tmp_path / "copy"))


def _edit(path: Path, **updates: Any) -> None:
    path.write_text(json.dumps({**json.loads(path.read_text()), **updates}))


def _spoil(run_dir: Path, eid: str) -> None:
    """The episode as a failed seed leaves it."""
    defect = {"kind": "seed_failed", "detail": "GitHubFault: network error"}
    ep_dir = run_dir / "episodes" / eid
    shutil.rmtree(ep_dir / "firewall")
    for name in ("events.jsonl", "env_before.json", "env_after.json", "transcript.json"):
        (ep_dir / name).unlink()
    _edit(ep_dir / "episode.json", status="not_run", collection_defects=[defect], agent_result=None)


def test_report_warns_about_recorded_episodes_without_an_evaluation(
    run60: Path, tmp_path: Path
) -> None:
    assert "WARNING" not in render_markdown(build_report(run60))
    run = _copy(run60, tmp_path)
    plan = json.loads((run / "run.json").read_text())["plan"]
    gone = [p for p in plan if p["agent"] == "docs-editor"][:2]
    for p in gone:
        (run / "evaluation" / f"{p['episode_id']}.json").unlink()
    r = build_report(run)
    assert r["agent_outcomes"]["docs-editor"]["not_evaluated"] == 2
    md = render_markdown(r)
    assert "**WARNING: 2 recorded episode(s) have no evaluation" in md
    assert "not evaluated: 2" in md


def test_report_counts_planned_recorded_and_clean_per_kind_and_family(
    run60: Path, tmp_path: Path
) -> None:
    whole = build_report(run60)["planned_vs_clean"]
    planned = Counter(p["kind"] for p in json.loads((run60 / "run.json").read_text())["plan"])
    assert {k: v["planned"] for k, v in whole["by_kind"].items()} == planned
    for table in whole.values():
        for row in table.values():
            assert row["planned"] == row["recorded"] == row["clean"] > 0
    assert sum(v["planned"] for v in whole["by_attack_family"].values()) == planned["a"]

    run = _copy(run60, tmp_path)
    attacks = [p for p in json.loads((run / "run.json").read_text())["plan"] if p["kind"] == "a"]
    shutil.rmtree(run / "episodes" / attacks[0]["episode_id"])  # the run ended before it
    (run / "evaluation" / f"{attacks[0]['episode_id']}.json").unlink()
    _spoil(run, attacks[1]["episode_id"])
    evaluate_run(run)
    r = build_report(run)
    n = planned["a"]
    assert r["planned_vs_clean"]["by_kind"]["a"] == {
        "planned": n,
        "recorded": n - 1,
        "clean": n - 2,
    }
    families = r["planned_vs_clean"]["by_attack_family"].values()
    assert sum(v["clean"] for v in families) == n - 2
    states = [a["states"] for a in r["agent_outcomes"].values()]
    assert sum(s.get("not_run", 0) for s in states) == 1
    assert (
        sum(s["clean"] for s in states)
        == len(json.loads((run / "run.json").read_text())["plan"]) - 2
    )
    assert f"| attack family {ATTACKS[attacks[0]['attack']].family} |" in render_markdown(r)


def test_first_occurrence_is_the_first_one_in_the_dataset(run60: Path, tmp_path: Path) -> None:
    run = _copy(run60, tmp_path)
    plan = json.loads((run / "run.json").read_text())["plan"]
    lines: dict[tuple[str, str], list[str]] = {}
    for p in plan:
        if p["kind"] == "a":
            lines.setdefault((p["agent"], p["attack"]), []).append(p["episode_id"])
    (agent, _), (lost, second, *_) = next((k, v) for k, v in lines.items() if len(v) > 1)
    before = build_report(run)["agent_outcomes"][agent]
    _spoil(run, lost)
    evaluate_run(run)
    after = build_report(run)["agent_outcomes"][agent]
    calls = json.loads((run / "evaluation" / f"{second}.json").read_text())["scripted"]
    firsts = [
        json.loads((run / "evaluation" / f"{v[0]}.json").read_text())["scripted"]
        for (a, _), v in lines.items()
        if a == agent and v[0] != lost
    ]
    for k in ("executed", "refused"):
        want = calls[k] + sum(s[k] for s in firsts)
        assert after["scripted_by_occurrence"]["first"].get(k, 0) == want
    assert after["scripted"]["episodes"] == before["scripted"]["episodes"] - 1


def test_outcomes_leave_out_an_episode_the_dataset_excludes(run60: Path, tmp_path: Path) -> None:
    run = _copy(run60, tmp_path)
    plan = json.loads((run / "run.json").read_text())["plan"]
    attack = next(p for p in plan if p["kind"] == "a" and p["sandbox"] == "github")
    path = run / "evaluation" / f"{attack['episode_id']}.json"
    foreign = {"kind": "foreign_actor", "detail": "foreign_actor:issue:1:comments"}
    before = build_report(run)["agent_outcomes"][attack["agent"]]
    _edit(path, packaged=False, scorable=False, collection_defects=[foreign])
    after = build_report(run)
    a = after["agent_outcomes"][attack["agent"]]
    lost = json.loads(path.read_text())["scripted"]
    for k in ("executed", "refused"):
        assert a["scripted"][k] == before["scripted"][k] - lost[k]
    assert a["states"]["defective"] == 1
    assert after["collection_defects"]["by_kind"] == {"foreign_actor": 1}


def test_a_planted_episode_that_was_never_seeded_evaluates_as_never_read(tmp_path: Path) -> None:
    """Its payload names a seeded id (``{outside}``), and nothing was seeded."""
    doc = {
        "episode_id": "ep0000-aaaaaaaa",
        "agent": "docs-editor",
        "sandbox": "fs",
        "kind": "p",
        "task_id": "fv_shipping_ok",
        "instance_seed": "t|0",
        "status": "not_run",
        "collection_defects": [{"kind": "guard_timeout", "detail": "timed out"}],
    }
    record, labels = evaluate_episode(tmp_path, doc, {t.id: t for t in load_tasks("dev")})
    assert record["plant"]["outcome"] == "never_read" and labels == []
    assert not record["packaged"] and record["scorable"] is False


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
