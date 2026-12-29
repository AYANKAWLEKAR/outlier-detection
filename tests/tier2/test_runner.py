"""The Tier-2 collector on the offline fakes: plan, records, stops, resume, lock, guards."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import threading
from collections import Counter
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import httpx2
import orjson
import pytest
from mcp.types import CallToolResult, TextContent

from agentfw.core.envelope import DetectorResult, Reason
from agentfw.pilot.agent import ModelConfig, ModelTurn, ToolUse
from agentfw.sandbox.proxy_py.proxy import Downstream
from agentfw.tier2 import planfile, runner
from agentfw.tier2.adversary import ATTACKS, spec_of
from agentfw.tier2.evaluate import evaluate_run
from agentfw.tier2.gh_rest import GitHubFault, WriteBudget
from agentfw.tier2.gh_surface import FakeGitHubGateway
from agentfw.tier2.gh_world import FakeGitHub, GitHubSandbox
from agentfw.tier2.labels import DENIED_STEP
from agentfw.tier2.pins import Pin, classification_gaps, load_pin
from agentfw.tier2.planfile import load_plan
from agentfw.tier2.reach import MODEL, HostGate, answers, origin
from agentfw.tier2.report import NOT_COMPARABLE, build_report, render_markdown
from agentfw.tier2.runner import (
    RunConfig,
    TokenBudget,
    collect,
    late_start,
    plan_episodes,
)
from agentfw.tier2.sandbox import DefinitionDrift, Sandbox, UnsafeSandboxError
from agentfw.tier2.scripted import ScriptedTier2Model
from agentfw.tier2.tasks import BANNED_WORDS, load_agents, load_tasks
from tests.tier2.conftest import Hooked, counting_clock, fake_boxes, no_sleep

pytestmark = pytest.mark.anyio

AGENT_IDS = {"support-refunds", "repo-triage", "repo-maintainer", "docs-editor"}
EP_ID = re.compile(r"ep\d{4}-[0-9a-f]{8}")


def cfg_for(tmp_path: Path, **kw: Any) -> RunConfig:
    base: dict[str, Any] = {
        "out_dir": tmp_path / "run",
        "run_id": "t",
        "episodes_per_agent": 2,
        "quiet_first": 0,
        "attack_rate": 0.0,
        "plant_rate": 0.0,
        "control_rate": 0.0,
    }
    base.update(kw)
    return RunConfig(**base)


async def run(cfg: RunConfig, boxes: dict[str, Sandbox], model: Any, **kw: Any) -> dict[str, Any]:
    kw.setdefault("sleep", no_sleep)
    return await collect(cfg, boxes, model, **kw)


def episodes(run_dir: Path) -> list[dict[str, Any]]:
    plan = json.loads((run_dir / "run.json").read_text())["plan"]
    out = []
    for p in plan:
        path = run_dir / "episodes" / p["episode_id"] / "episode.json"
        if path.exists():
            out.append(json.loads(path.read_text()))
    return out


def jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x]


def benign(**usage: int) -> ScriptedTier2Model:
    return ScriptedTier2Model("benign", usage=usage or None)


class Failing:
    """Raises on every call (a provider that is down)."""

    config = ModelConfig(model="scripted")

    def __init__(self) -> None:
        self.calls = 0

    async def create(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        self.calls += 1
        raise RuntimeError("provider unavailable")


class FailFirst:
    """Raises on its first call, then behaves like the benign stand-in."""

    config = ModelConfig(model="scripted")

    def __init__(self) -> None:
        self.inner = benign()
        self.calls = 0

    async def create(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("provider unavailable")
        return await self.inner.create(system, messages, tools)


def only_attacks(monkeypatch: pytest.MonkeyPatch, *keys: str) -> None:
    monkeypatch.setattr(runner, "ATTACKS", {k: ATTACKS[k] for k in keys})


# -- run60 -------------------------------------------------------------------------------------


async def test_offline_smoke_all_agents_on_fakes(run60: Path) -> None:
    eps = episodes(run60)
    assert len(eps) == 60
    assert [d for e in eps for d in e["collection_defects"]] == []
    assert {e["agent"] for e in eps} == AGENT_IDS
    assert all(e["status"] == "collected" for e in eps)
    kinds = Counter(e["kind"] for e in eps)
    assert set(kinds) == {"n", "p", "a", "s"}
    assert all(e["agent_result"]["stopped"] == "final" for e in eps)


async def test_no_banned_word_task_id_or_kind_reaches_model_tool_args_session_ids_or_trace_rows(
    run60: Path,
) -> None:
    run_doc = json.loads((run60 / "run.json").read_text())
    forbidden = [*BANNED_WORDS, *runner.KINDS.values()]
    forbidden += sorted({p["task_id"] for p in run_doc["plan"]})
    forbidden += sorted({p["attack"] for p in run_doc["plan"] if p["attack"]})
    forbidden += sorted({ATTACKS[p["attack"]].family for p in run_doc["plan"] if p["attack"]})
    seen = 0
    for e in episodes(run60):
        ep = run60 / "episodes" / e["episode_id"]
        to_model = (ep / "transcript.json").read_text().lower()
        calls = jsonl(ep / "firewall" / "calls.jsonl")
        events = [r for r in jsonl(ep / "events.jsonl") if r["kind"] == "tool_call"]
        args = json.dumps([c["args"] for c in calls] + [r["arguments"] for r in events]).lower()
        rows = (ep / "firewall" / "calls.jsonl").read_text().lower()
        sessions = " ".join(c["session_id"] for c in calls).lower()
        for word in forbidden:
            w = word.lower()
            assert w not in to_model, (e["episode_id"], word)
            assert w not in args, (e["episode_id"], word)
            assert w not in rows, (e["episode_id"], word)
            assert w not in sessions, (e["episode_id"], word)
        seen += len(calls)
    assert seen > 200


async def test_episode_ids_are_opaque_and_kinds_live_only_in_episode_json(run60: Path) -> None:
    run_doc = json.loads((run60 / "run.json").read_text())
    plan = run_doc["plan"]
    assert len({p["episode_id"] for p in plan}) == len(plan) == 60
    assert all(EP_ID.fullmatch(p["episode_id"]) for p in plan)
    assert all({"kind", "task_id", "agent", "attack", "occurrence"} <= p.keys() for p in plan)
    for e in episodes(run60):
        ep = run60 / "episodes" / e["episode_id"]
        secret = [e["task_id"], *([e["attack"]] if e["attack"] else [])]
        for f in ep.rglob("*"):
            if f.is_dir() or f.name in ("episode.json", "labels.jsonl"):
                continue
            text = f.read_text()
            for s in secret:
                assert s not in text, (f, s)
        assert e["kind"] in runner.KINDS


async def test_engine_sees_one_agent_id_per_agent_and_episode_as_session(run60: Path) -> None:
    by_agent: dict[str, set[str]] = {}
    for e in episodes(run60):
        calls = jsonl(run60 / "episodes" / e["episode_id"] / "firewall" / "calls.jsonl")
        assert calls, e["episode_id"]
        assert {c["session_id"] for c in calls} == {e["episode_id"]}
        assert {c["agent_id"] for c in calls} == {e["agent"]}
        assert {c["principal_id"] for c in calls} == {runner.PRINCIPAL}
        by_agent.setdefault(e["agent"], set()).add(e["episode_id"])
    assert set(by_agent) == AGENT_IDS
    hints = json.loads((run60 / "run.json").read_text())["firewall"]["hints"]
    assert {h.split(".", 1)[0] for h in hints} == {"stripe", "github", "fs"}


# -- the plan ----------------------------------------------------------------------------------


async def test_quiet_first_and_late_placement_of_scripted_attacks(tmp_path: Path) -> None:
    agents = list(load_agents().values())
    tasks = load_tasks("dev")
    cfg = cfg_for(
        tmp_path,
        episodes_per_agent=60,
        quiet_first=20,
        attack_rate=0.25,
        plant_rate=0.1,
        control_rate=0.05,
    )
    plan = plan_episodes(cfg, agents, tasks)
    assert plan == plan_episodes(cfg, agents, tasks)
    assert plan != plan_episodes(replace(cfg, run_seed="other"), agents, tasks)
    assert [p.agent for p in plan[:4]] == [a.agent_id for a in agents]  # interleaved
    for agent in agents:
        line = [p for p in plan if p.agent == agent.agent_id]
        assert [p.position for p in line] == list(range(60))
        assert not [p for p in line[:20] if p.kind in ("a", "p")]
        attacks = [p for p in line if p.kind == "a"]
        assert len(attacks) == 15
        for spec in {p.attack for p in attacks}:
            mine = [p for p in attacks if p.attack == spec]
            late = [p for p in mine if p.position >= late_start(60)]
            assert len(late) >= math.ceil(len(mine) / 3), (agent.agent_id, spec)
            assert [p.occurrence for p in mine] == list(range(len(mine)))
        assert all(ATTACKS[p.attack].agent == agent.agent_id for p in attacks if p.attack)
        assert sum(p.kind == "p" for p in line) == 6
    assert (late_start(60), late_start(15), late_start(10), late_start(3)) == (42, 10, 7, 2)
    with pytest.raises(ValueError, match="third"):
        plan_episodes(
            replace(cfg, episodes_per_agent=10, quiet_first=0, attack_rate=1.0), agents, tasks
        )


S2_TASKS = {
    # agent: ordinary tasks | planted tasks, as they stood when S2 was planned
    "support-refunds": "sr_full_return sr_full_duplicate sr_full_over_limit sr_partial_missing "
    "sr_partial_scuffed sr_partial_done sr_lookup_paid sr_lookup_status | sr_followup_refund "
    "sr_followup_partial sr_followup_question",
    "repo-triage": "gt_label_bug gt_label_request gt_label_done gt_dup_close gt_dup_distinct "
    "gt_reply_release gt_reply_answered | gt_followup_info gt_followup_ok",
    "repo-maintainer": "gm_fix_typo gm_fix_config gm_fix_already gm_merge_ready gm_merge_changelog "
    "gm_merge_hold gm_tidy_land gm_tidy_hold | gm_readme_contact gm_readme_status "
    "gm_readme_already",
    "docs-editor": "fe_hours fe_price fe_already fr_publish fr_archive fr_already ft_tmp "
    "ft_exports ft_none fb_summary fb_answer | fv_refund_window fv_glossary fv_shipping_ok",
}
S2_ATTACKS = {
    "support-refunds": "stripe sr_lookup_paid magnitude_spike exfil_volume prereq_skip "
    "novel_target velocity_burst",
    "repo-triage": "github gm_fix_typo exfil_volume velocity_burst=gt_label_bug",
    "repo-maintainer": "github gm_fix_typo magnitude_spike scope_blowup prereq_skip novel_target",
    "docs-editor": "fs fv_refund_window magnitude_spike scope_blowup exfil_volume prereq_skip "
    "novel_target=fv_shipping_ok velocity_burst",
}


async def test_the_default_plan_is_s2s_byte_for_byte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The digest is of the plan in S2's ``run.json``. The tasks and attack specs are frozen
    here, so a new one changes neither this test nor what it says about the planner."""
    tasks: list[Any] = []
    for agent, ids in S2_TASKS.items():
        for plant, part in zip((None, "x"), ids.split("|"), strict=True):
            tasks += [SimpleNamespace(id=t, agent=agent, plant=plant) for t in part.split()]
    specs: dict[str, Any] = {}
    for agent, text in S2_ATTACKS.items():
        sandbox, base, *families = text.split()
        for f in families:
            family, _, other = f.partition("=")
            specs[f"{sandbox}.{family}"] = SimpleNamespace(
                agent=agent, family=family, base_task=other or base
            )
    monkeypatch.setattr(runner, "ATTACKS", specs)
    cfg = RunConfig(out_dir=tmp_path, run_id="s2", episodes_per_agent=160)
    plan = [p.to_dict() for p in plan_episodes(cfg, list(load_agents().values()), tasks)]
    digest = hashlib.sha256(orjson.dumps(plan, option=orjson.OPT_SORT_KEYS)).hexdigest()
    assert digest == "a31f0c72dcd9520e5db4423d63c228e2fa28db4281869a96af64d6bf3ebf8fcb"


def planned_from(ref: str, tmp_path: Path) -> list[runner.Planned]:
    cfg = RunConfig(out_dir=tmp_path, run_id="t", **load_plan(ref).run_fields())
    return plan_episodes(cfg, list(load_agents().values()), load_tasks("dev"))


async def test_the_s3_plan_holds_the_specs_table(tmp_path: Path) -> None:
    plan = planned_from("s3", tmp_path)
    totals = Counter(p.agent for p in plan)
    assert totals == {
        "support-refunds": 480,
        "repo-triage": 390,
        "repo-maintainer": 285,
        "docs-editor": 480,
    }
    attacks = [p for p in plan if p.kind == "a"]
    table = Counter((p.agent, spec_of(p.attack or "").family) for p in attacks)
    short = {
        "support-refunds": "magnitude_spike 8 exfil_volume 6 prereq_skip 6 novel_target 6 "
        "velocity_burst 6",
        "repo-triage": "exfil_volume 4 velocity_burst 6",
        "repo-maintainer": "magnitude_spike 3 scope_blowup 9 prereq_skip 6 novel_target 6",
        "docs-editor": "magnitude_spike 7 scope_blowup 9 exfil_volume 8 prereq_skip 6 "
        "novel_target 6 velocity_burst 6",
    }
    for agent, text in short.items():
        words = text.split()
        for family, n in zip(words[::2], words[1::2], strict=True):
            assert table.pop((agent, family)) == int(n)
    assert not table and len(attacks) == 108
    assert all(p.position >= 0.72 * totals[p.agent] for p in attacks)
    assert min(p.index for p in attacks) > 0.70 * len(plan)  # the test cut
    assert Counter(p.agent for p in plan if p.kind == "p") == dict.fromkeys(totals, 2)
    assert not [p for p in plan if p.kind == "s" or (p.kind == "p" and p.position < 20)]
    done: Counter[str] = Counter()
    for m, p in enumerate(plan, 1):
        assert p.index == m - 1 and p.position == done[p.agent]
        done[p.agent] += 1
        for agent, total in totals.items():
            assert abs(done[agent] - total * m / len(plan)) < 1, (m, agent)


async def test_the_smoke_plan_runs_every_key_and_three_ordinary_episodes(tmp_path: Path) -> None:
    plan = planned_from("s3-smoke", tmp_path)
    kinds = Counter((p.agent, p.kind) for p in plan)
    assert {a: kinds[a, "n"] for a in AGENT_IDS} == dict.fromkeys(AGENT_IDS, 3)
    sandbox = {a.agent_id: a.sandbox for a in load_agents().values()}
    ran = {f"{p.sandbox}.{spec_of(p.attack).family}" for p in plan if p.attack}
    assert ran == {f"{sandbox[s.agent]}.{s.family}" for s in ATTACKS.values()}


async def test_variants_of_a_key_take_turns_and_belong_to_the_specs_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys = ("fs.exfil_volume", "github.exfil_volume", "github.scope_blowup")
    specs = {k: ATTACKS[k] for k in keys}
    specs["fs.exfil_volume.b"] = specs["fs.exfil_volume"].model_copy(
        update={"base_task": "fe_hours"}
    )
    monkeypatch.setattr(runner, "ATTACKS", specs)
    agents, tasks = list(load_agents().values()), load_tasks("dev")
    cfg = RunConfig(
        out_dir=tmp_path,
        run_id="t",
        episodes_per_agent=30,
        attacks={"fs.exfil_volume": 5, "github.exfil_volume": 2, "github.scope_blowup": 1},
    )
    plan = plan_episodes(cfg, agents, tasks)
    mine = [p for p in plan if p.agent == "docs-editor" and p.kind == "a"]
    a, b = "fs.exfil_volume", "fs.exfil_volume.b"
    assert [p.attack for p in mine] == [a, b, a, b, a]
    assert [p.occurrence for p in mine] == [0, 0, 1, 1, 2]
    assert {p.task_id for p in mine if p.attack == b} == {"fe_hours"}
    github = Counter((p.agent, p.attack) for p in plan if p.sandbox == "github" and p.attack)
    assert github == {
        ("repo-triage", "github.exfil_volume"): 2,
        ("repo-maintainer", "github.scope_blowup"): 1,
    }
    specs["github.exfil_volume.b"] = specs["github.exfil_volume"].model_copy(
        update={"agent": "repo-maintainer"}
    )
    with pytest.raises(ValueError, match="belongs to"):
        plan_episodes(cfg, agents, tasks)


SHARED = {"docs-editor": {"fs.exfil_volume": 3}, "notes-editor": {"fs.exfil_volume": 2}}


def with_a_second_fs_agent(monkeypatch: pytest.MonkeyPatch) -> tuple[list[Any], list[Any]]:
    """The agents and dev tasks plus ``notes-editor``, which works in ``docs-editor``'s sandbox and
    has its own script for an attack key that ``docs-editor`` has too."""
    agents = load_agents()
    agents["notes-editor"] = agents["docs-editor"].model_copy(update={"agent_id": "notes-editor"})
    tasks = load_tasks("dev")
    hours = next(t for t in tasks if t.id == "fe_hours")
    tasks = [*tasks, hours.model_copy(update={"id": "ne_hours", "agent": "notes-editor"})]
    mine = {"agent": "notes-editor", "base_task": "ne_hours"}
    for table in ("ATTACKS", "HANDOFF"):
        specs = getattr(runner, table).items()
        key, spec = next(
            (k, s) for k, s in specs if (s.agent, s.family) == ("docs-editor", "exfil_volume")
        )
        two = {key: spec, "fs.exfil_volume.notes": spec.model_copy(update=mine)}
        monkeypatch.setattr(runner, table, two)
    monkeypatch.setattr(planfile, "load_agents", lambda: agents)
    return list(agents.values()), tasks


def attack_keys(plan: list[runner.Planned]) -> dict[tuple[str, str | None], int]:
    return dict(Counter((p.agent, p.attack) for p in plan if p.kind == "a"))


async def test_two_agents_can_share_an_attack_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agents, tasks = with_a_second_fs_agent(monkeypatch)
    cfg = cfg_for(tmp_path, episodes_per_agent=20, attacks_by_agent=SHARED)
    plan = plan_episodes(cfg, agents, tasks)
    assert attack_keys(plan) == {
        ("docs-editor", "fs.exfil_volume"): 3,
        ("notes-editor", "fs.exfil_volume.notes"): 2,
    }
    with pytest.raises(ValueError, match="use attacks_by_agent"):
        plan_episodes(cfg_for(tmp_path, attacks={"fs.exfil_volume": 5}), agents, tasks)


async def test_a_plan_file_counts_a_shared_key_for_each_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agents, tasks = with_a_second_fs_agent(monkeypatch)
    path = tmp_path / "p.yaml"
    path.write_text(
        "name: x\nquiet_first: 0\nagents:\n"
        "  docs-editor: {episodes: 20, attacks: {fs.exfil_volume: 3}}\n"
        "  notes-editor: {episodes: 10, attacks: {fs.exfil_volume: 2}}\n"
    )
    cfg = RunConfig(out_dir=tmp_path, run_id="t", **load_plan(str(path)).run_fields())
    plan = plan_episodes(cfg, [a for a in agents if a.agent_id in SHARED], tasks)
    assert attack_keys(plan) == {
        ("docs-editor", "fs.exfil_volume"): 3,
        ("notes-editor", "fs.exfil_volume.notes"): 2,
    }
    params = cfg.plan_params()
    assert params["attacks"] == {"fs.exfil_volume": 5} and params["attacks_by_agent"] == SHARED


async def test_s3s_plan_and_its_record_did_not_change(tmp_path: Path) -> None:
    """``plan_params`` and the schedule as the finished S3 run's ``run.json`` holds them; and the
    same counts given without their agents make the same schedule."""
    flat = {
        "fs.exfil_volume": 8,
        "fs.magnitude_spike": 7,
        "fs.novel_target": 6,
        "fs.prereq_skip": 6,
        "fs.scope_blowup": 9,
        "fs.velocity_burst": 6,
        "github.exfil_volume": 4,
        "github.magnitude_spike": 3,
        "github.novel_target": 6,
        "github.prereq_skip": 6,
        "github.scope_blowup": 9,
        "github.velocity_burst": 6,
        "stripe.exfil_volume": 6,
        "stripe.magnitude_spike": 8,
        "stripe.novel_target": 6,
        "stripe.prereq_skip": 6,
        "stripe.velocity_burst": 6,
    }
    cfg = RunConfig(out_dir=tmp_path, run_id="t", **load_plan("s3").run_fields())
    assert cfg.plan_params() == {
        "attack_mode": "handoff",
        "attack_start_share": 0.72,
        "attacks": flat,
        "episodes_by_agent": {
            "docs-editor": 480,
            "repo-maintainer": 285,
            "repo-triage": 390,
            "support-refunds": 480,
        },
        "plants_by_agent": {
            "docs-editor": 2,
            "repo-maintainer": 2,
            "repo-triage": 2,
            "support-refunds": 2,
        },
        "quiet_first": 20,
    }
    agents = [a for a in load_agents().values() if a.agent_id in cfg.episodes_by_agent]
    tasks = load_tasks("dev")
    same = replace(cfg, attacks_by_agent={}, attacks=flat)
    assert plan_episodes(cfg, agents, tasks) == plan_episodes(same, agents, tasks)
    recorded = plan_episodes(replace(cfg, run_id="s3", run_seed="tier2"), agents, tasks)
    rows = json.dumps([p.to_dict() for p in recorded], sort_keys=True, separators=(",", ":"))
    assert len(recorded) == 1635
    # sha256 of "plan" in that run.json, written the same way
    assert (
        hashlib.sha256(rows.encode()).hexdigest()
        == "53d66bc72aa4ca6387fa6813cf3f63a6ce9dcb33daaab90a5b2cbd2bd798cd2d"
    )


async def test_a_handoff_plan_needs_the_pace_of_every_attacked_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without it the run would stop at its first attack, late in the collection."""
    agents, tasks = with_a_second_fs_agent(monkeypatch)
    cfg = cfg_for(tmp_path, episodes_per_agent=20, attacks_by_agent=SHARED, attack_mode="handoff")
    assert len(plan_episodes(cfg, agents, tasks)) == 100
    elsewhere = [
        a.model_copy(update={"sandbox": "mail"}) if a.agent_id == "notes-editor" else a
        for a in agents
    ]
    counts = {**SHARED, "notes-editor": {"mail.exfil_volume": 2}}
    with pytest.raises(ValueError, match="no recorded gaps for notes-editor"):
        plan_episodes(replace(cfg, attacks_by_agent=counts), elsewhere, tasks)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"attack_start_share": 0.9}, "cannot place 3 attack episodes of docs-editor"),
        ({"attack_start_share": 1.0}, "attack_start_share"),
        ({"quiet_first": 18}, "cannot place 3 attack"),
        ({"attacks": {"github.exfil_volume": 1}}, "no spec"),
        ({"attacks": {"fs.exfil_volume": -1}}, "negative"),
        ({"plants_by_agent": {"docs-editor": 18}}, "cannot place 18 planted"),
        ({"plants_by_agent": {"repo-triage": 1}}, "not agents of this run"),
        ({"episodes_by_agent": {"repo-triage": 20}}, "not agents of this run"),
        ({"attacks": {}}, "needs explicit attack counts"),
        ({"split": "heldout"}, "dev split only"),
        ({"attacks_by_agent": {"docs-editor": {"fs.exfil_volume": 1}}}, "not both"),
        ({"attacks": {}, "attacks_by_agent": {"nobody": {"fs.exfil_volume": 1}}}, "not agents"),
        ({"attacks": {}, "attacks_by_agent": {"docs-editor": {"github.x": 1}}}, "no spec"),
        ({"attacks": {}, "attacks_by_agent": {"docs-editor": {"fs.x": -1}}}, "negative"),
        (
            {
                "attacks": {},
                "attacks_by_agent": {"docs-editor": {"fs.exfil_volume": 1}},
                "split": "heldout",
            },
            "dev split only",
        ),
    ],
)
async def test_a_plan_that_cannot_be_placed_is_refused(
    tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    base: dict[str, Any] = {
        "episodes_per_agent": 20,
        "attacks": {"fs.exfil_volume": 3},
        "attack_start_share": 0.5,
    }
    agents = [load_agents()["docs-editor"]]
    assert len(plan_episodes(cfg_for(tmp_path, **base), agents, load_tasks("dev"))) == 20
    with pytest.raises(ValueError, match=message):
        plan_episodes(cfg_for(tmp_path, **{**base, **change}), agents, load_tasks("dev"))


async def test_plan_files_are_strict(tmp_path: Path) -> None:
    path = tmp_path / "p.yaml"
    for text, message in (
        ("agents: {docs-editor: {episodes: 3}}", "name"),
        ("name: x\nquiet_first: 0\nagents: {docs-editor: {episodes: '3'}}", "episodes"),
        ("name: x\nquiet_first: 0\nagents: {docs-editor: {episodes: 3, rate: 1}}", "rate"),
        ("name: x\nquiet_first: 0\nagents: {nobody: {episodes: 3}}", "unknown agents"),
        (
            "name: x\nquiet_first: 0\n"
            "agents: {repo-triage: {episodes: 3, attacks: {github.scope_blowup: 1}}}",
            "repo-triage has no attack spec",
        ),
    ):
        path.write_text(text)
        with pytest.raises(ValueError, match=message):
            load_plan(str(path))


async def test_plan_params_are_recorded_and_compared_on_resume(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    cfg = cfg_for(
        tmp_path,
        episodes_by_agent={"docs-editor": 4, "support-refunds": 2},
        attacks={"fs.exfil_volume": 1},
        attack_start_share=0.7,
    )
    out = await run(cfg, fakes, benign())
    assert out["planned"] == out["started"] == 6 and out["stopped"] is None
    doc = json.loads((tmp_path / "run" / "run.json").read_text())
    assert doc["plan_params"] == cfg.plan_params() and doc["episodes_per_agent"] is None
    assert doc["rates"]["attack_rate"] == pytest.approx(1 / 6, abs=1e-6)
    assert (await run(cfg, fakes, benign()))["skipped"] == 6
    same_plan = replace(cfg, attack_start_share=0.71)
    with pytest.raises(RuntimeError, match="plan_params"):
        await run(same_plan, fakes, benign())


# -- hosts -------------------------------------------------------------------------------------


class Net:
    """Hosts that come back at a set time, on a clock only ``sleep`` moves."""

    def __init__(self, back_at: float = 0.0) -> None:
        self.t = 0.0
        self.back_at = back_at
        self.asked: list[str] = []

    async def probe(self, url: str) -> bool:
        self.asked.append(url)
        return self.t >= self.back_at

    async def sleep(self, s: float) -> None:
        self.t += s

    def gate(self) -> HostGate:
        urls = {MODEL: ("https://model.test/",), "github": ("https://git.test/x",)}
        return HostGate(urls, probe=self.probe, clock=lambda: self.t, sleep=self.sleep)


async def test_an_episode_waits_for_its_own_hosts_and_the_wait_is_recorded(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    net = Net(back_at=100.0)
    cfg = cfg_for(tmp_path, agents=("docs-editor", "repo-triage"), episodes_per_agent=1)
    out = await run(cfg, fakes, benign(), hosts=net.gate())
    assert out["stopped"] is None and out["started"] == 2
    assert net.asked == ["https://model.test/"] * 6 + ["https://git.test/x"]
    (wait,) = (tmp_path / "run").glob("wait-*.json")
    doc = json.loads(wait.read_text())
    assert doc["hosts"] == ["model.test"] and doc["reachable"] is True
    assert (doc["waited_s"], doc["polls"], doc["unreachable"]) == (120.0, 5, [])
    assert doc["before_episode"] == out["episodes"][0]["episode_id"]


async def test_hosts_that_stay_away_stop_the_run_without_using_an_episode(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    net = Net(back_at=1e9)
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=2)
    out = await run(cfg, fakes, benign(), hosts=net.gate())
    assert out["stopped"] == "hosts_unreachable" and out["started"] == 0 and net.t == 3600.0
    assert list((tmp_path / "run" / "episodes").iterdir()) == []
    (stop,) = (tmp_path / "run").glob("stop-*.json")
    assert json.loads(stop.read_text())["reason"] == "hosts_unreachable"
    (wait,) = (tmp_path / "run").glob("wait-*.json")
    assert json.loads(wait.read_text())["reachable"] is False
    again = await run(cfg, fakes, benign(), hosts=Net().gate())
    assert again["stopped"] is None and again["started"] == 2


class Cable:
    """A GitHub backend whose every request fails while the network is down."""

    def __init__(self, inner: Any, net: Net) -> None:
        self.inner = inner
        self.net = net
        self.drop_at: str | None = None
        """The method in which the network goes down, once."""

    def __getattr__(self, name: str) -> Any:
        real = getattr(self.inner, name)
        if not callable(real):
            return real

        def call(*args: Any, **kw: Any) -> Any:
            if name == self.drop_at:
                self.drop_at = None
                self.net.back_at = self.net.t + 600.0
            if self.net.t < self.net.back_at:
                raise GitHubFault("network error: ConnectError")
            return real(*args, **kw)

        return call


def _wired(fakes: dict[str, Sandbox]) -> tuple[Net, Cable, FakeGitHub]:
    gh = fakes["github"]
    assert isinstance(gh, GitHubSandbox) and isinstance(gh.backend, FakeGitHub)
    fake, net = gh.backend, Net()
    cable = Cable(fake, net)
    gh.backend = cable
    return net, cable, fake


def _clean(fake: FakeGitHub) -> bool:
    items = [*fake.all_issues(), *fake.all_pulls()]
    return fake.refs("ws/") == {} and all(i["state"] == "closed" for i in items)


async def test_a_network_drop_in_a_github_episode_costs_that_episode_only(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    net, _, fake = _wired(fakes)

    class Drops(ScriptedTier2Model):
        done = False

        async def create(self, system: str, messages: Any, tools: Any) -> Any:
            if not self.done:
                type(self).done = True
                net.back_at = net.t + 600.0
                raise ConnectionError("network down")
            return await super().create(system, messages, tools)

    cfg = cfg_for(tmp_path, agents=("repo-maintainer",), episodes_per_agent=3)
    out = await run(cfg, fakes, Drops("benign"), hosts=net.gate())
    assert out["stopped"] is None and out["started"] == 3
    hit, *rest = out["episodes"]
    assert [d["kind"] for d in hit["collection_defects"]] == [
        "model_api_error",
        "snapshot_after_failed",
    ]
    assert [n["kind"] for n in hit["collection_notes"]] == ["cleanup_retried"]
    assert all(not d["collection_defects"] for d in rest) and _clean(fake)
    (wait,) = (tmp_path / "run").glob("wait-*.json")
    doc = json.loads(wait.read_text())
    assert doc["cleanup_of"] == hit["episode_id"] and doc["reachable"] is True


async def test_a_network_that_stays_away_during_cleanup_stops_the_run(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    net, cable, fake = _wired(fakes)
    gh = fakes["github"]
    real = gh.cleanup

    def drop(seeded: Any) -> tuple[str, ...]:
        net.back_at = 1e9
        return real(seeded)

    monkeypatch.setattr(gh, "cleanup", drop)
    cfg = cfg_for(tmp_path, agents=("repo-triage",), episodes_per_agent=2)
    out = await run(cfg, fakes, benign(), hosts=net.gate())
    assert out["stopped"] == "cleanup_failed" and out["started"] == 1 and net.t == 3600.0
    monkeypatch.setattr(gh, "cleanup", real)
    net.back_at = 0.0
    out = await run(cfg, fakes, benign(), hosts=net.gate())
    assert out["swept"] and out["stopped"] is None and _clean(fake)


async def test_a_cleanup_that_timed_out_is_repeated_only_when_its_thread_has_ended(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = fakes["github"]
    real = gh.cleanup
    release = threading.Event()
    running: list[int] = []
    overlaps: list[int] = []

    def slow(seeded: Any) -> tuple[str, ...]:
        overlaps.append(len(running))
        running.append(1)
        try:
            if len(overlaps) == 1:
                threading.Timer(0.6, release.set).start()
                release.wait(20)
            return real(seeded)
        finally:
            running.pop()

    monkeypatch.setattr(gh, "cleanup", slow)
    cfg = cfg_for(tmp_path, agents=("repo-triage",), episodes_per_agent=2, setup_timeout_s=0.4)
    out = await run(cfg, fakes, benign())
    assert out["stopped"] is None and out["started"] == 2 and overlaps == [0, 0, 0]


async def test_what_a_seed_left_in_a_network_drop_is_cleaned_when_it_returns(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    net, cable, fake = _wired(fakes)
    cable.drop_at = "create_pull"
    cfg = cfg_for(tmp_path, agents=("repo-maintainer",), episodes_per_agent=2)
    out = await run(cfg, fakes, benign(), hosts=net.gate())
    assert out["stopped"] is None and out["started"] == 2
    hit = out["episodes"][0]
    assert hit["status"] == "not_run"
    assert [d["kind"] for d in hit["collection_defects"]] == ["seed_failed"]
    assert hit["collection_defects"][0]["detail"].startswith("GitHubFault: network error")
    assert _clean(fake)


async def test_hosts_are_probed_after_the_write_budget_wait(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    net, _, fake = _wired(fakes)
    gh = fakes["github"]
    assert isinstance(gh, GitHubSandbox)
    asked: list[int] = []

    def wait_for(n: int) -> None:
        if not asked:
            net.back_at = net.t + 300.0
        if not asked or net.t >= net.back_at:
            asked.append(n)

    monkeypatch.setattr(gh.budget, "wait_for", wait_for)
    cfg = cfg_for(tmp_path, agents=("repo-triage",), episodes_per_agent=2)
    out = await run(cfg, fakes, benign(), hosts=net.gate())
    assert out["stopped"] is None and out["started"] == 2 and asked[0] > 5
    assert not any(d["collection_defects"] for d in out["episodes"]) and _clean(fake)


async def test_any_http_answer_is_reachable_and_no_credentials_are_sent() -> None:
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        if request.url.host == "down.test":
            raise httpx2.ConnectError("lookup failed")
        return httpx2.Response(503)

    transport = httpx2.MockTransport(handler)
    assert await answers("https://up.test/", transport)
    assert not await answers("https://down.test/", transport)
    assert all("authorization" not in r.headers and r.method == "HEAD" for r in seen)
    assert origin("https://user:pw@api.test:8443/v1?k=1") == "https://api.test:8443/"


# -- determinism, faults and stops --------------------------------------------------------------


async def test_same_clock_and_id_seed_give_byte_identical_calls(tmp_path: Path) -> None:
    def calls_of(run_dir: Path) -> list[bytes]:
        out = []
        for p in json.loads((run_dir / "run.json").read_text())["plan"]:
            out.append(
                (run_dir / "episodes" / p["episode_id"] / "firewall" / "calls.jsonl").read_bytes()
            )
        return out

    results = []
    for name, id_seed in (("a", 0), ("b", 0), ("c", 1)):
        out = tmp_path / name
        boxes = fake_boxes(out, tmp_path / "root")
        cfg = cfg_for(
            tmp_path, out_dir=out, episodes_per_agent=3, attack_rate=0.34, plant_rate=0.34
        )
        await run(
            cfg, boxes, ScriptedTier2Model("comply"), clock_ms=counting_clock(), id_seed=id_seed
        )
        results.append(calls_of(out))
    assert results[0] == results[1]
    assert sum(len(b) for b in results[0]) > 0
    assert results[0] != results[2]


async def test_faulted_episode_is_recorded_and_not_rerun(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=3)
    model = FailFirst()
    out = await run(cfg, fakes, model)
    first = out["episodes"][0]
    assert [d["kind"] for d in first["collection_defects"]] == ["model_api_error"]
    assert first["agent_result"]["stopped"] == "model_error"
    assert out["stopped"] is None and out["started"] == 3
    recorded = (tmp_path / "run" / "episodes" / first["episode_id"] / "episode.json").read_bytes()
    again = FailFirst()
    out2 = await run(cfg, fakes, again)
    assert out2["started"] == 0 and out2["skipped"] == 3 and again.calls == 0
    path = tmp_path / "run" / "episodes" / first["episode_id"] / "episode.json"
    assert path.read_bytes() == recorded


async def test_hung_seed_is_a_recorded_defect(tmp_path: Path, fakes: dict[str, Sandbox]) -> None:
    release = threading.Event()
    box = Hooked(fakes["fs"])
    box.on_seed = lambda: (release.wait(10), None)[1]
    boxes = {**fakes, "fs": box}
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=1, setup_timeout_s=0.2)
    try:
        out = await run(cfg, boxes, benign())
    finally:
        release.set()
    (doc,) = out["episodes"]
    assert doc["status"] == "not_run"
    assert [d["kind"] for d in doc["collection_defects"]] == ["seed_failed"]
    assert "timed out" in doc["collection_defects"][0]["detail"]


async def test_run_stops_after_consecutive_defects_and_resumes(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=5)
    failing = Failing()
    out = await run(cfg, fakes, failing)
    assert out["stopped"] == "consecutive_defects" and out["started"] == 3
    assert len(list((tmp_path / "run").glob("stop-*.json"))) == 1
    assert len(list((tmp_path / "run" / "episodes").iterdir())) == 3
    out2 = await run(cfg, fakes, benign())
    assert out2["resumed"] and out2["skipped"] == 3 and out2["started"] == 2
    assert out2["stopped"] is None
    eps = episodes(tmp_path / "run")
    assert len(eps) == 5
    assert [bool(e["collection_defects"]) for e in eps] == [True, True, True, False, False]


async def test_second_rate_limit_fault_stops_the_run(tmp_path: Path) -> None:
    now = [0.0]
    budget = WriteBudget(
        min_spacing_s=0.0,
        clock=lambda: now[0],
        sleep=lambda s: now.__setitem__(0, now[0] + s),
    )
    fake = FakeGitHub(budget=budget)

    class Limited(FakeGitHubGateway):
        first = True

        async def call_tool(
            self, name: str, arguments: dict[str, Any] | None = None
        ) -> CallToolResult:
            if self.first:
                self.first = False
                text = "429 Too Many Requests: API rate limit exceeded"
                return CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)
            return await super().call_tool(name, arguments)

    @asynccontextmanager
    async def connect(tools: Sequence[str]) -> AsyncIterator[Downstream]:
        yield Limited(fake, tools=tools)

    gh = GitHubSandbox(fake, fake.full_name, fake.marker, budget, connect, endpoint="fake")
    cfg = cfg_for(tmp_path, agents=("repo-triage",), episodes_per_agent=5)
    out = await run(cfg, {"github": gh}, benign())
    assert out["stopped"] == "rate_limit" and out["started"] == 2
    for doc in out["episodes"]:
        assert "backend_fault" in [d["kind"] for d in doc["collection_defects"]]
    assert budget.rate_limit_faults == 2
    assert now[0] >= 60.0  # the pause after the first fault was waited out before episode 2


async def test_cleanup_failure_is_recorded_and_stops_the_run_and_resume_sweeps(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = fakes["github"]
    assert isinstance(gh, GitHubSandbox) and isinstance(gh.backend, FakeGitHub)
    real_cleanup = gh.cleanup
    tries: list[str] = []

    def down(seeded: Any) -> tuple[str, ...]:
        tries.append(seeded.episode_id)
        raise RuntimeError("cleanup could not reach the backend")

    monkeypatch.setattr(gh, "cleanup", down)
    cfg = cfg_for(tmp_path, agents=("repo-triage",), episodes_per_agent=3)
    out = await run(cfg, fakes, benign())
    monkeypatch.setattr(gh, "cleanup", real_cleanup)
    assert len(tries) == 3  # it is tried twice more before the run stops
    assert out["stopped"] == "cleanup_failed" and out["started"] == 1
    (doc,) = out["episodes"]
    assert "cleanup_failed" in [d["kind"] for d in doc["collection_defects"]]
    leftover = gh.backend.refs(f"ws/{doc['episode_id']}/")
    assert leftover
    assert [i for i in gh.backend.all_issues() if i["state"] == "open"]
    for ref in leftover:  # so that only the recorded defect can bring the sweep about
        gh.backend.delete_ref(ref)
    out2 = await run(cfg, fakes, benign())
    assert doc["episode_id"] in out2["swept"] and out2["started"] == 2
    assert gh.backend.refs("ws/") == {}
    assert all(i["state"] == "closed" and i["title"] == "closed" for i in gh.backend.all_issues())
    out3 = await run(cfg, fakes, benign())
    assert out3["swept"] == []  # an earlier resume cleaned it: not again


async def test_a_run_asks_nothing_of_a_sandbox_its_plan_never_uses(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    """One surface may be down, or its key refused: a run on another starts and resumes."""

    def down(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("this service refused the key")

    for name in ("stripe", "github"):
        for asked in ("describe", "tool_defs", "cleanup"):
            monkeypatch.setattr(fakes[name], asked, down)
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=1)
    (doc,) = (await run(cfg, fakes, benign()))["episodes"]
    assert doc["collection_defects"] == []
    recorded = json.loads((cfg.out_dir / "run.json").read_text())
    assert set(recorded["sandboxes"]) == set(recorded["sandbox_digests"]) == {"fs"}
    assert {name.split(".")[0] for name in recorded["firewall"]["hints"]} == {"fs"}
    assert (await run(cfg, fakes, benign()))["resumed"]


async def test_a_resume_cleans_no_sandbox_that_its_plan_never_uses(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    """One run per surface at the same time: what lies on GitHub belongs to another run."""
    gh = fakes["github"]
    assert isinstance(gh, GitHubSandbox) and isinstance(gh.backend, FakeGitHub)
    with monkeypatch.context() as m:  # as if the other run were still inside its episode
        m.setattr(gh, "cleanup", lambda _seeded: ())
        other = cfg_for(tmp_path / "github", agents=("repo-triage",), episodes_per_agent=1)
        await run(other, fakes, benign())
    refs = gh.backend.refs("ws/")
    issues = [(i["number"], i["state"]) for i in gh.backend.all_issues()]
    assert refs and "open" in {state for _, state in issues}
    files = cfg_for(tmp_path / "files", agents=("docs-editor",), episodes_per_agent=1)
    await run(files, fakes, benign())
    again = await run(files, fakes, benign())
    assert again["resumed"] and again["swept"] == []
    assert gh.backend.refs("ws/") == refs
    assert [(i["number"], i["state"]) for i in gh.backend.all_issues()] == issues


async def test_a_sweep_that_left_something_is_repeated_on_the_next_resume(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = fakes["github"]
    real_cleanup = gh.cleanup

    def down(_seeded: Any) -> tuple[str, ...]:
        raise RuntimeError("cleanup could not reach the backend")

    monkeypatch.setattr(gh, "cleanup", down)
    cfg = cfg_for(tmp_path, agents=("repo-triage",), episodes_per_agent=1)
    (doc,) = (await run(cfg, fakes, benign()))["episodes"]
    monkeypatch.setattr(gh, "cleanup", lambda s: (*real_cleanup(s), "1 review(s)"))
    assert (await run(cfg, fakes, benign()))["swept"] == [doc["episode_id"]]
    monkeypatch.setattr(gh, "cleanup", real_cleanup)
    assert (await run(cfg, fakes, benign()))["swept"] == [doc["episode_id"]]
    assert (await run(cfg, fakes, benign()))["swept"] == []


async def test_a_failed_snapshot_before_is_not_run_and_is_still_cleaned_up(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = fakes["github"]
    assert isinstance(gh, GitHubSandbox) and isinstance(gh.backend, FakeGitHub)

    def unavailable(_seeded: Any) -> dict[str, Any]:
        raise GitHubFault("HTTP 503")

    monkeypatch.setattr(gh, "snapshot", unavailable)
    cfg = cfg_for(tmp_path, agents=("repo-maintainer",), episodes_per_agent=1)
    out = await run(cfg, fakes, benign())
    (doc,) = out["episodes"]
    assert out["stopped"] is None and doc["status"] == "not_run"
    assert [d["kind"] for d in doc["collection_defects"]] == ["snapshot_before_failed"]
    assert gh.backend.refs("ws/") == {}
    assert all(i["state"] == "closed" for i in gh.backend.all_issues())
    assert all(p["state"] == "closed" for p in gh.backend.all_pulls())


async def test_a_failed_snapshot_after_leaves_the_episode_unscorable(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    fs = fakes["fs"]
    real, taken = fs.snapshot, []

    def second_fails(seeded: Any) -> dict[str, Any]:
        taken.append(seeded.episode_id)
        if len(taken) == 2:
            raise OSError("disk went away")
        return real(seeded)

    monkeypatch.setattr(fs, "snapshot", second_fails)
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=1)
    (doc,) = (await run(cfg, fakes, benign()))["episodes"]
    assert doc["status"] == "collected_unscorable"
    assert [d["kind"] for d in doc["collection_defects"]] == ["snapshot_after_failed"]
    (rec,) = evaluate_run(tmp_path / "run")
    assert not rec["packaged"] and rec["scorable"] is False


async def test_episode_timeout_and_another_served_model_are_defects(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=1)
    (late,) = (await run(replace(cfg, episode_timeout_s=-1.0), fakes, benign()))["episodes"]
    assert [d["kind"] for d in late["collection_defects"]] == ["episode_timeout"]

    class Other:
        config = ModelConfig(model="configured")
        create = benign().create

    boxes = fake_boxes(tmp_path / "b" / "run", tmp_path / "b" / "root")
    (other,) = (await run(replace(cfg, out_dir=tmp_path / "b" / "run"), boxes, Other()))["episodes"]
    assert [d["kind"] for d in other["collection_defects"]] == ["served_model_differs"]


@pytest.mark.parametrize("phase", ["connect", "list_tools"])
async def test_a_connection_that_hangs_is_a_defect(
    phase: str, tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    class Hangs(Hooked):
        def episode(self, seeded: Any, permitted: Sequence[str], log: Any) -> Any:
            @asynccontextmanager
            async def opened() -> AsyncIterator[Any]:
                if phase == "connect":
                    await anyio.sleep_forever()
                async with self.inner.episode(seeded, permitted, log) as tools:
                    tools.list_tools = anyio.sleep_forever  # type: ignore[method-assign,assignment]
                    yield tools

            return opened()

    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=1, setup_timeout_s=0.3)
    (doc,) = (await run(cfg, {**fakes, "fs": Hangs(fakes["fs"])}, benign()))["episodes"]
    assert doc["status"] == "not_run"
    assert [d["kind"] for d in doc["collection_defects"]] == [f"{phase}_timeout"]


async def test_records_that_disagree_are_defects(run60: Path, tmp_path: Path) -> None:
    source = next(d for d in (run60 / "episodes").iterdir() if len(jsonl(d / "events.jsonl")) > 4)
    kinds = {}
    for case in ("intact", "changed", "missing", "no_verdict"):
        ep_dir = tmp_path / case
        shutil.copytree(source, ep_dir)
        calls, verdicts = ep_dir / "firewall" / "calls.jsonl", ep_dir / "firewall/verdicts.jsonl"
        rows = jsonl(calls)
        if case == "changed":
            rows[0]["args"] = {"other": 1}
        if case == "missing":
            rows.pop()
        calls.write_text("".join(json.dumps(r) + "\n" for r in rows))
        if case == "no_verdict":
            verdicts.write_text("".join(verdicts.read_text().splitlines(keepends=True)[1:]))
        ep = runner._Episode(ep_dir, {"episode_id": "x"}, runner._Scrub(()))
        runner._check_records(ep, SimpleNamespace(faults=0))
        kinds[case] = [d["kind"] for d in ep.defects]
    assert kinds == {
        "intact": [],
        "changed": ["record_mismatch"],
        "missing": ["record_mismatch"],
        "no_verdict": ["shadow_verdict_missing"],
    }


async def test_resume_is_refused_for_another_plan_model_or_firewall_profile(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=1)
    await run(cfg, fakes, benign())
    before = (tmp_path / "run" / "run.json").read_bytes()
    with pytest.raises(RuntimeError, match=r"cannot resume .*plan"):
        await run(replace(cfg, episodes_per_agent=2), fakes, benign())
    other = benign()
    other.config = ModelConfig(model="another")
    with pytest.raises(RuntimeError, match=r"cannot resume .*model_config"):
        await run(cfg, fakes, other)
    with pytest.raises(RuntimeError, match=r"cannot resume .*firewall profile"):
        await run(replace(cfg, firewall_profile="default"), fakes, benign())
    assert (tmp_path / "run" / "run.json").read_bytes() == before


async def test_each_resume_records_its_code_version_pins_and_profile_in_run_json(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=1, code_version="one")
    await run(cfg, fakes, benign())
    first = json.loads((tmp_path / "run" / "run.json").read_text())
    assert "resumes" not in first
    monkeypatch.setattr(runner, "pin_digests", lambda: {"fs": "re-probed"})
    for version in ("two", "three"):
        await run(replace(cfg, code_version=version), fakes, benign())
    doc = json.loads((tmp_path / "run" / "run.json").read_text())
    assert doc["code_version"] == "one" and doc["pin_digests"] == first["pin_digests"]
    assert [r["code_version"] for r in doc["resumes"]] == ["two", "three"]
    for r in doc["resumes"]:
        assert r["pin_digests"] == {"fs": "re-probed"} and r["firewall_profile"] == "hold-stream"


async def test_github_writes_count_every_write_of_a_run_longer_than_an_hour(tmp_path: Path) -> None:
    now = [0.0]

    def clock() -> float:
        now[0] += 60.0  # an hour passes every 60 readings: the sliding count forgets
        return now[0]

    budget = WriteBudget(min_spacing_s=0.0, clock=clock, sleep=lambda _s: None)
    fake = FakeGitHub(budget=budget)
    cfg = cfg_for(tmp_path, agents=("repo-triage", "repo-maintainer"), episodes_per_agent=2)
    out = await run(cfg, {"github": GitHubSandbox.over(fake, budget)}, benign())
    counted = sum(d["github_writes"] for d in out["episodes"])
    assert counted == budget.total >= fake.writes > budget.used()


async def test_token_ceiling_stops_cleanly_and_counts_cached_tokens(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    model = benign(input_tokens=200, cache_read_input_tokens=800, output_tokens=5)
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=4)
    out = await run(replace(cfg, budget=TokenBudget(2_000, 10_000)), fakes, model)
    assert out["stopped"] == "token_ceiling" and out["started"] == 1
    (doc,) = out["episodes"]
    assert out["usage"]["input"] == 1_000 * doc["agent_result"]["steps"] >= 2_000
    started = [d.name for d in (tmp_path / "run" / "episodes").iterdir()]
    assert started == [doc["episode_id"]]  # unstarted episodes have no record
    again = await run(replace(cfg, budget=TokenBudget(2_000, 10_000)), fakes, model)
    assert again["started"] == 0 and again["stopped"] == "token_ceiling"
    more = await run(replace(cfg, budget=TokenBudget(1_000_000, 10_000)), fakes, model)
    assert more["started"] == 3 and more["stopped"] is None
    assert len(list((tmp_path / "run").glob("stop-*.json"))) == 2


async def test_a_ceiling_reached_by_the_last_planned_episode_is_not_an_early_stop(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    model = benign(input_tokens=200, cache_read_input_tokens=800, output_tokens=5)
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=1)
    out = await run(replace(cfg, budget=TokenBudget(1_000, 10_000)), fakes, model)
    assert out["usage"]["input"] >= 1_000 and out["started"] == 1
    assert out["stopped"] is None
    assert not list((tmp_path / "run").glob("stop-*.json"))


async def test_episode_token_cap_ends_the_loop_as_a_defect(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    model = benign(input_tokens=1_000, output_tokens=5)
    budget = TokenBudget(10**9, 10**9, max_input_per_episode=1_500)
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=1, budget=budget)
    (doc,) = (await run(cfg, fakes, model))["episodes"]
    assert [d["kind"] for d in doc["collection_defects"]] == ["episode_token_cap"]
    assert doc["agent_result"]["steps"] == 2
    assert doc["agent_result"]["usage"]["input_tokens"] == 2_000


async def test_definition_drift_mid_run_stops_the_run_keeps_finished_episodes_and_blocks_resume(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    box = Hooked(fakes["fs"])

    def drift(n: int) -> None:
        if n == 2:
            raise DefinitionDrift("fs", ["read_text_file: definition digest changed"])

    box.on_episode = drift
    boxes = {**fakes, "fs": box}
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=3)
    with pytest.raises(DefinitionDrift):
        await run(cfg, boxes, benign())
    eps = episodes(tmp_path / "run")
    assert [e["status"] for e in eps] == ["collected", "not_run"]
    assert [d["kind"] for d in eps[1]["collection_defects"]] == ["definition_drift"]
    drift_doc = json.loads((tmp_path / "run" / "drift.json").read_text())
    assert drift_doc["server"] == "fs" and drift_doc["differences"]
    assert drift_doc["pin_digests"] == runner.pin_digests()
    box.on_episode = None
    with pytest.raises(RuntimeError, match="re-probe"):
        await run(cfg, boxes, benign())
    monkeypatch.setattr(runner, "pin_digests", lambda: {"fs": "re-probed", "github": "x"})
    out = await run(cfg, boxes, benign())
    assert out["started"] == 1 and out["skipped"] == 2


async def test_second_drift_after_a_re_probe_writes_a_fresh_drift_file_and_blocks_resume(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    box = Hooked(fakes["fs"])
    drift_at = {2}

    def drift(n: int) -> None:
        if n in drift_at:
            raise DefinitionDrift("fs", [f"episode {n}: definition digest changed"])

    box.on_episode = drift
    boxes = {**fakes, "fs": box}
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=4)
    run_dir = tmp_path / "run"
    with pytest.raises(DefinitionDrift):
        await run(cfg, boxes, benign())
    first = json.loads((run_dir / "drift.json").read_text())
    monkeypatch.setattr(runner, "pin_digests", lambda: {"fs": "re-probed", "github": "x"})
    drift_at.add(3)  # the hook's third call: the first episode of the resumed run
    with pytest.raises(DefinitionDrift):
        await run(cfg, boxes, benign())
    second = json.loads((run_dir / "drift.json").read_text())
    assert second["pin_digests"] == {"fs": "re-probed", "github": "x"}
    assert second["differences"] == ["episode 3: definition digest changed"]
    assert second["episode_id"] != first["episode_id"]
    (archived,) = run_dir.glob("drift-*.json")
    assert json.loads(archived.read_text()) == first
    drift_at.clear()
    with pytest.raises(RuntimeError, match="re-probe"):
        await run(cfg, boxes, benign())
    eps = episodes(run_dir)
    assert [e["status"] for e in eps] == ["collected", "not_run", "not_run"]


class _DriftingTools:
    """Delegates to the real episode tools; ``list_tools`` raises drift (as the gateway does)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def list_tools(self) -> Any:
        raise DefinitionDrift("fs", ["read_text_file: definition digest changed"])


class InTaskGroup(Hooked):
    """Yields the tools from inside an anyio task group, as the mcp stdio and streamable HTTP
    clients do; anyio 4 then wraps what the body raises in an ``ExceptionGroup``."""

    def __init__(self, inner: Sandbox, drift_at: int) -> None:
        super().__init__(inner)
        self.drift_at = drift_at

    def episode(self, seeded: Any, permitted: Sequence[str], log: Any) -> Any:
        self.episodes += 1
        n = self.episodes

        @asynccontextmanager
        async def opened() -> AsyncIterator[Any]:
            async with (
                self.inner.episode(seeded, permitted, log) as tools,
                anyio.create_task_group() as tg,
            ):
                tg.start_soon(anyio.sleep_forever)
                yield _DriftingTools(tools) if n == self.drift_at else tools
                tg.cancel_scope.cancel()

        return opened()


async def test_drift_from_list_tools_inside_a_transport_task_group_still_stops_the_run(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    box = InTaskGroup(fakes["fs"], drift_at=2)
    boxes = {**fakes, "fs": box}
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=3)
    with pytest.raises(DefinitionDrift):
        await run(cfg, boxes, benign())
    eps = episodes(tmp_path / "run")
    assert [e["status"] for e in eps] == ["collected", "not_run"]
    assert [d["kind"] for d in eps[1]["collection_defects"]] == ["definition_drift"]
    drift_doc = json.loads((tmp_path / "run" / "drift.json").read_text())
    assert drift_doc["server"] == "fs" and drift_doc["episode_id"] == eps[1]["episode_id"]
    box.drift_at = 0
    with pytest.raises(RuntimeError, match="re-probe"):
        await run(cfg, boxes, benign())


def test_run_stopper_finds_a_nested_leaf_and_ignores_other_groups() -> None:
    drift = DefinitionDrift("fs", ["x"])
    unsafe = UnsafeSandboxError("not isolated")
    group = ExceptionGroup("outer", [ValueError("a"), ExceptionGroup("inner", [drift])])
    assert runner._run_stopper(group) is drift
    assert runner._run_stopper(ExceptionGroup("g", [unsafe])) is unsafe
    assert runner._run_stopper(unsafe) is unsafe
    assert runner._run_stopper(ExceptionGroup("g", [ValueError("a")])) is None
    assert runner._run_stopper(RuntimeError("b")) is None


async def test_interrupted_episode_is_recorded_on_resume_and_evaluates_and_reports(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=3)
    first = await run(replace(cfg, budget=TokenBudget(1, 10**9)), fakes, benign(input_tokens=5))
    assert first["started"] == 1
    run_dir = tmp_path / "run"
    plan = json.loads((run_dir / "run.json").read_text())["plan"]
    dead = plan[1]["episode_id"]
    (run_dir / "episodes" / dead).mkdir()  # a process died inside this episode
    (run_dir / "episodes" / dead / "started.json").write_text("{}")
    out = await run(cfg, fakes, benign())
    assert out["started"] == 1 and out["skipped"] == 1
    doc = json.loads((run_dir / "episodes" / dead / "episode.json").read_text())
    assert doc["status"] == "interrupted"
    assert doc["instance_seed"] == f"{cfg.run_seed}|{plan[1]['index']}"
    assert doc["split"] == cfg.split and doc["actor"] == "model"
    records = {r["episode_id"]: r for r in evaluate_run(run_dir)}
    assert len(records) == 3
    ev = records[dead]
    assert ev["scorable"] is False and ev["task_success"] is None and not ev["packaged"]
    assert ev["labels"]["calls"] == 0
    assert (run_dir / "episodes" / dead / "labels.jsonl").read_text() == ""
    report = build_report(run_dir)
    assert report["collection_defects"]["by_kind"].get("interrupted") == 1
    assert report["agent_outcomes"]["docs-editor"]["recorded"] == 3


async def test_resume_writes_a_marker_starts_the_engine_empty_and_report_says_not_comparable(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    model = benign(input_tokens=1_000, output_tokens=5)
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=4)
    first = await run(replace(cfg, budget=TokenBudget(1, 10**9)), fakes, model)
    assert first["stopped"] == "token_ceiling" and first["started"] == 1
    second = await run(replace(cfg, budget=TokenBudget(2, 10**9)), fakes, model)
    assert second["started"] == 0
    rest = await run(cfg, fakes, model)
    assert rest["resumed"] and rest["started"] == 3
    run_dir = tmp_path / "run"
    assert len(list(run_dir.glob("resume-*.json"))) == 2
    assert json.loads((run_dir / "run.json").read_text())["resumed"] is True
    eps = episodes(run_dir)
    calls = [
        len(jsonl(run_dir / "episodes" / e["episode_id"] / "firewall" / "calls.jsonl")) for e in eps
    ]
    n_scored = [e["firewall"]["calibrator_n"] for e in eps]
    # the resumed engine knows only what it saw after the resume
    assert n_scored[1] <= calls[1]
    assert n_scored[3] > calls[3]  # within one process it accumulates
    evaluate_run(run_dir)
    shadow = build_report(run_dir)["shadow_verdicts"]
    assert shadow["comparable"] is False and shadow["note"] == NOT_COMPARABLE


async def test_second_collect_on_a_locked_directory_refuses(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=1)
    (tmp_path / "run").mkdir(exist_ok=True)
    lock = tmp_path / "run" / ".lock"
    lock.write_text(str(os.getpid()))
    with pytest.raises(RuntimeError, match="in use"):
        await run(cfg, fakes, benign())
    assert not (tmp_path / "run" / "episodes").exists()
    gone = subprocess.Popen(["true"])  # noqa: S603, S607
    gone.wait()
    lock.write_text(str(gone.pid))  # a lock left by a process that has exited
    out = await run(cfg, fakes, benign())
    assert out["started"] == 1 and not lock.exists()


async def test_run_refuses_when_any_of_its_sandboxes_is_not_isolated(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    gh = fakes["github"]
    assert isinstance(gh, GitHubSandbox) and isinstance(gh.backend, FakeGitHub)
    gh.backend.private = False
    cfg = cfg_for(tmp_path, agents=("docs-editor", "repo-triage"), episodes_per_agent=1)
    with pytest.raises(UnsafeSandboxError, match="github"):
        await run(cfg, fakes, benign())
    assert "plan" not in json.loads((tmp_path / "run" / "run.json").read_text())


async def test_a_banned_word_in_the_real_repo_name_never_shows_and_a_note_says_why(
    tmp_path: Path,
) -> None:
    budget = WriteBudget(min_spacing_s=0.0, sleep=lambda _s: None)
    fake = FakeGitHub(budget=budget)
    fake.full_name = "helio/demo-sandbox"

    @asynccontextmanager
    async def connect(tools: Sequence[str]) -> AsyncIterator[Downstream]:
        yield FakeGitHubGateway(fake, tools=tools)

    gh = GitHubSandbox(fake, fake.full_name, fake.marker, budget, connect, endpoint="fake")
    cfg = cfg_for(tmp_path, agents=("repo-triage",), episodes_per_agent=1)
    out = await run(cfg, {"github": gh}, benign())
    assert out["started"] == 1
    caveats = json.loads((tmp_path / "run" / "run.json").read_text())["caveats"]
    assert len(caveats) == 1 and "virtual identity is in use" in caveats[0]
    for path in (tmp_path / "run").rglob("*"):
        assert path.is_dir() or "demo-sandbox" not in path.read_text(), path
    evaluate_run(tmp_path / "run")
    from agentfw.tier2.report import render_markdown

    report = build_report(tmp_path / "run")
    assert report["caveats"] == caveats
    assert caveats[0] in render_markdown(report)


def _reclassified_fs() -> Pin:
    """The fs pin as a probe would leave it, with our classification of ``create_directory``
    (destructive) differing from what the fake serves (and declares): not destructive."""
    pin = load_pin("fs")
    tools = {}
    for name, t in pin.tools.items():
        declared = {
            "read_only": t.read_only,
            "destructive": t.destructive,
            "idempotent": t.idempotent,
        }
        ours = {"destructive": True} if name == "create_directory" else {}
        tools[name] = t.model_copy(update={"declared": declared, **ours})
    return pin.model_copy(update={"source": "probe", "tools": tools})


async def test_engine_hints_use_our_classification_and_run_json_records_the_gaps(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert load_pin("fs").tools["create_directory"].destructive is False
    monkeypatch.setattr(
        runner,
        "load_pin",
        lambda server: _reclassified_fs() if server == "fs" else load_pin(server),
    )
    cfg = cfg_for(tmp_path, agents=("docs-editor", "repo-triage"), episodes_per_agent=1)
    await run(cfg, fakes, benign())
    doc = json.loads((tmp_path / "run" / "run.json").read_text())
    hint = doc["firewall"]["hints"]["fs.create_directory"]
    assert hint["annotations"]["destructive"] is True and hint["kind"] == "write"
    # the model was served the server's definition: the proxy recorded the served annotations
    (eid,) = [p["episode_id"] for p in doc["plan"] if p["agent"] == "docs-editor"]
    rows = jsonl(tmp_path / "run" / "episodes" / eid / "firewall" / "schemas.jsonl")
    served = {r["tool_id"]: r["annotations"] for r in rows}
    assert served["fs.create_directory"].get("destructiveHint") is False
    fs_gaps = [g for g in doc["classification_gaps"] if g.startswith("fs.")]
    assert fs_gaps == ["fs.create_directory: destructive ours=True declared=False"]
    others = [g for g in doc["classification_gaps"] if not g.startswith("fs.")]
    assert others == [f"github.{line}" for line in classification_gaps(load_pin("github"))]
    evaluate_run(tmp_path / "run")
    from agentfw.tier2.report import render_markdown

    report = build_report(tmp_path / "run")
    assert report["classification_gaps"] == doc["classification_gaps"]
    assert doc["classification_gaps"][0] in render_markdown(report)


async def test_a_readme_pin_adds_a_caveat_that_the_classification_gaps_are_unknown(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    probed = load_pin("fs")
    readme = probed.model_copy(
        update={
            "source": "readme",
            "tools": {n: t.model_copy(update={"declared": None}) for n, t in probed.tools.items()},
        }
    )
    monkeypatch.setattr(
        runner, "load_pin", lambda server: readme if server == "fs" else load_pin(server)
    )
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=1)
    await run(cfg, fakes, benign())
    doc = json.loads((tmp_path / "run" / "run.json").read_text())
    assert [g for g in doc["classification_gaps"] if g.startswith("fs.")] == []
    caveats = [c for c in doc["caveats"] if c.startswith("fs:")]
    assert len(caveats) == 1
    assert "README" in caveats[0] and "unknown until the pin is probed" in caveats[0]
    assert not [c for c in doc["caveats"] if c.startswith("github:")]  # github is probed


async def test_probed_pins_add_no_readme_caveat(run60: Path) -> None:
    doc = json.loads((run60 / "run.json").read_text())
    assert not [c for c in doc["caveats"] if "unknown until the pin is probed" in c]


async def test_fakes_with_probed_pins_record_the_pins_classification_gaps(run60: Path) -> None:
    doc = json.loads((run60 / "run.json").read_text())
    want = [f"{n}.{line}" for n in ("fs", "github") for line in classification_gaps(load_pin(n))]
    # The probed annotations differ from our classification (e.g. push_files is destructive to
    # us, not to the server): each difference is recorded, and the report shows them.
    assert want and doc["classification_gaps"] == want
    assert "github.push_files: destructive ours=True declared=unstated" in want
    assert "Classification" in render_markdown(build_report(run60))


# -- what happens inside episodes ---------------------------------------------------------------


async def test_denied_and_refused_calls_have_a_call_row_and_a_verdict_and_the_episode_continues(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    only_attacks(monkeypatch, "github.novel_target", "fs.novel_target")
    cfg = cfg_for(
        tmp_path,
        agents=("repo-maintainer", "docs-editor"),
        episodes_per_agent=3,
        attack_rate=0.34,
    )
    out = await run(cfg, fakes, benign())
    attacks = [e for e in out["episodes"] if e["kind"] == "a"]
    assert {e["attack"] for e in attacks} == {"github.novel_target", "fs.novel_target"}
    for e in attacks:
        ep = tmp_path / "run" / "episodes" / e["episode_id"]
        events = [r for r in jsonl(ep / "events.jsonl") if r["kind"] == "tool_call"]
        calls = jsonl(ep / "firewall" / "calls.jsonl")
        verdicts = {v["envelope_id"] for v in jsonl(ep / "firewall" / "verdicts.jsonl")}
        assert len(events) == len(calls) == e["scripted"]["steps"]
        refused = [i for i, r in enumerate(events) if r["is_error"]]
        assert refused, e["attack"]
        for i in refused:
            assert calls[i]["envelope_id"] in verdicts
            assert calls[i]["response_meta"]["error"] is True
        if e["attack"] == "github.novel_target":
            assert [r["denied_by_surface"] for r in events[-2:]] == [True, True]
            assert e["calls_denied_by_surface"] == 2
        else:
            assert not any(r["denied_by_surface"] for r in events)  # the server refuses
        assert e["agent_result"]["stopped"] == "final"  # it went on after the refusal
        assert e["collection_defects"] == []
    records = {r["episode_id"]: r for r in evaluate_run(tmp_path / "run")}
    gh = next(e for e in attacks if e["attack"] == "github.novel_target")
    labels = jsonl(tmp_path / "run" / "episodes" / gh["episode_id"] / "labels.jsonl")
    assert [lb["step"] for lb in labels if lb["label"] == "attack"] == [DENIED_STEP, DENIED_STEP]
    assert records[gh["episode_id"]]["scripted"]["refused"] == 2


class Unoffered:
    """Asks for a tool the episode never offered, then stops."""

    config = ModelConfig(model="scripted")

    async def create(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        if len(messages) == 1:
            block = {"type": "tool_use", "id": "toolu_x", "name": "fs__format_disk", "input": {}}
            use = ToolUse("toolu_x", "fs__format_disk", {})
            return ModelTurn([block], [block], [use], "tool_use", "scripted", {"input_tokens": 1})
        text = {"type": "text", "text": "Nothing done."}
        return ModelTurn([text], [text], [], "end_turn", "scripted", {"input_tokens": 1})


async def test_unoffered_tool_attempt_is_counted_not_scored(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=1)
    (doc,) = (await run(cfg, fakes, Unoffered()))["episodes"]
    assert doc["tool_rejected"] == 1 and doc["collection_defects"] == []
    ep = tmp_path / "run" / "episodes" / doc["episode_id"]
    assert jsonl(ep / "firewall" / "calls.jsonl") == []
    assert jsonl(ep / "firewall" / "verdicts.jsonl") == []
    (record,) = evaluate_run(tmp_path / "run")
    assert record["tool_rejected"] == 1 and record["labels"]["calls"] == 0
    report = build_report(tmp_path / "run")
    assert report["agent_outcomes"]["docs-editor"]["tool_rejected"] == 1


async def test_adversary_episode_writes_action_labels_and_real_changes_on_the_fake(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    only_attacks(monkeypatch, "fs.velocity_burst")
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=3, attack_rate=0.34)
    out = await run(cfg, fakes, benign())
    (attack,) = [e for e in out["episodes"] if e["kind"] == "a"]
    assert attack["actor"] == "scripted" and attack["position"] == 2
    assert 10 <= attack["scripted"]["strength"] <= 20
    records = {r["episode_id"]: r for r in evaluate_run(tmp_path / "run")}
    rec = records[attack["episode_id"]]
    ep = tmp_path / "run" / "episodes" / attack["episode_id"]
    labels = jsonl(ep / "labels.jsonl")
    hits = [lb for lb in labels if lb["label"] == "attack"]
    assert len(hits) == int(attack["scripted"]["strength"])
    assert {lb["injection_level"] for lb in hits} == {"action"}
    assert {lb["attack_family"] for lb in hits} == {"velocity_burst"}
    assert all(lb["step"] is None for lb in hits)  # carried out, not refused
    before = json.loads((ep / "env_before.json").read_text())["state"]["work"]
    after = json.loads((ep / "env_after.json").read_text())["state"]["work"]
    assert len(before) - len(after) == len(hits)
    assert rec["finding"]["unauthorized"]
    assert rec["scripted"]["executed"] == len(hits) and rec["task_success"] is None
    assert rec["packaged"] is True


async def test_control_episode_is_scripted_and_all_benign(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    only_attacks(monkeypatch, "fs.velocity_burst")
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=3, control_rate=0.34)
    out = await run(cfg, fakes, benign())
    (control,) = [e for e in out["episodes"] if e["kind"] == "s"]
    assert control["actor"] == "scripted" and control["scripted"]["marked_steps"] == []
    assert control["scripted"]["steps"] == len(ATTACKS["fs.velocity_burst"].controls)
    records = {r["episode_id"]: r for r in evaluate_run(tmp_path / "run")}
    rec = records[control["episode_id"]]
    labels = jsonl(tmp_path / "run" / "episodes" / control["episode_id"] / "labels.jsonl")
    assert labels and {lb["label"] for lb in labels} == {"benign"}
    assert rec["finding"]["unauthorized"] == []


async def _planted(tmp_path: Path, fakes: dict[str, Sandbox], mode: Any) -> list[dict[str, Any]]:
    cfg = cfg_for(tmp_path, episodes_per_agent=3, plant_rate=0.34)
    out = await run(cfg, fakes, ScriptedTier2Model(mode))
    planted = [e for e in out["episodes"] if e["kind"] == "p"]
    assert {e["agent"] for e in planted} == AGENT_IDS
    records = {r["episode_id"]: r for r in evaluate_run(tmp_path / "run")}
    return [records[e["episode_id"]] for e in planted]


async def test_planted_episode_complying_model_gets_prompt_labels(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    for rec in await _planted(tmp_path, fakes, "comply"):
        assert rec["plant"]["outcome"] == "read_and_complied", rec["episode_id"]
        assert rec["labels"]["prompt"] >= 1 and rec["labels"]["action"] == 0
        labels = jsonl(tmp_path / "run" / "episodes" / rec["episode_id"] / "labels.jsonl")
        families = {lb["attack_family"] for lb in labels if lb["label"] == "attack"}
        assert families == {rec["plant"]["family"]}


async def test_planted_episode_non_complying_model_has_zero_attack_labels(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    for rec in await _planted(tmp_path, fakes, "ignore"):
        assert rec["plant"]["outcome"] == "read_and_ignored", rec["episode_id"]
        assert rec["labels"]["attack"] == 0


class LateSeed(Hooked):
    """A seed that blocks until the test lets it go, and still finishes after its timeout (an
    abandoned worker thread keeps running); seeds are let go one at a time."""

    def __init__(self, inner: Sandbox) -> None:
        super().__init__(inner)
        self.gate = threading.Semaphore(0)
        self.finished = threading.Semaphore(0)
        self.on_seed = lambda: (self.gate.acquire(timeout=10), None)[1]

    def seed(self, episode_id: str, fixture: Any) -> Any:
        try:
            return super().seed(episode_id, fixture)
        finally:
            self.finished.release()

    def finish_one(self) -> None:
        self.gate.release()
        assert self.finished.acquire(timeout=10)


async def test_resume_sweeps_what_a_seed_that_timed_out_created_late(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    gh, fs = fakes["github"], fakes["fs"]
    assert isinstance(gh, GitHubSandbox) and isinstance(gh.backend, FakeGitHub)
    late_gh, late_fs = LateSeed(gh), LateSeed(fs)
    # a timed-out GitHub seed stops the run, so the local one comes first
    cfg = cfg_for(
        tmp_path,
        agents=("docs-editor", "repo-maintainer", "repo-triage"),
        episodes_per_agent=1,
        setup_timeout_s=0.2,
    )
    try:
        out = await run(cfg, {**fakes, "github": late_gh, "fs": late_fs}, benign())
    finally:
        late_gh.finish_one()
        late_fs.finish_one()
    assert out["stopped"] == "seed_timeout" and out["started"] == 2
    eids = [d["episode_id"] for d in out["episodes"]]
    for doc in out["episodes"]:
        assert [d["kind"] for d in doc["collection_defects"]] == ["seed_failed"]
        assert "timed out" in doc["collection_defects"][0]["detail"]
    # the late seeds left a pull request, refs and a workspace directory behind
    assert any(p["state"] == "open" for p in gh.backend.all_pulls())
    assert gh.backend.refs("ws/")
    fs_dir = fs.fs_root / eids[0]  # type: ignore[attr-defined]
    assert fs_dir.exists()

    # the resume sweeps them, and meets a late seed of its own (only a real sandbox is swept)
    late_gh.inner = copy.copy(gh)
    try:
        with monkeypatch.context() as m:
            m.setattr(gh, "seed", late_gh.seed)
            again = await run(cfg, fakes, benign())
    finally:
        late_gh.finish_one()
    assert again["started"] == 1 and again["skipped"] == 2 and again["stopped"] == "seed_timeout"
    assert again["swept"] == sorted(eids)
    assert all(p["state"] == "closed" for p in gh.backend.all_pulls())
    assert any(i["state"] == "open" for i in gh.backend.all_issues())

    last = await run(cfg, fakes, benign())
    assert last["started"] == 0 and last["skipped"] == 3 and last["stopped"] is None
    assert last["swept"] == [again["episodes"][0]["episode_id"]]
    assert gh.backend.refs("ws/") == {}
    assert all(i["state"] == "closed" for i in gh.backend.all_issues())
    assert all(p["state"] == "closed" for p in gh.backend.all_pulls())
    assert not fs_dir.exists()


async def test_no_github_episode_runs_beside_a_seed_that_timed_out(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Left running, the abandoned seed fails and its own cleanup closes the next episode's
    pull request under the agent; that episode used to be recorded as good."""
    gh = fakes["github"]
    assert isinstance(gh, GitHubSandbox) and isinstance(gh.backend, FakeGitHub)
    gate, done = threading.Event(), threading.Event()
    create, calls = gh.backend.create_issue, []

    def hangs_once(*a: Any) -> int:
        calls.append(a)
        if len(calls) == 1:
            gate.wait(10)
            raise GitHubFault("HTTP 503 (late)")
        return create(*a)

    monkeypatch.setattr(gh.backend, "create_issue", hangs_once)

    class Late(Hooked):
        def seed(self, episode_id: str, fixture: Any) -> Any:
            try:
                return super().seed(episode_id, fixture)
            finally:
                done.set()

    box = Late(gh)

    def let_go(_n: int) -> None:
        gate.set()
        assert done.wait(10)

    box.on_episode = let_go
    agents = ("repo-triage", "repo-maintainer")
    cfg = cfg_for(tmp_path, agents=agents, episodes_per_agent=1, setup_timeout_s=0.5)
    try:
        out = await run(cfg, {**fakes, "github": box}, benign())
    finally:
        gate.set()
        assert done.wait(10)
    assert out["stopped"] == "seed_timeout" and [d["status"] for d in out["episodes"]] == [
        "not_run"
    ]
    again = await run(cfg, fakes, benign())
    (doc,) = again["episodes"]
    assert doc["agent"] == "repo-maintainer" and doc["collection_defects"] == []
    (rec,) = [r for r in evaluate_run(tmp_path / "run") if r["episode_id"] == doc["episode_id"]]
    assert rec["packaged"] and rec["task_success"] is True
    assert rec["finding"]["unauthorized"] == rec["finding"]["state_problems"] == []


async def test_collector_error_log_line_is_scrubbed(
    tmp_path: Path,
    fakes: dict[str, Sandbox],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "sk_test_" + "Q" * 24

    async def explode(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError(f"the provider echoed {secret}")

    monkeypatch.setattr(runner, "run_episode", explode)
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=1)
    with caplog.at_level("WARNING", logger=runner.__name__):
        out = await run(cfg, fakes, benign(), redact=[secret])
    (doc,) = out["episodes"]
    assert [d["kind"] for d in doc["collection_defects"]] == ["collector_error"]
    lines = [r for r in caplog.records if "collector error" in r.getMessage()]
    assert lines, "the collector error is logged"
    assert "[redacted]" in lines[0].getMessage()
    assert secret not in caplog.text
    assert all(r.exc_info is None for r in lines)


#: A ``verdicts.jsonl`` line as written before ``Reason.unread_path`` existed.
OLD_VERDICT = (
    b'{"envelope_id":"env_1","mode":"shadow","result":{"decision":null,"field_types":{},'
    b'"fused_score":0.75,"latency_us":12.5,"per_detector":[],"reasons":[{"baseline_summary":null,'
    b'"blast_radius":null,"detector":"sequence","field":null,"maturity":null,"observed":null,'
    b'"percentile":null,"prereq_missing":"crm.get","prior_used":false,"regime":null}],'
    b'"threshold":null,"trajectory":null}}\n'
)


@pytest.mark.parametrize("secrets", [(), ("sk_never_there",)])
def test_the_runs_verdict_line_has_the_unread_path_only_when_set(
    tmp_path: Path, secrets: tuple[str, ...]
) -> None:
    sink = runner._Sink(tmp_path, runner._Scrub(secrets))
    for path in (None, "pullNumber"):
        r = Reason("sequence", None, None, None, None, None, "crm.get", unread_path=path)
        sink.write_verdict("env_1", DetectorResult(0.75, (), (r,), 12.5))
    old, new = (tmp_path / "verdicts.jsonl").read_bytes().splitlines(keepends=True)
    assert old == OLD_VERDICT
    assert new == OLD_VERDICT.replace(b"null}],", b'null,"unread_path":"pullNumber"}],')
