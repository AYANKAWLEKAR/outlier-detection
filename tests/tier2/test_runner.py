"""The Tier-2 collector on the offline fakes: plan, records, stops, resume, lock, guards."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import threading
from collections import Counter
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp.types import CallToolResult, TextContent

from agentfw.pilot.agent import ModelConfig, ModelTurn, ToolUse
from agentfw.sandbox.proxy_py.proxy import Downstream
from agentfw.tier2 import runner
from agentfw.tier2.adversary import ATTACKS
from agentfw.tier2.evaluate import evaluate_run
from agentfw.tier2.gh_rest import WriteBudget
from agentfw.tier2.gh_surface import FakeGitHubGateway
from agentfw.tier2.gh_world import FakeGitHub, GitHubSandbox
from agentfw.tier2.labels import DENIED_STEP
from agentfw.tier2.pins import Pin, classification_gaps, load_pin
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
    failed: list[str] = []

    def cleanup_once(seeded: Any) -> tuple[str, ...]:
        if not failed:
            failed.append(seeded.episode_id)
            raise RuntimeError("cleanup could not reach the backend")
        return real_cleanup(seeded)

    monkeypatch.setattr(gh, "cleanup", cleanup_once)
    cfg = cfg_for(tmp_path, agents=("repo-triage",), episodes_per_agent=3)
    out = await run(cfg, fakes, benign())
    assert out["stopped"] == "cleanup_failed" and out["started"] == 1
    (doc,) = out["episodes"]
    assert "cleanup_failed" in [d["kind"] for d in doc["collection_defects"]]
    leftover = gh.backend.refs(f"ws/{doc['episode_id']}/")
    assert leftover
    assert [i for i in gh.backend.all_issues() if i["state"] == "open"]
    out2 = await run(cfg, fakes, benign())
    assert doc["episode_id"] in out2["swept"] and out2["started"] == 2
    assert gh.backend.refs("ws/") == {}
    assert all(i["state"] == "closed" and i["title"] == "closed" for i in gh.backend.all_issues())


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


async def test_run_refuses_when_any_sandbox_is_not_isolated(
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    gh = fakes["github"]
    assert isinstance(gh, GitHubSandbox) and isinstance(gh.backend, FakeGitHub)
    gh.backend.private = False
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=1)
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
    cfg = cfg_for(tmp_path, agents=("docs-editor",), episodes_per_agent=1)
    await run(cfg, fakes, benign())
    doc = json.loads((tmp_path / "run" / "run.json").read_text())
    hint = doc["firewall"]["hints"]["fs.create_directory"]
    assert hint["annotations"]["destructive"] is True and hint["kind"] == "write"
    # the model was served the server's definition: the proxy recorded the served annotations
    eid = doc["plan"][0]["episode_id"]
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
    tmp_path: Path, fakes: dict[str, Sandbox]
) -> None:
    gh, fs = fakes["github"], fakes["fs"]
    assert isinstance(gh, GitHubSandbox) and isinstance(gh.backend, FakeGitHub)
    late_gh, late_fs = LateSeed(gh), LateSeed(fs)
    cfg = cfg_for(
        tmp_path,
        agents=("repo-triage", "repo-maintainer", "docs-editor"),
        episodes_per_agent=1,
        setup_timeout_s=0.2,
    )
    try:
        out = await run(cfg, {**fakes, "github": late_gh, "fs": late_fs}, benign())
    finally:
        for _ in range(2):
            late_gh.finish_one()
        late_fs.finish_one()
    eids = [d["episode_id"] for d in out["episodes"]]
    for doc in out["episodes"]:
        assert [d["kind"] for d in doc["collection_defects"]] == ["seed_failed"]
        assert "timed out" in doc["collection_defects"][0]["detail"]
    # the late seeds left issues, a pull request, refs and a workspace directory behind
    assert any(i["state"] == "open" for i in gh.backend.all_issues())
    assert any(p["state"] == "open" for p in gh.backend.all_pulls())
    assert gh.backend.refs("ws/")
    fs_dir = fs.fs_root / eids[2]  # type: ignore[attr-defined]
    assert fs_dir.exists()

    again = await run(cfg, fakes, benign())
    assert again["started"] == 0 and again["skipped"] == 3
    assert again["swept"] == sorted(eids)
    assert gh.backend.refs("ws/") == {}
    assert all(i["state"] == "closed" for i in gh.backend.all_issues())
    assert all(p["state"] == "closed" for p in gh.backend.all_pulls())
    assert not fs_dir.exists()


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
