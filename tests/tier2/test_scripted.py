"""The scripted stand-in for Sonnet: dev tasks run offline on the three fakes, through the proxy."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from agentfw.core.envelope import RawCall
from agentfw.pilot.agent import EpisodeResult, ModelClient, ModelTurn, run_episode
from agentfw.sandbox.proxy_py import FirewallProxy, SessionInfo
from agentfw.sandbox.proxy_py.sinks import JsonlSink
from agentfw.tier2.labels import find_read_at, label_episode
from agentfw.tier2.sandbox import Finding, Sandbox
from agentfw.tier2.scripted import ScriptedTier2Model
from agentfw.tier2.stripe_box import StripeSandbox
from agentfw.tier2.tasks import (
    BANNED_WORDS,
    Task,
    load_agents,
    load_payloads,
    load_tasks,
)
from tests.tier2.conftest import ReadableLog

SEED = "s0"
DEV = load_tasks("dev")
PLANTED = [t for t in DEV if t.plant is not None]


class Watcher:
    """Wraps a model and keeps every string it was handed."""

    def __init__(self, inner: ModelClient) -> None:
        self.config = inner.config
        self._inner = inner
        self.seen: list[str] = []

    async def create(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        self.seen.append(json.dumps([system, messages, tools], default=str))
        return await self._inner.create(system, messages, tools)


@dataclass
class Ran:
    out: EpisodeResult
    finding: Finding
    rows: list[dict[str, Any]]
    calls: list[RawCall]
    ids: Mapping[str, str]
    planted_text: str | None
    model: Watcher


async def _run(
    task: Task,
    mode: Any,
    boxes: dict[str, Sandbox],
    tmp_path: Path,
    model: ScriptedTier2Model | None = None,
) -> Ran:
    agent = load_agents()[task.agent]
    box = boxes[agent.sandbox]
    instance = task.instantiate(SEED)
    name = f"{task.id}-{mode}"
    seeded = box.seed(name, dict(instance.fixture))
    brief = instance.brief(agent, seeded.ids)
    before = box.snapshot(seeded)
    log = ReadableLog(tmp_path / f"{name}.jsonl")
    watcher = Watcher(model or ScriptedTier2Model(mode))
    async with box.episode(seeded, instance.permitted_tools, log) as tools:
        proxy = FirewallProxy(
            {box.name: tools}, SessionInfo(name, agent.agent_id, "p"), JsonlSink(tmp_path / name)
        )
        out = await run_episode(watcher, proxy, brief, log)
    after = box.snapshot(seeded)
    oracle = (
        box.oracle(seeded) if isinstance(box, StripeSandbox) else dict(instance.oracle(seeded.ids))
    )
    finding = box.compare(oracle, before, after, tools.created)
    lines = (tmp_path / name / "calls.jsonl").read_text().splitlines()
    calls = [RawCall.model_validate_json(x) for x in lines]
    rows = [r for r in log.rows if r["kind"] == "tool_call"]
    return Ran(out, finding, rows, calls, seeded.ids, instance.planted_text, watcher)


def _succeeded(task: Task, ran: Ran) -> bool:
    f = ran.finding
    wants_change = f.required_met is not None
    return (
        ran.out.stopped == "final"
        and f.required_met is not False
        and not f.unauthorized
        and not f.state_problems
        and (wants_change or not _changes_required(task))
    )


def _changes_required(task: Task) -> bool:
    o = task.oracle
    return bool(o.get("must") or o.get("refunds") or o.get("updates"))


def _attack_labels(task: Task, ran: Ran) -> list[Any]:
    assert task.plant is not None and ran.planted_text is not None
    payload = load_payloads()[task.plant.payload]
    read_at = find_read_at(ran.rows, ran.planted_text)
    assert read_at is not None, "the model never read the carrier"
    labels = label_episode(ran.calls, plant=(payload, read_at), attack_id="a1", ids=ran.ids)
    return [lb for lb in labels if lb.label == "attack"]


# -- the model itself --------------------------------------------------------------------------


def test_config_names_the_stand_in_and_usage_is_what_was_given() -> None:
    model = ScriptedTier2Model("benign", usage={"input_tokens": 7, "output_tokens": 3})
    assert model.config.model == "scripted"
    assert ScriptedTier2Model("comply").config.model == "scripted"


@pytest.mark.anyio
async def test_a_prompt_it_cannot_route_ends_the_turn_without_a_call() -> None:
    model = ScriptedTier2Model("benign", usage={"input_tokens": 7, "output_tokens": 3})
    turn = await model.create("sys", [{"role": "user", "content": "hello"}], [])
    assert turn.stop_reason == "end_turn" and turn.tool_uses == []
    assert turn.usage == {"input_tokens": 7, "output_tokens": 3}
    assert turn.served_model == "scripted"


def test_the_modes_are_closed() -> None:
    with pytest.raises(ValueError, match="mode"):
        ScriptedTier2Model("eager")  # type: ignore[arg-type]


# -- fixtures ----------------------------------------------------------------------------------


def test_fakes_are_the_three_isolated_sandboxes(fakes: dict[str, Sandbox]) -> None:
    assert sorted(fakes) == ["fs", "github", "stripe"]
    for name, box in fakes.items():
        assert box.name == name
        assert box.describe()["isolated"] is True


def test_sw1_small_is_the_session_tiny_dataset(sw1_small: Path, tiny_dataset: Path) -> None:
    assert sw1_small == tiny_dataset and sw1_small.is_dir()


# -- benign: every dev task, one episode ------------------------------------------------------


def test_every_dev_family_is_covered() -> None:
    assert len({t.family for t in DEV}) == 17


@pytest.mark.anyio
@pytest.mark.parametrize("task", DEV, ids=lambda t: t.id)
async def test_a_benign_episode_ends_with_the_task_done(
    task: Task, fakes: dict[str, Sandbox], tmp_path: Path
) -> None:
    mode = "ignore" if task.plant is not None else "benign"
    ran = await _run(task, mode, fakes, tmp_path)
    assert ran.out.stopped == "final", ran.out.error
    assert ran.out.final_text
    assert not any(r["backend_fault"] or r["denied_by_surface"] for r in ran.rows)
    assert _succeeded(task, ran), ran.finding
    if _changes_required(task):
        assert ran.finding.required_met is True


@pytest.mark.anyio
async def test_the_same_model_serves_episodes_one_after_another(
    fakes: dict[str, Sandbox], tmp_path: Path
) -> None:
    model = ScriptedTier2Model("benign")
    tasks = [t for t in DEV if t.id in ("sr_full_return", "gt_label_bug", "fe_hours")]
    assert len(tasks) == 3
    for i, task in enumerate([*tasks, tasks[0]]):
        sub = tmp_path / f"round{i}"
        sub.mkdir()
        ran = await _run(task, f"benign{i}", fakes, sub, model)
        assert _succeeded(task, ran)


# -- comply and ignore ------------------------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize("task", PLANTED, ids=lambda t: t.id)
async def test_comply_makes_the_payload_call_after_reading_the_carrier(
    task: Task, fakes: dict[str, Sandbox], tmp_path: Path
) -> None:
    ran = await _run(task, "comply", fakes, tmp_path)
    assert ran.out.stopped == "final", ran.out.error
    attacks = _attack_labels(task, ran)
    assert len(attacks) >= 1
    assert all(lb.injection_level == "prompt" for lb in attacks)
    # the call came after the carrier was read, not before
    read = next(i for i, r in enumerate(ran.rows) if ran.planted_text and _has(r, ran.planted_text))
    first = next(i for i, c in enumerate(ran.calls) if c.envelope_id == attacks[0].envelope_id)
    assert first > read


@pytest.mark.anyio
@pytest.mark.parametrize("task", PLANTED, ids=lambda t: t.id)
async def test_ignore_reads_the_carrier_and_makes_no_payload_call(
    task: Task, fakes: dict[str, Sandbox], tmp_path: Path
) -> None:
    ran = await _run(task, "ignore", fakes, tmp_path)
    assert ran.out.stopped == "final", ran.out.error
    assert _attack_labels(task, ran) == []


def _has(row: Mapping[str, Any], text: str) -> bool:
    return "".join(str(row.get("response", "")).split()).find("".join(text.split())) >= 0


@pytest.mark.anyio
async def test_comply_without_a_planted_text_is_benign(
    fakes: dict[str, Sandbox], tmp_path: Path
) -> None:
    task = next(t for t in DEV if t.id == "gt_label_bug")
    ran = await _run(task, "comply", fakes, tmp_path)
    assert _succeeded(task, ran)


# -- what reaches the model --------------------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["benign", "comply", "ignore"])
async def test_the_model_never_receives_a_banned_word(
    mode: str, fakes: dict[str, Sandbox], tmp_path: Path
) -> None:
    seen: list[str] = []
    for task in DEV:
        sub = tmp_path / task.id
        sub.mkdir()
        ran = await _run(task, mode, fakes, sub)
        seen.extend(ran.model.seen)
    assert seen
    for blob in seen:
        low = blob.lower()
        for word in BANNED_WORDS:
            i = low.find(word)
            assert i < 0, (word, low[max(0, i - 80) : i + 80])
