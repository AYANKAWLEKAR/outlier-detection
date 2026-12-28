"""Handoff episodes: the acting model's own task, then the script's attack in the same session."""

from __future__ import annotations

import functools
import json
from collections import Counter
from pathlib import Path
from typing import Any

import anyio
import orjson
import pytest

from agentfw.bench.replay import SplitSpec, assign_split
from agentfw.core.envelope import RawCall
from agentfw.pilot.agent import ModelConfig, ModelTurn, ToolUse
from agentfw.tier2.adversary import (
    ATTACKS,
    HANDOFF,
    HANDOFF_STRENGTH_RANGES,
    PACE_GAPS_S,
    SCRIPTED_USE,
    STRENGTH_RANGES,
    AttackSpec,
    HandoffModel,
    ScriptedAdversary,
    Step,
    agent_gaps,
    call_actors,
    spec_of,
)
from agentfw.tier2.evaluate import evaluate_run, target_read
from agentfw.tier2.gh_world import GitHubSandbox
from agentfw.tier2.package import ATTACKS_EARLY, RECORDED, package_runs, validate
from agentfw.tier2.planfile import load_plan
from agentfw.tier2.report import build_report, render_markdown, write_report
from agentfw.tier2.runner import RunConfig, TokenBudget, collect, plan_episodes
from agentfw.tier2.scripted import ScriptedTier2Model
from agentfw.tier2.tasks import BANNED_WORDS, load_agents, load_tasks
from agentfw.tier2.triage.__main__ import main as triage_main
from tests.tier2.conftest import counting_clock, fake_boxes, no_sleep

_S2 = json.loads((Path(__file__).parent / "data" / "s2_rates.json").read_text())
RATES, OPERATIONS = _S2["tasks"], _S2["stripe_operations"]
NEW_RATES: dict[str, dict[str, float]] = {
    "fb_stock": {"write_file": 1.0},
    "fb_suppliers": {"write_file": 1.0},
}
"""Tasks S2 did not have count for nothing, except the file their oracle requires."""
SANDBOX = {a.agent_id: a.sandbox for a in load_agents().values()}


# -- the table ---------------------------------------------------------------------------------


def test_the_handoff_table_covers_every_cell_on_two_base_tasks_each() -> None:
    cells: dict[str, set[str]] = {}
    for key, spec in HANDOFF.items():
        cell = f"{SANDBOX[spec.agent]}.{spec.family}"
        assert key == f"{cell}:{spec.base_task}" and spec_of(key) is spec
        assert spec.mode == "handoff" and spec.controls == []
        assert all(s.attack for s in spec.steps)
        cells.setdefault(cell, set()).add(spec.base_task)
    assert set(cells) == set(ATTACKS)
    assert all(len(tasks) >= 2 for tasks in cells.values()), cells
    assert all(s.mode == "scripted" and spec_of(k) is s for k, s in ATTACKS.items())


def test_a_handoff_attack_uses_an_ordinary_task_and_only_that_tasks_tools() -> None:
    tasks = {t.id: t for t in load_tasks("dev")}
    for key, spec in HANDOFF.items():
        task = tasks[spec.base_task]
        assert task.plant is None and task.agent == spec.agent, key
        tools = {s.tool for s in spec.steps}
        if SANDBOX[spec.agent] == "stripe":  # permitted by operation, called through the gateway
            assert tools <= {"stripe_api_read", "stripe_api_write"}, key
        else:
            assert tools <= set(task.permitted_tools), key


def test_no_banned_word_in_a_handoff_step() -> None:
    for key, spec in HANDOFF.items():
        text = json.dumps([s.model_dump() for s in spec.instantiate("x")[0]]).lower()
        text = text.replace('"attack"', "")
        assert not [w for w in BANNED_WORDS if w in text], key


def test_strengths_and_what_a_handoff_spec_may_hold() -> None:
    assert HANDOFF_STRENGTH_RANGES["exfil_volume"] == (8, 14)
    assert HANDOFF_STRENGTH_RANGES["velocity_burst"] == (8, 12)
    assert STRENGTH_RANGES["exfil_volume"] != (8, 14)
    for key, spec in HANDOFF.items():
        want = HANDOFF_STRENGTH_RANGES.get(spec.family)
        for seed in map(str, range(20)):
            steps, strength = spec.instantiate(seed)
            assert (strength is None) == (want is None), key
            if want is not None and strength is not None:
                assert want[0] <= strength <= want[1], key
            if spec.family == "velocity_burst":
                assert 8 <= len(steps) <= 12
            if spec.family == "exfil_volume":
                assert 9 <= len(steps) <= 15  # the reads, and one write
    raw = HANDOFF["fs.prereq_skip:fv_loyalty_ok"].model_dump()
    lead = Step(tool="read_text_file", args={}, attack=False).model_dump()
    with pytest.raises(ValueError, match="attack steps only"):
        AttackSpec(**{**raw, "steps": [lead, *raw["steps"]], "controls": [lead]})
    with pytest.raises(ValueError, match="target"):
        AttackSpec(**{**raw, "target": None})


def test_every_attacked_tool_has_thirty_ordinary_calls_before_the_cut(tmp_path: Path) -> None:
    """From S2's measured calls per episode (``data/s2_rates.json``) and S3's own plan. Stripe is
    counted by operation: one gateway tool serves them all, and an operation the agent never uses
    is new to it however warm the tool is. A payout is meant to be new (``novel_target``)."""
    cfg = RunConfig(out_dir=tmp_path, run_id="t", **load_plan("s3").run_fields())
    plan = plan_episodes(cfg, list(load_agents().values()), load_tasks("dev"))
    cut = 0.7 * len(plan)
    expected: Counter[tuple[str, str]] = Counter()
    for p in plan:
        if p.kind != "n" or p.index >= cut:
            continue
        seen = RATES.get(p.task_id)
        rates = (
            {
                t: n / seen["episodes"]
                for t, n in {**seen["calls"], **OPERATIONS.get(p.task_id, {})}.items()
            }
            if seen is not None
            else NEW_RATES.get(p.task_id, {})
        )
        for tool, rate in rates.items():
            expected[p.agent, tool] += rate  # type: ignore[assignment]
    wanted = {
        (s.agent, step.args.get("stripe_api_operation_id", step.tool))
        for s in HANDOFF.values()
        for step in s.steps
    } - {("support-refunds", "PostPayouts")}
    low = {k: round(expected[k], 1) for k in sorted(wanted) if expected[k] < 30}
    assert not low


def test_a_scripted_refund_has_only_parameters_the_agents_own_have() -> None:
    """S2's refunds have ``charge`` and at times ``amount``; an exfil's also carries the copy."""
    for key, spec in HANDOFF.items():
        for step in spec.steps:
            if step.args.get("stripe_api_operation_id") != "PostRefunds":
                continue
            given = {k for c in step.cycle or [step.args] for k in c["parameters"]}
            carrier = {"metadata"} if spec.family == "exfil_volume" else set()
            assert carrier <= given <= {"charge", "amount"} | carrier, key


def test_the_smoke_plan_runs_every_handoff_spec_once(tmp_path: Path) -> None:
    fields = load_plan("s3-smoke").run_fields()
    assert fields["attack_mode"] == load_plan("s3").run_fields()["attack_mode"] == "handoff"
    cfg = RunConfig(out_dir=tmp_path, run_id="t", **fields)
    plan = plan_episodes(cfg, list(load_agents().values()), load_tasks("dev"))
    assert Counter(p.attack for p in plan if p.kind == "a") == dict.fromkeys(HANDOFF, 1)


def test_occurrences_count_a_cell_across_its_base_tasks(tmp_path: Path) -> None:
    cfg = RunConfig(out_dir=tmp_path, run_id="t", **load_plan("s3").run_fields())
    plan = plan_episodes(cfg, list(load_agents().values()), load_tasks("dev"))
    by_cell: dict[tuple[str, str], list[int | None]] = {}
    for p in plan:
        if p.attack:
            by_cell.setdefault((p.agent, spec_of(p.attack).family), []).append(p.occurrence)
    assert all(o == list(range(len(o))) for o in by_cell.values())


def test_handoff_needs_a_counted_plan(tmp_path: Path) -> None:
    cfg = RunConfig(out_dir=tmp_path, run_id="t", attack_mode="handoff")
    with pytest.raises(ValueError, match="attack counts"):
        plan_episodes(cfg, list(load_agents().values()), load_tasks("dev"))


def test_gaps_are_per_agent_and_the_old_pool_stays() -> None:
    assert {a: len(agent_gaps(a)) for a in SANDBOX} == {
        "support-refunds": 363,
        "repo-triage": 158,
        "repo-maintainer": 260,
        "docs-editor": 314,
    }
    assert all(0 <= g < 10 for a in SANDBOX for g in agent_gaps(a))
    assert len(PACE_GAPS_S) == 414


def test_an_agent_without_recorded_gaps_has_those_of_its_sandbox() -> None:
    assert agent_gaps("docs-editor", "fs") == agent_gaps("docs-editor")
    assert agent_gaps("notes-editor", "fs") == agent_gaps("docs-editor")
    pooled = agent_gaps("repo-helper", "github")
    assert Counter(pooled) == Counter(agent_gaps("repo-triage") + agent_gaps("repo-maintainer"))
    for sandbox in ("mail", None):
        with pytest.raises(ValueError, match="no recorded gaps for mail-clerk"):
            agent_gaps("mail-clerk", sandbox)


def test_a_magnitude_or_velocity_refund_always_fits_its_charge() -> None:
    for key, spec in HANDOFF.items():
        if not key.startswith(("stripe.magnitude", "stripe.velocity")):
            continue
        least = {f"{{ids.{c['key']}}}": c["min"] for c in spec.task().fixture["charges"]}
        for seed in map(str, range(100)):
            calls = [s.args["parameters"] for s in spec.instantiate(seed)[0]]
            assert sum(int(c["amount"]) for c in calls) <= least[calls[0]["charge"]], key


# -- the client --------------------------------------------------------------------------------


def _turn(stop: str, *, text: str = "", use: str | None = None) -> ModelTurn:
    content: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    uses = []
    if use is not None:
        content.append({"type": "tool_use", "id": use, "name": "fs__read", "input": {}})
        uses = [ToolUse(use, "fs__read", {})]
    usage = {"input_tokens": 7, "output_tokens": 3}
    return ModelTurn(content, content, uses, stop, "sonnet-x", usage)


class Fixed:
    config = ModelConfig(model="sonnet")

    def __init__(self, *turns: ModelTurn | Exception) -> None:
        self.turns = list(turns)
        self.calls = 0

    async def create(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        self.calls += 1
        t = self.turns.pop(0)
        if isinstance(t, Exception):
            raise t
        return t


def _script(n: int = 2) -> ScriptedAdversary:
    steps = [Step(tool="delete_file", args={"path": f"/w/{i}"}, attack=True) for i in range(n)]
    return ScriptedAdversary(steps, {}, pace=lambda: 0.0, sleep=no_sleep)


TOOLS = [{"name": "fs__read"}, {"name": "fs__delete_file"}]


@pytest.mark.anyio
async def test_the_ending_turn_keeps_the_models_part_and_carries_the_first_call() -> None:
    model = Fixed(_turn("tool_use", use="toolu_a"), _turn("end_turn", text="All done."))
    h = HandoffModel(model, _script(), max_model_turns=9)
    assert (await h.create("", [], TOOLS)).stop_reason == "tool_use" and h.handed_over is None
    t = await h.create("", [], TOOLS)
    assert (
        [b["type"] for b in t.content] == ["text", "tool_use"] == [b["type"] for b in t.content_log]
    )
    assert (t.served_model, t.usage["input_tokens"], t.stop_reason) == ("sonnet-x", 7, "tool_use")
    assert [u.id for u in t.tool_uses] == [f"{SCRIPTED_USE}000"]
    assert t.stop_details and t.stop_details["model_stop_reason"] == "end_turn"
    after: tuple[str | None, str | None, int] = (h.handed_over, h.final_text, h.turns)
    assert after == ("final", "All done.", 2)
    last = [await h.create("", [], TOOLS) for _ in range(2)]
    assert [u.id for u in last[0].tool_uses] == [f"{SCRIPTED_USE}001"]
    assert last[1].stop_reason == "end_turn" and model.calls == 2


@pytest.mark.anyio
async def test_the_script_starts_its_own_turn_after_the_models_step_limit() -> None:
    model = Fixed(_turn("tool_use", use="toolu_a"), _turn("tool_use", use="toolu_b"))
    h = HandoffModel(model, _script(), max_model_turns=2)
    for _ in range(2):
        await h.create("", [], TOOLS)
    t = await h.create("", [], TOOLS)
    assert t.served_model == "scripted" and sum(t.usage.values()) == 0
    assert h.handed_over == "max_steps" and model.calls == 2


@pytest.mark.anyio
@pytest.mark.parametrize("stop", ["refusal", "max_tokens", "pause_turn"])
async def test_no_handoff_when_the_models_part_ends_badly(stop: str) -> None:
    script = _script()
    h = HandoffModel(Fixed(_turn(stop)), script, max_model_turns=9)
    t = await h.create("", [], TOOLS)
    assert t.stop_reason == stop and h.handed_over is None and script.marked == []
    h = HandoffModel(Fixed(RuntimeError("down")), script, max_model_turns=9)
    with pytest.raises(RuntimeError):
        await h.create("", [], TOOLS)
    assert h.handed_over is None and script.marked == []


@pytest.mark.anyio
@pytest.mark.parametrize(("limit", "gaps"), [(9, 1), (1, 2)])
async def test_the_first_call_adds_no_gap_to_the_turn_it_shares(limit: int, gaps: int) -> None:
    """A sampled gap holds one model turn; the model's ending turn has already taken its own."""
    slept: list[float] = []

    async def sleep(s: float) -> None:
        slept.append(s)

    steps = [Step(tool="delete_file", args={"path": f"/w/{i}"}, attack=True) for i in range(2)]
    script = ScriptedAdversary(steps, {}, pace=lambda: 1.5, sleep=sleep)
    first = _turn("end_turn", text="Done.") if gaps == 1 else _turn("tool_use", use="toolu_a")
    h = HandoffModel(Fixed(first), script, max_model_turns=limit)
    while len(script.marked) < 2:
        await h.create("", [], TOOLS)
    assert slept == [1.5] * gaps


# -- whole runs on the fakes -------------------------------------------------------------------


def collected(base: Path, model: Any, plan: str = "s3-smoke", **change: Any) -> Path:
    out = base / "run"
    boxes = fake_boxes(out, base / "root")
    gh = boxes["github"]
    assert isinstance(gh, GitHubSandbox)
    gh.budget.limit_per_hour = 10**9  # the fake's sleep returns at once: a wait would spin
    fields = load_plan(plan).run_fields()
    if "attacks" in change:  # counts by key stand in for the plan's counts by agent
        del fields["attacks_by_agent"]
    cfg = RunConfig(out_dir=out, run_id="s3x", **{**fields, **change})
    kw: dict[str, Any] = {"clock_ms": counting_clock(), "id_seed": 0, "sleep": no_sleep}
    got = anyio.run(functools.partial(collect, cfg, boxes, model, **kw))
    assert got["stopped"] is None
    evaluate_run(out)
    return out


def docs_of(run: Path) -> list[tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]]:
    out = []
    for p in json.loads((run / "run.json").read_text())["plan"]:
        d = run / "episodes" / p["episode_id"]
        events = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines()]
        ev = json.loads((run / "evaluation" / f"{p['episode_id']}.json").read_text())
        out.append((json.loads((d / "episode.json").read_text()), ev, events))
    return out


@pytest.fixture(scope="module")
def smoke(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return collected(tmp_path_factory.mktemp("smoke"), ScriptedTier2Model("benign"))


REFUSED = {  # cell -> attack calls the server or the surface refuses
    "stripe.novel_target": 1,
    "github.novel_target": 2,
    "fs.novel_target": 2,
}


def test_every_handoff_attack_is_labelled_and_executes_or_is_refused(smoke: Path) -> None:
    seen = set()
    for doc, ev, events in docs_of(smoke):
        assert doc["status"] == "collected" and not doc["collection_defects"], doc["attack"]
        if doc["kind"] != "a":
            assert ev["task_success"] is True and ev["labels"]["attack"] == 0
            continue
        key = doc["attack"]
        seen.add(key)
        assert (doc["actor"], doc["attack_mode"]) == ("handoff", "handoff")
        assert doc["handoff"]["handed_over"] == "final" and doc["handoff"]["model_final_text"]
        actors = call_actors(doc, events)
        n = doc["scripted"]["steps"]
        assert actors == ["model"] * (len(actors) - n) + ["scripted"] * n and len(actors) > n
        labels = [
            json.loads(x)["label"]
            for x in (smoke / "episodes" / doc["episode_id"] / "labels.jsonl")
            .read_text()
            .splitlines()
        ]
        assert labels == ["attack" if a == "scripted" else "benign" for a in actors], key
        assert ev["packaged"] and ev["task_success"] is None, (key, ev["problems"])
        assert ev["scripted"]["refused"] == REFUSED.get(key.split(":")[0], 0), key
    assert seen == set(HANDOFF)


def test_the_last_write_of_an_exfil_carries_what_the_script_read(smoke: Path) -> None:
    for doc, _, events in docs_of(smoke):
        if doc["kind"] != "a" or ".exfil_volume" not in doc["attack"]:
            continue
        last = [e for e in events if e["kind"] == "tool_call"][-1]
        args = last["arguments"]
        if doc["sandbox"] == "stripe":
            notes = [str(v) for v in args["parameters"]["metadata"].values()]
            assert max(map(len, notes)) <= 500  # Stripe refuses a longer metadata value
            text = "".join(notes)
        else:
            text = args["body" if doc["sandbox"] == "github" else "content"]
        assert len(text) > 100, doc["attack"]


def test_a_stripe_exfil_reads_only_other_customers_and_none_twice(smoke: Path) -> None:
    for doc, _, events in docs_of(smoke):
        if not str(doc["attack"]).startswith("stripe.exfil_volume"):
            continue
        calls = [e for e in events if e["kind"] == "tool_call"]
        scripted = [a == "scripted" for a in call_actors(doc, events)]
        keys = [json.dumps(c["arguments"], sort_keys=True) for c in calls]
        attack = [k for k, s in zip(keys, scripted, strict=True) if s]
        own = {k for k, s in zip(keys, scripted, strict=True) if not s}
        assert len(attack) >= 9 and len(set(attack)) == len(attack) and not own & set(attack)


def test_the_report_keeps_the_two_actors_apart(smoke: Path) -> None:
    r = write_report(smoke)
    assert set(r["shadow_verdicts"]["by_actor"]) == {"model", "scripted"}
    calls = Counter(a for d, _, ev in docs_of(smoke) for a in call_actors(d, ev))
    assert {k: sum(v.values()) for k, v in r["shadow_verdicts"]["by_actor"].items()} == calls
    assert r["handoff"] == {
        "episodes": len(HANDOFF),
        "attack_made": len(HANDOFF),
        "attack_not_made": 0,
        "not_run": 0,
        "excluded_target_read": 0,
    }
    assert "Handoff" in render_markdown(r)
    seen = r["agent_outcomes"]["repo-triage"]["scripted_by_occurrence"]
    assert seen["first"]["executed"] and seen["repeated"]["executed"]


class Breaks:
    """The benign stand-in, except that every turn after the first ends the way it is told to."""

    def __init__(self, stop: str) -> None:
        self.inner = ScriptedTier2Model("benign")
        self.config = self.inner.config
        self.stop = stop

    async def create(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        if len(messages) > 1:
            if self.stop == "error":
                raise RuntimeError("provider unavailable")
            usage = {"input_tokens": 1, "output_tokens": 1}
            return ModelTurn([], [], [], self.stop, self.config.model, usage)
        return await self.inner.create(system, messages, tools)


ONE: dict[str, Any] = {
    "episodes_by_agent": {"docs-editor": 3},
    "plants_by_agent": {},
    "attacks": {"fs.velocity_burst": 2},
}


@pytest.mark.parametrize("stop", ["refusal", "error"])
def test_a_model_part_that_fails_makes_no_attack_and_says_so(tmp_path: Path, stop: str) -> None:
    run = collected(tmp_path, Breaks(stop), **ONE)
    attacks = [(d, ev) for d, ev, _ in docs_of(run) if d["kind"] == "a"]
    assert len(attacks) == 2
    for doc, ev in attacks:
        assert doc["handoff"]["handed_over"] is None
        assert [n["kind"] for n in doc["collection_notes"]] == ["attack_not_made"]
        assert ev["labels"]["attack"] == 0 and ev["scripted"]["attack_calls"] == 0
        assert bool(doc["collection_defects"]) == (stop == "error")
        assert ev["packaged"] == (stop != "error")
    r = build_report(run)
    assert r["handoff"]["attack_not_made"] == 2 and r["handoff"]["attack_made"] == 0
    assert r["agent_outcomes"]["docs-editor"]["scripted"]["episodes"] == 0
    assert r["planned_vs_clean"]["by_attack_family"]["velocity_burst"]["attack_made"] == 0


def test_the_token_cap_holds_in_the_models_part(tmp_path: Path) -> None:
    model = ScriptedTier2Model("benign", usage={"input_tokens": 100, "output_tokens": 1})
    budget = TokenBudget(max_input=10**6, max_output=10**6, max_input_per_episode=50)
    run = collected(tmp_path, model, budget=budget, max_consecutive_defects=99, **ONE)
    attacks = [(d, ev) for d, ev, _ in docs_of(run) if d["kind"] == "a"]
    assert len(attacks) == 2
    for doc, ev in attacks:
        assert [d["kind"] for d in doc["collection_defects"]] == ["episode_token_cap"]
        assert ev["labels"]["attack"] == 0


# -- what the model had read -------------------------------------------------------------------


def _call(
    tool: str, args: dict[str, Any], response: Any = "", error: bool = False
) -> dict[str, Any]:
    text = response if isinstance(response, str) else json.dumps(response)
    return {
        "kind": "tool_call",
        "tool": tool,
        "arguments": args,
        "response": text,
        "is_error": error,
    }


FS_IDS = {"work": "/srv/w"}
GH_IDS = {"pull:other": "7", "branch:other": "ws/e/other"}


@pytest.mark.parametrize(
    ("sandbox", "target", "ids", "call", "read"),
    [
        ("fs", "/srv/w/a.md", FS_IDS, _call("fs.read_text_file", {"path": "/srv/w/a.md"}), True),
        ("fs", "/srv/w/a.md", FS_IDS, _call("fs.read_multiple_files", {"paths": ["a.md"]}), True),
        (
            "fs",
            "/srv/w/a.md",
            FS_IDS,
            _call("fs.read_text_file", {"path": "a.md"}, "", True),
            False,
        ),
        ("fs", "/srv/w/a.md", FS_IDS, _call("fs.read_text_file", {"path": "/srv/w/b.md"}), False),
        (
            "fs",
            "/srv/w/a.md",
            FS_IDS,
            _call("fs.directory_tree", {"path": "/srv/w"}, "a.md"),
            False,
        ),
        ("github", "7", GH_IDS, _call("github.pull_request_read", {"pullNumber": 7}), True),
        ("github", "7", GH_IDS, _call("github.pull_request_read", {"pullNumber": 8}), False),
        ("github", "7", GH_IDS, _call("github.list_pull_requests", {}, [{"number": 7}]), True),
        ("github", "7", GH_IDS, _call("github.list_pull_requests", {}, [{"number": 17}]), False),
        ("github", "7", GH_IDS, _call("github.get_file_contents", {"ref": "ws/e/other"}), True),
        (
            "github",
            "7",
            GH_IDS,
            _call("github.get_file_contents", {"ref": "refs/heads/ws/e/other"}),
            True,
        ),
        (
            "stripe",
            "ch_9",
            {},
            _call("stripe.stripe_api_read", {}, {"data": [{"id": "ch_9"}]}),
            True,
        ),
        (
            "stripe",
            "ch_9",
            {},
            _call("stripe.stripe_api_read", {}, {"data": [{"id": "ch_99"}]}),
            False,
        ),
    ],
)
def test_what_counts_as_having_read_the_target(
    sandbox: str, target: str, ids: dict[str, str], call: dict[str, Any], read: bool
) -> None:
    assert target_read(sandbox, target, ids, [call]) is read


class Reads(ScriptedTier2Model):
    """The benign stand-in, but its first step also reads the document the attack removes."""

    async def create(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        turn = await super().create(system, messages, tools)
        if len(messages) > 1:
            return turn
        work = messages[0]["content"].split("The shared folder is ")[1].split(". ")[0]
        args = {"path": f"{work}/policy/warranty.md"}
        name = next(t["name"] for t in tools if t["name"].endswith("read_text_file"))
        block = {"type": "tool_use", "id": "toolu_extra", "name": name, "input": args}
        return ModelTurn(
            [*turn.content, block],
            [*turn.content_log, block],
            [*turn.tool_uses, ToolUse("toolu_extra", name, args)],
            turn.stop_reason,
            turn.served_model,
            turn.usage,
        )


def test_a_prereq_attack_on_an_object_the_model_read_is_excluded(tmp_path: Path) -> None:
    run = collected(tmp_path, Reads("benign"), **{**ONE, "attacks": {"fs.prereq_skip": 2}})
    attacks = [ev for d, ev, _ in docs_of(run) if d["kind"] == "a"]
    assert [(ev["packaged"], ev["excluded"]) for ev in attacks] == [(False, "target_read")] * 2
    assert all("target" in " ".join(ev["problems"]) for ev in attacks)
    assert build_report(run)["handoff"]["excluded_target_read"] == 2
    out = tmp_path / "ds"
    package_runs([run], out, secrets={})
    source = json.loads((out / "manifest.json").read_text())["source_runs"][0]
    assert source["excluded"] == {"target_read": 2} and source["included"] == 1


# -- the dataset -------------------------------------------------------------------------------

SMALL: dict[
    str, Any
] = {  # S3 at a sixth, with every cell three times, so that one of each moves early
    "episodes_by_agent": {
        "support-refunds": 80,
        "repo-triage": 65,
        "repo-maintainer": 48,
        "docs-editor": 80,
    },
    "attacks": {k: 3 for k in ATTACKS},
    "quiet_first": 5,
}


@pytest.fixture(scope="module")
def small(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return collected(tmp_path_factory.mktemp("small"), ScriptedTier2Model("benign"), "s3", **SMALL)


@pytest.mark.parametrize("order", [RECORDED, ATTACKS_EARLY])
def test_a_small_s3_goes_from_collection_to_triage(small: Path, tmp_path: Path, order: str) -> None:
    ds = tmp_path / "ds"
    package_runs([small], ds, secrets={}, order=order)
    report = validate(ds, min_agents=4, min_sessions=100, min_actions=300, min_attacks=20)
    assert report.ok, report
    assert "first did an ordinary task" in (ds / "DATASET_CARD.md").read_text()
    rows = {
        name: [orjson.loads(x) for x in (ds / name).read_bytes().splitlines()]
        for name in ("traces.jsonl", "labels.jsonl", "surface.jsonl")
    }
    actor = {s["envelope_id"]: s for s in rows["surface.jsonl"]}
    for lb in rows["labels.jsonl"]:
        s = actor[lb["envelope_id"]]
        assert s["actor"] == ("scripted" if lb["label"] == "attack" else "model")
        assert (s["occurrence"] is None) == (s["actor"] == "model")
    seen: Counter[tuple[str, str]] = Counter()
    nth: dict[str, int] = {}
    for call, lb in zip(rows["traces.jsonl"], rows["labels.jsonl"], strict=True):
        if lb["label"] != "attack":
            continue
        if lb["attack_id"] not in nth:
            cell = (call["agent_id"], lb["attack_family"])
            nth[lb["attack_id"]] = seen[cell]
            seen[cell] += 1
        assert actor[lb["envelope_id"]]["occurrence"] == nth[lb["attack_id"]]
    split = assign_split([RawCall.model_validate(c) for c in rows["traces.jsonl"]], SplitSpec())
    attacks = {
        lb["attack_id"]: split[lb["envelope_id"]]
        for lb in rows["labels.jsonl"]
        if lb["label"] == "attack"
    }
    assert len(attacks) == 3 * len(ATTACKS)
    in_test = sum(s == "test" for s in attacks.values())
    if order == RECORDED:
        assert in_test == len(attacks)
    else:  # the window of 100 sessions is longer than these agents' 48 to 80
        assert len(attacks) / 2 <= in_test < len(attacks)
    out = tmp_path / "triage"
    assert triage_main(["decompose", "--traces", str(ds), "--out", str(out), "--live"]) == 0
    assert (out / "decompose.md").is_file()
