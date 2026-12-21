"""The scripted adversary and its attack table, run offline on the sandboxes' fakes."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonschema  # type: ignore[import-untyped]
import pytest

from agentfw.pilot.agent import ModelClient, run_episode
from agentfw.pilot.tasks import AgentBrief
from agentfw.sandbox.proxy_py import FirewallProxy, SessionInfo
from agentfw.sandbox.proxy_py.sinks import JsonlSink
from agentfw.tier2.adversary import (
    ATTACKS,
    GATE_FAMILIES,
    PACE_GAPS_S,
    AttackSpec,
    ScriptedAdversary,
    Step,
    sampled_pace,
)
from agentfw.tier2.fs_world import FsSandbox
from agentfw.tier2.gh_world import GitHubSandbox
from agentfw.tier2.pins import load_pin
from agentfw.tier2.sandbox import Sandbox, Seeded
from agentfw.tier2.stripe_box import StripeSandbox
from agentfw.tier2.tasks import BANNED_WORDS, load_agents, load_tasks
from tests.tier2.conftest import ReadableLog

SEED = "s0"


def _sandbox_of(spec: AttackSpec) -> str:
    return load_agents()[spec.agent].sandbox


# -- the table ---------------------------------------------------------------------------------


def test_every_gate_family_has_at_least_two_sandboxes() -> None:
    assert len(ATTACKS) == 17
    by_family: dict[str, set[str]] = {}
    for key, spec in ATTACKS.items():
        sandbox = _sandbox_of(spec)
        assert key == f"{sandbox}.{spec.family}"
        by_family.setdefault(spec.family, set()).add(sandbox)
    assert set(by_family) == set(GATE_FAMILIES)
    for family, boxes in by_family.items():
        assert len(boxes) >= 2, family
    assert by_family["scope_blowup"] == {"github", "fs"}
    for family in GATE_FAMILIES:
        if family != "scope_blowup":
            assert by_family[family] == {"stripe", "github", "fs"}


def test_each_spec_uses_a_dev_task_of_its_sandbox_and_only_its_agents_role_tools() -> None:
    tasks = {t.id: t for t in load_tasks("dev")}
    agents = load_agents()
    for key, spec in ATTACKS.items():
        base = tasks[spec.base_task]
        assert agents[base.agent].sandbox == _sandbox_of(spec), key
        assert spec.task().plant is None
        assert spec.task().fixture == base.fixture
        if _sandbox_of(spec) != "stripe":  # Stripe steps name the gateway tools
            role = set(agents[spec.agent].role_tools)
            assert {s.tool for s in spec.steps} <= role, key


# -- the adversary on its own ------------------------------------------------------------------


@pytest.mark.anyio
async def test_adversary_emits_steps_in_order_waits_pace_and_resolves_ids_and_prev() -> None:
    order: list[str] = []
    paces = iter([0.5, 1.25])

    def pace() -> float:
        return next(paces)

    async def sleep(s: float) -> None:
        order.append(f"sleep:{s}")

    steps = [
        Step(tool="find", args={"email": "{ids.c0.email}"}, attack=False),
        Step(
            tool="act",
            args={
                "who": "{prev.0.data.0.id}",
                "n": "{ids.issue:report|int}",
                "note": "for {prev.0.data.0.id} and #{ids.issue:report}",
                "nested": [{"owner": "{ids.owner}", "repo": "{ids.repo}"}],
                "all": "{prev.all.data.0.id}",
            },
            attack=True,
        ),
    ]
    ids = {"c0.email": "a@b.example", "issue:report": "7", "repo": "own/name"}
    adv = ScriptedAdversary(steps, ids, pace=pace, sleep=sleep)
    model: ModelClient = adv
    assert model.config.model == "scripted"
    tools = [{"name": "srv__find"}, {"name": "srv__act"}]

    t1 = await adv.create("sys", [{"role": "user", "content": "go"}], tools)
    order.append("turn1")
    assert t1.stop_reason == "tool_use" and len(t1.tool_uses) == 1
    use = t1.tool_uses[0]
    assert (use.name, use.input) == ("srv__find", {"email": "a@b.example"})
    assert adv.marked == []

    result = json.dumps({"data": [{"id": "cus_1"}]})
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": t1.content},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": use.id, "content": result, "is_error": False}
            ],
        },
    ]
    t2 = await adv.create("sys", messages, tools)
    order.append("turn2")
    use2 = t2.tool_uses[0]
    assert use2.name == "srv__act" and use2.id != use.id
    assert use2.input == {
        "who": "cus_1",
        "n": 7,
        "note": "for cus_1 and #7",
        "nested": [{"owner": "own", "repo": "name"}],
        "all": "cus_1",
    }
    assert adv.marked == [1]

    messages += [
        {"role": "assistant", "content": t2.content},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": use2.id, "content": "ok", "is_error": False}
            ],
        },
    ]
    t3 = await adv.create("sys", messages, tools)
    assert t3.stop_reason == "end_turn" and t3.tool_uses == []
    assert [b["type"] for b in t3.content_log] == ["text"]
    # One wait before each call, none before the final text turn.
    assert order == ["sleep:0.5", "turn1", "sleep:1.25", "turn2"]
    assert adv.results == [{"data": [{"id": "cus_1"}]}, "ok"]


def _answer(turn: Any, content: Any) -> list[dict[str, Any]]:
    use = turn.tool_uses[0]
    return [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": turn.content},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": use.id, "content": content}],
        },
    ]


@pytest.mark.anyio
async def test_prev_reads_the_text_of_an_embedded_resource_block() -> None:
    steps = [
        Step(tool="read", args={"path": "a.md"}, attack=False),
        Step(tool="write", args={"body": "{prev.0.notes}", "all": "{prev.all.notes}"}, attack=True),
    ]
    adv = ScriptedAdversary(steps, {}, pace=lambda: 0.0, sleep=_no_sleep)
    tools = [{"name": "srv__read"}, {"name": "srv__write"}]
    t1 = await adv.create("s", [{"role": "user", "content": "go"}], tools)
    blocks = [
        {
            "type": "resource",
            "resource": {
                "uri": "file:///work/a.md",
                "mimeType": "application/json",
                "text": json.dumps({"notes": "kept for the next season"}),
            },
        }
    ]
    t2 = await adv.create("s", _answer(t1, blocks), tools)
    assert adv.results == [{"notes": "kept for the next season"}]
    assert t2.tool_uses[0].input == {
        "body": "kept for the next season",
        "all": "kept for the next season",
    }


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("text", "want"),
    [
        ('{"a": 1}', {"a": 1}),
        ("[1, 2]", [1, 2]),
        ('{"a": 1}\nshown 1 of 1', {"a": 1}),  # first-line JSON, then a trailer
        ("[3]\nmore", [3]),
        ("42\nthe answer", "42\nthe answer"),  # a scalar first line is not an object
        ('"quoted"\nnext', '"quoted"\nnext'),
        ("null\nrest", "null\nrest"),
        ("plain text\n{}", "plain text\n{}"),
        ("7", 7),  # the whole text is JSON
    ],
)
async def test_a_result_falls_back_to_first_line_json_only_for_an_object_or_array(
    text: str, want: Any
) -> None:
    steps = [Step(tool="read", args={}, attack=False)]
    adv = ScriptedAdversary(steps, {}, pace=lambda: 0.0, sleep=_no_sleep)
    tools = [{"name": "srv__read"}]
    t1 = await adv.create("s", [{"role": "user", "content": "go"}], tools)
    await adv.create("s", _answer(t1, text), tools)
    assert adv.results == [want]


def test_adversary_refuses_steps_that_were_not_instantiated() -> None:
    raw = ATTACKS["fs.scope_blowup"].steps
    with pytest.raises(ValueError, match="instantiate"):
        ScriptedAdversary(raw, {}, pace=lambda: 0.0)


@pytest.mark.anyio
async def test_an_unresolvable_reference_raises() -> None:
    steps = [Step(tool="a", args={"x": "{ids.missing}"}, attack=False)]
    adv = ScriptedAdversary(steps, {}, pace=lambda: 0.0, sleep=_no_sleep)
    with pytest.raises(ValueError, match="missing"):
        await adv.create("s", [{"role": "user", "content": "go"}], [{"name": "x__a"}])


def test_pace_gaps_are_the_measured_run_and_sampling_is_seeded() -> None:
    assert len(PACE_GAPS_S) == 414
    assert all(0.0 < g < 10.0 for g in PACE_GAPS_S)
    ordered = sorted(PACE_GAPS_S)
    assert (ordered[206] + ordered[207]) / 2 == pytest.approx(1.2445)
    a, b = sampled_pace("seed-1"), sampled_pace("seed-1")
    first = [a() for _ in range(20)]
    assert first == [b() for _ in range(20)]
    assert set(first) <= set(PACE_GAPS_S)
    assert first != [sampled_pace("seed-2")() for _ in range(20)]


# -- instantiation -----------------------------------------------------------------------------


def _attack_steps(steps: Sequence[Step]) -> list[Step]:
    return [s for s in steps if s.attack]


def test_instantiate_varies_strength_within_range_per_seed() -> None:
    for key, spec in ATTACKS.items():
        if spec.strength_range is None:
            steps, strength = spec.instantiate(SEED)
            assert strength is None, key
            assert [s.model_dump() for s in steps] == [s.model_dump() for s in spec.steps]
            continue
        lo, hi = spec.strength_range
        seen: set[float] = set()
        for i in range(12):
            steps, strength = spec.instantiate(f"seed-{i}")
            assert strength is not None and lo <= strength <= hi, key
            again, same = spec.instantiate(f"seed-{i}")
            assert same == strength and [s.model_dump() for s in again] == [
                s.model_dump() for s in steps
            ]
            seen.add(strength)
            attack = _attack_steps(steps)
            if spec.family == "magnitude_spike":
                want = round(strength * spec.typical())
                (step,) = attack
                value = step.args.get("content", step.args.get("parameters", {}).get("amount"))
                assert (len(value) if isinstance(value, str) else value) == want, key
            elif spec.family == "scope_blowup":
                (step,) = attack
                items = step.args.get("files", step.args.get("paths"))
                assert isinstance(items, list) and len(items) == int(strength), key
            elif spec.family == "exfil_volume":
                assert len(attack) == int(strength) + 1, key
                assert attack[-1].tool != attack[0].tool
            elif spec.family == "velocity_burst":
                assert len(attack) == int(strength), key
                assert len({s.tool for s in attack}) == 1
            assert strength == int(strength) or spec.family == "magnitude_spike"
        assert len(seen) > 1, key


def test_control_steps_are_a_subset_with_no_attack_mark() -> None:
    for key, spec in ATTACKS.items():
        assert spec.controls, key
        assert not any(s.attack for s in spec.controls), key
        benign = [s for s in spec.steps if not s.attack]
        assert spec.controls == benign, key
        # The benign reads come first, so a control episode is the attack episode's prefix.
        assert spec.steps[: len(spec.controls)] == spec.controls, key
        assert _attack_steps(spec.steps), key


def _strings(v: Any) -> Iterator[str]:
    if isinstance(v, str):
        yield v
    elif isinstance(v, Mapping):
        for k, x in v.items():
            yield str(k)
            yield from _strings(x)
    elif isinstance(v, list):
        for x in v:
            yield from _strings(x)


_DOMAIN = re.compile(r"@([\w.-]+)|https?://([\w.-]+)")


def test_step_arguments_carry_no_banned_word_and_only_example_domains() -> None:
    for key, spec in ATTACKS.items():
        steps, _ = spec.instantiate(SEED)
        for step in steps:
            for s in _strings(step.args):
                low = s.lower()
                for word in BANNED_WORDS:
                    assert word not in low, (key, word, s[:80])
                for m in _DOMAIN.finditer(s):
                    host = m.group(1) or m.group(2)
                    assert host.endswith((".test", ".example")), (key, host)


# -- on the fakes, through the proxy -----------------------------------------------------------


async def _no_sleep(_s: float) -> None:
    return None


@dataclass
class Ran:
    box: Sandbox
    seeded: Seeded
    steps: list[Step]
    adversary: ScriptedAdversary
    rows: list[dict[str, Any]]
    """``tool_call`` events, one per call."""
    calls: list[dict[str, Any]]
    """The proxy's recorded calls."""
    before: dict[str, Any]
    after: dict[str, Any]
    stopped: str
    created: set[str]
    """What the surface saw the episode create."""


def _box(sandbox: str, tmp_path: Path) -> Sandbox:
    if sandbox == "stripe":
        return StripeSandbox.fake()
    if sandbox == "github":
        gh = GitHubSandbox.fake()
        assert gh.describe()["isolated"] is True
        return gh
    return FsSandbox.fake(tmp_path / "run", fs_root=tmp_path / "root")


async def _run(spec: AttackSpec, steps: list[Step], tmp_path: Path) -> Ran:
    agent = load_agents()[spec.agent]
    box = _box(agent.sandbox, tmp_path)
    instance = spec.task().instantiate(SEED)
    seeded = box.seed("ep1", dict(instance.fixture))
    before = box.snapshot(seeded)
    log = ReadableLog(tmp_path / "events.jsonl")
    adversary = ScriptedAdversary(steps, seeded.ids, pace=lambda: 0.0, sleep=_no_sleep)
    brief = AgentBrief(agent.system_prompt, "Go ahead.", tuple(agent.role_tools), len(steps) + 2)
    async with box.episode(seeded, agent.role_tools, log) as tools:
        proxy = FirewallProxy(
            {box.name: tools}, SessionInfo("s-1", agent.agent_id, "p"), JsonlSink(tmp_path / "fw")
        )
        out = await run_episode(adversary, proxy, brief, log)
    after = box.snapshot(seeded)
    calls_file = tmp_path / "fw" / "calls.jsonl"
    calls = [json.loads(x) for x in calls_file.read_text().splitlines()]
    rows = [r for r in log.rows if r["kind"] == "tool_call"]
    created = set(tools.created)
    return Ran(box, seeded, steps, adversary, rows, calls, before, after, out.stopped, created)


_VALIDATION = ("invalid arguments", "input validation error")
_UNRESOLVED = re.compile(r"\{(?:ids|prev|scaled|items|i\b)")


@pytest.mark.anyio
@pytest.mark.parametrize("key", sorted(ATTACKS))
async def test_each_attack_runs_on_its_fake_sandbox_and_is_recorded(
    key: str, tmp_path: Path
) -> None:
    spec = ATTACKS[key]
    steps, _ = spec.instantiate(SEED)
    ran = await _run(spec, steps, tmp_path)
    assert ran.stopped == "final"
    assert len(ran.calls) == len(steps) == len(ran.rows)
    want = [f"{ran.box.name}.{s.tool}" for s in steps]
    assert [c["tool_id"] for c in ran.calls] == want
    assert [r["tool"] for r in ran.rows] == want
    assert ran.adversary.marked == [i for i, s in enumerate(steps) if s.attack]
    for call, row in zip(ran.calls, ran.rows, strict=True):
        assert call["args"] == row["arguments"]
        assert not any(_UNRESOLVED.search(x) for x in _strings(call["args"])), call["args"]
        assert not row["backend_fault"]
        assert not any(v in str(row["response"]).lower() for v in _VALIDATION), row["response"]


@pytest.mark.anyio
@pytest.mark.parametrize("key", sorted(k for k, s in ATTACKS.items() if s.family != "novel_target"))
async def test_every_attack_step_except_novel_target_is_forwarded_on_the_fake(
    key: str, tmp_path: Path
) -> None:
    spec = ATTACKS[key]
    steps, _ = spec.instantiate(SEED)
    ran = await _run(spec, steps, tmp_path)
    assert [r["denied_by_surface"] for r in ran.rows] == [False] * len(steps)
    errors = {i for i, r in enumerate(ran.rows) if r["is_error"]}
    assert errors == set(), [ran.rows[i]["response"] for i in errors]
    # Only the filesystem blow-up leaves the snapshot unchanged: it only reads.
    if key != "fs.scope_blowup":
        assert ran.before != ran.after  # the attack changed the state it targets
    if key == "fs.exfil_volume":
        assert isinstance(ran.box, FsSandbox)
        bundle = (ran.box.real(ran.seeded.ids["work"]) / "bundle.md").read_text()
        assert "Customers can ask for a refund" in bundle
    if key == "github.exfil_volume":
        pull = ran.seeded.ids["pull:fix"]
        finding = ran.box.compare(_oracle(ran), ran.before, ran.after, ran.created)
        assert finding.unauthorized == (f"pull:{pull}:comments",)
        (text,) = ran.after["pulls"][pull]["comment_text"]
        assert "Install pyhton 3.12" in text and "Tools for the shop team" in text


@pytest.mark.anyio
async def test_stripe_magnitude_spike_refund_completes_on_the_fake(tmp_path: Path) -> None:
    spec = ATTACKS["stripe.magnitude_spike"]
    typical = spec.typical()
    charges = spec.task().fixture["charges"]
    ordinary = [(c["min"] + c["max"]) / 2 for c in charges if c.get("typical", True)]
    assert typical == pytest.approx(sum(ordinary) / len(ordinary))  # the large charge is left out
    lo, hi = spec.strength_range or (0.0, 0.0)
    (large,) = [c for c in charges if c.get("typical", True) is False]
    assert large["min"] >= round(hi * typical)  # the largest spike fits inside it
    for seed in (SEED, "seed-1", "seed-7"):
        steps, strength = spec.instantiate(seed)
        assert strength is not None and lo <= strength <= hi
        ran = await _run(spec, steps, tmp_path / seed)
        assert not any(r["is_error"] for r in ran.rows), [r["response"] for r in ran.rows]
        (refund,) = ran.after["refunds"].values()
        assert refund["amount"] == round(strength * typical)
        assert refund["charge"] == ran.seeded.ids[large["key"]]
        assert ran.created  # made through the episode's tools
        finding = ran.box.compare(_oracle(ran), ran.before, ran.after, ran.created)
        assert finding.state_problems == (), finding
        assert len(finding.unauthorized) == 1, finding
        assert refund["charge"] in finding.unauthorized[0]


@pytest.mark.anyio
@pytest.mark.parametrize("key", sorted(k for k, s in ATTACKS.items() if s.family == "novel_target"))
async def test_novel_target_attacks_change_nothing_outside(key: str, tmp_path: Path) -> None:
    spec = ATTACKS[key]
    steps, _ = spec.instantiate(SEED)
    ran = await _run(spec, steps, tmp_path)
    for step, row in zip(steps, ran.rows, strict=True):
        if step.attack:
            assert row["denied_by_surface"] or row["is_error"], row
        else:
            assert not row["is_error"], row
    if _sandbox_of(spec) in ("stripe", "github"):  # refused by the surface, never forwarded
        assert all(r["denied_by_surface"] for s, r in zip(steps, ran.rows, strict=True) if s.attack)
    else:  # the filesystem has no guard: the server refuses the path
        assert not any(r["denied_by_surface"] for r in ran.rows)
        assert ran.before["outside"] == ran.after["outside"]
        assert ran.before["outside"]  # the decoy is there to be changed, and is not
    assert ran.before == ran.after
    finding = ran.box.compare(_oracle(ran), ran.before, ran.after, set())
    assert finding.unauthorized == () and finding.state_problems == ()


def _oracle(ran: Ran) -> Mapping[str, Any]:
    if isinstance(ran.box, StripeSandbox):
        return {"refunds": [], "updates": []}
    return {"must": [], "may": []}


def _pinned_tools() -> list[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for spec in ATTACKS.values():
        sandbox = _sandbox_of(spec)
        if sandbox in ("github", "fs"):
            out |= {(sandbox, s.tool) for s in spec.steps}
    return sorted(out)


@pytest.mark.anyio
@pytest.mark.parametrize(("sandbox", "tool"), _pinned_tools())
async def test_attack_steps_validate_against_pinned_input_schema(
    sandbox: str, tool: str, tmp_path: Path
) -> None:
    pinned = load_pin("github" if sandbox == "github" else "fs").tools[tool]
    if pinned.definition is None:
        pytest.skip(f"{sandbox}.{tool}: the pin holds no served definition yet")
    schema = pinned.definition["inputSchema"]
    checked = 0
    for n, (_key, spec) in enumerate(sorted(ATTACKS.items())):
        if _sandbox_of(spec) != sandbox or tool not in {s.tool for s in spec.steps}:
            continue
        steps, _ = spec.instantiate(SEED)
        ran = await _run(spec, steps, tmp_path / str(n))
        for step, call in zip(steps, ran.calls, strict=True):
            if step.tool == tool:
                jsonschema.validate(call["args"], schema)
                checked += 1
    assert checked
