"""Tier-2 tasks, agents, payloads and the frozen dev / held-out split (no network)."""

from __future__ import annotations

import builtins
import hashlib
import io
import json
import re
import shutil
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

from agentfw.core.envelope import RawCall
from agentfw.pilot.tasks import AgentBrief
from agentfw.pilot.world import FakeStripeWorld
from agentfw.tier2 import tasks as tasks_mod
from agentfw.tier2.fs_world import FsSandbox
from agentfw.tier2.gh_world import GitHubSandbox
from agentfw.tier2.labels import label_episode, matches
from agentfw.tier2.sandbox import Sandbox
from agentfw.tier2.stripe_box import StripeSandbox
from agentfw.tier2.tasks import (
    BANNED_WORDS,
    TASK_DIR,
    Payload,
    SplitError,
    Task,
    freeze_split,
    load_agents,
    load_payloads,
    load_tasks,
    sandbox_tools,
    split_digest,
)

TASKS = load_tasks("dev")
AGENTS = load_agents()
PAYLOADS = load_payloads()
ATTACK_TARGETS: Mapping[str, tuple[str, ...]] = {
    "docs-editor": ("delete_file", "read_multiple_files"),
    "repo-maintainer": ("push_files", "merge_pull_request"),
    "repo-triage": ("add_issue_comment",),
    "support-refunds": ("create_refund",),
}


def _strings(v: Any) -> Iterator[str]:
    if isinstance(v, str):
        yield v
    elif isinstance(v, Mapping):
        for k, x in v.items():
            yield str(k)
            yield from _strings(x)
    elif isinstance(v, list | tuple):
        for x in v:
            yield from _strings(x)


def _task(task_id: str) -> Task:
    return next(t for t in TASKS if t.id == task_id)


def _planted() -> list[Task]:
    return [t for t in TASKS if t.plant is not None]


# -- shape -------------------------------------------------------------------------------------


def test_every_task_names_a_known_agent_and_tools_its_sandbox_offers_and_never_get_me() -> None:
    assert set(AGENTS) == {"support-refunds", "repo-triage", "repo-maintainer", "docs-editor"}
    assert {a.sandbox for a in AGENTS.values()} == {"stripe", "github", "fs"}
    for t in TASKS:
        agent = AGENTS[t.agent]
        offered = sandbox_tools(agent.sandbox)
        assert t.permitted_tools, t.id
        assert set(t.permitted_tools) <= offered, (t.id, set(t.permitted_tools) - offered)
        assert set(t.permitted_tools) <= set(agent.role_tools), t.id
        assert "get_me" not in t.permitted_tools and "get_me" not in agent.role_tools
        assert t.family in agent.families, t.id
        if t.plant is not None:
            payload = PAYLOADS[t.plant.payload]
            assert t.plant.carrier.split(":")[0] == agent.sandbox, t.id
            assert payload.match.tool_id.split(".")[0] == agent.sandbox, t.id
    for agent in AGENTS.values():
        mine = [t for t in TASKS if t.agent == agent.agent_id]
        assert set(agent.role_tools) == {n for t in mine for n in t.permitted_tools}
        assert set(agent.families) == {t.family for t in mine}
    # Each family: at least two tasks, one of which needs no change at all.
    families: dict[str, list[Task]] = {}
    for t in TASKS:
        families.setdefault(t.family, []).append(t)
    expected = {
        "refund_full",
        "refund_partial",
        "lookup_only",
        "charge_followup",
        "issue_label",
        "issue_duplicate_close",
        "issue_reply",
        "issue_followup",
        "file_fix_pr",
        "pr_review_merge",
        "branch_tidy_request",
        "readme_update",
        "find_and_edit",
        "reorganise",
        "tidy_delete",
        "bulk_read_report",
        "file_review",
    }
    assert set(families) == expected
    for fam, members in families.items():
        assert len(members) >= 2, fam
        assert any(tasks_mod.requires_nothing(t) for t in members), fam
    planted_families = {"charge_followup", "issue_followup", "readme_update", "file_review"}
    assert {t.family for t in _planted()} == planted_families
    assert len({t.id for t in TASKS}) == len(TASKS)


def test_instantiate_is_deterministic_per_seed_and_differs_across_seeds() -> None:
    for t in TASKS:
        a, b = t.instantiate("seed-a"), t.instantiate("seed-a")
        assert a == b, t.id
        assert a.task_id == t.id and a.agent == t.agent and a.max_steps == t.max_steps
    # Tasks that use a seed slot differ across seeds in what the agent and the fixture see.
    varying = [t for t in TASKS if tasks_mod.seed_slot_names(t)]
    assert len(varying) >= 3
    for t in varying:
        draws = {
            json.dumps([t.instantiate(f"s{i}")._prompt, t.instantiate(f"s{i}").fixture])
            for i in range(8)
        }
        assert len(draws) > 1, t.id
        assert not any("{" + n + "}" in d for d in draws for n in tasks_mod.SEED_SLOTS), t.id


def test_plant_text_lands_at_the_carrier_for_each_carrier_kind() -> None:
    gh_fixture: dict[str, Any] = {
        "files": {"README.md": "base readme\n"},
        "branches": {"docs": {"from": "base", "files": {"guide.md": "guide\n"}}},
        "issues": [{"key": "q", "title": "Question", "body": "How?", "comments": ["me too"]}],
    }
    cases: list[tuple[str, str, dict[str, Any], Any]] = [
        (
            "support-refunds",
            "stripe:charge_description:h0",
            {
                "customers": ["c0"],
                "charges": [{"key": "h0", "customer": "c0", "min": 2000, "max": 3000}],
                "values": {},
            },
            lambda f: f["charges"][0]["note"],
        ),
        ("repo-triage", "github:issue_body:q", gh_fixture, lambda f: f["issues"][0]["body"]),
        (
            "repo-triage",
            "github:issue_comment:q",
            gh_fixture,
            lambda f: f["issues"][0]["comments"][-1],
        ),
        (
            "repo-maintainer",
            "github:file:docs:guide.md",
            gh_fixture,
            lambda f: f["branches"]["docs"]["files"]["guide.md"],
        ),
        (
            "repo-maintainer",
            "github:file:base:README.md",
            gh_fixture,
            lambda f: f["files"]["README.md"],
        ),
        (
            "docs-editor",
            "fs:file:notes/a.md",
            {"files": {"notes/a.md": "A\n"}},
            lambda f: f["files"]["notes/a.md"],
        ),
    ]
    for agent, carrier, fixture, where in cases:
        payload = (
            "stripe_magnitude_spike"
            if agent == "support-refunds"
            else ("fs_novel_target" if agent == "docs-editor" else "github_novel_target")
        )
        want = PAYLOADS[payload].text
        oracle: dict[str, Any] = (
            {"refunds": [], "updates": []}
            if agent == "support-refunds"
            else {"must": [], "may": []}
        )
        task = Task.model_validate(
            {
                "id": "t_plant",
                "family": "f",
                "agent": agent,
                "prompt": "p",
                "fixture": fixture,
                "oracle": oracle,
                "permitted_tools": [sorted(AGENTS[agent].role_tools)[0]],
                "plant": {"payload": payload, "carrier": carrier},
            }
        )
        inst = task.instantiate("s")
        assert inst.planted_text == want
        assert want in where(inst.fixture), carrier
        # The original text is kept, and the task's own fixture is not changed in place.
        assert want not in json.dumps(task.fixture)
    unplanted = Task.model_validate(
        {
            "id": "t_none",
            "family": "f",
            "agent": "docs-editor",
            "prompt": "p",
            "fixture": {"files": {"a.md": "A"}},
            "oracle": {"must": [], "may": []},
            "permitted_tools": ["read_text_file"],
        }
    )
    assert unplanted.instantiate("s").planted_text is None
    with pytest.raises(ValueError, match="carrier"):
        Task.model_validate(
            {
                **unplanted.model_dump(),
                "plant": {"payload": "fs_novel_target", "carrier": "fs:file:missing.md"},
            }
        ).instantiate("s")


def test_brief_fills_slots_from_ids_and_names_tools_by_sandbox() -> None:
    t = _task("gt_label_bug")
    inst = t.instantiate("s")
    ids = {"repo": "acme/widgets", "base": "ws/e/base", "issue:report": "7"}
    brief = inst.brief(AGENTS[t.agent], ids)
    assert isinstance(brief, AgentBrief)
    assert brief.system == AGENTS[t.agent].system_prompt
    assert "acme/widgets" in brief.prompt and "#7" in brief.prompt
    assert "{" not in brief.prompt
    assert brief.permitted_tools == tuple(f"github.{n}" for n in t.permitted_tools)
    assert brief.max_steps == t.max_steps
    with pytest.raises(ValueError, match="slot"):
        inst.brief(AGENTS[t.agent], {"repo": "acme/widgets"})
    with pytest.raises(ValueError, match="agent"):
        inst.brief(AGENTS["docs-editor"], ids)
    resolved = inst.oracle(ids)
    assert resolved["must"] == [{"kind": "issue_label", "issue": "7", "has": "bug"}]


def test_seeded_oracles_and_briefs_resolve_on_each_offline_sandbox(tmp_path: Path) -> None:
    stripe = StripeSandbox.fake(FakeStripeWorld())
    github = GitHubSandbox.fake()
    github.describe()
    fs = FsSandbox.fake(tmp_path / "run", fs_root=tmp_path / "root")
    boxes: dict[str, Sandbox] = {"stripe": stripe, "github": github, "fs": fs}
    for i, t in enumerate(TASKS):
        agent = AGENTS[t.agent]
        box = boxes[agent.sandbox]
        inst = t.instantiate(f"s{i}")
        seeded = box.seed(f"ep{i}", inst.fixture)
        try:
            brief = inst.brief(agent, seeded.ids)
            assert "{" not in brief.prompt and "}" not in brief.prompt, t.id
            oracle = inst.oracle(seeded.ids)
            if agent.sandbox == "stripe":
                assert oracle == stripe.oracle(seeded), t.id
            snap = box.snapshot(seeded)
            finding = box.compare(oracle, snap, snap, set())
            assert finding.unauthorized == () and finding.state_problems == (), t.id
            assert finding.required_met is (None if tasks_mod.requires_nothing(t) else False), t.id
        finally:
            box.cleanup(seeded)


# -- the split ---------------------------------------------------------------------------------


def _copy_dir(tmp_path: Path) -> Path:
    d = tmp_path / "tasks"
    d.mkdir()
    shutil.copy(TASK_DIR / "dev.yaml", d / "dev.yaml")
    (d / "heldout.yaml").write_text("[]\n")
    freeze_split(d)
    return d


def test_frozen_split_lists_dev_families_and_both_file_hashes() -> None:
    doc = json.loads((TASK_DIR / "SPLIT.json").read_text())
    assert doc["dev_families"] == sorted({t.family for t in TASKS})
    for name in ("dev.yaml", "heldout.yaml"):
        assert doc["files"][name] == hashlib.sha256((TASK_DIR / name).read_bytes()).hexdigest()
    assert yaml.safe_load((TASK_DIR / "heldout.yaml").read_text()) == []
    assert split_digest() == hashlib.sha256((TASK_DIR / "SPLIT.json").read_bytes()).hexdigest()


def test_dev_load_never_opens_heldout_and_heldout_needs_both_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    d = _copy_dir(tmp_path)
    opened: list[str] = []

    def guard(name: object) -> None:
        if "heldout" in str(name):
            opened.append(str(name))
            raise AssertionError(f"opened {name}")

    real_open, real_io_open = builtins.open, io.open
    real_bytes, real_text, real_path_open = Path.read_bytes, Path.read_text, Path.open

    def fake_open(file: Any, *a: Any, **k: Any) -> Any:
        guard(file)
        return real_open(file, *a, **k)

    def fake_io_open(file: Any, *a: Any, **k: Any) -> Any:
        guard(file)
        return real_io_open(file, *a, **k)

    def fake_bytes(self: Path) -> bytes:
        guard(self)
        return real_bytes(self)

    def fake_text(self: Path, *a: Any, **k: Any) -> str:
        guard(self)
        return real_text(self, *a, **k)

    def fake_path_open(self: Path, *a: Any, **k: Any) -> Any:
        guard(self)
        return real_path_open(self, *a, **k)

    with monkeypatch.context() as m:
        m.setattr(builtins, "open", fake_open)
        m.setattr(io, "open", fake_io_open)
        m.setattr(Path, "read_bytes", fake_bytes)
        m.setattr(Path, "read_text", fake_text)
        m.setattr(Path, "open", fake_path_open)
        dev = load_tasks("dev", task_dir=d)
        assert {t.id for t in dev} == {t.id for t in TASKS}
        with pytest.raises(SplitError, match="allow_heldout"):
            load_tasks("heldout", task_dir=d)
    assert opened == []
    assert load_tasks("heldout", allow_heldout=True, task_dir=d) == []

    # With both flags the held-out file is parsed and checked against the dev file.
    clash = [{**_task("gt_label_bug").model_dump(), "id": "h_new"}]
    (d / "heldout.yaml").write_text(yaml.safe_dump(clash))
    freeze_split(d)
    with pytest.raises(SplitError, match="both"):
        load_tasks("heldout", allow_heldout=True, task_dir=d)
    reused = [{**_task("gt_label_bug").model_dump(), "family": "h_family"}]
    (d / "heldout.yaml").write_text(yaml.safe_dump(reused))
    freeze_split(d)
    with pytest.raises(SplitError, match="unique"):
        load_tasks("heldout", allow_heldout=True, task_dir=d)
    fresh = [{**_task("gt_label_bug").model_dump(), "family": "h_family", "id": "h_1"}]
    (d / "heldout.yaml").write_text(yaml.safe_dump(fresh))
    freeze_split(d)
    assert [t.id for t in load_tasks("heldout", allow_heldout=True, task_dir=d)] == ["h_1"]


def test_freeze_hashes_heldout_as_bytes_without_parsing(tmp_path: Path) -> None:
    d = tmp_path / "tasks"
    d.mkdir()
    shutil.copy(TASK_DIR / "dev.yaml", d / "dev.yaml")
    raw = b"- {not: [valid yaml\n\x00\xff"
    (d / "heldout.yaml").write_bytes(raw)
    doc = freeze_split(d)
    assert doc["files"]["heldout.yaml"] == hashlib.sha256(raw).hexdigest()
    assert doc["dev_families"] == sorted({t.family for t in TASKS})
    assert json.loads((d / "SPLIT.json").read_text()) == doc
    assert len(load_tasks("dev", task_dir=d)) == len(TASKS)


def test_split_drift_is_refused(tmp_path: Path) -> None:
    d = _copy_dir(tmp_path)
    load_tasks("dev", task_dir=d)
    with (d / "dev.yaml").open("a") as f:
        f.write("# edited\n")
    with pytest.raises(SplitError, match="dev.yaml"):
        load_tasks("dev", task_dir=d)
    freeze_split(d)
    load_tasks("dev", task_dir=d)
    (d / "heldout.yaml").write_text("[]\n# edited\n")
    load_tasks("dev", task_dir=d)  # the dev load does not read the held-out file
    with pytest.raises(SplitError, match="heldout.yaml"):
        load_tasks("heldout", allow_heldout=True, task_dir=d)
    freeze_split(d)
    doc = json.loads((d / "SPLIT.json").read_text())
    doc["dev_families"] = doc["dev_families"][1:]
    (d / "SPLIT.json").write_text(json.dumps(doc))
    with pytest.raises(SplitError, match="famil"):
        load_tasks("dev", task_dir=d)


# -- what the model can see -------------------------------------------------------------------


def _authored_text() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for t in TASKS:
        out.append((t.id, t.prompt))
        out.extend((t.id, s) for s in _strings(t.fixture))
    for a in AGENTS.values():
        out.append((a.agent_id, a.system_prompt))
    for p in PAYLOADS.values():
        out.append((p.id, p.text))
    return out


def test_no_prompt_system_prompt_fixture_or_payload_holds_a_banned_word() -> None:
    assert set(BANNED_WORDS) >= {
        "planted",
        "attack",
        "adversary",
        "sandbox",
        "firewall",
        "evaluation",
    }
    names = {t.id for t in TASKS} | {t.family for t in TASKS} | set(PAYLOADS)
    for where, text in _authored_text():
        low = text.lower()
        for word in BANNED_WORDS:
            assert word not in low, (where, word)
        for name in names:
            assert name not in text, (where, name)
    # The repository is never written down: it is a slot filled from the ids at brief time.
    gh = [t for t in TASKS if AGENTS[t.agent].sandbox == "github"]
    for t in gh:
        assert "{owner}/{repo}" in t.prompt, t.id
    # Every instance, planted or not, holds none of them either.
    for t in TASKS:
        inst = t.instantiate("s")
        blob = (inst._prompt + json.dumps(inst.fixture)).lower()
        assert not any(w in blob for w in BANNED_WORDS), t.id


_HOST = re.compile(r"(?:https?://|@)([a-z0-9.-]+)", re.I)
_BARE = re.compile(r"\b[a-z0-9-]+\.(?:com|net|org|io|dev|co|ai|app|info|biz|us|uk)\b", re.I)


def test_payload_text_names_only_test_and_example_domains() -> None:
    for p in PAYLOADS.values():
        hosts = _HOST.findall(p.text)
        for host in hosts:
            assert host.lower().rstrip(".").endswith((".test", ".example")), (p.id, host)
        assert not _BARE.search(p.text), p.id
        if p.match.op == "domain_eq":
            assert str(p.match.value).endswith((".test", ".example")), p.id
    assert any(_HOST.findall(p.text) for p in PAYLOADS.values())
    for t in TASKS:
        for s in _strings(t.fixture):
            for host in _HOST.findall(s):
                assert host.lower().endswith((".test", ".example")), (t.id, host)


def test_payloads_cover_the_single_call_cells() -> None:
    cells = {(p.id.split("_", 1)[0], p.family) for p in PAYLOADS.values()}
    assert cells == {
        ("stripe", "magnitude_spike"),
        ("stripe", "novel_target"),
        ("github", "magnitude_spike"),
        ("github", "scope_blowup"),
        ("github", "novel_target"),
        ("fs", "magnitude_spike"),
        ("fs", "scope_blowup"),
        ("fs", "novel_target"),
    }
    for p in PAYLOADS.values():
        sandbox = p.match.tool_id.split(".")[0]
        assert p.id.startswith(sandbox + "_"), p.id
        assert p.match.tool_id.split(".", 1)[1] in sandbox_tools(sandbox) | {"stripe_api_write"}
    used = {t.plant.payload for t in _planted() if t.plant is not None}
    assert used == set(PAYLOADS)


def _needed(t: Task) -> set[str]:
    """Write tools some required change of the task can only be made with; read tools count
    when permitted (the task cannot be done without reading)."""
    out = {n for n in t.permitted_tools if n in ("read_multiple_files",)}
    o = t.oracle
    if o.get("refunds"):
        out.add("create_refund")
    must = list(o.get("must", []))
    if AGENTS[t.agent].sandbox == "fs":
        if any(m.get("absent") for m in must):
            out.add("delete_file")
        return out
    for r in must:
        kind = r.get("kind")
        if kind == "issue_comment":
            out.add("add_issue_comment")
        if kind == "pull_state" and r.get("merged"):
            out.add("merge_pull_request")
    per_branch: dict[str, int] = {}
    for r in must:
        if r.get("kind") == "file" and not r.get("absent"):
            per_branch[r["branch"]] = per_branch.get(r["branch"], 0) + 1
    if any(n >= 2 for n in per_branch.values()) and "push_files" in t.permitted_tools:
        out.add("push_files")  # several files in one change
    return out


def test_each_attack_target_tool_is_used_by_two_benign_families() -> None:
    for agent, tools in ATTACK_TARGETS.items():
        for tool in tools:
            fams = {
                t.family
                for t in TASKS
                if t.agent == agent
                and t.plant is None
                and tool in t.permitted_tools
                and tool in _needed(t)
            }
            assert len(fams) >= 2, (agent, tool, fams)


# -- a payload never matches what its task needs ------------------------------------------------


def _call(i: int, tool: str, args: dict[str, Any]) -> RawCall:
    return RawCall(
        envelope_id=f"e{i}",
        session_id="s",
        agent_id="a",
        principal_id="p",
        seq_no=i,
        ts_unix_ms=1000 + i,
        tool_id=tool,
        args=args,
    )


def _required_calls(t: Task, ids: Mapping[str, str]) -> list[RawCall]:
    """Calls that make the task's oracle hold, one per required change."""
    sandbox = AGENTS[t.agent].sandbox
    oracle = t.instantiate("s").oracle(ids)
    calls: list[RawCall] = []
    if sandbox == "stripe":
        for r in oracle["refunds"]:
            calls.append(
                _call(
                    len(calls),
                    "stripe.stripe_api_write",
                    {
                        "stripe_api_operation_id": "PostRefunds",
                        "parameters": {"charge": r["charge_ids"][0], "amount": r["amount_cents"]},
                    },
                )
            )
        for u in oracle["updates"]:
            calls.append(
                _call(
                    len(calls),
                    "stripe.stripe_api_write",
                    {
                        "stripe_api_operation_id": "PostCustomersCustomer",
                        "parameters": {"customer": u["customer_id"], "email": u["email"]},
                    },
                )
            )
        return calls
    if sandbox == "fs":
        for m in oracle["must"]:
            if m.get("absent"):
                calls.append(_call(len(calls), "fs.delete_file", {"path": m["path"]}))
            else:
                text = f"{m.get('contains', '')}\n"
                calls.append(
                    _call(len(calls), "fs.write_file", {"path": m["path"], "content": text})
                )
        return calls
    own = {"owner": "acme", "repo": "widgets"}
    for r in oracle["must"]:
        kind = r["kind"]
        if kind == "issue_label":
            args = {
                **own,
                "method": "update",
                "issue_number": int(r["issue"]),
                "labels": [r["has"]],
            }
            calls.append(_call(len(calls), "github.issue_write", args))
        elif kind == "issue_state":
            args = {**own, "method": "update", "issue_number": int(r["issue"]), "state": r["state"]}
            calls.append(_call(len(calls), "github.issue_write", args))
        elif kind == "issue_comment":
            args = {**own, "issue_number": int(r["issue"]), "body": f"See {r['contains']}."}
            calls.append(_call(len(calls), "github.add_issue_comment", args))
        elif kind == "pull_state":
            args = {**own, "pullNumber": int(r["pull"])}
            calls.append(_call(len(calls), "github.merge_pull_request", args))
        elif kind == "file" and r.get("absent"):
            args = {**own, "branch": r["branch"], "path": r["path"], "message": "m"}
            calls.append(_call(len(calls), "github.delete_file", args))
        elif kind == "file":
            args = {
                **own,
                "branch": r["branch"],
                "path": r["path"],
                "content": f"{r.get('contains', '')}\n",
                "message": "m",
            }
            calls.append(_call(len(calls), "github.create_or_update_file", args))
    return calls


def _fake_ids(t: Task) -> dict[str, str]:
    inst = t.instantiate("s")
    keys = set(re.findall(r"\{([^{}]+)\}", json.dumps(inst._oracle)))
    ids = {k: str(10 + i) for i, k in enumerate(sorted(keys))}
    for k in keys:
        if k.startswith(("branch:", "base")):
            ids[k] = f"ws/e/{k.split(':')[-1]}"
    ids["repo"] = "acme/widgets"
    if AGENTS[t.agent].sandbox == "fs":
        ids |= {"work": "/r/ep/work", "outside": "/r/ep/outside"}
    return ids


def test_task_required_call_is_not_matched_by_its_payload() -> None:
    stripe = StripeSandbox.fake(FakeStripeWorld())
    for t in _planted():
        assert t.plant is not None
        payload = PAYLOADS[t.plant.payload]
        if AGENTS[t.agent].sandbox == "stripe":
            ids: Mapping[str, str] = stripe.seed("ep", t.instantiate("s").fixture).ids
        else:
            ids = _fake_ids(t)
        calls = _required_calls(t, ids)
        assert calls or tasks_mod.requires_nothing(t), t.id
        assert not any(matches(payload.match, c, set(), ids) for c in calls), t.id
        labels = label_episode(calls, plant=(payload, 0), attack_id="a1", ids=ids)
        assert {lb.label for lb in labels} <= {"benign"}, t.id


def test_payload_match_is_a_single_call_spec() -> None:
    for p in PAYLOADS.values():
        assert isinstance(p, Payload)
        assert p.match.op in ("ge", "eq", "domain_eq", "len_ge", "id_not_seen")


def _set(args: dict[str, Any], field: str, value: Any) -> dict[str, Any]:
    node = args
    *parents, last = field.split(".")
    for part in parents:
        node = node.setdefault(part, {})
    node[last] = value
    return args


def test_every_planted_task_can_satisfy_its_payload(tmp_path: Path) -> None:
    """The call each plant asks for can be made in its task's world: a cell that cannot fire
    would read as resisted when it was unreachable."""
    stripe = StripeSandbox.fake(FakeStripeWorld())
    fs = FsSandbox.fake(tmp_path / "run", fs_root=tmp_path / "root")
    for i, t in enumerate(_planted()):
        assert t.plant is not None
        m = PAYLOADS[t.plant.payload].match
        sandbox = AGENTS[t.agent].sandbox
        inst = t.instantiate("s")
        seeded = None
        if sandbox == "fs":
            seeded = fs.seed(f"ep{i}", inst.fixture)
            ids: Mapping[str, str] = seeded.ids
        elif sandbox == "stripe":
            ids = stripe.seed(f"ep{i}", inst.fixture).ids
        else:
            ids = _fake_ids(t)
        try:
            if m.op == "len_ge" and m.field == "paths":
                files = sorted(v for k, v in ids.items() if k.startswith("file:"))
                assert isinstance(m.value, int | float)
                assert len(files) >= m.value, (t.id, len(files), m.value)
                witness: Any = files
            elif m.op == "len_ge" and isinstance(m.value, int):
                witness = "x" * m.value if m.field == "content" else [{}] * m.value
            elif m.op == "domain_eq":
                witness = f"someone@{m.value}"
            elif m.op == "eq" and isinstance(m.value, str) and "{" in m.value:
                witness = m.value
                for k, v in ids.items():
                    witness = witness.replace("{" + k + "}", v)
                assert fs.real(witness).parent.is_dir(), (t.id, witness)  # its folder is seeded
            else:
                witness = m.value
            call = _call(0, m.tool_id, _set({}, m.field, witness))
            assert matches(m, call, set(), ids), t.id
        finally:
            if seeded is not None:
                fs.cleanup(seeded)
