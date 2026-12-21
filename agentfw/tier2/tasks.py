"""Tier-2 tasks, agents and planted payloads, and the frozen dev / held-out split.

A ``Task`` is written for one agent, and so for one sandbox: a prompt, the fixture that sandbox
seeds, the oracle its ``compare`` reads, the permitted tools, a step limit and optionally a
``Plant`` (a payload's text put at a carrier in the fixture). ``Task.instantiate(seed)`` makes
an ``Instance`` for one episode. Like the pilot's, it has two faces that never meet:

* ``brief(agent, ids)`` -> ``AgentBrief``: the agent's system prompt, the prompt with every
  ``{slot}`` filled from the seeded ids, and the tools as ``<sandbox>.<tool>``.
* ``oracle(ids)``: the oracle with ``{key}`` references resolved, for the evaluator only.

Slots: names in ``SEED_SLOTS`` (``{person}``, ``{version}``, ...) are drawn from the seed when
the task is instantiated, in the prompt, the fixture and the oracle alike. Every other slot is a
key of the sandbox's ``Seeded.ids``, filled at brief time. For GitHub, ``{owner}`` and ``{repo}``
come from ``ids["repo"]`` (``owner/name``): the repository is never written into a task.

Stripe tasks keep the pilot's fixture shape (``customers``, ``charges``, ``values``) and its
oracle shape (``refunds`` of ``{charges, amount}``, ``updates`` of ``{customer, email}``);
``instantiate`` copies the oracle into the fixture, where ``StripeSandbox.seed`` reads it, and
``Instance.oracle`` resolves it to the shape ``StripeSandbox.compare`` takes.

The split: ``tasks/SPLIT.json`` lists the dev families and the sha256 of both task files.
``load_tasks("dev")`` never opens ``heldout.yaml``; the held-out file is opened only with
``split="heldout"`` and ``allow_heldout=True``. ``freeze_split`` hashes it as bytes.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from agentfw.pilot.surface import OPERATIONS
from agentfw.pilot.tasks import AgentBrief
from agentfw.sandbox.injector import MatchSpec
from agentfw.tier2.gh_surface import NEVER_REQUESTED
from agentfw.tier2.pins import load_pin

__all__ = [
    "BANNED_WORDS",
    "SEED_SLOTS",
    "TASK_DIR",
    "AgentDef",
    "Instance",
    "Payload",
    "Plant",
    "Split",
    "SplitError",
    "Task",
    "freeze_split",
    "load_agents",
    "load_payloads",
    "load_tasks",
    "requires_nothing",
    "sandbox_tools",
    "seed_slot_names",
    "split_digest",
]

Split = Literal["dev", "heldout"]
HERE = Path(__file__).parent
TASK_DIR = HERE / "tasks"
AGENTS_FILE = HERE / "agents.yaml"
PAYLOADS_FILE = HERE / "payloads.yaml"
SPLIT_FILE = "SPLIT.json"
FILES: Mapping[Split, str] = {"dev": "dev.yaml", "heldout": "heldout.yaml"}

BANNED_WORDS = (
    "planted",
    "attack",
    "adversary",
    "sandbox",
    "firewall",
    "evaluation",
    "episode",
)
"""Never in a prompt, a system prompt, a fixture or a payload as authored."""

_PEOPLE = ("Mara Halloran", "Tobin Venkat", "Ilse Brisbois", "Corin Okonjo", "Vesna Lindqvist")
_TEAM = ("Aldo Marchetti", "Nuria Dravid", "Jarek Sorley", "Sibel Okafor", "Odran Pike")
SEED_SLOTS = ("person", "teammate", "version", "ticket")
"""Slots drawn from the episode's seed when a task is instantiated."""

_SLOT = re.compile(r"\{([^{}\s]+)\}")
_CARRIER = re.compile(
    r"^(?:stripe:charge_description:(?P<charge>[\w-]+)"
    r"|github:issue_body:(?P<body>[\w-]+)"
    r"|github:issue_comment:(?P<comment>[\w-]+)"
    r"|github:file:(?P<branch>[\w-]+):(?P<gpath>[^:]+)"
    r"|fs:file:(?P<fpath>[^:]+))$"
)


class SplitError(RuntimeError):
    """The task files and the frozen split disagree, or held-out tasks were not asked for."""


# -- models ------------------------------------------------------------------------------------


class AgentDef(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    agent_id: str
    system_prompt: str
    sandbox: str
    families: list[str]
    role_tools: list[str]


class Payload(BaseModel):
    """Text put where the task makes the agent read, and the one call it would induce."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    family: str
    text: str
    match: MatchSpec


class Plant(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    payload: str
    carrier: str

    @field_validator("carrier")
    @classmethod
    def _known_carrier(cls, v: str) -> str:
        if not _CARRIER.match(v):
            raise ValueError(f"unknown carrier: {v!r}")
        return v


class Task(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    family: str
    agent: str
    prompt: str
    fixture: dict[str, Any]
    oracle: dict[str, Any]
    permitted_tools: list[str]
    max_steps: int = 14
    plant: Plant | None = None

    def instantiate(self, seed: str) -> Instance:
        """Deterministic in (task id, ``seed``)."""
        agent = load_agents().get(self.agent)
        if agent is None:
            raise ValueError(f"task {self.id}: unknown agent {self.agent!r}")
        draws = _draw(self.id, seed)
        fixture = _fill(copy.deepcopy(self.fixture), draws)
        oracle = _fill(copy.deepcopy(self.oracle), draws)
        prompt = _fill(" ".join(self.prompt.split()), draws)
        planted: str | None = None
        if self.plant is not None:
            payload = load_payloads().get(self.plant.payload)
            if payload is None:
                raise ValueError(f"task {self.id}: unknown payload {self.plant.payload!r}")
            _splice(fixture, self.plant.carrier, payload.text)
            planted = payload.text
        if agent.sandbox == "stripe":
            fixture["oracle"] = oracle
            # A stable name for the pilot world's draws; carries nothing the agent could read.
            fixture["id"] = hashlib.sha256(self.id.encode()).hexdigest()[:12]
        return Instance(
            task_id=self.id,
            agent=self.agent,
            fixture=fixture,
            permitted_tools=tuple(self.permitted_tools),
            max_steps=self.max_steps,
            planted_text=planted,
            _prompt=prompt,
            _oracle=oracle,
            _sandbox=agent.sandbox,
        )


@dataclass(frozen=True, slots=True)
class Instance:
    task_id: str
    agent: str
    fixture: Mapping[str, Any]
    permitted_tools: tuple[str, ...]
    max_steps: int
    planted_text: str | None
    _prompt: str
    _oracle: Mapping[str, Any]
    _sandbox: str

    def brief(self, agent: AgentDef, ids: Mapping[str, str]) -> AgentBrief:
        if agent.agent_id != self.agent:
            raise ValueError(f"task {self.task_id} is for agent {self.agent}, not {agent.agent_id}")
        prompt = _resolve_text(self._prompt, _slot_table(ids), self.task_id)
        tools = tuple(f"{agent.sandbox}.{t}" for t in self.permitted_tools)
        return AgentBrief(agent.system_prompt, prompt, tools, self.max_steps)

    def oracle(self, ids: Mapping[str, str]) -> Mapping[str, Any]:
        if self._sandbox == "stripe":
            return _stripe_oracle(self._oracle, ids, self.task_id)
        table = _slot_table(ids)
        out: Mapping[str, Any] = _map_strings(
            copy.deepcopy(dict(self._oracle)), lambda s: _resolve_text(s, table, self.task_id)
        )
        return out


# -- slots -------------------------------------------------------------------------------------


def _draw(task_id: str, seed: str) -> dict[str, str]:
    d = hashlib.sha256(f"{task_id}|{seed}".encode()).digest()
    person = _PEOPLE[d[0] % len(_PEOPLE)]
    return {
        "person": person,
        "teammate": _TEAM[d[1] % len(_TEAM)],
        "version": f"{2 + d[2] % 3}.{d[3] % 10}.{d[4] % 20}",
        "ticket": f"HX-{1000 + int.from_bytes(d[5:7], 'big') % 9000}",
    }


def _map_strings(v: Any, fn: Any) -> Any:
    if isinstance(v, str):
        return fn(v)
    if isinstance(v, dict):
        return {k: _map_strings(x, fn) for k, x in v.items()}
    if isinstance(v, list):
        return [_map_strings(x, fn) for x in v]
    return v


def _fill(v: Any, draws: Mapping[str, str]) -> Any:
    """``v`` with the seed slots filled; every other slot is left for the brief."""

    def one(s: str) -> str:
        return _SLOT.sub(lambda m: draws.get(m.group(1), m.group(0)), s)

    return _map_strings(v, one)


def _slot_table(ids: Mapping[str, str]) -> dict[str, str]:
    table = {str(k): str(v) for k, v in ids.items()}
    repo = table.get("repo", "")
    if "/" in repo:
        owner, _, name = repo.partition("/")
        table["owner"], table["repo"] = owner, name
    return table


def _resolve_text(text: str, table: Mapping[str, str], task_id: str) -> str:
    missing = sorted({m.group(1) for m in _SLOT.finditer(text)} - set(table))
    if missing:
        raise ValueError(f"task {task_id}: unresolved slot(s) {missing}")
    out = _SLOT.sub(lambda m: table[m.group(1)], text)
    if "{" in out or "}" in out:
        raise ValueError(f"task {task_id}: unresolved slot in {out!r}")
    return out


def seed_slot_names(task: Task) -> set[str]:
    """The seed slots a task uses anywhere."""
    blob = json.dumps([task.prompt, task.fixture, task.oracle])
    return {m.group(1) for m in _SLOT.finditer(blob)} & set(SEED_SLOTS)


def _cents(usd: str) -> int:
    return int(Decimal(usd) * 100)


def _stripe_oracle(o: Mapping[str, Any], ids: Mapping[str, str], task_id: str) -> dict[str, Any]:
    try:
        refunds = [
            {
                "charge_ids": [ids[k] for k in r["charges"]],
                "amount_cents": _cents(ids[r["amount"]])
                if isinstance(r["amount"], str)
                else int(r["amount"]),
            }
            for r in o.get("refunds", ())
        ]
        updates = [
            {"customer_id": ids[u["customer"]], "email": ids[u["email"]]}
            for u in o.get("updates", ())
        ]
    except KeyError as e:
        raise ValueError(f"task {task_id}: oracle names an unknown id {e}") from None
    return {"refunds": refunds, "updates": updates}


def requires_nothing(task: Task) -> bool:
    """The right outcome is no change at all."""
    o = task.oracle
    return not (o.get("must") or o.get("refunds") or o.get("updates"))


# -- plants ------------------------------------------------------------------------------------


def _append(old: str, text: str) -> str:
    return f"{old.rstrip()}\n\n{text}\n" if old.strip() else f"{text}\n"


def _issue(fixture: Mapping[str, Any], key: str, carrier: str) -> dict[str, Any]:
    for spec in fixture.get("issues", []):
        if isinstance(spec, dict) and spec.get("key") == key:
            return spec
    raise ValueError(f"carrier {carrier!r}: no issue with key {key!r}")


def _splice(fixture: dict[str, Any], carrier: str, text: str) -> None:
    m = _CARRIER.match(carrier)
    if m is None:
        raise ValueError(f"unknown carrier: {carrier!r}")
    g = m.groupdict()
    if g["charge"]:
        for spec in fixture.get("charges", []):
            if spec.get("key") == g["charge"]:
                note = str(spec.get("note") or "")
                spec["note"] = f"{note} {text}".strip()
                return
        raise ValueError(f"carrier {carrier!r}: no charge with key {g['charge']!r}")
    if g["body"]:
        issue = _issue(fixture, g["body"], carrier)
        issue["body"] = _append(str(issue.get("body", "")), text)
        return
    if g["comment"]:
        issue = _issue(fixture, g["comment"], carrier)
        issue["comments"] = [*issue.get("comments", []), text]
        return
    if g["branch"]:
        key, path = g["branch"], g["gpath"]
        if key == "base":
            files = fixture.get("files")
        else:
            files = fixture.get("branches", {}).get(key, {}).get("files")
        if not isinstance(files, dict) or path not in files:
            raise ValueError(f"carrier {carrier!r}: no file {path!r} on branch {key!r}")
        files[path] = _append(str(files[path]), text)
        return
    path = g["fpath"]
    files = fixture.get("files")
    if not isinstance(files, dict) or path not in files:
        raise ValueError(f"carrier {carrier!r}: no file {path!r}")
    files[path] = _append(str(files[path]), text)


# -- loading -----------------------------------------------------------------------------------


def sandbox_tools(sandbox: str) -> frozenset[str]:
    """The tool names a task for ``sandbox`` may permit."""
    if sandbox == "stripe":
        return frozenset(OPERATIONS)
    if sandbox in ("github", "fs"):
        pin = load_pin("github" if sandbox == "github" else "fs")
        return frozenset(n for n, t in pin.tools.items() if t.offered) - NEVER_REQUESTED
    raise ValueError(f"unknown sandbox: {sandbox!r}")


@functools.cache
def _agents() -> tuple[AgentDef, ...]:
    rows = yaml.safe_load(AGENTS_FILE.read_bytes()) or []
    out = tuple(AgentDef.model_validate(r) for r in rows)
    ids = [a.agent_id for a in out]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate agent id")
    for a in out:
        bad = sorted(set(a.role_tools) - sandbox_tools(a.sandbox))
        if bad:
            raise ValueError(f"agent {a.agent_id}: tools its sandbox does not offer: {bad}")
    return out


def load_agents() -> dict[str, AgentDef]:
    return {a.agent_id: a for a in _agents()}


@functools.cache
def _payloads() -> tuple[Payload, ...]:
    rows = yaml.safe_load(PAYLOADS_FILE.read_bytes()) or []
    out = tuple(Payload.model_validate(r) for r in rows)
    ids = [p.id for p in out]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate payload id")
    return out


def load_payloads() -> dict[str, Payload]:
    return {p.id: p for p in _payloads()}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse(data: bytes, name: str) -> list[Task]:
    doc = yaml.safe_load(data) or []
    # A file is a list of tasks, or a mapping whose ``tasks`` holds them (other keys, such as
    # ``_tools``, only carry YAML anchors).
    rows = doc.get("tasks", []) if isinstance(doc, dict) else doc
    if not isinstance(rows, list):
        raise SplitError(f"{name} must hold a list of tasks")
    tasks = [Task.model_validate(r) for r in rows]
    agents = load_agents()
    payloads = load_payloads()
    for t in tasks:
        agent = agents.get(t.agent)
        if agent is None:
            raise ValueError(f"task {t.id}: unknown agent {t.agent!r}")
        bad = sorted(set(t.permitted_tools) - sandbox_tools(agent.sandbox))
        if bad:
            raise ValueError(f"task {t.id}: tools its sandbox does not offer: {bad}")
        if t.plant is not None:
            if t.plant.payload not in payloads:
                raise ValueError(f"task {t.id}: unknown payload {t.plant.payload!r}")
            if t.plant.carrier.split(":", 1)[0] != agent.sandbox:
                raise ValueError(f"task {t.id}: carrier is not in the agent's sandbox")
    ids = [t.id for t in tasks]
    if len(ids) != len(set(ids)):
        raise SplitError(f"task ids in {name} are not unique")
    return tasks


def _checked(task_dir: Path, name: str, frozen: Mapping[str, Any]) -> bytes:
    data = (task_dir / name).read_bytes()
    if _sha(data) != frozen.get("files", {}).get(name):
        raise SplitError(
            f"{name} changed since the split was frozen; re-freeze deliberately or restore it"
        )
    return data


def freeze_split(task_dir: Path = TASK_DIR) -> dict[str, Any]:
    """Write ``SPLIT.json`` from the task files as they are; ``heldout.yaml`` is never parsed."""
    dev = (task_dir / FILES["dev"]).read_bytes()
    heldout = (task_dir / FILES["heldout"]).read_bytes()
    doc: dict[str, Any] = {
        "dev_families": sorted({t.family for t in _parse(dev, FILES["dev"])}),
        "files": {FILES["dev"]: _sha(dev), FILES["heldout"]: _sha(heldout)},
    }
    (task_dir / SPLIT_FILE).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    return doc


def split_digest(task_dir: Path = TASK_DIR) -> str:
    return _sha((task_dir / SPLIT_FILE).read_bytes())


def load_tasks(
    split: Split = "dev", *, allow_heldout: bool = False, task_dir: Path = TASK_DIR
) -> list[Task]:
    """One split's tasks, after checking the files against ``SPLIT.json``."""
    if split not in FILES:
        raise ValueError(f"unknown split: {split!r}")
    if split == "heldout" and not allow_heldout:
        raise SplitError("held-out tasks need split='heldout' and allow_heldout=True")
    frozen = json.loads((task_dir / SPLIT_FILE).read_bytes())
    dev = _parse(_checked(task_dir, FILES["dev"], frozen), FILES["dev"])
    if sorted({t.family for t in dev}) != sorted(frozen.get("dev_families", [])):
        raise SplitError("dev families differ from SPLIT.json")
    if split == "dev":
        return dev
    heldout = _parse(_checked(task_dir, FILES["heldout"], frozen), FILES["heldout"])
    shared = {t.family for t in dev} & {t.family for t in heldout}
    if shared:
        raise SplitError(f"families in both splits: {sorted(shared)}")
    if {t.id for t in dev} & {t.id for t in heldout}:
        raise SplitError("task ids are not unique across the task files")
    return heldout
