"""Ten agents nobody has tuned anything on, drawn from a seed.

Nearly every engine choice was made on the same 20 simulated agents (``agentfw/synth/personas``);
14 sets of ten from an earlier script, none of them a draw of this one, showed two more faults.
A new agent does a new mix of the same jobs: two or three jobs of one department and, half of the
time, one or two of another, never exactly the jobs of one of the 20. Each of its numbers is drawn
between the smallest and the largest value among the 20 (rates and sizes on the log scale), so
nothing here is a choice to tune: the new agents are new combinations, not stranger ones. Three
numbers have a rule of their own:

* mail to a whole list (``newsletter-a``, 60 recipients) is left out of the recipients' range;
* an amount that only one of the 20 sets (a payout) has no range. It is drawn around that agent's,
  to each side half as far as the ranges of the other amounts are wide on average;
* ``id_flow_rate`` says how often a step that takes one id uses the id an earlier step returned;
  otherwise the generator makes one up. It is that of a known agent whose jobs write to an id from
  a step before, and at least the smallest of theirs above 0. A refund agent with 0 would never
  refund the charge it looked up, and none of the known agents with 0 writes to one looked-up id.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from agentfw.synth.dists import uniform
from agentfw.synth.load import TASKS_DIR, load_catalog, load_personas, load_tasks
from agentfw.synth.sampler import QUARTER_END_TASK, stable_hash
from agentfw.synth.schema import (
    Branches,
    Catalog,
    DistSpec,
    IdPoolSpec,
    Persona,
    TaskSpec,
    TaskWeight,
)

__all__ = ["QUARTER_END_TASK", "draw", "write_agents"]

_TO = "mail.send_email.to"
_LIST_MAIL = 20  # recipients; above it is mail to a list


@lru_cache(maxsize=1)
def _twenty() -> list[Persona]:
    return sorted(load_personas(), key=lambda p: p.agent_id)


@lru_cache(maxsize=1)
def _departments() -> dict[str, list[str]]:
    """The jobs of each department (one task file each), without the scheduled quarter-end one."""
    files = {f.stem: yaml.safe_load(f.read_text()) for f in sorted(TASKS_DIR.glob("*.yaml"))}
    return {name: [j for j in jobs if j != QUARTER_END_TASK] for name, jobs in files.items()}


def _between(rng: np.random.Generator, values: Iterable[float | None], *, log: bool) -> float:
    """A number between the smallest and the largest of ``values``."""
    known = [v for v in values if v is not None]
    lo, hi = min(known), max(known)
    x = math.exp(uniform(rng, math.log(lo), math.log(hi))) if log else uniform(rng, lo, hi)
    return min(max(round(x, 3), lo), hi)


@lru_cache(maxsize=1)
def _taken() -> list[set[str]]:
    """The jobs of each of the 20."""
    return [{t.name for t in p.tasks} - {QUARTER_END_TASK} for p in _twenty()]


def _jobs(rng: np.random.Generator) -> list[str]:
    departments = _departments()
    while True:
        home, other = rng.choice(sorted(departments), size=2, replace=False)
        jobs = departments[str(home)]
        picked = rng.choice(jobs, size=min(len(jobs), int(rng.integers(2, 4))), replace=False)
        more = rng.choice(departments[str(other)], size=int(rng.integers(1, 3)), replace=False)
        mix = [str(j) for j in picked] + ([str(j) for j in more] if rng.random() < 0.5 else [])
        if set(mix) not in _taken():
            return mix


def _writes_to_a_found_id(job: TaskSpec, catalog: Catalog) -> bool:
    """A write takes its id from a step before: ``ticket.charge_id``, ``rec.id``, ``q.ids``."""
    return any(
        catalog[s.tool].kind == "write"
        and catalog[s.tool].args[arg].type in ("id", "list_of_id")
        and b != "sample"
        and not b.startswith("ext:")
        for s in job.steps
        for arg, b in s.args.items()
    )


@lru_cache(maxsize=1)
def _flow_rates() -> list[float]:
    catalog = load_catalog()
    found = {name for name, job in load_tasks().items() if _writes_to_a_found_id(job, catalog)}
    writers = [p for p in _twenty() if found & {t.name for t in p.tasks}]
    least = min(p.id_flow_rate for p in writers if p.id_flow_rate)
    return [max(p.id_flow_rate, least) for p in writers]


@lru_cache(maxsize=1)
def _amounts() -> dict[str, list[DistSpec]]:
    """What the 20 set each amount to."""
    out: dict[str, list[DistSpec]] = {}
    for p in _twenty():
        for key in (k for k in p.fields if k.endswith(".amount")):
            out.setdefault(key, []).append(p.fields[key])
    return out


def _amount(rng: np.random.Generator, key: str) -> DistSpec:
    def near(what: str) -> float:
        known = {k: [float(getattr(d, what)) for d in ds] for k, ds in _amounts().items()}
        ends = min(known[key]), max(known[key])
        if len(known[key]) == 1:
            widths = [max(v) - min(v) for v in known.values() if len(v) > 1]
            half = sum(widths) / len(widths) / 2
            ends = ends[0] - half, ends[1] + half
        return _between(rng, ends, log=False)

    return DistSpec(family="lognormal", mu=near("mu"), sigma=near("sigma"), round_cents=True)


def _fields(
    rng: np.random.Generator, steps: list[tuple[str, dict[str, str]]]
) -> dict[str, DistSpec]:
    twenty = _twenty()
    sampled = {f"{tool}.{arg}" for tool, args in steps for arg, b in args.items() if b == "sample"}
    out = {key: _amount(rng, key) for key in sorted(sampled & set(_amounts()))}
    if any(tool == "mail.send_email" for tool, _ in steps):
        domains = [d for p in twenty if (d := p.fields.get(f"{_TO}.__domain__"))]
        sizes = [d.lam for p in twenty if (d := p.fields.get(f"{_TO}.__len__")) and d.lam]
        out[f"{_TO}.__domain__"] = DistSpec(
            family="zipf",
            vocab_size=round(_between(rng, (d.vocab_size for d in domains), log=True)),
            s=_between(rng, (d.s for d in domains), log=False),
        )
        few = [x for x in sizes if x < _LIST_MAIL]
        out[f"{_TO}.__len__"] = DistSpec(family="poisson", lam=_between(rng, few, log=True), min=1)
    return out


def _agent(name: str, rng: np.random.Generator, tasks: dict[str, TaskSpec]) -> Persona:
    twenty = _twenty()
    jobs = _jobs(rng)
    steps = [(s.tool, s.args) for j in jobs for s in tasks[j].steps]
    weights = 0.05 + (1 - 0.05 * len(jobs)) * rng.dirichlet([2.0] * len(jobs))
    noise = {
        k: _between(rng, (getattr(p.noise, k) for p in twenty), log=False)
        for k in ("skip_lookup", "retry", "abandon", "arg_dropout")
    }
    known = [pool for p in twenty for pool in p.id_pools.items()]
    prefixes = {pool: spec.prefix for pool, spec in known}
    needed = sorted({b[4:] for _, args in steps for b in args.values() if b.startswith("ext:")})
    pools = {
        pool: IdPoolSpec(
            prefix=prefixes[pool],
            size=round(_between(rng, (s.size for _, s in known), log=True)),
            s=_between(rng, (s.s for _, s in known), log=False),
        )
        for pool in needed
    }
    flow = _flow_rates()
    return Persona(
        agent_id=name,
        tools=sorted({tool for tool, _ in steps}),
        session_rate=DistSpec(
            family="poisson", lam=_between(rng, (p.session_rate.lam for p in twenty), log=True)
        ),
        tasks=[
            TaskWeight(name=j, weight=round(float(w), 3))
            for j, w in zip(jobs, weights, strict=True)
        ],
        fields=_fields(rng, steps),
        noise=Branches(**noise),
        id_pools=pools,
        id_flow_rate=flow[int(rng.integers(len(flow)))],
        working_hours=twenty[int(rng.integers(len(twenty)))].working_hours,
    )


def draw(seed: int, n: int = 10) -> list[Persona]:
    """The ``n`` new agents of ``seed``, by name."""
    rng = np.random.default_rng([seed, stable_hash("new-agents")])
    tasks = load_tasks()
    return [_agent(f"new-{seed}-{i:02d}", rng, tasks) for i in range(n)]


def write_agents(seed: int, out: Path) -> Path:
    """:func:`draw` as persona files in ``out`` (a ``personas_dir`` of the generator, which reads
    every file there: nobody else's may be)."""
    out.mkdir(parents=True, exist_ok=True)
    agents = {f"{p.agent_id}.yaml": p for p in draw(seed)}
    if others := sorted(f.name for f in out.iterdir() if f.name not in agents):
        raise ValueError(f"other files among the new agents: {', '.join(others)}")
    for name, p in agents.items():
        text = yaml.safe_dump(p.model_dump(mode="json", exclude_defaults=True), sort_keys=False)
        (out / name).write_text(text)
    return out
