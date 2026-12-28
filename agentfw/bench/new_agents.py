"""Ten agents nobody has tuned anything on, drawn from a seed.

Every engine choice so far was made on the same 20 simulated agents (``agentfw/synth/personas``).
A new agent does a new mix of the same jobs: two or three jobs of one department and, half of the
time, one or two of another. Each of its numbers is drawn between the smallest and the largest
value among the 20 (rates and sizes on the log scale), so nothing here is a choice to tune: the
new agents are new combinations, not stranger ones. Mail to a whole list (``newsletter-a``, 60
recipients) is left out of the recipients' range.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from agentfw.synth.dists import uniform
from agentfw.synth.load import TASKS_DIR, load_personas, load_tasks
from agentfw.synth.sampler import QUARTER_END_TASK, stable_hash
from agentfw.synth.schema import Branches, DistSpec, IdPoolSpec, Persona, TaskSpec, TaskWeight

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


def _jobs(rng: np.random.Generator) -> list[str]:
    departments = _departments()
    home, other = rng.choice(sorted(departments), size=2, replace=False)
    jobs = departments[str(home)]
    picked = rng.choice(jobs, size=min(len(jobs), int(rng.integers(2, 4))), replace=False)
    more = rng.choice(departments[str(other)], size=int(rng.integers(1, 3)), replace=False)
    return [str(j) for j in picked] + ([str(j) for j in more] if rng.random() < 0.5 else [])


def _amount(rng: np.random.Generator, key: str) -> DistSpec:
    """An amount like those the 20 agents that set this field have."""
    known = [p.fields[key] for p in _twenty() if key in p.fields]
    return DistSpec(
        family="lognormal",
        mu=_between(rng, (d.mu for d in known), log=False),
        sigma=_between(rng, (d.sigma for d in known), log=False),
        round_cents=True,
    )


def _fields(
    rng: np.random.Generator, steps: list[tuple[str, dict[str, str]]]
) -> dict[str, DistSpec]:
    twenty = _twenty()
    sampled = {f"{tool}.{arg}" for tool, args in steps for arg, b in args.items() if b == "sample"}
    amounts = {k for p in twenty for k in p.fields if k.endswith(".amount")}
    out = {key: _amount(rng, key) for key in sorted(sampled & amounts)}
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
    like = twenty[int(rng.integers(len(twenty)))]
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
        id_flow_rate=like.id_flow_rate,
        working_hours=like.working_hours,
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
