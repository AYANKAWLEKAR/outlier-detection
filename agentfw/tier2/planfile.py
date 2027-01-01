"""Collection plan files (``plans/*.yaml``): per-agent episode, plant and attack counts.

Attack counts are per ``<sandbox>.<family>`` key and listed under the agent that makes them (two
agents can list the same key); the agent's specs behind a key (its base-task variants, in the table
of ``attack_mode``) take turns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from agentfw.tier2.adversary import AttackMode
from agentfw.tier2.runner import attack_variants
from agentfw.tier2.tasks import load_agents

__all__ = ["PLAN_DIR", "AgentPlan", "PlanFile", "load_plan"]

PLAN_DIR = Path(__file__).parent / "plans"
_STRICT = ConfigDict(frozen=True, extra="forbid", strict=True)
Count = Annotated[int, Field(ge=0)]


class AgentPlan(BaseModel):
    model_config = _STRICT

    episodes: Annotated[int, Field(ge=1)]
    plants: Count = 0
    attacks: dict[str, Count] = {}


class PlanFile(BaseModel):
    model_config = _STRICT

    name: str
    attack_start_share: Annotated[float, Field(ge=0, lt=1)] = 0.0
    attack_mode: AttackMode = "scripted"
    quiet_first: Count
    agents: Annotated[dict[str, AgentPlan], Field(min_length=1)]

    def run_fields(self) -> dict[str, Any]:
        """The ``RunConfig`` fields the file sets."""
        return {
            "plan_name": self.name,
            "episodes_by_agent": {a: p.episodes for a, p in self.agents.items()},
            "plants_by_agent": {a: p.plants for a, p in self.agents.items()},
            "attacks_by_agent": {a: p.attacks for a, p in self.agents.items() if p.attacks},
            "attack_start_share": self.attack_start_share,
            "attack_mode": self.attack_mode,
            "quiet_first": self.quiet_first,
        }


def load_plan(ref: str) -> PlanFile:
    """The plan at path ``ref``, or the named one in ``PLAN_DIR`` (``s3``)."""
    named = PLAN_DIR / f"{ref}.yaml"
    path = named if "/" not in ref and named.is_file() else Path(ref)
    plan = PlanFile.model_validate(yaml.safe_load(path.read_bytes()))
    agents = load_agents()
    unknown = sorted(set(plan.agents) - set(agents))
    if unknown:
        raise ValueError(f"{path.name}: unknown agents: {unknown}")
    for name, p in plan.agents.items():
        stray = sorted(set(p.attacks) - set(attack_variants([agents[name]], plan.attack_mode)))
        if stray:
            raise ValueError(f"{path.name}: {name} has no attack spec for {stray}")
    return plan
