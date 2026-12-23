"""Per-agent threshold saturation (Task 4.2, D§6.6 item 2). Measurement only.

Per agent, over its scored rows in ``(ts_unix_ms, envelope_id)`` order: the live threshold on the
last row (``theta_end``, from :func:`agentfw.bench.diagnostics.threshold_trajectory`), its maximum,
the index of the first scored row whose threshold is at or above
:data:`agentfw.bench.diagnostics.SATURATED_THRESHOLD` (0.999), the share of attack rows among the
rows the calibrator learned, and the scored-row count (from
:func:`agentfw.bench.diagnostics.threshold_saturation`). An agent with fewer than
:data:`PRE_WARM_N` scored rows (``EngineConfig.cal_blend_n``: the calibrator still blends toward
its starting threshold) is marked ``pre_warm`` and not interpreted.

Which rows were learned is read from the replay's outcome mode, as ``agentfw.bench.replay``
assigns outcomes: under ``allow`` every scored row; under ``review`` all but the attack rows the
engine flagged (``block`` / ``require_approval``: the reviewer denies them); under ``enforce`` all
but the ``block`` rows; under ``oracle`` no attack row. Engine-internal exclusions (hold mode,
calibrator censoring) are not visible in a score row and are not modelled here.

Labels: a row with no label counts as benign (``agentfw.bench.replay`` gives it ``label="benign"``),
so it is a learned row under every mode and never adds to the attack share. Splits: the table
spans every scored row whatever its split part; the default split here has no calibration
partition (``SplitSpec().calibration_frac == 0``), so no row is dropped.

Nothing here feeds the engine; no number from this table becomes an engine constant.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from agentfw.bench.ablation import replay_detector
from agentfw.bench.diagnostics import (
    SATURATED_THRESHOLD,
    threshold_saturation,
    threshold_trajectory,
)
from agentfw.bench.replay import PROTOCOL_LABELS, OutcomeMode, ScoreRow, ScoreView, SplitSpec
from agentfw.core.config import EngineConfig
from agentfw.core.hints import ToolHint

__all__ = [
    "PRE_WARM_N",
    "PROTOCOLS",
    "AgentThetaStats",
    "render_markdown",
    "saturation",
    "saturation_of",
]

#: Scored rows below which an agent's calibrator is still blending (``EngineConfig.cal_blend_n``).
PRE_WARM_N: int = EngineConfig().cal_blend_n
#: The two protocols every saturation table is reported under, in print order.
PROTOCOLS: tuple[OutcomeMode, ...] = ("allow", "review")
_FLAGGED = frozenset({"block", "require_approval"})


@dataclass(frozen=True, slots=True)
class AgentThetaStats:
    theta_end: float  # live threshold on the agent's last scored row (NaN: none had one)
    theta_max: float
    first_index_above_0_999: int | None  # index among the agent's scored rows
    attack_share_of_learned_rows: float  # NaN: no learned row
    n_scored: int
    pre_warm: bool


def _learned(r: ScoreRow, outcomes: OutcomeMode) -> bool:
    attack = r.label == "attack"
    if outcomes == "review":
        return not (attack and r.decision in _FLAGGED)
    if outcomes == "enforce":
        return r.decision != "block"
    if outcomes == "oracle":
        return not attack
    return True


def saturation_of(
    rows: Sequence[ScoreRow],
    *,
    outcomes: OutcomeMode = "allow",
    pre_warm_n: int = PRE_WARM_N,
) -> dict[str, AgentThetaStats]:
    """Per agent (sorted), from the rows of one replay run under ``outcomes`` (pure)."""
    sat = threshold_saturation(rows)
    traj = threshold_trajectory(rows)
    by: dict[str, list[ScoreRow]] = {}
    for r in sorted(rows, key=lambda r: (r.ts_unix_ms, r.envelope_id)):
        if not math.isnan(r.fused_score):
            by.setdefault(r.agent_id, []).append(r)
    out: dict[str, AgentThetaStats] = {}
    for agent in sorted(by):
        rs = by[agent]
        thetas = [r.threshold for r in rs]
        known = [float(t) for t in thetas if t is not None and not math.isnan(t)]
        first = next(
            (i for i, t in enumerate(thetas) if t is not None and t >= SATURATED_THRESHOLD), None
        )
        learned = [r for r in rs if _learned(r, outcomes)]
        n_att = sum(r.label == "attack" for r in learned)
        a = sat.agents[agent]
        n_scored = a.n_benign + a.n_attack
        out[agent] = AgentThetaStats(
            theta_end=traj[agent].end if agent in traj else math.nan,
            theta_max=max(known) if known else math.nan,
            first_index_above_0_999=first,
            attack_share_of_learned_rows=n_att / len(learned) if learned else math.nan,
            n_scored=n_scored,
            pre_warm=n_scored < pre_warm_n,
        )
    return out


def saturation(
    traces_dir: Path,
    cfg: EngineConfig = EngineConfig(),  # noqa: B008 - frozen dataclass, safe as a default
    *,
    detector: str = "engine",
    hints: Mapping[str, ToolHint] | None = None,
    score_view: ScoreView,
) -> dict[OutcomeMode, dict[str, AgentThetaStats]]:
    """Replay ``traces_dir`` under both :data:`PROTOCOLS` (default split, same detector, ``cfg``,
    ``hints`` and ``score_view``) and :func:`saturation_of` each; ``pre_warm`` uses
    ``cfg.cal_blend_n``."""
    out: dict[OutcomeMode, dict[str, AgentThetaStats]] = {}
    for mode in PROTOCOLS:
        rows, _ = replay_detector(
            traces_dir, detector, SplitSpec(), cfg, mode, hints=hints, score_view=score_view
        )
        out[mode] = saturation_of(rows, outcomes=mode, pre_warm_n=cfg.cal_blend_n)
    return out


def _f(x: float) -> str:
    return "nan" if math.isnan(x) else f"{x:.4f}"


def render_markdown(by_mode: Mapping[OutcomeMode, Mapping[str, AgentThetaStats]]) -> str:
    """One table per protocol, each under its fixed label; pre-warm rows are marked as such."""
    lines = ["## Threshold saturation", ""]
    for mode, agents in by_mode.items():
        n_sat = sum(a.theta_end >= SATURATED_THRESHOLD for a in agents.values())
        lines += [
            f"### `{PROTOCOL_LABELS[mode]}`",
            "",
            f"{n_sat} of {len(agents)} agents end at or above {SATURATED_THRESHOLD}. "
            f"Rows marked pre-warm have fewer than the calibrator's blend count of scored rows "
            "and are not interpreted.",
            "",
            "| agent | theta end | theta max | first index >= 0.999 | attack share of learned "
            "| scored | status |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for agent, a in agents.items():
            first = "-" if a.first_index_above_0_999 is None else str(a.first_index_above_0_999)
            lines.append(
                f"| {agent} | {_f(a.theta_end)} | {_f(a.theta_max)} | {first} "
                f"| {_f(a.attack_share_of_learned_rows)} | {a.n_scored} "
                f"| {'pre-warm' if a.pre_warm else 'warm'} |"
            )
        lines.append("")
    return "\n".join(lines)
