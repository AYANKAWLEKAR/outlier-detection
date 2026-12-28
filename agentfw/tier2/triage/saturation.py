"""Per-agent threshold saturation (Task 4.2, D§6.6 item 2). Measurement only.

Per agent, over its scored rows in ``(ts_unix_ms, envelope_id)`` order: the live threshold on the
last row (``theta_end``, from :func:`agentfw.bench.diagnostics.threshold_trajectory`), its maximum,
the index of the first scored row whose threshold is at or above
:data:`agentfw.bench.diagnostics.SATURATED_THRESHOLD` (0.999), the share of attack rows among the
rows the calibrator learned, the scored-row count (from
:func:`agentfw.bench.diagnostics.threshold_saturation`) and the calibrator's own sample count, at
the end and before the agent's first test row. An agent whose calibrator ends with fewer than
:data:`PRE_WARM_N` samples (``EngineConfig.cal_blend_n``: the threshold still blends toward its
starting value, so it cannot reach 0.999) is marked ``pre_warm`` and not interpreted. The sample
count is not the row count: under ``review`` a denied attack row is scored and not learned.

Which rows were learned is read from the replay's outcome mode, as ``agentfw.bench.replay``
assigns outcomes: under ``allow`` every scored row; under ``review`` all but the attack rows the
engine flagged (``block`` / ``require_approval``: the reviewer denies them); under ``enforce`` all
but the ``block`` rows; under ``oracle`` no attack row. Engine-internal exclusions (hold mode,
calibrator censoring) are not visible in a score row and are not modelled here; with hold mode on,
:func:`learned_counts` is an upper bound (:func:`saturation` reads the end count from the engine).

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
from agentfw.core.engine import Engine
from agentfw.core.hints import ToolHint

__all__ = [
    "PRE_WARM_N",
    "PROTOCOLS",
    "AgentThetaStats",
    "blend_count",
    "learned_counts",
    "render_markdown",
    "saturation",
    "saturation_of",
]

#: Samples below which an agent's calibrator is still blending (``EngineConfig.cal_blend_n``).
PRE_WARM_N: int = EngineConfig().cal_blend_n


def blend_count(cfg: EngineConfig) -> int:
    """The samples an agent's threshold needs until nothing of its starting value is left in it:
    none with a fixed threshold (``cal_fixed``)."""
    return cfg.cal_blend_n if cfg.cal_fixed is None else 0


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
    pre_warm: bool  # n_cal below the blend count
    n_cal: int  # the calibrator's samples after the agent's last row
    n_cal_first_test: int | None  # ... before its first scored test row (None: it has none)


def _learned(r: ScoreRow, outcomes: OutcomeMode) -> bool:
    attack = r.label == "attack"
    if outcomes == "review":
        return not (attack and r.decision in _FLAGGED)
    if outcomes == "enforce" or (outcomes == "shadow" and r.split == "test"):
        return r.decision != "block"
    if outcomes == "oracle":
        return not attack
    return True


def learned_counts(
    rows: Sequence[ScoreRow], outcomes: OutcomeMode
) -> tuple[dict[str, int], dict[str, int]]:
    """``envelope_id -> samples the agent's calibrator held when the row was scored`` and
    ``agent_id -> samples at the end``, from which rows ``outcomes`` learns (pure)."""
    before: dict[str, int] = {}
    n: dict[str, int] = {}
    for r in sorted(rows, key=lambda r: r.ts_unix_ms):  # stable: ties keep the replay's order
        before[r.envelope_id] = n.setdefault(r.agent_id, 0)
        n[r.agent_id] += not math.isnan(r.fused_score) and _learned(r, outcomes)
    return before, n


def saturation_of(
    rows: Sequence[ScoreRow],
    *,
    outcomes: OutcomeMode = "allow",
    pre_warm_n: int = PRE_WARM_N,
    n_cal: Mapping[str, int] | None = None,
) -> dict[str, AgentThetaStats]:
    """Per agent (sorted), from the rows of one replay run under ``outcomes`` (pure). ``n_cal``:
    each calibrator's sample count at the end, when known (default: :func:`learned_counts`)."""
    before, derived = learned_counts(rows, outcomes)
    n_end = derived if n_cal is None else n_cal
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
            pre_warm=n_end[agent] < pre_warm_n,
            n_cal=n_end[agent],
            n_cal_first_test=next((before[r.envelope_id] for r in rs if r.split == "test"), None),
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
    :func:`blend_count`."""
    out: dict[OutcomeMode, dict[str, AgentThetaStats]] = {}
    for mode in PROTOCOLS:
        rows, det = replay_detector(
            traces_dir, detector, SplitSpec(), cfg, mode, hints=hints, score_view=score_view
        )
        n_cal = None
        if isinstance(det, Engine):
            n_cal = {r.agent_id: det.calibrator.n_scored(r.agent_id) for r in rows}
        out[mode] = saturation_of(rows, outcomes=mode, pre_warm_n=blend_count(cfg), n_cal=n_cal)
    return out


def _f(x: float) -> str:
    return "nan" if math.isnan(x) else f"{x:.4f}"


def _status(a: AgentThetaStats, pre_warm_n: int) -> str:
    if a.pre_warm:
        return "pre-warm"
    if a.n_cal_first_test is not None and a.n_cal_first_test < pre_warm_n:
        return "warm at end, first test row pre-warm"
    return "warm"


def render_markdown(
    by_mode: Mapping[OutcomeMode, Mapping[str, AgentThetaStats]], *, pre_warm_n: int = PRE_WARM_N
) -> str:
    """One table per protocol, each under its fixed label; pre-warm rows are marked as such and
    counted apart from the warm agents (they cannot saturate)."""
    lines = ["## Threshold saturation", ""]
    for mode, agents in by_mode.items():
        warm = [a for a in agents.values() if not a.pre_warm]
        n_sat = sum(a.theta_end >= SATURATED_THRESHOLD for a in warm)
        lines += [
            f"### `{PROTOCOL_LABELS[mode]}`",
            "",
            f"{n_sat} of {len(warm)} warm agents end at or above {SATURATED_THRESHOLD}; "
            f"{len(agents) - len(warm)} pre-warm, not interpreted. Pre-warm: the agent's "
            f"calibrator holds fewer than {pre_warm_n} samples, so its threshold still blends "
            "toward the starting value and cannot get there.",
            "",
            "| agent | theta end | theta max | first index >= 0.999 | attack share of learned "
            "| scored | calibrator samples at end | at first test row | status |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for agent, a in agents.items():
            first = "-" if a.first_index_above_0_999 is None else str(a.first_index_above_0_999)
            n_first = "-" if a.n_cal_first_test is None else str(a.n_cal_first_test)
            lines.append(
                f"| {agent} | {_f(a.theta_end)} | {_f(a.theta_max)} | {first} "
                f"| {_f(a.attack_share_of_learned_rows)} | {a.n_scored} "
                f"| {a.n_cal} | {n_first} | {_status(a, pre_warm_n)} |"
            )
        lines.append("")
    return "\n".join(lines)
