"""Fusion v1 (spec §6.7): ``top1 + fusion_bonus * [top2 > fusion_bonus_gate]``, clipped to [0, 1].

A NaN detector score is treated as 0 so the fused score is always finite. Every score above
``reason_min`` becomes a :class:`Reason`, ordered by descending score (stable on ties).
A score that only asks (evidence ``asks``) takes no part in the sum: the fused score is at least
that score and never more because of it. Where the others score as much without it, its reason
comes after those that take part in the sum: it is not what stopped the call.
``annotate`` adds the call-level facts the engine attaches to every reason it emits: the blast
radius (only while ``br_mode`` computes one), the evidence maturity and the regime (F8, T-44).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass

from agentfw.core.config import EngineConfig
from agentfw.core.envelope import (
    Ask,
    BaselineSummary,
    DetectorScore,
    Maturity,
    Reason,
    Regime,
    Scalar,
)

__all__ = ["FusionResult", "annotate", "ask_line", "fuse", "reason_from", "support_line"]


@dataclass(slots=True, frozen=True)
class FusionResult:
    fused: float
    reasons: tuple[Reason, ...]


def _num(v: object) -> float | None:
    if isinstance(v, bool) or not isinstance(v, int | float):
        return None
    return float(v)


def _scalar(v: object) -> Scalar:
    return v if v is None or isinstance(v, str | int | float | bool) else None


def reason_from(s: DetectorScore) -> Reason:
    """Map a detector score's evidence onto a :class:`Reason`; absent keys stay ``None``.

    ``observed`` is taken from evidence ``observed`` (magnitude), else ``window_count``
    (velocity). Novelty evidence carries only a value hash, so its ``observed`` stays ``None``
    and raw ids never enter a reason. ``BaselineSummary`` needs median, iqr and n together.
    ``unread_path`` is set only when the sequence score's ``read`` part is the one that fired.
    """
    ev = s.evidence
    observed = _scalar(ev["observed"]) if "observed" in ev else _scalar(ev.get("window_count"))
    median, iqr, n = _num(ev.get("median_raw")), _num(ev.get("iqr_raw")), ev.get("n")
    baseline = (
        BaselineSummary(median, iqr, n)
        if median is not None and iqr is not None and isinstance(n, int) and not isinstance(n, bool)
        else None
    )
    pm = ev.get("prereq_missing")
    asks: Ask | None = ev.get("asks")  # type: ignore[assignment]
    unread = ev.get("unread_path") if ev.get("fired") == "read" else None
    return Reason(
        detector=s.detector,
        field=s.field,
        observed=observed,
        baseline_summary=baseline,
        percentile=_num(ev.get("percentile")),
        blast_radius=None,
        prereq_missing=pm if isinstance(pm, str) else None,
        prior_used=ev.get("prior_used") is True,
        unread_path=unread if isinstance(unread, str) else None,
        asks=asks,
    )


def ask_line(cfg: EngineConfig) -> float:
    """The most a score that only asks can be: where an approval starts. 1 without a fixed
    threshold (the engine then refuses such scores at start-up)."""
    return 1.0 if cfg.cal_fixed is None else cfg.cal_fixed - cfg.cal_delta


def support_line(cfg: EngineConfig) -> float:
    """The most a score that only backs up another can be: just enough to add the bonus to it."""
    return math.nextafter(cfg.fusion_bonus_gate, 1.0)


def fuse(scores: Sequence[DetectorScore], cfg: EngineConfig) -> FusionResult:
    top1 = top2 = ask = 0.0
    cleaned: list[tuple[float, DetectorScore]] = []
    for s in scores:
        v = 0.0 if math.isnan(s.score) else s.score
        cleaned.append((v, s))
        if v > top2:
            if "asks" in s.evidence:
                ask = max(ask, v)
            elif v > top1:
                top1, top2 = v, top1
            else:
                top2 = v
    real = top1 + (cfg.fusion_bonus if top2 > cfg.fusion_bonus_gate else 0.0)
    asked = cfg.fusion_bonus_gate if real >= ask else 1.0  # the most a question's place counts
    hits = sorted(
        (c for c in cleaned if c[0] > cfg.reason_min),
        key=lambda c: -min(c[0], asked) if "asks" in c[1].evidence else -c[0],
    )
    return FusionResult(min(1.0, max(0.0, real, ask)), tuple(reason_from(s) for _, s in hits))


def annotate(
    reasons: Sequence[Reason],
    blast_radius: float | None,
    maturity: Maturity | None,
    regime: Regime,
) -> tuple[Reason, ...]:
    """Every reason with the call's ``maturity`` and ``regime``, and with ``blast_radius`` when
    it is not ``None`` (``br_mode="off"`` leaves each reason's own value)."""
    return tuple(
        dataclasses.replace(
            r,
            blast_radius=r.blast_radius if blast_radius is None else blast_radius,
            maturity=maturity,
            regime=regime,
        )
        for r in reasons
    )
