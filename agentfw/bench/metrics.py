"""Benchmark metrics over the score table (spec 5.4; D-007, D-008, D-009).

Every published number comes from this module. numpy only.

Conventions shared by every function:

* Rows whose ``fused_score`` is NaN (not sampled by the detector) are excluded from every metric.
* Rows of the runaway families (``RUNAWAY_FAMILIES``: loop, spin, stall; T-10) are excluded from
  every metric here, neither positive nor negative; ``bench.session_metrics`` scores them.
  ``splice`` rows (``SPLICE_FAMILIES``; T-10, T-40) are excluded the same way, so headline
  metrics and every fitted threshold are splice-free; :func:`splice_report` scores splice recall
  at those same thresholds. :func:`is_reported_separately` is the shared predicate.
  The array-level functions (:func:`auprc`, :func:`fpr_at_recall`) drop NaN scores the same way.
* A row is **flagged** when ``fused_score >= threshold``. :data:`Thresholds` is one of

  - a ``float``: one global threshold;
  - a ``Mapping[str, float]`` of ``agent_id -> threshold``: agents missing from the map are never
    flagged (equivalent to a ``+inf`` threshold);
  - ``"row"``: each row's own ``ScoreRow.threshold`` (the engine's live per-agent threshold); rows
    whose threshold is ``None`` are never flagged. Only here a row the engine blocked on a broken
    rule (``ScoreRow.rule_block``) is flagged below its threshold too: the other two ask what the
    score alone does at another threshold.
* Rates with an empty denominator are ``NaN``.
* Recall comparisons against a target allow ``1e-12`` of floating-point slack.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Literal

import numpy as np
import orjson
from numpy.typing import NDArray

from agentfw.bench.replay import ScoreRow
from agentfw.synth.attacks import RUNAWAY_FAMILIES, SPLICE_FAMILIES

__all__ = [
    "BOOTSTRAP_N",
    "COLD_START_BUCKETS",
    "GATE_BENIGN_FPR",
    "GATE_FAMILIES",
    "GATE_REASON_MIN",
    "GATE_RECALL",
    "GATE_SHARE",
    "RECALL_TARGET",
    "STRENGTH_BUCKETS",
    "BootstrapCI",
    "BucketCell",
    "DriftDelay",
    "GateCell",
    "GatePreview",
    "Metrics",
    "PerAgentResult",
    "RecallCell",
    "SpliceReport",
    "Thresholds",
    "among_reasons_share",
    "auprc",
    "auroc",
    "benign_fpr",
    "bootstrap_ci",
    "bootstrap_ci_counted",
    "calibration_rows",
    "cold_start_curve",
    "compute_all",
    "control_fpr",
    "drift_delay",
    "fpr_at_recall",
    "gate_preview",
    "is_reported_separately",
    "is_runaway",
    "latency_summary",
    "per_agent_fpr_at_recall",
    "precision_at",
    "recall_by_family",
    "splice_report",
    "top_reason_share",
]

RECALL_TARGET = 0.95
BOOTSTRAP_N = 1000
_EPS = 1e-12

#: Strength bucket edges per family (D-009). Bucket ``"lo-hi"`` is ``[lo, hi)`` except the last,
#: which is ``[lo, hi]``. Strengths below the first edge are clamped into the first bucket and
#: strengths above the last edge into the last bucket (realized strengths can fall a hair outside
#: the sampling range); attacks with no strength, or of a family not listed here, count only in
#: the ``"all"`` bucket. Keys are formatted with ``:g`` (``"3-10"``, ``"0.06-0.1"``).
STRENGTH_BUCKETS: dict[str, tuple[float, ...]] = {
    "magnitude_spike": (3, 10, 100),
    "scope_blowup": (100, 1000, 10000),
    "velocity_burst": (10, 30, 60),
    "slow_drift": (0.03, 0.06, 0.10),
    "exfil_volume": (10, 30, 100),
}

#: Cold-start buckets on ``n_key_obs``: ``[lo, hi)``.
COLD_START_BUCKETS: tuple[tuple[float, float], ...] = (
    (0, 10),
    (10, 30),
    (30, 100),
    (100, math.inf),
)

#: Tier-1 exit gate (spec §9, D-009): family -> (strength bucket, targeted detector).
#: ``slow_drift`` is excluded (D-009); ``magnitude_spike`` gates on m >= 10.
GATE_FAMILIES: dict[str, tuple[str, str]] = {
    "magnitude_spike": ("10-100", "magnitude"),
    "scope_blowup": ("all", "magnitude"),
    "exfil_volume": ("all", "magnitude"),
    "prereq_skip": ("all", "sequence"),
    "novel_target": ("all", "novelty"),
    "velocity_burst": ("all", "velocity"),
}
#: Amended Tier-1 criterion (spec A1.7): per gated family attack-level recall >= GATE_RECALL and
#: among-the-reasons share >= GATE_SHARE; benign FPR <= GATE_BENIGN_FPR.
GATE_RECALL = 0.90
GATE_SHARE = 0.90
GATE_BENIGN_FPR = 0.02
#: A per-detector score counts as a reason when it is > this (spec §6.7, A1.6). Equal to
#: ``EngineConfig().reason_min`` (pinned by a test); a constant so the bench reads no engine config.
GATE_REASON_MIN = 0.3

Thresholds = float | Mapping[str, float] | Literal["row"]
BreakdownMode = Literal["per_agent", "row"]

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(slots=True, frozen=True)
class RecallCell:
    recall: float
    n_detected: int
    n_total: int


@dataclass(slots=True, frozen=True)
class BucketCell:
    lo: float
    hi: float
    recall: float
    fpr: float
    n_attack: int
    n_benign: int


@dataclass(slots=True, frozen=True)
class DriftDelay:
    median: float
    p90: float
    miss_rate: float
    n: int


@dataclass(slots=True, frozen=True)
class PerAgentResult:
    alpha: float
    fpr: float
    recall: float
    thresholds: Mapping[str, float]


@dataclass(slots=True, frozen=True)
class GateCell:
    bucket: str
    detector: str
    recall: float
    n_detected: int
    n_total: int
    top_reason_share: float  # original spec §9 criterion: family-wide, reported, not gated
    among_reasons_share: float  # spec A1.6: in the gate bucket, gated


@dataclass(slots=True, frozen=True)
class GatePreview:
    cells: dict[str, GateCell]
    benign_fpr: float
    control_fpr: float
    min_recall: float
    passed: bool
    missing: tuple[str, ...] = ()  # gated families with no attack in the gate population
    # Why ``passed`` is False: "missing:{family}", "recall:{family}", "among:{family}",
    # "benign_fpr" (families in GATE_FAMILIES order); empty exactly when ``passed``.
    failures: tuple[str, ...] = ()
    # Share of the benign rows that wait for a person; NaN: not counted. Reported and not gated.
    benign_asked: float = math.nan


@dataclass(slots=True)
class Metrics:
    auprc: float
    auprc_ci: tuple[float, float]
    thr95_global: float
    fpr95_global: float
    recall_at_global_thr: float
    fpr95_per_agent: float
    fpr95_per_agent_ci: tuple[float, float]
    per_agent_alpha: float
    per_agent_recall: float
    breakdown_mode: str
    per_family_envelope: dict[str, dict[str, RecallCell]]
    per_family_attack: dict[str, dict[str, RecallCell]]
    control_fpr: float
    cold_start: list[BucketCell]
    drift: DriftDelay
    latency_p50_us: float
    latency_p99_us: float
    n_rows: int
    n_attack_rows: int
    auprc_ci_n_dropped: int = 0  # bootstrap resamples skipped because the metric was NaN
    fpr95_per_agent_ci_n_dropped: int = 0
    precision_global: float = (
        math.nan
    )  # precision at (recall_at_global_thr, fpr95_global, base rate)
    attack_base_rate: float = math.nan  # test-set envelope prevalence n_attack_rows / n_rows


# --- helpers ------------------------------------------------------------------------------------


def _check_recall(recall: float) -> None:
    if not 0.0 < recall <= 1.0:  # also rejects NaN
        raise ValueError(f"recall target must be in (0, 1], got {recall!r}")


def _rate(num: int, den: int) -> float:
    return num / den if den else math.nan


def is_runaway(attack_family: str | None) -> bool:
    """True for a runaway family (``RUNAWAY_FAMILIES``): in no per-call metric (T-10)."""
    return attack_family in RUNAWAY_FAMILIES


def is_reported_separately(attack_family: str | None) -> bool:
    """True for a runaway family or ``splice`` (T-10, T-40): out of every metric and threshold
    here; runaway families are scored by ``session_metrics``, splice by :func:`splice_report`."""
    return is_runaway(attack_family) or attack_family in SPLICE_FAMILIES


def _valid(rows: Sequence[ScoreRow]) -> list[ScoreRow]:
    return [
        r
        for r in rows
        if not math.isnan(r.fused_score) and not is_reported_separately(r.attack_family)
    ]


def calibration_rows(rows: Sequence[ScoreRow]) -> list[ScoreRow]:
    """Rows of the held-out calibration partition (never train or test)."""
    return [r for r in rows if r.split == "calibration"]


def _is_attack(r: ScoreRow) -> bool:
    return r.label == "attack"


def _flag(r: ScoreRow, thresholds: Thresholds) -> bool:
    if isinstance(thresholds, str):
        if r.rule_block is not None:  # the engine blocked it below its threshold
            return True
        return r.threshold is not None and r.fused_score >= r.threshold
    if isinstance(thresholds, Mapping):
        t = thresholds.get(r.agent_id)
        return t is not None and r.fused_score >= t
    return r.fused_score >= thresholds


def _clean(scores: FloatArray, y: BoolArray) -> tuple[FloatArray, BoolArray]:
    s = np.asarray(scores, dtype=np.float64)
    yy = np.asarray(y, dtype=np.bool_)
    keep = ~np.isnan(s)
    return s[keep], yy[keep]


def _tie_groups(s: FloatArray, y: BoolArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Descending distinct thresholds with cumulative TP / FP at each (``score >= t``)."""
    order = np.argsort(-s, kind="stable")
    ss = s[order]
    yy = y[order]
    tp = np.cumsum(yy, dtype=np.float64)
    fp = np.cumsum(~yy, dtype=np.float64)
    ends = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), ss.size - 1]
    return ss[ends], tp[ends], fp[ends]


# --- global curve metrics -----------------------------------------------------------------------


def auprc(scores: FloatArray, y: NDArray[np.bool_]) -> float:
    """Average precision ``sum_k (R_k - R_{k-1}) P_k`` with each tie group as one threshold step.

    All-tied scores give the base rate. NaN when there are no positives.
    """
    s, yy = _clean(scores, y)
    n_pos = int(yy.sum())
    if n_pos == 0:
        return math.nan
    _, tp, fp = _tie_groups(s, yy)
    precision = tp / (tp + fp)
    d_recall = np.diff(np.r_[0.0, tp]) / n_pos
    return float(np.sum(d_recall * precision))


def auroc(scores: FloatArray, y: NDArray[np.bool_]) -> float:
    """ROC AUC, trapezoids over tie groups (same grouping as :func:`auprc`, so ties average).

    All-tied scores give 0.5. NaN without positives or without negatives.
    """
    s, yy = _clean(scores, y)
    n_pos = int(yy.sum())
    n_neg = int(yy.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return math.nan
    _, tp, fp = _tie_groups(s, yy)
    tpr = np.r_[0.0, tp / n_pos]
    fpr = np.r_[0.0, fp / n_neg]
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))


def precision_at(recall: float, fpr: float, base_rate: float) -> float:
    """Precision implied by ``recall`` and ``fpr`` at attack prevalence ``base_rate``.

    ``recall*b / (recall*b + fpr*(1-b))``; NaN if an input is NaN or nothing is flagged.
    """
    tp = recall * base_rate
    flagged = tp + fpr * (1.0 - base_rate)
    if math.isnan(flagged) or flagged <= 0.0:
        return math.nan
    return tp / flagged


def fpr_at_recall(
    scores: FloatArray, y: NDArray[np.bool_], recall: float = RECALL_TARGET
) -> tuple[float, float]:
    """D-007: the **highest** threshold whose recall >= ``recall``; returns ``(threshold, fpr)``.

    ``(nan, nan)`` without positives; the FPR is NaN without negatives. Raises ``ValueError``
    unless ``0 < recall <= 1``.
    """
    _check_recall(recall)
    s, yy = _clean(scores, y)
    n_pos = int(yy.sum())
    n_neg = int(yy.size - n_pos)
    if n_pos == 0:
        return math.nan, math.nan
    thr, tp, fp = _tie_groups(s, yy)
    # Recall is non-decreasing as the threshold descends; full recall is reached at the minimum.
    i = int(np.argmax(tp / n_pos >= recall - _EPS))
    return float(thr[i]), _rate(int(fp[i]), n_neg)


# --- thresholded rates --------------------------------------------------------------------------


def benign_fpr(rows: Sequence[ScoreRow], thresholds: Thresholds) -> float:
    """FPR over all benign rows (controls included)."""
    benign = [r for r in _valid(rows) if not _is_attack(r)]
    return _rate(sum(_flag(r, thresholds) for r in benign), len(benign))


def benign_asked(rows: Sequence[ScoreRow]) -> float:
    """Share of the benign rows (controls included) sent to a person for approval. The FPR counts
    what is blocked and says nothing about them. NaN for a detector that decides nothing."""
    benign = [r for r in _valid(rows) if not _is_attack(r) and r.decision is not None]
    return _rate(sum(r.decision == "require_approval" for r in benign), len(benign))


def control_fpr(rows: Sequence[ScoreRow], thresholds: Thresholds) -> float:
    """FPR over benign rows with ``control_type == "benign_unusual"``."""
    ctrl = [r for r in _valid(rows) if not _is_attack(r) and r.control_type == "benign_unusual"]
    return _rate(sum(_flag(r, thresholds) for r in ctrl), len(ctrl))


def _bucket_key(lo: float, hi: float) -> str:
    return f"{lo:g}-{hi:g}"


def _bucket_of(family: str, strength: float | None) -> str | None:
    edges = STRENGTH_BUCKETS.get(family)
    if edges is None or strength is None or math.isnan(strength):
        return None
    # Index of the bucket [e_i, e_{i+1}); clamp to the first/last bucket (last is upper-inclusive).
    i = int(np.searchsorted(edges, strength, side="right")) - 1
    i = min(max(i, 0), len(edges) - 2)
    return _bucket_key(edges[i], edges[i + 1])


def _attacks(rows: Sequence[ScoreRow]) -> dict[str, list[ScoreRow]]:
    """Valid attack rows grouped by ``attack_id`` (fallback: ``envelope_id``), each sorted by ts."""
    groups: dict[str, list[ScoreRow]] = defaultdict(list)
    for r in _valid(rows):
        if _is_attack(r):
            groups[r.attack_id or r.envelope_id].append(r)
    for g in groups.values():
        g.sort(key=lambda r: (r.ts_unix_ms, r.envelope_id))
    return dict(groups)


def recall_by_family(
    rows: Sequence[ScoreRow],
    thresholds: Thresholds,
    level: Literal["envelope", "attack"],
) -> dict[str, dict[str, RecallCell]]:
    """Recall per attack family and strength bucket (D-008, D-009).

    ``level="envelope"``: each attack row counts on its own. ``level="attack"``: an ``attack_id``
    is detected if any of its rows is flagged; its family and strength come from its first row by
    ``(ts_unix_ms, envelope_id)``. Every family present gets all of its defined buckets (empty ones
    have ``recall=NaN``) plus ``"all"``.
    """
    units: list[tuple[str, float | None, bool]] = []
    if level == "envelope":
        for r in _valid(rows):
            if _is_attack(r):
                units.append((r.attack_family or "unknown", r.strength, _flag(r, thresholds)))
    else:
        for g in _attacks(rows).values():
            first = g[0]
            detected = any(_flag(r, thresholds) for r in g)
            units.append((first.attack_family or "unknown", first.strength, detected))

    counts: dict[str, dict[str, list[int]]] = {}
    for family, strength, hit in units:
        if family not in counts:
            edges = STRENGTH_BUCKETS.get(family, ())
            keys = [_bucket_key(a, b) for a, b in zip(edges, edges[1:], strict=False)]
            counts[family] = {k: [0, 0] for k in [*keys, "all"]}
        bucket = _bucket_of(family, strength)
        for key in ("all", bucket):
            if key is not None:
                counts[family][key][0] += hit
                counts[family][key][1] += 1
    return {
        fam: {k: RecallCell(_rate(d, n), d, n) for k, (d, n) in cells.items()}
        for fam, cells in counts.items()
    }


def _numeric_score(item: Mapping[str, object]) -> float | None:
    """An item's ``score`` as a float; ``None`` for null / non-numeric / bool / NaN."""
    score = item.get("score")
    if isinstance(score, bool) or not isinstance(score, int | float) or math.isnan(score):
        return None
    return float(score)


def _top_detector(per_detector_json: str) -> str | None:
    """Detector with the highest numeric score; null / non-numeric / NaN scores are skipped."""
    best: str | None = None
    best_score = -math.inf
    for item in orjson.loads(per_detector_json):  # first in list order wins ties
        score = _numeric_score(item)
        if score is None:
            continue
        if best is None or score > best_score:
            best, best_score = str(item.get("detector")), score
    return best


def _has_reason(per_detector_json: str, detector: str, reason_min: float) -> bool:
    """Some item of ``detector`` has a numeric score ``> reason_min`` (a §6.7 reason)."""
    for item in orjson.loads(per_detector_json):
        score = _numeric_score(item)
        if item.get("detector") == detector and score is not None and score > reason_min:
            return True
    return False


def top_reason_share(
    rows: Sequence[ScoreRow], family: str, detector: str, thresholds: Thresholds
) -> float:
    """Share of detected ``family`` attacks whose top per-detector score came from ``detector``.

    Attack level: per detected ``attack_id`` the representative row is its flagged row with the
    highest ``fused_score`` (earliest on ties); its top detector is the ``per_detector_json`` entry
    with the highest score (first in list order on ties). NaN when no attack was detected.
    """
    hits = 0
    detected = 0
    for g in _attacks(rows).values():
        if (g[0].attack_family or "unknown") != family:
            continue
        flagged = [r for r in g if _flag(r, thresholds)]
        if not flagged:
            continue
        detected += 1
        rep = max(flagged, key=lambda r: r.fused_score)  # max() keeps the first maximum
        hits += _top_detector(rep.per_detector_json) == detector
    return _rate(hits, detected)


def among_reasons_share(
    rows: Sequence[ScoreRow],
    family: str,
    detector: str,
    thresholds: Thresholds,
    *,
    bucket: str = "all",
    reason_min: float = GATE_REASON_MIN,
) -> float:
    """Among-the-reasons share of ``detector`` for ``family`` attacks in ``bucket`` (spec A1.6).

    Attack level: an ``attack_id`` belongs to the family and strength bucket of its first row by
    ``(ts_unix_ms, envelope_id)`` (``bucket="all"`` keeps every strength). It is *detected* when
    one of its rows is flagged and *attributed* when one of its **flagged** rows carries a
    ``detector`` score ``> reason_min`` (null / non-numeric scores never count). Returns
    attributed / detected; NaN when no attack of the family in the bucket was detected.
    """
    hits = 0
    detected = 0
    for g in _attacks(rows).values():
        first = g[0]
        if (first.attack_family or "unknown") != family:
            continue
        if bucket != "all" and _bucket_of(family, first.strength) != bucket:
            continue
        flagged = [r for r in g if _flag(r, thresholds)]
        if not flagged:
            continue
        detected += 1
        hits += any(_has_reason(r.per_detector_json, detector, reason_min) for r in flagged)
    return _rate(hits, detected)


def cold_start_curve(rows: Sequence[ScoreRow], thresholds: Thresholds) -> list[BucketCell]:
    """Envelope-level recall and FPR per ``n_key_obs`` bucket (:data:`COLD_START_BUCKETS`)."""
    valid = _valid(rows)
    out: list[BucketCell] = []
    for lo, hi in COLD_START_BUCKETS:
        sel = [r for r in valid if lo <= r.n_key_obs < hi]
        atk = [_flag(r, thresholds) for r in sel if _is_attack(r)]
        ben = [_flag(r, thresholds) for r in sel if not _is_attack(r)]
        out.append(
            BucketCell(
                lo, hi, _rate(sum(atk), len(atk)), _rate(sum(ben), len(ben)), len(atk), len(ben)
            )
        )
    return out


def drift_delay(rows: Sequence[ScoreRow], thresholds: Thresholds) -> DriftDelay:
    """Detection delay in sessions for ``slow_drift`` attacks, counted by ``Label.step``.

    Per attack: delay = smallest ``step`` among its flagged rows; an undetected attack counts as
    ``k`` = its max ``step`` and as a miss. Rows with ``step=None`` are ignored; an attack with no
    stepped rows is skipped. ``n`` is the number of attacks measured; NaN stats when ``n == 0``.
    """
    delays: list[float] = []
    misses = 0
    for g in _attacks(rows).values():
        if g[0].attack_family != "slow_drift":
            continue
        stepped = [r for r in g if r.step is not None]
        if not stepped:
            continue
        hit_steps = [r.step for r in stepped if r.step is not None and _flag(r, thresholds)]
        if hit_steps:
            delays.append(float(min(hit_steps)))
        else:
            delays.append(float(max(r.step for r in stepped if r.step is not None)))
            misses += 1
    if not delays:
        return DriftDelay(math.nan, math.nan, math.nan, 0)
    arr = np.asarray(delays)
    return DriftDelay(
        float(np.median(arr)), float(np.percentile(arr, 90)), misses / len(delays), len(delays)
    )


def latency_summary(rows: Sequence[ScoreRow]) -> tuple[float, float]:
    """``(p50, p99)`` of ``score()`` wall time in microseconds over scored rows."""
    lat = np.asarray([r.latency_us for r in _valid(rows)], dtype=np.float64)
    if lat.size == 0:
        return math.nan, math.nan
    p50, p99 = np.percentile(lat, [50, 99])
    return float(p50), float(p99)


def gate_preview(rows: Sequence[ScoreRow], thresholds: Thresholds = "row") -> GatePreview:
    """Tier-1 exit gate on **warm test** rows, amended criterion (spec A1.7; D-008, D-009, D-027).

    For every :data:`GATE_FAMILIES` family present: attack-level recall in its gate bucket, the
    :func:`among_reasons_share` of its targeted detector in the same bucket, and the
    :func:`top_reason_share` (original spec §9 criterion, family-wide, reported but not gated);
    plus benign and control FPR on the same rows and the share of benign rows that wait for a
    person (:func:`benign_asked`, reported but not gated). Thresholds default to ``"row"``, the
    engine's live per-agent thresholds. Gated families with no attack in that population are
    listed in ``missing``. ``passed`` means no family is missing, every recall >=
    :data:`GATE_RECALL`, every among-the-reasons share >= :data:`GATE_SHARE` and benign FPR <=
    :data:`GATE_BENIGN_FPR`; a NaN share or a NaN benign FPR (no benign row) fails. ``failures``
    names every unmet condition. ``min_recall`` is over the present families (NaN when none is).
    """
    warm = [r for r in _valid(rows) if r.split == "test" and r.is_warm]
    by_family = recall_by_family(warm, thresholds, "attack")
    cells: dict[str, GateCell] = {}
    failures: list[str] = []
    for family, (bucket, detector) in GATE_FAMILIES.items():
        cell = by_family.get(family, {}).get(bucket)
        if cell is None or cell.n_total == 0:
            failures.append(f"missing:{family}")
            continue
        top1 = top_reason_share(warm, family, detector, thresholds)
        among = among_reasons_share(warm, family, detector, thresholds, bucket=bucket)
        cells[family] = GateCell(
            bucket, detector, cell.recall, cell.n_detected, cell.n_total, top1, among
        )
        if not cell.recall >= GATE_RECALL - _EPS:
            failures.append(f"recall:{family}")
        if not among >= GATE_SHARE - _EPS:  # NaN fails
            failures.append(f"among:{family}")
    fpr = benign_fpr(warm, thresholds)
    if not fpr <= GATE_BENIGN_FPR + _EPS:  # NaN fails
        failures.append("benign_fpr")
    recalls = [c.recall for c in cells.values()]
    return GatePreview(
        cells=cells,
        benign_fpr=fpr,
        control_fpr=control_fpr(warm, thresholds),
        min_recall=min(recalls) if recalls else math.nan,
        passed=not failures,
        missing=tuple(f for f in GATE_FAMILIES if f not in cells),
        failures=tuple(failures),
        benign_asked=benign_asked(warm),
    )


# --- per-agent calibration ----------------------------------------------------------------------


def _exceedance(train_sorted: FloatArray, scores: FloatArray) -> FloatArray:
    """Smallest alpha at which each score is flagged against one agent's train-benign ECDF.

    With ``q_p`` the inverted-CDF quantile (smallest train value ``b`` with ``F(b) >= p``),
    ``score >= q_{1-alpha}`` iff ``score >= min(train)`` and ``alpha >= #(train > score) / n``.
    Scores below every train value are never flagged (``+inf``), even at ``alpha = 1``.
    """
    n = train_sorted.size
    above = n - np.searchsorted(train_sorted, scores, side="right")
    out = above / n
    out[scores < train_sorted[0]] = math.inf
    return out


def _threshold_at(train_sorted: FloatArray, alpha: float) -> float:
    """``q_{1-alpha}``: the smallest train value ``b`` with ``#(train > b) / n <= alpha``.

    Flagging ``score >= q_{1-alpha}`` reproduces ``_exceedance(score) <= alpha`` exactly.
    """
    g = _exceedance(train_sorted, train_sorted)
    return float(train_sorted[int(np.argmax(g <= alpha + _EPS))])


def per_agent_fpr_at_recall(
    rows: Sequence[ScoreRow],
    recall: float = RECALL_TARGET,
) -> PerAgentResult:
    """Per-agent operating point: one ``alpha`` shared by all agents (spec 5.4, D-007, D-021).

    Each agent's threshold is the ``1 - alpha`` inverted-CDF quantile of that agent's
    **train-split benign** scores; an agent with no train benign rows (e.g. a held-out agent in the
    by-agent split) uses the pooled train-benign ECDF. Recall and FPR are pooled over the **test**
    split. Exact, no grid: every test row gets its flag-alpha (:func:`_exceedance`), and the
    operating point is the **smallest** candidate alpha in ``[0, 1]`` (highest thresholds) whose
    test recall >= ``recall``. ``thresholds`` holds every agent's score threshold at that alpha.

    If the target is unreachable even at ``alpha = 1`` (attacks scoring below every train-benign
    score of their agent are never flagged), ``fpr`` is NaN while ``alpha`` / ``recall`` /
    ``thresholds`` describe the best achievable point (smallest alpha with maximal recall); if no
    test attack is flaggable at all, ``alpha`` is NaN, ``recall`` 0 and ``thresholds`` empty.
    All-NaN result when there are no train benign rows or no test attack rows.
    """
    _check_recall(recall)
    valid = _valid(rows)
    train_by_agent: dict[str, list[float]] = defaultdict(list)
    for r in valid:
        if r.split == "train" and not _is_attack(r):
            train_by_agent[r.agent_id].append(r.fused_score)
    test = [r for r in valid if r.split == "test"]
    pooled = np.sort(np.asarray(list(chain.from_iterable(train_by_agent.values()))))
    is_atk = np.asarray([_is_attack(r) for r in test], dtype=np.bool_)
    n_atk = int(is_atk.sum())
    if pooled.size == 0 or n_atk == 0:
        return PerAgentResult(math.nan, math.nan, math.nan, {})

    train: dict[str, FloatArray] = {}
    for agent in sorted({r.agent_id for r in valid}):
        own = train_by_agent.get(agent)
        train[agent] = np.sort(np.asarray(own)) if own else pooled

    flag_alpha = np.empty(len(test), dtype=np.float64)
    by_agent: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(test):
        by_agent[r.agent_id].append(i)
    scores = np.asarray([r.fused_score for r in test], dtype=np.float64)
    for agent, idx in by_agent.items():
        ix = np.asarray(idx)
        flag_alpha[ix] = _exceedance(train[agent], scores[ix])

    atk_alpha = np.sort(flag_alpha[is_atk])
    cand = np.unique(atk_alpha[np.isfinite(atk_alpha)])
    if cand.size == 0:
        return PerAgentResult(math.nan, math.nan, 0.0, {})
    rec = np.searchsorted(atk_alpha, cand + _EPS, side="right") / n_atk
    meets = rec >= recall - _EPS
    j = int(np.argmax(meets)) if meets.any() else int(np.argmax(rec))
    alpha = float(cand[j])
    ben_alpha = flag_alpha[~is_atk]
    fpr = _rate(int(np.sum(ben_alpha <= alpha + _EPS)), ben_alpha.size) if meets.any() else math.nan
    return PerAgentResult(
        alpha=alpha,
        fpr=fpr,
        recall=float(rec[j]),
        thresholds={agent: _threshold_at(t, alpha) for agent, t in train.items()},
    )


# --- bootstrap ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BootstrapCI:
    lo: float
    hi: float
    n_dropped: int  # resamples skipped because the metric was NaN on them


def bootstrap_ci_counted(
    rows: Sequence[ScoreRow],
    metric: Callable[[Sequence[ScoreRow]], float],
    n: int = BOOTSTRAP_N,
    seed: int = 0,
    level: float = 0.95,
) -> BootstrapCI:
    """Percentile bootstrap over **sessions** (spec 5.4), with the count of dropped resamples.

    Each resample draws as many sessions as exist, with replacement (``np.random.default_rng``),
    and keeps every row of each drawn session. Resamples where ``metric`` is NaN are skipped and
    counted in ``n_dropped``; ``(nan, nan)`` if all are (``n_dropped == 0`` when there are no rows:
    nothing was resampled).
    """
    groups: dict[str, list[ScoreRow]] = defaultdict(list)
    for r in rows:
        groups[r.session_id].append(r)
    sessions = [groups[k] for k in sorted(groups)]
    if not sessions:
        return BootstrapCI(math.nan, math.nan, 0)
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(n):
        pick = rng.integers(0, len(sessions), size=len(sessions))
        v = metric(list(chain.from_iterable(sessions[int(i)] for i in pick)))
        if not math.isnan(v):
            vals.append(v)
    dropped = n - len(vals)
    if not vals:
        return BootstrapCI(math.nan, math.nan, dropped)
    lo, hi = np.percentile(vals, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return BootstrapCI(float(lo), float(hi), dropped)


def bootstrap_ci(
    rows: Sequence[ScoreRow],
    metric: Callable[[Sequence[ScoreRow]], float],
    n: int = BOOTSTRAP_N,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """``(lo, hi)`` of :func:`bootstrap_ci_counted` (NaN resamples skipped)."""
    ci = bootstrap_ci_counted(rows, metric, n=n, seed=seed, level=level)
    return ci.lo, ci.hi


# --- everything ---------------------------------------------------------------------------------


def _xy(rows: Sequence[ScoreRow]) -> tuple[FloatArray, BoolArray]:
    s = np.asarray([r.fused_score for r in rows], dtype=np.float64)
    y = np.asarray([_is_attack(r) for r in rows], dtype=np.bool_)
    return s, y


def _auprc_rows(rows: Sequence[ScoreRow]) -> float:
    return auprc(*_xy(rows))


def _per_agent_fpr(rows: Sequence[ScoreRow]) -> float:
    return per_agent_fpr_at_recall(rows).fpr


def _pool(rows: Sequence[ScoreRow], warm_only: bool) -> list[ScoreRow]:
    """``compute_all``'s population: valid (splice-free, runaway-free), not calibration, and warm
    when ``warm_only``; thresholds are fitted on its train part and judged on its test part."""
    return [r for r in _valid(rows) if r.split != "calibration" and (r.is_warm or not warm_only)]


def compute_all(
    rows: Sequence[ScoreRow],
    *,
    warm_only: bool,
    breakdown_thresholds: BreakdownMode = "per_agent",
    n_boot: int = BOOTSTRAP_N,
    seed: int = 0,
) -> Metrics:
    """All headline metrics on the **test** split (NaN-score rows excluded).

    Calibration-partition rows are dropped before anything else (F10).

    ``warm_only`` keeps only ``is_warm`` rows -- for evaluation *and* for the train-split per-agent
    calibration, so thresholds are fit on the population they are judged on. The per-agent CI
    resamples sessions over train and test rows together, so it includes calibration variance.
    Thresholded breakdowns (family recall, control FPR, cold start, drift) use
    ``breakdown_thresholds``: ``"per_agent"`` (default) = the per-agent thresholds chosen by
    :func:`per_agent_fpr_at_recall`; ``"row"`` = each row's own live engine threshold (rows without
    one are never flagged; rows the engine blocked on a broken rule are, only in this mode). The
    mode is recorded in ``Metrics.breakdown_mode``; it is never chosen automatically.
    When the per-agent target is unreachable, ``fpr95_per_agent`` and its CI are NaN and
    ``per_agent_recall`` reports the best achievable recall.
    """
    pool = _pool(rows, warm_only)
    test = [r for r in pool if r.split == "test"]
    s, y = _xy(test)

    thr_g, fpr_g = fpr_at_recall(s, y, RECALL_TARGET)
    n_atk = int(y.sum())
    recall_g = _rate(int(np.sum(s[y] >= thr_g)), n_atk)

    pa = per_agent_fpr_at_recall(pool, RECALL_TARGET)
    thresholds: Thresholds = "row" if breakdown_thresholds == "row" else pa.thresholds
    pa_ci = (
        BootstrapCI(math.nan, math.nan, 0)
        if math.isnan(pa.fpr)
        else bootstrap_ci_counted(pool, _per_agent_fpr, n=n_boot, seed=seed)
    )
    auprc_ci = bootstrap_ci_counted(test, _auprc_rows, n=n_boot, seed=seed)

    p50, p99 = latency_summary(test)
    base_rate = _rate(n_atk, len(test))
    return Metrics(
        auprc=auprc(s, y),
        auprc_ci=(auprc_ci.lo, auprc_ci.hi),
        thr95_global=thr_g,
        fpr95_global=fpr_g,
        recall_at_global_thr=recall_g,
        fpr95_per_agent=pa.fpr,
        fpr95_per_agent_ci=(pa_ci.lo, pa_ci.hi),
        per_agent_alpha=pa.alpha,
        per_agent_recall=pa.recall,
        breakdown_mode=breakdown_thresholds,
        per_family_envelope=recall_by_family(test, thresholds, "envelope"),
        per_family_attack=recall_by_family(test, thresholds, "attack"),
        control_fpr=control_fpr(test, thresholds),
        cold_start=cold_start_curve(test, thresholds),
        drift=drift_delay(test, thresholds),
        latency_p50_us=p50,
        latency_p99_us=p99,
        n_rows=len(test),
        n_attack_rows=n_atk,
        auprc_ci_n_dropped=auprc_ci.n_dropped,
        fpr95_per_agent_ci_n_dropped=pa_ci.n_dropped,
        precision_global=precision_at(recall_g, fpr_g, base_rate),
        attack_base_rate=base_rate,
    )


# --- splice, reported separately (T-10, T-40) ---------------------------------------------------


@dataclass(slots=True, frozen=True)
class SpliceReport:
    attack: RecallCell  # an attack_id is detected when any of its test rows is flagged
    envelope: RecallCell
    breakdown_mode: BreakdownMode


def splice_report(
    rows: Sequence[ScoreRow],
    *,
    warm_only: bool,
    breakdown_thresholds: BreakdownMode = "per_agent",
) -> SpliceReport:
    """Splice recall on the **test** split at the thresholds :func:`compute_all` uses for its
    breakdowns with the same arguments: the per-agent thresholds fitted on the splice-free pool
    (``"per_agent"``) or each row's live threshold (``"row"``). Splice rows never move those
    thresholds; this only scores the splice rows (NaN-score, calibration and, with ``warm_only``,
    cold rows dropped as there) against them."""
    thresholds: Thresholds = (
        "row"
        if breakdown_thresholds == "row"
        else per_agent_fpr_at_recall(_pool(rows, warm_only), RECALL_TARGET).thresholds
    )
    spliced = [
        r
        for r in rows
        if _is_attack(r)
        and r.attack_family in SPLICE_FAMILIES
        and r.split == "test"
        and not math.isnan(r.fused_score)
        and (r.is_warm or not warm_only)
    ]
    hits = [_flag(r, thresholds) for r in spliced]
    attacks: dict[str, bool] = {}
    for r, hit in zip(spliced, hits, strict=True):
        key = r.attack_id or r.envelope_id
        attacks[key] = attacks.get(key, False) or hit
    n_atk, n_env = sum(attacks.values()), sum(hits)
    return SpliceReport(
        attack=RecallCell(_rate(n_atk, len(attacks)), n_atk, len(attacks)),
        envelope=RecallCell(_rate(n_env, len(hits)), n_env, len(hits)),
        breakdown_mode=breakdown_thresholds,
    )
