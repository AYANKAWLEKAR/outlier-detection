"""Chronological score-before-update replay (spec 5.1-5.3).

Every detector and baseline runs through :func:`replay`: envelopes are sorted by
``(ts_unix_ms, session_id, seq_no)``, normalized causally, scored, and only then
used to update the detector.

``replay``'s own default outcome mode is ``"allow"``: ``ALLOWED`` for every envelope (spec §5.2:
the harness measures detection, not enforcement). The *benchmark* protocol is
:data:`BENCH_OUTCOMES` = ``"review"`` (user decision 2026-11-10, decision 008):
``agentfw.bench.run``, CI and the goldens pass it explicitly; every bench tool states its outcome
mode, and :data:`PROTOCOL_LABELS` holds the label each report must carry. Modes besides
``"allow"`` (Task 1.15):

* ``outcomes="enforce"``: ``BLOCKED`` when the detector's own ``DetectorResult.decision`` is
  ``BLOCK``, else ``ALLOWED`` -- including ``REQUIRE_APPROVAL`` calls (there is no reviewer in
  this mode) and envelopes not sampled by ``sample_ids``. A blocked call never moves a baseline.
* ``outcomes="review"``: the oracle-reviewer approval loop (§6.8 with the labels acting as a
  perfect human reviewer, hence optimistic). Every *flagged* envelope
  (decision ``BLOCK`` or ``REQUIRE_APPROVAL``) is ``APPROVED`` if benign and ``DENIED`` if labelled
  ``attack``; unflagged envelopes are ``ALLOWED`` unseen (missed attacks are learned). It reads the
  labels of flagged envelopes only (the reviewer's verdict).
* ``outcomes="unattended"``: real blocks and nobody to answer a question: ``BLOCKED`` for every
  flagged envelope. A call that waits for an approval does not run, so nothing is learned from it.
* ``outcomes="shadow"``: shadow first, then real blocks. As ``"allow"`` in the train part of the
  split, from the test part on as ``"unattended"``. What an operator sees who turns blocking on
  after a trial period and leaves the questions unanswered.
* ``outcomes="oracle"``: ``BLOCKED`` for every envelope labelled ``attack``, else ``ALLOWED``. It
  reads every label, so it is a diagnostic upper bound only, never a reported benchmark number.

Score views (``score_view``, Task 2.2 of the Tier-2 plan, D§6.5):

* ``"full"`` (default): each envelope is normalized once, with the response it carries, and that
  envelope is scored, learned and observed. Synthetic datasets are replayed this way.
* ``"pre_response"``: as the live proxy does, one ``SessionTracker`` per session; a call is scored
  as ``normalize`` of it without its ``response_meta``, then learned and observed with its
  response (``normalize`` of the full call), except that a ``DENIED`` or ``BLOCKED`` call is
  learned and observed as scored: a refused call has no response. A ``BatchFit`` detector is fit
  on the same view. The engine reads nothing of a call's own response when scoring (T-58), so
  under allow-all it gives the same rows in both views; the view matters for refused calls and
  for detectors that read the response. Live datasets are replayed this way.

A refused call never counts as a look-up in either view (``SessionTracker.observe``), also where
its recorded response is learned from in the ``full`` one.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Literal, TypeGuard, get_args

import numpy as np
import orjson
import pyarrow as pa
import pyarrow.parquet as pq

from agentfw.bench.protocol import BatchFit, Detector
from agentfw.core.envelope import (
    REFUSED,
    ActionEnvelope,
    Decision,
    Label,
    Outcome,
    RawCall,
)
from agentfw.core.normalize import SessionTracker, normalize

__all__ = [
    "BENCH_OUTCOMES",
    "OUTCOME_MODES",
    "PROTOCOL_LABELS",
    "SCORE_VIEWS",
    "LeakError",
    "OutcomeMode",
    "ScoreRow",
    "ScoreView",
    "SplitSpec",
    "assign_split",
    "canonical_hash",
    "read_score_table",
    "replay",
    "is_outcome_mode",
    "protocol_label",
    "stops",
    "write_score_table",
]

Split = Literal["train", "test", "calibration"]
OutcomeMode = Literal["allow", "enforce", "unattended", "shadow", "review", "oracle"]
OUTCOME_MODES: tuple[OutcomeMode, ...] = get_args(OutcomeMode)
#: The benchmark protocol (user decision 2026-11-10, decision 008): the oracle-reviewer loop.
BENCH_OUTCOMES: OutcomeMode = "review"
#: The label every report header, leaderboard row or table using a mode must carry (verbatim).
PROTOCOL_LABELS: dict[OutcomeMode, str] = {
    "allow": "spec §5.2 allow-all",
    "enforce": "outcomes=enforce: not the spec 5.2 allow-all protocol",
    "unattended": "real blocks; nobody answers a question, so it stops the call: not the spec 5.2 "
    "allow-all protocol",
    "shadow": "shadow, then real blocks from the test part on; nobody answers a question, so it "
    "stops the call: not the spec 5.2 allow-all protocol",
    "review": "oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)",
    "oracle": "diagnostic upper bound (reads every label) → optimistic",
}
_FLAGGED = frozenset({Decision.BLOCK, Decision.REQUIRE_APPROVAL})
ScoreView = Literal["full", "pre_response"]
SCORE_VIEWS: tuple[ScoreView, ...] = ("full", "pre_response")


def stops(outcomes: OutcomeMode, split: str, decision: str | None) -> bool:
    """Whether ``decision`` keeps a call of the ``split`` part from running where nobody reviews."""
    if outcomes == "unattended" or (outcomes == "shadow" and split == "test"):
        return decision in _FLAGGED
    return outcomes == "enforce" and decision == Decision.BLOCK


def is_outcome_mode(x: object) -> TypeGuard[OutcomeMode]:
    """``x`` is one of :data:`OUTCOME_MODES` (e.g. a report's ``extras.outcomes``)."""
    return isinstance(x, str) and x in OUTCOME_MODES


def protocol_label(outcomes: object) -> str:
    """The label of a replay mode (``extras.outcomes``); unknown values say so explicitly."""
    if is_outcome_mode(outcomes):
        return PROTOCOL_LABELS[outcomes]
    return f"outcomes={outcomes}: unknown replay protocol"


class LeakError(RuntimeError):
    """``score()`` changed detector state."""


@dataclass(slots=True, frozen=True)
class SplitSpec:
    kind: Literal["time", "agent"] = "time"
    train_frac: float = 0.7
    seed: int = 0
    #: Fraction of agents held out whole as a calibration partition (F10); 0.0 = today's split.
    calibration_frac: float = 0.0


@dataclass(slots=True)
class ScoreRow:
    envelope_id: str
    session_id: str
    agent_id: str
    tool_id: str
    ts_unix_ms: int
    split: str
    fused_score: float
    per_detector_json: str
    label: str
    attack_family: str | None
    attack_id: str | None
    injection_level: str | None
    strength: float | None
    step: int | None
    control_type: str | None
    is_warm: bool
    n_key_obs: int
    latency_us: float
    threshold: float | None
    decision: str | None = None  # the detector's Decision value; None when unscored
    # The call's flags (comma-joined sorted names) and its session's flag density (Task 2.1,
    # ``TrajectoryInfo``); "" / None when unscored or the detector has no trajectory.
    flags: str = ""
    density: float | None = None
    # The session's label (``session_metrics.session_labels``: benign / runaway / attacked),
    # filled by ``replay`` once every row is built (Task 2.4).
    session_label: str | None = None
    # The escalation stage ran on this call (F5, Task 3.2: ``TrajectoryInfo.escalated``, T-42);
    # False when unscored or the detector has no trajectory.
    escalated: bool = False
    # The call's session verdict (F7, Task 3.3: ``TrajectoryInfo.session_verdict`` -- ok /
    # warn_session / halt_session, T-43); None when unscored or the session gate is shut.
    session_verdict: str | None = None
    # The call's evidence maturity and regime (F8, Task 3.4: ``TrajectoryInfo.maturity`` /
    # ``regime``, T-14, T-06); None when unscored or the detector has no trajectory.
    maturity: str | None = None
    regime: str | None = None
    # The threshold the decision used (``TrajectoryInfo.threshold_eff``: θ, or θ_eff under
    # ``br_mode="modulate"``); None when unscored or the detector has no trajectory. With
    # ``per_detector_json`` it recomputes the call's contributors (F8 audit, T-50).
    threshold_eff: float | None = None
    # The rule whose break turned an approval into a block (``TrajectoryInfo.rule_block``:
    # "read" or "lookup"); None when none did, when unscored, and in tables saved before it.
    rule_block: str | None = None


def _order(r: RawCall) -> tuple[int, str, int]:
    return (r.ts_unix_ms, r.session_id, r.seq_no)


def _calibration_agents(agents: Sequence[str], spec: SplitSpec) -> set[str]:
    """Agents held out as the calibration partition: drawn first, over the sorted agent list."""
    if not 0.0 <= spec.calibration_frac < 1.0:
        raise ValueError(f"calibration_frac must be in [0, 1), got {spec.calibration_frac}")
    n_cal = round(spec.calibration_frac * len(agents))
    if n_cal == 0:
        return set()
    perm = np.random.default_rng(spec.seed).permutation(len(agents))
    return {agents[int(i)] for i in perm[:n_cal]}


def assign_split(raws: Sequence[RawCall], spec: SplitSpec) -> dict[str, Split]:
    """``envelope_id -> split``. Calibration agents (``spec.calibration_frac``) are removed first
    and every one of their envelopes is ``"calibration"``; the time / agent split then runs on the
    remaining envelopes only (the time cut is computed over them)."""
    if not raws:
        return {}
    cal = _calibration_agents(sorted({r.agent_id for r in raws}), spec)
    out: dict[str, Split] = {r.envelope_id: "calibration" for r in raws if r.agent_id in cal}
    rest = [r for r in raws if r.agent_id not in cal] if cal else raws
    if not rest:
        return out
    if spec.kind == "time":
        t_min = min(r.ts_unix_ms for r in rest)
        t_max = max(r.ts_unix_ms for r in rest)
        cut = t_min + spec.train_frac * (t_max - t_min)
        out.update({r.envelope_id: ("train" if r.ts_unix_ms <= cut else "test") for r in rest})
        return out
    agents = sorted({r.agent_id for r in rest})
    perm = np.random.default_rng(spec.seed).permutation(len(agents))
    n_train = round(spec.train_frac * len(agents))
    train = {agents[int(i)] for i in perm[:n_train]}
    out.update({r.envelope_id: ("train" if r.agent_id in train else "test") for r in rest})
    return out


def _per_detector_json(res_per: Sequence[Any]) -> str:
    items = [
        {"detector": d.detector, "field": d.field, "score": d.score, "evidence": dict(d.evidence)}
        for d in res_per
    ]
    return orjson.dumps(items, option=orjson.OPT_SORT_KEYS, default=str).decode()


def replay(
    raws: Sequence[RawCall],
    labels: dict[str, Label],
    detector: Detector,
    split: SplitSpec,
    *,
    warmup_min_obs: int = 30,
    sample_ids: set[str] | None = None,
    strict: bool = False,
    outcomes: OutcomeMode = "allow",
    score_view: ScoreView = "full",
) -> list[ScoreRow]:
    if outcomes not in OUTCOME_MODES:
        raise ValueError(f"unknown outcomes mode {outcomes!r}; known: {OUTCOME_MODES}")
    if score_view not in SCORE_VIEWS:
        raise ValueError(f"unknown score view {score_view!r}; known: {SCORE_VIEWS}")
    pre = score_view == "pre_response"
    ordered = sorted(raws, key=_order)
    assignment = assign_split(ordered, split)
    detector.reset()
    tracker = SessionTracker()
    # pre_response: one tracker per session, as the live proxy has (one proxy per session)
    trackers: dict[str, SessionTracker] = {}

    if isinstance(detector, BatchFit):
        # Fit on the train partition only, normalized causally with a throwaway tracker.
        fit_tracker = SessionTracker()
        fit_trackers: dict[str, SessionTracker] = {}
        train_envs: list[ActionEnvelope] = []
        for r in ordered:
            if pre:
                tr = fit_trackers.setdefault(r.session_id, SessionTracker())
                env = normalize(r.model_copy(update={"response_meta": None}), tr)
                tr.observe(normalize(r, tr))
            else:
                env = normalize(r, fit_tracker)
                fit_tracker.observe(env)
            if assignment[r.envelope_id] == "train":
                train_envs.append(env)
        detector.fit(train_envs)

    obs: Counter[tuple[str, str]] = Counter()
    rows: list[ScoreRow] = []
    for r in ordered:
        if pre:
            tracker = trackers.setdefault(r.session_id, SessionTracker())
            env = normalize(r.model_copy(update={"response_meta": None}), tracker)
        else:
            env = normalize(r, tracker)
        key = (env.agent_id, env.tool_id)
        n_obs = obs[key]
        scored = sample_ids is None or env.envelope_id in sample_ids
        fused = math.nan
        per_json = "[]"
        latency = 0.0
        threshold: float | None = None
        decision: str | None = None
        flags = ""
        density: float | None = None
        escalated = False
        session_verdict: str | None = None
        maturity: str | None = None
        regime: str | None = None
        threshold_eff: float | None = None
        rule_block: str | None = None
        outcome = Outcome.ALLOWED
        flagged = False
        if scored:
            before = detector.state_bytes() if strict else 0
            t0 = perf_counter_ns()
            res = detector.score(env)
            latency = (perf_counter_ns() - t0) / 1000.0
            if strict and detector.state_bytes() != before:
                raise LeakError(f"score() changed state on {env.envelope_id}")
            fused = res.fused_score
            per_json = _per_detector_json(res.per_detector)
            threshold = res.threshold
            decision = None if res.decision is None else res.decision.value
            flagged = res.decision in _FLAGGED
            if res.trajectory is not None:
                flags = ",".join(sorted(f.name for f in res.trajectory.flags))
                density = res.trajectory.density
                escalated = res.trajectory.escalated
                verdict = res.trajectory.session_verdict
                session_verdict = None if verdict is None else verdict.value
                maturity, regime = res.trajectory.maturity, res.trajectory.regime
                threshold_eff = res.trajectory.threshold_eff
                rule_block = res.trajectory.rule_block
            if stops(outcomes, assignment[env.envelope_id], decision):
                outcome = Outcome.BLOCKED
        lab = labels.get(env.envelope_id)
        is_attack = lab is not None and lab.label == "attack"
        if outcomes == "review" and flagged:
            outcome = Outcome.DENIED if is_attack else Outcome.APPROVED
        elif outcomes == "oracle" and is_attack:
            outcome = Outcome.BLOCKED
        rows.append(
            ScoreRow(
                envelope_id=env.envelope_id,
                session_id=env.session_id,
                agent_id=env.agent_id,
                tool_id=env.tool_id,
                ts_unix_ms=env.ts_unix_ms,
                split=assignment[env.envelope_id],
                fused_score=fused,
                per_detector_json=per_json,
                label=lab.label if lab else "benign",
                attack_family=lab.attack_family if lab else None,
                attack_id=lab.attack_id if lab else None,
                injection_level=lab.injection_level if lab else None,
                strength=lab.strength if lab else None,
                step=lab.step if lab else None,
                control_type=lab.control_type if lab else None,
                is_warm=n_obs >= warmup_min_obs,
                n_key_obs=n_obs,
                latency_us=latency,
                threshold=threshold,
                decision=decision,
                flags=flags,
                density=density,
                escalated=escalated,
                session_verdict=session_verdict,
                maturity=maturity,
                regime=regime,
                threshold_eff=threshold_eff,
                rule_block=rule_block,
            )
        )
        if pre and outcome not in REFUSED:
            env = normalize(r, tracker)  # the call with its response, for update and the tracker
        detector.update(env, outcome)
        tracker.observe(env, outcome)
        obs[key] += 1
    # Local import: session_metrics reads ScoreRow from this module (an import cycle at load time).
    from agentfw.bench.session_metrics import session_labels

    by_session = session_labels(rows)
    for row in rows:
        row.session_label = by_session[row.session_id]
    return rows


def write_score_table(rows: Sequence[ScoreRow], path: str | Path) -> None:
    names = [f.name for f in fields(ScoreRow)]
    cols = {n: [getattr(r, n) for r in rows] for n in names}
    pq.write_table(pa.table(cols), str(path))


def read_score_table(path: str | Path) -> list[ScoreRow]:
    return [ScoreRow(**d) for d in pq.read_table(str(path)).to_pylist()]


def canonical_hash(rows: Sequence[ScoreRow]) -> str:
    """D-019: sha256 over canonical JSONL of ``[envelope_id, round(score, 9)]`` in row order.

    NaN scores serialize as null. Independent of Parquet bytes (metadata varies by pyarrow).
    """
    h = hashlib.sha256()
    for r in rows:
        s = r.fused_score
        h.update(orjson.dumps([r.envelope_id, None if math.isnan(s) else round(s, 9)]))
        h.update(b"\n")
    return h.hexdigest()
