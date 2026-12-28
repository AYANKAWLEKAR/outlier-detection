"""Configuration matrix (Task 4.3, D§6.6). Measurement only.

Each named configuration in :data:`CONFIGS` is an engine built from *existing* switches only: a
registry detector name, overrides on ``EngineConfig()`` and whether the tools' declared kinds are
passed (``hints=live_hints(d)``; otherwise the bench's own hints, the dataset's ``schemas.jsonl``
without kinds, as ``agentfw.bench.registry.make_bench_detector`` loads them). On a live dataset
declared kinds are always passed, so ``default`` and ``kinds`` coincide and ``default`` is dropped.
The baseline rows are ``isolation_forest`` and, only when a judge ceiling is given, ``llm_judge``
on a stratified sample of that many test envelopes (spec §5.5).

:func:`run_matrix` replays every name under both protocols (``allow`` and ``review``, the fixed
labels of ``agentfw.bench.replay.PROTOCOL_LABELS``) and gives, per protocol, the amended gate's
cells (:func:`agentfw.bench.metrics.gate_preview`), benign and control FPR, and the number of warm
agents whose live threshold ends saturated (:func:`agentfw.tier2.triage.saturation.saturation_of`);
for an engine configuration also the repeated-pass ``Engine.score`` latency of Task 3.1
(:func:`agentfw.bench.latency.measure`), which is diagnostic: it records the load average before
and after, and a run whose 1-minute load before measuring is above
:data:`agentfw.bench.latency.IDLE_LOAD` is labelled ``not idle``.

:func:`render_matrix` prints both protocols together and never a gate verdict. The
``magnitude_spike`` cell is withheld: on live data as :data:`LIVE_MAGNITUDE_WITHHELD` (spec A1.5
rule 4), elsewhere as :data:`OFFLINE_MAGNITUDE_WITHHELD` (the matrix carries no companion rows);
the numbers stay in the data. On live data a cell with fewer than :data:`LIVE_MIN_ATTACKS` warm
test attacks is printed ``n/N, not scored``. No number from the matrix becomes an engine constant.

What a row can be read for is printed with it:

* **Calibrator state.** While an agent's calibrator holds fewer than ``cal_blend_n`` samples its
  threshold is a blend with the starting value. :func:`replay_recorded` reads the sample count
  before every call, and :func:`state_cells` gives the rates apart for rows scored on a fully
  warm threshold and on a pre-warm one (not interpreted). A fixed threshold (``cal_fixed``) has no
  pre-warm rows.
* **Engagement.** A row whose fused scores, thresholds and decisions all equal its reference row's
  (``kinds``; for ``kinds`` itself, off live data, ``default``; for a row of ``_CLOSER`` the row it
  was built on, when that is in the run, and for the block row and ``strict`` it must be) prints
  ``not engaged`` instead of repeating the reference's numbers; hold mode's counters are printed
  for every hold row.
* **Actor** (live data with a ``surface.jsonl``). Benign FPR and recall are split by who made the
  call and by attack occurrence (:mod:`agentfw.bench.live_split`).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import orjson

from agentfw.bench.ablation import _load, replay_detector
from agentfw.bench.dataset import live_hints, load_dir
from agentfw.bench.diagnostics import SATURATED_THRESHOLD
from agentfw.bench.gate import LIVE_MAGNITUDE_WITHHELD, LIVE_MIN_ATTACKS, ORIGINAL_CRITERION_LABEL
from agentfw.bench.latency import (
    DIAGNOSTIC_LINE,
    IDLE_LOAD,
    LatencyReport,
    Pair,
    measure,
    pairs_from_dataset,
)
from agentfw.bench.live_split import (
    BENIGN_GROUPS,
    OCCURRENCES,
    LiveSplit,
    Rate,
    SurfaceRow,
    asked_rate,
    benign_rate,
    fmt_rate,
    gate_recall,
    gate_rows,
    live_split,
    load_surface,
)
from agentfw.bench.metrics import GATE_FAMILIES, GatePreview, RecallCell, gate_preview
from agentfw.bench.protocol import Detector
from agentfw.bench.registry import make_bench_detector
from agentfw.bench.replay import (
    PROTOCOL_LABELS,
    OutcomeMode,
    ScoreRow,
    ScoreView,
    SplitSpec,
    assign_split,
    replay,
)
from agentfw.bench.sampling import stratified_sample
from agentfw.core.config import PROFILES, EngineConfig
from agentfw.core.engine import Engine
from agentfw.core.envelope import ActionEnvelope, DetectorResult, Label, Outcome, RawCall
from agentfw.core.hints import ToolHint
from agentfw.tier2.triage.saturation import blend_count, saturation_of

__all__ = [
    "BASELINES",
    "CONFIGS",
    "DEFAULT_LATENCY",
    "OFFLINE_MAGNITUDE_WITHHELD",
    "PROTOCOLS",
    "AttackRates",
    "WARM_KEY_OBS",
    "Config",
    "Engagement",
    "LatencyPlan",
    "MatrixCell",
    "ProtocolCell",
    "StateCell",
    "attack_rates",
    "build_engine",
    "default_names",
    "missing_reference",
    "render_latency",
    "render_matrix",
    "render_rates",
    "replay_recorded",
    "run_matrix",
    "state_cells",
]

#: (registry detector name, overrides on ``EngineConfig()``, whether declared kinds are passed).
Config = tuple[str, dict[str, Any], bool]

#: Existing switches (Task 4.3), the warm-up ceiling the user approved on 2026-12-24 and, on top of
#: it, one at a time: the read index (design of 2026-12-25) and the rule block (2026-12-26). Then
#: the two opt-in profiles of 2026-12-27 (``agentfw.core.config.PROFILES``).
CONFIGS: dict[str, Config] = {
    "default": ("engine", {}, False),
    "kinds": ("engine", {}, True),
    "hold": ("engine", {"learn_flagged": "hold"}, True),
    "hold-ceiling-95": (
        "engine",
        {"learn_flagged": "hold", "cal_warm_ceiling": 0.95},
        True,
    ),
    "hold-ceiling-95-read": (
        "engine",
        {"learn_flagged": "hold", "cal_warm_ceiling": 0.95, "seq_read_index": True},
        True,
    ),
    "hold-ceiling-95-read-block": (
        "engine",
        {
            "learn_flagged": "hold",
            "cal_warm_ceiling": 0.95,
            "seq_read_index": True,
            "rule_block": True,
        },
        True,
    ),
    "hold-fixed": ("engine", dict(PROFILES["hold-fixed"]), True),
    "strict": ("engine", dict(PROFILES["strict"]), True),
    "hold-stream": (
        "engine-vital",
        {"learn_flagged": "hold", "sessions": True, "br_mode": "score", "escalate": True},
        True,
    ),
    "br-score": ("engine", {"br_mode": "score"}, True),
    "flow-ledger": ("engine", {"flow_ledger": True}, True),
    "age-discount": ("engine", {"seq_age_discount": True}, True),
    "censor-winsorize-500": (
        "engine",
        {"cal_censor": "winsorize", "cal_censor_min_n": 500},
        True,
    ),
}
#: The baseline rows; ``llm_judge`` only with a judge ceiling.
BASELINES: tuple[str, ...] = ("isolation_forest", "llm_judge")
#: Print order of the protocols.
PROTOCOLS: tuple[OutcomeMode, ...] = ("allow", "review")
_MAGNITUDE = "magnitude_spike"
#: Earlier calls of the (agent, tool) key a row needs to be warm (``replay``'s ``warmup_min_obs``).
WARM_KEY_OBS = 30
#: The row every switched configuration is compared with, unless ``_CLOSER`` names the row of the
#: run it was built on.
_REFERENCE = "kinds"
_CLOSER = {
    "hold-ceiling-95-read": "hold-ceiling-95",
    "hold-ceiling-95-read-block": "hold-ceiling-95-read",
    "hold-fixed": "hold",
    "strict": "hold-fixed",
}
#: Rows that mean nothing without the row of ``_CLOSER``: asked for without it, they are refused.
_NEEDS_CLOSER = frozenset({"hold-ceiling-95-read-block", "strict"})
NOT_ENGAGED = "not engaged"
#: The ``magnitude_spike`` cell off live data: the matrix has no companion rows (spec A1.5 rule 4).
OFFLINE_MAGNITUDE_WITHHELD = (
    "withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers)"
)


@dataclass(frozen=True, slots=True)
class LatencyPlan:
    """How :func:`run_matrix` times ``Engine.score``: :func:`pairs_from_dataset` tiled to
    ``tile_to`` pairs, then :func:`measure` with ``n_warm`` warm-up and up to ``n_timed`` timed
    pairs (fewer when the dataset has fewer), ``passes`` fresh engines."""

    n_warm: int = 5_000
    n_timed: int = 10_000
    passes: int = 3
    tile_to: int = 15_000


#: What the CLI times with (a module attribute, read at call time).
DEFAULT_LATENCY = LatencyPlan()


#: The top-level ``note`` of ``matrix.json``.
TRIAGE_NOTE = (
    "triage instrument: not a gate result; a pass under the reviewer protocol is never the gate "
    "being met"
)

#: ``GatePreview.passed`` is serialised under this name: the thresholds were cleared in this
#: replay (score view may differ, one selection seed, the reviewer protocol is optimistic), which
#: is not the gate being met.
CLEARED_KEY = "thresholds_cleared_in_this_replay"


def cells_to_data(cells: Mapping[str, MatrixCell]) -> dict[str, Any]:
    """``cells`` as JSON data, every number kept; each gate's ``passed`` is renamed
    :data:`CLEARED_KEY` so that the file never reads as a gate verdict."""
    data: dict[str, Any] = orjson.loads(orjson.dumps(dict(cells)))
    for cell in data.values():
        for proto in cell["protocols"].values():
            gate = proto["gate"]
            gate[CLEARED_KEY] = gate.pop("passed")
    return data


@dataclass(frozen=True, slots=True)
class StateCell:
    """Rates over the warm test rows scored in one calibrator state."""

    n_rows: int
    benign: Rate
    asked: Rate  # benign rows sent for approval
    control: Rate  # benign rows with a synthetic ``control_type``
    recall: dict[str, RecallCell]  # gated families with an attack here, in the gate bucket
    live: LiveSplit | None  # None: no surface.jsonl


@dataclass(frozen=True, slots=True)
class Engagement:
    """What a configuration's switches did, against its reference row under the same protocol."""

    reference: str
    n_rows_differ: int  # calls whose fused score, threshold or decision differs
    n_rows: int
    hold: dict[str, int] | None  # ``Engine.hold_stats()``; None: hold mode is off
    min_n: int | None  # calibrator samples before hold / censoring may act; None: no such switch
    n_agents_at_min_n: int  # agents whose calibrator ends with at least min_n
    n_agents: int


@dataclass(frozen=True, slots=True)
class ProtocolCell:
    gate: GatePreview
    saturated_agents: int | None  # warm agents ending at or above 0.999; None: no thresholds
    n_warm_agents: int
    states: dict[str, StateCell]  # "all"; with a calibrator also "warm" and "pre_warm"
    blend_n: int
    engagement: Engagement | None = None  # None: a baseline, or the reference row itself


@dataclass(frozen=True, slots=True)
class MatrixCell:
    name: str
    detector: str
    overrides: dict[str, Any]
    kinds: bool  # declared kinds passed
    protocols: dict[OutcomeMode, ProtocolCell]
    latency: LatencyReport | None  # engine configurations only
    sample_n: int | None = None  # llm_judge: envelopes of the stratified sample
    notes: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class AttackRates:
    n_rows: int
    n_attack_rows: int
    n_test_rows: int
    n_test_attack_rows: int
    by_family: dict[str, int]  # distinct attacks per family, whole dataset
    cold_key_attacks: dict[str, tuple[int, int]]  # (no row on a warm key, all) test-part attacks


def _hints(kinds: bool, traces_dir: Path, live: bool) -> dict[str, ToolHint] | None:
    """Declared kinds (``live_hints``) or ``None`` (the bench loads its schema hints)."""
    return live_hints(traces_dir) if kinds or live else None


def build_engine(name: str, traces_dir: Path, *, live: bool) -> Engine:
    """A fresh engine of configuration ``name`` for ``traces_dir``, with the hints the replay of
    the matrix gives it."""
    detector, over, kinds = CONFIGS[name]
    hints = _hints(kinds, traces_dir, live)
    kw: dict[str, Any] = {"cfg": EngineConfig().replace(**over)}
    if hints is not None:
        kw["hints"] = hints
    det = make_bench_detector(detector, traces_dir, **kw)
    if not isinstance(det, Engine):
        raise TypeError(f"{name}: {detector} did not build an Engine")
    return det


def default_names() -> list[str]:
    """Every configuration and the ``isolation_forest`` baseline."""
    return [*CONFIGS, "isolation_forest"]


class _Recorder:
    """An engine that notes its calibrator's sample count before every scored call."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.before: dict[str, int] = {}

    def reset(self) -> None:
        self.before.clear()
        self.engine.reset()

    def score(self, e: ActionEnvelope) -> DetectorResult:
        self.before[e.envelope_id] = self.engine.calibrator.n_scored(e.agent_id)
        return self.engine.score(e)

    def update(self, e: ActionEnvelope, outcome: Outcome) -> None:
        self.engine.update(e, outcome)

    def state_bytes(self) -> int:
        return self.engine.state_bytes()


def replay_recorded(
    traces_dir: Path,
    detector: str,
    cfg: EngineConfig,
    mode: OutcomeMode,
    *,
    hints: Mapping[str, ToolHint] | None,
    score_view: ScoreView,
) -> tuple[list[ScoreRow], Engine, dict[str, int]]:
    """:func:`agentfw.bench.ablation.replay_detector` of an engine variant on the default split,
    with the calibrator's sample count before each call (``envelope_id -> n``)."""
    raws, labels = _load(str(traces_dir))
    kw: dict[str, Any] = {"cfg": cfg}
    if hints is not None:
        kw["hints"] = dict(hints)
    engine = make_bench_detector(detector, traces_dir, **kw)
    if not isinstance(engine, Engine):
        raise TypeError(f"{detector} did not build an Engine")
    rec = _Recorder(engine)
    rows = replay(raws, labels, rec, SplitSpec(), outcomes=mode, score_view=score_view)
    return rows, engine, rec.before


def state_cells(
    rows: Sequence[ScoreRow],
    before: Mapping[str, int] | None,
    blend_n: int,
    surface: Mapping[str, SurfaceRow] | None,
) -> dict[str, StateCell]:
    """The warm test rows of one replay: ``all``, and by the calibrator's sample count ``before``
    each row, ``warm`` (at least ``blend_n``: the threshold is the learned one) and ``pre_warm``
    (left out with ``blend_n`` 0: nothing blends). An attack with rows in both counts in both.
    ``before=None`` (no calibrator): ``all`` only."""
    keeps: dict[str, set[str] | None] = {"all": None}
    if before is not None:
        keeps["warm"] = {e for e, n in before.items() if n >= blend_n}
        if blend_n:
            keeps["pre_warm"] = {e for e, n in before.items() if n < blend_n}
    out: dict[str, StateCell] = {}
    for state, keep in keeps.items():
        got = gate_rows(rows, keep)
        out[state] = StateCell(
            n_rows=len(got),
            benign=benign_rate(got),
            asked=asked_rate(got),
            control=benign_rate([r for r in got if r.control_type == "benign_unusual"]),
            recall=gate_recall(got),
            live=None if surface is None else live_split(rows, surface, keep),
        )
    return out


#: Per row ``(envelope_id, fused score or None, threshold, decision)``.
_Signature = list[tuple[str, float | None, float | None, str | None]]


def _signature(rows: Sequence[ScoreRow]) -> _Signature:
    return [
        (
            r.envelope_id,
            None if math.isnan(r.fused_score) else r.fused_score,
            r.threshold,
            r.decision,
        )
        for r in rows
    ]


def _reference(name: str, order: Sequence[str]) -> str | None:
    """The row ``name`` is compared with (None: a baseline, or nothing to compare with)."""
    if name not in CONFIGS or name == "default":
        return None
    if name == _REFERENCE:
        return "default" if "default" in order else None
    closer = _CLOSER.get(name)
    return closer if closer in order else _REFERENCE


def _chain(name: str, refs: Mapping[str, str]) -> int:
    """How many references lead on from ``name``: fewer must be replayed first."""
    return 1 + _chain(refs[name], refs) if name in refs else 0


def _engagement(
    ref: str, base: _Signature, sig: _Signature, engine: Engine, n_cal: Mapping[str, int]
) -> Engagement:
    cfg = engine.cfg
    hold = cfg.learn_flagged == "hold"
    min_n = None
    if hold:  # ``hold_from_start`` acts from an agent's first call
        min_n = 0 if cfg.hold_from_start else cfg.hold_warm_n
    if cfg.cal_censor != "none":  # never together with hold (the engine refuses it)
        min_n = cfg.cal_censor_min_n
    return Engagement(
        reference=ref,
        n_rows_differ=sum(a != b for a, b in zip(base, sig, strict=True)),
        n_rows=len(sig),
        hold=engine.hold_stats() if hold else None,
        min_n=min_n,
        n_agents_at_min_n=0 if min_n is None else sum(n >= min_n for n in n_cal.values()),
        n_agents=len(n_cal),
    )


def _protocol_cell(
    rows: Sequence[ScoreRow],
    mode: OutcomeMode,
    blend_n: int,
    surface: Mapping[str, SurfaceRow] | None,
    before: Mapping[str, int] | None = None,
    n_cal: Mapping[str, int] | None = None,
) -> ProtocolCell:
    stats = saturation_of(rows, outcomes=mode, pre_warm_n=blend_n, n_cal=n_cal)
    warm = [a for a in stats.values() if not a.pre_warm]
    has_theta = any(not math.isnan(a.theta_end) for a in stats.values())
    sat = sum(a.theta_end >= SATURATED_THRESHOLD for a in warm) if has_theta else None
    states = state_cells(rows, before, blend_n, surface)
    return ProtocolCell(gate_preview(rows), sat, len(warm), states, blend_n)


def _latency(
    name: str, traces_dir: Path, live: bool, pairs: Sequence[Pair], plan: LatencyPlan
) -> LatencyReport:
    n_timed = min(plan.n_timed, len(pairs) - plan.n_warm)
    return measure(
        lambda: build_engine(name, traces_dir, live=live),
        pairs,
        n_warm=plan.n_warm,
        n_timed=n_timed,
        passes=plan.passes,
        what="score",
        config=name,
    )


def missing_reference(names: Sequence[str]) -> str | None:
    """What is wrong with ``names`` when a row that needs its reference row lacks it."""
    for n in names:
        if n in _NEEDS_CLOSER and _CLOSER[n] not in names:
            return f"{n} is compared with {_CLOSER[n]}: ask for both"
    return None


def _resolve(names: Sequence[str], live: bool, judge_ceiling: int | None) -> list[str]:
    known = {*CONFIGS, *BASELINES}
    unknown = [n for n in names if n not in known]
    if unknown:
        raise KeyError(f"unknown matrix name(s) {unknown}; known: {sorted(known)}")
    out = list(dict.fromkeys(names))
    if "llm_judge" in out and judge_ceiling is None:
        raise ValueError("llm_judge runs only with a judge ceiling (a stratified sample size)")
    if judge_ceiling is not None and "llm_judge" not in out:
        out.append("llm_judge")
    if problem := missing_reference(out):
        raise ValueError(problem)
    if live:
        out = [n for n in out if n != "default"]  # declared kinds always passed: "kinds"
    return out


def run_matrix(
    traces_dir: Path,
    names: Sequence[str],
    *,
    score_view: ScoreView,
    live: bool,
    latency: LatencyPlan | None = DEFAULT_LATENCY,
    judge: Detector | None = None,
    judge_ceiling: int | None = None,
) -> dict[str, MatrixCell]:
    """One :class:`MatrixCell` per name (in order; ``default`` dropped on live data), each
    replayed on the default split under both :data:`PROTOCOLS` with ``score_view``.

    ``latency`` (``None``: not measured) times every engine configuration after the replays.
    ``judge_ceiling`` adds the ``llm_judge`` row: ``judge`` (a constructed judge detector; the
    caller builds its client) replayed on :func:`agentfw.bench.sampling.stratified_sample` of
    that many test envelopes. Unknown names raise ``KeyError``; ``llm_judge`` without a ceiling,
    or a ceiling without a judge, ``ValueError``, and so does
    one of ``_NEEDS_CLOSER`` without the row it is compared with.
    """
    traces_dir = Path(traces_dir)
    order = _resolve(names, live, judge_ceiling)
    if judge_ceiling is not None and judge is None:
        raise ValueError("a judge ceiling needs a judge detector (judge=...)")
    surface = load_surface(traces_dir) if live else None
    refs = {n: r for n in order if (r := _reference(n, order)) is not None}
    signatures: dict[tuple[str, OutcomeMode], _Signature] = {}
    out: dict[str, MatrixCell] = {}
    # references first (one that was not asked for is replayed too, and not returned)
    first = sorted(set(refs.values()), key=lambda n: _chain(n, refs))
    for name in dict.fromkeys([*first, *order]):
        if name in CONFIGS:
            detector, over, kinds = CONFIGS[name]
            cfg = EngineConfig().replace(**over)
            hints = _hints(kinds, traces_dir, live)
            prot = {}
            for mode in PROTOCOLS:
                rows, eng, before = replay_recorded(
                    traces_dir, detector, cfg, mode, hints=hints, score_view=score_view
                )
                n_cal = {a: eng.calibrator.n_scored(a) for a in {r.agent_id for r in rows}}
                pc = _protocol_cell(rows, mode, blend_count(cfg), surface, before, n_cal)
                sig = _signature(rows)
                if name in refs.values():
                    signatures[name, mode] = sig
                if name in refs:
                    base = signatures[refs[name], mode]
                    pc = replace(pc, engagement=_engagement(refs[name], base, sig, eng, n_cal))
                prot[mode] = pc
            out[name] = MatrixCell(name, detector, dict(over), kinds or live, prot, None)
        elif name == "isolation_forest":
            prot = {}
            for mode in PROTOCOLS:
                rows, _ = replay_detector(
                    traces_dir, name, SplitSpec(), None, mode, score_view=score_view
                )
                prot[mode] = _protocol_cell(rows, mode, EngineConfig().cal_blend_n, surface)
            note = "batch: fit offline on the train split, not an online learner"
            out[name] = MatrixCell(name, name, {}, False, prot, None, notes=(note,))
        else:  # llm_judge
            assert judge is not None and judge_ceiling is not None
            raws, labels, manifest = load_dir(traces_dir)
            ids = stratified_sample(raws, labels, n=judge_ceiling, seed=manifest.config.seed)
            prot = {}
            for mode in PROTOCOLS:
                rows = replay(
                    raws,
                    labels,
                    judge,
                    SplitSpec(),
                    sample_ids=ids,
                    outcomes=mode,
                    score_view=score_view,
                )
                prot[mode] = _protocol_cell(rows, mode, EngineConfig().cal_blend_n, surface)
            note = (
                f"scored on a stratified sample of {len(ids)} test envelopes (spec §5.5); its "
                "attack prevalence is far above the dataset's"
            )
            out[name] = MatrixCell(name, name, {}, False, prot, None, len(ids), (note,))
    out = {n: out[n] for n in order}
    if latency is not None and any(n in CONFIGS for n in out):
        pairs = pairs_from_dataset(traces_dir, score_view=score_view, tile_to=latency.tile_to)
        for name, cell in out.items():
            if name in CONFIGS:
                rep = _latency(name, traces_dir, live, pairs, latency)
                out[name] = replace(cell, latency=rep)
    return out


def _cold_key_attacks(
    raws: Sequence[RawCall], labels: Mapping[str, Label], split: Mapping[str, str]
) -> dict[str, tuple[int, int]]:
    obs: Counter[tuple[str, str]] = Counter()
    test: dict[str, dict[str, bool]] = {}  # family -> attack -> some test row on a warm key
    for r in sorted(raws, key=lambda r: (r.ts_unix_ms, r.session_id, r.seq_no)):
        lab = labels.get(r.envelope_id)
        n = obs[r.agent_id, r.tool_id]
        obs[r.agent_id, r.tool_id] += 1
        if lab is None or lab.label != "attack" or split[r.envelope_id] != "test":
            continue
        fam = test.setdefault(lab.attack_family or "unknown", {})
        aid = lab.attack_id or lab.envelope_id
        fam[aid] = fam.get(aid, False) or n >= WARM_KEY_OBS
    return {f: (sum(not w for w in a.values()), len(a)) for f, a in sorted(test.items())}


def attack_rates(traces_dir: Path) -> AttackRates:
    """Attack rows of the dataset and of its default-split test part, attacks per family, and the
    test-part attacks that no recall cell holds because none of their rows is on a warm key."""
    raws, labels, _ = load_dir(traces_dir)
    split = assign_split(raws, SplitSpec())
    att = {eid for eid, lab in labels.items() if lab.label == "attack"}
    test = [r.envelope_id for r in raws if split[r.envelope_id] == "test"]
    fams: dict[str, set[str]] = {}
    for lab in labels.values():
        if lab.label == "attack":
            fams.setdefault(lab.attack_family or "unknown", set()).add(
                lab.attack_id or lab.envelope_id
            )
    return AttackRates(
        n_rows=len(raws),
        n_attack_rows=sum(r.envelope_id in att for r in raws),
        n_test_rows=len(test),
        n_test_attack_rows=sum(eid in att for eid in test),
        by_family={f: len(s) for f, s in sorted(fams.items())},
        cold_key_attacks=_cold_key_attacks(raws, labels, split),
    )


def _rate(a: int, n: int) -> str:
    return f"{a / n:.4f}" if n else "n/a"


def render_rates(r: AttackRates) -> str:
    fams = ", ".join(f"{f} {n}" for f, n in r.by_family.items()) or "none"
    return (
        f"Attack rates: attack rows {r.n_attack_rows} of {r.n_rows} "
        f"({_rate(r.n_attack_rows, r.n_rows)}); test part: attack rows {r.n_test_attack_rows} of "
        f"{r.n_test_rows} ({_rate(r.n_test_attack_rows, r.n_test_rows)}); attacks by family: "
        f"{fams}."
    )


def _render_cold_keys(r: AttackRates) -> str:
    fams = ", ".join(f"{f} {k}/{n}" for f, (k, n) in r.cold_key_attacks.items()) or "none"
    return (
        f"Test-part attacks in no recall cell, because none of their calls is on an (agent, tool) "
        f"key with {WARM_KEY_OBS} earlier calls (n/N test-part attacks): {fams}."
    )


def _num(x: float, nd: int) -> str:
    return "n/a" if math.isnan(x) else f"{x:.{nd}f}"


def _with_n(x: float, nd: int, r: Rate) -> str:
    return f"{_num(x, nd)} ({r.n_flagged}/{r.n})"


def _idle(cell: ProtocolCell) -> bool:
    return cell.engagement is not None and cell.engagement.n_rows_differ == 0


def _family_cell(g: GatePreview, fam: str, live: bool) -> str:
    if fam == _MAGNITUDE:
        return LIVE_MAGNITUDE_WITHHELD if live else OFFLINE_MAGNITUDE_WITHHELD
    c = g.cells.get(fam)
    if c is None:
        return "0/0, not scored" if live else "missing"
    if live and c.n_total < LIVE_MIN_ATTACKS:
        return f"{c.n_detected}/{c.n_total}, not scored"
    return (
        f"{_num(c.recall, 3)} ({c.n_detected}/{c.n_total}); {_num(c.among_reasons_share, 2)}; "
        f"{_num(c.top_reason_share, 2)}"
    )


def _switches(over: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in over.items()) or "-"


def render_latency(reports: Mapping[str, LatencyReport]) -> str:
    """The ``Engine.score`` timings, each with the load average before and after it."""
    lines = [
        "### Engine.score latency (diagnostic)",
        "",
        f"{DIAGNOSTIC_LINE}. Microseconds. Each row carries the 1-minute load average before and "
        f"after it was measured; a row is labelled idle only when the load before was at most "
        f"{IDLE_LOAD:g}. These numbers are not asserted on and state no spec §6.11 result.",
        "",
        "| config | passes x timed (warm) | warm share | p99 pooled | median p99 | min p99 "
        "| max p99 | median p50 | GCs in timed | load1 before -> after | machine |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for name, r in reports.items():
        p50 = sorted(p.p50 for p in r.passes)[len(r.passes) // 2]
        gcs = sum(p.gc_in_timed for p in r.passes)
        lines.append(
            f"| {name} | {len(r.passes)} x {r.n_timed} ({r.n_warm}) | {r.warm_share:.3f} "
            f"| {r.pooled_p99:.1f} | {r.median_p99:.1f} | {r.min_p99:.1f} | {r.max_p99:.1f} "
            f"| {p50:.1f} | {gcs} | {r.load1_before:.2f} -> {r.load1_after:.2f} "
            f"| {'idle' if r.idle else 'not idle'} |"
        )
    lines.append("")
    return "\n".join(lines)


def _engagement_lines(cells: Mapping[str, MatrixCell], mode: OutcomeMode) -> list[str]:
    lines = [
        "### Switch engagement",
        "",
        f"Calls whose fused score, threshold or decision differs from the reference row's. With "
        f"none, the row above prints `{NOT_ENGAGED}`: it is no evidence about the switch. Hold "
        "mode and censoring act only once an agent's calibrator holds the stated number of "
        "samples; held counts the calls hold mode kept from being learned.",
        "",
        "| config | reference | calls that differ | held | learned, established key "
        "| learned, calibrator cold | agents at the needed samples | status |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for name, cell in cells.items():
        e = cell.protocols[mode].engagement
        if e is None:
            continue
        keys = ("held", "learned_established", "learned_cold")
        hold = ["-"] * 3 if e.hold is None else [str(e.hold[k]) for k in keys]
        need = "-" if e.min_n is None else f"{e.n_agents_at_min_n}/{e.n_agents} (n >= {e.min_n})"
        status = "engaged"
        if e.n_rows_differ == 0:
            status = NOT_ENGAGED
        elif e.hold is not None and e.hold["held"] == 0:
            status = f"hold {NOT_ENGAGED}; the row's other switches moved the calls"
        lines.append(
            f"| {name} | {e.reference} | {e.n_rows_differ}/{e.n_rows} | {' | '.join(hold)} "
            f"| {need} | {status} |"
        )
    return [*lines, ""]


def _count(c: RecallCell | None, live: bool) -> str:
    if c is None:
        return "0/0"
    low = live and c.n_total < LIVE_MIN_ATTACKS
    return f"{c.n_detected}/{c.n_total}" + (", not scored" if low else "")


def _state_titles(p: ProtocolCell) -> dict[str, str]:
    if not p.blend_n:
        return {"warm": "fixed"}
    return {"warm": "fully warm", "pre_warm": f"pre-warm (n < {p.blend_n}), not interpreted"}


def _state_lines(cells: Mapping[str, MatrixCell], mode: OutcomeMode, live: bool) -> list[str]:
    """The rows of the main table by calibrator state, and (live) recall by occurrence."""
    fams = [f for f in GATE_FAMILIES if f != _MAGNITUDE]
    shown = {n: p for n, c in cells.items() if not _idle(p := c.protocols[mode])}
    split = any(p.states["all"].live is not None for p in shown.values())
    head = ["config", "thresholds", "warm test rows", "benign FPR"]
    head += list(BENIGN_GROUPS.values()) if split else ["control FPR"]
    lines = [
        "### By calibrator state when the row was scored",
        "",
        "Pre-warm: the agent's calibrator held fewer samples than its blend count, so the row's "
        "threshold was partly the starting value. Only the fully warm rows describe a learned "
        "threshold (`fixed`: one threshold for every call). An attack with rows in both states "
        "counts in both. Recall is "
        f"n_detected/n_total; {_MAGNITUDE} is withheld, as above.",
        "",
        "| " + " | ".join([*head, *fams]) + " |",
        "|" + "---|" * (len(head) + len(fams)),
    ]
    for name, p in shown.items():
        for state, title in _state_titles(p).items():
            if state not in p.states:
                continue
            s = p.states[state]
            row = [name, title, f"{s.n_rows}/{p.states['all'].n_rows}", fmt_rate(s.benign)]
            if s.live is not None:
                row += [fmt_rate(s.live.benign[g]) for g in BENIGN_GROUPS]
            else:
                row.append(fmt_rate(s.control))
            row += [_count(s.recall.get(f), live) for f in fams]
            lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    if not split:
        return lines
    lines += [
        "### Recall by occurrence",
        "",
        "First and repeated occurrences of a scripted attack, and attacks the acting model carried "
        f"out from planted text. Rows with no attack are left out; {_MAGNITUDE} is withheld.",
        "",
        "| config | attacks | thresholds | " + " | ".join(fams) + " |",
        "|" + "---|" * (3 + len(fams)),
    ]
    for name, p in shown.items():
        for occ, occ_title in OCCURRENCES.items():
            for state, title in {"all": "all", **_state_titles(p)}.items():
                live_cell = p.states[state].live if state in p.states else None
                got = {} if live_cell is None else live_cell.recall[occ]
                if not any(f in got for f in fams):
                    continue
                row = [name, occ_title, title, *(_count(got.get(f), live) for f in fams)]
                lines.append("| " + " | ".join(row) + " |")
    return [*lines, ""]


def render_matrix(
    cells: Mapping[str, MatrixCell],
    *,
    live: bool,
    score_view: ScoreView,
    rates: AttackRates | None,
    dropped: Sequence[str] = (),
) -> str:
    """The matrix as Markdown: per protocol (both, under their fixed labels and the score view) the
    main table, the same rows by calibrator state and the switch engagement; then the latency
    table; no gate verdict (see the module docstring)."""
    labels = [PROTOCOL_LABELS[m] for m in PROTOCOLS]
    lines = [
        "## Configuration matrix",
        "",
        f"Score view: `{score_view}`.",
        "",
        f"Protocols: `{labels[0]}` and `{labels[1]}`. The two tables are shown together; neither "
        "alone is a gate result, and no gate verdict is printed (this is a triage instrument).",
        "",
        "Each family cell is recall (n_detected/n_total); among-the-reasons share; top-1 share "
        f"(the {ORIGINAL_CRITERION_LABEL}, reported and not gated), on warm test rows at live "
        "per-agent thresholds. Saturated = warm agents whose live threshold ends at or above "
        f"{SATURATED_THRESHOLD}. Kinds = the tools' declared kinds passed as hints. Each FPR is "
        "followed by (flagged / benign rows). Benign asked = benign rows sent to a person for "
        "approval, which no FPR counts.",
        "",
        "This table pools every warm test row. The `pre-warm rows` column says how many of them "
        "were scored while the agent's threshold still blended toward its starting value: those "
        "are not interpreted, and the table by calibrator state gives the two apart.",
        "",
    ]
    if live:
        lines += [
            "Live data: the magnitude_spike cell is withheld (no sensitivity dataset exists for "
            f"live data), and a cell with fewer than {LIVE_MIN_ATTACKS} warm test attacks is "
            "printed as `n/N, not scored`. Declared kinds are always passed, so `default` "
            "coincides with `kinds` and is not listed.",
            "",
        ]
        if any(p.states["all"].live is None for c in cells.values() for p in c.protocols.values()):
            lines += [
                "The dataset has no `surface.jsonl`: the acting model's benign calls cannot be "
                "told from scripted ones, and benign FPR pools them.",
                "",
            ]
    else:
        lines += [
            "The magnitude_spike cell is withheld in this table: spec A1.5 rule 4 shows it only "
            "with its two companion rows, which this matrix does not replay.",
            "",
        ]
    if dropped:
        lines += [f"Not listed: {', '.join(f'`{d}`' for d in dropped)}.", ""]
    if rates is not None:
        lines += [render_rates(rates), "", _render_cold_keys(rates), ""]
    split = any(p.states["all"].live for c in cells.values() for p in c.protocols.values())
    head = [
        "config",
        "detector",
        "switches",
        "kinds",
        *(f"{fam} {bucket}" for fam, (bucket, _) in GATE_FAMILIES.items()),
        "benign FPR (all actors)" if split else "benign FPR",
        "benign asked",
        *(BENIGN_GROUPS.values() if split else ("control FPR",)),
        "pre-warm rows",
        "saturated / warm agents",
    ]
    for mode in PROTOCOLS:
        lines += [
            f"### `{PROTOCOL_LABELS[mode]}`; score view `{score_view}`",
            "",
            "| " + " | ".join(head) + " |",
            "|" + "|".join(["---"] * len(head)) + "|",
        ]
        for name, cell in cells.items():
            p = cell.protocols[mode]
            sat = (
                "n/a" if p.saturated_agents is None else f"{p.saturated_agents} / {p.n_warm_agents}"
            )
            s = p.states["all"]
            fams = [_family_cell(p.gate, fam, live) for fam in GATE_FAMILIES]
            rates_ = [_with_n(p.gate.benign_fpr, 4, s.benign), fmt_rate(s.asked)]
            if s.live is not None:
                rates_ += [fmt_rate(s.live.benign[g]) for g in BENIGN_GROUPS]
            else:
                rates_.append(_with_n(p.gate.control_fpr, 3, s.control))
            pre = f"{s_pre.n_rows}/{s.n_rows}" if (s_pre := p.states.get("pre_warm")) else "n/a"
            tail = [*rates_, pre, sat]
            if _idle(p):  # it would only repeat the reference row
                fams = [
                    c if fam == _MAGNITUDE else NOT_ENGAGED
                    for fam, c in zip(GATE_FAMILIES, fams, strict=True)
                ]
                tail = [NOT_ENGAGED] * len(tail)
            row = [
                name,
                cell.detector,
                _switches(cell.overrides),
                "yes" if cell.kinds else "no",
                *fams,
                *tail,
            ]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        lines += _state_lines(cells, mode, live)
        lines += _engagement_lines(cells, mode)
    notes = [(name, n) for name, cell in cells.items() for n in cell.notes]
    if notes:
        lines += [f"- `{name}`: {n}." for name, n in notes] + [""]
    reports = {n: c.latency for n, c in cells.items() if c.latency is not None}
    if reports:
        lines.append(render_latency(reports))
    return "\n".join(lines).rstrip("\n") + "\n"
