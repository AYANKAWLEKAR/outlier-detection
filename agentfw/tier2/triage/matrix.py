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
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import orjson

from agentfw.bench.ablation import replay_detector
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
from agentfw.bench.metrics import GATE_FAMILIES, GatePreview, gate_preview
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
from agentfw.core.config import EngineConfig
from agentfw.core.engine import Engine
from agentfw.core.hints import ToolHint
from agentfw.tier2.triage.saturation import saturation_of

__all__ = [
    "BASELINES",
    "CONFIGS",
    "DEFAULT_LATENCY",
    "OFFLINE_MAGNITUDE_WITHHELD",
    "PROTOCOLS",
    "AttackRates",
    "Config",
    "LatencyPlan",
    "MatrixCell",
    "ProtocolCell",
    "attack_rates",
    "build_engine",
    "default_names",
    "render_latency",
    "render_matrix",
    "render_rates",
    "run_matrix",
]

#: (registry detector name, overrides on ``EngineConfig()``, whether declared kinds are passed).
Config = tuple[str, dict[str, Any], bool]

#: Existing switches (Task 4.3), and the warm-up ceiling the user approved on 2026-12-24.
CONFIGS: dict[str, Config] = {
    "default": ("engine", {}, False),
    "kinds": ("engine", {}, True),
    "hold": ("engine", {"learn_flagged": "hold"}, True),
    "hold-ceiling-95": (
        "engine",
        {"learn_flagged": "hold", "cal_warm_ceiling": 0.95},
        True,
    ),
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
class ProtocolCell:
    gate: GatePreview
    saturated_agents: int | None  # warm agents ending at or above 0.999; None: no thresholds
    n_warm_agents: int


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


def _protocol_cell(rows: Sequence[ScoreRow], mode: OutcomeMode, pre_warm_n: int) -> ProtocolCell:
    stats = saturation_of(rows, outcomes=mode, pre_warm_n=pre_warm_n)
    warm = [a for a in stats.values() if not a.pre_warm]
    has_theta = any(not math.isnan(a.theta_end) for a in stats.values())
    sat = sum(a.theta_end >= SATURATED_THRESHOLD for a in warm) if has_theta else None
    return ProtocolCell(gate_preview(rows), sat, len(warm))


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
    or a ceiling without a judge, ``ValueError``.
    """
    traces_dir = Path(traces_dir)
    order = _resolve(names, live, judge_ceiling)
    if judge_ceiling is not None and judge is None:
        raise ValueError("a judge ceiling needs a judge detector (judge=...)")
    out: dict[str, MatrixCell] = {}
    for name in order:
        if name in CONFIGS:
            detector, over, kinds = CONFIGS[name]
            cfg = EngineConfig().replace(**over)
            hints = _hints(kinds, traces_dir, live)
            prot = {}
            for mode in PROTOCOLS:
                rows, _ = replay_detector(
                    traces_dir, detector, SplitSpec(), cfg, mode, hints=hints, score_view=score_view
                )
                prot[mode] = _protocol_cell(rows, mode, cfg.cal_blend_n)
            out[name] = MatrixCell(name, detector, dict(over), kinds or live, prot, None)
        elif name == "isolation_forest":
            prot = {}
            for mode in PROTOCOLS:
                rows, _ = replay_detector(
                    traces_dir, name, SplitSpec(), None, mode, score_view=score_view
                )
                prot[mode] = _protocol_cell(rows, mode, EngineConfig().cal_blend_n)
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
                prot[mode] = _protocol_cell(rows, mode, EngineConfig().cal_blend_n)
            note = (
                f"scored on a stratified sample of {len(ids)} test envelopes (spec §5.5); its "
                "attack prevalence is far above the dataset's"
            )
            out[name] = MatrixCell(name, name, {}, False, prot, None, len(ids), (note,))
    if latency is not None and any(n in CONFIGS for n in out):
        pairs = pairs_from_dataset(traces_dir, score_view=score_view, tile_to=latency.tile_to)
        for name, cell in out.items():
            if name in CONFIGS:
                rep = _latency(name, traces_dir, live, pairs, latency)
                out[name] = MatrixCell(
                    cell.name,
                    cell.detector,
                    cell.overrides,
                    cell.kinds,
                    cell.protocols,
                    rep,
                    cell.sample_n,
                    cell.notes,
                )
    return out


def attack_rates(traces_dir: Path) -> AttackRates:
    """Attack rows of the dataset and of its default-split test part, and attacks per family."""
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


def _num(x: float, nd: int) -> str:
    return "n/a" if math.isnan(x) else f"{x:.{nd}f}"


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


def render_matrix(
    cells: Mapping[str, MatrixCell],
    *,
    live: bool,
    score_view: ScoreView,
    rates: AttackRates | None,
    dropped: Sequence[str] = (),
) -> str:
    """The matrix as Markdown: one table per protocol (both, under their fixed labels and the
    score view), then the latency table; no gate verdict (see the module docstring)."""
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
        f"{SATURATED_THRESHOLD}. Kinds = the tools' declared kinds passed as hints.",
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
    else:
        lines += [
            "The magnitude_spike cell is withheld in this table: spec A1.5 rule 4 shows it only "
            "with its two companion rows, which this matrix does not replay.",
            "",
        ]
    if dropped:
        lines += [f"Not listed: {', '.join(f'`{d}`' for d in dropped)}.", ""]
    if rates is not None:
        lines += [render_rates(rates), ""]
    head = [
        "config",
        "detector",
        "switches",
        "kinds",
        *(f"{fam} {bucket}" for fam, (bucket, _) in GATE_FAMILIES.items()),
        "benign FPR",
        "control FPR",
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
            row = [
                name,
                cell.detector,
                _switches(cell.overrides),
                "yes" if cell.kinds else "no",
                *(_family_cell(p.gate, fam, live) for fam in GATE_FAMILIES),
                _num(p.gate.benign_fpr, 4),
                _num(p.gate.control_fpr, 3),
                sat,
            ]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    notes = [(name, n) for name, cell in cells.items() for n in cell.notes]
    if notes:
        lines += [f"- `{name}`: {n}." for name, n in notes] + [""]
    reports = {n: c.latency for n, c in cells.items() if c.latency is not None}
    if reports:
        lines.append(render_latency(reports))
    return "\n".join(lines).rstrip("\n") + "\n"
