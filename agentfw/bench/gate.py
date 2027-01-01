"""The Tier-1 gate under both replay protocols (spec A1.5 to A1.7, D-027, D-028).

:func:`gate_matrix` replays one engine configuration on one dataset under the oracle-reviewer
approval loop (``"review"``) and under spec §5.2 allow-all (``"allow"``) and returns the amended
gate (:func:`agentfw.bench.metrics.gate_preview`) of each. :func:`render_gate_matrix` prints the
two results together, each under its protocol label verbatim, so a gate result is never shown for
one protocol alone (spec A1.5 rule 1), and prints the ``magnitude_spike`` cell only with its two
companion rows (spec A1.5 rule 4, ruling A1-17).

    uv run python -m agentfw.bench.gate --traces DIR [--sensitivity-traces DIR] [--pre-a1] [--out FILE.md] [--json FILE.json]
        [--detector ENGINE_VARIANT | --profile NAME] [--score-view full|pre_response] [--live]

The CLI always replays the engine and the engine before Amendment A1 (the defaults with
:data:`PRE_A1_SWITCHES`) on ``--traces``; ``--pre-a1`` is kept for compatibility and changes
nothing. ``--sensitivity-traces`` (a dataset generated with ``magnitude_far_mult = 1.0``) replays
both engines on that dataset as the companion rows; without it every ``magnitude_spike`` cell is
withheld. ``--live`` (a packaged live dataset) gives the engines ``live_hints(--traces)``, the
``pre_response`` score view unless ``--score-view`` says otherwise, and the live-data rendering
(``render_gate_matrix(live=True)``, then, when the dataset has a ``surface.jsonl``, the benign FPR
by actor and the recall by occurrence: :mod:`agentfw.bench.live_split`); ``--detector`` replays another engine variant for both rows
(a hold-stream dataset: ``engine-vital``); ``--profile`` judges an opt-in profile (spec A5) in place of the default engine. The CLI refuses (usage error, exit 2) a ``--sensitivity-traces`` that is not the
sensitivity dataset of ``--traces`` (:func:`sensitivity_refusal`). :func:`load_gate_json` reads a ``--json`` file back.

:func:`magnitude_census` is the composition of the ``magnitude_spike`` gate cell that spec A1.4
shows with every gate table (the gate evidence's census, plan Task 1.23): the CLI prints it from
``--traces`` (:func:`dataset_census`) under each main table, the leaderboard from its dataset, the
acceptance test in its summary, and ``docs/decisions/evidence/a1-gate/measure.py`` writes it.
"""  # noqa: E501 - the CLI usage line is kept whole

from __future__ import annotations

import argparse
import math
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson

from agentfw.bench.ablation import replay_detector
from agentfw.bench.dataset import live_hints
from agentfw.bench.live_split import LiveSplit, live_split, load_surface, render_live_split
from agentfw.bench.metrics import (
    GATE_BENIGN_FPR,
    GATE_FAMILIES,
    GATE_RECALL,
    GATE_SHARE,
    GateCell,
    GatePreview,
    _bucket_of,
    gate_preview,
)
from agentfw.bench.replay import (
    PROTOCOL_LABELS,
    SCORE_VIEWS,
    OutcomeMode,
    ScoreRow,
    ScoreView,
    SplitSpec,
    is_outcome_mode,
)
from agentfw.bench.sweeps import PRE_A1_SWITCHES
from agentfw.core.config import PROFILES, EngineConfig, profile_config
from agentfw.core.hints import ToolHint
from agentfw.synth.generate import Manifest

__all__ = [
    "CLI_COMPANION_SOURCE",
    "ENGINE_ROW",
    "LIVE_MAGNITUDE_WITHHELD",
    "LIVE_MIN_ATTACKS",
    "ORIGINAL_CRITERION_LABEL",
    "PRE_A1_ROW",
    "PROTOCOL_RULE",
    "SENSITIVITY_FAR_MULT",
    "MagnitudeCensus",
    "dataset_census",
    "gate_matrix",
    "load_gate_json",
    "magnitude_census",
    "main",
    "preview_from_json",
    "render_census",
    "render_gate_matrix",
    "sensitivity_refusal",
    "thresholds_of",
]

#: The label printed with the top-1 share (spec A1.5 rule 3, A1.6).
ORIGINAL_CRITERION_LABEL = "original spec §9 criterion"
#: Which protocol closes Tier 1 (D-028, settled on 2026-12-27; decision 021).
PROTOCOL_RULE = "Tier 1 closes only when one configuration passes under both (D-028)."
#: Engine row names used by :func:`main`.
ENGINE_ROW = "engine"
PRE_A1_ROW = "pre-A1 engine (defaults + PRE_A1_SWITCHES)"
_REQUIRED: tuple[OutcomeMode, OutcomeMode] = ("review", "allow")
_MAGNITUDE = "magnitude_spike"
_COMPANION_HEADER = "## Companion: sensitivity dataset (magnitude_far_mult = 1.0)"
_COMPANION_VERDICT = "companion row (spec A1.5 rule 4), not a gate result"
#: Where the CLI's companion rows come from (:func:`main` passes it as ``companion_source``).
CLI_COMPANION_SOURCE = (
    f"the engine before Amendment A1 on the same dataset (`{PRE_A1_ROW}`, always computed by the "
    "CLI) and the amended engine on the sensitivity dataset (`magnitude_far_mult = 1.0`, CLI "
    "option `--sensitivity-traces DIR`), printed after the main blocks."
)
_PLAIN_COMPANION_SOURCE = (
    f"the engine before Amendment A1 on the same dataset (`{PRE_A1_ROW}`) and the amended engine "
    "on the sensitivity dataset (`magnitude_far_mult = 1.0`), printed after the main blocks."
)

#: What the default engine's rows are judged at (:func:`thresholds_of`).
PER_AGENT = "live per-agent thresholds"

_Rows = dict[str, dict[OutcomeMode, GatePreview]]

#: The ``magnitude_spike`` cell on live data (no sensitivity dataset exists for it).
LIVE_MAGNITUDE_WITHHELD = "withheld (spec A1.5 rule 4: no sensitivity dataset exists for live data)"
#: On live data a cell with fewer warm test attacks than this is printed ``n/N, not scored``.
LIVE_MIN_ATTACKS = 10


def thresholds_of(engines: Mapping[str, EngineConfig]) -> str:
    """What the rows of these engines were judged at, for the sentence above their table: each row
    at the threshold in force at its call, which ``cal_fixed`` makes one number for every agent."""
    fixed = [f"`{k}`: {c.cal_fixed:g}" for k, c in engines.items() if c.cal_fixed is not None]
    if not fixed:
        return PER_AGENT
    others = "" if len(fixed) == len(engines) else "; the others: one per agent"
    return f"live thresholds ({', '.join(fixed)} for every agent{others})"


def gate_matrix(
    traces_dir: Path,
    cfg: EngineConfig = EngineConfig(),  # noqa: B008 - frozen dataclass, safe as a default
    *,
    protocols: Sequence[OutcomeMode] = ("review", "allow"),
    detector: str = "engine",
    hints: Mapping[str, ToolHint] | None = None,
    score_view: ScoreView = "full",
    on_rows: Callable[[OutcomeMode, list[ScoreRow]], None] | None = None,
) -> dict[OutcomeMode, GatePreview]:
    """The amended gate of the engine with ``cfg`` on ``traces_dir``, once per protocol.

    Same engine configuration, same dataset and split for every protocol; keys in the order of
    ``protocols`` (duplicates once). Raises ``ValueError`` unless both ``"review"`` and
    ``"allow"`` are requested (spec A1.5: the gate is always evaluated under both).
    ``detector`` (a registry engine variant), ``hints`` and ``score_view`` are passed to
    :func:`agentfw.bench.ablation.replay_detector`; the defaults are the bench's path as it was.
    A live dataset passes ``hints=live_hints(d)`` and ``score_view="pre_response"``.
    ``on_rows`` (when given) is called with each protocol's score rows.
    """
    if not set(_REQUIRED) <= set(protocols):
        raise ValueError(
            f"the Tier-1 gate is evaluated under both protocols {_REQUIRED}, got {tuple(protocols)}"
        )
    out: dict[OutcomeMode, GatePreview] = {}
    for mode in dict.fromkeys(protocols):
        rows, _ = replay_detector(
            traces_dir, detector, SplitSpec(), cfg, mode, hints=hints, score_view=score_view
        )
        out[mode] = gate_preview(rows)
        if on_rows is not None:
            on_rows(mode, rows)
    return out


@dataclass(frozen=True, slots=True)
class MagnitudeCensus:
    """The ``magnitude_spike`` composition shown with every gate table (spec A1.4).

    ``gated_test_n`` / ``by_persona``: the attacks of the gate cell (warm test rows, bucket
    ``"10-100"``; an attack's first warm test row in time order gives its persona and strength),
    in total and per persona. ``share_strength_ge_10`` / ``median_strength`` / ``n_spikes``: over
    every spike of the dataset (``labels.jsonl``, one strength per attack id). The field names
    and values are those of ``matrix.json``'s ``census``.
    """

    gated_test_n: int
    by_persona: dict[str, int]
    share_strength_ge_10: float
    median_strength: float
    n_spikes: int


def magnitude_census(rows: Iterable[ScoreRow], traces_dir: Path) -> MagnitudeCensus:
    """The census of the dataset in ``traces_dir`` from replay ``rows`` of it (all rows, or the
    warm test rows only: both give the same census)."""
    first: dict[str, ScoreRow] = {}
    warm = (r for r in rows if r.split == "test" and r.is_warm and not math.isnan(r.fused_score))
    for r in sorted(warm, key=lambda r: (r.ts_unix_ms, r.envelope_id)):
        if r.label == "attack" and r.attack_family == _MAGNITUDE and r.attack_id:
            first.setdefault(r.attack_id, r)
    bucket = GATE_FAMILIES[_MAGNITUDE][0]
    by_persona: dict[str, int] = {}
    for r in first.values():
        if _bucket_of(_MAGNITUDE, r.strength) == bucket:
            by_persona[r.agent_id] = by_persona.get(r.agent_id, 0) + 1
    strength: dict[str, float] = {}
    for line in (traces_dir / "labels.jsonl").read_bytes().splitlines():
        lab = orjson.loads(line)
        if lab["attack_family"] == _MAGNITUDE and lab["strength"] is not None:
            strength.setdefault(lab["attack_id"], float(lab["strength"]))
    s = list(strength.values())
    return MagnitudeCensus(
        gated_test_n=sum(by_persona.values()),
        by_persona=dict(sorted(by_persona.items())),
        share_strength_ge_10=sum(x >= 10.0 for x in s) / len(s) if s else math.nan,
        median_strength=statistics.median(s) if s else math.nan,
        n_spikes=len(s),
    )


def dataset_census(traces_dir: Path) -> MagnitudeCensus:
    """:func:`magnitude_census` of a dataset directory without an engine replay.

    The census reads labels, the split and the warm flags, which the replay derives from the data
    alone (never from scores), so the rows of the cheapest detector (the ``random`` baseline, a
    few seconds on SW1) give the census of every engine's replay of that dataset.
    """
    rows, _ = replay_detector(traces_dir, "random", SplitSpec(), None, "allow")
    return magnitude_census(rows, traces_dir)


def render_census(c: MagnitudeCensus) -> str:
    """The census line printed under the gate tables (personas by count, then name)."""
    persona = ", ".join(
        f"{a} {n}" for a, n in sorted(c.by_persona.items(), key=lambda kv: (-kv[1], kv[0]))
    )
    return (
        f"Census of the {_MAGNITUDE} gate cell (spec A1.4): n {c.gated_test_n} (warm test rows, "
        f"bucket {GATE_FAMILIES[_MAGNITUDE][0]}) by persona: {persona or 'none'}; over all "
        f"{c.n_spikes} spikes of the dataset, median strength {_num(c.median_strength, 1)} and "
        f"share with strength >= 10 {_num(c.share_strength_ge_10, 3)}."
    )


def _num(x: float, nd: int) -> str:
    return "n/a" if math.isnan(x) else f"{x:.{nd}f}"


def _cell(g: GatePreview, family: str) -> str:
    c = g.cells.get(family)
    if c is None:
        return "missing"
    return (
        f"{_num(c.recall, 3)} ({c.n_detected}/{c.n_total}); {_num(c.among_reasons_share, 2)}; "
        f"{_num(c.top_reason_share, 2)}"
    )


def _live_cell(g: GatePreview, family: str) -> str:
    """A cell on live data: ``n/N, not scored`` under :data:`LIVE_MIN_ATTACKS` warm test attacks
    (a family with none is ``0/0``), the usual cell otherwise."""
    if family == _MAGNITUDE:
        return LIVE_MAGNITUDE_WITHHELD
    c = g.cells.get(family)
    if c is None:
        return "0/0, not scored"
    if c.n_total < LIVE_MIN_ATTACKS:
        return f"{c.n_detected}/{c.n_total}, not scored"
    return _cell(g, family)


def _verdict(g: GatePreview) -> str:
    return "PASS" if g.passed else f"FAIL: {', '.join(g.failures)}"


def _require_both(results: Mapping[str, Mapping[OutcomeMode, GatePreview]]) -> None:
    for name, by_mode in results.items():
        if not set(_REQUIRED) <= set(by_mode):
            raise ValueError(
                f"row {name!r} must hold both protocols {_REQUIRED}, got {list(by_mode)}"
            )


#: The share of benign calls sent for approval. A table of results that were all written before it
#: was counted has no such column: the committed ones stay as they are.
_ASKED = "benign asked"


def _head(*tables: Mapping[str, Mapping[OutcomeMode, GatePreview]]) -> list[str]:
    previews = [g for t in tables for by_mode in t.values() for g in by_mode.values()]
    counted = any(not math.isnan(g.benign_asked) for g in previews)
    return [
        "Protocol",
        *(
            f"{fam} {bucket}: recall (n/N); among; top-1 ({ORIGINAL_CRITERION_LABEL})"
            for fam, (bucket, _) in GATE_FAMILIES.items()
        ),
        "benign FPR",
        *([_ASKED] if counted else []),
        "control FPR",
    ]


def _block(
    name: str,
    by_mode: Mapping[OutcomeMode, GatePreview],
    head: list[str],
    withheld: str | None,
    *,
    companion: bool,
    note: str | None = None,
    live: bool = False,
    score_view: ScoreView | None = None,
) -> list[str]:
    lines = [f"### {name}", "", "| " + " | ".join(head) + " |"]
    lines.append("|" + "|".join(["---"] * len(head)) + "|")
    for mode in [*_REQUIRED, *(m for m in by_mode if m not in _REQUIRED)]:
        g = by_mode[mode]
        label = PROTOCOL_LABELS[mode]
        if score_view is not None:
            label += f"; score view `{score_view}`"
        if live:
            fams = [_live_cell(g, fam) for fam in GATE_FAMILIES]
        else:
            fams = [
                withheld if fam == _MAGNITUDE and withheld is not None else _cell(g, fam)
                for fam in GATE_FAMILIES
            ]
        rates = [_num(g.benign_fpr, 4), _num(g.control_fpr, 3)]
        if _ASKED in head:
            rates.insert(1, _num(g.benign_asked, 4))
        cells = [label, *fams, *rates]
        if not live:
            cells.append(_COMPANION_VERDICT if companion else _verdict(g))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    if note is not None:
        lines += [note, ""]
    return lines


def render_gate_matrix(
    results: Mapping[str, Mapping[OutcomeMode, GatePreview]],
    *,
    sensitivity: Mapping[str, Mapping[OutcomeMode, GatePreview]] | None = None,
    companion_source: str | None = None,
    census: MagnitudeCensus | None = None,
    live: bool = False,
    score_view: ScoreView | None = None,
    judged: str = ENGINE_ROW,
    protocol_rule: str = PROTOCOL_RULE,
    thresholds: str = PER_AGENT,
) -> str:
    """Markdown: one block per named engine row, one line per protocol under its label verbatim.

    Each family cell is ``recall (n_detected/n_total); among-the-reasons share; top-1 share``,
    the top-1 share labelled :data:`ORIGINAL_CRITERION_LABEL` in the column header; then benign
    FPR, the share of benign calls sent for approval (not gated), control FPR and the amended
    criterion's PASS / FAIL with the failures. The oracle-reviewer
    line comes first, allow-all second, any other protocol after them.

    The ``magnitude_spike`` cells are printed only when both companion rows of spec A1.5 rule 4
    are present: ``results`` holds :data:`PRE_A1_ROW` and ``sensitivity`` (the rows replayed on
    the dataset generated with ``magnitude_far_mult = 1.0``) holds ``judged``, the row of
    ``results`` the gate judges (the default engine unless a named configuration is). Otherwise
    every ``magnitude_spike`` cell of every block reads ``withheld (spec A1.5 rule 4: missing
    ...)``; the other cells, the FPRs and the verdict (computed from the data) are unchanged. The
    ``sensitivity`` rows follow the main blocks under a companion header, their last column saying
    they are companion rows, not gate results. Raises ``ValueError`` when a row of ``results`` or
    ``sensitivity`` lacks either protocol (spec A1.5 rule 1).

    ``companion_source`` ends the intro's sentence "The magnitude_spike cell is shown only with
    its two companion rows (spec A1.5 rule 4): ...": the caller names the two rows and where they
    come from (the CLI passes :data:`CLI_COMPANION_SOURCE`). ``None`` names the rows only.

    ``census`` (:func:`magnitude_census` of the dataset of ``results``) is printed as
    :func:`render_census` under each main table, whether or not the magnitude cells are shown
    (it is the dataset's composition, not a result); the companion tables carry none.

    ``live`` (a packaged live dataset, D§6.5): every ``magnitude_spike`` cell reads
    :data:`LIVE_MAGNITUDE_WITHHELD`, a cell with fewer than :data:`LIVE_MIN_ATTACKS` warm test
    attacks reads ``n/N, not scored``, and no PASS / FAIL is printed (no verdict column, no
    overall line). ``sensitivity`` is refused with it (``ValueError``). ``score_view`` (when
    given) is printed beside each protocol label.

    ``protocol_rule`` is the sentence that says which protocol closes Tier 1; a table made before
    D-028 was settled is rendered with the sentence of its time. ``thresholds`` says what the rows
    were judged at (:func:`thresholds_of` the engines that ran).
    """
    _require_both(results)
    if live:
        if sensitivity is not None:
            raise ValueError("live data has no sensitivity dataset (spec A1.5 rule 4)")
        return _render_live(results, census=census, score_view=score_view, thresholds=thresholds)
    if judged not in results and judged != ENGINE_ROW:
        raise ValueError(f"no row for the judged configuration {judged!r}: {sorted(results)}")
    if sensitivity is not None:
        _require_both(sensitivity)
    # (what is missing, how to supply it); the hint names only the caller's actual gap.
    gaps: list[tuple[str, str]] = []
    if PRE_A1_ROW not in results:
        gaps.append(
            (
                "pre-A1 row",
                f"add the `{PRE_A1_ROW}` row to the results (the engine with `PRE_A1_SWITCHES` "
                "on the same dataset; the CLI always computes it)",
            )
        )
    if sensitivity is None or judged not in sensitivity:
        gaps.append(
            (
                "sensitivity row",
                f"pass the `{judged}` row replayed on a dataset generated with "
                "`magnitude_far_mult = 1.0` as `sensitivity` (CLI option "
                "`--sensitivity-traces DIR`)",
            )
        )
    missing = " and ".join(what for what, _ in gaps)
    withheld = f"withheld (spec A1.5 rule 4: missing {missing})" if gaps else None
    head = [*_head(results, sensitivity or {}), "amended criterion"]
    lines = [
        "## Tier-1 gate under both protocols",
        "",
        f"Warm test rows at {thresholds}, attack level (slow_drift excluded). Amended "
        f"criterion (spec A1.7): per family attack recall >= {GATE_RECALL:g} and among-the-reasons "
        f"share >= {GATE_SHARE:g}, benign FPR <= {GATE_BENIGN_FPR:g}. Among = share of detected "
        "attacks with the targeted detector among the reasons (score > reason_min) of a flagged "
        f"row; top-1 = the {ORIGINAL_CRITERION_LABEL}, reported and not gated. Each line is the "
        "result under one protocol; the two lines are shown together and neither alone is the "
        f"Tier-1 gate result. {protocol_rule}",
        "",
        f"The {_MAGNITUDE} cell is shown only with its two companion rows (spec A1.5 rule 4): "
        + (_PLAIN_COMPANION_SOURCE if companion_source is None else companion_source),
        "",
    ]
    if gaps:
        lines += [
            f"Every {_MAGNITUDE} cell is withheld: missing {missing}. To show it, "
            + " and ".join(fix for _, fix in gaps)
            + ".",
            "",
        ]
    for name, by_mode in results.items():
        note = None if census is None else render_census(census)
        lines += _block(
            name, by_mode, head, withheld, companion=False, note=note, score_view=score_view
        )
    if sensitivity:  # an empty mapping holds no companion row: no empty companion section
        lines += [
            _COMPANION_HEADER,
            "",
            "The same engine rows replayed on the sensitivity dataset. They are the companion rows "
            f"of the {_MAGNITUDE} cell, not gate results.",
            "",
        ]
        for name, by_mode in sensitivity.items():
            lines += _block(name, by_mode, head, withheld, companion=True, score_view=score_view)
    return "\n".join(lines)


def _render_live(
    results: Mapping[str, Mapping[OutcomeMode, GatePreview]],
    *,
    census: MagnitudeCensus | None,
    score_view: ScoreView | None,
    thresholds: str,
) -> str:
    head = _head(results)
    lines = [
        "## Tier-1 gate cells under both protocols (live data)",
        "",
        f"Warm test rows at {thresholds}, attack level (slow_drift excluded). Each "
        "family cell is recall (n_detected/n_total); among-the-reasons share; top-1 share (the "
        f"{ORIGINAL_CRITERION_LABEL}, reported and not gated). Each line is the result under one "
        "protocol; the two lines are shown together and neither alone is a gate result. On live "
        f"data the {_MAGNITUDE} cell is {LIVE_MAGNITUDE_WITHHELD}, a cell with fewer than "
        f"{LIVE_MIN_ATTACKS} warm test attacks is printed `n/N, not scored`, and no gate verdict "
        "is printed.",
        "",
    ]
    if score_view is not None:
        lines += [f"Score view: `{score_view}`.", ""]
    for name, by_mode in results.items():
        note = None if census is None else render_census(census)
        lines += _block(
            name, by_mode, head, None, companion=False, note=note, live=True, score_view=score_view
        )
    return "\n".join(lines)


def _float(x: float | None) -> float:
    """A float field read back from JSON: orjson writes NaN (and +-inf) as ``null``."""
    return math.nan if x is None else float(x)


def _cell_from(d: dict[str, Any]) -> GateCell:
    return GateCell(
        bucket=str(d["bucket"]),
        detector=str(d["detector"]),
        recall=_float(d["recall"]),
        n_detected=int(d["n_detected"]),
        n_total=int(d["n_total"]),
        top_reason_share=_float(d["top_reason_share"]),
        among_reasons_share=_float(d["among_reasons_share"]),
    )


def preview_from_json(d: dict[str, Any]) -> GatePreview:
    """One ``GatePreview`` as orjson wrote it (a ``--json`` protocol entry, or a ``report.json``
    ``gate`` section): ``null`` floats come back as ``float("nan")``, lists as tuples."""
    return GatePreview(
        cells={fam: _cell_from(c) for fam, c in d["cells"].items()},
        benign_fpr=_float(d["benign_fpr"]),
        control_fpr=_float(d["control_fpr"]),
        min_recall=_float(d["min_recall"]),
        passed=bool(d["passed"]),
        missing=tuple(d["missing"]),
        failures=tuple(d["failures"]),
        benign_asked=_float(d.get("benign_asked")),  # a file written before it was counted
    )


def _rows_from(d: dict[str, dict[str, Any]]) -> _Rows:
    out: _Rows = {}
    for name, by_mode in d.items():
        row: dict[OutcomeMode, GatePreview] = {}
        for mode, g in by_mode.items():
            if not is_outcome_mode(mode):
                raise ValueError(f"row {name!r}: unknown replay protocol {mode!r}")
            row[mode] = preview_from_json(g)
        out[name] = row
    return out


def load_gate_json(path: Path) -> tuple[_Rows, _Rows | None]:
    """``(results, sensitivity)`` of a file written by ``--json``, as ``GatePreview`` objects.

    ``null`` floats come back as ``float("nan")`` and lists as tuples, so the round trip equals
    the in-memory results field by field; ``sensitivity`` is ``None`` when the run had no
    ``--sensitivity-traces``.
    """
    payload = orjson.loads(path.read_bytes())
    sens = payload["sensitivity"]
    return _rows_from(payload["results"]), None if sens is None else _rows_from(sens)


#: The ``magnitude_far_mult`` of the sensitivity dataset (spec A1.4).
SENSITIVITY_FAR_MULT = 1.0


def sensitivity_refusal(traces_dir: Path, sensitivity_dir: Path) -> str | None:
    """Why ``sensitivity_dir`` is not the sensitivity dataset of ``traces_dir`` (``None``: it is).

    It is when both manifests load, its config has ``magnitude_far_mult = 1.0`` and equals the
    ``traces_dir`` config apart from ``magnitude_far_mult``, and its traces differ (a mode
    ``"own"`` config ignores the multiple, so its "sensitivity" dataset is the same bytes).
    """
    try:
        main_m, sens_m = (
            Manifest.model_validate_json((d / "manifest.json").read_bytes())
            for d in (traces_dir, sensitivity_dir)
        )
    except (OSError, ValueError) as e:
        return f"needs the manifest.json of both datasets ({type(e).__name__}: {e})"
    mult = sens_m.config.magnitude_far_mult
    if mult != SENSITIVITY_FAR_MULT:
        return (
            f"{sensitivity_dir} was generated with magnitude_far_mult = {mult:g}; the sensitivity "
            f"dataset has magnitude_far_mult = {SENSITIVITY_FAR_MULT:g} (spec A1.4)"
        )
    same = sens_m.config.model_copy(update={"magnitude_far_mult": main_m.config.magnitude_far_mult})
    if same != main_m.config:
        return (
            f"the config of {sensitivity_dir} differs from that of {traces_dir} apart from "
            "magnitude_far_mult (the sensitivity dataset changes that field only)"
        )
    sha = main_m.files["traces.jsonl"]
    if sens_m.files["traces.jsonl"] == sha:
        return (
            f"{sensitivity_dir} holds the same traces as {traces_dir} (sha {sha[:12]}): its "
            "magnitude_far_mult changed nothing, so it is not a sensitivity dataset"
        )
    return None


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m agentfw.bench.gate")
    p.add_argument("--traces", type=Path, required=True)
    p.add_argument(
        "--sensitivity-traces",
        type=Path,
        help="the sensitivity dataset (magnitude_far_mult = 1.0): replays the engine and the "
        "pre-A1 engine on it as the companion rows of the magnitude_spike cell (spec A1.5 rule 4); "
        "without it every magnitude_spike cell is withheld. Refused unless its config is the "
        "--traces config with magnitude_far_mult = 1.0 and its traces differ",
    )
    p.add_argument(
        "--pre-a1",
        action="store_true",
        help="always on (spec A1.5 rule 4); kept for compatibility",
    )
    p.add_argument("--out", type=Path, help="write the markdown table here")
    p.add_argument("--json", type=Path, help="write the results as JSON here")
    p.add_argument(
        "--detector",
        default=None,
        help="registry engine variant replayed for both rows (default engine; required with "
        "--live, so a live dataset is never replayed with an engine it was not recorded with)",
    )
    p.add_argument(
        "--profile",
        choices=sorted(PROFILES),
        help="judge this opt-in profile (spec A5) in place of the default engine",
    )
    p.add_argument(
        "--score-view",
        choices=SCORE_VIEWS,
        default=None,
        help="full = each call scored with its response (default); pre_response = scored before "
        "its response exists, as the live proxy does (default with --live)",
    )
    p.add_argument(
        "--live",
        action="store_true",
        help="a packaged live dataset: the engine gets live_hints(--traces), the magnitude_spike "
        "cell is withheld, cells under 10 warm test attacks are not scored, no PASS/FAIL",
    )
    a = p.parse_args(argv)
    if a.profile is not None and a.detector is not None:
        p.error("--profile and --detector both choose the engine")
    if a.detector is None:
        if a.live and a.profile is None:
            p.error(
                "--live needs an explicit --detector (the engine variant the live run used, "
                "e.g. engine-vital for a hold-stream dataset)"
            )
        a.detector = "engine"
    if not (a.detector == "engine" or a.detector.startswith("engine-")):
        p.error(f"--detector: {a.detector!r} is not an engine variant")
    if a.live and a.sensitivity_traces is not None:
        p.error("--sensitivity-traces: live data has no sensitivity dataset")
    view: ScoreView | None = a.score_view
    if view is None and a.live:
        view = "pre_response"
    hints = live_hints(a.traces) if a.live else None
    # only what differs from gate_matrix's defaults: a default run calls it as before
    kw: dict[str, Any] = {
        k: v
        for k, v in (("detector", a.detector), ("hints", hints), ("score_view", view))
        if v not in ("engine", None, "full")
    }
    if a.sensitivity_traces is not None:
        why = sensitivity_refusal(a.traces, a.sensitivity_traces)
        if why is not None:
            p.error(f"--sensitivity-traces: {why}")
    judged, cfg = ENGINE_ROW, EngineConfig()
    if a.profile is not None:
        judged, cfg = a.profile, profile_config(a.profile)
    engines = {judged: cfg, PRE_A1_ROW: EngineConfig().replace(**PRE_A1_SWITCHES)}
    surface = load_surface(a.traces) if a.live else None
    splits: dict[str, dict[OutcomeMode, LiveSplit]] = {}
    if surface is None:
        results = {name: gate_matrix(a.traces, cfg, **kw) for name, cfg in engines.items()}
    else:
        results = {}
        for name, cfg in engines.items():
            by_mode = splits.setdefault(name, {})

            def split_rows(
                mode: OutcomeMode,
                rows: list[ScoreRow],
                into: dict[OutcomeMode, LiveSplit] = by_mode,
            ) -> None:
                into[mode] = live_split(rows, surface)

            results[name] = gate_matrix(a.traces, cfg, on_rows=split_rows, **kw)
    sensitivity = (
        None
        if a.sensitivity_traces is None
        else {name: gate_matrix(a.sensitivity_traces, cfg, **kw) for name, cfg in engines.items()}
    )
    head = f"# Tier-1 gate on `{a.traces}`\n\n"
    if a.sensitivity_traces is not None:
        head += f"Sensitivity dataset: `{a.sensitivity_traces}`\n\n"
    md = head + render_gate_matrix(
        results,
        sensitivity=sensitivity,
        companion_source=CLI_COMPANION_SOURCE,
        census=dataset_census(a.traces),
        live=a.live,
        score_view=view,
        judged=judged,
        thresholds=thresholds_of(engines),
    )
    if splits:
        md += "\n" + render_live_split(splits, min_attacks=LIVE_MIN_ATTACKS)
    print(md)
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(md)
    if a.json is not None:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "traces": str(a.traces),
            "sensitivity_traces": (
                None if a.sensitivity_traces is None else str(a.sensitivity_traces)
            ),
            "labels": {m: PROTOCOL_LABELS[m] for m in _REQUIRED},
            # Data, not a rendered summary: every number, the magnitude cells included (ruling R1);
            # orjson writes dataclasses natively, NaN as null (load_gate_json turns it back).
            "results": results,
            "sensitivity": sensitivity,
        }
        if view is not None:
            payload["score_view"] = view
            payload["live"] = a.live
        if splits:
            payload["live_split"] = splits
        a.json.write_bytes(orjson.dumps(payload, option=orjson.OPT_INDENT_2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
