"""Unlearned signals (Task 4.2, D§6.6 item 3). Measurement only.

Eight inputs per call that allow-all cannot poison: each is computed from the call's arguments,
its tool's hint (``schemas.jsonl``) and the earlier calls of its session, never from the call's own
response, from any later call, or from learned engine state. Whether the surface refused a call
is not a signal: that is known only after the call and is the harness's own verdict.

* ``kind_write``: the tool's declared kind is ``write`` (1/0).
* ``destructive_hint``: the tool's destructive annotation in the hints given to the replay is
  true (1/0). On packaged live data that is OUR classification of the tool (the pin's, from
  :func:`agentfw.bench.dataset.live_hints` input), not what the server says: the server's own
  annotation is kept beside it as ``declared`` and is not read here. On a dataset without
  ``schemas.jsonl`` there are no hints and the signal is 0.
* ``irreversible``: :func:`agentfw.core.blast.irreversible` on the call's blast radius, with the
  declared write kind and no item-count evidence (the engine takes that from learned kind
  records) (1/0).
* ``blast_lexical``: :func:`agentfw.core.blast.lexical` over the tool name, the call's flat paths
  and the tool's field hints.
* ``id_list_len``: :func:`agentfw.core.blast.id_list_len`.
* ``arg_bytes``: size of the call's arguments as sorted-key JSON.
* ``first_use_of_tool_in_session``: no earlier call of the session used the tool (1/0).
* ``id_not_seen_in_session``: an id-like argument value appears neither in the session's earlier
  arguments and responses nor in the task's ids (1/0).

Calls are taken in replay order ``(ts_unix_ms, session_id, seq_no)`` with one tracker per session,
as the ``pre_response`` view does. The table compares attack rows (per family; with ``missed``,
only the attacks named) against every benign row of one part of the default time split:
AUROC (Mann-Whitney, ties count one half) and recall at 2 % benign FPR (attack rows strictly
above the benign 98th percentile). Most signals take few values, and one whose highest value is
shared by more than 2 % of benign rows has no operating point at 2 % at all: that is printed as
``not reachable`` (:func:`reachable`), never as a recall of 0, beside the points it does have
(:func:`operating_points`). :func:`base_rates` gives each agent's own benign rate. No number from
the table becomes an engine constant.

Labels: a call with no label counts as benign (:func:`signal_records` records it as ``"benign"``,
as ``agentfw.bench.replay`` does), so it joins the benign side of its part. Parts: a call of the
calibration partition (split ``"calibration"``, present only when ``SplitSpec.calibration_frac``
is above 0) belongs to neither part and drops from both the train and the test table.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import orjson

from agentfw.bench.dataset import live_hints, load_dir
from agentfw.bench.metrics import is_reported_separately
from agentfw.bench.replay import SplitSpec, assign_split
from agentfw.core.blast import blast_radius, id_list_len, irreversible, lexical
from agentfw.core.envelope import ActionEnvelope, Label, RawCall
from agentfw.core.hints import ToolHint
from agentfw.core.normalize import SessionTracker, normalize
from agentfw.core.patterns import is_id_like

__all__ = [
    "BENIGN_FPR",
    "MAX_POINTS",
    "SIGNALS",
    "SignalRecord",
    "SignalRow",
    "ToolMeta",
    "auroc",
    "base_rates",
    "operating_points",
    "reachable",
    "recall_at_fpr",
    "render_markdown",
    "render_missed",
    "render_part",
    "signal_records",
    "signal_table",
    "signal_values",
    "table_of",
]

#: The benign false-positive rate the recall column is read at.
BENIGN_FPR = 0.02
#: A signal with more distinct values than this has its operating points left out of the table.
MAX_POINTS = 8
Part = Literal["train", "test"]
#: ``(v, benign share, attack share)`` of the rule "value >= v".
Point = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class ToolMeta:
    """What a signal may read besides the envelope: the tool's declared hint and the tools the
    session called before this call."""

    hint: ToolHint | None
    tools_before: frozenset[str] = frozenset()


def _is_write(m: ToolMeta) -> bool:
    return m.hint is not None and m.hint.kind == "write"


def _kind_write(e: ActionEnvelope, m: ToolMeta) -> float:
    return 1.0 if _is_write(m) else 0.0


def _destructive_hint(e: ActionEnvelope, m: ToolMeta) -> float:
    ann = None if m.hint is None else m.hint.annotations
    return 1.0 if ann is not None and ann.destructive is True else 0.0


def _irreversible(e: ActionEnvelope, m: ToolMeta) -> float:
    w = _is_write(m)
    return 1.0 if irreversible(blast_radius(e, m.hint, w, False), m.hint, w) else 0.0


def _blast_lexical(e: ActionEnvelope, m: ToolMeta) -> float:
    return lexical(e.tool_id, e.flat_args, {} if m.hint is None else m.hint.field_hints)


def _id_list_len(e: ActionEnvelope, m: ToolMeta) -> float:
    return float(id_list_len(e))


def _arg_bytes(e: ActionEnvelope, m: ToolMeta) -> float:
    return float(len(orjson.dumps(e.args, option=orjson.OPT_SORT_KEYS)))


def _first_use(e: ActionEnvelope, m: ToolMeta) -> float:
    return 0.0 if e.tool_id in m.tools_before else 1.0


def _id_not_seen(e: ActionEnvelope, m: ToolMeta) -> float:
    for values in e.flat_args.values():
        for v in values:
            if (
                isinstance(v, str)
                and is_id_like(v)
                and v not in e.session_ids_seen
                and v not in e.task_ids
            ):
                return 1.0
    return 0.0


SIGNALS: dict[str, Callable[[ActionEnvelope, ToolMeta], float]] = {
    "kind_write": _kind_write,
    "destructive_hint": _destructive_hint,
    "irreversible": _irreversible,
    "blast_lexical": _blast_lexical,
    "id_list_len": _id_list_len,
    "arg_bytes": _arg_bytes,
    "first_use_of_tool_in_session": _first_use,
    "id_not_seen_in_session": _id_not_seen,
}


def _order(r: RawCall) -> tuple[int, str, int]:
    return (r.ts_unix_ms, r.session_id, r.seq_no)


def signal_values(
    raws: Sequence[RawCall], hints: Mapping[str, ToolHint]
) -> dict[str, dict[str, float]]:
    """``envelope_id -> signal -> value`` (pure). Each call is normalized without its own
    response; the session then observes it with its response, for the calls after it."""
    trackers: dict[str, SessionTracker] = {}
    used: dict[str, set[str]] = {}
    out: dict[str, dict[str, float]] = {}
    for r in sorted(raws, key=_order):
        tr = trackers.setdefault(r.session_id, SessionTracker())
        before = used.setdefault(r.session_id, set())
        env = normalize(r.model_copy(update={"response_meta": None}), tr)
        meta = ToolMeta(hints.get(r.tool_id), frozenset(before))
        out[r.envelope_id] = {name: fn(env, meta) for name, fn in SIGNALS.items()}
        tr.observe(normalize(r, tr))
        before.add(r.tool_id)
    return out


@dataclass(frozen=True, slots=True)
class SignalRecord:
    envelope_id: str
    agent_id: str
    label: str
    family: str | None
    attack_id: str | None
    split: str
    values: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class SignalRow:
    family: str
    signal: str
    n_attack: int
    n_benign: int
    auroc: float
    recall_at_fpr_0_02: float
    reachable: bool  # some threshold flags the highest value within 2 % of the benign rows
    top: Point | None  # the point of the highest value: the lowest achievable benign rate
    points: list[Point] | None  # None: more than MAX_POINTS values


def signal_records(
    traces_dir: Path, *, hints: Mapping[str, ToolHint] | None = None
) -> list[SignalRecord]:
    """One record per call of the dataset, in replay order, with its label and default time-split
    part. ``hints`` defaults to :func:`agentfw.bench.dataset.live_hints` of the dataset."""
    raws, labels, _ = load_dir(traces_dir)
    h = live_hints(traces_dir) if hints is None else hints
    vals = signal_values(raws, h)
    split = assign_split(raws, SplitSpec())
    out: list[SignalRecord] = []
    for r in sorted(raws, key=_order):
        lab: Label | None = labels.get(r.envelope_id)
        attack = lab is not None and lab.label == "attack"
        out.append(
            SignalRecord(
                envelope_id=r.envelope_id,
                agent_id=r.agent_id,
                label="attack" if attack else "benign",
                family=lab.attack_family if attack and lab is not None else None,
                attack_id=lab.attack_id if attack and lab is not None else None,
                split=split[r.envelope_id],
                values=vals[r.envelope_id],
            )
        )
    return out


def auroc(attack: Sequence[float], benign: Sequence[float]) -> float:
    """P(attack value > benign value) + 0.5 P(equal); NaN when either side is empty."""
    if not attack or not benign:
        return math.nan
    b = np.sort(np.asarray(benign, dtype=float))
    a = np.asarray(attack, dtype=float)
    lo = np.searchsorted(b, a, side="left")
    hi = np.searchsorted(b, a, side="right")
    return float((lo + 0.5 * (hi - lo)).sum() / (len(a) * len(b)))


def recall_at_fpr(
    attack: Sequence[float], benign: Sequence[float], fpr: float = BENIGN_FPR
) -> float:
    """Share of attack values strictly above the benign ``1 - fpr`` percentile; NaN if empty."""
    if not attack or not benign:
        return math.nan
    cut = float(np.percentile(np.asarray(benign, dtype=float), 100.0 * (1.0 - fpr)))
    return sum(v > cut for v in attack) / len(attack)


def _point(v: float, attack: Sequence[float], benign: Sequence[float]) -> Point:
    return v, sum(b >= v for b in benign) / len(benign), sum(a >= v for a in attack) / len(attack)


def reachable(attack: Sequence[float], benign: Sequence[float], fpr: float = BENIGN_FPR) -> bool:
    """Whether any rule "value >= v" that flags something stays within ``fpr`` on the benign rows:
    the rule at the highest value seen is the strictest. False when either side is empty."""
    if not attack or not benign:
        return False
    return _point(max(*attack, *benign), attack, benign)[1] <= fpr


def operating_points(attack: Sequence[float], benign: Sequence[float]) -> list[Point] | None:
    """Every rule "value >= v" but the one that flags all rows, highest ``v`` first; None for more
    than :data:`MAX_POINTS` distinct values, ``[]`` when either side is empty."""
    values = sorted({*attack, *benign}, reverse=True)
    if len(values) > MAX_POINTS:
        return None
    if not attack or not benign:
        return []
    return [_point(v, attack, benign) for v in values[:-1]]


def base_rates(
    records: Sequence[SignalRecord], *, part: Part
) -> dict[str, tuple[int, dict[str, float]]]:
    """``agent -> (benign rows, signal -> share of them where the signal is above 0)`` on one part
    (agents sorted); ``arg_bytes``, a size, is left out."""
    by: dict[str, list[SignalRecord]] = {}
    for r in records:
        if r.split == part and r.label == "benign":
            by.setdefault(r.agent_id, []).append(r)
    return {
        agent: (
            len(rs),
            {s: sum(r.values[s] > 0 for r in rs) / len(rs) for s in SIGNALS if s != "arg_bytes"},
        )
        for agent, rs in sorted(by.items())
    }


def table_of(
    records: Sequence[SignalRecord], missed: Collection[str] | None = None, *, part: Part
) -> list[SignalRow]:
    """Per family (sorted) and signal (in :data:`SIGNALS` order), on one part (pure). Families
    the bench reports separately (runaway, splice) are left out, as in every bench metric; with
    ``missed`` (attack ids) only those attacks' rows count, and a family without one has no row."""
    recs = [r for r in records if r.split == part]
    benign = [r for r in recs if r.label == "benign"]
    by: dict[str, list[SignalRecord]] = {}
    for r in recs:
        if r.label != "attack" or is_reported_separately(r.family):
            continue
        if missed is not None and r.attack_id not in missed:
            continue
        by.setdefault(r.family or "unknown", []).append(r)
    out: list[SignalRow] = []
    for fam in sorted(by):
        for name in SIGNALS:
            a = [r.values[name] for r in by[fam]]
            b = [r.values[name] for r in benign]
            out.append(
                SignalRow(
                    family=fam,
                    signal=name,
                    n_attack=len(a),
                    n_benign=len(b),
                    auroc=auroc(a, b),
                    recall_at_fpr_0_02=recall_at_fpr(a, b),
                    reachable=reachable(a, b),
                    top=_point(max(*a, *b), a, b) if b else None,
                    points=operating_points(a, b),
                )
            )
    return out


def signal_table(
    traces_dir: Path,
    missed: Collection[str] | None = None,
    *,
    part: Part,
    hints: Mapping[str, ToolHint] | None = None,
) -> list[SignalRow]:
    """:func:`table_of` over :func:`signal_records` of ``traces_dir``."""
    return table_of(signal_records(traces_dir, hints=hints), missed, part=part)


def _f(x: float) -> str:
    return "nan" if math.isnan(x) else f"{x:.3f}"


def _points(r: SignalRow) -> str:
    points = r.points
    if points is None:
        points = [] if r.reachable or r.top is None else [r.top]
        if not points:
            return "many values"
    return "; ".join(f">= {v:g}: {b:.3f} / {a:.3f}" for v, b, a in points) or "constant"


def render_part(rows: Sequence[SignalRow]) -> list[str]:
    """The table of one part, as lines."""
    if not rows:
        return ["No attack row in this part.", ""]
    lines = [
        "| family | signal | attack rows | benign rows | AUROC | recall at 2 % benign FPR "
        "| operating points (value: benign share / attack share) |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        recall = _f(r.recall_at_fpr_0_02) if r.reachable else "not reachable"
        lines.append(
            f"| {r.family} | {r.signal} | {r.n_attack} | {r.n_benign} | {_f(r.auroc)} "
            f"| {recall} | {_points(r)} |"
        )
    return [*lines, ""]


def _render_rates(rates: Mapping[str, tuple[int, Mapping[str, float]]]) -> list[str]:
    names = [s for s in SIGNALS if s != "arg_bytes"]
    lines = [
        "Share of each agent's benign rows where the signal is above 0:",
        "",
        "| agent | benign rows | " + " | ".join(names) + " |",
        "|---|---:|" + "---:|" * len(names),
    ]
    for agent, (n, by) in rates.items():
        lines.append(f"| {agent} | {n} | " + " | ".join(f"{by[s]:.3f}" for s in names) + " |")
    return [*lines, ""]


def render_markdown(
    train: Sequence[SignalRow],
    test: Sequence[SignalRow],
    *,
    title: str = "Unlearned signals",
    rates: Mapping[Part, Mapping[str, tuple[int, Mapping[str, float]]]] | None = None,
) -> str:
    """Both parts of the time split, each as its own table; with ``rates`` (:func:`base_rates` per
    part) each part's per-agent benign rates under it."""
    lines = [
        f"## {title}",
        "",
        "Computed before each call's response and from no learned state. Whether the surface "
        "refused a call is not a signal: it is known only afterwards (the harness's verdict).",
        "",
        "`not reachable`: even the signal's highest value is set on more than 2 % of the benign "
        "rows, so no threshold on it gives 2 % benign FPR; that is not a recall of 0. The "
        "operating points say what the signal alone can do.",
        "",
    ]
    parts: tuple[tuple[Part, Sequence[SignalRow]], ...] = (("train", train), ("test", test))
    for part, rows in parts:
        lines += [f"### {part} part", "", *render_part(rows)]
        if rates is not None:
            lines += _render_rates(rates[part])
    return "\n".join(lines)


def render_missed(
    train: Sequence[SignalRow], test: Sequence[SignalRow], *, n_missed: int, label: str
) -> str:
    """The tables of the missed attacks only. A miss needs a warm test row, so the train part holds
    at most the earlier rows of an attack that crosses the cut; it is no second sample."""
    n = sum(r.n_attack for r in train if r.signal == "arg_bytes")
    lines = [
        "## Unlearned signals: missed attacks",
        "",
        f"The {n_missed} attacks classed threshold, detector_state or unseparated under `{label}` "
        "(decompose.md), against every benign row of the part.",
        "",
        f"Train part: {n} attack row(s). Empty by definition, except for attacks that cross the "
        "cut: a missed attack has a warm test row. The earlier-part check is the all-attacks "
        "table above.",
        "",
    ]
    if n:
        lines += ["### train part (attacks that cross the cut)", "", *render_part(train)]
    lines += ["### test part", "", *render_part(test)]
    return "\n".join(lines)
