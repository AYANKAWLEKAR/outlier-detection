"""Miss decomposition (Task 4.1, D§6.3 item 1): why each attack is missed under allow-all.

The dataset is replayed twice with the same engine, configuration, hints and score view: under
allow-all (``outcomes="allow"``, label ``spec §5.2 allow-all``) and on a *clean* history
(``outcomes="oracle"``, label ``diagnostic upper bound (reads every label) → optimistic``) in which
no attack row is ever learned. Per attack, over its warm test rows (paired by ``envelope_id``),
the first rule that holds gives its class:

* ``cold``: no warm test row with a score;
* ``detected``: some row has ``score_allow >= theta_allow``, or the engine blocked one under its
  threshold on a broken rule (``ScoreRow.rule_block``; the first such row, when no row reaches it);
* ``threshold``: some row has ``score_allow >= theta_clean`` (the allow-all threshold rose);
* ``detector_state``: some row has ``score_clean >= theta_clean`` (its own score fell), or, when
  nothing above holds, a rule blocked one on the clean history only (the first such row);
* ``unseparated``: missed even on the clean history.

The reported row is the one that satisfied the deciding comparison with the largest margin (for
``unseparated``, the largest ``score_clean - theta_clean``); the class and the four numbers come
from that one row. A row's threshold is ``ScoreRow.threshold``, the live per-agent threshold the
bench flags with (``agentfw.bench.metrics``, ``thresholds="row"``); a missing threshold or a NaN
score never satisfies a comparison.

``cold`` mixes two things, printed apart: attacks with no row in the test part (never evaluated:
most attacks, by the time split alone) and test-part attacks none of whose rows has a warm key and a
score. A deciding row is *pre-warm* when a calibrator behind it held fewer than ``cal_blend_n``
samples (the allow-all one for ``detected``, either replay's for the other classes): its threshold
was still blending toward the starting value, and such attacks are counted apart, not interpreted.

Live datasets are decomposed with ``detector="engine-vital"``, ``hints=live_hints(d)`` and
``score_view="pre_response"``; SW1 synthetic data with ``score_view="full"``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentfw.bench.ablation import replay_detector
from agentfw.bench.metrics import is_reported_separately
from agentfw.bench.replay import PROTOCOL_LABELS, ScoreRow, ScoreView, SplitSpec
from agentfw.core.config import EngineConfig
from agentfw.core.hints import ToolHint
from agentfw.tier2.triage.saturation import PRE_WARM_N, blend_count, learned_counts

__all__ = [
    "CLEAN_LABEL",
    "MISS_CLASSES",
    "WITHHELD_NOTE",
    "MissClass",
    "MissRow",
    "classify",
    "decompose",
    "render_markdown",
    "summarise",
]

MissClass = Literal["detected", "threshold", "detector_state", "unseparated", "cold"]
MISS_CLASSES: tuple[MissClass, ...] = (
    "detected",
    "threshold",
    "detector_state",
    "unseparated",
    "cold",
)
#: The classes whose counts are also reported for multi-row attacks alone.
_SPLIT_CLASSES: tuple[MissClass, ...] = ("detector_state", "unseparated")
#: The label of the clean-history replay (the bench's label-reading diagnostic).
CLEAN_LABEL = PROTOCOL_LABELS["oracle"]
#: The caveat carried in every output (D§6.3 item 1).
WITHHELD_NOTE = (
    "In the clean replay no attack row is learned, including the attack's own earlier rows. "
    "A multi-row attack (a burst, a sweep) can therefore score lower on its later rows in the "
    "clean replay than under allow-all."
)


@dataclass(frozen=True, slots=True)
class MissRow:
    attack_id: str
    family: str
    agent_id: str
    cls: MissClass
    envelope_id: str | None  # the row the class and the four numbers come from
    score_allow: float
    theta_allow: float
    score_clean: float
    theta_clean: float
    own_rows_withheld: bool  # the attack has more than one row
    in_test: bool  # some row of the attack is in the test part
    pre_warm: bool | None  # the deciding row's threshold was still blending (None: cold)


def _theta(r: ScoreRow | None) -> float:
    return math.nan if r is None or r.threshold is None else float(r.threshold)


def _score(r: ScoreRow | None) -> float:
    return math.nan if r is None else float(r.fused_score)


_Numbers = tuple[str, float, float, float, float]  # envelope_id, s_allow, t_allow, s_clean, t_clean
_Margin = Callable[[_Numbers], float]
_RULES: tuple[tuple[MissClass, _Margin], ...] = (
    ("detected", lambda n: n[1] - n[2]),
    ("threshold", lambda n: n[1] - n[4]),
    ("detector_state", lambda n: n[3] - n[4]),
)


def _best(rows: Sequence[_Numbers], margin: _Margin) -> _Numbers | None:
    """The row with the largest non-NaN margin (first in time order on ties), or None."""
    best: _Numbers | None = None
    best_m = -math.inf
    for n in rows:
        m = margin(n)
        if not math.isnan(m) and (best is None or m > best_m):
            best, best_m = n, m
    return best


def _decide(rows: Sequence[_Numbers]) -> tuple[MissClass, _Numbers]:
    for cls, margin in _RULES:
        n = _best(rows, margin)
        if n is not None and margin(n) >= 0.0:
            return cls, n
    n = _best(rows, _RULES[-1][1])
    return "unseparated", n if n is not None else rows[0]


def _ruled(warm: Sequence[_Numbers], rows: Sequence[ScoreRow]) -> _Numbers | None:
    """The first of ``warm`` that the engine blocked on a broken rule in ``rows``."""
    ids = {r.envelope_id for r in rows if r.rule_block is not None}
    return next((n for n in warm if n[0] in ids), None)


def classify(
    allow_rows: Sequence[ScoreRow],
    clean_rows: Sequence[ScoreRow],
    *,
    cal_blend_n: int = PRE_WARM_N,
) -> list[MissRow]:
    """One :class:`MissRow` per attack of ``allow_rows`` (pure), in order of its first row by
    ``(ts_unix_ms, envelope_id)``. Attacks of families reported separately (runaway, splice:
    ``agentfw.bench.metrics.is_reported_separately``) are out, as in every bench metric. An
    attack's family and agent come from its first row. Both arguments are whole replays: the
    calibrators' sample counts are read off them (``learned_counts``)."""
    n_allow, _ = learned_counts(allow_rows, "allow")
    n_clean, _ = learned_counts(clean_rows, "oracle")
    clean = {r.envelope_id: r for r in clean_rows}
    groups: dict[str, list[ScoreRow]] = {}
    for r in sorted(allow_rows, key=lambda r: (r.ts_unix_ms, r.envelope_id)):
        if r.label != "attack" or r.attack_id is None or is_reported_separately(r.attack_family):
            continue
        groups.setdefault(r.attack_id, []).append(r)
    out: list[MissRow] = []
    for attack_id, g in groups.items():
        first = g[0]
        warm: list[_Numbers] = [
            (r.envelope_id, _score(r), _theta(r), _score(c), _theta(c))
            for r in g
            if r.split == "test" and r.is_warm and not math.isnan(r.fused_score)
            for c in (clean.get(r.envelope_id),)
        ]
        fam, agent, withheld = first.attack_family or "unknown", first.agent_id, len(g) > 1
        in_test = any(r.split == "test" for r in g)
        if not warm:
            nan = math.nan
            out.append(
                MissRow(
                    attack_id, fam, agent, "cold", None, nan, nan, nan, nan, withheld, in_test, None
                )
            )
            continue
        cls, numbers = _decide(warm)
        if cls != "detected" and (hit := _ruled(warm, g)):
            cls, numbers = "detected", hit
        elif cls == "unseparated" and (
            hit := _ruled(warm, [c for r in g if (c := clean.get(r.envelope_id))])
        ):
            cls, numbers = "detector_state", hit
        eid, sa, ta, sc, tc = numbers
        n_cal = n_allow[eid]
        if cls != "detected":
            n_cal = min(n_cal, n_clean.get(eid, n_cal))
        pre = n_cal < cal_blend_n
        out.append(MissRow(attack_id, fam, agent, cls, eid, sa, ta, sc, tc, withheld, in_test, pre))
    return out


def decompose(
    traces_dir: Path,
    cfg: EngineConfig = EngineConfig(),  # noqa: B008 - frozen dataclass, safe as a default
    *,
    detector: str = "engine",
    hints: Mapping[str, ToolHint] | None = None,
    score_view: ScoreView,
) -> list[MissRow]:
    """Replay ``traces_dir`` under allow-all and on the clean history (``outcomes="oracle"``),
    same detector, ``cfg``, default split, ``hints`` and ``score_view``, and :func:`classify`."""
    allow, _ = replay_detector(
        traces_dir, detector, SplitSpec(), cfg, "allow", hints=hints, score_view=score_view
    )
    clean, _ = replay_detector(
        traces_dir, detector, SplitSpec(), cfg, "oracle", hints=hints, score_view=score_view
    )
    return classify(allow, clean, cal_blend_n=blend_count(cfg))


def summarise(rows: Sequence[MissRow]) -> dict[str, dict[str, int]]:
    """``family -> key -> count``, families sorted. Keys: every class of :data:`MISS_CLASSES`
    (they sum to the family's attacks), then ``detector_state+withheld`` and
    ``unseparated+withheld``: those of the class whose attack has more than one row."""
    out: dict[str, dict[str, int]] = {}
    for fam in sorted({r.family for r in rows}):
        c: dict[str, int] = dict.fromkeys(MISS_CLASSES, 0)
        c.update(dict.fromkeys((f"{k}+withheld" for k in _SPLIT_CLASSES), 0))
        out[fam] = c
    for r in rows:
        c = out[r.family]
        c[r.cls] += 1
        if r.cls in _SPLIT_CLASSES and r.own_rows_withheld:
            c[f"{r.cls}+withheld"] += 1
    return out


def render_markdown(rows: Sequence[MissRow]) -> str:
    """The decomposition as Markdown: both protocol labels, the clean replay's label, the
    multi-row caveat, the per-family counts (``detector_state`` and ``unseparated`` split into
    single-row / multi-row attacks, ``cold`` into train part / cold key), and the same classes by
    the calibrator's state at the deciding row."""
    counts = summarise(rows)
    lines = [
        "## Miss decomposition",
        "",
        f"Protocols: `{PROTOCOL_LABELS['allow']}` (the replay decomposed here) and "
        f"`{PROTOCOL_LABELS['review']}` (not decomposed here).",
        f"Clean history: `{CLEAN_LABEL}`.",
        "",
        WITHHELD_NOTE,
        "",
        "Cold attacks are not misses: an attack in the train part is never evaluated (the time "
        "split), and a test-part attack counts as cold when none of its rows has a key (agent, "
        "tool) with enough earlier calls.",
        "",
        "| family | attacks | detected | threshold | detector_state (single / multi-row) "
        "| unseparated (single / multi-row) | cold: train part (not evaluated) "
        "| cold: test part, cold key |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fam, c in counts.items():
        n = sum(c[k] for k in MISS_CLASSES)
        split = [
            f"{c[k]} ({c[k] - c[f'{k}+withheld']} / {c[f'{k}+withheld']})" for k in _SPLIT_CLASSES
        ]
        in_test = sum(r.family == fam and r.cls == "cold" and r.in_test for r in rows)
        lines.append(
            f"| {fam} | {n} | {c['detected']} | {c['threshold']} | {split[0]} | {split[1]} "
            f"| {c['cold'] - in_test} | {in_test} |"
        )
    lines += [
        "",
        "### By calibrator state at the deciding row",
        "",
        "Pre-warm: a calibrator behind the deciding threshold held fewer samples than its blend "
        "count, so the threshold was still partly the starting value. Those attacks say nothing "
        "about the learned threshold that allow-all moves. Cold attacks are left out.",
        "",
        "| family | thresholds | attacks (n/N) | detected | threshold | detector_state "
        "| unseparated |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for fam in counts:
        mine = [r for r in rows if r.family == fam and r.cls != "cold"]
        for pre, title in ((False, "fully warm"), (True, "pre-warm, not interpreted")):
            got = [r.cls for r in mine if r.pre_warm is pre]
            cells = " | ".join(str(got.count(k)) for k in MISS_CLASSES if k != "cold")
            lines.append(f"| {fam} | {title} | {len(got)}/{len(mine)} | {cells} |")
    return "\n".join(lines) + "\n"
