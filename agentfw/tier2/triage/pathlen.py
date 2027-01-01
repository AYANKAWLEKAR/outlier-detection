"""Path-length sensitivity (Task 4.2, an added signal-table question). Measurement only.

How much do the engine's scores and decisions depend on the length of path-like arguments? The
dataset's common root (:func:`root_scan`: the deepest directory shared by the majority of the
absolute paths among the string values of every call's arguments; free text that merely starts with
``/`` is ignored and counted) is replaced by a root ``delta`` characters
longer or shorter (:func:`shifted_root`, deterministic padding), in the arguments, the response
ids and the task ids of every call (:func:`rewrite_root`). The rewritten dataset is replayed with
the same detector, configuration, hints and score view as the unmodified one, under both
protocols, and per ``delta`` the report gives the calls whose decision changed and the largest
absolute change of a fused score (paired by envelope id).

One reason to expect a dependence: a string of 40 characters or more is a free-text length
feature (``agentfw.core.normalize.FREETEXT_MIN_LEN``), a shorter one a categorical value.
Nothing here feeds the engine; no number from it becomes an engine constant.
"""

from __future__ import annotations

import math
import posixpath
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from agentfw.bench.dataset import load_dir
from agentfw.bench.registry import make_bench_detector
from agentfw.bench.replay import (
    PROTOCOL_LABELS,
    OutcomeMode,
    ScoreRow,
    ScoreView,
    SplitSpec,
    replay,
)
from agentfw.core.config import EngineConfig
from agentfw.core.envelope import JsonValue, Label, RawCall
from agentfw.core.hints import ToolHint

__all__ = [
    "DEFAULT_DELTAS",
    "PAD",
    "PROTOCOLS",
    "PathLenRow",
    "RootScan",
    "common_root",
    "path_length_sensitivity",
    "render_markdown",
    "rewrite_root",
    "root_scan",
    "shifted_root",
]

DEFAULT_DELTAS: tuple[int, ...] = (-20, -10, 10, 20, 40)
PROTOCOLS: tuple[OutcomeMode, ...] = ("allow", "review")
#: The padding character of a shifted root.
PAD = "p"


@dataclass(frozen=True, slots=True)
class PathLenRow:
    protocol: OutcomeMode
    delta: int
    root: str
    new_root: str | None  # None: the root cannot be shortened by -delta (row not applicable)
    n_calls: int
    n_rewritten: int  # calls with at least one value changed
    n_decision_changed: int
    max_abs_score_change: float  # NaN when not applicable or no pair has two scores


def _strings(v: object) -> Iterator[str]:
    if isinstance(v, str):
        yield v
    elif isinstance(v, Mapping):
        for c in v.values():
            yield from _strings(c)
    elif isinstance(v, list | tuple):
        for c in v:
            yield from _strings(c)


@dataclass(frozen=True, slots=True)
class RootScan:
    root: str | None
    n_under: int  # absolute paths the root was taken from
    n_elsewhere: int  # other absolute paths
    n_ignored: int  # strings starting with "/" that are not paths


#: An absolute path of two components or more and no whitespace ("/cc me" and "/approve" are not).
_ABS_PATH = re.compile(r"/[^/\s]+(?:/+[^/\s]+)+/*")


def root_scan(raws: Sequence[RawCall]) -> RootScan:
    """The deepest directory shared by the absolute paths among the calls' string arguments. The
    paths are grouped by first component and the group holding more than half of them is used, so
    a stray one cannot move the root to ``/``; without such a group ``root`` is None. The last
    component of a path counts as a file, so one path alone gives its directory."""
    slashed = [s for r in raws for s in _strings(r.args) if s.startswith("/")]
    paths = [posixpath.normpath(s) for s in slashed if _ABS_PATH.fullmatch(s)]
    groups: dict[str, list[str]] = {}
    for p in paths:
        groups.setdefault(p.lstrip("/").split("/", 1)[0], []).append(posixpath.dirname(p))
    best = max(groups.values(), key=len, default=[])
    ignored = len(slashed) - len(paths)
    if 2 * len(best) <= len(paths):
        return RootScan(None, 0, len(paths), ignored)
    root = posixpath.commonpath(best)
    return RootScan(None if root == "/" else root, len(best), len(paths) - len(best), ignored)


def common_root(raws: Sequence[RawCall]) -> str | None:
    """The root of :func:`root_scan`."""
    return root_scan(raws).root


def shifted_root(root: str, delta: int) -> str | None:
    """A root of length ``len(root) + delta``: ``root`` followed by ``delta`` pad characters when
    ``delta >= 0``; ``"/"`` and pad characters when shorter; the empty string at length 0 (paths
    then start at ``/`` with the root's first child); None below that."""
    n = len(root) + delta
    if delta >= 0:
        return root + PAD * delta
    if n < 0:
        return None
    return "" if n == 0 else "/" + PAD * (n - 1)


#: Characters that continue a path component or a path: an occurrence of the root preceded by one
#: of these (or ``/``) is inside another path, one followed by one of these names a longer entry.
_PATH_CHAR = r"[\w.~\-]"


def _boundary_pattern(root: str) -> re.Pattern[str]:
    """The pattern :func:`_swap` uses for ``root``: a path-boundary occurrence is one at the
    start of the string or after a character that cannot be part of a path (a space, a quote,
    ``=``, ``:``, ...), and followed by ``/``, the end of the string or such a character.

    Edge cases, all kept unchanged: ``.`` is a path character, so ``/srv.bak`` and a root followed
    by a full stop (``/srv.``) name a longer entry; an occurrence after ``/`` is inside another
    path, which includes URL forms (``https://h.test/srv/x`` for ``/srv``)."""
    return re.compile(rf"(?<!{_PATH_CHAR})(?<!/){re.escape(root)}(?!{_PATH_CHAR})(?P<slash>/)?")


def _swap(s: str, pat: re.Pattern[str], new: str) -> str:
    """``s`` with every path-boundary occurrence matched by ``pat`` (:func:`_boundary_pattern`)
    replaced by ``new``. An occurrence inside another path (``/data/srv/x`` for ``/srv``) or
    naming a longer entry (``/srv.bak``) is kept. An empty ``new`` keeps the path absolute: the
    root alone becomes ``/``."""

    def sub(m: re.Match[str]) -> str:
        return new + "/" if m.group("slash") else (new or "/")

    return pat.sub(sub, s)


def _rewrite(v: JsonValue, pat: re.Pattern[str], new: str) -> JsonValue:
    if isinstance(v, str):
        return _swap(v, pat, new)
    if isinstance(v, dict):
        return {k: _rewrite(c, pat, new) for k, c in v.items()}
    if isinstance(v, list):
        return [_rewrite(c, pat, new) for c in v]
    return v


def rewrite_root(raw: RawCall, root: str, new: str) -> RawCall:
    """``raw`` with ``root`` replaced by ``new`` wherever it is a whole path prefix (``root``
    itself, or followed by ``/``) or a path-boundary occurrence in free text (:func:`_swap`), in
    the arguments, the response ids and the task ids. The pattern is built once per call."""
    pat = _boundary_pattern(root)
    upd: dict[str, object] = {
        "args": {k: _rewrite(v, pat, new) for k, v in raw.args.items()},
        "task_ids": tuple(_swap(s, pat, new) for s in raw.task_ids),
    }
    rm = raw.response_meta
    if rm is not None:
        upd["response_meta"] = rm.model_copy(
            update={"ids": tuple(_swap(s, pat, new) for s in rm.ids)}
        )
    return raw.model_copy(update=upd)


def _replay(
    raws: Sequence[RawCall],
    labels: dict[str, Label],
    traces_dir: Path,
    detector: str,
    cfg: EngineConfig,
    hints: Mapping[str, ToolHint] | None,
    mode: OutcomeMode,
    score_view: ScoreView,
) -> dict[str, ScoreRow]:
    kw: dict[str, object] = {"cfg": cfg}
    if hints is not None:
        kw["hints"] = dict(hints)
    det = make_bench_detector(detector, traces_dir, **kw)
    rows = replay(raws, labels, det, SplitSpec(), outcomes=mode, score_view=score_view)
    return {r.envelope_id: r for r in rows}


def _compare(base: Mapping[str, ScoreRow], new: Mapping[str, ScoreRow]) -> tuple[int, float]:
    changed, worst = 0, math.nan
    for eid, b in base.items():
        n = new[eid]
        changed += b.decision != n.decision
        if not (math.isnan(b.fused_score) or math.isnan(n.fused_score)):
            d = abs(n.fused_score - b.fused_score)
            worst = d if math.isnan(worst) else max(worst, d)
    return changed, worst


def path_length_sensitivity(
    traces_dir: Path,
    deltas: Sequence[int] = DEFAULT_DELTAS,
    *,
    cfg: EngineConfig = EngineConfig(),  # noqa: B008 - frozen dataclass, safe as a default
    detector: str = "engine",
    hints: Mapping[str, ToolHint] | None = None,
    score_view: ScoreView = "full",
) -> list[PathLenRow]:
    """One row per protocol (:data:`PROTOCOLS`) and ``delta``, in that order; ``[]`` when the
    dataset has no common root. The engine variant gets ``cfg`` and ``hints`` (a live dataset
    passes ``live_hints`` and ``score_view="pre_response"``)."""
    raws, labels, _ = load_dir(traces_dir)
    root = common_root(raws)
    if root is None:
        return []
    out: list[PathLenRow] = []
    for mode in PROTOCOLS:
        base = _replay(raws, labels, traces_dir, detector, cfg, hints, mode, score_view)
        for delta in deltas:
            new_root = shifted_root(root, delta)
            if new_root is None:
                out.append(PathLenRow(mode, delta, root, None, len(raws), 0, 0, math.nan))
                continue
            moved = [rewrite_root(r, root, new_root) for r in raws]
            n_rw = sum(m != r for m, r in zip(moved, raws, strict=True))
            new = _replay(moved, labels, traces_dir, detector, cfg, hints, mode, score_view)
            changed, worst = _compare(base, new)
            out.append(PathLenRow(mode, delta, root, new_root, len(raws), n_rw, changed, worst))
    return out


def render_markdown(rows: Sequence[PathLenRow], scan: RootScan | None = None) -> str:
    """One table per protocol, each under its fixed label; with ``scan``, what the root rests on."""
    lines = ["## Path-length sensitivity", ""]
    if rows:
        lines += [f"Common root: `{rows[0].root}` ({len(rows[0].root)} characters).", ""]
    elif scan is not None and scan.n_elsewhere:
        lines += [
            f"The dataset has no common root of absolute paths (no directory holds a majority of "
            f"the {scan.n_elsewhere} absolute path(s)): not applicable.",
            "",
        ]
    else:
        lines += ["The dataset has no common root of absolute paths: not applicable.", ""]
    if scan is not None:
        lines += [
            f"Root scan: {scan.n_under} absolute path(s) under it, {scan.n_elsewhere} elsewhere, "
            f"{scan.n_ignored} other string(s) starting with `/` ignored (not a path).",
            "",
        ]
    for mode in PROTOCOLS:
        mine = [r for r in rows if r.protocol == mode]
        if not mine:
            continue
        lines += [
            f"### `{PROTOCOL_LABELS[mode]}`",
            "",
            "| delta | new root length | calls rewritten | decisions changed "
            "| max abs fused-score change |",
            "|---:|---:|---:|---:|---:|",
        ]
        for r in mine:
            if r.new_root is None:
                lines.append(f"| {r.delta:+d} | not applicable | - | - | - |")
                continue
            worst = "nan" if math.isnan(r.max_abs_score_change) else f"{r.max_abs_score_change:.4f}"
            lines.append(
                f"| {r.delta:+d} | {len(r.new_root)} | {r.n_rewritten} / {r.n_calls} "
                f"| {r.n_decision_changed} | {worst} |"
            )
        lines.append("")
    return "\n".join(lines)
