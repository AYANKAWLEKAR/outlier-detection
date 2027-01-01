"""``python -m agentfw.tier2.triage`` (Task 4.3). Measurement only.

    python -m agentfw.tier2.triage {decompose,saturation,signals,matrix,all} --traces DIR --out DIR
        [--live] [--configs a,b]

``decompose`` writes ``decompose.md`` (Task 4.1), ``saturation`` ``saturation.md``, ``signals``
``signals.md`` (the unlearned-signal table of all attacks on both parts of the time split, with each
agent's benign base rates, then of the attacks missed under allow-all, then the path-length
sensitivity, or ``not applicable`` without a common path root; Task 4.2), ``matrix`` ``matrix.md``
and ``matrix.json`` (:mod:`agentfw.tier2.triage.matrix`), ``all`` all five. The single-configuration
instruments replay the default engine (``engine-vital``, ``live_hints`` and the ``pre_response``
view with ``--live``; ``engine``, the bench's hints and the ``full`` view otherwise). ``--configs``
picks matrix rows (configuration names and ``isolation_forest``; default all of them). The
``llm_judge`` row needs a live judge model and is not run from this CLI. Every Markdown file names
both fixed protocol labels, the score view and the dataset's attack rates.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import orjson

from agentfw.bench.dataset import dataset_id, live_hints, load_dir
from agentfw.bench.replay import PROTOCOL_LABELS, ScoreView
from agentfw.core.hints import ToolHint
from agentfw.tier2.triage import decompose as dmod
from agentfw.tier2.triage import matrix as mmod
from agentfw.tier2.triage import pathlen as pmod
from agentfw.tier2.triage import saturation as smod
from agentfw.tier2.triage import signals as gmod

__all__ = ["ALL_FILES", "COMMANDS", "main"]

COMMANDS = ("decompose", "saturation", "signals", "matrix", "all")
#: What ``all`` writes.
ALL_FILES = ("decompose.md", "saturation.md", "signals.md", "matrix.md", "matrix.json")
#: Decomposition classes counted as missed by the signal table.
_MISSED = frozenset({"threshold", "detector_state", "unseparated"})


class _Ctx:
    def __init__(self, traces: Path, live: bool) -> None:
        self.traces = traces
        self.live = live
        self.view: ScoreView = "pre_response" if live else "full"
        self.detector = "engine-vital" if live else "engine"
        self.hints: dict[str, ToolHint] | None = live_hints(traces) if live else None
        self.rates = mmod.attack_rates(traces)
        self._decomposed: list[dmod.MissRow] | None = None

    def header(self, title: str) -> str:
        kind = "live (packaged) dataset" if self.live else "synthetic dataset"
        return "\n".join(
            [
                f"# Tier-2 triage: {title} on `{self.traces}`",
                "",
                f"Dataset `{dataset_id(self.traces)}` ({kind}). Score view: `{self.view}`. "
                f"Single-configuration instruments replay `{self.detector}` with the default "
                "configuration.",
                "",
                f"Protocols (fixed labels, always shown together): `{PROTOCOL_LABELS['allow']}`; "
                f"`{PROTOCOL_LABELS['review']}`.",
                "",
                mmod.render_rates(self.rates),
                "",
                "Measurement only: nothing here changes the engine, and no number here becomes an "
                "engine constant.",
                "",
                "",
            ]
        )

    def decomposed(self) -> list[dmod.MissRow]:
        if self._decomposed is None:
            self._decomposed = dmod.decompose(
                self.traces, detector=self.detector, hints=self.hints, score_view=self.view
            )
        return self._decomposed


def _decompose(c: _Ctx) -> dict[str, str | bytes]:
    return {"decompose.md": c.header("miss decomposition") + dmod.render_markdown(c.decomposed())}


def _saturation(c: _Ctx) -> dict[str, str | bytes]:
    by = smod.saturation(c.traces, detector=c.detector, hints=c.hints, score_view=c.view)
    return {"saturation.md": c.header("threshold saturation") + smod.render_markdown(by)}


def _signals(c: _Ctx) -> dict[str, str | bytes]:
    missed = {r.attack_id for r in c.decomposed() if r.cls in _MISSED}
    recs = gmod.signal_records(c.traces)
    n_hints = len(live_hints(c.traces))
    intro = (
        f"Hints: the tools' declared hints (`live_hints` of the dataset's `schemas.jsonl`): "
        f"{n_hints} tool(s)"
        + ("." if n_hints else "; without them the hint signals are 0 on every row.")
        + "\n\n"
    )
    whole = gmod.render_markdown(
        gmod.table_of(recs, part="train"),
        gmod.table_of(recs, part="test"),
        title="Unlearned signals: all attacks",
        rates={
            "train": gmod.base_rates(recs, part="train"),
            "test": gmod.base_rates(recs, part="test"),
        },
    )
    only = gmod.render_missed(
        gmod.table_of(recs, missed, part="train"),
        gmod.table_of(recs, missed, part="test"),
        n_missed=len(missed),
        label=PROTOCOL_LABELS["allow"],
    )
    plen = pmod.path_length_sensitivity(
        c.traces, detector=c.detector, hints=c.hints, score_view=c.view
    )
    scan = pmod.root_scan(load_dir(c.traces)[0])
    body = intro + whole + "\n" + only + "\n" + pmod.render_markdown(plen, scan)
    return {"signals.md": c.header("unlearned signals") + body}


def _matrix(c: _Ctx, names: Sequence[str]) -> dict[str, str | bytes]:
    cells = mmod.run_matrix(
        c.traces, names, score_view=c.view, live=c.live, latency=mmod.DEFAULT_LATENCY
    )
    dropped = [n for n in names if n not in cells]
    md = c.header("configuration matrix") + mmod.render_matrix(
        cells, live=c.live, score_view=c.view, rates=c.rates, dropped=dropped
    )
    payload: dict[str, Any] = {
        "note": mmod.TRIAGE_NOTE,
        "traces": str(c.traces),
        "dataset_id": dataset_id(c.traces),
        "live": c.live,
        "score_view": c.view,
        "labels": {m: PROTOCOL_LABELS[m] for m in mmod.PROTOCOLS},
        "dropped": dropped,
        "rates": c.rates,
        # data, not a rendered summary: every number, the magnitude cells included
        "cells": mmod.cells_to_data(cells),
    }
    return {"matrix.md": md, "matrix.json": orjson.dumps(payload, option=orjson.OPT_INDENT_2)}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m agentfw.tier2.triage")
    p.add_argument("command", choices=COMMANDS)
    p.add_argument("--traces", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--live",
        action="store_true",
        help="a packaged live dataset: engine-vital, live_hints, the pre_response view and the "
        "live-data rendering",
    )
    p.add_argument("--configs", default=None, help="matrix rows, comma-separated")
    a = p.parse_args(argv)
    names = mmod.default_names()
    if a.configs is not None:
        names = [n.strip() for n in a.configs.split(",") if n.strip()]
        allowed = set(mmod.default_names())
        bad = [n for n in names if n not in allowed]
        if bad:
            extra = " (llm_judge needs a live judge model; not run from this CLI)"
            p.error(
                f"--configs: unknown {bad}; known: {sorted(allowed)}"
                + (extra if "llm_judge" in bad else "")
            )
        if problem := mmod.missing_reference(names):
            p.error(f"--configs: {problem}")
    c = _Ctx(a.traces, a.live)
    files: dict[str, str | bytes] = {}
    cmd = a.command
    if cmd in ("decompose", "all"):
        files |= _decompose(c)
    if cmd in ("saturation", "all"):
        files |= _saturation(c)
    if cmd in ("signals", "all"):
        files |= _signals(c)
    if cmd in ("matrix", "all"):
        files |= _matrix(c, names)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = a.out / name
        if isinstance(data, bytes):
            path.write_bytes(data)
        else:
            path.write_text(data)
    if cmd == "all":
        sys.stdout.write("".join(f"wrote {a.out / n}\n" for n in files))
    else:
        md = next(v for k, v in files.items() if k.endswith(".md"))
        assert isinstance(md, str)
        sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
