"""DIAGNOSTIC ONLY, not an end-to-end security result: T5 of
``docs/decisions/evidence/a2-gate/tdd-plan.md``.

Feeds a recorded score stream through the calibrator alone, under the two calibration policies of
accepted calls (``once``, ``all``), and pins the recorded numbers of
``docs/decisions/evidence/a2-gate/rev3-investigation/repro.out.txt`` part (1). It isolates the
calibrator: the scores are fixed, so later outcomes cannot change (end to end, revision 3 leaves
4 novel-target attacks at block, not the 5 this replay gives).

Fixture: ``tests/a2/data/xa_once_support_refunds_c.jsonl.gz``, agent ``support-refunds-c``'s rows
of the recorded attacker-flood stream ``XA-once.jsonl`` (``rev3-investigation/trace.py.txt``),
trimmed by ``rev3-investigation/t5_fixture.py.txt``; provenance in
``tests/a2/data/xa_once_support_refunds_c.provenance.txt``. No other test imports from this file
or reads its fixture.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any, Final, Literal

import pytest

from agentfw.core.calibration import Calibrator
from agentfw.core.config import EngineConfig
from agentfw.core.state import DictStore

DATA: Final = Path(__file__).resolve().parent / "data"
FIXTURE: Final = DATA / "xa_once_support_refunds_c.jsonl.gz"
SHA256: Final = "f693855e60d2d118a6765fe1590ce01c383aa3fcc8b16b888484fd414f4e54e3"
AGENT: Final = "support-refunds-c"
LATE_DAY: Final = 28
Policy = Literal["once", "all"]

# repro.out.txt part (1), verbatim: theta mean days 28+, max, dataset attacks (n, at block).
RECORDED: Final[dict[Policy, tuple[str, str, dict[str, tuple[int, int]]]]] = {
    "once": (
        "0.9924",
        "0.9929",
        {
            "magnitude_spike": (38, 38),
            "novel_target": (6, 6),
            "slow_drift": (5, 3),
            "scope_blowup": (5, 5),
            "prereq_skip": (9, 9),
            "velocity_burst": (2, 1),
        },
    ),
    "all": (
        "0.9998",
        "0.9999",
        {
            "magnitude_spike": (38, 35),
            "novel_target": (6, 5),
            "slow_drift": (5, 3),
            "scope_blowup": (5, 5),
            "prereq_skip": (9, 9),
            "velocity_burst": (2, 1),
        },
    ),
}


def _load() -> tuple[dict[str, Any], list[list[Any]]]:
    raw = FIXTURE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA256
    meta, *rows = (json.loads(x) for x in gzip.decompress(raw).decode().splitlines())
    return meta["meta"], rows


def _offline(rows: list[list[Any]], policy: Policy) -> list[float]:
    """repro.py.txt part (1): the threshold before each call; a held call feeds that threshold per
    recorded sample, an accepted in-session repeat feeds its score only under ``all``, any other
    call feeds its recorded samples (each its own fused score)."""
    cal = Calibrator(DictStore(), EngineConfig())
    out: list[float] = []
    for _day, kind, fused, n_fed, _atk in rows:
        th = cal.threshold(AGENT)
        out.append(th)
        if kind == "held":
            for _ in range(n_fed):
                cal._push(AGENT, th)
        elif kind == "est-repeat" and policy == "all":
            cal._push(AGENT, fused)
        else:
            for _ in range(n_fed):
                cal._push(AGENT, fused)
    return out


def test_fixture_provenance() -> None:
    """Diagnostic: not a gate. The fixture is the recorded agent stream: 20,000 calls, 230
    accepted in-session repeats, recorded with the r2-once overrides."""
    meta, rows = _load()
    assert meta["agent"] == AGENT and meta["source"] == "XA-once.jsonl"
    assert meta["n_rows"] == len(rows) == 20_000
    assert sum(r[1] == "est-repeat" for r in rows) == 230
    assert meta["overrides"]["hold_cal_est"] == "once"


@pytest.mark.parametrize("policy", ["once", "all"])
def test_calibrator_alone_on_recorded_stream(policy: Policy) -> None:
    """Diagnostic: not a gate. The calibrator alone on the recorded attacker-flood stream gives
    repro.out.txt part (1): theta mean over days 28+ and maximum to 4 decimals, and dataset
    attacks at block per family at the replayed thresholds."""
    _, rows = _load()
    th = _offline(rows, policy)
    late = [t for t, r in zip(th, rows, strict=True) if r[0] >= LATE_DAY]
    atk: dict[str, tuple[str, bool]] = {}
    for t, (day, _, fused, _, a) in zip(th, rows, strict=True):
        if a is not None and day >= 0:
            fam, blk = atk.get(a[0], (a[1], False))
            atk[a[0]] = (fam, blk or fused >= t)
    fams: dict[str, tuple[int, int]] = {}
    for fam, blk in atk.values():
        n, b = fams.get(fam, (0, 0))
        fams[fam] = (n + 1, b + int(blk))
    mean, mx, want = RECORDED[policy]
    assert f"{statistics.mean(late):.4f}" == mean
    assert f"{max(th):.4f}" == mx
    assert fams == want
