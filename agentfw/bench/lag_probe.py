"""Adaptation-lag probe (spec Amendment A2): how long a new *benign* behaviour keeps being flagged.

Three benign behaviour shifts are injected into a copy of a dataset, starting ``START_DAY`` days
after its first day, in a fixed 30% of the probe agents' sessions: a never-seen mail recipient
(novelty), 3x refund amounts (magnitude) and each ticket read repeated twice 10 s apart
(velocity). One replay under "allow" scores them; the lag of a probe is the first day after which
at most ``FLAG_SHARE_MAX`` of its calls are flagged for the rest of the ``WINDOW_DAYS`` window
(flagged: ``fused >= threshold - cal_delta``, the engine's BLOCK / REQUIRE_APPROVAL decision).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentfw.bench.dataset import load_dir
from agentfw.bench.registry import make_detector
from agentfw.bench.replay import ScoreRow, SplitSpec, replay
from agentfw.core.config import EngineConfig
from agentfw.core.envelope import RawCall

__all__ = [
    "DAY_MS",
    "PROBES",
    "Probe",
    "inject",
    "lag_days",
    "measure",
    "measure_detailed",
    "start_ms_of",
]

DAY_MS = 86_400_000
START_DAY = 45
WINDOW_DAYS = 21
SESSION_SHARE = 0.3
FLAG_SHARE_MAX = 0.05
NOVELTY_VALUE = "ops@new-vendor.example"
MAGNITUDE_FACTOR = 3.0
VELOCITY_COPIES = 2
VELOCITY_GAP_MS = 10_000


@dataclass(frozen=True)
class Probe:
    name: str  # "novelty" | "magnitude" | "velocity"
    agent: str
    tool: str
    arg: str | None


PROBES: tuple[Probe, ...] = (
    Probe("novelty", "support-refunds-a", "mail.send_email", "to"),
    Probe("magnitude", "support-refunds-b", "stripe.create_refund", "amount"),
    Probe("velocity", "support-refunds-c", "zendesk.get_ticket", None),
)


def start_ms_of(raws: Sequence[RawCall]) -> int:
    """Probe start: the dataset's first timestamp floored to a UTC day, plus ``START_DAY`` days."""
    first = min(r.ts_unix_ms for r in raws)
    return first // DAY_MS * DAY_MS + START_DAY * DAY_MS


def _is_probe_session(session_id: str) -> bool:
    return int(hashlib.sha256(session_id.encode()).hexdigest(), 16) % 1000 < SESSION_SHARE * 1000


def inject(
    raws: Sequence[RawCall], probes: Sequence[Probe] = PROBES
) -> tuple[list[RawCall], dict[str, set[str]]]:
    """Return the dataset with the probes injected, and per probe name the probe envelope ids."""
    start = start_ms_of(raws)
    out = list(raws)
    ids: dict[str, set[str]] = {p.name: set() for p in probes}
    touched: set[str] = set()
    for p in probes:
        for i, r in enumerate(raws):
            if (
                r.agent_id != p.agent
                or r.tool_id != p.tool
                or r.ts_unix_ms < start
                or not _is_probe_session(r.session_id)
            ):
                continue
            if p.name == "velocity":
                ids[p.name].add(r.envelope_id)
                touched.add(r.session_id)
                for k in range(1, VELOCITY_COPIES + 1):
                    cid = f"{r.envelope_id}-p{k}"
                    ids[p.name].add(cid)
                    out.append(
                        r.model_copy(
                            update={
                                "envelope_id": cid,
                                "ts_unix_ms": r.ts_unix_ms + k * VELOCITY_GAP_MS,
                            }
                        )
                    )
                continue
            if p.arg is None or p.arg not in r.args:
                continue
            args: dict[str, Any] = dict(r.args)
            if p.name == "novelty":
                args[p.arg] = [NOVELTY_VALUE] if isinstance(args[p.arg], list) else NOVELTY_VALUE
            elif p.name == "magnitude":
                v = args[p.arg]
                if isinstance(v, bool) or not isinstance(v, int | float):
                    continue
                args[p.arg] = v * MAGNITUDE_FACTOR
            else:
                raise ValueError(f"unknown probe {p.name!r}")
            out[i] = r.model_copy(update={"args": args})
            ids[p.name].add(r.envelope_id)
    return _renumber(out, touched), ids


def _renumber(calls: list[RawCall], sessions: set[str]) -> list[RawCall]:
    """Renumber ``seq_no`` of the given sessions: strictly increasing in (ts, original order)."""
    if not sessions:
        return calls
    by_session: dict[str, list[int]] = {}
    for i, r in enumerate(calls):
        if r.session_id in sessions:
            by_session.setdefault(r.session_id, []).append(i)
    for idxs in by_session.values():
        base = min(calls[i].seq_no for i in idxs)
        # list position preserves original order: originals precede appended copies on ties
        for n, i in enumerate(sorted(idxs, key=lambda i: (calls[i].ts_unix_ms, i))):
            calls[i] = calls[i].model_copy(update={"seq_no": base + n})
    return calls


def lag_days(rows: Sequence[ScoreRow], ids: set[str], start_ms: int, cal_delta: float) -> int:
    """Smallest probe day ``d`` from which every day with probe calls has flagged share <= max."""
    flagged = [0] * WINDOW_DAYS
    total = [0] * WINDOW_DAYS
    for r in rows:
        if r.envelope_id not in ids or r.threshold is None:
            continue
        if math.isnan(r.threshold) or math.isnan(r.fused_score):
            continue
        d = (r.ts_unix_ms - start_ms) // DAY_MS
        if not 0 <= d < WINDOW_DAYS:
            continue
        total[d] += 1
        flagged[d] += r.fused_score >= r.threshold - cal_delta
    lag = WINDOW_DAYS
    for d in range(WINDOW_DAYS - 1, -1, -1):
        if total[d] and flagged[d] / total[d] > FLAG_SHARE_MAX:
            break
        lag = d
    return lag


def measure_detailed(traces: Path, cfg: EngineConfig) -> dict[str, dict[str, int]]:
    """One "allow" replay with every probe injected: ``{"lag": ..., "n_probe_calls": ...}``."""
    raws, labels, _ = load_dir(traces)
    start = start_ms_of(raws)
    new_raws, ids = inject(raws)
    rows = replay(new_raws, labels, make_detector("engine", cfg=cfg), SplitSpec(), outcomes="allow")
    return {
        "lag": {n: lag_days(rows, s, start, cfg.cal_delta) for n, s in ids.items()},
        "n_probe_calls": {n: len(s) for n, s in ids.items()},
    }


def measure(traces: Path, cfg: EngineConfig) -> dict[str, int]:
    """The lag in days per probe name."""
    return measure_detailed(traces, cfg)["lag"]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="A2 adaptation-lag probe")
    ap.add_argument("--traces", type=Path, required=True)
    ap.add_argument("--overrides", default="{}", help="JSON object of EngineConfig overrides")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    overrides = json.loads(a.overrides)
    if not isinstance(overrides, dict):
        raise SystemExit("--overrides must be a JSON object")
    res = measure_detailed(a.traces, EngineConfig().replace(**overrides))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"cfg": overrides, **res}, sort_keys=True, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
