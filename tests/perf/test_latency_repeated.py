"""Repeated-pass latency (diagnostic). The spec §6.11 criterion stays the single-pass tests in
``tests/perf/test_latency.py``; these numbers are the noise band around them."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from agentfw.bench.dataset import live_hints
from agentfw.bench.latency import (
    DIAGNOSTIC_LINE,
    PROFILES,
    SYNTH_HINTS,
    Pair,
    engine_factory,
    field_counts,
    measure,
    pairs_from_dataset,
    render,
)
from agentfw.core.normalize import SessionTracker
from tests.perf.test_latency import N_SCORED, N_WARM, P99_BUDGET_US, _stream

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("AFW_SKIP_PERF") == "1", reason="AFW_SKIP_PERF=1 set"),
]

FAKE60 = Path(__file__).resolve().parents[1] / "tier2" / "data" / "fake60"
PASSES = 5
TILE_TO = 15_000


def _synthetic() -> list[Pair]:
    stream = _stream(N_WARM + N_SCORED, 0, np.random.default_rng(0), SessionTracker())
    return [(e, e) for e in stream]


@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_score_worst_pass_p99_under_budget_on_the_synthetic_stream(profile: str) -> None:
    pairs = _synthetic()
    make = engine_factory(profile, SYNTH_HINTS)
    rep = measure(make, pairs, n_warm=N_WARM, n_timed=N_SCORED, passes=PASSES, config=profile)
    upd = measure(
        make, pairs, n_warm=N_WARM, n_timed=N_SCORED, passes=PASSES, what="update", config=profile
    )
    print(render(rep))
    print(render(upd))  # update is measured and printed, not asserted
    if not rep.idle:
        pytest.skip(
            f"machine not idle: load {rep.load1_before:.2f} before the score passes "
            f"(score p99 max {rep.max_p99:.1f} us, not asserted)"
        )
    assert rep.max_p99 < P99_BUDGET_US, render(rep)


@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_fake60_tiled_is_warm_and_its_numbers_are_printed(profile: str) -> None:
    pairs = pairs_from_dataset(FAKE60, tile_to=TILE_TO)
    assert len(pairs) >= TILE_TO
    make = engine_factory(profile, live_hints(FAKE60))
    n_timed = len(pairs) - N_WARM
    cfg = f"{profile} fake60"
    rep = measure(make, pairs, n_warm=N_WARM, n_timed=n_timed, passes=PASSES, config=cfg)
    upd = measure(
        make, pairs, n_warm=N_WARM, n_timed=n_timed, passes=PASSES, what="update", config=cfg
    )
    dist: Counter[int] = field_counts(pairs[N_WARM:])
    print(render(rep))
    print(render(upd))
    print(f"field counts (flat_args + derived) of the timed calls: {sorted(dist.items())}")
    assert DIAGNOSTIC_LINE in render(rep)
    assert rep.warm_share >= 0.9, rep.warm_share
