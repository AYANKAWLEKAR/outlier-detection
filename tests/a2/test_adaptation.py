"""Adaptation lag of A2 hold mode, end to end: T4 of
``docs/decisions/evidence/a2-gate/tdd-plan.md`` (seed 0 only, unchanged protocol).

Full SW1 seed-0 dataset with the lag probes exactly as ``agentfw.bench.lag_probe`` defines them
(probe start day 45, 21-day window, statistic R10; nothing re-tuned), via
``lag_probe.measure_detailed``. Candidates are replayed under spec §5.2 allow-all. The limit is
the one ``docs/decisions/evidence/a2-gate/grid.py`` applies: its ``lag_reference`` (the default
``EngineConfig()`` replayed under the oracle-reviewer approval loop (labels act as a perfect human
reviewer → optimistic)) and its ``lag_limits`` (3 days, or the reference lag + 3).

This adaptation test shares no assertion helper with the security tests
(``tests/a2/test_poisoning.py``); the dataset fixture is the only common piece.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import pytest

from agentfw.bench import lag_probe as lp
from agentfw.core.config import EngineConfig
from tests.a2.candidates import CANDIDATES

pytestmark = pytest.mark.slow

PLAN: Final = "docs/decisions/evidence/a2-gate/tdd-plan.md"
GRID: Final = Path(__file__).resolve().parents[2] / "docs/decisions/evidence/a2-gate/grid.py"
PROBES: Final = ("novelty", "magnitude", "velocity")
GRID_REVISION: Final = 3  # revision 3's lag reference (ruling R12: a1-review)
# Seed 0, measured by the reference (rev3-investigation/README.md section 1): lag 0 / 0 / 9.
REFERENCE_LAG: Final = {"novelty": 0, "magnitude": 0, "velocity": 9}
REFERENCE_LIMIT: Final = {"novelty": 3, "magnitude": 3, "velocity": 12}
T4_CANDIDATES: Final = ("frozen", "r2-once", "rev3")


def _grid() -> ModuleType:
    spec = importlib.util.spec_from_file_location("a2_grid_t4", GRID)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _grid()


@pytest.fixture(scope="session")
def lag_runs(sw1_seed0: Path) -> Iterator[Callable[[str], dict[str, dict[str, Any]]]]:
    """``measure_detailed`` per run name ("reference" or a candidate), computed once per session.
    One full seed-0 replay each."""
    cache: dict[str, dict[str, dict[str, Any]]] = {}

    def get(name: str) -> dict[str, dict[str, Any]]:
        if name not in cache:
            if name == "reference":
                assert G.lag_reference(GRID_REVISION) == "a1-review"
                mode = G._outcomes(G.lag_reference(GRID_REVISION))
                assert mode == "review"
                cache[name] = lp.measure_detailed(sw1_seed0, EngineConfig(), mode)
            else:
                cache[name] = lp.measure_detailed(sw1_seed0, CANDIDATES[name], "allow")
        return cache[name]

    yield get


def test_lag_reference_protocol(lag_runs: Callable[[str], dict[str, dict[str, Any]]]) -> None:
    """Enforces: existing E8 (as amended, Q2): the limit's reference is unchanged. The default
    engine under the oracle-reviewer approval loop (labels act as a perfect human reviewer →
    optimistic) lags 0 / 0 / 9 days on seed 0 (novelty / magnitude / velocity), so the limits are
    3 / 3 / 12 days."""
    ref = lag_runs("reference")
    lag = {p: int(ref[p]["lag"]) for p in PROBES}
    assert lag == REFERENCE_LAG
    assert G.lag_limits(lag) == REFERENCE_LIMIT


# Measured red on seed 0 (task 11, every parameter first run unmarked): strict expected failures
# on that parameter only, the convention of tests/acceptance/test_tier1_exit.py.
_RED: Final[dict[tuple[str, str], str]] = {
    ("frozen", "velocity"): "lag 21 days = not recovered in the 21-day window, limit 12",
    ("r2-once", "velocity"): "lag 18 days, limit 12",
    ("rev3", "velocity"): "lag 15 days, limit 12",
}


# What each lag_probe probe injects (agentfw/bench/lag_probe.py PROBES).
_SHAPE: Final = {
    "novelty": "new value",
    "magnitude": "amount",
    "velocity": "call-rate",
}


def _param(candidate: str, probe: str) -> Any:
    why = _RED.get((candidate, probe))
    marks = (
        []
        if why is None
        else [
            pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=f"T4 red for candidate {candidate} on the {probe} ({_SHAPE[probe]}) "
                f"probe, SW1 seed 0 under spec §5.2 allow-all: {why}; see {PLAN}",
            )
        ]
    )
    return pytest.param(candidate, probe, id=f"{candidate}-{probe}", marks=marks)


T4_PARAMS = [_param(c, p) for c in T4_CANDIDATES for p in PROBES]


@pytest.mark.parametrize(("candidate", "probe"), T4_PARAMS)
def test_t4_adaptation_within_limit(
    lag_runs: Callable[[str], dict[str, dict[str, Any]]], candidate: str, probe: str
) -> None:
    """Enforces: existing E8 (as amended, Q2). T4: under spec §5.2 allow-all the candidate's lag
    on the probe is at most the limit; a probe that does not recover within the 21-day window
    fails."""
    ref = lag_runs("reference")
    limit = G.lag_limits({p: int(ref[p]["lag"]) for p in PROBES})[probe]
    got = lag_runs(candidate)[probe]
    lag = int(got["lag"])
    msg = (
        f"T4 ({PLAN}): candidate {candidate}, probe {probe}: lag {lag} days "
        f"(R10; {lp.WINDOW_DAYS} = not recovered in the window), limit {limit}; "
        f"per-day probe flagged {got['probe_flagged']} of {got['probe_n']}; "
        f"control share {got['control']['share']:.4f}"
    )
    assert lag < lp.WINDOW_DAYS, msg
    assert lag <= limit, msg
