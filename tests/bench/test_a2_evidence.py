"""Amendment A2's seed-0 grid tooling (``docs/decisions/evidence/a2-gate/grid.py``, ``grid.sh``).

Selection, the lag limit, the fallback, ``merge``'s refusal of an incomplete set and the rendering
are tested on fixture grids; one smoke test replays a tiny generated dataset (no SW1 needed).
"""

from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path
from types import ModuleType
from typing import Any

import orjson
import pytest

from agentfw.bench.ci_regress import CI_DATASET
from agentfw.synth.generate import generate

EVIDENCE = Path(__file__).resolve().parents[2] / "docs/decisions/evidence/a2-gate"


def _grid_mod() -> ModuleType:
    spec = importlib.util.spec_from_file_location("a2_grid", EVIDENCE / "grid.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _grid_mod()


def _pt(
    name: str,
    *,
    fpr: float = 0.01,
    passed: bool = True,
    lag: tuple[int, int, int] = (1, 3, 15),
    min_recall: float = 0.9,
    learn: str = "hold",
) -> dict[str, Any]:
    return {
        "name": name,
        "learn_flagged": learn,
        "passed": passed,
        "benign_fpr": fpr,
        "min_recall": min_recall,
        "lag": dict(zip(("novelty", "magnitude", "velocity"), lag, strict=True)),
    }


def _grid(points: list[dict[str, Any]]) -> dict[str, Any]:
    return {"order": [p["name"] for p in points], "points": {p["name"]: p for p in points}}


A1 = _pt("a1", learn="all", lag=(1, 3, 15))


def test_point_table_is_the_16_point_grid_plus_a1() -> None:
    assert len(G.POINTS) == 17
    names = list(G.POINTS)
    assert names[0] == "hold-skip-w500-s3-d2" and names[15] == "hold-theta-w2000-s5-d3"
    assert names[-1] == "a1"
    want = list(itertools.product(("skip", "theta"), (500, 2000), (3, 5), (2, 3)))
    got = [
        (o["hold_cal"], o["hold_warm_n"], o["hold_min_sessions"], o["hold_min_days"])
        for o in (G.POINTS[n] for n in names[:16])
    ]
    assert got == want
    assert all(G.POINTS[n]["learn_flagged"] == "hold" for n in names[:16])
    assert all(G.POINTS[n]["hold_max_keys"] == 4096 for n in names[:16])
    assert G.POINTS["a1"] == {}


def test_lag_limit_is_3_or_lag_a1_plus_3() -> None:
    lim = G.lag_limits({"novelty": 1, "magnitude": 3, "velocity": 15})
    assert lim == {"novelty": 3, "magnitude": 3, "velocity": 18}
    assert G.lag_limits({"novelty": 4, "magnitude": 0, "velocity": 2})["novelty"] == 7


def test_selection_picks_lowest_benign_fpr_among_eligible() -> None:
    g = _grid(
        [
            A1,
            _pt("p1", fpr=0.012),
            _pt("p2", fpr=0.004),
            _pt("p3", fpr=0.001, passed=False),  # criterion not met
            _pt("p4", fpr=0.002, lag=(1, 3, 19)),  # velocity 19 > 18
        ]
    )
    assert G.select_point(g) == "p2"


def test_selection_uses_a1_plus_3_not_a_fixed_3() -> None:
    g = _grid([A1, _pt("p1", lag=(3, 3, 18))])
    assert G.select_point(g) == "p1"  # velocity 18 = 15 + 3 is within the limit
    g = _grid([A1, _pt("p1", lag=(4, 3, 18))])
    assert G.select_point(g) is None  # novelty 4 > 3


def test_a1_baseline_is_never_selected() -> None:
    a1 = _pt("a1", learn="all", fpr=0.0)
    assert G.select_point(_grid([a1, _pt("p1", fpr=0.01)])) == "p1"


def test_tie_breaks_max_lag_then_grid_order() -> None:
    g = _grid([A1, _pt("p1", lag=(2, 3, 17)), _pt("p2", lag=(1, 3, 16)), _pt("p3", lag=(1, 3, 16))])
    assert G.select_point(g) == "p2"


def test_no_eligible_point_selects_none_and_falls_back() -> None:
    g = _grid(
        [
            A1,
            _pt("p1", fpr=0.03, min_recall=0.99, passed=False),  # FPR above 2 %
            _pt("p2", fpr=0.015, min_recall=0.5, passed=False),
            _pt("p3", fpr=0.02, min_recall=0.7, passed=False),
            _pt("p4", fpr=0.01, min_recall=0.7, passed=False),
            _pt("a1x", learn="all", fpr=0.0, min_recall=1.0, passed=False),
        ]
    )
    assert G.select_point(g) is None
    assert G.fallback_point(g) == "p3"  # best min recall among FPR <= 2 %, first in grid order


def test_fallback_none_when_no_point_has_fpr_within_2_percent() -> None:
    assert G.fallback_point(_grid([A1, _pt("p1", fpr=0.05)])) is None


def _full_points(**over: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out = {}
    for n in G.POINTS:
        p = _pt(n, learn="all" if n == "a1" else "hold")
        p.update(
            overrides=G.POINTS[n],
            control_fpr=0.01,
            cells={
                "magnitude_spike": {
                    "recall": 0.9,
                    "among_reasons_share": 0.8,
                    "n_detected": 9,
                    "n_total": 10,
                }
            },
            hold_stats={"held": 5},
            failures=[],
        )
        out[n] = p
    for n, d in over.items():
        out[n].update(d)
    return out


def _write_points(d: Path, pts: dict[str, dict[str, Any]]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for n, p in pts.items():
        (d / f"{n}.json").write_bytes(orjson.dumps(p))


def test_merge_refuses_an_incomplete_set(tmp_path: Path) -> None:
    pts = _full_points()
    del pts["hold-theta-w2000-s5-d3"]
    _write_points(tmp_path / "cells", pts)
    with pytest.raises(SystemExit, match="hold-theta-w2000-s5-d3"):
        G.merge(tmp_path / "cells", tmp_path / "out")


def test_merge_writes_json_and_md_without_the_forbidden_words(tmp_path: Path) -> None:
    _write_points(tmp_path / "cells", _full_points())
    G.merge(tmp_path / "cells", tmp_path / "out")
    grid = orjson.loads((tmp_path / "out/grid.json").read_bytes())
    assert grid["protocol"] == "spec §5.2 allow-all"
    assert grid["selected"] == "hold-skip-w500-s3-d2"  # all tie: first in grid order
    assert grid["order"] == list(G.POINTS) and set(grid["points"]) == set(G.POINTS)
    assert grid["lag_limit"] == {"novelty": 3, "magnitude": 3, "velocity": 18}
    md = (tmp_path / "out/grid.md").read_text()
    assert "spec §5.2 allow-all" in md
    assert "gate PASS" not in md and "gate pass" not in md.lower()
    assert "criterion met" in md
    for n in G.POINTS:
        assert n in md


def test_merge_with_no_eligible_point_records_the_fallback(tmp_path: Path) -> None:
    over = {n: {"passed": False, "failures": ["recall:x"]} for n in G.POINTS if n != "a1"}
    over["hold-theta-w500-s3-d2"]["min_recall"] = 0.95
    _write_points(tmp_path / "cells", _full_points(**over))
    G.merge(tmp_path / "cells", tmp_path / "out")
    grid = orjson.loads((tmp_path / "out/grid.json").read_bytes())
    assert grid["selected"] is None and grid["fallback"] == "hold-theta-w500-s3-d2"
    assert "criterion not met" in (tmp_path / "out/grid.md").read_text()


def test_grid_sh_is_rerun_safe_and_runs_four_at_a_time() -> None:
    sh = (EVIDENCE / "grid.sh").read_text()
    assert "xargs -P 4" in sh and "--force" in sh and "results/a2-gate/grid" in sh
    assert 'merge "$CELLS"' in sh or "merge" in sh


def test_smoke_point_and_merge_subset_on_a_tiny_dataset(tmp_path: Path) -> None:
    generate(CI_DATASET, tmp_path / "ds")
    a = tmp_path / "cells"
    G.point("hold-skip-w500-s3-d2", a / "hold-skip-w500-s3-d2.json", tmp_path / "ds")
    G.point("a1", a / "a1.json", tmp_path / "ds")
    p = orjson.loads((a / "hold-skip-w500-s3-d2.json").read_bytes())
    assert p["learn_flagged"] == "hold" and p["overrides"]["hold_max_keys"] == 4096
    assert set(p["lag"]) == {"novelty", "magnitude", "velocity"}
    assert len(p["score_hash"]) == 12 and len(p["dataset_sha"]) == 12
    assert set(p["hold_stats"]) >= {"held", "learned_established", "learned_cold"}
    assert p["theta"] and all(isinstance(v, float) for v in p["theta"].values())
    assert "benign_fpr" in p and "control_fpr" in p and "cells" in p
    q = orjson.loads((a / "a1.json").read_bytes())
    assert q["learn_flagged"] == "all"
    G.merge(a, tmp_path / "out", only=("hold-skip-w500-s3-d2", "a1"))
    assert (tmp_path / "out/grid.md").exists()
