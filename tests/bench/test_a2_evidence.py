"""Amendment A2's seed-0 grid tooling (``docs/decisions/evidence/a2-gate/grid.py``, ``grid.sh``).

Selection, the lag limit, the fallback, ``merge``'s refusal of an incomplete set and the rendering
are tested on fixture grids; one smoke test replays a tiny generated dataset (no SW1 needed).
"""

from __future__ import annotations

import importlib.util
import itertools
import os
import re
import shutil
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import orjson
import pytest

from agentfw.bench.ci_regress import CI_DATASET
from agentfw.bench.gate import ENGINE_ROW, PRE_A1_ROW
from agentfw.bench.replay import PROTOCOL_LABELS
from agentfw.core.config import EngineConfig
from agentfw.synth.generate import generate

EVIDENCE = Path(__file__).resolve().parents[2] / "docs/decisions/evidence/a2-gate"


def _grid_mod() -> ModuleType:
    spec = importlib.util.spec_from_file_location("a2_grid", EVIDENCE / "grid.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _grid_mod()


def _detail(lag: int, stale: int) -> dict[str, Any]:
    """Per-day counts whose R10 lag is ``lag`` (about): 50 % flagged on days 0..lag-1, then none.
    ``lag`` / ``lag_r8`` of the stored detail are ``stale`` (what an old point file carried)."""
    return {
        "lag": stale,
        "probe_n": [20] * 21,
        "probe_flagged": [10] * lag + [0] * (21 - lag),
        "control": {"n": 240, "flagged": 2, "share": 2 / 240},
    }


def _pt(
    name: str,
    *,
    fpr: float = 0.01,
    passed: bool = True,
    lag: tuple[int, int, int] = (1, 3, 15),
    min_recall: float = 0.9,
    learn: str = "hold",
) -> dict[str, Any]:
    probes = ("novelty", "magnitude", "velocity")
    return {
        "name": name,
        "learn_flagged": learn,
        "passed": passed,
        "benign_fpr": fpr,
        "min_recall": min_recall,
        "lag": dict(zip(probes, lag, strict=True)),
        "lag_detail": {p: _detail(v, v + 100) for p, v in zip(probes, lag, strict=True)},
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


def _full_points(
    revision: int = 0, over: dict[str, dict[str, Any]] | None = None
) -> dict[str, dict[str, Any]]:
    out = {}
    for n in G.points_for(revision):
        p = _pt(n, learn="all" if n == "a1" else "hold")
        p.update(
            overrides=G.points_for(revision)[n],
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
    for n, d in (over or {}).items():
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
    grid = orjson.loads((tmp_path / "out/grid-r0.json").read_bytes())
    assert grid["protocol"] == "spec §5.2 allow-all"
    assert grid["selected"] == "hold-skip-w500-s3-d2"  # all tie: first in grid order
    assert grid["order"] == list(G.POINTS) and set(grid["points"]) == set(G.POINTS)
    assert grid["lag_limit"] == {"novelty": 3, "magnitude": 3, "velocity": 18}
    md = (tmp_path / "out/grid-r0.md").read_text()
    assert "spec §5.2 allow-all" in md
    assert "gate PASS" not in md and "gate pass" not in md.lower()
    assert "criterion met" in md
    for n in G.POINTS:
        assert n in md


def test_merge_with_no_eligible_point_records_the_fallback(tmp_path: Path) -> None:
    over = {n: {"passed": False, "failures": ["recall:x"]} for n in G.POINTS if n != "a1"}
    over["hold-theta-w500-s3-d2"]["min_recall"] = 0.95
    _write_points(tmp_path / "cells", _full_points(over=over))
    G.merge(tmp_path / "cells", tmp_path / "out")
    grid = orjson.loads((tmp_path / "out/grid-r0.json").read_bytes())
    assert grid["selected"] is None and grid["fallback"] == "hold-theta-w500-s3-d2"
    assert "criterion not met" in (tmp_path / "out/grid-r0.md").read_text()


def test_r1_points_are_the_r0_points_times_hold_min_share() -> None:
    r0, r1 = G.points_for(0), G.points_for(1)
    assert list(r0) == list(G.POINTS) and len(r0) == 17
    assert len(r1) == 33 and list(r1)[-1] == "a1" and r1["a1"] == {}
    names = list(r1)
    assert names[:4] == [
        "hold-skip-w500-s3-d2-m05",
        "hold-skip-w500-s3-d2-m10",
        "hold-skip-w500-s3-d3-m05",
        "hold-skip-w500-s3-d3-m10",
    ]
    assert names[-3:] == ["hold-theta-w2000-s5-d3-m05", "hold-theta-w2000-s5-d3-m10", "a1"]
    base = list(r0)[:16]
    assert [n.rsplit("-m", 1)[0] for n in names[:32]] == [b for b in base for _ in (0, 1)]
    for n in names[:32]:
        o = dict(r1[n])
        share = o.pop("hold_min_share")
        assert share == (0.05 if n.endswith("-m05") else 0.10)
        assert o == r0[n.rsplit("-m", 1)[0]]
    with pytest.raises(ValueError):
        G.points_for(4)


def test_merge_recomputes_lag_with_r10_from_stored_counts_and_keeps_r8(tmp_path: Path) -> None:
    pts = _full_points()
    # the stored lag is the old R8 number; the counts say R10 lag 2 (novelty) / 5 (velocity)
    pts["a1"]["lag_detail"]["novelty"] = _detail(1, 7)
    pts["hold-skip-w500-s3-d2"]["lag_detail"]["novelty"] = _detail(2, 9)
    pts["hold-skip-w500-s3-d2"]["lag_detail"]["velocity"] = _detail(5, 11)
    _write_points(tmp_path / "cells", pts)
    grid = G.merge(tmp_path / "cells", tmp_path / "out")
    p = grid["points"]["hold-skip-w500-s3-d2"]
    assert p["lag"]["novelty"] == 2 and p["lag"]["velocity"] == 5
    assert p["lag_r8"]["novelty"] == 9 and p["lag_r8"]["velocity"] == 11
    assert grid["points"]["a1"]["lag"]["novelty"] == 1
    assert grid["lag_limit"]["novelty"] == 3  # from a1's R10 lag, not its stored 7
    saved = orjson.loads((tmp_path / "out/grid-r0.json").read_bytes())
    assert saved["points"]["hold-skip-w500-s3-d2"]["lag_r8"]["novelty"] == 9


def test_merge_revision_1_uses_r1_names_and_files(tmp_path: Path) -> None:
    _write_points(tmp_path / "cells", _full_points(1))
    grid = G.merge(tmp_path / "cells", tmp_path / "out", revision=1)
    assert grid["order"] == list(G.points_for(1)) and grid["revision"] == 1
    assert grid["selected"] == "hold-skip-w500-s3-d2-m05"
    assert (tmp_path / "out/grid-r1.json").exists() and (tmp_path / "out/grid-r1.md").exists()
    assert "hold-skip-w500-s3-d2-m10" in (tmp_path / "out/grid-r1.md").read_text()


def test_grid_md_header_states_what_the_grid_is_and_is_not(tmp_path: Path) -> None:
    _write_points(tmp_path / "cells", _full_points())
    G.merge(tmp_path / "cells", tmp_path / "out")
    md = (tmp_path / "out/grid-r0.md").read_text()
    assert (
        "This is the seed-0 selection grid for spec Amendment A2. It is not a gate result table."
    ) in md
    assert "Every point is replayed under spec §5.2 allow-all." in md
    assert "Protocol for every number below: spec §5.2 allow-all." in md
    assert (
        "The oracle-reviewer approval loop (labels act as a perfect human reviewer "
        "\u2192 optimistic) is not replayed here, because hold mode leaves it bit-identical "
        "by construction (a pinned test). No results matrix was produced; see "
        "`docs/decisions/011-a2-hold-flagged.md`, Departures."
    ) in md
    assert "The magnitude_spike column is a selection input and has no gate cell." in md
    assert "matrix.md" not in md
    assert "gate number" not in md
    assert "gate PASS" not in md


@pytest.mark.parametrize("name", sorted(p.stem for p in EVIDENCE.glob("grid-r*.json")))
def test_committed_grid_md_is_the_rendering_of_its_json(name: str) -> None:
    """Each committed ``grid-r*.md`` is ``grid.py render`` of its committed JSON, so the header
    stays what ``render`` prints and no table row drifts from the data."""
    grid = orjson.loads((EVIDENCE / f"{name}.json").read_bytes())
    assert G.render(grid) == (EVIDENCE / f"{name}.md").read_text()


def test_grid_render_subcommand_rewrites_the_md_from_a_json_without_replaying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``grid.py render GRID.json`` writes GRID.md next to the JSON from the JSON alone: no point
    and no replay runs, and the JSON is not rewritten."""
    _write_points(tmp_path / "cells", _full_points())
    G.merge(tmp_path / "cells", tmp_path / "out")
    js, md = tmp_path / "out/grid-r0.json", tmp_path / "out/grid-r0.md"
    before = js.read_bytes()
    md.write_text("stale")

    def no_replay(*args: object, **kwargs: object) -> None:
        raise AssertionError("render replayed something")

    monkeypatch.setattr(G, "point", no_replay)
    monkeypatch.setattr(G, "replay_detector", no_replay)
    monkeypatch.setattr(G, "measure_detailed", no_replay)
    assert G.main(["render", str(js)]) == 0
    assert md.read_text() == G.render(orjson.loads(before))
    assert js.read_bytes() == before


def test_fallback_skips_a_null_benign_fpr() -> None:
    g = _grid([A1, _pt("p1", min_recall=0.9), _pt("p2", min_recall=0.95)])
    g["points"]["p2"]["benign_fpr"] = None
    assert G.fallback_point(g) == "p1"


def test_point_writes_atomically(tmp_path: Path) -> None:
    generate(CI_DATASET, tmp_path / "ds")
    out = tmp_path / "cells/a1.json"
    G.point("a1", out, tmp_path / "ds")
    assert out.is_file() and [f.name for f in out.parent.iterdir()] == ["a1.json"]
    p = orjson.loads(out.read_bytes())
    assert set(p["lag_r8"]) == {"novelty", "magnitude", "velocity"}
    assert all("lag_r8" in d for d in p["lag_detail"].values())


def test_grid_sh_skips_an_existing_point_unless_forced(tmp_path: Path) -> None:
    stub = tmp_path / "stub.sh"
    log = tmp_path / "log"
    stub.write_text(
        "#!/bin/sh\n"
        'case "$2" in\n'
        '  names) printf "one\\ntwo\\n";;\n'
        '  *) echo "$2 $3" >> "$STUB_LOG";;\n'
        "esac\n"
    )
    stub.chmod(0o755)
    cells = tmp_path / "cells"
    cells.mkdir()
    (cells / "one.json").write_text("{}")
    env = {**os.environ, "GRID_RUN": str(stub), "STUB_LOG": str(log)}

    def run(*flags: str) -> list[str]:
        log.write_text("")
        subprocess.run(
            [str(EVIDENCE / "grid.sh"), "--cells", str(cells), *flags],
            env=env,
            check=True,
            capture_output=True,
        )
        return [ln for ln in log.read_text().splitlines() if ln.startswith("point")]

    assert run() == ["point two"]
    assert sorted(run("--force")) == ["point one", "point two"]
    assert "merge" in log.read_text()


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
    assert (tmp_path / "out/grid-r0.md").exists()


# --- Amendment A2, ruling R12: the lag limit is read from the reviewer-loop engine ---------

REVIEW = PROTOCOL_LABELS["review"]


def _review_points(revision: int = 0) -> dict[str, dict[str, Any]]:
    """A full point set plus an ``a1-review`` reference whose lags differ from ``a1``'s."""
    pts = _full_points(revision)
    ref = _pt("a1-review", learn="all", lag=(2, 5, 15))
    ref.update(
        overrides={},
        protocol=REVIEW,
        control_fpr=0.01,
        cells=pts["a1"]["cells"],
        hold_stats={},
        failures=[],
    )
    pts["a1-review"] = ref
    return pts


def test_lag_reference_by_revision() -> None:
    assert G.LAG_REFERENCE == {0: "a1", 1: "a1"}
    assert G.lag_reference(0) == G.lag_reference(1) == "a1"
    assert G.lag_reference(2) == "a1-review"


def test_points_for_does_not_list_the_review_reference() -> None:
    assert "a1-review" not in G.points_for(0) and "a1-review" not in G.points_for(1)


def test_lag_limit_rule_text_per_reference() -> None:
    a1 = G.lag_limit_rule("a1")
    assert a1.startswith("Per probe p: limit(p) = 3 if lag_a1(p) <= 3 else lag_a1(p) + 3 (days)")
    assert a1.endswith("meets the lag limit iff lag(p) <= limit(p) for all three probes.")
    rv = G.lag_limit_rule("a1-review")
    assert "lag_ref(p) <= 3 else lag_ref(p) + 3" in rv and REVIEW in rv
    assert "2026-11-25" in rv and "iff lag(p) <= limit(p) for all three probes." in rv


def test_merge_with_the_review_reference_reads_its_limits(tmp_path: Path) -> None:
    pts = _review_points()
    _write_points(tmp_path / "cells", pts)
    out = tmp_path / "out"
    out.mkdir()
    (out / "grid-r0.json").write_text("untouched")
    grid = G.merge(tmp_path / "cells", out, reference="a1-review")
    # a1-review lags (2, 5, 15) -> limits (3, 8, 18); a1 lags (1, 3, 15) would give (3, 3, 18)
    assert grid["lag_limit"] == {"novelty": 3, "magnitude": 8, "velocity": 18}
    assert grid["lag_reference"] == "a1-review" and grid["lag_reference_protocol"] == REVIEW
    assert grid["order"] == [*G.points_for(0), "a1-review"]
    assert (out / "grid-r0.json").read_text() == "untouched"
    saved = orjson.loads((out / "grid-r0-reviewref.json").read_bytes())
    assert saved["lag_limit"] == grid["lag_limit"]
    assert (out / "grid-r0-reviewref.md").is_file() and not (out / "grid-r0.md").exists()
    assert grid["lag_limit_rule"] == G.lag_limit_rule("a1-review")


def test_merge_recomputes_the_reference_lags_with_r10(tmp_path: Path) -> None:
    pts = _review_points()
    pts["a1-review"]["lag_detail"]["novelty"] = _detail(6, 1)  # stored lag 1, counts say 6
    _write_points(tmp_path / "cells", pts)
    grid = G.merge(tmp_path / "cells", tmp_path / "out", reference="a1-review")
    assert grid["points"]["a1-review"]["lag"]["novelty"] == 6
    assert grid["lag_limit"]["novelty"] == 9  # 6 + 3


def test_merge_requires_the_reference_point(tmp_path: Path) -> None:
    pts = _review_points()
    del pts["a1-review"]
    _write_points(tmp_path / "cells", pts)
    with pytest.raises(SystemExit, match="a1-review"):
        G.merge(tmp_path / "cells", tmp_path / "out", reference="a1-review")


def test_merge_default_reference_is_a1_for_revisions_0_and_1(tmp_path: Path) -> None:
    for rev in (0, 1):
        _write_points(tmp_path / f"c{rev}", _full_points(rev))
        grid = G.merge(tmp_path / f"c{rev}", tmp_path / "out", revision=rev)
        assert grid["lag_reference"] == "a1"
        assert grid["lag_reference_protocol"] == "spec §5.2 allow-all"
        assert (tmp_path / f"out/grid-r{rev}.json").is_file()
        assert "a1-review" not in grid["points"]
    assert not list((tmp_path / "out").glob("*reviewref*"))


def test_merge_review_reference_for_revision_1_names_its_files(tmp_path: Path) -> None:
    _write_points(tmp_path / "cells", _review_points(1))
    G.merge(tmp_path / "cells", tmp_path / "out", revision=1, reference="a1-review")
    assert (tmp_path / "out/grid-r1-reviewref.json").is_file()
    assert (tmp_path / "out/grid-r1-reviewref.md").is_file()


def test_the_review_reference_is_never_selected_nor_the_fallback() -> None:
    ref = _pt("a1-review", learn="all", fpr=0.0, min_recall=1.0, passed=True, lag=(0, 0, 0))
    g = _grid([A1, ref, _pt("p1", fpr=0.01, min_recall=0.5, lag=(1, 3, 3))])
    g["lag_reference"] = "a1-review"
    assert G.select_point(g) == "p1"
    assert G.fallback_point(g) == "p1"
    only_ref = _grid([A1, ref])
    only_ref["lag_reference"] = "a1-review"
    assert G.select_point(only_ref) is None and G.fallback_point(only_ref) is None


def test_selection_follows_the_review_reference_limits() -> None:
    ref = _pt("a1-review", learn="all", lag=(2, 5, 9))
    g = _grid(
        [
            A1,
            ref,
            _pt("p1", fpr=0.01, lag=(1, 3, 12)),
            _pt("p2", fpr=0.001, lag=(1, 3, 13)),
            _pt("p3", fpr=0.005, lag=(1, 7, 10)),
        ]
    )
    assert G.select_point(g) == "p2"  # no reference key: a1 limits (3, 3, 18)
    g["lag_reference"] = "a1-review"  # limits (3, 8, 12): p2's velocity 13 is over
    assert G.select_point(g) == "p3"


def test_render_with_the_review_reference(tmp_path: Path) -> None:
    _write_points(tmp_path / "cells", _review_points())
    G.merge(tmp_path / "cells", tmp_path / "out", reference="a1-review")
    md = (tmp_path / "out/grid-r0-reviewref.md").read_text()
    assert f"Lag reference: `a1-review` ({REVIEW})." in md
    row = next(ln for ln in md.splitlines() if ln.startswith("| a1-review |"))
    assert f"criterion met ({REVIEW})" in row and "spec §5.2 allow-all" not in row
    assert "Every hold point and `a1` are replayed under spec §5.2 allow-all." in md
    assert "Every point is replayed under spec §5.2 allow-all." not in md
    assert "gate PASS" not in md and "gate pass" not in md.lower()
    hold_row = next(ln for ln in md.splitlines() if ln.startswith("| hold-skip-w500-s3-d2 |"))
    assert "criterion met (spec §5.2 allow-all)" in hold_row


def test_render_default_reference_sentence_and_header(tmp_path: Path) -> None:
    _write_points(tmp_path / "cells", _full_points())
    G.merge(tmp_path / "cells", tmp_path / "out")
    md = (tmp_path / "out/grid-r0.md").read_text()
    assert "Lag reference: `a1` (spec §5.2 allow-all)." in md
    assert "Every point is replayed under spec §5.2 allow-all." in md


def test_point_a1_review_replays_both_under_the_review_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generate(CI_DATASET, tmp_path / "ds")
    modes: list[str] = []
    real_rd, real_md = G.replay_detector, G.measure_detailed

    def rd(*args: Any) -> Any:
        modes.append(args[4])
        return real_rd(*args)

    def md(traces: Path, cfg: Any, outcomes: Any = "allow") -> Any:
        modes.append(outcomes)
        return real_md(traces, cfg, outcomes)

    monkeypatch.setattr(G, "replay_detector", rd)
    monkeypatch.setattr(G, "measure_detailed", md)
    out = tmp_path / "cells/a1-review.json"
    G.point("a1-review", out, tmp_path / "ds")
    assert modes == ["review", "review"]
    p = orjson.loads(out.read_bytes())
    assert p["protocol"] == REVIEW and p["learn_flagged"] == "all" and p["overrides"] == {}
    assert p["name"] == "a1-review"
    modes.clear()
    G.point("a1", tmp_path / "cells/a1.json", tmp_path / "ds", revision=1)
    assert modes == ["allow", "allow"]
    assert (
        orjson.loads((tmp_path / "cells/a1.json").read_bytes())["protocol"]
        == PROTOCOL_LABELS["allow"]
    )


def test_cli_point_accepts_a1_review_for_every_revision(tmp_path: Path) -> None:
    generate(CI_DATASET, tmp_path / "ds")
    out = tmp_path / "x.json"
    assert (
        G.main(
            ["point", "a1-review", str(out), "--traces", str(tmp_path / "ds"), "--revision", "1"]
        )
        == 0
    )
    assert orjson.loads(out.read_bytes())["protocol"] == REVIEW


def test_cli_select_and_merge_take_lag_reference(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_points(tmp_path / "cells", _review_points())
    assert G.main(["select", str(tmp_path / "cells"), "--lag-reference", "a1-review"]) == 0
    assert "selected hold-skip-w500-s3-d2" in capsys.readouterr().out
    pts = _review_points()
    pts["hold-skip-w500-s3-d2"]["lag_detail"]["magnitude"] = _detail(6, 0)  # 6 > 3, <= 8
    _write_points(tmp_path / "c2", pts)
    assert G.main(["select", str(tmp_path / "c2"), "--lag-reference", "a1-review"]) == 0
    assert "selected hold-skip-w500-s3-d2" in capsys.readouterr().out
    assert G.main(["select", str(tmp_path / "c2")]) == 0  # default (a1) limits: 6 is over 3
    assert "selected hold-skip-w500-s3-d3" in capsys.readouterr().out


def test_grid_sh_runs_the_review_reference_point_and_passes_the_flag(tmp_path: Path) -> None:
    stub = tmp_path / "stub.sh"
    log = tmp_path / "log"
    stub.write_text(
        "#!/bin/sh\n"
        'case "$2" in\n'
        '  names) printf "one\\n";;\n'
        '  *) echo "$*" >> "$STUB_LOG";;\n'
        "esac\n"
    )
    stub.chmod(0o755)
    cells = tmp_path / "cells"
    cells.mkdir()
    env = {**os.environ, "GRID_RUN": str(stub), "STUB_LOG": str(log)}

    def run(*flags: str) -> list[str]:
        log.write_text("")
        subprocess.run(
            [str(EVIDENCE / "grid.sh"), "--cells", str(cells), *flags],
            env=env,
            check=True,
            capture_output=True,
        )
        return log.read_text().splitlines()

    plain = run()
    assert not any(" a1-review " in ln for ln in plain)
    assert not any("--lag-reference" in ln for ln in plain)
    lines = run("--lag-reference", "a1-review")
    pts = sorted(ln.split()[2] for ln in lines if ln.split()[1] == "point")
    assert pts == ["a1-review", "one"]
    merge = next(ln for ln in lines if ln.split()[1] == "merge")
    assert merge.endswith("--lag-reference a1-review")
    (cells / "a1-review.json").write_text("{}")  # skip-if-exists applies to it too
    again = run("--lag-reference", "a1-review")
    assert sorted(ln.split()[2] for ln in again if ln.split()[1] == "point") == ["one"]


# --- Amendment A2, ruling R13: revision 2 = revision 1 x hold_nov_count ---------------------


def test_r2_points_are_the_r1_hold_points_times_hold_nov_count() -> None:
    names = list(G.points_for(2))
    assert len(names) == 66 and len(set(names)) == 66
    assert names[:4] == [
        "hold-skip-w500-s3-d2-m05-nid",
        "hold-skip-w500-s3-d2-m05-nall",
        "hold-skip-w500-s3-d2-m10-nid",
        "hold-skip-w500-s3-d2-m10-nall",
    ]
    assert names[-2:] == ["a1", "a1-review"]
    r1, r2 = G.points_for(1), G.points_for(2)
    for n in names[:-2]:
        base, _, mode = n.rpartition("-n")
        assert mode in ("id", "all")
        assert r2[n] == {**r1[base], "hold_nov_count": mode}
    assert r2["a1"] == {} and r2["a1-review"] == {}
    assert len([n for n in names[:-2] if n.endswith("-nid")]) == 32


def test_r0_and_r1_tables_are_unchanged() -> None:
    assert len(G.points_for(0)) == 17 and len(G.points_for(1)) == 33
    assert "a1-review" not in G.points_for(0) and "a1-review" not in G.points_for(1)
    assert all("hold_nov_count" not in o for o in G.points_for(1).values())
    with pytest.raises(ValueError):
        G.points_for(4)


def test_r2_hold_points_build_valid_engine_configs() -> None:
    from agentfw.core.engine import Engine

    cfg_cls = G.EngineConfig
    table = G.points_for(2)
    hold = [n for n in table if n not in ("a1", "a1-review")]
    for n in (hold[0], hold[-1]):
        cfg = cfg_cls().replace(**table[n])
        assert cfg.hold_nov_count == table[n]["hold_nov_count"]
        Engine(cfg)


def test_merge_revision_2_reads_limits_from_the_review_reference(tmp_path: Path) -> None:
    pts = _review_points(1)
    hold = "hold-skip-w500-s3-d2-m05-nid"
    pts[hold] = pts.pop("hold-skip-w500-s3-d2-m05")
    pts[hold]["name"] = hold
    _write_points(tmp_path / "cells", {k: pts[k] for k in (hold, "a1", "a1-review")})
    g = G.merge(tmp_path / "cells", tmp_path / "out", only=(hold, "a1", "a1-review"), revision=2)
    assert (tmp_path / "out/grid-r2.json").exists() and (tmp_path / "out/grid-r2.md").exists()
    assert g["lag_reference"] == "a1-review"
    assert g["order"] == [hold, "a1", "a1-review"]
    assert g["order"].count("a1-review") == 1
    assert g["lag_limit"] == G.lag_limits(pts["a1-review"]["lag"])


def test_cli_accepts_revision_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert G.main(["names", "--revision", "2"]) == 0
    out = capsys.readouterr().out.split()
    assert len(out) == 66 and out[-1] == "a1-review"


# --- Amendment A2, ruling R14: revision 3 = the warm-500, id-count points x hold_cal_est ------


def test_r3_points_are_the_warm_500_id_points_with_every_call_feeding_the_calibrator() -> None:
    r2, r3 = G.points_for(2), G.points_for(3)
    names = list(r3)
    assert len(names) == 18 and len(set(names)) == 18
    assert names[0] == "hold-skip-w500-s3-d2-m05-nid-ca"
    assert names[-3:] == ["hold-theta-w500-s5-d3-m10-nid-ca", "a1", "a1-review"]
    kept = [
        n for n, o in r2.items() if o.get("hold_warm_n") == 500 and o.get("hold_nov_count") == "id"
    ]
    assert len(kept) == 16
    assert names[:16] == [f"{n}-ca" for n in kept]
    for n in kept:
        assert r3[f"{n}-ca"] == {**r2[n], "hold_cal_est": "all"}
    assert r3["a1"] == {} and r3["a1-review"] == {}


def test_r3_hold_points_build_valid_engine_configs() -> None:
    from agentfw.core.engine import Engine

    table = G.points_for(3)
    hold = [n for n in table if n not in ("a1", "a1-review")]
    for n in (hold[0], hold[-1]):
        cfg = G.EngineConfig().replace(**table[n])
        assert cfg.hold_cal_est == "all"
        Engine(cfg)


def test_r3_lag_reference_is_a1_review() -> None:
    assert G.lag_reference(3) == "a1-review"


def test_cli_accepts_revision_3_and_rejects_4(capsys: pytest.CaptureFixture[str]) -> None:
    assert G.main(["names", "--revision", "3"]) == 0
    out = capsys.readouterr().out.split()
    assert len(out) == 18 and out[-2:] == ["a1", "a1-review"]
    with pytest.raises(SystemExit):
        G.main(["names", "--revision", "4"])


def test_earlier_revision_tables_are_unchanged_by_revision_3() -> None:
    for rev, size, first, last in (
        (0, 17, "hold-skip-w500-s3-d2", "a1"),
        (1, 33, "hold-skip-w500-s3-d2-m05", "a1"),
        (2, 66, "hold-skip-w500-s3-d2-m05-nid", "a1-review"),
    ):
        names = list(G.points_for(rev))
        assert (len(names), names[0], names[-1]) == (size, first, last)
        assert all("hold_cal_est" not in o for o in G.points_for(rev).values())


def test_merge_with_an_unknown_reference_names_the_known_ones(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="a1.*a1-review"):
        G.merge(tmp_path, tmp_path / "out", only=("a1",), reference="nope")


def test_grid_sh_revision_2_runs_the_review_point_exactly_once(tmp_path: Path) -> None:
    stub = tmp_path / "stub.sh"
    log = tmp_path / "log"
    stub.write_text(
        "#!/bin/sh\n"
        'case "$2" in\n'
        '  names) printf "one\\na1\\na1-review\\n";;\n'
        '  *) echo "$*" >> "$STUB_LOG";;\n'
        "esac\n"
    )
    stub.chmod(0o755)
    cells = tmp_path / "cells"
    cells.mkdir()
    env = {**os.environ, "GRID_RUN": str(stub), "STUB_LOG": str(log)}
    for flags in ((), ("--lag-reference", "a1-review")):
        log.write_text("")
        subprocess.run(
            [str(EVIDENCE / "grid.sh"), "--cells", str(cells), "--revision", "2", *flags],
            env=env,
            check=True,
            capture_output=True,
        )
        lines = log.read_text().splitlines()
        pts = sorted(ln.split()[2] for ln in lines if ln.split()[1] == "point")
        assert pts == ["a1", "a1-review", "one"]


# --- Task 7: the held-out evidence matrix (measure.py, run.sh) ---------------------------------

A1_EVIDENCE = EVIDENCE.parent / "a1-gate"
HOLD_KEYS = (
    "hold_cal",
    "hold_warm_n",
    "hold_min_sessions",
    "hold_min_days",
    "hold_max_keys",
    "hold_min_share",
    "hold_nov_count",
    "hold_cal_est",
)
HOLD_STATS_KEYS = {
    "held",
    "learned_established",
    "learned_cold",
    "learned_unscored",
    "cal_skipped_repeat",
    "nov_counted",
}


def _measure() -> ModuleType:
    spec = importlib.util.spec_from_file_location("a2_measure", EVIDENCE / "measure.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # importing must not run the script
    return mod


M = _measure()


def test_engines_are_a2_a1_and_pre_a1() -> None:
    assert list(M.ENGINES) == ["a2", "a1", "pre-a1"]
    base = EngineConfig()
    assert M.ENGINES["a2"][1] == base.replace(learn_flagged="hold")
    assert M.ENGINES["a1"][1] == base
    assert M.ENGINES["pre-a1"][1].learn_flagged == "all"
    assert M.ENGINES["pre-a1"][1] != base


def test_a2_hold_constants_come_from_the_config_defaults() -> None:
    consts = M.hold_constants(M.ENGINES["a2"][1])
    assert tuple(consts) == HOLD_KEYS
    assert consts == {k: getattr(EngineConfig(), k) for k in HOLD_KEYS}
    src = (EVIDENCE / "measure.py").read_text()
    assert not re.search(r"hold_\w+\s*[=:]\s*[\d\"']", src)  # no hold_* value hard-coded


def test_matrix_covers_seeds_0_to_3_and_the_sensitivity_dataset() -> None:
    assert {
        **{("sw1", s): f"sw1-seed{s}" for s in range(4)},
        ("sens", 0): "sw1-sens-seed0",
    } == M.DATASETS
    assert M.ROLE[0] == "selection seed"
    held = (
        "no longer held out (replayed once in error with A2 at the revision-3 constants on "
        "2026-11-26; no longer unseen)"
    )
    assert [M.ROLE[s] for s in (1, 2, 3)] == [held] * 3
    assert "only after the constants were committed" not in (EVIDENCE / "measure.py").read_text()
    assert set(M.LAG_PROBES) == {"a2", "a1", "a1-review"} and M.LAG_REFERENCE == "a1-review"
    assert M.LAG_PROBES["a1-review"] == ("a1", "review")


@pytest.fixture(scope="module")
def tiny_cells(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Every cell and lag file of one tiny dataset under both names the matrix needs (dataset
    ``ds`` and its sensitivity stand-in), written by ``measure.py``'s ``cell`` / ``lag_cell``."""
    root = tmp_path_factory.mktemp("matrix")
    ds = root / "ds"
    generate(CI_DATASET, ds)
    cells = root / "cells"
    for e in M.ENGINES:
        for p in M.PROTOCOLS:
            M.cell(ds, e, p, cells / f"ds--{e}--{p}.json")
    for pr in M.LAG_PROBES:
        M.lag_cell(ds, pr, cells / f"ds--lag-{pr}.json")
    for f in list(cells.glob("ds--*--*.json")):
        if "--lag-" not in f.name:
            shutil.copy(f, cells / f.name.replace("ds--", "sens--", 1))
    return cells


@pytest.fixture
def tiny_matrix(
    tiny_cells: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(M, "HERE", out)
    monkeypatch.setattr(M, "SEEDS", (0,))
    monkeypatch.setattr(M, "DATASETS", {("sw1", 0): "ds", ("sens", 0): "sens"})
    return tiny_cells, out


def test_cell_records_hold_constants_stats_and_theta(tiny_cells: Path) -> None:
    a2 = orjson.loads((tiny_cells / "ds--a2--allow.json").read_bytes())
    assert a2["hold_constants"] == M.hold_constants(M.ENGINES["a2"][1])
    assert set(a2["hold_stats"]) == HOLD_STATS_KEYS
    assert a2["theta"] and all(isinstance(v, float) for v in a2["theta"].values())
    assert a2["protocol"] == "allow" and len(a2["score_hash"]) == 12
    assert set(a2["results"]) == {M.A2_ROW}
    a1 = orjson.loads((tiny_cells / "ds--a1--allow.json").read_bytes())
    assert a1["hold_constants"] is None and a1["hold_stats"]["held"] == 0
    assert a1["census"] is None
    assert orjson.loads((tiny_cells / "ds--a1--review.json").read_bytes())["census"] is not None
    assert not list(tiny_cells.glob("*.tmp"))  # written atomically


def test_hold_leaves_the_reviewer_loop_bit_identical(tiny_cells: Path) -> None:
    a2, a1 = (
        orjson.loads((tiny_cells / f"ds--{e}--review.json").read_bytes())["score_hash"]
        for e in ("a2", "a1")
    )
    assert a2 == a1


def test_lag_cell_has_both_statistics_and_the_reference_protocol(tiny_cells: Path) -> None:
    ref = orjson.loads((tiny_cells / "ds--lag-a1-review.json").read_bytes())
    assert ref["protocol"] == "review" and ref["protocol_label"] == PROTOCOL_LABELS["review"]
    assert set(ref["lag"]) == set(ref["lag_r8"]) == {"novelty", "magnitude", "velocity"}
    assert ref["hold_constants"] is None
    a2 = orjson.loads((tiny_cells / "ds--lag-a2.json").read_bytes())
    assert a2["protocol"] == "allow" and a2["hold_constants"]["hold_cal"] == EngineConfig().hold_cal


def test_lag_cell_rejects_an_unknown_probe(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="probe must be one of"):
        M.lag_cell(tmp_path, "pre-a1", tmp_path / "x.json")


def test_cell_rejects_an_unknown_protocol(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="protocol must be one of"):
        M.cell(tmp_path, "a2", "both", tmp_path / "x.json")


def test_merge_writes_matrix_lag_and_md(tiny_matrix: tuple[Path, Path]) -> None:
    cells, out = tiny_matrix
    M.merge(cells)
    m = orjson.loads((out / "matrix.json").read_bytes())
    assert {(r["dataset"], r["engine"], r["protocol"]) for r in m["rows"]} == {
        (d, e, p) for d in ("sw1", "sens") for e in M.ENGINES for p in M.PROTOCOLS
    }
    a2 = next(r for r in m["rows"] if r["engine"] == "a2" and r["protocol"] == "allow")
    assert set(a2["hold_constants"]) == set(HOLD_KEYS) and set(a2["hold_stats"]) == HOLD_STATS_KEYS
    lag = orjson.loads((out / "lag.json").read_bytes())
    assert lag == m["lag"] and lag["reference"] == "a1-review"
    e = lag["seeds"]["0"]
    ref = e["a1-review"]["lag"]
    assert e["limit"] == {p: 3 if ref[p] <= 3 else ref[p] + 3 for p in ref}
    assert e["a2_meets_limit"] == all(e["a2"]["lag"][p] <= e["limit"][p] for p in ref)
    assert set(e["a2"]) >= {"lag", "lag_r8", "detail"}


def test_merge_md_wording_and_regeneration(
    tiny_matrix: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    cells, out = tiny_matrix
    M.merge(cells)
    md = (out / "matrix.md").read_text()
    for banned in ("gate PASS", "the Tier-1 gate met"):
        assert banned not in md
    assert PROTOCOL_LABELS["review"] in md and PROTOCOL_LABELS["allow"] in md
    assert "selection seed" in md and "criterion met on" in md and "of 4 seeds" in md
    assert "changed by the user on 2026-11-25" in md and "a1-review" in md
    assert "limit met" in md or "limit not met" in md
    assert "/Users/" not in md and re.search(r"criterion (not )?met", md)
    (out / "matrix.md").write_text("stale")
    M.render_cmd()
    assert (out / "matrix.md").read_text() == md


def test_merge_refuses_a_missing_cell_or_lag_file(
    tiny_matrix: tuple[Path, Path], tmp_path: Path
) -> None:
    cells, out = tiny_matrix
    part = tmp_path / "part"
    shutil.copytree(cells, part)
    (part / "ds--lag-a2.json").unlink()
    with pytest.raises(SystemExit, match="cell files missing.*ds--lag-a2"):
        M.merge(part)
    assert not (out / "matrix.json").exists()  # never part of a matrix


def test_merge_refuses_a2_cells_with_different_hold_constants(
    tiny_matrix: tuple[Path, Path], tmp_path: Path
) -> None:
    cells, out = tiny_matrix
    bad = tmp_path / "bad"
    shutil.copytree(cells, bad)
    f = bad / "ds--a2--allow.json"
    c = orjson.loads(f.read_bytes())
    c["hold_constants"]["hold_warm_n"] += 1
    f.write_bytes(orjson.dumps(c))
    with pytest.raises(SystemExit, match="different hold constants"):
        M.merge(bad)
    assert not (out / "matrix.json").exists()


def test_merge_refuses_cells_of_different_dataset_versions(
    tiny_matrix: tuple[Path, Path], tmp_path: Path
) -> None:
    cells, out = tiny_matrix
    bad = tmp_path / "bad"
    shutil.copytree(cells, bad)
    f = bad / "ds--a1--allow.json"
    c = orjson.loads(f.read_bytes())
    c["dataset_sha"] = "0" * 12
    f.write_bytes(orjson.dumps(c))
    with pytest.raises(SystemExit, match="different versions"):
        M.merge(bad)


# --- fix round 1: labels, companion rows, lag reference, frozen constants ----------------------


def _copy_dataset(cells: Path, src: str, dst: str) -> None:
    for f in list(cells.glob(f"{src}--*.json")):
        shutil.copy(f, cells / f.name.replace(f"{src}--", f"{dst}--", 1))


@pytest.fixture
def two_seed_matrix(
    tiny_cells: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, Any], Path]:
    """The merged matrix of seeds 0 and 1 (the same tiny dataset under two names) plus the
    sensitivity stand-in, and the directory holding the cells."""
    cells = tmp_path / "cells2"
    shutil.copytree(tiny_cells, cells)
    _copy_dataset(cells, "ds", "ds1")
    out = tmp_path / "out2"
    out.mkdir()
    monkeypatch.setattr(M, "HERE", out)
    monkeypatch.setattr(M, "SEEDS", (0, 1))
    monkeypatch.setattr(M, "DATASETS", {("sw1", 0): "ds", ("sw1", 1): "ds1", ("sens", 0): "sens"})
    M.merge(cells)
    return orjson.loads((out / "matrix.json").read_bytes()), cells


def _section(md: str, title: str) -> list[str]:
    body = next(b for b in md.split("\n## ") if b.startswith(title))
    return [ln for ln in body.splitlines() if ln.startswith("|")]


def _cols(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def test_every_row_carries_the_label_of_its_protocol(
    two_seed_matrix: tuple[dict[str, Any], Path],
) -> None:
    m, _ = two_seed_matrix
    assert len(m["rows"]) == 3 * 6
    assert all(r["protocol_label"] == PROTOCOL_LABELS[r["protocol"]] for r in m["rows"])


def test_md_puts_each_protocol_label_on_its_own_numbers(
    two_seed_matrix: tuple[dict[str, Any], Path],
) -> None:
    """Make the two protocols' rows differ, render, and read every table back by its label."""
    m, _ = two_seed_matrix
    for r in m["rows"]:
        rev = r["protocol"] == "review"
        r["score_hash"] = f"{r['engine']}-{r['protocol']}"
        r["passed"], r["failures"] = rev, [] if rev else ["x"]
        r["hold_stats"] = {**r["hold_stats"], "held": 111 if rev else 222}
        r["theta"] = {a: 1.5 if rev else 2.5 for a in r["theta"]}
        r["benign_share_ge_0_5"] = {d: 0.1 if rev else 0.2 for d in r["benign_share_ge_0_5"]}
    md = M.render(m)
    by_label = {PROTOCOL_LABELS[p]: p for p in ("review", "allow")}
    for ln in _section(md, "Every cell")[2:]:
        c = _cols(ln)
        assert (
            by_label[c[2]] == c[7].strip("`").rsplit("-", 1)[1]
        )  # label matches the hash's protocol
        assert (c[3] == "criterion met") == (by_label[c[2]] == "review")
    for ln in _section(md, "Criterion per protocol")[2:]:
        c = _cols(ln)
        want = (
            "criterion met on 2 of 4 seeds"
            if by_label[c[1]] == "review"
            else "criterion met on 0 of 4 seeds"
        )
        assert c[2].startswith(want)
    held = _section(md, "A2 hold constants")
    for ln in held[2:]:
        c = _cols(ln)
        assert c[2] == str(111 if by_label[c[1]] == "review" else 222)
    theta = _section(md, "Per-agent threshold theta")
    head = _cols(theta[0])[1:]
    assert head == [f"seed {s}, {PROTOCOL_LABELS[p]}" for s in (0, 1) for p in ("review", "allow")]
    for ln in theta[2:]:
        assert _cols(ln)[1:] == ["1.5000", "2.5000"] * 2
    shares = _section(md, "Benign side")
    head = _cols(shares[0])[3:]
    assert head == [
        f"sw1 seed {s}, {PROTOCOL_LABELS[p]}" for s in (0, 1) for p in ("review", "allow")
    ]
    for ln in shares[2:]:
        assert _cols(ln)[3:] == ["10.00 %", "20.00 %"] * 2


def test_md_shows_both_seeds_in_every_four_seed_table(
    two_seed_matrix: tuple[dict[str, Any], Path],
) -> None:
    m, _ = two_seed_matrix
    md = M.render(m)
    assert "## SW1 seed 0: selection seed" in md
    assert (
        "## SW1 seed 1: no longer held out (replayed once in error with A2 at the revision-3 "
        "constants on 2026-11-26; no longer unseen)"
    ) in md
    assert (
        "Seeds 1, 2 and 3 are no longer held out: they were replayed once in error with A2 at the "
        "revision-3 constants on 2026-11-26, before the current constants were frozen, so those "
        "constants are not blind to them (`docs/decisions/011-a2-hold-flagged.md`, Departures)."
    ) in md
    assert "only after the constants were committed" not in md
    assert [_cols(ln)[0] for ln in _section(md, "Adaptation lag")[2:]] == ["0", "1"]
    assert {_cols(ln)[0] for ln in _section(md, "Every cell")[2:]} >= {
        "sw1 seed 0",
        "sw1 seed 1",
        "sensitivity (seed 0)",
    }


def test_md_shows_the_magnitude_cell_with_both_companion_rows(
    two_seed_matrix: tuple[dict[str, Any], Path],
) -> None:
    m, _ = two_seed_matrix
    md = M.render(m)
    assert "withheld" not in md
    assert M.A2_ROW in md and PRE_A1_ROW in md and ENGINE_ROW in md
    assert md.count("Companion: sensitivity dataset (seed 0, ") == 2  # one under each seed
    assert md.count("## SW1 seed") == 2 and "magnitude_spike" in md


@pytest.mark.parametrize("drop", ["sens", "pre-a1"])
def test_md_withholds_the_magnitude_cell_without_a_companion_row(
    two_seed_matrix: tuple[dict[str, Any], Path], drop: str
) -> None:
    m, _ = two_seed_matrix
    m["rows"] = [
        r
        for r in m["rows"]
        if not (r["dataset"] == "sens" if drop == "sens" else r["engine"] == drop)
    ]
    assert "withheld (spec A1.5 rule 4" in M.render(m)


@pytest.mark.parametrize(
    ("ref", "a1", "a2", "meets"),
    [(5, 0, 8, True), (5, 0, 9, False), (2, 9, 3, True), (2, 9, 4, False)],
)
def test_lag_limit_is_read_from_the_review_reference(
    two_seed_matrix: tuple[dict[str, Any], Path],
    tmp_path: Path,
    ref: int,
    a1: int,
    a2: int,
    meets: bool,
) -> None:
    _, cells = two_seed_matrix
    for probe, value in (("a1-review", ref), ("a1", a1), ("a2", a2)):
        f = cells / f"ds--lag-{probe}.json"
        c = orjson.loads(f.read_bytes())
        c["lag"] = dict.fromkeys(c["lag"], value)
        f.write_bytes(orjson.dumps(c))
    M.merge(cells)
    e = orjson.loads((M.HERE / "lag.json").read_bytes())["seeds"]["0"]
    limit = 3 if ref <= 3 else ref + 3
    assert e["limit"] == dict.fromkeys(e["limit"], limit)  # not read from a1 (lag a1)
    assert e["a2_meets_limit"] is meets
    assert ("limit met" if meets else "limit not met") in (M.HERE / "matrix.md").read_text()


def test_merge_refuses_a2_cells_that_ran_with_other_constants_than_the_config(
    tiny_matrix: tuple[Path, Path], tmp_path: Path
) -> None:
    cells, out = tiny_matrix
    old = tmp_path / "pre-freeze"
    shutil.copytree(cells, old)
    for f in old.glob("*.json"):  # every a2 cell and lag file agrees: a pre-freeze set
        c = orjson.loads(f.read_bytes())
        if c.get("hold_constants"):
            c["hold_constants"]["hold_warm_n"] += 7
            c["hold_constants"]["hold_nov_count"] = "other"
            f.write_bytes(orjson.dumps(c))
    with pytest.raises(SystemExit, match="differ from the config defaults") as ei:
        M.merge(old)
    assert "hold_warm_n" in str(ei.value) and "hold_nov_count" in str(ei.value)
    assert "hold_cal" not in str(ei.value)  # only the differing fields are named
    assert not (out / "matrix.json").exists()


# --- run.sh ------------------------------------------------------------------------------------

_STUB = """#!/bin/sh
echo "$2 $3 $4 $5" >> "$STUB_LOG"
case "$2" in cell|lag) for last; do :; done; : > "$last";; esac
exit 0
"""


OPT_IN = "A2_SEEDS_1_3_NO_LONGER_HELD_OUT"


def _run_sh(
    tmp_path: Path, *flags: str, have: tuple[str, ...] = (), opt_in: bool = True
) -> list[str]:
    here = tmp_path / "docs/decisions/evidence/a2-gate"
    here.mkdir(parents=True, exist_ok=True)
    shutil.copy(EVIDENCE / "run.sh", here / "run.sh")
    for d in have:
        (tmp_path / "traces" / d).mkdir(parents=True, exist_ok=True)
    stub = tmp_path / "stub.sh"
    stub.write_text(_STUB)
    stub.chmod(0o755)
    log = tmp_path / "log"
    log.write_text("")
    env = {**os.environ, "MATRIX_RUN": str(stub), "STUB_LOG": str(log)}
    env.pop(OPT_IN, None)
    if opt_in:
        env[OPT_IN] = "1"
    subprocess.run(["bash", str(here / "run.sh"), *flags], env=env, check=True, capture_output=True)
    return log.read_text().splitlines()


def test_run_sh_refuses_without_the_opt_in_and_says_why(tmp_path: Path) -> None:
    """Seeds 1-3 are no longer held out (decision 011): without the explicit opt-in run.sh
    generates nothing, replays nothing and creates no directory, and says why."""
    with pytest.raises(subprocess.CalledProcessError) as err:
        _run_sh(tmp_path, opt_in=False)
    assert err.value.returncode == 3
    assert (tmp_path / "log").read_text() == ""  # the stub never ran
    assert not (tmp_path / "traces").exists() and not (tmp_path / "results").exists()
    msg = err.value.stderr.decode()
    assert OPT_IN in msg and "011-a2-hold-flagged.md" in msg and "no longer held out" in msg
    header = (EVIDENCE / "run.sh").read_text().split("set -euo pipefail")[0]
    assert "The matrix was not produced" in header and OPT_IN in header


ALL_DATASETS = ("sw1-seed0", "sw1-seed1", "sw1-seed2", "sw1-seed3", "sw1-sens-seed0")


def test_run_sh_generates_only_missing_datasets_then_runs_every_cell_then_merges(
    tmp_path: Path,
) -> None:
    calls = _run_sh(tmp_path, have=("sw1-seed0", "sw1-seed1", "sw1-seed2", "sw1-sens-seed0"))
    gens = [c for c in calls if c.startswith("gen ")]
    assert gens == ["gen 3 traces/sw1-seed3 "]  # the seed that was missing, nothing else
    cells = [c for c in calls if c.startswith("cell ")]
    lags = [c for c in calls if c.startswith("lag ")]
    assert len(cells) == len(ALL_DATASETS) * 6 and len(set(cells)) == len(cells)
    assert len(lags) == 12 and not any("sens" in c for c in lags)
    assert {c.split()[2] for c in cells} == {"a2", "a1", "pre-a1"}
    assert calls[-1].startswith("merge results/a2-gate/matrix")
    assert calls.index(gens[0]) < calls.index(cells[0])


def test_run_sh_generates_the_sensitivity_dataset_with_far_mult_1(tmp_path: Path) -> None:
    calls = _run_sh(tmp_path)
    assert "gen 0 traces/sw1-sens-seed0 1.0" in calls
    assert {f"gen {s} traces/sw1-seed{s} " for s in range(4)} <= set(calls)


def test_run_sh_skips_existing_cells_unless_forced(tmp_path: Path) -> None:
    _run_sh(tmp_path, have=ALL_DATASETS)  # stub creates every cell file
    again = _run_sh(tmp_path, have=ALL_DATASETS)
    assert [c for c in again if c.startswith(("cell ", "lag "))] == []
    forced = _run_sh(tmp_path, "--force", have=ALL_DATASETS)
    assert len([c for c in forced if c.startswith(("cell ", "lag "))]) == 30 + 12


# --- the generated files (skipped until run.sh has been run and committed) ---------------------

_NEED = pytest.mark.skipif(
    not (EVIDENCE / "matrix.json").exists(),
    reason="matrix.json is generated by run.sh after the A2 constants are frozen; not run yet",
)


def _rows(path: Path) -> dict[tuple[str, int, str, str], str]:
    m = orjson.loads(path.read_bytes())
    return {
        (r["dataset"], r["seed"], r["engine"], r["protocol"]): r["score_hash"] for r in m["rows"]
    }


@_NEED
def test_a1_and_pre_a1_cells_match_the_a1_gate_matrix() -> None:
    now, then = _rows(EVIDENCE / "matrix.json"), _rows(A1_EVIDENCE / "matrix.json")
    shared = {k: v for k, v in then.items() if k[2] in ("a1", "pre-a1")}
    assert len(shared) == 16
    assert {k: now[k] for k in shared} == shared


@_NEED
def test_every_a2_review_cell_has_the_score_hash_of_a1() -> None:
    now = _rows(EVIDENCE / "matrix.json")
    a2 = {k: v for k, v in now.items() if k[2:] == ("a2", "review")}
    assert len(a2) == 5
    assert all(now[(d, s, "a1", "review")] == h for (d, s, _, _), h in a2.items())


@_NEED
def test_matrix_md_regenerates_byte_identical_from_matrix_json() -> None:
    m = orjson.loads((EVIDENCE / "matrix.json").read_bytes())
    assert M.render(m) == (EVIDENCE / "matrix.md").read_text()
    lag = orjson.loads((EVIDENCE / "lag.json").read_bytes())
    assert lag == m["lag"]


@_NEED
def test_committed_a2_constants_are_the_config_defaults() -> None:
    m = orjson.loads((EVIDENCE / "matrix.json").read_bytes())
    want = {k: getattr(EngineConfig(), k) for k in HOLD_KEYS}
    a2 = [r for r in m["rows"] if r["engine"] == "a2"]
    assert len(a2) == 10 and all(r["hold_constants"] == want for r in a2)
    lag = orjson.loads((EVIDENCE / "lag.json").read_bytes())
    assert set(lag["seeds"]) == {"0", "1", "2", "3"}
    assert all(e["a2"]["hold_constants"] == want for e in lag["seeds"].values())


def test_frozen_defaults_are_the_grid_r2_fallback_point() -> None:
    g = orjson.loads((EVIDENCE / "grid-r2.json").read_bytes())
    assert g["fallback"] == "hold-theta-w500-s3-d3-m10-nid"
    assert g["selected"] is None
    point = dict(g["points"][g["fallback"]]["overrides"])
    assert point.pop("learn_flagged") == "hold"
    cfg = EngineConfig()
    assert cfg.learn_flagged == "all"  # A2 stays opt-in
    assert point == {k: getattr(cfg, k) for k in point}
    assert "hold_cal_est" not in point  # revision 2 predates the switch
    assert cfg.hold_cal_est == "once"
    assert set(point) | {"hold_cal_est"} == set(HOLD_KEYS)


def test_revision_3_is_on_record_and_not_the_default() -> None:
    g = orjson.loads((EVIDENCE / "grid-r3.json").read_bytes())
    assert g["selected"] is None
    holds = [p for p in g["points"].values() if p["overrides"].get("learn_flagged") == "hold"]
    assert holds and all(p["overrides"]["hold_cal_est"] == "all" for p in holds)
    assert EngineConfig().hold_cal_est not in {p["overrides"]["hold_cal_est"] for p in holds}


PRE_FREEZE_HOLD = {
    "hold_cal": "skip",
    "hold_warm_n": 500,
    "hold_min_sessions": 3,
    "hold_min_days": 2,
    "hold_max_keys": 4096,
    "hold_min_share": 0.0,
    "hold_nov_count": "off",
    "hold_cal_est": "once",
}


@pytest.mark.parametrize(
    ("revision", "name", "want"),
    [
        (0, "hold-skip-w500-s3-d2", {}),
        (
            1,
            "hold-theta-w2000-s5-d3-m10",
            {
                "hold_cal": "theta",
                "hold_warm_n": 2000,
                "hold_min_sessions": 5,
                "hold_min_days": 3,
                "hold_min_share": 0.10,
            },
        ),
        (
            2,
            "hold-theta-w500-s3-d3-m10-nid",
            {
                "hold_cal": "theta",
                "hold_min_days": 3,
                "hold_min_share": 0.10,
                "hold_nov_count": "id",
            },
        ),
        (
            3,
            "hold-theta-w500-s3-d2-m05-nid-ca",
            {
                "hold_cal": "theta",
                "hold_min_share": 0.05,
                "hold_nov_count": "id",
                "hold_cal_est": "all",
            },
        ),
    ],
)
def test_point_config_starts_hold_points_from_the_pre_freeze_values(
    revision: int, name: str, want: dict[str, Any]
) -> None:
    cfg = G.point_config(name, revision)
    assert cfg.learn_flagged == "hold"
    assert {k: getattr(cfg, k) for k in PRE_FREEZE_HOLD} == {**PRE_FREEZE_HOLD, **want}


def test_point_config_keeps_the_reference_points_on_the_defaults() -> None:
    for name in ("a1", "a1-review"):
        assert G.point_config(name, 3) == EngineConfig()
