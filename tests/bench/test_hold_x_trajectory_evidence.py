"""The evidence script for hold mode with the lifted trajectory switches
(``docs/decisions/evidence/hold-x-trajectory/measure.py``, decision 014).

Every run of the script is replayed here on a tiny generated dataset (no SW1, no bench traces):
the round trip ``run`` -> ``summary``, the dataset guards, the catalog-kind hints and what
``results.json`` may hold.
"""

from __future__ import annotations

import importlib.util
import shutil
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import orjson
import pytest

from agentfw.bench.ci_regress import CI_DATASET
from agentfw.bench.dataset import dataset_id, load_dir, load_schema_hints
from agentfw.bench.replay import PROTOCOL_LABELS
from agentfw.core.config import EngineConfig
from agentfw.core.engine import Engine
from agentfw.synth.generate import generate
from agentfw.synth.load import load_catalog

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/decisions/evidence/hold-x-trajectory"
RECORDED = (
    ROOT / "docs/decisions/evidence/a2-gate/post-fix-check/hold-theta-w500-s3-d3-m10-nid.json"
)
ALLOW, REVIEW = PROTOCOL_LABELS["allow"], PROTOCOL_LABELS["review"]


def _measure() -> ModuleType:
    spec = importlib.util.spec_from_file_location("hold_x_trajectory", EVIDENCE / "measure.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # importing must not run the script
    return mod


M = _measure()


def _json(p: Path) -> dict[str, Any]:
    out: dict[str, Any] = orjson.loads(p.read_bytes())
    return out


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, Path, Path]]:
    """``(dataset, bench root, out)``: every run id of the script on one tiny dataset, which
    also stands in for the bench's ``seed-0``. The two dataset guards are pointed at it while
    the runs are taken and put back afterwards."""
    root = tmp_path_factory.mktemp("hold_x_trajectory")
    ds, bench, out = root / "ds", root / "bench", root / "out"
    generate(CI_DATASET, ds)
    shutil.copytree(ds, bench / "seed-0")
    sha = _json(ds / "manifest.json")["files"]["traces.jsonl"]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(M, "SW1_ID_PREFIX", dataset_id(ds)[:12])
        mp.setattr(M, "BENCH_SHA_PREFIX", sha[:12])
        for name, spec in M.RUNS.items():
            args = ["--bench-traces", str(bench)] if spec.dataset == "bench" else []
            assert M.main(["run", name, "--traces", str(ds), *args, "--out", str(out)]) == 0
    assert M.main(["summary", "--out", str(out), "--evidence", str(RECORDED)]) == 0
    yield ds, bench, out


def _strings(x: Any) -> Iterator[str]:
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)


# -- the run table -------------------------------------------------------------------------------


def test_run_table_is_the_briefed_set() -> None:
    assert M.HOLD == {"learn_flagged": "hold"}
    assert M.SET == {"br_mode": "score", "escalate": True, "sessions": True}
    both = {**M.HOLD, **M.SET}
    want = {
        "m0-hold": (M.HOLD, "allow", "schemas", "sw1", False),
        "m0-hold-nohints": (M.HOLD, "allow", "none", "sw1", False),
        "m1-hold-set": (both, "allow", "schemas", "sw1", False),
        "a1-default": ({}, "allow", "schemas", "sw1", False),
        "m3-set": (M.SET, "allow", "schemas", "sw1", False),
        "m2-set-review": (M.SET, "review", "schemas", "sw1", False),
        "m2-hold-set-review": (both, "review", "schemas", "sw1", False),
        "k0-hold-kinds": (M.HOLD, "allow", "kinds", "sw1", False),
        "k1-hold-set-kinds": (both, "allow", "kinds", "sw1", False),
        "m4-lag-hold": (M.HOLD, "allow", "none", "sw1", True),
        "m4-lag-hold-set": (both, "allow", "schemas", "sw1", True),
        "b-set-allow": (M.SET, "allow", "schemas", "bench", False),
        "b-set-review": (M.SET, "review", "schemas", "bench", False),
        "b-hold-set-allow": (both, "allow", "schemas", "bench", False),
        "b-hold-set-review": (both, "review", "schemas", "bench", False),
    }
    got = {n: (dict(s.overrides), s.outcomes, s.hints, s.dataset, s.lag) for n, s in M.RUNS.items()}
    assert got == want
    for spec in M.RUNS.values():  # every config builds: hold runs with the three switches
        Engine(EngineConfig().replace(**spec.overrides))
    assert M.SW1_ID_PREFIX == "a455b10c705d" and M.BENCH_SHA_PREFIX == "1d4c1873497b"


# -- run: what a file records --------------------------------------------------------------------


def test_gate_style_run_records_hashes_counts_and_rates(tiny: tuple[Path, Path, Path]) -> None:
    ds, _, out = tiny
    r = _json(out / "m1-hold-set.json")
    raws, _, manifest = load_dir(ds)
    assert r["id"] == "m1-hold-set" and r["kind"] == "gate" and r["dataset"] == "sw1"
    assert r["protocol"] == ALLOW and r["traces"] == "ds"
    assert r["dataset_id"] == dataset_id(ds)[:12]
    assert r["manifest_traces_sha"] == manifest.files["traces.jsonl"][:12]
    assert r["schema_hints_loaded"] is True and r["kinds_declared"] is False
    assert r["overrides"] == {**M.HOLD, **M.SET} and r["n_rows"] == len(raws)
    for h in ("score_hash", "threshold_hash", "decision_hash"):
        assert len(r[h]) == 12
    assert set(r["gate_preview"]) == {"cells", "min_recall", "benign_fpr", "control_fpr"}
    assert set(r["hold_stats"]) >= {"held", "learned_established", "learned_cold"}
    assert len(r["store"]["non_session_hash"]) == 12
    assert r["store"]["session_records"] > 0 and r["store"]["non_session_records"] > 0
    assert set(r["session_stats"]) == {"halted_stored", "halted_evicted"}
    act = r["session_activity"]
    cfg = EngineConfig()
    assert (act["theta_warn"], act["theta_halt"]) == (cfg.theta_warn, cfg.theta_halt)
    assert act["rows_with_density"] == len(raws)
    assert set(act["sessions"]) == {"benign", "runaway", "attacked"}
    for c in act["sessions"].values():
        assert 0 <= c["halt"] <= c["warn"] <= c["evaluated"] <= c["n"]
        for k in ("warn", "halt"):
            if c["evaluated"]:
                assert c[f"{k}_rate"] == pytest.approx(c[k] / c["evaluated"])
            else:
                assert c[f"{k}_rate"] is None
    assert act["benign_false_halt_rate"] == act["sessions"]["benign"]["halt_rate"]
    assert act["escalated_rows"] > 0 and act["flags"] and all(act["flags"].values())
    kinds = r["tool_kinds"]
    assert kinds["pairs"] == len({(x.agent_id, x.tool_id) for x in raws})
    assert kinds["pairs"] == (
        kinds["agree"]
        + kinds["declared_read_learned_write"]
        + kinds["declared_write_learned_read"]
        + kinds["not_in_catalog"]
    )
    assert r["wall_s"] > 0


def test_runs_without_the_session_switch_record_no_session_activity(
    tiny: tuple[Path, Path, Path],
) -> None:
    r = _json(tiny[2] / "m0-hold.json")
    assert r["store"]["session_records"] == 0
    act = r["session_activity"]
    assert act["rows_with_density"] == 0 and act["escalated_rows"] == 0
    assert act["benign_false_halt_rate"] is None
    assert all(c["evaluated"] == 0 and c["halt_rate"] is None for c in act["sessions"].values())
    assert sum(c["n"] for c in act["sessions"].values()) > 0


def test_hint_columns_follow_the_run_table(tiny: tuple[Path, Path, Path]) -> None:
    out = tiny[2]
    got = {
        n: (r["schema_hints_loaded"], r["kinds_declared"])
        for n in M.RUNS
        for r in [_json(out / f"{n}.json")]
    }
    want = {n: (s.hints != "none", s.hints == "kinds") for n, s in M.RUNS.items()}
    assert got == want
    k0 = _json(out / "k0-hold-kinds.json")["tool_kinds"]
    assert k0["agree"] == k0["pairs"]  # a declared kind is the kind the detector reports


def test_review_runs_carry_the_review_label_and_hold_nothing(
    tiny: tuple[Path, Path, Path],
) -> None:
    for n in ("m2-set-review", "m2-hold-set-review", "b-set-review", "b-hold-set-review"):
        r = _json(tiny[2] / f"{n}.json")
        assert r["protocol"] == REVIEW and r["hold_stats"]["held"] == 0
    b = _json(tiny[2] / "b-hold-set-allow.json")
    assert b["dataset"] == "bench" and b["traces"] == "bench/seed-0" and b["protocol"] == ALLOW


def test_lag_runs_record_the_probe_detail_and_the_three_lags(
    tiny: tuple[Path, Path, Path],
) -> None:
    probes = {"novelty", "magnitude", "velocity"}
    for n, hinted in (("m4-lag-hold", False), ("m4-lag-hold-set", True)):
        r = _json(tiny[2] / f"{n}.json")
        assert r["kind"] == "lag" and r["protocol"] == ALLOW
        assert r["schema_hints_loaded"] is hinted and r["kinds_declared"] is False
        assert set(r["lag"]) == set(r["lag_detail"]) == probes
        assert r["lag"] == {p: d["lag"] for p, d in r["lag_detail"].items()}
        assert all("probe_n" in d and "control" in d for d in r["lag_detail"].values())


def test_lag_run_passes_the_dataset_hints_only_to_the_set_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generate(CI_DATASET, tmp_path / "ds")
    monkeypatch.setattr(M, "SW1_ID_PREFIX", dataset_id(tmp_path / "ds")[:12])
    seen: list[dict[str, Any]] = []

    def fake(traces: Path, cfg: EngineConfig, outcomes: str, **kw: Any) -> dict[str, Any]:
        seen.append({"cfg": cfg, "outcomes": outcomes, **kw})
        return {"novelty": {"lag": 1}, "magnitude": {"lag": 2}, "velocity": {"lag": 3}}

    monkeypatch.setattr(M, "measure_detailed", fake)
    for n in ("m4-lag-hold", "m4-lag-hold-set"):
        M.run(n, tmp_path / "ds", None, tmp_path / "out")
    hold = EngineConfig().replace(**M.HOLD)
    assert seen[0] == {"cfg": hold, "outcomes": "allow"}  # as the probe builds it today
    assert seen[1]["cfg"] == hold.replace(**M.SET) and seen[1]["outcomes"] == "allow"
    assert seen[1]["hints"] == load_schema_hints(tmp_path / "ds")
    assert _json(tmp_path / "out/m4-lag-hold.json")["lag"] == {
        "novelty": 1,
        "magnitude": 2,
        "velocity": 3,
    }


# -- summary -------------------------------------------------------------------------------------


def test_summary_round_trip_on_the_tiny_dataset(tiny: tuple[Path, Path, Path]) -> None:
    out = tiny[2]
    res = _json(out / "results.json")
    c = res["comparisons"]
    assert res["missing_runs"] == [] and set(res["runs"]) == set(M.RUNS)
    # 2: hold with the set scores, decides and learns as hold alone
    m1 = c["M1"]
    assert m1["equal"] is True and m1["first_difference"] is None
    assert m1["left"] == "m1-hold-set" and m1["right"] == "m0-hold"
    assert set(m1["fields"]) == {
        "dataset_id",
        "score_hash",
        "threshold_hash",
        "decision_hash",
        "hold_stats",
        "non_session_store_hash",
        "gate_preview",
    }
    act = m1["activity"]
    assert act["session_records"] > 0 and act["rows_with_density"] > 0
    assert m1["non_vacuous"] is (min(act.values()) > 0)
    assert act["held"] == _json(out / "m1-hold-set.json")["hold_stats"]["held"]
    # 1: the tiny dataset is not SW1, so the recorded evidence does not reproduce, and says where
    m0 = c["M0"]
    assert m0["reproduces_evidence"]["equal"] is False
    assert m0["reproduces_evidence"]["first_difference"]["field"] == "dataset_id"
    assert m0["hints_change_nothing"]["equal"] is True
    # 3: the review pair
    m2 = c["M2"]
    assert m2["equal"] is True and m2["held"] == 0 and m2["held_is_zero"] is True
    assert set(m2["fields"]) == {"dataset_id", "score_hash", "threshold_hash", "decision_hash"}
    # 4: report only
    assert set(c["M3"]["runs"]) == {"m3-set", "m1-hold-set"}
    for side in c["M3"]["runs"].values():
        assert set(side["sessions"]) == {"benign", "runaway", "attacked"}
    # 5: the lag pair
    assert c["M4"]["reproduces_evidence"]["equal"] is False
    assert c["M4"]["hold_set_equals_hold"]["equal"] is True
    # 6: declared kinds
    assert c["K"]["equal"] is True and c["K"]["left"] == "k1-hold-set-kinds"
    assert set(c["K"]["kinds_against_no_kinds"]["runs"]) == {"k0-hold-kinds", "m0-hold"}
    # 7: the bench pairs, report only
    assert set(c["bench"]) == {ALLOW, REVIEW}
    assert c["bench"][REVIEW]["scores_identical"] is True
    for side in c["bench"][ALLOW]["runs"].values():
        assert {"benign_false_halt_rate", "halt_recall", "sessions", "hold_stats"} <= set(side)
    # 8: tool kinds side by side
    assert set(c["tool_kinds"]) == {"a1-default", "m0-hold", "m1-hold-set"}


def test_m1_is_not_vacuous_once_calls_are_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tiny dataset never warms a calibrator (``hold_warm_n``), so nothing is held on it. With
    five times the sessions calls are held, and hold with the set still equals hold alone."""
    ds = tmp_path / "ds"
    generate(CI_DATASET.model_copy(update={"max_sessions": 1000}), ds)
    monkeypatch.setattr(M, "SW1_ID_PREFIX", dataset_id(ds)[:12])
    for n in ("m0-hold", "m1-hold-set"):
        M.run(n, ds, None, tmp_path / "out")
    m1 = M.summary(tmp_path / "out", RECORDED)["comparisons"]["M1"]
    assert m1["equal"] is True and m1["first_difference"] is None
    assert m1["non_vacuous"] is True and min(m1["activity"].values()) > 0


def test_summary_names_the_first_difference(tiny: tuple[Path, Path, Path], tmp_path: Path) -> None:
    out = tmp_path / "out"
    shutil.copytree(tiny[2], out)
    r = _json(out / "m1-hold-set.json")
    r["hold_stats"]["held"] += 1
    (out / "m1-hold-set.json").write_bytes(orjson.dumps(r))
    m1 = M.summary(out, RECORDED)["comparisons"]["M1"]
    assert m1["equal"] is False
    d = m1["first_difference"]
    assert d["field"] == "hold_stats.held" and d["left"] == d["right"] + 1


def test_summary_of_a_subset_marks_the_other_comparisons_not_run(
    tiny: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    have = ("m0-hold", "m1-hold-set", "m2-set-review", "m2-hold-set-review")
    for n in have:
        shutil.copy(tiny[2] / f"{n}.json", out / f"{n}.json")
    res = M.summary(out, RECORDED)
    c = res["comparisons"]
    assert c["M1"]["equal"] is True and c["M2"]["equal"] is True
    assert c["M4"]["reproduces_evidence"] == {"status": "not run", "missing": ["m4-lag-hold"]}
    assert c["M4"]["hold_set_equals_hold"]["missing"] == ["m4-lag-hold-set", "m4-lag-hold"]
    assert c["K"]["status"] == "not run" and c["bench"][ALLOW]["status"] == "not run"
    assert c["M0"]["reproduces_evidence"] == {"status": "not run", "missing": ["m0-hold-nohints"]}
    assert res["missing_runs"] == [n for n in M.RUNS if n not in have]
    assert _json(out / "results.json") == res


def test_results_hold_no_row_data_and_no_absolute_path(tiny: tuple[Path, Path, Path]) -> None:
    ds, _, out = tiny
    raws, _, _ = load_dir(ds)
    text = (out / "results.json").read_text()
    assert len(text) < 100_000  # small enough to commit
    ids = {r.envelope_id for r in raws} | {r.session_id for r in raws}
    strings = set(_strings(orjson.loads(text)))
    assert not ids & strings
    files = [out / "results.json", *(out / f"{n}.json" for n in M.RUNS)]
    for f in files:
        body = f.read_text()
        assert str(ds.parent) not in body and str(Path.home()) not in body
        assert not [s for s in _strings(orjson.loads(body)) if s.startswith(("/", "~"))]
    res = _json(out / "results.json")
    assert res["evidence"] == RECORDED.name and res["out"] == "out"
    assert "selection-style input, not a gate result" in res["note"]
    assert "gate pass" not in text.lower()


# -- dataset guards ------------------------------------------------------------------------------


def test_run_refuses_a_dataset_that_is_not_sw1_seed_0(tmp_path: Path) -> None:
    generate(CI_DATASET, tmp_path / "ds")
    with pytest.raises(SystemExit, match="a455b10c705d"):
        M.run("m0-hold", tmp_path / "ds", None, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("name", ["sw1-seed1", "sw1_seed2", "seed-3", "sw1-sens-seed10"])
def test_run_never_opens_a_directory_named_for_another_seed(tmp_path: Path, name: str) -> None:
    # the directory does not exist: a refusal that had opened it would be a FileNotFoundError
    with pytest.raises(SystemExit, match="seed 0 only"):
        M.run("m0-hold", tmp_path / name, None, tmp_path / "out")


def test_bench_run_refuses_another_bench_dataset_and_reads_seed_0_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generate(CI_DATASET, tmp_path / "bench/seed-0")
    (tmp_path / "bench/seed-1").mkdir()  # empty: opening it would fail
    with pytest.raises(SystemExit, match="1d4c1873497b"):
        M.run("b-set-review", None, tmp_path / "bench", tmp_path / "out")
    with pytest.raises(SystemExit, match="--bench-traces"):
        M.run("b-set-review", tmp_path / "bench/seed-0", None, tmp_path / "out")
    sha = _json(tmp_path / "bench/seed-0/manifest.json")["files"]["traces.jsonl"]
    monkeypatch.setattr(M, "BENCH_SHA_PREFIX", sha[:12])
    M.run("b-set-review", None, tmp_path / "bench", tmp_path / "out")
    assert _json(tmp_path / "out/b-set-review.json")["manifest_traces_sha"] == sha[:12]


def test_cli_rejects_an_unknown_id(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        M.main(["run", "m9", "--traces", "x", "--out", "y"])
    assert "m9" in capsys.readouterr().err


# -- the catalog-kind hints ----------------------------------------------------------------------


def test_catalog_kind_hints_give_every_catalog_tool_its_declared_kind(
    tiny: tuple[Path, Path, Path],
) -> None:
    catalog = load_catalog()
    schema = load_schema_hints(tiny[0])
    hints = M.catalog_kind_hints(schema, catalog)
    assert set(hints) == set(schema) | set(catalog)
    assert {t: hints[t].kind for t in catalog} == {t: s.kind for t, s in catalog.items()}
    assert {s.kind for s in catalog.values()} == {"read", "write"}
    for t, h in schema.items():  # nothing but the kind changes
        assert h.kind is None
        assert (hints[t].annotations, hints[t].has_schema) == (h.annotations, h.has_schema)
        assert dict(hints[t].field_hints) == dict(h.field_hints)
    bare = M.catalog_kind_hints({}, catalog)  # a tool without a captured schema still gets one
    assert {t: bare[t].kind for t in catalog} == {t: s.kind for t, s in catalog.items()}
