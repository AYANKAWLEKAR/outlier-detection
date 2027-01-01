"""Live parity: a packaged run replayed on the bench path reproduces the live shadow engine.

``check_live`` reads a run's whole live call stream (recorded timestamps), replays it with
the run's own profile (``engine-vital``, ``live_hints``, the overrides in ``run.json``) under
allow-all and the ``pre_response`` view, and compares every call with the live engine's verdict.
"""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import orjson
import pytest

from agentfw.bench.dataset import live_hints
from agentfw.core.hints import ToolHint
from agentfw.pilot.firewall import profile_config
from agentfw.tier2 import package as pkg
from agentfw.tier2.__main__ import main
from agentfw.tier2.package import PackageError, check_live, package_runs


def _copy(run60: Path, tmp_path: Path) -> Path:
    dst = tmp_path / "run"
    shutil.copytree(run60, dst)
    return dst


def _hint_doc(h: ToolHint) -> dict[str, object]:
    """A hint as ``run.json`` records it (``agentfw.pilot.firewall.describe_engine``)."""
    ann = None if h.annotations is None else dataclasses.asdict(h.annotations)
    return {"kind": h.kind, "annotations": ann, "has_schema": h.has_schema}


def test_live_hints_equal_the_hints_recorded_in_run_json(run60: Path, tmp_path: Path) -> None:
    out = tmp_path / "ds"
    package_runs([run60], out, retime=False, secrets={})
    hints = live_hints(out)
    recorded = orjson.loads((run60 / "run.json").read_bytes())["firewall"]["hints"]
    assert hints
    assert set(hints) <= set(recorded)
    for tool, h in hints.items():
        assert _hint_doc(h) == recorded[tool], tool
    # every called tool has its hint
    called = {
        orjson.loads(line)["tool_id"] for line in (out / "traces.jsonl").read_bytes().splitlines()
    }
    assert called <= set(hints)
    assert {h.kind for h in hints.values()} == {"read", "write"}


def test_check_live_on_a_fake_run_has_zero_mismatches(run60: Path) -> None:
    out = check_live(run60)
    assert out["calls"] > 0 and out["mismatches"] == 0 and out["hold_routes_equal"]
    assert out["calls"] == out["live_verdicts"]
    assert out["first_mismatches"] == []
    assert out["detector"] == "engine-vital"
    assert out["score_view"] == "pre_response"
    assert out["protocol"] == "spec §5.2 allow-all"
    # non-vacuous: the live engine took hold routes and raised flags
    assert sum(out["hold_routes"]["live"].values()) > 0
    assert out["flagged"] > 0


def test_check_live_finds_a_tampered_verdict(run60: Path, tmp_path: Path) -> None:
    """Detection, measured against the untampered run's own result."""
    base = check_live(run60)
    run = _copy(run60, tmp_path)
    path = next(
        p
        for p in sorted((run / "episodes").glob("*/firewall/verdicts.jsonl"))
        if orjson.loads(p.read_bytes().splitlines()[0])["envelope_id"] not in base["mismatched_ids"]
    )
    rows = [orjson.loads(line) for line in path.read_bytes().splitlines()]
    rows[0]["result"]["fused_score"] += 1e-9  # beyond 12 places
    path.write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in rows))
    out = check_live(run)
    assert out["mismatches"] == base["mismatches"] + 1
    assert set(out["mismatched_ids"]) == {*base["mismatched_ids"], rows[0]["envelope_id"]}
    rows[0]["result"]["fused_score"] -= 1e-9 - 1e-14  # within 12 places: not a mismatch
    path.write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in rows))
    assert check_live(run)["mismatched_ids"] == base["mismatched_ids"]


def test_check_live_counts_the_hold_routes_of_hold_jsonl(run60: Path, tmp_path: Path) -> None:
    base = check_live(run60)
    run = _copy(run60, tmp_path)
    for path in sorted((run / "episodes").glob("*/firewall/hold.jsonl")):
        rows = [orjson.loads(line) for line in path.read_bytes().splitlines()]
        if rows:
            rows[0]["hold_route"] = "held"
            path.write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in rows))
            break
    out = check_live(run)
    assert out["mismatches"] == base["mismatches"]
    assert out["hold_routes"]["live"]["held"] == base["hold_routes"]["live"]["held"] + 1
    assert out["hold_routes"]["replay"] == base["hold_routes"]["replay"]
    assert out["hold_routes_equal"] is False


def test_check_live_refuses_a_resumed_run(run60: Path, tmp_path: Path) -> None:
    run = _copy(run60, tmp_path)
    (run / "resume-0001.json").write_bytes(b"{}")
    with pytest.raises(PackageError, match="resumed"):
        check_live(run)


@pytest.mark.parametrize("order", ["recorded", "attacks-early"])
def test_check_live_refuses_a_packaged_dataset(run60: Path, tmp_path: Path, order: str) -> None:
    package_runs([run60], tmp_path / "ds", secrets={}, order=order)
    with pytest.raises(PackageError, match=f"packaged dataset \\(order '{order}'\\)"):
        check_live(tmp_path / "ds")


def test_check_live_refuses_a_recorded_config_it_cannot_rebuild(
    run60: Path, tmp_path: Path
) -> None:
    run = _copy(run60, tmp_path)
    doc = orjson.loads((run / "run.json").read_bytes())
    doc["firewall"]["config"]["tau"] = 0.5
    (run / "run.json").write_bytes(orjson.dumps(doc))
    with pytest.raises(PackageError, match="config"):
        check_live(run)


def test_cli_check_live(run60: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    env = ["--env-file", str(tmp_path / "absent.env")]
    want = check_live(run60)
    ok = want["mismatches"] == 0 and want["hold_routes_equal"]
    assert main(["check-live", str(run60), *env]) == (0 if ok else 1)
    text = capsys.readouterr().out
    assert f"{want['mismatches']} mismatch(es)" in text and "spec §5.2 allow-all" in text
    assert "score view `pre_response`" in text and "engine-vital (hold-stream profile" in text
    run = _copy(run60, tmp_path)
    (run / "resume-0001.json").write_bytes(b"{}")
    assert main(["check-live", str(run), *env]) == 1
    assert "resumed" in capsys.readouterr().err


def test_the_bench_path_reproduces_the_live_engine_on_the_recorded_calls(run60: Path) -> None:
    """The replay ``check_live`` runs (``engine-vital``, live hints, allow-all, ``pre_response``),
    on the calls as the proxy recorded them (session ids as packaged, the filesystem root not
    replaced): every verdict and the hold routes equal the live engine's. Localises a
    ``check_live`` mismatch to what packaging changes in the calls."""
    from agentfw.bench.dataset import live_hints_from_schemas
    from agentfw.bench.replay import SplitSpec, replay
    from agentfw.core.envelope import RawCall
    from agentfw.core.schemas import load_schemas

    doc = orjson.loads((run60 / "run.json").read_bytes())
    calls: list[RawCall] = []
    live: dict[str, dict[str, object]] = {}
    schemas = {}
    routes: dict[str, int] = dict.fromkeys(pkg._HOLD_ROUTES, 0)
    for item in doc["plan"]:
        fw = run60 / "episodes" / item["episode_id"] / "firewall"
        if not (fw / "calls.jsonl").is_file():
            continue
        calls += [
            RawCall.model_validate_json(line).model_copy(
                update={"session_id": f"{doc['run_id']}/{item['episode_id']}"}
            )
            for line in (fw / "calls.jsonl").read_bytes().splitlines()
        ]
        for line in (fw / "verdicts.jsonl").read_bytes().splitlines():
            v = orjson.loads(line)
            live[v["envelope_id"]] = pkg._live_view(v["result"])
        for line in (fw / "hold.jsonl").read_bytes().splitlines():
            r = orjson.loads(line)["hold_route"]
            if r:
                routes[r] += 1
        schemas.update(load_schemas(fw / "schemas.jsonl"))
    _, det = pkg._profile_engine(doc["firewall"], live_hints_from_schemas(schemas))
    rows = replay(calls, {}, det, SplitSpec(), outcomes="allow", score_view="pre_response")
    assert len(rows) == len(live) == 350
    assert [
        r.envelope_id for r in rows if pkg._differs(live[r.envelope_id], pkg._replay_view(r))
    ] == []
    assert {k: det.hold_stats()[k] for k in routes} == routes
    assert sum(routes.values()) > 0


def test_a_run_whose_classification_differs_from_the_declared_one_replays_with_ours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The live engine's hints are our classification; packaging carries it into
    ``schemas.jsonl`` (the served annotations kept beside it as ``declared``), so ``live_hints``
    and ``check_live`` reproduce the live engine."""
    import functools

    import anyio

    from agentfw.core.schemas import ToolSchema
    from agentfw.tier2 import runner
    from agentfw.tier2.evaluate import evaluate_run
    from agentfw.tier2.pins import load_pin
    from agentfw.tier2.runner import RunConfig, collect
    from agentfw.tier2.scripted import ScriptedTier2Model
    from tests.tier2.conftest import counting_clock, fake_boxes, no_sleep
    from tests.tier2.test_runner import _reclassified_fs

    real = load_pin
    monkeypatch.setattr(
        runner, "load_pin", lambda server: _reclassified_fs() if server == "fs" else real(server)
    )
    run = tmp_path / "run"
    cfg = RunConfig(
        out_dir=run,
        run_id="rc",
        agents=("docs-editor",),
        episodes_per_agent=3,
        quiet_first=0,
        attack_rate=0.0,
        plant_rate=0.0,
        control_rate=0.0,
    )
    boxes = fake_boxes(run, tmp_path / "root")
    anyio.run(
        functools.partial(
            collect,
            cfg,
            boxes,
            ScriptedTier2Model("comply"),
            clock_ms=counting_clock(),
            id_seed=0,
            sleep=no_sleep,
        )
    )
    evaluate_run(run)
    recorded = orjson.loads((run / "run.json").read_bytes())["firewall"]["hints"]
    assert recorded["fs.create_directory"]["annotations"]["destructive"] is True

    out = tmp_path / "ds"
    package_runs([run], out, retime=False, secrets={})
    rows = [orjson.loads(x) for x in (out / "schemas.jsonl").read_bytes().splitlines()]
    row = next(r for r in rows if r["tool_id"] == "fs.create_directory")
    assert row["annotations"]["destructiveHint"] is True
    assert row["declared"]["destructiveHint"] is False
    served = ToolSchema.capture(
        row["tool_id"],
        row["input_schema"],
        ToolSchema.from_row({**row, "annotations": row["declared"]}).annotations,
        0,
    )
    assert row["declared_hash"] == served.hash
    sc = ToolSchema.from_row(row)  # the row's hash is the hash of its own contents
    assert ToolSchema.capture(sc.tool_id, sc.input_schema, sc.annotations, 0).hash == row["hash"]
    untouched = [r for r in rows if r["tool_id"] != "fs.create_directory"]
    assert untouched and all("declared" not in r for r in untouched)

    hints = live_hints(out)
    for tool, h in hints.items():
        assert _hint_doc(h) == recorded[tool], tool
    got = check_live(run)
    assert got["calls"] > 0 and got["mismatches"] == 0 and got["hold_routes_equal"]


def _firewall_doc(**config: object) -> dict[str, object]:
    cfg, enabled = profile_config("hold-stream")
    recorded = orjson.loads(orjson.dumps(dataclasses.asdict(cfg)))
    recorded.update(config)
    return {"profile": "hold-stream", "config": recorded, "enabled": sorted(enabled)}


def test_a_run_recorded_before_a_config_field_existed_still_rebuilds() -> None:
    fw = _firewall_doc()
    del fw["config"]["cal_warm_ceiling"]  # type: ignore[attr-defined]
    _, det = pkg._profile_engine(fw, {})
    assert det.cfg.cal_warm_ceiling is None


def test_a_missing_field_that_is_not_at_its_default_is_refused_and_named() -> None:
    fw = _firewall_doc()
    del fw["config"]["learn_flagged"]  # type: ignore[attr-defined]  # the profile sets "hold"
    with pytest.raises(pkg.PackageError, match=r"fields \['learn_flagged'\]"):
        pkg._profile_engine(fw, {})


@pytest.mark.parametrize("extra", [{"no_such_field": 1}, {"cal_alpha": 0.01}])
def test_an_unknown_or_different_recorded_field_is_refused_and_named(
    extra: dict[str, object],
) -> None:
    with pytest.raises(pkg.PackageError, match=next(iter(extra))):
        pkg._profile_engine(_firewall_doc(**extra), {})


def test_a_run_without_a_recorded_config_is_refused() -> None:
    with pytest.raises(pkg.PackageError, match="is not the hold-stream profile"):
        pkg._profile_engine({"profile": "hold-stream"}, {})
