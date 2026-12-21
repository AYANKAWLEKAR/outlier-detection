"""Live parity: a packaged run replayed on the bench path reproduces the live shadow engine.

``check_live`` packages a run in memory (recorded timestamps), replays it with the run's own
profile (``engine-vital``, ``live_hints``, the overrides in ``run.json``) under allow-all and the
``pre_response`` view, and compares every call with the verdict the live engine recorded.
"""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import orjson
import pytest

from agentfw.bench.dataset import live_hints
from agentfw.core.hints import ToolHint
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
    from agentfw.tier2 import package as pkg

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
