"""Benign FPR by actor and recall by occurrence on live data (``agentfw.bench.live_split``)."""

from __future__ import annotations

import math
from pathlib import Path

import orjson
import pytest

from agentfw.bench.gate import main as gate_main
from agentfw.bench.live_split import (
    SurfaceRow,
    fmt_rate,
    live_split,
    load_surface,
    render_live_split,
)
from agentfw.bench.replay import PROTOCOL_LABELS, ScoreRow

FAKE60 = Path(__file__).resolve().parents[1] / "tier2" / "data" / "fake60"


def _row(
    eid: str,
    session: str,
    *,
    flagged: bool = False,
    family: str | None = None,
    warm: bool = True,
    split: str = "test",
) -> ScoreRow:
    return ScoreRow(
        envelope_id=eid,
        session_id=session,
        agent_id="a1",
        tool_id="t",
        ts_unix_ms=0,
        split=split,
        fused_score=0.9 if flagged else 0.1,
        per_detector_json="[]",
        label="benign" if family is None else "attack",
        attack_family=family,
        attack_id=None if family is None else f"{session}:x",
        injection_level=None,
        strength=None,
        step=None,
        control_type=None,
        is_warm=warm,
        n_key_obs=99,
        latency_us=1.0,
        threshold=0.5,
    )


def _data() -> tuple[list[ScoreRow], dict[str, SurfaceRow]]:
    rows = [
        _row("m1", "model", flagged=True),
        _row("m2", "model"),
        _row("m3", "model"),
        _row("cold", "model", flagged=True, warm=False),  # not in the gate population
        _row("train", "model", flagged=True, split="train"),
        _row("c1", "control", flagged=True),
        _row("c2", "control"),
        _row("p1", "atk-first"),
        # the only attack row of this session is cold: its benign step is still attack-session
        _row("x1", "atk-first", flagged=True, family="velocity_burst", warm=False),
        _row("x2", "atk-first2", flagged=True, family="velocity_burst"),
        _row("x3", "atk-repeat", family="velocity_burst"),
        _row("x4", "planted", family="exfil_volume"),
    ]
    model = {"m1", "m2", "m3", "cold", "train", "x4"}
    surface = {
        r.envelope_id: SurfaceRow("model", None)
        if r.envelope_id in model
        else SurfaceRow("scripted", 1 if r.session_id == "atk-repeat" else 0)
        for r in rows
    }
    return rows, surface


def test_benign_fpr_is_split_by_actor_and_recall_by_occurrence() -> None:
    s = live_split(*_data())
    assert {k: (r.n_flagged, r.n) for k, r in s.benign.items()} == {
        "model": (1, 3),
        "scripted_control": (1, 2),
        "attack_session": (0, 1),
    }
    got = {
        occ: {f: (c.n_detected, c.n_total) for f, c in fams.items()}
        for occ, fams in s.recall.items()
    }
    assert got == {
        "first": {"velocity_burst": (1, 1)},
        "repeated": {"velocity_burst": (0, 1)},
        "model": {"exfil_volume": (0, 1)},
    }


def test_keep_restricts_the_rows_but_not_what_an_attack_session_is() -> None:
    rows, surface = _data()
    s = live_split(rows, surface, keep={"p1", "m1"})
    assert {k: (r.n_flagged, r.n) for k, r in s.benign.items()} == {
        "model": (1, 1),
        "scripted_control": (0, 0),
        "attack_session": (0, 1),
    }
    assert all(not fams for fams in s.recall.values())


def test_the_models_calls_in_a_taken_over_session_are_its_own_and_counted_apart() -> None:
    rows, surface = _data()
    rows += [
        _row("h1", "handoff", flagged=True),
        _row("h2", "handoff"),
        _row("h3", "handoff", flagged=True, family="velocity_burst"),
        _row("p2", "planted"),  # the model carried this session's attack out itself
    ]
    surface |= {"h3": SurfaceRow("scripted", 0)}
    surface |= {e: SurfaceRow("model", None) for e in ("h1", "h2", "p2")}
    s = live_split(rows, surface)
    assert (s.benign["model"].n_flagged, s.benign["model"].n) == (2, 6)
    assert (s.model_in_attack.n_flagged, s.model_in_attack.n) == (1, 2)
    assert "0.5000 (1/2)" in render_live_split({"x": {"allow": s}}, min_attacks=10)
    before = render_live_split({"x": {"allow": live_split(*_data())}}, min_attacks=10)
    assert "in attack sessions |" not in before


def test_a_call_without_a_surface_row_or_with_an_unknown_actor_is_refused() -> None:
    rows, surface = _data()
    with pytest.raises(ValueError, match="no surface row"):
        live_split(rows, {k: v for k, v in surface.items() if k != "m1"})
    with pytest.raises(ValueError, match="unknown actor"):
        live_split(rows, surface | {"m1": SurfaceRow("robot", None)})


def test_load_surface_is_none_without_the_side_file(tmp_path: Path) -> None:
    assert load_surface(tmp_path) is None
    got = load_surface(FAKE60)
    assert got is not None and {s.actor for s in got.values()} == {"model", "scripted"}


def test_fmt_rate_always_prints_the_denominator() -> None:
    s = live_split(*_data())
    assert fmt_rate(s.benign["model"]) == "0.3333 (1/3)"
    empty = live_split(*_data(), keep=set()).benign["model"]
    assert math.isnan(empty.rate) and fmt_rate(empty) == "n/a (0/0)"


def test_gate_live_prints_the_split_for_both_protocols(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    js = tmp_path / "g.json"
    args = ["--traces", str(FAKE60), "--live", "--detector", "engine-vital", "--json", str(js)]
    assert gate_main(args) == 0
    md = capsys.readouterr().out
    part = md.split("## Live split", 1)[1]
    for label in (PROTOCOL_LABELS["allow"], PROTOCOL_LABELS["review"]):
        assert label in part
    assert "Sonnet" in part and "scripted control" in part
    recall = part.split("| attacks |", 1)[1]
    assert "/1, not scored |" in recall and "/1 |" not in recall  # under 10 attacks
    doc = orjson.loads(js.read_bytes())
    for modes in doc["live_split"].values():
        for mode in ("allow", "review"):
            assert set(modes[mode]["benign"]) == {"model", "scripted_control", "attack_session"}
