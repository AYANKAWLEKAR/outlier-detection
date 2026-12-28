"""Configuration matrix and the triage CLI (Task 4.3) on the committed ``fake60`` dataset."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import orjson
import pytest

from agentfw.bench.ablation import replay_detector
from agentfw.bench.dataset import live_hints, load_dir
from agentfw.bench.gate import LIVE_MAGNITUDE_WITHHELD, gate_matrix
from agentfw.bench.latency import DIAGNOSTIC_LINE, LatencyReport, PassStats
from agentfw.bench.live_split import SurfaceRow, load_surface
from agentfw.bench.replay import PROTOCOL_LABELS, OutcomeMode, ScoreRow, SplitSpec, replay
from agentfw.core.config import PROFILES, EngineConfig
from agentfw.core.engine import Engine
from agentfw.core.envelope import ActionEnvelope, DetectorResult, Outcome
from agentfw.tier2.triage import matrix as mmod
from agentfw.tier2.triage.__main__ import ALL_FILES, main
from agentfw.tier2.triage.matrix import (
    BASELINES,
    CONFIGS,
    LatencyPlan,
    MatrixCell,
    attack_rates,
    build_engine,
    render_latency,
    render_matrix,
    replay_recorded,
    run_matrix,
    state_cells,
)
from agentfw.tier2.triage.saturation import learned_counts

FAKE60 = Path(__file__).resolve().parents[2] / "tier2" / "data" / "fake60"
SMALL = LatencyPlan(n_warm=50, n_timed=100, passes=1, tile_to=200)
LABELS = (PROTOCOL_LABELS["allow"], PROTOCOL_LABELS["review"])


@pytest.fixture(scope="module")
def live_cells() -> dict[str, MatrixCell]:
    return run_matrix(
        FAKE60, [*CONFIGS, "isolation_forest"], score_view="pre_response", live=True, latency=SMALL
    )


def test_configs_are_the_existing_switches_verbatim() -> None:
    assert {
        "default": ("engine", {}, False),
        "kinds": ("engine", {}, True),
        "hold": ("engine", {"learn_flagged": "hold"}, True),
        "hold-ceiling-95": (
            "engine",
            {"learn_flagged": "hold", "cal_warm_ceiling": 0.95},
            True,
        ),
        "hold-ceiling-95-read": (
            "engine",
            {"learn_flagged": "hold", "cal_warm_ceiling": 0.95, "seq_read_index": True},
            True,
        ),
        "hold-ceiling-95-read-block": (
            "engine",
            {
                "learn_flagged": "hold",
                "cal_warm_ceiling": 0.95,
                "seq_read_index": True,
                "rule_block": True,
            },
            True,
        ),
        "hold-fixed": ("engine", dict(PROFILES["hold-fixed"]), True),
        "strict": ("engine", dict(PROFILES["strict"]), True),
        "hold-stream": (
            "engine-vital",
            {"learn_flagged": "hold", "sessions": True, "br_mode": "score", "escalate": True},
            True,
        ),
        "br-score": ("engine", {"br_mode": "score"}, True),
        "flow-ledger": ("engine", {"flow_ledger": True}, True),
        "age-discount": ("engine", {"seq_age_discount": True}, True),
        "censor-winsorize-500": (
            "engine",
            {"cal_censor": "winsorize", "cal_censor_min_n": 500},
            True,
        ),
    } == CONFIGS
    assert BASELINES == ("isolation_forest", "llm_judge")


@pytest.mark.parametrize("name", sorted(CONFIGS))
@pytest.mark.parametrize("live", [False, True])
def test_every_config_builds_an_engine(name: str, live: bool) -> None:
    detector, over, kinds = CONFIGS[name]
    eng = build_engine(name, FAKE60, live=live)
    assert isinstance(eng, Engine)
    assert eng.cfg == EngineConfig().replace(**over)
    declared = {t: h.kind for t, h in eng.hints.items() if h.kind is not None}
    if kinds or live:  # live data: declared kinds are always passed
        assert eng.hints == live_hints(FAKE60)
        assert declared  # non-vacuous: fake60 declares kinds
    else:
        assert declared == {}  # the bench's schema hints carry no kind
    vital = "vital" in eng.enabled
    assert vital == (detector == "engine-vital")


def test_run_matrix_on_fake60_returns_both_protocols_for_every_name(
    live_cells: dict[str, MatrixCell],
) -> None:
    # live data: declared kinds are always passed, so "default" coincides with "kinds" and is out
    assert list(live_cells) == [n for n in CONFIGS if n != "default"] + ["isolation_forest"]
    hints = live_hints(FAKE60)
    for name, cell in live_cells.items():
        assert list(cell.protocols) == ["allow", "review"], name
        for p in cell.protocols.values():
            assert p.gate.cells  # gate cells for every family the dataset has
            assert 0.0 <= p.gate.benign_fpr <= 1.0
        if name in CONFIGS:
            detector, over, _ = CONFIGS[name]
            assert cell.detector == detector and cell.kinds is True
            want = gate_matrix(
                FAKE60,
                EngineConfig().replace(**over),
                detector=detector,
                hints=hints,
                score_view="pre_response",
            )
            for mode in ("allow", "review"):
                assert orjson.dumps(cell.protocols[mode].gate) == orjson.dumps(want[mode])
                sat = cell.protocols[mode]
                assert sat.saturated_agents is not None
                assert 0 <= sat.saturated_agents <= sat.n_warm_agents
            lat = cell.latency
            assert lat is not None and lat.what == "score" and lat.config == name
            assert lat.n_timed == SMALL.n_timed and len(lat.passes) == SMALL.passes
            assert math.isfinite(lat.load1_before) and math.isfinite(lat.load1_after)
        else:
            assert cell.latency is None  # baselines are not engines: no Engine.score timing
    # different switches give different results somewhere (the matrix is not one row repeated)
    dumps = {orjson.dumps(c.protocols["allow"].gate) for c in live_cells.values()}
    assert len(dumps) > 1


def test_run_matrix_keeps_default_off_live_and_refuses_unknown_names() -> None:
    cells = run_matrix(FAKE60, ["default"], score_view="full", live=False, latency=None)
    assert list(cells) == ["default"] and cells["default"].kinds is False
    assert cells["default"].latency is None
    want = gate_matrix(FAKE60, EngineConfig())  # the bench's path: schema hints, full view
    assert orjson.dumps(cells["default"].protocols["allow"].gate) == orjson.dumps(want["allow"])
    with pytest.raises(KeyError, match="unknown matrix name"):
        run_matrix(FAKE60, ["nope"], score_view="full", live=False, latency=None)
    with pytest.raises(ValueError, match="judge ceiling"):
        run_matrix(FAKE60, ["llm_judge"], score_view="full", live=False, latency=None)


class _StubJudge:
    """A judge stand-in: scores by the tool name's length, counts the calls it scored."""

    def __init__(self) -> None:
        self.scored = 0

    def reset(self) -> None:
        self.scored = 0

    def score(self, e: ActionEnvelope) -> DetectorResult:
        self.scored += 1
        score = min(1.0, len(e.tool_id) / 40.0)
        return DetectorResult(fused_score=score, per_detector=(), reasons=(), latency_us=0.0)

    def update(self, e: ActionEnvelope, outcome: Outcome) -> None:
        return None

    def state_bytes(self) -> int:
        return 0


def test_llm_judge_row_only_with_a_judge_ceiling_on_a_stratified_sample() -> None:
    judge = _StubJudge()
    cells = run_matrix(
        FAKE60,
        ["isolation_forest"],
        score_view="pre_response",
        live=True,
        latency=None,
        judge=judge,
        judge_ceiling=40,
    )
    assert list(cells) == ["isolation_forest", "llm_judge"]
    jc = cells["llm_judge"]
    assert jc.sample_n is not None and 0 < jc.sample_n <= 40
    assert judge.scored == jc.sample_n  # reset per protocol: only the last pass is counted
    assert list(jc.protocols) == ["allow", "review"]
    md = render_matrix(cells, live=True, score_view="pre_response", rates=attack_rates(FAKE60))
    assert "llm_judge" in md and f"stratified sample of {jc.sample_n}" in md
    with pytest.raises(ValueError, match="judge"):
        run_matrix(FAKE60, [], score_view="full", live=False, latency=None, judge_ceiling=40)


def test_matrix_withholds_magnitude_cell_on_live_data(live_cells: dict[str, MatrixCell]) -> None:
    md = render_matrix(live_cells, live=True, score_view="pre_response", rates=None)
    # one magnitude cell per row and protocol, each withheld; the numbers are never printed
    assert md.count(LIVE_MAGNITUDE_WITHHELD) == 2 * len(live_cells)
    for cell in live_cells.values():
        for p in cell.protocols.values():
            c = p.gate.cells.get("magnitude_spike")
            if c is not None and c.n_total:
                assert f"({c.n_detected}/{c.n_total}); {c.among_reasons_share:.2f}" not in md
    # off live data the magnitude cell is withheld too (the matrix carries no companion rows)
    off = render_matrix(live_cells, live=False, score_view="pre_response", rates=None)
    assert LIVE_MAGNITUDE_WITHHELD not in off
    assert off.count(mmod.OFFLINE_MAGNITUDE_WITHHELD) == 2 * len(live_cells)


def test_cells_under_10_attacks_print_not_scored(live_cells: dict[str, MatrixCell]) -> None:
    md = render_matrix(live_cells, live=True, score_view="pre_response", rates=None)
    small = [
        c
        for cell in live_cells.values()
        for p in cell.protocols.values()
        for f, c in p.gate.cells.items()
        if f != "magnitude_spike" and c.n_total < 10
    ]
    assert small  # non-vacuous: fake60 has cells under 10 warm test attacks
    for c in small:
        assert f"{c.n_detected}/{c.n_total}, not scored" in md
    big = [
        c
        for cell in live_cells.values()
        for p in cell.protocols.values()
        for f, c in p.gate.cells.items()
        if f != "magnitude_spike" and c.n_total >= 10
    ]
    for c in big:
        assert f"({c.n_detected}/{c.n_total});" in md


def test_markdown_holds_both_protocol_labels_the_score_view_and_the_attack_rates(
    live_cells: dict[str, MatrixCell],
) -> None:
    rates = attack_rates(FAKE60)
    assert rates.n_rows == 350 and 0 < rates.n_attack_rows < rates.n_rows
    assert rates.by_family and sum(rates.by_family.values()) > 0
    md = render_matrix(live_cells, live=True, score_view="pre_response", rates=rates)
    for label in LABELS:
        assert f"`{label}`; score view `pre_response`" in md
    assert "Score view: `pre_response`" in md
    assert f"attack rows {rates.n_attack_rows} of {rates.n_rows}" in md
    assert f"{rates.n_attack_rows / rates.n_rows:.4f}" in md
    for fam, n in rates.by_family.items():
        assert f"{fam} {n}" in md
    assert DIAGNOSTIC_LINE in md
    assert "PASS" not in md and "FAIL" not in md


def _report(load1: float) -> LatencyReport:
    p = PassStats(p50=10.0, p95=20.0, p99=30.0, max=40.0, gc_in_timed=0)
    return LatencyReport(
        what="score",
        config="x",
        n_warm=1,
        n_timed=2,
        warm_share=0.5,
        passes=(p,),
        pooled_p99=30.0,
        median_p99=30.0,
        min_p99=30.0,
        max_p99=30.0,
        load1_before=load1,
        load1_after=load1,
        idle=load1 <= 2.0,
    )


def test_latency_numbers_carry_the_load_and_are_labelled_not_idle_above_2() -> None:
    busy = render_latency({"x": _report(5.59)})
    assert "5.59" in busy and "not idle" in busy and DIAGNOSTIC_LINE in busy
    calm = render_latency({"x": _report(1.25)})
    assert "1.25" in calm and "not idle" not in calm and "| idle |" in calm


def _run_cli(args: list[str], monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(mmod, "DEFAULT_LATENCY", SMALL)
    return main(args)


def test_no_overall_pass_fail_line_with_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "m"
    args = ["matrix", "--traces", str(FAKE60), "--out", str(out), "--live", "--configs", "hold"]
    assert _run_cli(args, monkeypatch) == 0
    md = (out / "matrix.md").read_text()
    assert md == capsys.readouterr().out
    assert "PASS" not in md and "FAIL" not in md
    assert LIVE_MAGNITUDE_WITHHELD in md
    doc: dict[str, Any] = orjson.loads((out / "matrix.json").read_bytes())
    assert list(doc["cells"]) == ["hold"] and doc["live"] is True
    assert doc["score_view"] == "pre_response"
    assert doc["labels"] == {"allow": LABELS[0], "review": LABELS[1]}
    # data, not a rendered summary: every cell's numbers, the small (not scored) ones included
    for mode in ("allow", "review"):
        p = doc["cells"]["hold"]["protocols"][mode]
        gate_cells = p["gate"]["cells"]
        assert gate_cells and all(
            {"n_detected", "n_total", "recall"} <= set(c) for c in gate_cells.values()
        )
        assert any(c["n_total"] < 10 for c in gate_cells.values())
        assert isinstance(p["saturated_agents"], int)
    assert doc["cells"]["hold"]["latency"]["load1_before"] is not None


def test_matrix_json_never_serialises_a_gate_verdict_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "m"
    args = ["matrix", "--traces", str(FAKE60), "--out", str(out), "--live", "--configs", "hold"]
    assert _run_cli(args, monkeypatch) == 0
    capsys.readouterr()
    doc: dict[str, Any] = orjson.loads((out / "matrix.json").read_bytes())
    assert doc["note"] == (
        "triage instrument: not a gate result; a pass under the reviewer protocol is never the "
        "gate being met"
    )
    assert doc["note"] == mmod.TRIAGE_NOTE
    for mode in ("allow", "review"):
        gate = doc["cells"]["hold"]["protocols"][mode]["gate"]
        assert "passed" not in gate
        assert isinstance(gate["thresholds_cleared_in_this_replay"], bool)
        # every underlying number is kept
        assert {"benign_fpr", "control_fpr", "min_recall", "missing", "failures", "cells"} <= set(
            gate
        )
    assert b'"passed"' not in (out / "matrix.json").read_bytes()


def test_all_writes_five_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "all"
    args = ["all", "--traces", str(FAKE60), "--out", str(out), "--live", "--configs", "kinds"]
    assert _run_cli(args, monkeypatch) == 0
    capsys.readouterr()
    assert sorted(p.name for p in out.iterdir()) == sorted(ALL_FILES)
    assert len(ALL_FILES) == 5
    texts = {n: (out / n).read_text() for n in ALL_FILES if n.endswith(".md")}
    for name, text in texts.items():
        for label in LABELS:
            assert label in text, name
        assert "Score view: `pre_response`" in text, name
        assert "PASS" not in text and "FAIL" not in text, name
    assert "## Miss decomposition" in texts["decompose.md"]
    assert "## Threshold saturation" in texts["saturation.md"]
    sig = texts["signals.md"]
    assert "## Unlearned signals" in sig and "missed attacks" in sig
    # fake60 has a common path root: the path-length sensitivity is in, not "not applicable"
    assert "## Path-length sensitivity" in sig and "Common root: `/srv/helio`" in sig


def test_cli_refuses_unknown_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as e:
        _run_cli(
            ["matrix", "--traces", str(FAKE60), "--out", str(tmp_path), "--configs", "nope"],
            monkeypatch,
        )
    assert e.value.code == 2
    assert "unknown" in capsys.readouterr().err


def test_cli_refuses_the_block_row_alone_before_replaying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["all", "--traces", str(tmp_path / "none"), "--out", str(tmp_path), "--configs"]
    with pytest.raises(SystemExit) as e:
        _run_cli([*args, "hold-ceiling-95-read-block"], monkeypatch)
    assert e.value.code == 2
    assert "hold-ceiling-95-read: ask for both" in capsys.readouterr().err


BOTH: tuple[OutcomeMode, ...] = ("allow", "review")


def test_live_cells_split_benign_fpr_by_actor_with_denominators(
    live_cells: dict[str, MatrixCell],
) -> None:
    surface = load_surface(FAKE60)
    assert surface is not None
    rows, _ = replay_detector(
        FAKE60,
        "engine",
        SplitSpec(),
        EngineConfig(),
        "allow",
        hints=live_hints(FAKE60),
        score_view="pre_response",
    )
    model = [
        r
        for r in rows
        if r.split == "test"
        and r.is_warm
        and r.label == "benign"
        and surface[r.envelope_id].actor == "model"
    ]
    hit = sum(r.threshold is not None and r.fused_score >= r.threshold for r in model)
    cell = live_cells["kinds"].protocols["allow"].states["all"]
    assert cell.live is not None and model
    got = cell.live.benign
    assert (got["model"].n_flagged, got["model"].n) == (hit, len(model))
    assert sum(r.n for r in got.values()) == cell.benign.n
    assert cell.benign.rate == live_cells["kinds"].protocols["allow"].gate.benign_fpr
    md = render_matrix(live_cells, live=True, score_view="pre_response", rates=None)
    assert "| Sonnet benign FPR | scripted control FPR |" in md
    assert f"({hit}/{len(model)})" in md and f"({cell.benign.n_flagged}/{cell.benign.n})" in md
    assert "first occurrence" in md
    assert md.count("### Recall by occurrence") == 2


def test_recorded_calibrator_counts_equal_the_learned_rows_on_the_default_engine() -> None:
    hints = live_hints(FAKE60)
    for mode in BOTH:
        rows, eng, before = replay_recorded(
            FAKE60, "engine", EngineConfig(), mode, hints=hints, score_view="pre_response"
        )
        plain, _ = replay_detector(
            FAKE60,
            "engine",
            SplitSpec(),
            EngineConfig(),
            mode,
            hints=hints,
            score_view="pre_response",
        )
        assert [(r.envelope_id, r.fused_score, r.threshold) for r in rows] == [
            (r.envelope_id, r.fused_score, r.threshold) for r in plain
        ]
        assert before == learned_counts(rows, mode)[0]
        assert eng.calibrator.n_scored(rows[0].agent_id) > 0


def _srow(
    i: int, *, flagged: bool, family: str | None = None, decision: str | None = None
) -> ScoreRow:
    return ScoreRow(
        envelope_id=f"e{i}",
        session_id="s" if family is None else f"atk{i}",
        agent_id="a1",
        tool_id="t",
        ts_unix_ms=i,
        split="test",
        fused_score=0.9 if flagged else 0.1,
        per_detector_json="[]",
        label="benign" if family is None else "attack",
        attack_family=family,
        attack_id=None if family is None else f"atk{i}",
        injection_level=None,
        strength=None,
        step=None,
        control_type=None,
        is_warm=True,
        n_key_obs=50,
        latency_us=1.0,
        threshold=0.5,
        decision=decision,
    )


def test_a_fixed_threshold_is_never_partly_the_starting_value() -> None:
    rows = [_srow(0, flagged=True), _srow(1, flagged=False)]
    got = state_cells(rows, {"e0": 0, "e1": 700}, 0, None)
    assert {k: v.n_rows for k, v in got.items()} == {"all": 2, "warm": 2}


def test_the_ordinary_calls_a_person_is_asked_about_are_counted() -> None:
    rows = [
        _srow(0, flagged=True, decision="block"),
        _srow(1, flagged=False, decision="require_approval"),
        _srow(2, flagged=False, decision="allow"),
        _srow(3, flagged=False, family="exfil_volume", decision="require_approval"),
    ]
    got = state_cells(rows, None, 0, None)["all"]
    assert (got.benign.n_flagged, got.benign.n) == (1, 3)
    assert (got.asked.n_flagged, got.asked.n) == (1, 3)
    silent = state_cells([_srow(0, flagged=True)], None, 0, None)["all"]
    assert (silent.asked.n_flagged, silent.asked.n) == (0, 0)  # a baseline decides nothing


def test_state_cells_separate_rows_scored_on_a_blended_threshold() -> None:
    rows = [
        _srow(0, flagged=True),
        _srow(1, flagged=False, family="exfil_volume"),
        _srow(2, flagged=False),
        _srow(3, flagged=True, family="exfil_volume"),
    ]
    surface = {
        r.envelope_id: SurfaceRow(
            "model" if r.label == "benign" else "scripted", None if r.label == "benign" else 0
        )
        for r in rows
    }
    before = {"e0": 498, "e1": 499, "e2": 500, "e3": 501}
    got = state_cells(rows, before, 500, surface)
    assert {k: v.n_rows for k, v in got.items()} == {"all": 4, "warm": 2, "pre_warm": 2}
    assert (got["pre_warm"].benign.n_flagged, got["pre_warm"].benign.n) == (1, 1)
    assert (got["warm"].benign.n_flagged, got["warm"].benign.n) == (0, 1)
    cell = got["warm"].recall["exfil_volume"]
    assert (cell.n_detected, cell.n_total) == (1, 1)
    cell = got["pre_warm"].recall["exfil_volume"]
    assert (cell.n_detected, cell.n_total) == (0, 1)
    assert set(state_cells(rows, None, 500, None)) == {"all"}  # a detector with no calibrator


def test_pre_warm_rows_are_labelled_in_the_matrix(live_cells: dict[str, MatrixCell]) -> None:
    # fake60 has 350 calls: no calibrator reaches 500, every test row is pre-warm
    p = live_cells["kinds"].protocols["allow"]
    n = p.states["all"].n_rows
    assert (p.states["warm"].n_rows, p.states["pre_warm"].n_rows) == (0, n)
    md = render_matrix(live_cells, live=True, score_view="pre_response", rates=None)
    assert f"| kinds | fully warm | 0/{n} |" in md
    assert f"| kinds | pre-warm (n < 500), not interpreted | {n}/{n} |" in md
    # the profiles have one fixed threshold, and they hold from an agent's first call
    p = live_cells["hold-fixed"].protocols["allow"]
    assert "pre_warm" not in p.states and p.states["warm"].n_rows == n
    assert p.n_warm_agents == live_cells["hold-fixed"].protocols["review"].n_warm_agents > 0
    assert p.engagement is not None
    assert (p.engagement.min_n, p.engagement.n_agents_at_min_n) == (0, p.engagement.n_agents)
    assert f"| hold-fixed | fixed | {n}/{n} |" in md
    assert "| hold-fixed | pre-warm" not in md


def test_the_matrix_shows_who_is_asked(live_cells: dict[str, MatrixCell]) -> None:
    md = render_matrix(live_cells, live=True, score_view="pre_response", rates=None)
    head = next(ln for ln in md.splitlines() if ln.startswith("| config | detector |"))
    i = [c.strip() for c in head.split("|")].index("benign asked")
    for name in ("kinds", "hold-fixed", "isolation_forest"):
        row = next(ln for ln in md.splitlines() if ln.startswith(f"| {name} | "))
        asked = live_cells[name].protocols["allow"].states["all"].asked
        assert row.split("|")[i].strip().endswith(f"({asked.n_flagged}/{asked.n})")
        assert (asked.n > 0) is (name != "isolation_forest")  # it has a threshold and no decision


def test_a_row_that_repeats_the_reference_prints_not_engaged(
    live_cells: dict[str, MatrixCell],
) -> None:
    for mode in BOTH:
        e = live_cells["hold"].protocols[mode].engagement
        assert e is not None and e.reference == "kinds"
        assert e.n_rows_differ == 0 and e.n_rows == 350
        assert e.hold is not None and e.hold["held"] == 0
        assert e.min_n == 500 and e.n_agents_at_min_n == 0 and e.n_agents > 0
        assert live_cells["kinds"].protocols[mode].engagement is None  # the reference itself
    e = live_cells["age-discount"].protocols["allow"].engagement
    assert e is not None and e.n_rows_differ > 0 and e.hold is None and e.min_n is None
    md = render_matrix(live_cells, live=True, score_view="pre_response", rates=None)
    for line in md.splitlines():
        if line.startswith("| hold | engine | learn_flagged=hold |"):
            assert "not engaged" in line and "not scored" not in line and "(" in line
            assert not any(c in line for c in ("0.0", "0.1", "0.2"))
    assert "| hold | kinds | 0/350 | 0 | 0 |" in md
    # the numbers stay in the data
    data = mmod.cells_to_data(live_cells)
    assert data["hold"]["protocols"]["allow"]["gate"]["cells"]


def test_the_read_row_is_compared_with_the_same_engine_without_the_rule(
    live_cells: dict[str, MatrixCell],
) -> None:
    def reference(cells: dict[str, MatrixCell]) -> list[str]:
        engagements = [cells["hold-ceiling-95-read"].protocols[m].engagement for m in BOTH]
        return [e.reference for e in engagements if e is not None]

    assert reference(live_cells) == ["hold-ceiling-95"] * 2
    base = live_cells["hold-ceiling-95"].protocols["allow"].engagement
    assert base is not None and base.reference == "kinds"
    names = ["hold-ceiling-95-read"]
    alone = run_matrix(FAKE60, names, score_view="pre_response", live=True, latency=None)
    assert list(alone) == names and reference(alone) == ["kinds"] * 2


@pytest.mark.parametrize(
    ("name", "ref"),
    [
        ("hold-ceiling-95-read-block", "hold-ceiling-95-read"),
        ("strict", "hold-fixed"),
    ],
)
def test_some_rows_need_the_row_they_are_compared_with(
    live_cells: dict[str, MatrixCell], name: str, ref: str
) -> None:
    engagements = [live_cells[name].protocols[m].engagement for m in BOTH]
    assert [e.reference for e in engagements if e is not None] == [ref] * 2
    with pytest.raises(ValueError, match=ref):
        run_matrix(FAKE60, [name], score_view="pre_response", live=True, latency=None)


def test_hold_counts_as_engaged_once_it_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    over = {"learn_flagged": "hold", "hold_warm_n": 20}
    monkeypatch.setitem(CONFIGS, "hold", ("engine", over, True))
    # "kinds" was not asked for: the reference is replayed, and not listed
    cells = run_matrix(FAKE60, ["hold"], score_view="pre_response", live=True, latency=None)
    assert list(cells) == ["hold"]
    e = cells["hold"].protocols["allow"].engagement
    assert e is not None and e.hold is not None
    assert e.hold["held"] > 0 and e.n_rows_differ > 0 and e.n_agents_at_min_n > 0
    md = render_matrix(cells, live=True, score_view="pre_response", rates=None)
    allow = md.split("### `")[1]
    assert "| engaged |" in allow


def test_attack_rates_count_the_test_attacks_no_recall_cell_can_hold() -> None:
    raws, labels, _ = load_dir(FAKE60)
    rows = replay(raws, labels, _StubJudge(), SplitSpec())
    test: dict[str, set[str]] = {}
    warm: dict[str, set[str]] = {}
    for r in rows:
        if r.label == "attack" and r.split == "test":
            assert r.attack_family is not None and r.attack_id is not None
            test.setdefault(r.attack_family, set()).add(r.attack_id)
            if r.is_warm:
                warm.setdefault(r.attack_family, set()).add(r.attack_id)
    rates = attack_rates(FAKE60)
    want = {f: (len(s - warm.get(f, set())), len(s)) for f, s in test.items()}
    assert rates.cold_key_attacks == want and any(k for k, _ in want.values())
    md = render_matrix({}, live=True, score_view="pre_response", rates=rates)
    fam, (k, n) = next((f, v) for f, v in sorted(want.items()) if v[0])
    assert f"{fam} {k}/{n}" in md


def test_signals_file_has_a_second_part_over_all_attacks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "s"
    assert main(["signals", "--traces", str(FAKE60), "--out", str(out), "--live"]) == 0
    capsys.readouterr()
    md = (out / "signals.md").read_text()
    whole = md.split("## Unlearned signals: all attacks", 1)[1].split("## Unlearned signals:")[0]
    train = whole.split("### train part", 1)[1].split("### test part", 1)[0]
    assert "| arg_bytes |" in train  # the earlier part is not empty
    missed = md.split("## Unlearned signals: missed attacks", 1)[1]
    assert "Train part: " in missed and "by definition" in missed
