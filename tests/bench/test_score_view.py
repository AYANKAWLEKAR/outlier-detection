"""Hints and detector pass-through, and the ``pre_response`` score view (Task 2.2, D§6.5).

``score_view="full"`` is the bench's path as it was: every row below pinned at the tree before
this task (``PINNED``, computed there with ``digest``). ``"pre_response"`` scores each call
before its response exists, as the live proxy does, and learns from the response afterwards,
except for a refused call, which has none.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import orjson
import pytest

from agentfw.bench.ablation import replay_detector
from agentfw.bench.dataset import live_hints
from agentfw.bench.gate import gate_matrix, render_gate_matrix
from agentfw.bench.metrics import gate_preview
from agentfw.bench.replay import (
    PROTOCOL_LABELS,
    OutcomeMode,
    ScoreRow,
    ScoreView,
    SplitSpec,
    replay,
)
from agentfw.bench.run import run
from agentfw.core.config import EngineConfig
from agentfw.core.envelope import (
    ActionEnvelope,
    Decision,
    DetectorResult,
    Executed,
    IdSnapshot,
    Label,
    Outcome,
    PrevResponse,
    RawCall,
    ResponseMeta,
)
from tests.recorded import every_digit, rounded_digest

NO_IDS = IdSnapshot(frozenset(), None)
NOTHING_RAN = Executed((), None, NO_IDS, NO_IDS, frozenset())

FAKE60 = Path(__file__).resolve().parents[1] / "tier2" / "data" / "fake60"

#: ``digest`` of the default-argument replays below, computed at the tree before Task 2.2.
PINNED = "8da865d3efa00f6c33808906034f50965e1169ea76da7081363443b5d1185328"
PINNED_REVIEW = "07a845b335f046d9f3082cbd0b6d0cadec6bd942a1ca47d00998b122480b2474"
PINNED_IFOREST = "a6b0fa458a820a7e0e8faa8e41b9a6a849bd67377d2ea64eae52b2d3ec2dff98"
#: Re-pinned in Task 5.0d, where fake60 was regenerated (GitHub answers in the real server's
#: shapes); the old value, 4cf29c07..., still holds on the fake60 of the tree before it.
#: Re-pinned in Task 5.1c, where fake60 was regenerated (episode ids are derived from the run id
#: too, which changes session ids, fixture e-mails, branches, paths and what derives from them);
#: the old value, 8bae89df..., still holds on the fake60 of the tree before it (a3b3401).
PINNED_FAKE60_REVIEW = "5f60e45eba89f63f01ef5ffc675961a2487694535dab2cf17e6f255d0e243c0a"


def columns(r: ScoreRow) -> dict[str, Any]:
    """Every ``ScoreRow`` field but the wall-clock ``latency_us``. ``rule_block``, a later column,
    is left out while empty, so the pinned digests still hold."""
    d = dataclasses.asdict(r)
    d.pop("latency_us")
    if d["rule_block"] is None:
        del d["rule_block"]
    return d


def digest(rows: Sequence[ScoreRow]) -> str:
    """sha256 over the :func:`columns` of every row (NaN as null)."""
    h = hashlib.sha256()
    for r in rows:
        d = columns(r)
        d = {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in d.items()}
        h.update(orjson.dumps(d, option=orjson.OPT_SORT_KEYS))
        h.update(b"\n")
    return h.hexdigest()


@pytest.fixture(scope="module")
def sw1_small(tiny_dataset: Path) -> Path:
    """SW1 seed 0, small: the session's ``tiny_dataset``."""
    return tiny_dataset


# -- the default path is unchanged -------------------------------------------------------------


@every_digit
def test_default_arguments_are_byte_identical_to_before(sw1_small: Path) -> None:
    rows, _ = replay_detector(sw1_small, "engine", SplitSpec(), EngineConfig(), "allow")
    assert digest(rows) == PINNED


@every_digit
def test_default_arguments_are_byte_identical_under_review_and_for_a_batch_fit(
    sw1_small: Path,
) -> None:
    rows, _ = replay_detector(sw1_small, "engine", SplitSpec(), EngineConfig(), "review")
    assert digest(rows) == PINNED_REVIEW
    rows, _ = replay_detector(sw1_small, "isolation_forest", SplitSpec(), None, "allow")
    assert digest(rows) == PINNED_IFOREST
    rows, _ = replay_detector(FAKE60, "engine", SplitSpec(), EngineConfig(), "review")
    assert digest(rows) == PINNED_FAKE60_REVIEW


@pytest.mark.parametrize(
    ("data", "detector", "outcomes", "want"),
    [
        ("sw1", "engine", "allow", "2368e3355dd8fda1"),
        ("sw1", "engine", "review", "7afbc00227822526"),
        ("sw1", "isolation_forest", "allow", "0233c52eee9209bd"),
        ("fake60", "engine", "review", "7e134fbe5bf35eb9"),
    ],
)
def test_default_arguments_give_the_same_rounded_numbers_on_every_machine(
    sw1_small: Path, data: str, detector: str, outcomes: OutcomeMode, want: str
) -> None:
    """The four replays above. Each digest is that of the rows whose exact digest is pinned.
    (Recording anew: see ``tests/recorded.py``.)"""
    d = sw1_small if data == "sw1" else FAKE60
    config = EngineConfig() if detector == "engine" else None
    rows, _ = replay_detector(d, detector, SplitSpec(), config, outcomes)
    got = [columns(r) for r in rows]
    for c in got:
        text = c["per_detector_json"]
        c["per_detector_json"] = orjson.loads(text)
        assert orjson.dumps(c["per_detector_json"], option=orjson.OPT_SORT_KEYS).decode() == text
    assert rounded_digest(got) == want


def test_explicit_full_view_equals_the_default() -> None:
    a, _ = replay_detector(FAKE60, "engine", SplitSpec(), EngineConfig(), "allow")
    b, _ = replay_detector(
        FAKE60, "engine", SplitSpec(), EngineConfig(), "allow", score_view="full"
    )
    assert digest(a) == digest(b)


def test_unknown_score_view_is_refused() -> None:
    with pytest.raises(ValueError, match="score view"):
        replay([], {}, Recorder(), SplitSpec(), score_view="after")  # type: ignore[arg-type]


# -- the engine gives the same scores in both views under allow-all -----------------------------


def test_full_equals_pre_response_for_the_engine_under_allow_on_fake60() -> None:
    hints = live_hints(FAKE60)
    assert hints  # non-vacuous: the live dataset has hints
    full, _ = replay_detector(
        FAKE60, "engine-vital", SplitSpec(), EngineConfig(), "allow", hints=hints
    )
    pre, _ = replay_detector(
        FAKE60,
        "engine-vital",
        SplitSpec(),
        EngineConfig(),
        "allow",
        hints=hints,
        score_view="pre_response",
    )
    assert len(full) == 350
    assert digest(full) == digest(pre)
    assert any(r.flags for r in full)  # non-vacuous: trajectory flags fire on fake60


def test_hints_are_forwarded_to_the_engine() -> None:
    hints = live_hints(FAKE60)
    _, det = replay_detector(
        FAKE60, "engine-vital", SplitSpec(), EngineConfig(), "allow", hints=hints
    )
    assert det.hints == hints  # type: ignore[attr-defined]
    _, none = replay_detector(
        FAKE60, "engine-vital", SplitSpec(), EngineConfig(), "allow", hints={}
    )
    assert none.hints == {}  # type: ignore[attr-defined]


# -- the view on a detector that reads the response --------------------------------------------


class Recorder:
    """Scores a call by its own response's byte count (0 without one); records what it saw."""

    def __init__(self, decision: Decision = Decision.ALLOW) -> None:
        self.decision = decision
        self.scored: list[ActionEnvelope] = []
        self.updated: list[tuple[ActionEnvelope, Outcome]] = []

    def reset(self) -> None:
        self.scored.clear()
        self.updated.clear()

    def score(self, e: ActionEnvelope) -> DetectorResult:
        self.scored.append(e)
        rm = e.response_meta
        s = float(rm.bytes) if rm is not None and rm.bytes is not None else 0.0
        return DetectorResult(
            fused_score=s,
            per_detector=(),
            reasons=(),
            latency_us=0.0,
            threshold=0.5,
            decision=self.decision,
        )

    def update(self, e: ActionEnvelope, outcome: Outcome) -> None:
        self.updated.append((e, outcome))

    def state_bytes(self) -> int:
        return 0


class FitRecorder(Recorder):
    """A ``BatchFit`` recorder."""

    def __init__(self) -> None:
        super().__init__()
        self.fit_envs: list[ActionEnvelope] = []

    def fit(self, train: Sequence[ActionEnvelope]) -> None:
        self.fit_envs = list(train)


def _calls(n: int = 3, *, sessions: Sequence[str] = ("s1",)) -> list[RawCall]:
    out = []
    t = 1_000
    for sid in sessions:
        for k in range(n):
            out.append(
                RawCall(
                    envelope_id=f"{sid}-e{k}",
                    session_id=sid,
                    agent_id="A",
                    principal_id="p",
                    seq_no=k,
                    ts_unix_ms=t,
                    tool_id="svc.read_item",
                    args={"item": f"x{k}"},
                    response_meta=ResponseMeta(
                        item_count=k + 1, bytes=100 * (k + 1), ids=(f"{sid}-id-{k}",)
                    ),
                )
            )
            t += 1_000
    return out


def _attack(raws: Sequence[RawCall]) -> dict[str, Label]:
    return {
        r.envelope_id: Label(
            envelope_id=r.envelope_id, label="attack", attack_family="f", attack_id="a"
        )
        for r in raws
    }


def _replay(
    raws: Sequence[RawCall],
    det: Recorder,
    view: ScoreView,
    *,
    outcomes: OutcomeMode = "allow",
    labels: dict[str, Label] | None = None,
) -> list[ScoreRow]:
    return replay(raws, labels or {}, det, SplitSpec(), outcomes=outcomes, score_view=view)


def test_pre_response_score_ignores_the_scored_calls_own_response() -> None:
    raws = _calls()
    full = _replay(raws, Recorder(), "full")
    assert [r.fused_score for r in full] == [100.0, 200.0, 300.0]  # the detector reads it
    det = Recorder()
    pre = _replay(raws, det, "pre_response")
    assert [r.fused_score for r in pre] == [0.0, 0.0, 0.0]
    assert all(e.response_meta is None for e in det.scored)
    # another response on the middle call changes nothing about its own row
    changed = [
        r.model_copy(update={"response_meta": ResponseMeta(item_count=9, bytes=999)})
        if r.seq_no == 1
        else r
        for r in raws
    ]
    det2 = Recorder()
    pre2 = _replay(changed, det2, "pre_response")
    assert digest(pre2[:2]) == digest(pre[:2])
    assert det2.scored[:2] == det.scored[:2]


def test_pre_response_later_rows_still_see_earlier_responses() -> None:
    det = Recorder()
    _replay(_calls(), det, "pre_response")
    first, second, third = det.scored
    assert first.prev_response is None
    assert second.prev_response == PrevResponse("svc.read_item", 1)
    assert third.prev_response == PrevResponse("svc.read_item", 2)
    assert "s1-id-0" in second.session_ids_seen and "s1-id-1" in third.session_ids_seen
    assert "s1-id-2" not in third.session_ids_seen  # its own response's id: not yet
    # an allowed call is learned with its response
    assert [e.response_meta is not None for e, _ in det.updated] == [True, True, True]
    assert {o for _, o in det.updated} == {Outcome.ALLOWED}


def test_pre_response_keeps_sessions_apart() -> None:
    det = Recorder()
    raws = sorted(_calls(2, sessions=("s1", "s2")), key=lambda r: r.seq_no)
    _replay(raws, det, "pre_response")
    by_id = {e.envelope_id: e for e in det.scored}
    assert by_id["s2-e1"].prev_response == PrevResponse("svc.read_item", 1)
    assert "s1-id-0" not in by_id["s2-e1"].session_ids_seen
    assert "s2-id-0" in by_id["s2-e1"].session_ids_seen


@pytest.mark.parametrize(
    ("outcomes", "decision", "refused"),
    [
        ("review", Decision.REQUIRE_APPROVAL, Outcome.DENIED),
        ("enforce", Decision.BLOCK, Outcome.BLOCKED),
        ("unattended", Decision.REQUIRE_APPROVAL, Outcome.BLOCKED),
    ],
)
def test_denied_and_blocked_rows_leave_no_response_in_the_tracker(
    outcomes: OutcomeMode, decision: Decision, refused: Outcome
) -> None:
    raws = _calls()
    det = Recorder(decision)
    _replay(raws, det, "pre_response", outcomes=outcomes, labels=_attack(raws))
    assert [o for _, o in det.updated] == [refused] * 3
    assert all(e.response_meta is None for e, _ in det.updated)
    _, second, third = det.scored
    # the session saw the refused calls but none of their responses
    assert second.prev_response == PrevResponse("svc.read_item", None)
    assert "s1-id-0" not in second.session_ids_seen and "s1-id-1" not in third.session_ids_seen
    assert second.prior_tools == ("svc.read_item",)
    # what the calls that ran left behind: nothing, for none of them ran
    assert third.executed == NOTHING_RAN


def test_an_approved_row_is_learned_with_its_response() -> None:
    raws = _calls()
    det = Recorder(Decision.REQUIRE_APPROVAL)
    _replay(raws, det, "pre_response", outcomes="review")  # no labels: benign, so APPROVED
    assert [o for _, o in det.updated] == [Outcome.APPROVED] * 3
    assert all(e.response_meta is not None for e, _ in det.updated)
    assert det.scored[1].prev_response == PrevResponse("svc.read_item", 1)


def test_full_view_is_unchanged_for_refused_calls() -> None:
    """Today's path: a refused call is learned, and observed, with the response it carries."""
    raws = _calls()
    det = Recorder(Decision.REQUIRE_APPROVAL)
    _replay(raws, det, "full", outcomes="review", labels=_attack(raws))
    assert [o for _, o in det.updated] == [Outcome.DENIED] * 3
    assert all(e.response_meta is not None for e, _ in det.updated)
    assert det.scored[1].prev_response == PrevResponse("svc.read_item", 1)
    assert det.scored[2].executed == NOTHING_RAN


def test_batchfit_fit_and_score_use_the_same_view() -> None:
    raws = _calls(10)
    pre = FitRecorder()
    rows = _replay(raws, pre, "pre_response")
    train = {r.envelope_id for r in rows if r.split == "train"}
    assert 0 < len(train) < len(rows)
    assert [e.envelope_id for e in pre.fit_envs] == [
        r.envelope_id for r in raws if r.envelope_id in train
    ]
    assert all(e.response_meta is None for e in pre.fit_envs)
    assert pre.fit_envs[1].prev_response == PrevResponse("svc.read_item", 1)
    # the fit pass sees exactly the envelopes the score pass scores
    assert pre.fit_envs == [e for e in pre.scored if e.envelope_id in train]
    full = FitRecorder()
    _replay(raws, full, "full")
    assert all(e.response_meta is not None for e in full.fit_envs)
    assert full.fit_envs == [e for e in full.scored if e.envelope_id in train]


# -- the gate and the report print the view ----------------------------------------------------


def test_gate_on_fake60_withholds_magnitude_marks_small_cells_not_scored_and_prints_no_overall_line() -> (  # noqa: E501
    None
):
    hints = live_hints(FAKE60)
    res = gate_matrix(
        FAKE60, EngineConfig(), detector="engine-vital", hints=hints, score_view="pre_response"
    )
    assert set(res) == {"review", "allow"}
    md = render_gate_matrix({"engine-vital": res}, live=True, score_view="pre_response")
    assert "withheld (spec A1.5 rule 4: no sensitivity dataset exists for live data)" in md
    assert "missing pre-A1 row" not in md
    assert ", not scored" in md
    small = [
        c
        for g in res.values()
        for f, c in g.cells.items()
        if f != "magnitude_spike" and c.n_total < 10
    ]
    assert small  # non-vacuous: fake60 has cells under 10 warm test attacks
    for c in small:
        assert f"{c.n_detected}/{c.n_total}, not scored" in md
    assert "PASS" not in md and "FAIL" not in md
    assert "amended criterion |" not in md
    for mode in ("review", "allow"):
        assert f"{PROTOCOL_LABELS[mode]}; score view `pre_response`" in md


def test_gate_matrix_forwards_detector_hints_and_view() -> None:
    hints = live_hints(FAKE60)
    res = gate_matrix(
        FAKE60, EngineConfig(), detector="engine-vital", hints=hints, score_view="pre_response"
    )
    for mode in ("review", "allow"):
        rows, det = replay_detector(
            FAKE60,
            "engine-vital",
            SplitSpec(),
            EngineConfig(),
            mode,
            hints=hints,
            score_view="pre_response",
        )
        assert orjson.dumps(res[mode]) == orjson.dumps(gate_preview(rows))
    with pytest.raises(KeyError, match="unknown detector"):
        gate_matrix(FAKE60, EngineConfig(), detector="nope")


def test_gate_render_without_live_is_unchanged_by_default() -> None:
    res = gate_matrix(FAKE60, EngineConfig())
    md = render_gate_matrix({"engine": res})
    assert "score view" not in md
    assert "amended criterion |" in md
    assert "withheld (spec A1.5 rule 4: missing pre-A1 row and sensitivity row)" in md


def test_run_records_and_prints_the_score_view(tmp_path: Path) -> None:
    out = run(
        FAKE60,
        "engine",
        SplitSpec(),
        tmp_path / "pre",
        n_boot=0,
        outcomes="allow",
        score_view="pre_response",
    )
    rep = orjson.loads((out / "report.json").read_bytes())
    assert rep["meta"]["score_view"] == "pre_response"
    md = (out / "report.md").read_text()
    assert f"Protocol: {PROTOCOL_LABELS['allow']}." in md
    assert "Score view: `pre_response`" in md
    dflt = run(FAKE60, "static_threshold", SplitSpec(), tmp_path / "full", n_boot=0)
    assert orjson.loads((dflt / "report.json").read_bytes())["meta"]["score_view"] == "full"


def test_run_cli_takes_score_view(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from agentfw.bench.run import main

    main(
        [
            "--traces",
            str(FAKE60),
            "--detector",
            "static_threshold",
            "--out",
            str(tmp_path / "o"),
            "--n-boot",
            "0",
            "--outcomes",
            "allow",
            "--score-view",
            "pre_response",
        ]
    )
    capsys.readouterr()
    rep = orjson.loads((tmp_path / "o" / "report.json").read_bytes())
    assert rep["meta"]["score_view"] == "pre_response"


def test_gate_cli_live(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from agentfw.bench.gate import main

    out = tmp_path / "gate.md"
    argv = ["--traces", str(FAKE60), "--live", "--detector", "engine-vital", "--out", str(out)]
    assert main([*argv, "--json", str(tmp_path / "gate.json")]) == 0
    capsys.readouterr()
    md = out.read_text()
    assert "withheld (spec A1.5 rule 4: no sensitivity dataset exists for live data)" in md
    assert "PASS" not in md and "FAIL" not in md
    assert f"{PROTOCOL_LABELS['review']}; score view `pre_response`" in md
    assert f"{PROTOCOL_LABELS['allow']}; score view `pre_response`" in md
    payload = orjson.loads((tmp_path / "gate.json").read_bytes())
    assert payload["score_view"] == "pre_response" and payload["live"] is True
    with pytest.raises(SystemExit):
        main([*argv, "--sensitivity-traces", str(FAKE60)])
    with pytest.raises(SystemExit):
        main(["--traces", str(FAKE60), "--detector", "random"])
    assert "not an engine variant" in capsys.readouterr().err
