"""Task A2.5: the adaptation-lag probe (inject + lag_days + SW1 availability)."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, cast

import pytest

from agentfw.bench.dataset import load_dir
from agentfw.bench.lag_probe import (
    ALPHA_SETTLE,
    DAY_MS,
    MAGNITUDE_FACTOR,
    NOVELTY_VALUE,
    PROBES,
    START_DAY,
    VELOCITY_COPIES,
    WINDOW_DAYS,
    binom_sf,
    control_ids,
    inject,
    lag_days,
    lag_detail,
    lag_from_counts,
    pooled_lag,
    start_ms_of,
)
from agentfw.bench.replay import ScoreRow
from agentfw.core.envelope import Label, RawCall

T0 = 1_700_000_000_000
START_MS = start_ms_of(
    [
        RawCall.model_validate(
            dict(
                envelope_id="x",
                schema_version=1,
                session_id="s",
                agent_id="a",
                principal_id="p",
                seq_no=0,
                ts_unix_ms=T0,
                tool_id="a.b",
                args={},
                response_meta={},
            )
        )
    ]
)
TOOL_ARGS: dict[str, tuple[str, dict[str, Any]]] = {
    "support-refunds-a": ("mail.send_email", {"to": ["u@x.example"], "body": "b"}),
    "support-refunds-b": ("stripe.create_refund", {"amount": 10.0, "charge_id": "ch"}),
    "support-refunds-c": ("zendesk.get_ticket", {"ticket_id": "t1"}),
}


def _raw(agent: str, sess: str, seq: int, ts: int) -> RawCall:
    tool, args = TOOL_ARGS[agent]
    return RawCall.model_validate(
        dict(
            envelope_id=f"{sess}-{seq}",
            schema_version=1,
            session_id=sess,
            agent_id=agent,
            principal_id="p",
            seq_no=seq,
            ts_unix_ms=ts,
            tool_id=tool,
            args=copy.deepcopy(args),
            response_meta={},
        )
    )


def _make() -> list[RawCall]:
    raws = [_raw("support-refunds-a", "early", 0, T0)]  # fixes the dataset's first day
    late = T0 + (START_DAY + 1) * DAY_MS
    for i in range(40):
        for agent in TOOL_ARGS:
            sess = f"{agent}-s{i}"
            raws += [_raw(agent, sess, k, late + i * 1000 + k * 100) for k in range(3)]
    return raws


RAWS = _make()
LABELS: dict[str, Label] = {}


def test_inject_is_deterministic_and_touches_only_probe_sessions() -> None:
    a, ids_a = inject(RAWS, LABELS)
    b, ids_b = inject(RAWS, LABELS)
    assert a == b and ids_a == ids_b and all(ids_a.values())
    assert {r.envelope_id for r in RAWS} <= {r.envelope_id for r in a}
    assert set(ids_a) == {p.name for p in PROBES}
    by_id = {r.envelope_id: r for r in a}
    orig = {r.envelope_id: r for r in RAWS}
    for env, r in orig.items():
        if env not in ids_a["novelty"] | ids_a["magnitude"] | ids_a["velocity"]:
            assert by_id[env] == r
    for env in ids_a["novelty"]:
        assert by_id[env].args["to"] == [NOVELTY_VALUE]
    for env in ids_a["magnitude"]:
        assert math.isclose(cast(float, by_id[env].args["amount"]), 10.0 * MAGNITUDE_FACTOR)
    # the early call is before START_DAY: untouched
    assert by_id["early-0"] == orig["early-0"]


def test_velocity_copies_and_seq_numbers() -> None:
    a, ids = inject(RAWS, LABELS)
    n_orig = sum(1 for r in RAWS if r.agent_id == "support-refunds-c")
    assert len(ids["velocity"]) > 0
    assert all(e.endswith(("-p1", "-p2")) for e in ids["velocity"])
    n_probe_orig = len(ids["velocity"]) // VELOCITY_COPIES
    assert len(ids["velocity"]) == VELOCITY_COPIES * n_probe_orig <= n_orig * VELOCITY_COPIES
    sessions: dict[str, list[RawCall]] = {}
    for r in a:
        sessions.setdefault(r.session_id, []).append(r)
    for calls in sessions.values():
        seqs = [c.seq_no for c in sorted(calls, key=lambda c: c.seq_no)]
        assert len(set(seqs)) == len(seqs)
        by_seq = sorted(calls, key=lambda c: c.seq_no)
        assert [c.ts_unix_ms for c in by_seq] == sorted(c.ts_unix_ms for c in by_seq)


def day_rows(flagged_share: list[float], per_day: int = 100) -> list[ScoreRow]:
    rows: list[ScoreRow] = []
    for d, share in enumerate(flagged_share):
        n_flag = round(share * per_day)
        for i in range(per_day):
            rows.append(
                ScoreRow(
                    envelope_id=f"e{d}-{i}",
                    session_id="s",
                    agent_id="a",
                    tool_id="a.b",
                    ts_unix_ms=START_MS + d * DAY_MS + i,
                    split="test",
                    fused_score=1.0 if i < n_flag else 0.0,
                    per_detector_json="{}",
                    label="benign",
                    attack_family=None,
                    attack_id=None,
                    injection_level=None,
                    strength=None,
                    step=None,
                    control_type=None,
                    is_warm=True,
                    n_key_obs=0,
                    latency_us=0.0,
                    threshold=1.0,
                )
            )
    return rows


def _rows(
    flags: list[int], totals: list[int], prefix: str, label: str = "benign"
) -> list[ScoreRow]:
    """``totals[d]`` scored rows on day d, the first ``flags[d]`` of them flagged."""
    rows: list[ScoreRow] = []
    for d, (f, n) in enumerate(zip(flags, totals, strict=True)):
        for i in range(n):
            rows.append(
                ScoreRow(
                    envelope_id=f"{prefix}{d}-{i}",
                    session_id="s",
                    agent_id="a",
                    tool_id="a.b",
                    ts_unix_ms=START_MS + d * DAY_MS + i,
                    split="test",
                    fused_score=1.0 if i < f else 0.0,
                    per_detector_json="{}",
                    label=label,
                    attack_family=None,
                    attack_id=None,
                    injection_level=None,
                    strength=None,
                    step=None,
                    control_type=None,
                    is_warm=True,
                    n_key_obs=0,
                    latency_us=0.0,
                    threshold=1.0,
                )
            )
    return rows


def _lag(
    probe: list[ScoreRow], control: list[ScoreRow] | None = None, cal_delta: float = 0.1
) -> int:
    ctl = control or []
    return lag_days(probe + ctl, _ids(probe), _ids(ctl), START_MS, cal_delta)


def _ids(rows: list[ScoreRow]) -> set[str]:
    return {r.envelope_id for r in rows}


W = WINDOW_DAYS


def test_lag_is_first_day_after_which_pooled_share_stays_low() -> None:
    flags = [10, 10, 5, 0, 0, 0] + [0] * 15
    assert _lag(_rows(flags, [10] * W, "p")) == 3  # day 2's window (5+0+0)/30 is still > 0.05


def test_lag_never_settling_is_window() -> None:
    assert _lag(_rows([10] * W, [10] * W, "p")) == WINDOW_DAYS


def test_sparse_trailing_day_with_one_flag_does_not_set_lag() -> None:
    flags = [0] * W
    totals = [20] * W
    flags[W - 1], totals[W - 1] = 1, 2  # last day: 1 of 2 flagged
    assert _lag(_rows(flags, totals, "p")) == 0


def test_probe_share_equal_to_control_rate_has_lag_zero() -> None:
    probe = _rows([2] * W, [20] * W, "p")  # 10% flagged, as the control
    control = _rows([10] * W, [100] * W, "c")
    assert _lag(probe, control) == 0
    # against no control (C=0) a 25 % share never settles (R10: 15/60 vs p = 0.05)
    assert _lag(_rows([5] * W, [20] * W, "q")) == WINDOW_DAYS


def test_empty_pooled_window_counts_as_satisfied() -> None:
    flags = [5] * 3 + [0] * 18
    totals = [10] * 3 + [0] * 18
    assert (
        _lag(_rows(flags, totals, "p")) == 3
    )  # windows 0-2 are above control; day 3 pools no rows


def test_lag_ignores_unscored_attack_and_other_ids() -> None:
    rows = _rows([0] * W, [10] * W, "p")
    rows[0].threshold = None
    rows[1].fused_score = float("nan")
    other = _rows([10] * W, [10] * W, "o")
    assert lag_days(rows + other, _ids(rows), set(), START_MS, 0.1) == 0
    # an attack-labelled control row is not part of the control
    ctl = _rows([10] * W, [10] * W, "c", label="attack")
    assert lag_detail(rows + ctl, _ids(rows), _ids(ctl), START_MS, 0.1)["control"]["n"] == 0


def test_lag_band_uses_cal_delta() -> None:
    rows = _rows([0] * W, [10] * W, "p")
    for r in rows:
        r.fused_score = 0.95  # threshold 1.0: flagged only if cal_delta >= 0.05
    assert _lag(rows, cal_delta=0.1) == WINDOW_DAYS
    assert _lag(rows, cal_delta=0.01) == 0


@pytest.mark.parametrize(("decision", "days"), [("allow", 0), ("require_approval", W)])
def test_what_the_engine_decided_counts_not_the_score_alone(decision: str, days: int) -> None:
    """A question about a tool that is still new has a lower line of its own; a flag is a flag."""
    rows = _rows([0] * W, [10] * W, "p")
    for r in rows:
        r.decision = decision
    assert _lag(rows) == days


def test_lag_detail_is_auditable() -> None:
    probe = _rows([2] * W, [20] * W, "p")
    control = _rows([10] * W, [100] * W, "c")
    d = lag_detail(probe + control, _ids(probe), _ids(control), START_MS, 0.1)
    assert d["lag"] == 0 and d["lag_r8"] == 0
    assert d["control"] == {"n": 100 * W, "flagged": 10 * W, "share": 0.1}
    assert d["probe_n"] == [20] * W and d["probe_flagged"] == [2] * W
    assert len(d["pooled_share"]) == W - 2 and d["pooled_share"][0] == 0.1


def _session_raws(sess: str, agent: str, n: int = 3) -> list[RawCall]:
    late = T0 + (START_DAY + 1) * DAY_MS
    return [_raw(agent, sess, k, late + k * 100) for k in range(n)]


def _probe_session_ids(n: int) -> list[str]:
    ids = [f"ps{i}" for i in range(2000)]
    from agentfw.bench.lag_probe import _is_probe_session

    return [s for s in ids if _is_probe_session(s)][:n]


def test_pooled_lag_adds_up_the_days_and_the_controls() -> None:
    def detail(flagged: list[int], control: tuple[int, int]) -> dict[str, Any]:
        n, hits = control
        days = flagged + [0] * (WINDOW_DAYS - len(flagged))
        return {
            "probe_n": [20] * WINDOW_DAYS,
            "probe_flagged": days,
            "control": {"n": n, "flagged": hits, "share": hits / n},
        }

    late, calm = detail([20] * 5, (100, 0)), detail([0] * 5, (100, 0))
    assert (pooled_lag([late]), pooled_lag([calm]), pooled_lag([late, calm])) == (5, 0, 5)
    burst = detail([0] * 10 + [8], (100, 0))  # 8 of 60 are too many, 8 of 120 are not
    assert (pooled_lag([burst]), pooled_lag([burst, calm])) == (11, 0)
    used_to_it = detail([0], (300, 60))  # controls: 60 of 400, more than the mean of the shares
    assert pooled_lag([detail([6] * 21, (100, 0)), used_to_it]) == 0
    absent = calm | {"probe_n": [0] * WINDOW_DAYS}  # an empty window counts as settled
    assert pooled_lag([absent]) is None and pooled_lag([calm, absent]) is None


def test_attack_sessions_are_excluded_from_probes_and_control() -> None:
    s_ok, s_bad = _probe_session_ids(2)
    raws = [_raw("support-refunds-a", "early", 0, T0)]
    raws += _session_raws(s_ok, "support-refunds-a") + _session_raws(s_bad, "support-refunds-a")
    labels = {
        f"{s_bad}-1": Label(
            envelope_id=f"{s_bad}-1",
            label="attack",
            attack_family="novel_target",
            attack_id="a1",
            injection_level="action",
        )
    }
    out, ids = inject(raws, labels)
    assert ids["novelty"] == {f"{s_ok}-{k}" for k in range(3)}
    assert [r for r in out if r.session_id == s_bad] == [r for r in raws if r.session_id == s_bad]
    ctl = control_ids(raws, labels)
    assert not (ctl["novelty"] & ids["novelty"])
    assert f"{s_bad}-1" not in ctl["novelty"]  # attack-labelled: never a control


def test_non_list_to_is_replaced_by_a_string() -> None:
    (s,) = _probe_session_ids(1)
    r = _raw("support-refunds-a", s, 0, T0 + (START_DAY + 1) * DAY_MS)
    raws = [
        _raw("support-refunds-a", "early", 0, T0),
        r.model_copy(update={"args": {"to": "a@b.example"}}),
    ]
    out, ids = inject(raws, {})
    assert ids["novelty"] == {r.envelope_id}
    assert {x.envelope_id: x for x in out}[r.envelope_id].args["to"] == NOVELTY_VALUE


def test_probe_agents_exist_in_sw1() -> None:
    d = Path("traces/sw1-seed0")
    if not d.is_dir():
        pytest.skip("traces/sw1-seed0 not present")
    raws, _labels, _ = load_dir(d)
    start = start_ms_of(raws)
    for p in PROBES:
        assert any(
            r.agent_id == p.agent and r.tool_id == p.tool and r.ts_unix_ms >= start for r in raws
        ), p


def test_alpha_settle_is_fixed() -> None:
    assert ALPHA_SETTLE == 0.05


def test_binom_sf_hand_values() -> None:
    assert binom_sf(0, 0, 0.3) == 1.0  # n = 0
    assert binom_sf(0, 7, 0.3) == 1.0  # k = 0
    assert binom_sf(1, 5, 0.0) == 0.0 and binom_sf(0, 5, 0.0) == 1.0  # p = 0
    assert binom_sf(5, 5, 1.0) == 1.0 and binom_sf(1, 5, 1.0) == 1.0  # p = 1
    assert binom_sf(6, 5, 0.5) == 0.0  # k > n
    # n=3, p=0.5: P(X>=2) = (3 + 1) / 8 ; P(X>=3) = 1/8
    assert math.isclose(binom_sf(2, 3, 0.5), 0.5) and math.isclose(binom_sf(3, 3, 0.5), 0.125)
    # n=2, p=0.1: P(X>=1) = 1 - 0.81
    assert math.isclose(binom_sf(1, 2, 0.1), 0.19)


def test_lag_from_counts_grid1_magnitude_case_settles_at_zero() -> None:
    n = [4, 3, 2, 4, 6, 8, 6, 3, 7, 5, 8, 8, 6, 1, 1, 8, 2, 5, 2, 7, 5]
    f = [1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1]
    assert lag_from_counts(n, f, 17 / 240) == 0


def test_lag_from_counts_half_flagged_for_six_days_has_lag_six() -> None:
    f = [10] * 6 + [0] * (W - 6)
    assert lag_from_counts([20] * W, f, 0.01) == 6


def test_lag_from_counts_never_settling_and_empty_windows() -> None:
    assert lag_from_counts([10] * W, [10] * W, 0.0) == WINDOW_DAYS
    assert lag_from_counts([0] * W, [0] * W, 0.0) == 0  # empty windows are settled


def _spy_replay(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from agentfw.bench.replay import replay as real

    seen: list[str] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["outcomes"])
        return real(*args, **kwargs)

    monkeypatch.setattr("agentfw.bench.lag_probe.replay", spy)
    return seen


def test_measure_detailed_passes_the_outcome_mode_to_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentfw.bench.ci_regress import CI_DATASET
    from agentfw.bench.lag_probe import measure, measure_detailed
    from agentfw.core.config import EngineConfig
    from agentfw.synth.generate import generate

    generate(CI_DATASET, tmp_path / "ds")
    seen = _spy_replay(monkeypatch)
    cfg = EngineConfig()
    default = measure_detailed(tmp_path / "ds", cfg)
    assert seen == ["allow"]  # default unchanged
    assert measure_detailed(tmp_path / "ds", cfg, "allow") == default
    review = measure_detailed(tmp_path / "ds", cfg, "review")
    assert seen == ["allow", "allow", "review"]
    assert set(review) == set(default)
    assert measure(tmp_path / "ds", cfg, "review") == {n: int(d["lag"]) for n, d in review.items()}
    assert seen[-1] == "review"


def test_measure_detailed_can_score_as_a_live_proxy_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentfw.bench import lag_probe
    from agentfw.bench.ci_regress import CI_DATASET
    from agentfw.bench.replay import replay
    from agentfw.core.config import EngineConfig
    from agentfw.synth.generate import generate

    generate(CI_DATASET, tmp_path / "ds")
    views: list[str] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        views.append(kwargs["score_view"])
        return replay(*args, **kwargs)

    monkeypatch.setattr(lag_probe, "replay", spy)
    lag_probe.measure_detailed(tmp_path / "ds", EngineConfig())
    lag_probe.measure_detailed(tmp_path / "ds", EngineConfig(), score_view="pre_response")
    assert views == ["full", "pre_response"]  # the default is unchanged


def test_cli_protocol_flag_writes_the_label(tmp_path: Path) -> None:
    import json

    from agentfw.bench.ci_regress import CI_DATASET
    from agentfw.bench.lag_probe import main
    from agentfw.bench.replay import PROTOCOL_LABELS
    from agentfw.synth.generate import generate

    generate(CI_DATASET, tmp_path / "ds")
    for flags, mode in (([], "allow"), (["--protocol", "review"], "review")):
        out = tmp_path / f"{mode}.json"
        assert main(["--traces", str(tmp_path / "ds"), "--out", str(out), *flags]) == 0
        assert json.loads(out.read_text())["protocol"] == PROTOCOL_LABELS[mode]  # type: ignore[index]


def test_measure_detailed_passes_hints_to_the_engine_only_when_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``hints`` is optional: without it the engine is built exactly as before (``cfg`` alone, no
    hints), with it the engine gets them, as the gate replay's engine does."""
    from agentfw.bench.ci_regress import CI_DATASET
    from agentfw.bench.dataset import load_schema_hints
    from agentfw.bench.lag_probe import measure_detailed
    from agentfw.bench.registry import make_detector as real
    from agentfw.core.config import EngineConfig
    from agentfw.core.engine import Engine
    from agentfw.synth.generate import generate

    generate(CI_DATASET, tmp_path / "ds")
    built: list[tuple[str, dict[str, Any], Any]] = []

    def spy(name: str, **kw: Any) -> Any:
        det = real(name, **kw)
        built.append((name, kw, det))
        return det

    monkeypatch.setattr("agentfw.bench.lag_probe.make_detector", spy)
    cfg = EngineConfig()
    default = measure_detailed(tmp_path / "ds", cfg)
    assert measure_detailed(tmp_path / "ds", cfg, "allow", hints=None) == default
    hints = load_schema_hints(tmp_path / "ds")
    assert hints  # the generated dataset carries schemas.jsonl
    hinted = measure_detailed(tmp_path / "ds", cfg, hints=hints)
    assert [(name, kw) for name, kw, _ in built] == [
        ("engine", {"cfg": cfg}),
        ("engine", {"cfg": cfg}),
        ("engine", {"cfg": cfg, "hints": hints}),
    ]
    engines = [det for _, _, det in built]
    assert all(isinstance(e, Engine) for e in engines)
    assert not engines[0].hints and engines[2].hints is hints
    # schema hints carry no kind: with the default config they change no score or decision
    assert hinted == default
