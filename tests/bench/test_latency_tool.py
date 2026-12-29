"""The repeated-pass latency tool (``agentfw.bench.latency``), on stub engines with known costs."""

from __future__ import annotations

import gc
import json
import statistics
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from agentfw.bench.dataset import load_dir
from agentfw.bench.latency import (
    DIAGNOSTIC_LINE,
    IDLE_LOAD,
    PROFILES,
    SYNTH_HINTS,
    LatencyReport,
    Pair,
    PassStats,
    main,
    measure,
    pairs_from_dataset,
    render,
    synthetic_pairs,
)
from agentfw.core.config import EngineConfig
from agentfw.core.engine import ALL_DETECTORS, Engine
from agentfw.core.envelope import ActionEnvelope, DetectorResult, Outcome
from agentfw.core.normalize import SessionTracker
from agentfw.pilot.firewall import profile_config

FAKE60 = Path(__file__).resolve().parents[1] / "tier2" / "data" / "fake60"
DAY_MS = 86_400_000


class _Clock:
    """Stands in for the tool's ``perf_counter_ns``. Only the stub's calls move it, so what the tool
    measures is the same on a busy machine as on a quiet one."""

    def __init__(self) -> None:
        self.ns = 0

    def __call__(self) -> int:
        return self.ns

    def spend(self, us: float) -> None:
        self.ns += int(us * 1000)


CLOCK = _Clock()


@pytest.fixture
def stub_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agentfw.bench.latency.perf_counter_ns", CLOCK)


def _pairs(n: int) -> list[Pair]:
    """``n`` pairs of two distinct envelopes each (the second a copy with another id)."""
    tracker = SessionTracker()
    base = synthetic_pairs(n, tracker=tracker)
    return [(s, replace(u, envelope_id=u.envelope_id + "-u")) for s, u in base]


def _delay(j: int) -> float:
    """The stub's cost of its ``j``-th timed call: 20 to 2,000 us in steps of 20."""
    return float((j % 100 + 1) * 20)


class _Stub:
    """Scores and updates at a known cost: ``score`` costs ``_delay(j) * scale`` on the ``j``-th
    timed call (calls after the first ``n_warm``), ``update`` costs ``upd_us``. Records every call
    as ``(method, envelope_id)``."""

    def __init__(
        self,
        n_warm: int,
        *,
        scale: float = 1.0,
        upd_us: float = 0.0,
        gc_score_at: frozenset[int] = frozenset(),
        gc_update_at: frozenset[int] = frozenset(),
    ) -> None:
        self.n_warm, self.scale, self.upd_us = n_warm, scale, upd_us
        self.gc_score_at, self.gc_update_at = gc_score_at, gc_update_at
        self.calls: list[tuple[str, str]] = []
        self._n_score = 0
        self._n_update = 0

    def score(self, e: ActionEnvelope) -> DetectorResult:
        self.calls.append(("score", e.envelope_id))
        j = self._n_score - self.n_warm
        self._n_score += 1
        if j >= 0:
            if j in self.gc_score_at:
                gc.collect()
            CLOCK.spend(_delay(j) * self.scale)
        return DetectorResult(fused_score=0.0, per_detector=(), reasons=(), latency_us=0.0)

    def update(self, e: ActionEnvelope, outcome: Outcome) -> None:
        self.calls.append(("update", e.envelope_id))
        j = self._n_update - self.n_warm
        self._n_update += 1
        if j >= 0:
            if j in self.gc_update_at:
                gc.collect()
            CLOCK.spend(self.upd_us)


@pytest.fixture
def no_auto_gc() -> Iterator[None]:
    """Automatic collections off, so only the collections a stub forces happen."""
    was = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was:
            gc.enable()


def test_percentiles_are_those_of_the_known_costs(stub_clock: None) -> None:
    n_warm, n_timed = 10, 200
    pairs = _pairs(n_warm + n_timed)
    rep = measure(lambda: _Stub(n_warm), pairs, n_warm=n_warm, n_timed=n_timed, passes=2)
    want = np.array([_delay(j) for j in range(n_timed)])
    p50, p95, p99 = np.percentile(want, [50, 95, 99])
    assert len(rep.passes) == 2 and rep.n_warm == n_warm and rep.n_timed == n_timed
    for p in rep.passes:
        assert p.p50 == pytest.approx(p50)
        assert p.p95 == pytest.approx(p95)
        assert p.p99 == pytest.approx(p99)
        assert p.max == want.max()
        assert p.p50 <= p.p95 <= p.p99 <= p.max


def test_pooled_median_min_max_are_computed_as_named(stub_clock: None) -> None:
    n_warm, n_timed = 5, 100
    pairs = _pairs(n_warm + n_timed)
    scales = iter([1.0, 2.0, 0.5])
    rep = measure(
        lambda: _Stub(n_warm, scale=next(scales)), pairs, n_warm=n_warm, n_timed=n_timed, passes=3
    )
    p99s = [p.p99 for p in rep.passes]
    assert p99s[1] > p99s[0] > p99s[2]  # one fresh engine per pass, in order
    assert rep.median_p99 == statistics.median(p99s) == p99s[0]
    assert rep.min_p99 == min(p99s) == p99s[2]
    assert rep.max_p99 == max(p99s) == p99s[1]
    pooled = np.concatenate([[_delay(j) * s for j in range(n_timed)] for s in (1.0, 2.0, 0.5)])
    assert rep.pooled_p99 == pytest.approx(float(np.percentile(pooled, 99)))


def test_a_gc_forced_inside_a_timed_call_is_counted(no_auto_gc: None) -> None:
    n_warm, n_timed = 5, 20
    pairs = _pairs(n_warm + n_timed)
    rep = measure(
        lambda: _Stub(
            n_warm, scale=0.01, gc_score_at=frozenset({3, 11}), gc_update_at=frozenset({4})
        ),
        pairs,
        n_warm=n_warm,
        n_timed=n_timed,
        passes=2,
    )
    # the two in score (timed) count; the one in update (untimed under what="score") does not
    assert [p.gc_in_timed for p in rep.passes] == [2, 2]


def test_what_update_times_update_on_the_second_envelope_after_an_untimed_score(
    stub_clock: None,
) -> None:
    n_warm, n_timed = 4, 30
    pairs = _pairs(n_warm + n_timed)
    stubs: list[_Stub] = []

    def make() -> _Stub:
        stubs.append(_Stub(n_warm, scale=5.0, upd_us=100.0))
        return stubs[-1]

    rep = measure(make, pairs, n_warm=n_warm, n_timed=n_timed, passes=1, what="update")
    assert rep.what == "update"
    # score costs 100 to 10,000 us here; only update's 100 us is in the timed numbers
    assert rep.passes[0].p50 == rep.passes[0].max == 100.0
    want = [
        x
        for s, u in pairs[: n_warm + n_timed]
        for x in (("score", s.envelope_id), ("update", u.envelope_id))
    ]
    assert stubs[0].calls == want


def test_score_is_timed_and_update_follows_on_the_second_envelope(stub_clock: None) -> None:
    n_warm, n_timed = 4, 30
    pairs = _pairs(n_warm + n_timed)
    stubs: list[_Stub] = []

    def make() -> _Stub:
        stubs.append(_Stub(n_warm, scale=0.0, upd_us=3_000.0))
        return stubs[-1]

    rep = measure(make, pairs, n_warm=n_warm, n_timed=n_timed, passes=1)
    assert rep.what == "score" and rep.passes[0].max == 0.0  # update's 3 ms is not timed
    assert stubs[0].calls[1::2] == [("update", u.envelope_id) for _, u in pairs]


def test_warm_share_counts_keys_with_thirty_prior_observations() -> None:
    tracker = SessionTracker()
    pairs = synthetic_pairs(100, tracker=tracker)
    # synthetic keys: 2 agents x 2 tools, each key every 4th call; with 60 warm calls every key
    # has 15 prior observations at the first timed call and reaches 30 after 60 more calls
    rep = measure(lambda: _Stub(60, scale=0.0), pairs, n_warm=60, n_timed=40, passes=1)
    keys = [(s.agent_id, s.tool_id) for s, _ in pairs]
    want = sum(keys[: 60 + j].count(keys[60 + j]) >= 30 for j in range(40)) / 40
    assert rep.warm_share == want


def test_measure_refuses_too_few_pairs() -> None:
    with pytest.raises(ValueError, match="pairs"):
        measure(lambda: _Stub(5), _pairs(10), n_warm=5, n_timed=6, passes=1)


def test_load_and_idle_are_recorded() -> None:
    rep = measure(lambda: _Stub(2, scale=0.0), _pairs(4), n_warm=2, n_timed=2, passes=1)
    assert rep.load1_before >= 0.0 and rep.load1_after >= 0.0
    assert rep.idle == (rep.load1_before <= IDLE_LOAD)
    assert IDLE_LOAD == 2.0


def test_render_prints_all_four_p99s_and_the_diagnostic_line() -> None:
    p = PassStats(p50=1.0, p95=2.0, p99=3.0, max=4.0, gc_in_timed=0)
    rep = LatencyReport(
        what="score",
        config="default",
        n_warm=1,
        n_timed=2,
        warm_share=1.0,
        passes=(p, p),
        pooled_p99=3.25,
        median_p99=3.5,
        min_p99=2.75,
        max_p99=4.5,
        load1_before=0.5,
        load1_after=0.75,
        idle=True,
    )
    text = render(rep)
    for word in ("pooled", "median", "min", "max", "3.2", "3.5", "2.8", "4.5"):
        assert word in text
    assert DIAGNOSTIC_LINE in text
    assert DIAGNOSTIC_LINE == (
        "diagnostic; the spec §6.11 criterion is the single-pass tests in "
        "tests/perf/test_latency.py"
    )


# -- pairs_from_dataset ---------------------------------------------------------------------------


def test_pairs_from_dataset_keeps_order_and_blanks_only_the_scored_response() -> None:
    raws, _, _ = load_dir(FAKE60)
    ordered = sorted(raws, key=lambda r: (r.ts_unix_ms, r.session_id, r.seq_no))
    pairs = pairs_from_dataset(FAKE60, tile_to=1)
    assert len(pairs) == len(raws)
    assert [s.envelope_id for s, _ in pairs] == [r.envelope_id for r in ordered]
    assert [u.envelope_id for _, u in pairs] == [r.envelope_id for r in ordered]
    assert all(s.response_meta is None for s, _ in pairs)
    assert [u.response_meta for _, u in pairs] == [r.response_meta for r in ordered]
    assert any(r.response_meta is not None for r in ordered)
    assert [s.args for s, _ in pairs] == [r.args for r in ordered]


def test_pairs_from_dataset_full_view_passes_the_same_envelope_twice() -> None:
    pairs = pairs_from_dataset(FAKE60, score_view="full", tile_to=1)
    assert all(s is u for s, u in pairs)
    assert any(s.response_meta is not None for s, _ in pairs)


def test_pairs_from_dataset_tiles_with_unique_ids_and_whole_day_shifts() -> None:
    n = len(load_dir(FAKE60)[0])
    pairs = pairs_from_dataset(FAKE60, tile_to=2 * n + 1)
    assert len(pairs) == 3 * n  # whole tiles until at least tile_to
    ids = [s.envelope_id for s, _ in pairs]
    assert len(set(ids)) == len(ids)
    assert [u.envelope_id for _, u in pairs] == ids
    tiles = [pairs[k * n : (k + 1) * n] for k in range(3)]
    sessions = [{s.session_id for s, _ in t} for t in tiles]
    assert not (sessions[0] & sessions[1]) and not (sessions[1] & sessions[2])
    assert not (sessions[0] & sessions[2])
    ts = [s.ts_unix_ms for s, _ in pairs]
    assert ts == sorted(ts)  # each tile starts after the previous one ends
    for k in (1, 2):
        pairs_k = zip(tiles[0], tiles[k], strict=True)
        shifts = {b.ts_unix_ms - a.ts_unix_ms for (a, _), (b, _) in pairs_k}
        assert len(shifts) == 1
        (shift,) = shifts
        assert shift > 0 and shift % DAY_MS == 0
        assert [(s.agent_id, s.tool_id, s.args) for s, _ in tiles[k]] == [
            (s.agent_id, s.tool_id, s.args) for s, _ in tiles[0]
        ]


# -- profiles and the synthetic stream ------------------------------------------------------------


def test_every_profile_builds_the_documented_configuration() -> None:
    assert set(PROFILES) == {"default", "hold", "hold-stream"}
    d = PROFILES["default"]()
    assert d.cfg == EngineConfig() and d.enabled == ALL_DETECTORS and not d.hints
    h = PROFILES["hold"]()
    assert h.cfg == EngineConfig().replace(learn_flagged="hold")
    assert h.enabled == ALL_DETECTORS and not h.hints
    hs = PROFILES["hold-stream"]()
    cfg, enabled = profile_config("hold-stream")
    assert hs.cfg == cfg and hs.enabled == enabled and not hs.hints
    for make in PROFILES.values():
        a, b = make(), make()
        assert isinstance(a, Engine) and a is not b  # a fresh engine per call


def test_synthetic_stream_is_the_single_pass_tests_stream() -> None:
    from tests.perf.test_latency import HOLD_HINTS, _stream

    tracker_a, tracker_b = SessionTracker(), SessionTracker()
    want = _stream(300, 0, np.random.default_rng(0), tracker_a)
    got = synthetic_pairs(300, tracker=tracker_b)
    assert all(s is u for s, u in got) and len(got) == len(want) == 300

    def key(e: ActionEnvelope) -> tuple[object, ...]:
        args = {k: v for k, v in e.args.items() if k != "discount_pct"}
        return (e.envelope_id, e.session_id, e.agent_id, e.seq_no, e.ts_unix_ms, e.tool_id, args)

    assert [key(s) for s, _ in got] == [key(e) for e in want]
    for (s, _), e in zip(got, want, strict=True):  # one draw, rounded maybe one ulp apart
        a, b = s.args["discount_pct"], e.args["discount_pct"]
        assert isinstance(a, float) and isinstance(b, float)
        assert a == pytest.approx(b, rel=1e-15, abs=1e-14)
        assert s.response_meta == e.response_meta
    assert SYNTH_HINTS == HOLD_HINTS


# -- CLI ------------------------------------------------------------------------------------------


def test_cli_writes_the_report_json_and_prints_the_diagnostic_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "lat.json"
    argv = ["--profile", "default", "--traces", str(FAKE60), "--passes", "2"]
    argv += ["--n-warm", "100", "--n-timed", "200", "--tile-to", "300", "--json", str(out)]
    assert main(argv) == 0
    doc = json.loads(out.read_text())
    assert doc["config"] == "default" and doc["what"] == "score"
    assert doc["n_warm"] == 100 and doc["n_timed"] == 200 and len(doc["passes"]) == 2
    assert {"pooled_p99", "median_p99", "min_p99", "max_p99", "idle"} <= set(doc)
    assert doc["min_p99"] > 0.0  # a real engine on the real clock
    printed = capsys.readouterr().out
    assert DIAGNOSTIC_LINE in printed and "pooled" in printed


def test_cli_needs_exactly_one_source(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["--profile", "default", "--json", str(tmp_path / "x.json")])
    with pytest.raises(SystemExit):
        main(
            ["--profile", "default", "--synthetic", "--traces", str(FAKE60)]
            + ["--json", str(tmp_path / "x.json")]
        )


def test_engine_factory_adds_hints_and_none_is_the_profile_itself() -> None:
    from agentfw.bench.latency import engine_factory

    for name in PROFILES:
        plain, hinted = engine_factory(name)(), engine_factory(name, SYNTH_HINTS)()
        ref = PROFILES[name]()
        assert plain.cfg == ref.cfg == hinted.cfg and plain.enabled == hinted.enabled
        assert not plain.hints and dict(hinted.hints) == SYNTH_HINTS
    with pytest.raises(ValueError, match="profile"):
        engine_factory("nope")


def test_field_counts_counts_flat_and_derived_fields_of_the_scored_envelopes() -> None:
    from agentfw.bench.latency import field_counts

    pairs = _pairs(50)
    got = field_counts(pairs)
    assert sum(got.values()) == 50
    assert got == Counter(len(s.flat_args) + len(s.derived) for s, _ in pairs)
