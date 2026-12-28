"""Latency gate (spec §6.11): p99 of ``Engine.score`` < 200 µs on warm keys with <= 20 fields."""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from agentfw.bench.dataset import load_dir, load_schema_hints
from agentfw.bench.registry import make_detector
from agentfw.bench.trajectory import bench_config
from agentfw.core.config import EngineConfig, profile_config
from agentfw.core.detectors.sequence import ReadRecord
from agentfw.core.engine import Engine
from agentfw.core.envelope import (
    ActionEnvelope,
    Decision,
    DetectorResult,
    Outcome,
    RawCall,
    ResponseMeta,
)
from agentfw.core.hints import ToolAnnotations, ToolHint
from agentfw.core.ids import ulid_from
from agentfw.core.normalize import SessionTracker, normalize
from agentfw.core.read_index import MAX_VALUES
from agentfw.core.trajectory.flags import Flag
from agentfw.core.trajectory.session import SessionRecord, SessionVerdict
from agentfw.synth.generate import generate

pytestmark = pytest.mark.slow

N_WARM = 5_000
N_SCORED = 10_000
P99_BUDGET_US = 200.0
AGENTS = ("agent_a", "agent_b")
TOOLS = ("stripe.create_refund", "zendesk.update_ticket")
T0 = 1_700_000_000_000


def _args(rng: np.random.Generator, i: int) -> dict[str, Any]:
    """20 fields (flat + derived): numeric, categorical, ids, an email and a bool."""
    return {
        "amount": round(float(rng.lognormal(3.6, 0.4)), 2),
        "fee": round(float(rng.lognormal(1.0, 0.3)), 2),
        "quantity": int(rng.integers(1, 5)),
        "discount_pct": float(rng.uniform(0, 20)),
        "tax": round(float(rng.lognormal(0.5, 0.2)), 2),
        "currency": ["usd", "eur", "gbp"][int(rng.integers(0, 3))],
        "status": ["open", "pending", "closed"][int(rng.integers(0, 3))],
        "priority": ["low", "normal", "high"][int(rng.integers(0, 3))],
        "channel": ["web", "email", "phone"][int(rng.integers(0, 3))],
        "reason": ["duplicate", "fraudulent", "requested_by_customer"][int(rng.integers(0, 3))],
        "region": ["us", "eu"][int(rng.integers(0, 2))],
        "customer_id": f"cus_{int(rng.integers(0, 200)):010d}",  # id + derived __prefix__
        "charge_id": f"ch_{i:012d}",  # fresh id every call, + derived __prefix__
        "email": f"user{int(rng.integers(0, 50))}@acme.example",  # id + derived __domain__
        "notify": bool(rng.integers(0, 2)),
        "lang": ["en", "de"][int(rng.integers(0, 2))],
        "source": ["agent", "api"][int(rng.integers(0, 2))],
    }


def _stream(
    n: int, start: int, rng: np.random.Generator, tracker: SessionTracker
) -> list[ActionEnvelope]:
    out: list[ActionEnvelope] = []
    for k in range(n):
        i = start + k
        agent = AGENTS[i % len(AGENTS)]
        raw = RawCall(
            envelope_id=ulid_from(T0 + i * 7_000, i),
            session_id=f"{agent}-s{i // 20}",
            agent_id=agent,
            principal_id="p1",
            seq_no=(i // len(AGENTS)) % 10,
            ts_unix_ms=T0 + i * 7_000,  # one call every 7 s: minutes roll over regularly
            tool_id=TOOLS[(i // len(AGENTS)) % len(TOOLS)],
            args=_args(rng, i),
            response_meta=ResponseMeta(item_count=int(rng.integers(1, 10))),
        )
        e = normalize(raw, tracker)
        tracker.observe(e)
        out.append(e)
    return out


def _p99(
    eng: Engine,
    seen: Callable[[DetectorResult], None] | None = None,
    stream: Callable[[int, int, np.random.Generator, SessionTracker], list[ActionEnvelope]] = (
        _stream
    ),
) -> tuple[float, float]:
    """(p50, p99) of ``eng.score`` over the scored stream, after the warm-up stream. ``seen`` is
    shown every timed result, outside the timed region."""
    rng = np.random.default_rng(0)
    tracker = SessionTracker()
    warm = stream(N_WARM, 0, rng, tracker)
    scored = stream(N_SCORED, N_WARM, rng, tracker)
    assert max(len(e.flat_args) + len(e.derived) for e in scored) <= 20

    for e in warm:
        eng.score(e)
        eng.update(e, Outcome.ALLOWED)
    lat = np.empty(N_SCORED)
    for j, e in enumerate(scored):
        t0 = perf_counter_ns()
        res = eng.score(e)
        lat[j] = (perf_counter_ns() - t0) / 1000.0
        if seen is not None:
            seen(res)
        eng.update(e, Outcome.ALLOWED)
    p50, p99 = np.percentile(lat, [50, 99])
    return float(p50), float(p99)


@pytest.mark.skipif(os.environ.get("AFW_SKIP_PERF") == "1", reason="AFW_SKIP_PERF=1 set")
@pytest.mark.parametrize(
    "cfg", [EngineConfig(), profile_config("hold-fixed")], ids=["default", "hold-fixed"]
)
def test_score_p99_under_budget(cfg: EngineConfig, request: pytest.FixtureRequest) -> None:
    p50, p99 = _p99(Engine(cfg))
    name = request.node.callspec.id
    print(f"{name}: Engine.score latency: p50={p50:.1f} us p99={p99:.1f} us (n={N_SCORED})")
    assert p99 < P99_BUDGET_US, f"p99={p99:.1f} us (p50={p50:.1f} us)"


# -- hold mode with the trajectory switches it runs with ------------------------------------------

#: Hold mode (Amendment A2, the frozen defaults) with the three trajectory switches it runs with
#: (``docs/decisions/014-hold-with-trajectory.md``).
HOLD_LIFTED = EngineConfig().replace(
    learn_flagged="hold", br_mode="score", escalate=True, sessions=True
)
#: The refund tool declared destructive: its calls are irreversible, so the flagged ones go
#: through the escalation stage.
HOLD_HINTS = {TOOLS[0]: ToolHint(annotations=ToolAnnotations(destructive=True))}


@pytest.mark.skipif(os.environ.get("AFW_SKIP_PERF") == "1", reason="AFW_SKIP_PERF=1 set")
def test_score_p99_under_budget_with_hold_and_the_lifted_switches() -> None:
    """The same bound, on the same stream, for hold mode with ``br_mode="score"``, ``escalate``
    and ``sessions`` on. Non-vacuity: the timed calls include flagged and escalated calls and
    calls of sessions with a flag density, and the engine holds held calls and session records."""
    eng = Engine(HOLD_LIFTED, hints=HOLD_HINTS)
    n: Counter[str] = Counter()

    def seen(res: DetectorResult) -> None:
        t = res.trajectory
        assert t is not None
        n["flagged"] += res.decision in (Decision.BLOCK, Decision.REQUIRE_APPROVAL)
        n["escalated"] += t.escalated
        n["dense"] += bool(t.density)

    p50, p99 = _p99(eng, seen)
    held = eng.hold_stats()["held"]
    sessions = sum(isinstance(r, SessionRecord) for _, r in eng.store.items())
    print(
        f"hold + lifted switches Engine.score latency: p50={p50:.1f} us p99={p99:.1f} us "
        f"(n={N_SCORED}); timed calls: flagged {n['flagged']}, escalated {n['escalated']}, "
        f"with a flag density {n['dense']}; held calls {held}, session records {sessions}"
    )
    assert n["flagged"] > 0 and n["escalated"] > 0 and n["dense"] > 0
    assert held > 0 and sessions > 0
    assert p99 < P99_BUDGET_US, f"p99={p99:.1f} us (p50={p50:.1f} us)"


# -- the read index (read-index design, check R3) -------------------------------------------------

#: Hold with the 0.95 warm-up ceiling and the read rule: the ``hold-ceiling-95-read`` matrix row.
READ_INDEX = EngineConfig().replace(
    learn_flagged="hold", cal_warm_ceiling=0.95, seq_read_index=True
)
READ_TOOL, WRITE_TOOL = "repo.get_file", "repo.update_file"
READ_HINTS = {READ_TOOL: ToolHint(kind="read"), WRITE_TOOL: ToolHint(kind="write")}
PATH_CHARS = 60
UNREAD_EVERY = 100  # one write in this many names a path the session never read
#: What a write takes over from the read before it: it acts on the record that was read.
SAME_RECORD = ("customer_id", "charge_id", "email", "region", "lang")
LONG_EVERY = 3  # one read-write pair in this many goes to the agent's one long session


def _path(kind: str, i: int) -> str:
    return f"services/{kind}/{i:06d}/".ljust(PATH_CHARS - 3, "m") + ".py"


def _read_write_stream(
    n: int, start: int, rng: np.random.Generator, tracker: SessionTracker
) -> list[ActionEnvelope]:
    """Each agent reads a path, then writes it. One pair in ``LONG_EVERY`` goes to the agent's long
    session, the others fill sessions of 20 calls."""
    out: list[ActionEnvelope] = []
    read: dict[str, dict[str, Any]] = {}
    for i in range(start, start + n):
        agent = AGENTS[i % len(AGENTS)]
        pair, write = divmod(i // len(AGENTS), 2)
        long = pair % LONG_EVERY == 0
        unread = bool(write) and pair % UNREAD_EVERY == UNREAD_EVERY - 1
        args = _args(rng, i)
        del args["source"]  # the path adds one field: still 20
        args["path"] = _path("new" if unread else "src", pair)
        if write:
            args.update({k: read[agent][k] for k in SAME_RECORD})
        else:
            read[agent] = args
        raw = RawCall(
            envelope_id=ulid_from(T0 + i * 7_000, i),
            session_id=f"{agent}-long" if long else f"{agent}-s{pair // 15}",
            agent_id=agent,
            principal_id="p1",
            seq_no=i // len(AGENTS),
            ts_unix_ms=T0 + i * 7_000,
            tool_id=WRITE_TOOL if write else READ_TOOL,
            args=args,
            response_meta=ResponseMeta(item_count=None if write else 1),
        )
        e = normalize(raw, tracker)
        tracker.observe(e)
        out.append(e)
    if start:  # the timed part: the long sessions were full before it began
        assert all(e.index_truncated for e in out if e.session_id.endswith("-long"))
        for agent in AGENTS:
            index = tracker.index(f"{agent}-long")
            assert index is not None and len(index) == MAX_VALUES
    return out


@pytest.mark.skipif(os.environ.get("AFW_SKIP_PERF") == "1", reason="AFW_SKIP_PERF=1 set")
@pytest.mark.parametrize(
    "cfg",
    [READ_INDEX, READ_INDEX.replace(rule_block=True), profile_config("strict")],
    ids=["read", "read-block", "strict"],
)
def test_score_p99_under_budget_with_the_read_index(
    cfg: EngineConfig, request: pytest.FixtureRequest
) -> None:
    """The same bound with the read rule really running: declared kinds, reads before writes, a
    60-character path, learned records past ``prereq_min_n`` and, among the timed calls, one
    session per agent at the index's value cap. Once more with ``rule_block`` on: its check runs on
    every call; and with the whole strict profile."""
    timed: list[ActionEnvelope] = []

    def stream(
        n: int, start: int, rng: np.random.Generator, tracker: SessionTracker
    ) -> list[ActionEnvelope]:
        timed[:] = _read_write_stream(n, start, rng, tracker)
        return list(timed)

    eng = Engine(cfg, hints=READ_HINTS)
    fired = ruled = 0

    def seen(res: DetectorResult) -> None:
        nonlocal fired, ruled
        ruled += res.trajectory is not None and res.trajectory.rule_block is not None
        fired += any(
            d.detector == "sequence"
            and d.evidence.get("fired") == "read"
            and d.evidence["unread_path"] == "path"
            for d in res.per_detector
        )

    p50, p99 = _p99(eng, seen, stream)
    truncated = sum(e.index_truncated for e in timed)
    learned = max((r.total for _, r in eng.store.items() if isinstance(r, ReadRecord)), default=0)
    print(
        f"read index, {request.node.callspec.id}: Engine.score latency: p50={p50:.1f} us "
        f"p99={p99:.1f} us (n={N_SCORED}); "
        f"timed calls: read fired on the path {fired}, in a truncated session {truncated}, "
        f"blocked by a rule {ruled}; "
        f"most calls learned by one read record {learned}"
    )
    assert fired > 0 and truncated > 0
    assert learned >= READ_INDEX.prereq_min_n
    assert p99 < P99_BUDGET_US, f"p99={p99:.1f} us (p50={p50:.1f} us)"


# -- every trajectory switch on (plan Global Constraints, Task 4.1; T-55) ------------------------

#: The bench config (``trajectory.bench_config``: SW1 + loop, spin, stall, splice) cut to 12 days
#: (about 23,000 calls): real tool calls with the dataset's captured schemas, so the gate,
#: escalation, provisional flags and session verdicts run at the bench's own rates.
TRAJ_DAYS = 12
TRAJ_WARM = 10_000
TRAJ_SCORED = 10_000


@dataclass(frozen=True, slots=True)
class TrajRun:
    lat: NDArray[np.float64]
    escalated: int
    gate_outcomes: int
    not_ok_verdicts: int
    provisional: int
    irreversible: int


@pytest.fixture(scope="module")
def traj_run(tmp_path_factory: pytest.TempPathFactory) -> TrajRun:
    """``engine-traj`` with the dataset's schemas as hints scores the calls after the first
    ``TRAJ_WARM`` (replay order, each call updated with ``ALLOWED``); ``score`` is timed on the
    next ``TRAJ_SCORED`` calls, and what the trajectory paths did on them is counted."""
    d = tmp_path_factory.mktemp("traj_perf")
    generate(bench_config(0).model_copy(update={"days": TRAJ_DAYS}), d)
    raws, _, _ = load_dir(d)
    raws = sorted(raws, key=lambda r: (r.ts_unix_ms, r.session_id, r.seq_no))
    assert len(raws) >= TRAJ_WARM + TRAJ_SCORED
    eng = make_detector("engine-traj", hints=load_schema_hints(d))
    assert isinstance(eng, Engine) and eng.cfg.br_mode == "modulate" and eng.hints
    tracker = SessionTracker()
    lat = np.empty(TRAJ_SCORED)
    esc = gate = not_ok = prov = irr = 0
    for i, raw in enumerate(raws[: TRAJ_WARM + TRAJ_SCORED]):
        e = normalize(raw, tracker)
        t0 = perf_counter_ns()
        res = eng.score(e)
        dt = (perf_counter_ns() - t0) / 1000.0
        eng.update(e, Outcome.ALLOWED)
        tracker.observe(e)
        j = i - TRAJ_WARM
        if j < 0:
            continue
        lat[j] = dt
        t = res.trajectory
        assert t is not None
        esc += t.escalated
        gate += t.gate is not None
        not_ok += t.session_verdict not in (None, SessionVerdict.OK)
        prov += Flag.PROVISIONAL in t.flags
        irr += t.irreversible
    return TrajRun(lat, esc, gate, not_ok, prov, irr)


@pytest.mark.skipif(os.environ.get("AFW_SKIP_PERF") == "1", reason="AFW_SKIP_PERF=1 set")
def test_every_switch_stream_exercises_the_trajectory_paths(traj_run: TrajRun) -> None:
    """Non-vacuity: the timed calls go through escalation, the gate, provisional flags and
    non-OK session verdicts, so the latency below is the cost of those paths."""
    r = traj_run
    print(
        f"engine-traj timed calls: escalated {r.escalated}, gate outcomes {r.gate_outcomes}, "
        f"non-OK verdicts {r.not_ok_verdicts}, provisional {r.provisional}, "
        f"irreversible {r.irreversible} (n={TRAJ_SCORED})"
    )
    assert r.escalated > 0 and r.gate_outcomes > 0
    assert r.not_ok_verdicts > 0 and r.provisional > 0 and r.irreversible > 0


@pytest.mark.skipif(os.environ.get("AFW_SKIP_PERF") == "1", reason="AFW_SKIP_PERF=1 set")
def test_score_p99_under_budget_with_every_trajectory_switch_on(traj_run: TrajRun) -> None:
    """The same bound with every trajectory switch on (``engine-traj``: v1 + vital and
    ``registry.TRAJ_SWITCHES``), on bench calls with their schemas. Was a strict xfail (p99
    207-235 us, T-55) while F5's escalation re-ran the fusion; it reuses the fused score since
    T-60 (same output), and the 1,018 escalated calls no longer pay twice."""
    p50, p99 = np.percentile(traj_run.lat, [50, 99])
    print(f"engine-traj Engine.score latency: p50={p50:.1f} us p99={p99:.1f} us (n={TRAJ_SCORED})")
    assert p99 < P99_BUDGET_US, f"p99={p99:.1f} us (p50={p50:.1f} us)"
