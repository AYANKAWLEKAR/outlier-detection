"""Task A2.5: the adaptation-lag probe (inject + lag_days + SW1 availability)."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, cast

import pytest

from agentfw.bench.dataset import load_dir
from agentfw.bench.lag_probe import (
    DAY_MS,
    MAGNITUDE_FACTOR,
    NOVELTY_VALUE,
    PROBES,
    START_DAY,
    VELOCITY_COPIES,
    WINDOW_DAYS,
    inject,
    lag_days,
    start_ms_of,
)
from agentfw.bench.replay import ScoreRow
from agentfw.core.envelope import RawCall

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


def test_inject_is_deterministic_and_touches_only_probe_sessions() -> None:
    a, ids_a = inject(RAWS)
    b, ids_b = inject(RAWS)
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
    a, ids = inject(RAWS)
    n_orig = sum(1 for r in RAWS if r.agent_id == "support-refunds-c")
    vel = [r for r in a if r.envelope_id in ids["velocity"]]
    assert len(ids["velocity"]) > 0
    copies = [r for r in vel if r.envelope_id.endswith(("-p1", "-p2"))]
    assert len(copies) == VELOCITY_COPIES * (len(vel) - len(copies))
    assert len(copies) > 0 and len(vel) <= n_orig * (1 + VELOCITY_COPIES)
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


def _ids(rows: list[ScoreRow]) -> set[str]:
    return {r.envelope_id for r in rows}


def test_lag_is_first_day_after_which_share_stays_low() -> None:
    rows = day_rows([1.0, 1.0, 0.5, 0.0, 0.04, 0.0] + [0.0] * 15)
    assert lag_days(rows, _ids(rows), START_MS, 0.1) == 3


def test_lag_never_settling_is_window() -> None:
    rows = day_rows([1.0] * 21)
    assert lag_days(rows, _ids(rows), START_MS, 0.1) == WINDOW_DAYS


def test_lag_ignores_unscored_and_other_ids() -> None:
    rows = day_rows([0.0] * 21)
    rows[0].threshold = None
    rows[1].fused_score = float("nan")
    other = day_rows([1.0] * 21)
    for r in other:
        r.envelope_id = "o" + r.envelope_id
    assert lag_days(rows + other, _ids(rows), START_MS, 0.1) == 0


def test_lag_band_uses_cal_delta() -> None:
    rows = day_rows([0.0] * 21)
    for r in rows:
        r.fused_score = 0.95  # threshold 1.0: flagged only if cal_delta >= 0.05
    assert lag_days(rows, _ids(rows), START_MS, 0.1) == WINDOW_DAYS
    assert lag_days(rows, _ids(rows), START_MS, 0.01) == 0


def test_probe_agents_exist_in_sw1() -> None:
    d = Path("traces/sw1-seed0")
    if not d.is_dir():
        pytest.skip("traces/sw1-seed0 not present")
    raws, _, _ = load_dir(d)
    start = start_ms_of(raws)
    for p in PROBES:
        assert any(
            r.agent_id == p.agent and r.tool_id == p.tool and r.ts_unix_ms >= start for r in raws
        ), p
