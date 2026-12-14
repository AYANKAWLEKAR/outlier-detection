# 015: the `vital` loop check counts only a contiguous run (T-30)

Date: 2026-12-14. Status: decided by the user (option a of decision 010's three options).

## Decision

- `__loop__` counts only the unbroken run of identical calls (`call_fp`) that ends at the previous
  call: 0.7 for a run of one, 1.0 from a run of two. The retry exemption reads the same run.
- An identical or near-identical call (arg-token Jaccard >= `vital_jaccard`) further back in the
  window is a near-duplicate: 0.7, never a full score, so it raises no `LOOP` flag.
- The `vital` detector now runs with hold mode (`learn_flagged="hold"`). Its scores are never
  fused and never name the hold key (`hold.top_hit` reads the four fused detectors only).
- No default changes: `vital` stays opt-in.

## Why

Before, 3.85% / 3.63% of benign sessions had a full vital score against F2's 1% bar. Nearly all
were task `repeat` iterations that re-issue the same call with other calls in between (T-30 in
`009-trajectory-clarifications.md`).

## Measured

Trajectory bench (`trajectory.bench_config`), seeds 0 and 1. The rate is the same under spec §5.2
allow-all and under the oracle-reviewer approval loop (labels act as a perfect human reviewer →
optimistic). Halt numbers below are spec §5.2 allow-all, `sessions+vital`, θ_halt = 0.6.

| | Seed 0 before | Seed 0 after | Seed 1 before | Seed 1 after |
|---|---|---|---|---|
| Benign vital false-flag rate (bar 1%) | 3.85% | 0.005% | 3.63% | 0.007% |
| Runaway halt recall | 0.944 | 0.944 | 0.877 | 0.877 |
| False-halt rate | 0.30% | 0.29% | 0.30% | 0.29% |

The CI-size benign set goes from 12 of 200 flagged sessions to 0 of 200.

Evidence: `evidence/vital-loop-run/seeds-0-1.json`, produced by `evidence/vital-loop-run/measure.py`.

## Tests

- The two F2 strict expected-failure marks are removed; the 1% bar is now asserted
  (`tests/bench/test_session_metrics.py`, `tests/acceptance/test_trajectory_exit.py`).
- New unit tests for the run rule in `tests/core/test_vital.py`.
- `test_hold_runs_with_the_vital_detector` replaces the refusal test.

## Not done

- No independent review pass was run on this change (the user asked for a direct build).
- `vital` under hold is allowed but not yet measured on the hold bench.
- Decisions 009 and 010 and the README still describe T-30 as open; this record supersedes them.
