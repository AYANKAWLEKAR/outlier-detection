# Latency before Phase 3 (Task 3.1): two runs of `tests/perf` on unchanged code

Diagnostic; the spec §6.11 criterion is the single-pass tests in tests/perf/test_latency.py.

Machine: macOS (Darwin 25.2.0), 14 cores. Nothing else heavy was started for these runs, but the
1-minute load average stayed between 2.2 and 5.4 throughout (it was already 3.07 before any work
in this task started), so every repeated-pass report is `not idle` (`IDLE_LOAD = 2.0`) and the
three synthetic `max_p99 < 200` assertions **skipped** in both runs. No number below is a gate
result.

Command, run twice back to back: `uv run pytest tests/perf -q -m slow -rP`
(both: `7 passed, 3 skipped`; 256 s and 254 s).

| | run 1 | run 2 |
|---|---|---|
| `uptime` before | 4:14, load 4.47 4.07 3.88 | 4:18, load 2.40 3.25 3.57 |
| `uptime` after | 4:18, load 2.40 3.25 3.57 | 4:23, load 3.75 3.37 3.52 |

## Single-pass tests (`tests/perf/test_latency.py`, unchanged; all passed)

| test | run 1 p50 / p99 (us) | run 2 p50 / p99 (us) |
|---|---|---|
| `Engine()` | 116.2 / 163.5 | 113.3 / 134.3 |
| hold + lifted switches | 129.6 / 154.7 | 128.1 / 150.4 |
| `engine-traj` (every switch) | 80.9 / 141.3 | 80.8 / 148.2 |

## Repeated passes on `fake60` tiled to 15,050 pairs (pre_response, `live_hints`)

5 passes, 5,000 warm, 10,050 timed; warm share 0.993 (asserted >= 0.9: passed). p99 in us,
pooled / median / min / max.

| profile | what | run 1 | run 2 |
|---|---|---|---|
| default | score | 107.1 / 107.0 / 106.2 / 108.8 | 108.8 / 107.9 / 106.1 / 117.1 |
| default | update | 123.8 / 122.4 / 120.6 / 134.9 | 128.1 / 124.0 / 121.1 / 141.8 |
| hold | score | 108.1 / 107.9 / 106.6 / 110.6 | 106.8 / 106.8 / 106.0 / 108.0 |
| hold | update | 131.0 / 123.2 / 121.7 / 160.1 | 135.5 / 135.6 / 122.1 / 169.2 |
| hold-stream | score | 125.1 / 123.0 / 121.4 / 138.8 | 129.0 / 124.6 / 121.8 / 159.5 |
| hold-stream | update | 127.3 / 126.7 / 126.1 / 129.2 | 130.9 / 128.6 / 126.5 / 139.2 |

GCs starting inside timed calls (sum of 5 passes), score: default 10 / 10, hold 11 / 11,
hold-stream 102 / 102.

Field counts (flat_args + derived) of the timed calls: 1: 2301, 2: 346, 3: 2644, 4: 3926, 5: 403,
6: 171, 7: 259.

## Repeated passes on the synthetic stream (skipped tests; numbers from the CLI)

The skipped tests' output is not shown by `-rP`, so the synthetic numbers come from one CLI run
per profile and call right after run 2 (`python -m agentfw.bench.latency --profile P --synthetic
--what W --json ...`; 5 passes, 5,000 warm, 10,000 timed, warm share 1.000; hints `SYNTH_HINTS`,
the refund tool declared destructive). `uptime` 4:23 load 5.37 before, 4:26 load 3.98 after.

| profile | what | p99 pooled / median / min / max (us) | per-pass p99 |
|---|---|---|---|
| default | score | 139.2 / 137.6 / 133.8 / 146.8 | 146.8, 135.2, 137.6, 133.8, 143.8 |
| default | update | 318.1 / 312.0 / 300.5 / 346.4 | |
| hold | score | 141.6 / 140.1 / 135.3 / 150.7 | 138.7, 135.3, 150.7, 143.0, 140.1 |
| hold | update | 319.3 / 316.1 / 304.4 / 352.1 | |
| hold-stream | score | 177.6 / 169.5 / 159.9 / **213.8** | 159.9, 162.3, 213.8, 169.5, 195.0 |
| hold-stream | update | 328.5 / 322.1 / 308.3 / 348.2 | |

The hold-stream worst pass (213.8 us) is over 200 us under load 3.1 to 4.2; on an idle machine
this is what `test_score_worst_pass_p99_under_budget_on_the_synthetic_stream[hold-stream]` would
assert. It is a lead for Task 3.3, not a result.

## Noise band (for Task 3.3)

Between the two runs on unchanged code: single-pass p99 moved by up to 29.2 us (`Engine()`,
163.5 -> 134.3); repeated-pass median p99 by up to 11.7 us (hold update) and at most 1.6 us for
any score median; repeated-pass max p99 by up to 20.7 us (hold-stream score, 138.8 -> 159.5).
Use the repeated-pass median p99 (score: +/- 2 us here) as the noise band, and treat single-pass
and max-p99 moves under about 30 us as noise at this load.
