# `Engine.score` latency after Task 3.3 (score-path speed-ups by paired A/B)

Diagnostic; the spec §6.11 criterion is the single-pass tests in tests/perf/test_latency.py.
Nothing here is asserted except where a test name says so.

## Outcome: no candidate kept; the engine code is unchanged

| candidate | what | identity + goldens | paired A/B | result |
|---|---|---|---|---|
| (a) | `P2Quantiles.copy()` (direct copy of `_n`, `_q`, `_pos`, `_buf`, no validation) at velocity's pending-copy site | byte-identical (fake60, sw1-seed0, pilot-002; 4 goldens) | failed on both profiles | **reverted** |
| (b) | `P2Quantiles.quantiles(ps)`, one knot grid for magnitude's reads (q05, q25, q50, q75, q95 in tail mode; q25, q50, q75 in the IQR mode) | byte-identical (same cases) | failed on both profiles | **reverted** |
| (c) | bounded cache for `state._key` | not tried | - | `_key` is 3.35 % (hold-stream) and 3.47 % (default) of profiled `score` time, below the 5 % entry condition, and (a) and (b) were both dropped, so its share is unchanged |

After the reverts, `agentfw/`, `tests/` and `scripts/` are identical to the tree Task 3.3 started from
(`git diff --quiet <base tree> -- agentfw tests scripts` exits 0). The profile is in
`latency-profile-3.3.md`.

## Paired A/B (step 3)

Method: one process per (candidate, profile); 20 single passes alternating baseline, candidate,
baseline, ... (10 each) on the same 15,000 synthetic pairs (`synthetic_pairs`, `SYNTH_HINTS`;
5,000 warm, 10,000 timed `score` calls), fresh engine per pass, through
`agentfw.bench.latency.measure(passes=1)`. The baseline is the candidate's old code path
patched in for that pass: for (a), `P2Quantiles.copy` replaced by `from_dict(to_dict())`; for
(b), `MagnitudeDetector._score_value` replaced by the base tree's version verbatim (four
`quantile` calls). Outputs are identical either way, so only time differs.

Keep rule (brief, step 3): the candidate's p50 range lies below the baseline's with no overlap,
and its minimum-over-passes p99 is below the baseline's, both by more than the noise band. Noise
band: 2 us (Task 3.1, the repeated-pass score median-p99 band).

Times in microseconds.

| candidate | profile | load1 before -> after | baseline p50 range | candidate p50 range | baseline min p99 | candidate min p99 | median p50 B / C | median p99 B / C | p50 disjoint | min p99 lower | keep |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) copy | hold-stream | 2.61 -> 4.60 | 150.1 - 353.3 | 138.3 - 320.2 | 264.7 | 182.7 | 312.5 / 249.3 | 755.3 / 335.5 | no | yes | **no** |
| (a) copy | default | 7.75 -> 16.89 | 105.8 - 289.3 | 101.4 - 349.9 | 125.6 | 120.4 | 234.2 / 195.1 | 289.9 / 262.1 | no | yes | **no** |
| (b) quantiles | hold-stream | 4.92 -> 2.94 | 127.1 - 315.5 | 152.3 - 312.1 | 157.8 | 222.8 | 304.2 / 275.3 | 430.5 / 359.3 | no | no | **no** |
| (b) quantiles | default | 4.94 -> 1.90 | 122.5 - 278.4 | 109.0 - 277.1 | 198.8 | 161.4 | 246.1 / 208.2 | 331.8 / 286.8 | no | yes | **no** |

Per-pass p50 moved by up to 250 us between neighbouring passes of the same arm (default (a)
candidate: 101.4 to 349.9). That is machine load (1-minute load 1.9 to 16.9 during these runs),
far above any effect either candidate could have, so neither could pass the no-overlap rule.

The two candidates' isolated cost, for the record only (not a keep criterion; `timeit`, best of 5
x 200,000 calls, warm estimators): `from_dict(to_dict())` 2.37 us against `copy()` 0.28 us, at
about 0.5 copies per `score` call, so about 1 us per call; magnitude's old four `quantile` reads
1.71 us against `quantiles` of five 1.40 us, about 0.3 us per scored value (5.9 values per call on
this stream), so about 1.8 us per call. Both are at or below the 2 us noise band, which is why a
paired A/B on this machine cannot separate them.

## Step 4: gate and `uv run pytest tests/perf -m slow -rP` (final code = base code)

`bash scripts/gate.sh`: ruff check clean, 324 files formatted, mypy: no issues in 317 source
files, `3050 passed, 22 skipped, 145 deselected, 12 xfailed`.

`uv run pytest tests/perf -m slow -rP`: `2 failed, 5 passed, 3 skipped in 349.65s`;
`uptime` 14:39 load 2.99 4.33 4.69 before, 15:08 load 11.27 6.80 5.63 after. The 3 skips are the
synthetic repeated-pass tests (`not idle`, so not asserted; their output is not shown by `-rP`).

### §6.11 status: the existing single-pass tests (tests/perf/test_latency.py, unchanged)

| test | before (3.1) run 1 / run 2 p50 / p99 | this task, perf run | this task, re-run of test_latency.py only (load 9.25 -> 6.10) |
|---|---|---|---|
| `Engine()` | 116.2 / 163.5, 113.3 / 134.3 (pass) | 127.7 / 194.9 (**pass**) | 116.2 / 148.8 (**pass**) |
| hold + lifted switches | 129.6 / 154.7, 128.1 / 150.4 (pass) | 311.3 / 1127.1 (**FAIL**) | 300.2 / 524.0 (**FAIL**) |
| `engine-traj` (every switch) | 80.9 / 141.3, 80.8 / 148.2 (pass) | 181.2 / 413.0 (**FAIL**) | 142.6 / 253.5 (**FAIL**) |

The engine code that produced these failures is byte-identical to the code that passed in
Task 3.1 (load 2.2 to 5.4 then, 3 to 12 now), and the p50s are two to three times Task 3.1's.
I read the failures as load, not a regression. That reading is not a pass: §6.11 status at the end
of Task 3.3 is **2 of 3 single-pass tests failing on this machine at this load**, to be re-run on
an idle machine. The tests and `P99_BUDGET_US = 200.0` are unchanged.

### Repeated passes on `fake60` tiled to 15,050 pairs (pre_response, `live_hints`), this task

5 passes, 5,000 warm, 10,050 timed; warm share 0.993. p99 pooled / median / min / max, with
Task 3.1's run 1 / run 2 for comparison.

| profile | what | before run 1 | before run 2 | after (3.3) | load1 (after run) |
|---|---|---|---|---|---|
| default | score | 107.1 / 107.0 / 106.2 / 108.8 | 108.8 / 107.9 / 106.1 / 117.1 | 230.9 / 183.5 / 165.1 / 240.5 | 8.06 -> 6.57 |
| default | update | 123.8 / 122.4 / 120.6 / 134.9 | 128.1 / 124.0 / 121.1 / 141.8 | 131.8 / 119.3 / 69.0 / 150.4 | 6.57 -> 5.71 |
| hold | score | 108.1 / 107.9 / 106.6 / 110.6 | 106.8 / 106.8 / 106.0 / 108.0 | 236.3 / 238.8 / 117.9 / 251.6 | 5.71 -> 5.13 |
| hold | update | 131.0 / 123.2 / 121.7 / 160.1 | 135.5 / 135.6 / 122.1 / 169.2 | 207.3 / 180.5 / 166.2 / 307.4 | 5.13 -> 4.30 |
| hold-stream | score | 125.1 / 123.0 / 121.4 / 138.8 | 129.0 / 124.6 / 121.8 / 159.5 | 244.9 / 261.9 / 194.4 / 264.5 | 4.30 -> 3.97 |
| hold-stream | update | 127.3 / 126.7 / 126.1 / 129.2 | 130.9 / 128.6 / 126.5 / 139.2 | 443.0 / 387.5 / 108.1 / 817.0 | 3.97 -> 12.08 |

GCs starting inside timed score calls (5 passes): default 10, hold 11, hold-stream 102, as in
Task 3.1. Every report is `not idle`. Same code as Task 3.1, so the moves are load.

Machine: macOS (Darwin 25.2.0), 14 cores, shared with other work for the whole task.

## proxy overhead (Python, shadow)

Task 3.4, `tests/perf/test_proxy_overhead.py` (`slow`). Diagnostic. The spec's 2 ms bound belongs
to the Tier-4 Go proxy; it is not a criterion for this Python proxy and nothing here is compared
with it.

Method: `FirewallProxy` over an in-memory downstream whose one read tool returns a fixed 2,048-byte
JSON text; the sink only counts rows (no disk write is timed). Per pass, a fresh proxy makes 2,000
`call_tool` calls with `shadow=None`, then a fresh proxy makes 2,000 with
`ObservedEngine(build_engine("hold-stream"))` (no tool hints, cold engine, 40 distinct ids). Each
call is timed with `perf_counter_ns`; 5 passes. The test asserts only that it completes (every call
forwarded and recorded, one verdict per shadowed call, no engine errors) and that the median shadow
p50 is at least the median bare p50. Times in microseconds.

| pass | bare p50 / p99 | shadow p50 / p99 | with - without p50 / p99 |
|---|---|---|---|
| 0 | 204.5 / 248.4 | 324.0 / 463.9 | 119.5 / 215.5 |
| 1 | 238.1 / 287.3 | 400.6 / 479.6 | 162.6 / 192.3 |
| 2 | 308.0 / 360.5 | 546.6 / 678.6 | 238.7 / 318.2 |
| 3 | 434.6 / 488.4 | 688.2 / 802.6 | 253.6 / 314.2 |
| 4 | 445.1 / 540.7 | 654.6 / 749.7 | 209.5 / 209.0 |

Median over passes of (with - without): p50 209.5 us, p99 215.5 us (load1 3.50, not idle). The
bare arm's own p50 drifts from 204 to 445 us across passes, so the machine was loaded and the
absolute numbers are inflated; the with-minus-without difference is the figure of interest, and its
spread (120 to 254 us at p50) is the noise.
