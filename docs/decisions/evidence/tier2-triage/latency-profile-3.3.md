# `Engine.score` profile and tail attribution (Task 3.3, step 1)

Diagnostic; the spec §6.11 criterion is the single-pass tests in tests/perf/test_latency.py.
Nothing here is asserted, and no number below is a gate result.

Input: the tests/perf synthetic stream (`agentfw.bench.latency.synthetic_pairs`, seed 0,
`SYNTH_HINTS`): 5,000 warm pairs (score, then update), then 10,000 timed `score` calls, each
followed by its untimed `update`. Profiles: `default` (`Engine()`) and `hold-stream`
(`build_engine("hold-stream", hints)`). Code: the base tree of Task 3.3 (before any candidate).
Machine: macOS (Darwin 25.2.0), 14 cores, shared with other work; 1-minute load 2.37 at the start
and 4.97 at the end of this run, so absolute times are not idle-machine numbers.

## cProfile over the 10,000 timed `score` calls (top 15 by cumulative time)

The profiler was enabled only around each timed `score` call. cProfile inflates small-function
cost; shares, not absolute times, are the point.

### default (15,529,932 function calls, 6.250 s under the profiler)

| ncalls | tottime | cumtime | function |
|---|---|---|---|
| 10000 | 0.031 | 6.427 | engine.py:505(score) |
| 10000 | 0.050 | 6.362 | engine.py:632(_evaluate) |
| 10000 | 0.047 | 5.173 | engine.py:758(_fuse) |
| 10000 | 0.170 | 2.088 | magnitude.py:308(score) |
| 59000 | 0.138 | 1.482 | magnitude.py:285(_score_values) |
| 10000 | 0.276 | 1.320 | novelty.py:238(score) |
| 10000 | 0.100 | 1.236 | velocity.py:316(score) |
| 59000 | 0.295 | 1.234 | magnitude.py:245(_score_value) |
| 10000 | 0.089 | 0.697 | engine.py:751(_view) |
| 306000 | 0.295 | 0.605 | p2.py:112(quantile) |
| 200000 | 0.109 | 0.597 | schema_infer.py:379(__call__) |
| 20000 | 0.111 | 0.592 | velocity.py:286(_signal) |
| 140000 | 0.259 | 0.573 | novelty.py:193(_score_path) |
| 170000 | 0.082 | 0.454 | schema_infer.py:258(type_of) |
| 399000 | 0.217 | 0.416 | state.py:141(_key) |

### hold-stream (17,733,934 function calls, 6.063 s under the profiler)

| ncalls | tottime | cumtime | function |
|---|---|---|---|
| 10000 | 0.028 | 6.239 | engine.py:505(score) |
| 10000 | 0.070 | 6.157 | engine.py:632(_evaluate) |
| 10000 | 0.055 | 4.678 | engine.py:758(_fuse) |
| 10000 | 0.142 | 1.729 | magnitude.py:308(score) |
| 59000 | 0.115 | 1.238 | magnitude.py:285(_score_values) |
| 10000 | 0.231 | 1.103 | novelty.py:238(score) |
| 10000 | 0.091 | 1.094 | velocity.py:316(score) |
| 59000 | 0.249 | 1.031 | magnitude.py:245(_score_value) |
| 10000 | 0.072 | 0.585 | engine.py:751(_view) |
| 20000 | 0.098 | 0.534 | velocity.py:286(_signal) |
| 200000 | 0.092 | 0.503 | schema_infer.py:379(__call__) |
| 306000 | 0.246 | 0.503 | p2.py:112(quantile) |
| 10000 | 0.035 | 0.478 | engine.py:713(_trajectory) |
| 140000 | 0.215 | 0.476 | novelty.py:193(_score_path) |
| 443000 | 0.203 | 0.389 | state.py:141(_key) |

### The candidates' sites (share of profiled `score` time)

| | default | hold-stream |
|---|---|---|
| `P2Quantiles.quantile` (306,000 calls: magnitude's 4 reads for each of 59,000 values, velocity's 3 for each of 20,000 signals, and 10,000 others) | 9.68 % cum | 8.29 % cum |
| `P2Quantiles._grid` (365,000 calls: one per `quantile` and per `percentile_of`) | 3.00 % | 2.56 % |
| `P2Quantiles.from_dict` (the velocity pending copy; 9,332 / 10,614 calls) | 2.81 % cum | 2.85 % cum |
| `state._key` (own time; 399,000 / 443,000 calls) | **3.47 %** | **3.35 %** |

`state._key` is below 5 % of `score` time on both profiles before any candidate, so candidate (c)
(a bounded `_key` cache) is not tried unless (a) and (b) are kept and push it above 5 %
(re-checked in `latency-after-3.3.md`).

## Tail attribution: the calls at or above each pass's p99

Five passes per profile without the profiler, fresh engine per pass. For every timed call:
whether the escalation stage ran (`result.trajectory.escalated`), whether velocity made a
pending copy (a `P2Quantiles.from_dict` call inside `score`, counted by a wrapper that adds its
own small cost to those calls), and whether a GC started inside the call (`gc.callbacks`).

| profile | pass | p50 | p99 | tail n | escalated | pending copy (all calls) | GC started (all calls) | tail mean | non-tail mean with / without copy |
|---|---|---|---|---|---|---|---|---|---|
| default | 0 | 116.4 | 148.2 | 100 | 0 | 85 (0.467) | 11 (11) | 248.0 | 124.4 / 111.0 |
| default | 1 | 351.4 | 1325.5 | 100 | 0 | 47 (0.467) | 6 (10) | 10995.6 | 390.5 / 352.7 |
| default | 2 | 287.8 | 584.6 | 100 | 0 | 60 (0.467) | 11 (11) | 2043.7 | 342.5 / 307.8 |
| default | 3 | 291.3 | 550.0 | 100 | 0 | 73 (0.467) | 11 (11) | 795.3 | 342.8 / 309.8 |
| default | 4 | 253.2 | 604.6 | 100 | 0 | 59 (0.467) | 11 (11) | 2394.8 | 271.8 / 243.9 |
| hold-stream | 0 | 290.2 | 379.1 | 100 | 18 | 79 (0.531) | 26 (26) | 553.7 | 289.8 / 263.5 |
| hold-stream | 1 | 270.6 | 362.0 | 101 | 53 | 95 (0.531) | 26 (26) | 498.8 | 282.1 / 257.0 |
| hold-stream | 2 | 304.0 | 371.9 | 102 | 27 | 83 (0.531) | 26 (26) | 559.8 | 311.1 / 283.1 |
| hold-stream | 3 | 313.9 | 577.7 | 100 | 12 | 67 (0.531) | 23 (26) | 1168.5 | 319.4 / 291.6 |
| hold-stream | 4 | 165.0 | 334.9 | 100 | 7 | 68 (0.531) | 29 (29) | 1628.3 | 178.4 / 162.3 |

Times in microseconds.

Reading:

- Every GC that started inside a timed call landed in the tail (default 10 or 11 per pass,
  hold-stream 23 to 29). GC alone explains about 10 % of default's tail calls and 25 % of
  hold-stream's.
- The velocity pending copy is over-represented in the tail (default: 47 to 85 of 100 tail calls
  against 46.7 % of all calls; hold-stream: 67 to 95 against 53.1 %). Outside the tail, calls with
  a copy are 13 to 39 us slower on average than calls without one, but that gap includes the work
  that comes with a copy (pending samples folded into the history) and the counting wrapper, not
  only the copy itself.
- Escalation never runs under `default` and runs on 7 to 53 of hold-stream's tail calls.
- Pass-to-pass swings (default p50 from 116 to 351 us inside one run) are machine load, not
  code: the same code, the same pairs, a fresh engine each pass.

Script: a scratch `cProfile` / attribution script run with `uv run python` from the repository
root (not committed; its method is described above).
