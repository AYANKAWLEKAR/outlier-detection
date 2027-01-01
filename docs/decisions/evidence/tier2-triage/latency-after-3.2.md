# `Engine.update` latency before and after Task 3.2 (type-window counters)

Diagnostic; the spec §6.11 criterion is the single-pass tests in tests/perf/test_latency.py.
Nothing here is asserted, and no number below is a gate result.

Task 3.2 replaced the per-call recount of a full type window in `_maybe_change`
(`agentfw/core/schema_infer.py`: four `sum(...)` passes and a set over the window's 100
observations, for every field of every learned call once its window is full) by counters kept
in `TypeRecord` and updated at the window's append. Outputs are byte-identical: the identity
fixtures (`tests/core/test_output_identity.py`, SW1 seed 0 / fake60 / `runs/mcp-holdstream-002`)
and `tests/golden` pass unchanged after the edit.

Tool: Task 3.1's `python -m agentfw.bench.latency --profile P --synthetic --what update --json OUT`
(the tests/perf synthetic stream, `SYNTH_HINTS`; 5 passes, 5,000 warm, 10,000 timed, warm share
1.000). "before" was run at the pre-edit code, after the fixtures were written and before
`schema_infer.py` was touched; "after" twice, after the edit. Machine: macOS (Darwin 25.2.0),
14 cores, shared with other work: the 1-minute load average ranged from 1.65 to 5.42 and the
machine was suspended for long stretches during the task, so the before/after difference is
within the run-to-run noise visible between the two "after" runs.

Times in microseconds; p50 and p95 are the median over the 5 passes.

| profile | run | p50 | p95 | p99 pooled | p99 median / min / max | load1 before -> after |
|---|---|---|---|---|---|---|
| default | before | 279.7 | 292.5 | 323.5 | 308.8 / 302.5 / 388.3 | 4.14 -> 3.84 (not idle) |
| default | after 1 | 168.8 | 245.6 | 354.3 | 255.2 / 142.0 / 511.3 | 1.96 -> 1.84 (idle) |
| default | after 2 | 250.9 | 290.2 | 378.6 | 315.5 / 252.1 / 474.7 | 1.71 -> 3.93 (idle) |
| hold-stream | before | 288.1 | 301.5 | 325.4 | 326.7 / 313.8 / 335.7 | 3.53 -> 5.42 (not idle) |
| hold-stream | after 1 | 211.5 | 300.6 | 313.7 | 309.9 / 261.2 / 346.8 | 1.84 -> 1.65 (idle) |
| hold-stream | after 2 | 247.6 | 314.6 | 659.9 | 396.6 / 176.0 / 1103.5 | 3.78 -> 3.51 (not idle) |

GCs inside timed calls: 0 (default) and 10 (hold-stream) in every run.

Reading: the medians moved down in both "after" runs for both profiles, but the spread between
the two "after" runs is as large as the before/after gap, and "before" ran under a higher load.
This is not evidence of a speed-up of a stated size; a re-run on an idle machine is needed for
that.
