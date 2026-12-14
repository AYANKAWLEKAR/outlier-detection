# Evidence: hold mode with the three lifted trajectory switches (seed 0 only)

Record for [decision 014](../../014-hold-with-trajectory.md). Run on 2026-12-13 on the code of the commit that carries this file (only a docstring and
documentation were edited after the runs).

This directory holds no gate result. The gate preview inside `results.json` (cells, `min_recall`,
`benign_fpr`, `control_fpr`) is the selection-style input that `docs/decisions/evidence/a2-gate/`
uses, computed on the selection seed. One seed supports no default and no claim about another
seed.

## Files

- `measure.py`: the script. `run <id>` performs one replay and writes `<id>.json`; `summary`
  compares the runs and writes `results.json`. It refuses any SW1 directory whose dataset id is
  not `a455b10c705d`, any bench directory whose seed-0 traces sha is not `1d4c1873497b`, and any
  directory named for another seed. `tests/bench/test_hold_x_trajectory_evidence.py` runs it on a
  tiny generated dataset.
- `results.json`: every run's hashes, counters, rates and the comparisons. No per-row data.
- `summary.txt`: the table `summary` printed.

## What was run

Fifteen replays, each of one dataset, one engine configuration and one protocol.

- `HOLD` is `learn_flagged="hold"` with the frozen constants (the config defaults).
- `SET` is `br_mode="score"`, `escalate=True`, `sessions=True`.
- SW1 seed 0: dataset `a455b10c705d` (as-written traces sha `c497aa4fbbef`), 174,878 calls, from a
  copy that carries `schemas.jsonl`.
- Trajectory bench seed 0: as-written traces sha `1d4c1873497b`, 177,460 calls. Read for the four
  `b-*` runs only. Bench seed 1 was not opened.

| id | configuration | protocol | hints |
|---|---|---|---|
| `m0-hold-nohints` | HOLD | spec §5.2 allow-all | none (as the recorded A2 evidence was taken) |
| `m0-hold` | HOLD | spec §5.2 allow-all | the dataset's schemas |
| `m1-hold-set` | HOLD + SET | spec §5.2 allow-all | the dataset's schemas |
| `m3-set` | SET | spec §5.2 allow-all | the dataset's schemas |
| `a1-default` | default engine | spec §5.2 allow-all | the dataset's schemas |
| `m2-set-review`, `m2-hold-set-review` | SET, HOLD + SET | oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) | the dataset's schemas |
| `k0-hold-kinds`, `k1-hold-set-kinds` | HOLD, HOLD + SET | spec §5.2 allow-all | schemas plus the synth catalog's declared tool kinds |
| `m4-lag-hold`, `m4-lag-hold-set` | HOLD, HOLD + SET | spec §5.2 allow-all, adaptation-lag probe | none, the dataset's schemas |
| `b-set-allow`, `b-hold-set-allow` | SET, HOLD + SET | spec §5.2 allow-all | the bench's schemas |
| `b-set-review`, `b-hold-set-review` | SET, HOLD + SET | oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) | the bench's schemas |

## Results

The expectations were written before the runs (research report, section 8.2; the stop rule there:
if M0 does not reproduce or M1 shows any difference, the lift does not go ahead).

| check | expectation | result |
|---|---|---|
| M0 | hold alone reproduces the recorded evidence file `a2-gate/post-fix-check/hold-theta-w500-s3-d3-m10-nid.json` | equal: score hash `3ba2896365fc`, every hold counter, every gate-preview cell and both false-positive rates |
| M0, hints | loading the schema hints changes nothing for hold alone | equal: scores, thresholds, decisions, hold counters, store records |
| M1 | hold + SET equals hold alone: scores, thresholds, decisions, hold counters, every store record that is not a session record | equal on all of them. Not vacuous: 16,041 held calls, a flag density on all 174,878 rows, 9,992 escalated rows, 696 session records left in the store |
| M2 | under the oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic), HOLD + SET has the same scores, thresholds and decisions as SET, and nothing is held | equal on those three; `held` is 0; the stores differ by hold mode's own records |
| M4 | hold alone reproduces the recorded adaptation lags; HOLD + SET equals hold alone | both equal: novelty 3 days, magnitude 0 days, velocity 21 days |
| K | with declared tool kinds, HOLD + SET equals hold alone | equal, in the same sense as M1 |

So the stop rule did not trigger.

### Report-only numbers

**Declared tool kinds change hold alone** (`k0-hold-kinds` against `m0-hold`, both spec §5.2
allow-all, seed 0). The score hash, the thresholds, the decisions and the store differ; the hold
counters do not. In the gate preview every cell is the same, and the benign false-positive rate
moves from 1.407% to 1.391%. The kind is a scoring input, so this was expected; it means every
number measured without declared kinds would have to be measured again with them.

**Learned tool kind against the catalog** (the kind the sequence detector ends the replay with,
for each (agent, tool) pair, 113 pairs):

| run | agree | declared read, learned write | declared write, learned read |
|---|---|---|---|
| `a1-default` (default engine) | 71 | 26 | 16 |
| `m0-hold` | 72 | 26 | 15 |
| `m1-hold-set` | 72 | 26 | 15 |

The reads learned as writes are `salesforce.get_record`, `stripe.retrieve_charge`,
`stripe.retrieve_customer` and `zendesk.get_ticket`; the writes learned as reads are
`slack.post_message` and `stripe.create_payout`. The disagreement is almost the same with hold
mode off, so on this seed it comes from how the kind is learned, not from held calls: the counts differ by one pair between hold mode on and off (`slack.post_message`: 15 agents with hold off, 14 with it on).

**Sessions in shadow, SW1 seed 0, spec §5.2 allow-all** (sessions that reach the engine's warn
and halt thresholds; SW1 has no runaway sessions):

| run | benign: warn | benign: halt | benign halt rate | attacked: warn | attacked: halt | attacked halt rate |
|---|---|---|---|---|---|---|
| `m3-set` (SET alone) | 374 of 40,828 | 116 | 0.28% | 236 of 1,461 | 173 | 11.84% |
| `m1-hold-set` (HOLD + SET) | 554 of 40,828 | 149 | 0.36% | 255 of 1,461 | 176 | 12.05% |

With hold mode on, more benign sessions warn and halt in shadow. A held pattern is not learned,
so it keeps being flagged, and those flags fill the session window.

**Trajectory bench seed 0** (item 20 of decision 014; benign false-halt rate, and halt recall
for runaway and attacked sessions, at the engine's `theta_halt`):

| run | protocol | benign halt rate | runaway halted | attacked halted |
|---|---|---|---|---|
| `b-set-allow` | spec §5.2 allow-all | 0.29% (118 of 40,840) | 190 of 232 | 87 of 1,217 |
| `b-hold-set-allow` | spec §5.2 allow-all | 0.34% (139 of 40,840) | 197 of 232 | 90 of 1,217 |
| `b-set-review` | oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) | 0.28% (116 of 40,840) | 194 of 232 | 88 of 1,217 |
| `b-hold-set-review` | oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) | 0.28% (116 of 40,840) | 194 of 232 | 88 of 1,217 |

Under the oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) the
two runs have identical scores and decisions. The bench is the dataset on which decision 010 measured the session thresholds when it kept the defaults 0.33 and 0.6, without hold mode; the `vital` detector is off in these runs. So these are not held-out numbers. The 1% limit on benign false halts belongs to a selection rule that decision 010 applied on the calibration partition and whose choice it did not adopt; no acceptance test applies it to these runs.

**Halted session records** (T-51, with the 24-hour limit): at the end of `m1-hold-set` the store
holds 696 session records, 19 of them halted, and 306 halted records were evicted during the
replay.

## What was not run

- The three single-agent poisoning scenarios with SET on (research report, section 8.2, "short
  runs"). The CI-dataset and toy-stream tests cover the equality; the scenarios were not replayed.
- A latency measurement on SW1. The latency test in `tests/perf/test_latency.py` covers hold mode
  with SET on a synthetic stream under the unchanged budget.
- Any other seed, any refused switch, and the `vital` detector.

## How to run it again

From the repository root, with `<SW1>` the SW1 seed-0 directory, `<BENCH>` the directory that
holds the bench's `seed-0`, and `<OUT>` an output directory:

```bash
uv run python docs/decisions/evidence/hold-x-trajectory/measure.py names
```

```bash
uv run python docs/decisions/evidence/hold-x-trajectory/measure.py run m1-hold-set --traces <SW1> --out <OUT>
```

```bash
uv run python docs/decisions/evidence/hold-x-trajectory/measure.py run b-hold-set-allow --bench-traces <BENCH> --out <OUT>
```

```bash
uv run python docs/decisions/evidence/hold-x-trajectory/measure.py summary --out <OUT> --evidence docs/decisions/evidence/a2-gate/post-fix-check/hold-theta-w500-s3-d3-m10-nid.json
```

Each replay took 38 to 55 seconds on the machine used when it ran without interruption. The
`wall_s` values in `results.json` are from a run during which the machine slept, so they are
longer and mean nothing.
