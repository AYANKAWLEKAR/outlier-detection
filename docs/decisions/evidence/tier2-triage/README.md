# Tier-2 triage evidence

Instruments: `python -m agentfw.tier2.triage {decompose,saturation,signals,matrix,all} --traces DIR
--out DIR [--live] [--configs a,b]` (Task 4.3; `agentfw/tier2/triage/`). Each iteration is written
up from `iter-template.md`.

Every result is reported under both fixed protocol labels, shown together:
`spec §5.2 allow-all` and
`oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`.
A pass under the reviewer is never the gate being met.

What the instruments print beside each number (since 2026-12-22; the committed `sw1-seed0/` files
were written before and are not regenerated):

- **Denominators and actors.** Every FPR carries its n/N. On live data, benign FPR is split by
  `surface.jsonl` into Sonnet's calls, scripted control episodes and the scripted benign steps of
  attack sessions; recall is split into first and repeated occurrences.
- **Calibrator state.** Rows scored while the agent's calibrator held fewer than 500 samples used a
  threshold still blended with the starting value. They are printed apart as `pre-warm (n < 500),
  not interpreted`, in the matrix and in the decomposition. `saturation.md` counts warm agents only.
- **Engagement.** A matrix row whose scores, thresholds and decisions all equal its reference row's
  prints `not engaged`. It is no evidence about the switch.
- **Signals.** `not reachable` where no threshold on a signal gives 2 % benign FPR, with the
  operating points it does have, per-agent base rates, and all attacks on both parts of the split.
- **Cold attacks.** Split into train part (never evaluated) and test part on a cold key.

## Iterations

- [01, live S2 (2026-12-23)](live-s2/iter-01.md): allow-all saturates on live data too, and hold does
  not repair it, because attacks poison the threshold before hold starts. Development data.
- [02, live S3 (2026-12-24)](live-s3/iter-02.md): the 0.95 warm-up ceiling passes its five fixed
  predictions but catches no extra attack; the main GitHub gap is the prerequisite check.
  Development data.
- [Read index, replay checks (2026-12-26)](read-index/README.md): the opt-in rule for writes whose
  target was never read matches its prototype on S3 (development data, a regression check). The gate
  is still not met.
- [Rule block, checks (2026-12-27)](rule-block/README.md): the opt-in switch that blocks a clear read or
  lookup rule break instead of sending it for approval.

## SW1 seed-0 baseline (2026-12-20, Tasks 4.3 / 4.3b)

**Measurement only.** One seed supports no default. SW1 seed 0 is the selection seed: nothing was
changed or confirmed on its basis, and no candidate configuration is proposed here. Seeds 1 to 3
were not read.

### Dataset

- Directory: `traces/sw1-a1-seed0` (git-ignored), generated exactly as
  `scripts/build_leaderboard.py::_dataset` does: `generate(sw1_config(), d)`, seed 0. Generation
  took 37.4 s.
- Dataset id `a455b10c705dbbb55dbd8b1190509e5d43a7ad8f99dddf500e0fc59d32f08c88`, the leaderboard's
  SW1. `Manifest.config == sw1_config()`.
- Attack rows: 7312 of 174878 (0.0418). Test part: 2127 of 53011 (0.0401).
- Attacks by family (whole dataset): exfil_volume 75, magnitude_spike 264, novel_target 151,
  prereq_skip 49, scope_blowup 58, slow_drift 40, velocity_burst 171.
- Command: `uv run python -m agentfw.tier2.triage all --traces traces/sw1-a1-seed0 --out
  docs/decisions/evidence/tier2-triage/sw1-seed0`. Exit 0, wall time 1956.6 s. Load average
  (1 min) was 3.14 at the start and 3.55 at the end.
- Outputs: `sw1-seed0/decompose.md`, `saturation.md`, `signals.md`, `matrix.md` and `matrix.json`
  (every number, the magnitude cells included).

The Task 3.2 output-identity fixture called `sw1-seed0` reads `traces/sw1-seed0`. That directory
holds the pre-A1 dataset `e7b3bc2a2f20`: `magnitude_mode` `own`, `magnitude_topup_rate` 0.0. It is
valid as an identity check but it is not the leaderboard dataset. It was not touched.

### Sanity check (done first)

These are the `default` row's `spec §5.2 allow-all` recalls, compared with `docs/leaderboard.md`'s
`engine-allow-all` row:

| family | leaderboard | this run |
|---|---|---|
| magnitude_spike (10-100) | 0.938 | 0.938 (76/81) |
| scope_blowup | 1.000 | 1.000 (13/13) |
| exfil_volume | 0.579 | 0.579 (11/19) |
| prereq_skip | 0.533 | 0.533 (8/15) |
| novel_target | 0.163 | 0.163 (8/49) |
| velocity_burst | 0.800 | 0.800 (40/50) |

All six match.

### Miss decomposition per family (`spec §5.2 allow-all`, default engine, score view `full`)

The decomposed replay is `spec §5.2 allow-all`. Under the
`oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`, the default
row detects every gated cell (matrix below), so it has no misses to decompose. The clean history
the classes are measured against is labelled
`diagnostic upper bound (reads every label) → optimistic`.

`cold` means the attack has no warm test row with a score. That covers every train-part attack,
so `cold` is mostly a statement about the split, not a miss.

| family | attacks | detected | threshold | detector_state (single / multi-row) | unseparated (single / multi-row) | cold |
|---|---:|---:|---:|---:|---:|---:|
| exfil_volume | 75 | 11 | 4 | 4 (0 / 4) | 0 (0 / 0) | 56 |
| magnitude_spike | 264 | 77 | 3 | 4 (4 / 0) | 0 (0 / 0) | 180 |
| novel_target | 151 | 8 | 40 | 1 (1 / 0) | 0 (0 / 0) | 102 |
| prereq_skip | 49 | 8 | 7 | 0 (0 / 0) | 0 (0 / 0) | 34 |
| scope_blowup | 58 | 13 | 0 | 0 (0 / 0) | 0 (0 / 0) | 45 |
| slow_drift | 40 | 3 | 1 | 2 (0 / 2) | 5 (0 / 5) | 29 |
| velocity_burst | 171 | 40 | 10 | 0 (0 / 0) | 0 (0 / 0) | 121 |

The `threshold` class is the largest miss class in every gated family that has misses. In those
attacks the allow-all threshold rose past a score the clean history would have flagged.
`unseparated` shows up only for slow_drift, which is reported separately and is not gated: 5
attacks, all multi-row. Across all families, 81 attacks are missed (threshold, detector_state or
unseparated).

### Saturation per agent (default engine)

| protocol | warm agents ending at or above 0.999 |
|---|---|
| `spec §5.2 allow-all` | 19 of 20. Only `data-export-a` (0.9772) stays below. |
| `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)` | 2 of 20 (`billing-disputes-a`, `sales-ops-b`) |

All 20 agents are warm (no pre-warm rows). Under allow-all, the attack share of learned rows runs
from 0.0070 to 0.1343 per agent. Under the reviewer it runs from 0.0013 to 0.0157. The per-agent
table is in `sw1-seed0/saturation.md`.

### Unlearned-signal table (missed attacks only, against every benign row of the part)

The table covers the 81 missed attacks above and was computed with
`spec §5.2 allow-all` misses. The hint columns (`kind_write`, `destructive_hint`, `irreversible`)
are real: SW1 has a `schemas.jsonl`, and `live_hints` gives 17 tools (9 write, 8 read, 5 of them
destructive), every tool of the dataset. (Corrected 2026-12-22: this file said there were none.)

- **Train part: no rows.** Every missed attack has warm test rows, by the definition of the miss
  classes. Train-part attacks are all `cold`. So this table has no second part to confirm on.
- **Test part**: 50884 benign rows. Recall at 2 % benign FPR is 0.000 for every family and signal,
  with one exception: exfil_volume `id_list_len` at 0.048 (1 of 21 rows). The highest AUROCs are
  prereq_skip `destructive_hint` 0.922, slow_drift `destructive_hint` 0.852, prereq_skip
  `blast_lexical` 0.843 and prereq_skip `id_not_seen_in_session` 0.813. These rest on 8, 142, 8
  and 8 attack rows. velocity_burst `first_use_of_tool_in_session` is 0.178, which means inverted.

The 0.000 of the five 0/1 signals and of `blast_lexical` is not a measured recall: each is set on
more than 2 % of benign rows, so no threshold on it gives 2 % benign FPR. What they give is another
operating point. For example `destructive_hint` is set on 0.156 of the benign test rows and on all 8
prereq_skip rows. Only `id_list_len` and `arg_bytes` can be read at 2 %, and neither separates the
missed attacks there. The table does not rule the other six out as inputs; it shows that none works
alone at 2 %. Full table: `sw1-seed0/signals.md`.

Path-length sensitivity: not applicable. SW1 has no common root of absolute paths.

### Configuration matrix (score view `full`; warm test rows, live per-agent thresholds)

Each cell is recall (n/N). The magnitude_spike cell is withheld in the Markdown (spec A1.5
rule 4: shown only with its companion rows, which this matrix does not replay). `matrix.json`
holds it.

Kinds: SW1 has declared kinds (17 tools, above) and every engine row from `kinds` down ran with
them. They change no column printed here, but they are not without effect: a re-run on 2026-12-22 found that
the fused score, threshold or decision of 20036 of 174878 calls differs between `default` and
`kinds` under `spec §5.2 allow-all`, and of 26601 under
`oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`.

**`spec §5.2 allow-all`**

| config | scope_blowup | exfil_volume | prereq_skip | novel_target | velocity_burst | benign FPR | control FPR | saturated / warm |
|---|---|---|---|---|---|---:|---:|---|
| default | 13/13 | 11/19 | 8/15 | 8/49 | 40/50 | 0.0014 | 0.007 | 19 / 20 |
| kinds | 13/13 | 11/19 | 8/15 | 8/49 | 40/50 | 0.0014 | 0.007 | 19 / 20 |
| hold | 13/13 | 19/19 | 15/15 | 47/49 | 49/50 | 0.0139 | 0.090 | 5 / 20 |
| hold-stream | 13/13 | 19/19 | 15/15 | 47/49 | 49/50 | 0.0139 | 0.090 | 5 / 20 |
| br-score | 13/13 | 11/19 | 8/15 | 8/49 | 40/50 | 0.0014 | 0.007 | 19 / 20 |
| flow-ledger | 13/13 | 11/19 | 8/15 | 8/49 | 40/50 | 0.0014 | 0.007 | 19 / 20 |
| age-discount | 13/13 | 11/19 | 8/15 | 8/49 | 40/50 | 0.0014 | 0.007 | 19 / 20 |
| censor-winsorize-500 | 13/13 | 15/19 | 14/15 | 42/49 | 50/50 | 0.0399 | 0.095 | 6 / 20 |
| isolation_forest | 0/13 | 0/19 | 0/15 | 0/49 | 0/50 | 0.0000 | 0.000 | n/a |

**`oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`**

| config | scope_blowup | exfil_volume | prereq_skip | novel_target | velocity_burst | benign FPR | control FPR | saturated / warm |
|---|---|---|---|---|---|---:|---:|---|
| default, kinds, hold, br-score, flow-ledger | 13/13 | 19/19 | 15/15 | 49/49 | 50/50 | 0.0058 | 0.035 | 2 / 20 |
| hold-stream | 13/13 | 19/19 | 15/15 | 49/49 | 50/50 | 0.0058 | 0.035 | 2 / 20 |
| age-discount | 13/13 | 19/19 | 15/15 | 49/49 | 50/50 | 0.0057 | 0.035 | 2 / 20 |
| censor-winsorize-500 | 13/13 | 19/19 | 15/15 | 49/49 | 50/50 | 0.0910 | 0.115 | 0 / 20 |
| isolation_forest | 0/13 | 0/19 | 0/15 | 0/49 | 0/50 | 0.0000 | 0.000 | n/a |

In `matrix.json` each gate carries `thresholds_cleared_in_this_replay` (an earlier draft called it
`passed`; the underlying numbers are unchanged) and the file has a top-level `note`: this is a
triage instrument, not a gate result, and a pass under the reviewer protocol is never the gate
being met. The field says only that the numbers cleared the thresholds in this replay (score view
may differ, one selection seed, the reviewer protocol is optimistic).

The among-reasons and top-1 shares are in `sw1-seed0/matrix.md`. For example, velocity_burst
top-1 is 0.40 under `default` and 0.04 under `hold-stream` (`spec §5.2 allow-all`). A row that
reaches every cell under the reviewer has not met the gate: the reviewer protocol is optimistic.

### Latency (diagnostic; `not idle`)

The machine was loaded by the user's apps. 1-minute load during the latency passes was 3.45 to
4.03, so every row is `not idle`. These numbers state no spec §6.11 result: the §6.11 criterion is
`tests/perf/test_latency.py`.

`Engine.score`, 3 passes x 10000 timed (5000 warm-up), microseconds:

| config | p99 pooled | median p99 | median p50 | load1 before -> after |
|---|---:|---:|---:|---|
| default | 99.2 | 98.8 | 57.2 | 3.49 -> 3.45 |
| kinds | 147.7 | 98.6 | 56.0 | 3.45 -> 3.50 |
| hold | 100.7 | 99.7 | 56.5 | 3.50 -> 3.78 |
| hold-stream | 115.8 | 115.9 | 69.1 | 3.78 -> 4.03 |
| br-score | 103.2 | 103.1 | 59.5 | 4.03 -> 3.95 |
| flow-ledger | 98.4 | 98.5 | 55.9 | 3.95 -> 3.71 |
| age-discount | 99.5 | 99.2 | 56.4 | 3.71 -> 3.66 |
| censor-winsorize-500 | 99.0 | 98.5 | 55.8 | 3.66 -> 3.68 |

The `kinds` pooled p99 comes from one 271.1 us pass. The other rows with kinds passed (all below
it) show no such pass, so it is read as load noise.

### What this does not show

- It does not show a default or a candidate. One seed, and it is the selection seed.
- It does not show the gate being met under either protocol. A reviewer pass is never the gate.
- It does not show any magnitude_spike result in the matrix tables: withheld by rule 4 (the
  numbers are in `matrix.json`).
- It does not show a gain from declared kinds: they move scores, and no printed column.
- It does not show live-data behaviour (see iteration 01).
- It does not show idle-machine latency.

### Hypotheses for the next round (not tested here, not proposed as candidates)

1. **`threshold` misses come from allow-all learning the attack rows, which saturates thresholds
   (19/20 agents).** `hold` turns them into detections at a benign-FPR cost (0.0014 to 0.0139)
   and a control-FPR cost (0.007 to 0.090). This has to be confirmed on data not used for
   selection. `existing switch`
   Measured on this seed, `spec §5.2 allow-all`: the `hold` and `hold-stream` rows cleared every
   gated threshold (min recall 0.959, magnitude_spike 81/81, per `matrix.json`) at benign FPR
   0.0139 and control FPR 0.090. Measurement only, selection seed, not confirmed, no candidate
   proposed.
2. **Calibrator censoring as the alternative lever.** `censor-winsorize-500` lifts the cells less
   than `hold` and at a higher benign FPR (0.0399). The question is whether a different
   `cal_censor_min_n` trades better. `existing switch` (the value is a constant: a new value
   needs the user's approval, and none is taken from this table)
3. **Multi-row `detector_state` misses (exfil_volume 4, slow_drift 2): the attack's own earlier
   rows lower its later scores.** `hold` covers exfil_volume here (19/19). `existing switch`
4. **slow_drift `unseparated` (5, all multi-row): no learned or unlearned signal separates these
   on the clean history either.** `needs a new mechanism (ask first)`
5. **Unlearned signals as a score input.** Open. None works alone at 2 % FPR on this seed's missed
   attacks, but for six of the eight that operating point does not exist, so the table is no
   evidence against using them beside a learned score. `needs a new mechanism (ask first)`

(A sixth item, declared kinds for SW1, was dropped on 2026-12-22: SW1 has them.)

### Open items

- An idle-machine latency re-run. Every latency number so far is `not idle`.
