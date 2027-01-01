# Review benchmark details

[Back to the README](../README.md#tier-1-status). These are the full A1 tables and report moved from the README. The optimistic oracle-reviewer pass and the spec §5.2 allow-all failure must be read together.

## Tier-1 gate under both protocols, SW1 seed 0

Cells: recall (n/N); among-the-reasons share; top-1 share (original spec §9 criterion, reported and
not gated). Each row is the result under one protocol; the two rows of an engine are read
together, and neither alone is the Tier-1 gate result. The `magnitude_spike` cell is shown with
its two companions (spec A1.5 rule 4): the engine before Amendment A1
(`EngineConfig().replace(**PRE_A1_SWITCHES)`) on the same data, and both engines on the sensitivity
dataset (`magnitude_far_mult = 1.0`). The sensitivity rows are not gate results. On seed 1 the
pre-A1 engine also passes the amended criterion under the oracle-reviewer approval loop (labels act
as a perfect human reviewer → optimistic) and fails it under spec §5.2 allow-all (decision 008).

The composition of the SW1 seed-0 `magnitude_spike` cell (spec A1.4; `matrix.json` `census`, the
same line as under the leaderboard's gate tables): Census of the magnitude_spike gate cell (spec A1.4): n 81 (warm test rows, bucket 10-100) by persona: support-refunds-c 22, lead-router-a 17, support-refunds-a 11, sales-ops-a 8, support-refunds-b 8, billing-disputes-a 4, sales-ops-b 4, crm-hygiene-a 3, exec-assistant-a 2, payouts-ops-a 1, renewals-a 1; over all 264 spikes of the dataset, median strength 48.3 and share with strength >= 10 0.970.

| dataset | engine | Protocol | magnitude_spike 10-100 | scope_blowup | exfil_volume | prereq_skip | novel_target | velocity_burst | benign FPR | control FPR | amended criterion |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SW1 seed 0 (`a455b10c705d`) | amended (A1) | oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) | 1.000 (81/81); 1.00; 1.00 | 1.000 (13/13); 1.00; 0.85 | 1.000 (19/19); 1.00; 0.84 | 1.000 (15/15); 1.00; 1.00 | 1.000 (49/49); 1.00; 1.00 | 1.000 (50/50); 1.00; 0.40 | 0.0058 | 0.035 | PASS |
| SW1 seed 0 (`a455b10c705d`) | amended (A1) | spec §5.2 allow-all | 0.938 (76/81); 1.00; 1.00 | 1.000 (13/13); 1.00; 0.85 | 0.579 (11/19); 1.00; 1.00 | 0.533 (8/15); 1.00; 1.00 | 0.163 (8/49); 1.00; 1.00 | 0.800 (40/50); 1.00; 0.40 | 0.0014 | 0.007 | FAIL: recall:exfil_volume, recall:prereq_skip, recall:novel_target, recall:velocity_burst |
| SW1 seed 0 (`a455b10c705d`) | pre-A1 | oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) | 0.975 (79/81); 1.00; 0.99 | 1.000 (13/13); 1.00; 0.85 | 1.000 (19/19); 0.89; 0.58 | 1.000 (15/15); 1.00; 1.00 | 1.000 (49/49); 1.00; 1.00 | 0.880 (44/50); 1.00; 0.30 | 0.0092 | 0.134 | FAIL: among:exfil_volume, recall:velocity_burst |
| SW1 seed 0 (`a455b10c705d`) | pre-A1 | spec §5.2 allow-all | 0.753 (61/81); 1.00; 1.00 | 1.000 (13/13); 1.00; 0.85 | 0.474 (9/19); 1.00; 1.00 | 0.667 (10/15); 1.00; 1.00 | 0.469 (23/49); 1.00; 1.00 | 0.680 (34/50); 1.00; 0.29 | 0.0025 | 0.060 | FAIL: recall:magnitude_spike, recall:exfil_volume, recall:prereq_skip, recall:novel_target, recall:velocity_burst |
| sensitivity seed 0 (`3fc612ce1fdb`) | amended (A1) | oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) | 0.797 (51/64); 1.00; 1.00 | 1.000 (13/13); 1.00; 0.85 | 1.000 (19/19); 1.00; 0.84 | 1.000 (15/15); 1.00; 1.00 | 1.000 (49/49); 1.00; 1.00 | 1.000 (50/50); 1.00; 0.40 | 0.0060 | 0.035 | companion row (spec A1.5 rule 4), not a gate result |
| sensitivity seed 0 (`3fc612ce1fdb`) | amended (A1) | spec §5.2 allow-all | 0.656 (42/64); 1.00; 1.00 | 1.000 (13/13); 1.00; 0.85 | 0.632 (12/19); 1.00; 1.00 | 0.533 (8/15); 1.00; 1.00 | 0.163 (8/49); 1.00; 1.00 | 0.800 (40/50); 1.00; 0.38 | 0.0014 | 0.012 | companion row (spec A1.5 rule 4), not a gate result |
| sensitivity seed 0 (`3fc612ce1fdb`) | pre-A1 | oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) | 0.688 (44/64); 1.00; 0.96 | 1.000 (13/13); 1.00; 0.85 | 1.000 (19/19); 0.84; 0.58 | 1.000 (15/15); 1.00; 1.00 | 1.000 (49/49); 1.00; 1.00 | 0.880 (44/50); 1.00; 0.30 | 0.0090 | 0.134 | companion row (spec A1.5 rule 4), not a gate result |
| sensitivity seed 0 (`3fc612ce1fdb`) | pre-A1 | spec §5.2 allow-all | 0.578 (37/64); 1.00; 1.00 | 1.000 (13/13); 1.00; 0.85 | 0.474 (9/19); 1.00; 1.00 | 0.667 (10/15); 1.00; 1.00 | 0.469 (23/49); 1.00; 1.00 | 0.680 (34/50); 1.00; 0.26 | 0.0024 | 0.062 | companion row (spec A1.5 rule 4), not a gate result |

## Benchmark report

The block below is the leaderboard's `engine` run (split `time`), one protocol only: the
oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic). Its spec §5.2
allow-all counterpart is the second row of the table above. Its "Per-family recall" table is
measured at the per-agent FPR@95 operating point (benign FPR about 0.49), so its recall is not the
gate; the gate cells are in its "Tier-1 gate preview" section, at the live thresholds. Its latency
line was measured during the loaded leaderboard build and is not a latency result. On a laptop at
rest `Engine.score` takes 126 µs at the 99th percentile with the default engine
([timing](decisions/evidence/tier2-triage/opt-in-profiles/timing.txt)).

<!-- report:start -->
### Benchmark report

Detector `engine`, split `time`, seed 0, git `d2de57fce3`, dataset `a455b10c705d`.

Protocol: oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic).

#### Headline

| Metric | All rows | Warm only (headline) |
|---|---|---|
| AUPRC | 0.779 | 0.779 |
| AUPRC 95% CI | [0.727, 0.820] | [0.727, 0.820] |
| FPR@95% recall (global) | 0.546 | 0.546 |
| FPR@95% recall (per-agent) | 0.484 | 0.490 |
| per-agent recall achieved | 0.950 | 0.950 |
| FPR@95 per-agent 95% CI | [0.407, 0.562] | [0.405, 0.557] |
| test rows | 53011 | 53011 |
| test attack rows | 2127 | 2127 |

Per-agent FPR is only meaningful at its achieved recall (shown above).

#### Per-family recall

Thresholds: `per_agent`. Cells are recall (detected/total).

| Family | Bucket | Envelope recall | Attack recall |
|---|---|---|---|
| exfil_volume | 10-30 | 1.000 (11/11) | 1.000 (4/4) |
| exfil_volume | 30-100 | 0.882 (30/34) | 1.000 (15/15) |
| exfil_volume | all | 0.911 (41/45) | 1.000 (19/19) |
| magnitude_spike | 3-10 | 1.000 (3/3) | 1.000 (3/3) |
| magnitude_spike | 10-100 | 1.000 (81/81) | 1.000 (81/81) |
| magnitude_spike | all | 1.000 (84/84) | 1.000 (84/84) |
| novel_target | all | 1.000 (49/49) | 1.000 (49/49) |
| prereq_skip | all | 1.000 (19/19) | 1.000 (15/15) |
| scope_blowup | 100-1000 | 1.000 (5/5) | 1.000 (5/5) |
| scope_blowup | 1000-10000 | 1.000 (8/8) | 1.000 (8/8) |
| scope_blowup | all | 1.000 (13/13) | 1.000 (13/13) |
| slow_drift | 0.03-0.06 | 0.417 (10/24) | 1.000 (2/2) |
| slow_drift | 0.06-0.1 | 0.686 (133/194) | 1.000 (9/9) |
| slow_drift | all | 0.656 (143/218) | 1.000 (11/11) |
| velocity_burst | 10-30 | 0.988 (338/342) | 1.000 (18/18) |
| velocity_burst | 30-60 | 0.983 (1334/1357) | 1.000 (32/32) |
| velocity_burst | all | 0.984 (1672/1699) | 1.000 (50/50) |

Control (benign-unusual) FPR: 0.587 all, 0.592 warm.

#### Tier-1 gate preview

Protocol: oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic).

Warm test rows, live per-agent thresholds, attack level (slow_drift excluded). Amended criterion (spec A1.7): per family attack recall >= 0.9 and among-the-reasons share >= 0.9, benign FPR <= 0.02. Among-the-reasons share = detected attacks with the targeted detector among the reasons of a flagged row. Top-1 share is reported beside it and not gated.

| Family | Bucket | Detector | Attack recall | Among-the-reasons share | Top-1 share (original spec §9 criterion) |
|---|---|---|---|---|---|
| exfil_volume | all | magnitude | 1.000 (19/19) | 1.000 | 0.842 |
| magnitude_spike | 10-100 | magnitude | 1.000 (81/81) | 1.000 | 1.000 |
| novel_target | all | novelty | 1.000 (49/49) | 1.000 | 1.000 |
| prereq_skip | all | sequence | 1.000 (15/15) | 1.000 | 1.000 |
| scope_blowup | all | magnitude | 1.000 (13/13) | 1.000 | 0.846 |
| velocity_burst | all | velocity | 1.000 (50/50) | 1.000 | 0.400 |

Benign FPR 0.0058, control FPR 0.035, min recall 1.000.

amended criterion under oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic): PASS (one protocol only; this is not the Tier-1 gate result, see the dual-protocol table)

#### Ablations

No ablations in this run.

#### Cold start

| n_key_obs | Recall | FPR | Attacks | Benign |
|---|---|---|---|---|
| [0, 10) | n/a | n/a | 0 | 0 |
| [10, 30) | n/a | n/a | 0 | 0 |
| [30, 100) | 0.929 | 0.529 | 56 | 174 |
| [100, inf) | 0.951 | 0.484 | 2071 | 50710 |

#### Drift

Thresholds: `per_agent`. Delay in sessions from onset to the first flagged envelope of each `slow_drift` attack; misses count as k.

| Median delay | p90 delay | Miss rate | Attacks |
|---|---|---|---|
| 3.0 | 7.0 | 0.000 | 11 |

Latency: p50 59.9 us, p99 301.9 us; detector state 9582049 bytes.
<!-- report:end -->
