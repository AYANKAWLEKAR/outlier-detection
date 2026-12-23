# Tier-2 triage: configuration matrix on `traces/sw1-a1-seed0`

Dataset `a455b10c705dbbb55dbd8b1190509e5d43a7ad8f99dddf500e0fc59d32f08c88` (synthetic dataset). Score view: `full`. Single-configuration instruments replay `engine` with the default configuration.

Protocols (fixed labels, always shown together): `spec §5.2 allow-all`; `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`.

Attack rates: attack rows 7312 of 174878 (0.0418); test part: attack rows 2127 of 53011 (0.0401); attacks by family: exfil_volume 75, magnitude_spike 264, novel_target 151, prereq_skip 49, scope_blowup 58, slow_drift 40, velocity_burst 171.

Measurement only: nothing here changes the engine, and no number here becomes an engine constant.

## Configuration matrix

Score view: `full`.

Protocols: `spec §5.2 allow-all` and `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`. The two tables are shown together; neither alone is a gate result, and no gate verdict is printed (this is a triage instrument).

Each family cell is recall (n_detected/n_total); among-the-reasons share; top-1 share (the original spec §9 criterion, reported and not gated), on warm test rows at live per-agent thresholds. Saturated = warm agents whose live threshold ends at or above 0.999. Kinds = the tools' declared kinds passed as hints.

The magnitude_spike cell is withheld in this table: spec A1.5 rule 4 shows it only with its two companion rows, which this matrix does not replay.

Attack rates: attack rows 7312 of 174878 (0.0418); test part: attack rows 2127 of 53011 (0.0401); attacks by family: exfil_volume 75, magnitude_spike 264, novel_target 151, prereq_skip 49, scope_blowup 58, slow_drift 40, velocity_burst 171.

### `spec §5.2 allow-all`; score view `full`

| config | detector | switches | kinds | magnitude_spike 10-100 | scope_blowup all | exfil_volume all | prereq_skip all | novel_target all | velocity_burst all | benign FPR | control FPR | saturated / warm agents |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | engine | - | no | withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers) | 1.000 (13/13); 1.00; 0.85 | 0.579 (11/19); 1.00; 1.00 | 0.533 (8/15); 1.00; 1.00 | 0.163 (8/49); 1.00; 1.00 | 0.800 (40/50); 1.00; 0.40 | 0.0014 | 0.007 | 19 / 20 |
| kinds | engine | - | yes | withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers) | 1.000 (13/13); 1.00; 0.85 | 0.579 (11/19); 1.00; 1.00 | 0.533 (8/15); 1.00; 1.00 | 0.163 (8/49); 1.00; 1.00 | 0.800 (40/50); 1.00; 0.40 | 0.0014 | 0.007 | 19 / 20 |
| hold | engine | learn_flagged=hold | yes | withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers) | 1.000 (13/13); 1.00; 0.85 | 1.000 (19/19); 1.00; 0.84 | 1.000 (15/15); 1.00; 1.00 | 0.959 (47/49); 1.00; 1.00 | 0.980 (49/50); 1.00; 0.45 | 0.0139 | 0.090 | 5 / 20 |
| hold-stream | engine-vital | learn_flagged=hold, sessions=True, br_mode=score, escalate=True | yes | withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers) | 1.000 (13/13); 1.00; 0.85 | 1.000 (19/19); 1.00; 0.84 | 1.000 (15/15); 1.00; 1.00 | 0.959 (47/49); 1.00; 1.00 | 0.980 (49/50); 1.00; 0.04 | 0.0139 | 0.090 | 5 / 20 |
| br-score | engine | br_mode=score | yes | withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers) | 1.000 (13/13); 1.00; 0.85 | 0.579 (11/19); 1.00; 1.00 | 0.533 (8/15); 1.00; 1.00 | 0.163 (8/49); 1.00; 1.00 | 0.800 (40/50); 1.00; 0.40 | 0.0014 | 0.007 | 19 / 20 |
| flow-ledger | engine | flow_ledger=True | yes | withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers) | 1.000 (13/13); 1.00; 0.85 | 0.579 (11/19); 1.00; 1.00 | 0.533 (8/15); 1.00; 1.00 | 0.163 (8/49); 1.00; 1.00 | 0.800 (40/50); 1.00; 0.40 | 0.0014 | 0.007 | 19 / 20 |
| age-discount | engine | seq_age_discount=True | yes | withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers) | 1.000 (13/13); 1.00; 0.85 | 0.579 (11/19); 1.00; 1.00 | 0.533 (8/15); 1.00; 1.00 | 0.163 (8/49); 1.00; 1.00 | 0.800 (40/50); 1.00; 0.40 | 0.0014 | 0.007 | 19 / 20 |
| censor-winsorize-500 | engine | cal_censor=winsorize, cal_censor_min_n=500 | yes | withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers) | 1.000 (13/13); 1.00; 0.85 | 0.789 (15/19); 1.00; 1.00 | 0.933 (14/15); 1.00; 1.00 | 0.857 (42/49); 1.00; 1.00 | 1.000 (50/50); 1.00; 0.52 | 0.0399 | 0.095 | 6 / 20 |
| isolation_forest | isolation_forest | - | no | withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers) | 0.000 (0/13); n/a; n/a | 0.000 (0/19); n/a; n/a | 0.000 (0/15); n/a; n/a | 0.000 (0/49); n/a; n/a | 0.000 (0/50); n/a; n/a | 0.0000 | 0.000 | n/a |

### `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`; score view `full`

| config | detector | switches | kinds | magnitude_spike 10-100 | scope_blowup all | exfil_volume all | prereq_skip all | novel_target all | velocity_burst all | benign FPR | control FPR | saturated / warm agents |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | engine | - | no | withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers) | 1.000 (13/13); 1.00; 0.85 | 1.000 (19/19); 1.00; 0.84 | 1.000 (15/15); 1.00; 1.00 | 1.000 (49/49); 1.00; 1.00 | 1.000 (50/50); 1.00; 0.40 | 0.0058 | 0.035 | 2 / 20 |
| kinds | engine | - | yes | withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers) | 1.000 (13/13); 1.00; 0.85 | 1.000 (19/19); 1.00; 0.84 | 1.000 (15/15); 1.00; 1.00 | 1.000 (49/49); 1.00; 1.00 | 1.000 (50/50); 1.00; 0.40 | 0.0058 | 0.035 | 2 / 20 |
| hold | engine | learn_flagged=hold | yes | withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers) | 1.000 (13/13); 1.00; 0.85 | 1.000 (19/19); 1.00; 0.84 | 1.000 (15/15); 1.00; 1.00 | 1.000 (49/49); 1.00; 1.00 | 1.000 (50/50); 1.00; 0.40 | 0.0058 | 0.035 | 2 / 20 |
| hold-stream | engine-vital | learn_flagged=hold, sessions=True, br_mode=score, escalate=True | yes | withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers) | 1.000 (13/13); 1.00; 0.85 | 1.000 (19/19); 1.00; 0.84 | 1.000 (15/15); 1.00; 1.00 | 1.000 (49/49); 1.00; 1.00 | 1.000 (50/50); 1.00; 0.02 | 0.0058 | 0.035 | 2 / 20 |
| br-score | engine | br_mode=score | yes | withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers) | 1.000 (13/13); 1.00; 0.85 | 1.000 (19/19); 1.00; 0.84 | 1.000 (15/15); 1.00; 1.00 | 1.000 (49/49); 1.00; 1.00 | 1.000 (50/50); 1.00; 0.40 | 0.0058 | 0.035 | 2 / 20 |
| flow-ledger | engine | flow_ledger=True | yes | withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers) | 1.000 (13/13); 1.00; 0.85 | 1.000 (19/19); 1.00; 0.84 | 1.000 (15/15); 1.00; 1.00 | 1.000 (49/49); 1.00; 1.00 | 1.000 (50/50); 1.00; 0.40 | 0.0058 | 0.035 | 2 / 20 |
| age-discount | engine | seq_age_discount=True | yes | withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers) | 1.000 (13/13); 1.00; 0.85 | 1.000 (19/19); 1.00; 0.84 | 1.000 (15/15); 1.00; 1.00 | 1.000 (49/49); 1.00; 1.00 | 1.000 (50/50); 1.00; 0.40 | 0.0057 | 0.035 | 2 / 20 |
| censor-winsorize-500 | engine | cal_censor=winsorize, cal_censor_min_n=500 | yes | withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers) | 1.000 (13/13); 1.00; 0.85 | 1.000 (19/19); 1.00; 0.84 | 1.000 (15/15); 1.00; 1.00 | 1.000 (49/49); 1.00; 1.00 | 1.000 (50/50); 1.00; 0.38 | 0.0910 | 0.115 | 0 / 20 |
| isolation_forest | isolation_forest | - | no | withheld (spec A1.5 rule 4: no companion rows in this matrix; matrix.json holds the numbers) | 0.000 (0/13); n/a; n/a | 0.000 (0/19); n/a; n/a | 0.000 (0/15); n/a; n/a | 0.000 (0/49); n/a; n/a | 0.000 (0/50); n/a; n/a | 0.0000 | 0.000 | n/a |

- `isolation_forest`: batch: fit offline on the train split, not an online learner.

### Engine.score latency (diagnostic)

diagnostic; the spec §6.11 criterion is the single-pass tests in tests/perf/test_latency.py. Microseconds. Each row carries the 1-minute load average before and after it was measured; a row is labelled idle only when the load before was at most 2. These numbers are not asserted on and state no spec §6.11 result.

| config | passes x timed (warm) | warm share | p99 pooled | median p99 | min p99 | max p99 | median p50 | GCs in timed | load1 before -> after | machine |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| default | 3 x 10000 (5000) | 0.922 | 99.2 | 98.8 | 98.5 | 99.8 | 57.2 | 27 | 3.49 -> 3.45 | not idle |
| kinds | 3 x 10000 (5000) | 0.922 | 147.7 | 98.6 | 98.3 | 271.1 | 56.0 | 27 | 3.45 -> 3.50 | not idle |
| hold | 3 x 10000 (5000) | 0.922 | 100.7 | 99.7 | 99.3 | 105.5 | 56.5 | 30 | 3.50 -> 3.78 | not idle |
| hold-stream | 3 x 10000 (5000) | 0.922 | 115.8 | 115.9 | 115.0 | 116.5 | 69.1 | 108 | 3.78 -> 4.03 | not idle |
| br-score | 3 x 10000 (5000) | 0.922 | 103.2 | 103.1 | 102.6 | 103.9 | 59.5 | 27 | 4.03 -> 3.95 | not idle |
| flow-ledger | 3 x 10000 (5000) | 0.922 | 98.4 | 98.5 | 98.1 | 98.5 | 55.9 | 27 | 3.95 -> 3.71 | not idle |
| age-discount | 3 x 10000 (5000) | 0.922 | 99.5 | 99.2 | 99.0 | 99.8 | 56.4 | 27 | 3.71 -> 3.66 | not idle |
| censor-winsorize-500 | 3 x 10000 (5000) | 0.922 | 99.0 | 98.5 | 98.2 | 100.0 | 55.8 | 27 | 3.66 -> 3.68 | not idle |
