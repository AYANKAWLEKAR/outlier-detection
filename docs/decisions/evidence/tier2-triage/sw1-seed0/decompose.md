# Tier-2 triage: miss decomposition on `traces/sw1-a1-seed0`

Dataset `a455b10c705dbbb55dbd8b1190509e5d43a7ad8f99dddf500e0fc59d32f08c88` (synthetic dataset). Score view: `full`. Single-configuration instruments replay `engine` with the default configuration.

Protocols (fixed labels, always shown together): `spec §5.2 allow-all`; `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`.

Attack rates: attack rows 7312 of 174878 (0.0418); test part: attack rows 2127 of 53011 (0.0401); attacks by family: exfil_volume 75, magnitude_spike 264, novel_target 151, prereq_skip 49, scope_blowup 58, slow_drift 40, velocity_burst 171.

Measurement only: nothing here changes the engine, and no number here becomes an engine constant.

## Miss decomposition

Protocols: `spec §5.2 allow-all` (the replay decomposed here) and `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)` (not decomposed here).
Clean history: `diagnostic upper bound (reads every label) → optimistic`.

In the clean replay no attack row is learned, including the attack's own earlier rows. A multi-row attack (a burst, a sweep) can therefore score lower on its later rows in the clean replay than under allow-all.

| family | attacks | detected | threshold | detector_state (single / multi-row) | unseparated (single / multi-row) | cold |
|---|---:|---:|---:|---:|---:|---:|
| exfil_volume | 75 | 11 | 4 | 4 (0 / 4) | 0 (0 / 0) | 56 |
| magnitude_spike | 264 | 77 | 3 | 4 (4 / 0) | 0 (0 / 0) | 180 |
| novel_target | 151 | 8 | 40 | 1 (1 / 0) | 0 (0 / 0) | 102 |
| prereq_skip | 49 | 8 | 7 | 0 (0 / 0) | 0 (0 / 0) | 34 |
| scope_blowup | 58 | 13 | 0 | 0 (0 / 0) | 0 (0 / 0) | 45 |
| slow_drift | 40 | 3 | 1 | 2 (0 / 2) | 5 (0 / 5) | 29 |
| velocity_burst | 171 | 40 | 10 | 0 (0 / 0) | 0 (0 / 0) | 121 |
