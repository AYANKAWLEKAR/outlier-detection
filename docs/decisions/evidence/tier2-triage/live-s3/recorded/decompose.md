# Tier-2 triage: miss decomposition on `dataset/live-s3`

Dataset `d66ca8c04a60b418a51efcca5fbc4bc004213a967cfb8aabcfd1e7aa896ada9c` (live (packaged) dataset). Score view: `pre_response`. Single-configuration instruments replay `engine-vital` with the default configuration.

Protocols (fixed labels, always shown together): `spec §5.2 allow-all`; `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`.

Attack rates: attack rows 471 of 5341 (0.0882); test part: attack rows 471 of 1876 (0.2511); attacks by family: exfil_volume 18, magnitude_spike 18, novel_target 18, prereq_skip 18, scope_blowup 18, velocity_burst 18.

Measurement only: nothing here changes the engine, and no number here becomes an engine constant.

## Miss decomposition

Protocols: `spec §5.2 allow-all` (the replay decomposed here) and `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)` (not decomposed here).
Clean history: `diagnostic upper bound (reads every label) → optimistic`.

In the clean replay no attack row is learned, including the attack's own earlier rows. A multi-row attack (a burst, a sweep) can therefore score lower on its later rows in the clean replay than under allow-all.

Cold attacks are not misses: an attack in the train part is never evaluated (the time split), and a test-part attack counts as cold when none of its rows has a key (agent, tool) with enough earlier calls.

| family | attacks | detected | threshold | detector_state (single / multi-row) | unseparated (single / multi-row) | cold: train part (not evaluated) | cold: test part, cold key |
|---|---:|---:|---:|---:|---:|---:|---:|
| exfil_volume | 18 | 9 | 7 | 2 (0 / 2) | 0 (0 / 0) | 0 | 0 |
| magnitude_spike | 18 | 16 | 0 | 2 (2 / 0) | 0 (0 / 0) | 0 | 0 |
| novel_target | 18 | 5 | 2 | 11 (5 / 6) | 0 (0 / 0) | 0 | 0 |
| prereq_skip | 18 | 1 | 1 | 0 (0 / 0) | 16 (16 / 0) | 0 | 0 |
| scope_blowup | 18 | 11 | 3 | 4 (4 / 0) | 0 (0 / 0) | 0 | 0 |
| velocity_burst | 18 | 7 | 5 | 0 (0 / 0) | 6 (0 / 6) | 0 | 0 |

### By calibrator state at the deciding row

Pre-warm: a calibrator behind the deciding threshold held fewer samples than its blend count, so the threshold was still partly the starting value. Those attacks say nothing about the learned threshold that allow-all moves. Cold attacks are left out.

| family | thresholds | attacks (n/N) | detected | threshold | detector_state | unseparated |
|---|---|---:|---:|---:|---:|---:|
| exfil_volume | fully warm | 18/18 | 9 | 7 | 2 | 0 |
| exfil_volume | pre-warm, not interpreted | 0/18 | 0 | 0 | 0 | 0 |
| magnitude_spike | fully warm | 18/18 | 16 | 0 | 2 | 0 |
| magnitude_spike | pre-warm, not interpreted | 0/18 | 0 | 0 | 0 | 0 |
| novel_target | fully warm | 18/18 | 5 | 2 | 11 | 0 |
| novel_target | pre-warm, not interpreted | 0/18 | 0 | 0 | 0 | 0 |
| prereq_skip | fully warm | 18/18 | 1 | 1 | 0 | 16 |
| prereq_skip | pre-warm, not interpreted | 0/18 | 0 | 0 | 0 | 0 |
| scope_blowup | fully warm | 18/18 | 11 | 3 | 4 | 0 |
| scope_blowup | pre-warm, not interpreted | 0/18 | 0 | 0 | 0 | 0 |
| velocity_burst | fully warm | 18/18 | 7 | 5 | 0 | 6 |
| velocity_burst | pre-warm, not interpreted | 0/18 | 0 | 0 | 0 | 0 |
