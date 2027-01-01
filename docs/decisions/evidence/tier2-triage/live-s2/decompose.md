# Tier-2 triage: miss decomposition on `dataset/live-s2`

Dataset `e3753c35607788562612e3c5b734e56e208cdb8a593dccdeb44d61c60690f91f` (live (packaged) dataset). Score view: `pre_response`. Single-configuration instruments replay `engine-vital` with the default configuration.

Protocols (fixed labels, always shown together): `spec §5.2 allow-all`; `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`.

Attack rates: attack rows 684 of 2545 (0.2688); test part: attack rows 434 of 979 (0.4433); attacks by family: exfil_volume 14, magnitude_spike 10, novel_target 11, prereq_skip 8, scope_blowup 7, velocity_burst 13.

Measurement only: nothing here changes the engine, and no number here becomes an engine constant.

## Miss decomposition

Protocols: `spec §5.2 allow-all` (the replay decomposed here) and `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)` (not decomposed here).
Clean history: `diagnostic upper bound (reads every label) → optimistic`.

In the clean replay no attack row is learned, including the attack's own earlier rows. A multi-row attack (a burst, a sweep) can therefore score lower on its later rows in the clean replay than under allow-all.

Cold attacks are not misses: an attack in the train part is never evaluated (the time split), and a test-part attack counts as cold when none of its rows has a key (agent, tool) with enough earlier calls.

| family | attacks | detected | threshold | detector_state (single / multi-row) | unseparated (single / multi-row) | cold: train part (not evaluated) | cold: test part, cold key |
|---|---:|---:|---:|---:|---:|---:|---:|
| exfil_volume | 14 | 9 | 0 | 0 (0 / 0) | 0 (0 / 0) | 5 | 0 |
| magnitude_spike | 10 | 0 | 2 | 0 (0 / 0) | 0 (0 / 0) | 5 | 3 |
| novel_target | 11 | 0 | 0 | 3 (3 / 0) | 1 (0 / 1) | 5 | 2 |
| prereq_skip | 8 | 0 | 2 | 0 (0 / 0) | 4 (4 / 0) | 2 | 0 |
| scope_blowup | 7 | 1 | 0 | 2 (2 / 0) | 0 (0 / 0) | 4 | 0 |
| velocity_burst | 13 | 2 | 6 | 0 (0 / 0) | 0 (0 / 0) | 5 | 0 |

### By calibrator state at the deciding row

Pre-warm: a calibrator behind the deciding threshold held fewer samples than its blend count, so the threshold was still partly the starting value. Those attacks say nothing about the learned threshold that allow-all moves. Cold attacks are left out.

| family | thresholds | attacks (n/N) | detected | threshold | detector_state | unseparated |
|---|---|---:|---:|---:|---:|---:|
| exfil_volume | fully warm | 6/9 | 6 | 0 | 0 | 0 |
| exfil_volume | pre-warm, not interpreted | 3/9 | 3 | 0 | 0 | 0 |
| magnitude_spike | fully warm | 0/2 | 0 | 0 | 0 | 0 |
| magnitude_spike | pre-warm, not interpreted | 2/2 | 0 | 2 | 0 | 0 |
| novel_target | fully warm | 2/4 | 0 | 0 | 2 | 0 |
| novel_target | pre-warm, not interpreted | 2/4 | 0 | 0 | 1 | 1 |
| prereq_skip | fully warm | 2/6 | 0 | 2 | 0 | 0 |
| prereq_skip | pre-warm, not interpreted | 4/6 | 0 | 0 | 0 | 4 |
| scope_blowup | fully warm | 1/3 | 1 | 0 | 0 | 0 |
| scope_blowup | pre-warm, not interpreted | 2/3 | 0 | 0 | 2 | 0 |
| velocity_burst | fully warm | 0/8 | 0 | 0 | 0 | 0 |
| velocity_burst | pre-warm, not interpreted | 8/8 | 2 | 6 | 0 | 0 |
