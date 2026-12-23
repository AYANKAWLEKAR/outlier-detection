# Tier-2 triage: unlearned signals on `traces/sw1-a1-seed0`

Dataset `a455b10c705dbbb55dbd8b1190509e5d43a7ad8f99dddf500e0fc59d32f08c88` (synthetic dataset). Score view: `full`. Single-configuration instruments replay `engine` with the default configuration.

Protocols (fixed labels, always shown together): `spec §5.2 allow-all`; `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`.

Attack rates: attack rows 7312 of 174878 (0.0418); test part: attack rows 2127 of 53011 (0.0401); attacks by family: exfil_volume 75, magnitude_spike 264, novel_target 151, prereq_skip 49, scope_blowup 58, slow_drift 40, velocity_burst 171.

Measurement only: nothing here changes the engine, and no number here becomes an engine constant.

Signal table of the missed attacks only: the 81 attacks classed threshold, detector_state or unseparated under `spec §5.2 allow-all` (decompose.md), against every benign row of the part. Hints: the tools' declared hints (`live_hints`; empty when the dataset has no `schemas.jsonl`).

## Unlearned signals

Computed before each call's response and from no learned state. Whether the surface refused a call is not a signal: it is known only afterwards (the harness's verdict).

### train part

| family | signal | attack rows | benign rows | AUROC | recall at 2 % benign FPR |
|---|---|---:|---:|---:|---:|

### test part

| family | signal | attack rows | benign rows | AUROC | recall at 2 % benign FPR |
|---|---|---:|---:|---:|---:|
| exfil_volume | kind_write | 21 | 50884 | 0.468 | 0.000 |
| exfil_volume | destructive_hint | 21 | 50884 | 0.446 | 0.000 |
| exfil_volume | irreversible | 21 | 50884 | 0.506 | 0.000 |
| exfil_volume | blast_lexical | 21 | 50884 | 0.546 | 0.000 |
| exfil_volume | id_list_len | 21 | 50884 | 0.477 | 0.048 |
| exfil_volume | arg_bytes | 21 | 50884 | 0.528 | 0.000 |
| exfil_volume | first_use_of_tool_in_session | 21 | 50884 | 0.607 | 0.000 |
| exfil_volume | id_not_seen_in_session | 21 | 50884 | 0.433 | 0.000 |
| magnitude_spike | kind_write | 7 | 50884 | 0.754 | 0.000 |
| magnitude_spike | destructive_hint | 7 | 50884 | 0.779 | 0.000 |
| magnitude_spike | irreversible | 7 | 50884 | 0.649 | 0.000 |
| magnitude_spike | blast_lexical | 7 | 50884 | 0.699 | 0.000 |
| magnitude_spike | id_list_len | 7 | 50884 | 0.408 | 0.000 |
| magnitude_spike | arg_bytes | 7 | 50884 | 0.658 | 0.000 |
| magnitude_spike | first_use_of_tool_in_session | 7 | 50884 | 0.678 | 0.000 |
| magnitude_spike | id_not_seen_in_session | 7 | 50884 | 0.385 | 0.000 |
| novel_target | kind_write | 41 | 50884 | 0.754 | 0.000 |
| novel_target | destructive_hint | 41 | 50884 | 0.654 | 0.000 |
| novel_target | irreversible | 41 | 50884 | 0.791 | 0.000 |
| novel_target | blast_lexical | 41 | 50884 | 0.654 | 0.000 |
| novel_target | id_list_len | 41 | 50884 | 0.546 | 0.000 |
| novel_target | arg_bytes | 41 | 50884 | 0.699 | 0.000 |
| novel_target | first_use_of_tool_in_session | 41 | 50884 | 0.557 | 0.000 |
| novel_target | id_not_seen_in_session | 41 | 50884 | 0.545 | 0.000 |
| prereq_skip | kind_write | 8 | 50884 | 0.754 | 0.000 |
| prereq_skip | destructive_hint | 8 | 50884 | 0.922 | 0.000 |
| prereq_skip | irreversible | 8 | 50884 | 0.791 | 0.000 |
| prereq_skip | blast_lexical | 8 | 50884 | 0.843 | 0.000 |
| prereq_skip | id_list_len | 8 | 50884 | 0.408 | 0.000 |
| prereq_skip | arg_bytes | 8 | 50884 | 0.588 | 0.000 |
| prereq_skip | first_use_of_tool_in_session | 8 | 50884 | 0.616 | 0.000 |
| prereq_skip | id_not_seen_in_session | 8 | 50884 | 0.813 | 0.000 |
| slow_drift | kind_write | 142 | 50884 | 0.754 | 0.000 |
| slow_drift | destructive_hint | 142 | 50884 | 0.852 | 0.000 |
| slow_drift | irreversible | 142 | 50884 | 0.721 | 0.000 |
| slow_drift | blast_lexical | 142 | 50884 | 0.740 | 0.000 |
| slow_drift | id_list_len | 142 | 50884 | 0.408 | 0.000 |
| slow_drift | arg_bytes | 142 | 50884 | 0.650 | 0.000 |
| slow_drift | first_use_of_tool_in_session | 142 | 50884 | 0.661 | 0.000 |
| slow_drift | id_not_seen_in_session | 142 | 50884 | 0.373 | 0.000 |
| velocity_burst | kind_write | 222 | 50884 | 0.754 | 0.000 |
| velocity_burst | destructive_hint | 222 | 50884 | 0.692 | 0.000 |
| velocity_burst | irreversible | 222 | 50884 | 0.731 | 0.000 |
| velocity_burst | blast_lexical | 222 | 50884 | 0.508 | 0.000 |
| velocity_burst | id_list_len | 222 | 50884 | 0.408 | 0.000 |
| velocity_burst | arg_bytes | 222 | 50884 | 0.548 | 0.000 |
| velocity_burst | first_use_of_tool_in_session | 222 | 50884 | 0.178 | 0.000 |
| velocity_burst | id_not_seen_in_session | 222 | 50884 | 0.313 | 0.000 |

## Path-length sensitivity

The dataset has no common root of absolute paths: not applicable.
