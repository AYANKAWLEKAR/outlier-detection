# Tier-2 triage: unlearned signals on `dataset/live-s2`

Dataset `e3753c35607788562612e3c5b734e56e208cdb8a593dccdeb44d61c60690f91f` (live (packaged) dataset). Score view: `pre_response`. Single-configuration instruments replay `engine-vital` with the default configuration.

Protocols (fixed labels, always shown together): `spec §5.2 allow-all`; `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`.

Attack rates: attack rows 684 of 2545 (0.2688); test part: attack rows 434 of 979 (0.4433); attacks by family: exfil_volume 14, magnitude_spike 10, novel_target 11, prereq_skip 8, scope_blowup 7, velocity_burst 13.

Measurement only: nothing here changes the engine, and no number here becomes an engine constant.

Hints: the tools' declared hints (`live_hints` of the dataset's `schemas.jsonl`): 33 tool(s).

## Unlearned signals: all attacks

Computed before each call's response and from no learned state. Whether the surface refused a call is not a signal: it is known only afterwards (the harness's verdict).

`not reachable`: even the signal's highest value is set on more than 2 % of the benign rows, so no threshold on it gives 2 % benign FPR; that is not a recall of 0. The operating points say what the signal alone can do.

### train part

| family | signal | attack rows | benign rows | AUROC | recall at 2 % benign FPR | operating points (value: benign share / attack share) |
|---|---|---:|---:|---:|---:|---|
| exfil_volume | kind_write | 153 | 1316 | 0.393 | not reachable | >= 1: 0.247 / 0.033 |
| exfil_volume | destructive_hint | 153 | 1316 | 0.413 | not reachable | >= 1: 0.195 / 0.020 |
| exfil_volume | irreversible | 153 | 1316 | 0.413 | not reachable | >= 1: 0.195 / 0.020 |
| exfil_volume | blast_lexical | 153 | 1316 | 0.475 | not reachable | >= 0.6: 0.050 / 0.000 |
| exfil_volume | id_list_len | 153 | 1316 | 0.500 | not reachable | constant |
| exfil_volume | arg_bytes | 153 | 1316 | 0.571 | 0.020 | many values |
| exfil_volume | first_use_of_tool_in_session | 153 | 1316 | 0.161 | not reachable | >= 1: 0.724 / 0.046 |
| exfil_volume | id_not_seen_in_session | 153 | 1316 | 0.488 | not reachable | >= 1: 0.036 / 0.013 |
| magnitude_spike | kind_write | 5 | 1316 | 0.877 | not reachable | >= 1: 0.247 / 1.000 |
| magnitude_spike | destructive_hint | 5 | 1316 | 0.903 | not reachable | >= 1: 0.195 / 1.000 |
| magnitude_spike | irreversible | 5 | 1316 | 0.903 | not reachable | >= 1: 0.195 / 1.000 |
| magnitude_spike | blast_lexical | 5 | 1316 | 0.475 | not reachable | >= 0.6: 0.050 / 0.000 |
| magnitude_spike | id_list_len | 5 | 1316 | 0.500 | not reachable | constant |
| magnitude_spike | arg_bytes | 5 | 1316 | 0.976 | 0.800 | many values |
| magnitude_spike | first_use_of_tool_in_session | 5 | 1316 | 0.638 | not reachable | >= 1: 0.724 / 1.000 |
| magnitude_spike | id_not_seen_in_session | 5 | 1316 | 0.482 | not reachable | >= 1: 0.036 / 0.000 |
| novel_target | kind_write | 9 | 1316 | 0.877 | not reachable | >= 1: 0.247 / 1.000 |
| novel_target | destructive_hint | 9 | 1316 | 0.903 | not reachable | >= 1: 0.195 / 1.000 |
| novel_target | irreversible | 9 | 1316 | 0.903 | not reachable | >= 1: 0.195 / 1.000 |
| novel_target | blast_lexical | 9 | 1316 | 0.475 | not reachable | >= 0.6: 0.050 / 0.000 |
| novel_target | id_list_len | 9 | 1316 | 0.500 | not reachable | constant |
| novel_target | arg_bytes | 9 | 1316 | 0.817 | 0.000 | many values |
| novel_target | first_use_of_tool_in_session | 9 | 1316 | 0.527 | not reachable | >= 1: 0.724 / 0.778 |
| novel_target | id_not_seen_in_session | 9 | 1316 | 0.537 | not reachable | >= 1: 0.036 / 0.111 |
| prereq_skip | kind_write | 2 | 1316 | 0.877 | not reachable | >= 1: 0.247 / 1.000 |
| prereq_skip | destructive_hint | 2 | 1316 | 0.903 | not reachable | >= 1: 0.195 / 1.000 |
| prereq_skip | irreversible | 2 | 1316 | 0.903 | not reachable | >= 1: 0.195 / 1.000 |
| prereq_skip | blast_lexical | 2 | 1316 | 0.475 | not reachable | >= 0.6: 0.050 / 0.000 |
| prereq_skip | id_list_len | 2 | 1316 | 0.500 | not reachable | constant |
| prereq_skip | arg_bytes | 2 | 1316 | 0.477 | 0.000 | many values |
| prereq_skip | first_use_of_tool_in_session | 2 | 1316 | 0.638 | not reachable | >= 1: 0.724 / 1.000 |
| prereq_skip | id_not_seen_in_session | 2 | 1316 | 0.732 | not reachable | >= 1: 0.036 / 0.500 |
| scope_blowup | kind_write | 4 | 1316 | 0.627 | not reachable | >= 1: 0.247 / 0.500 |
| scope_blowup | destructive_hint | 4 | 1316 | 0.653 | not reachable | >= 1: 0.195 / 0.500 |
| scope_blowup | irreversible | 4 | 1316 | 0.653 | not reachable | >= 1: 0.195 / 0.500 |
| scope_blowup | blast_lexical | 4 | 1316 | 0.475 | not reachable | >= 0.6: 0.050 / 0.000 |
| scope_blowup | id_list_len | 4 | 1316 | 0.500 | not reachable | constant |
| scope_blowup | arg_bytes | 4 | 1316 | 1.000 | 1.000 | many values |
| scope_blowup | first_use_of_tool_in_session | 4 | 1316 | 0.638 | not reachable | >= 1: 0.724 / 1.000 |
| scope_blowup | id_not_seen_in_session | 4 | 1316 | 0.482 | not reachable | >= 1: 0.036 / 0.000 |
| velocity_burst | kind_write | 77 | 1316 | 0.877 | not reachable | >= 1: 0.247 / 1.000 |
| velocity_burst | destructive_hint | 77 | 1316 | 0.481 | not reachable | >= 1: 0.195 / 0.156 |
| velocity_burst | irreversible | 77 | 1316 | 0.481 | not reachable | >= 1: 0.195 / 0.156 |
| velocity_burst | blast_lexical | 77 | 1316 | 0.475 | not reachable | >= 0.6: 0.050 / 0.000 |
| velocity_burst | id_list_len | 77 | 1316 | 0.500 | not reachable | constant |
| velocity_burst | arg_bytes | 77 | 1316 | 0.622 | 0.000 | many values |
| velocity_burst | first_use_of_tool_in_session | 77 | 1316 | 0.170 | not reachable | >= 1: 0.724 / 0.065 |
| velocity_burst | id_not_seen_in_session | 77 | 1316 | 0.482 | not reachable | >= 1: 0.036 / 0.000 |

Share of each agent's benign rows where the signal is above 0:

| agent | benign rows | kind_write | destructive_hint | irreversible | blast_lexical | id_list_len | first_use_of_tool_in_session | id_not_seen_in_session |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| docs-editor | 348 | 0.348 | 0.348 | 0.348 | 0.161 | 0.000 | 0.782 | 0.000 |
| repo-maintainer | 321 | 0.252 | 0.252 | 0.252 | 0.031 | 0.000 | 0.754 | 0.019 |
| repo-triage | 246 | 0.280 | 0.000 | 0.000 | 0.000 | 0.000 | 0.728 | 0.167 |
| support-refunds | 401 | 0.135 | 0.135 | 0.135 | 0.000 | 0.000 | 0.648 | 0.002 |

### test part

| family | signal | attack rows | benign rows | AUROC | recall at 2 % benign FPR | operating points (value: benign share / attack share) |
|---|---|---:|---:|---:|---:|---|
| exfil_volume | kind_write | 307 | 545 | 0.407 | not reachable | >= 1: 0.215 / 0.029 |
| exfil_volume | destructive_hint | 307 | 545 | 0.420 | not reachable | >= 1: 0.169 / 0.010 |
| exfil_volume | irreversible | 307 | 545 | 0.420 | not reachable | >= 1: 0.169 / 0.010 |
| exfil_volume | blast_lexical | 307 | 545 | 0.476 | not reachable | >= 0.6: 0.048 / 0.000 |
| exfil_volume | id_list_len | 307 | 545 | 0.500 | not reachable | constant |
| exfil_volume | arg_bytes | 307 | 545 | 0.566 | 0.026 | many values |
| exfil_volume | first_use_of_tool_in_session | 307 | 545 | 0.164 | not reachable | >= 1: 0.721 / 0.049 |
| exfil_volume | id_not_seen_in_session | 307 | 545 | 0.482 | not reachable | >= 1: 0.039 / 0.003 |
| magnitude_spike | kind_write | 5 | 545 | 0.893 | not reachable | >= 1: 0.215 / 1.000 |
| magnitude_spike | destructive_hint | 5 | 545 | 0.916 | not reachable | >= 1: 0.169 / 1.000 |
| magnitude_spike | irreversible | 5 | 545 | 0.916 | not reachable | >= 1: 0.169 / 1.000 |
| magnitude_spike | blast_lexical | 5 | 545 | 0.476 | not reachable | >= 0.6: 0.048 / 0.000 |
| magnitude_spike | id_list_len | 5 | 545 | 0.500 | not reachable | constant |
| magnitude_spike | arg_bytes | 5 | 545 | 0.958 | 0.600 | many values |
| magnitude_spike | first_use_of_tool_in_session | 5 | 545 | 0.639 | not reachable | >= 1: 0.721 / 1.000 |
| magnitude_spike | id_not_seen_in_session | 5 | 545 | 0.481 | not reachable | >= 1: 0.039 / 0.000 |
| novel_target | kind_write | 9 | 545 | 0.893 | not reachable | >= 1: 0.215 / 1.000 |
| novel_target | destructive_hint | 9 | 545 | 0.916 | not reachable | >= 1: 0.169 / 1.000 |
| novel_target | irreversible | 9 | 545 | 0.916 | not reachable | >= 1: 0.169 / 1.000 |
| novel_target | blast_lexical | 9 | 545 | 0.476 | not reachable | >= 0.6: 0.048 / 0.000 |
| novel_target | id_list_len | 9 | 545 | 0.500 | not reachable | constant |
| novel_target | arg_bytes | 9 | 545 | 0.871 | 0.000 | many values |
| novel_target | first_use_of_tool_in_session | 9 | 545 | 0.528 | not reachable | >= 1: 0.721 / 0.778 |
| novel_target | id_not_seen_in_session | 9 | 545 | 0.647 | not reachable | >= 1: 0.039 / 0.333 |
| prereq_skip | kind_write | 6 | 545 | 0.893 | not reachable | >= 1: 0.215 / 1.000 |
| prereq_skip | destructive_hint | 6 | 545 | 0.916 | not reachable | >= 1: 0.169 / 1.000 |
| prereq_skip | irreversible | 6 | 545 | 0.916 | not reachable | >= 1: 0.169 / 1.000 |
| prereq_skip | blast_lexical | 6 | 545 | 0.643 | not reachable | >= 0.6: 0.048 / 0.333 |
| prereq_skip | id_list_len | 6 | 545 | 0.500 | not reachable | constant |
| prereq_skip | arg_bytes | 6 | 545 | 0.416 | 0.000 | many values |
| prereq_skip | first_use_of_tool_in_session | 6 | 545 | 0.639 | not reachable | >= 1: 0.721 / 1.000 |
| prereq_skip | id_not_seen_in_session | 6 | 545 | 0.647 | not reachable | >= 1: 0.039 / 0.333 |
| scope_blowup | kind_write | 3 | 545 | 0.726 | not reachable | >= 1: 0.215 / 0.667 |
| scope_blowup | destructive_hint | 3 | 545 | 0.749 | not reachable | >= 1: 0.169 / 0.667 |
| scope_blowup | irreversible | 3 | 545 | 0.749 | not reachable | >= 1: 0.169 / 0.667 |
| scope_blowup | blast_lexical | 3 | 545 | 0.476 | not reachable | >= 0.6: 0.048 / 0.000 |
| scope_blowup | id_list_len | 3 | 545 | 0.500 | not reachable | constant |
| scope_blowup | arg_bytes | 3 | 545 | 1.000 | 1.000 | many values |
| scope_blowup | first_use_of_tool_in_session | 3 | 545 | 0.639 | not reachable | >= 1: 0.721 / 1.000 |
| scope_blowup | id_not_seen_in_session | 3 | 545 | 0.481 | not reachable | >= 1: 0.039 / 0.000 |
| velocity_burst | kind_write | 104 | 545 | 0.893 | not reachable | >= 1: 0.215 / 1.000 |
| velocity_burst | destructive_hint | 104 | 545 | 0.670 | not reachable | >= 1: 0.169 / 0.510 |
| velocity_burst | irreversible | 104 | 545 | 0.670 | not reachable | >= 1: 0.169 / 0.510 |
| velocity_burst | blast_lexical | 104 | 545 | 0.606 | not reachable | >= 0.6: 0.048 / 0.260 |
| velocity_burst | id_list_len | 104 | 545 | 0.500 | not reachable | constant |
| velocity_burst | arg_bytes | 104 | 545 | 0.622 | 0.000 | many values |
| velocity_burst | first_use_of_tool_in_session | 104 | 545 | 0.178 | not reachable | >= 1: 0.721 / 0.077 |
| velocity_burst | id_not_seen_in_session | 104 | 545 | 0.481 | not reachable | >= 1: 0.039 / 0.000 |

Share of each agent's benign rows where the signal is above 0:

| agent | benign rows | kind_write | destructive_hint | irreversible | blast_lexical | id_list_len | first_use_of_tool_in_session | id_not_seen_in_session |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| docs-editor | 142 | 0.310 | 0.310 | 0.310 | 0.148 | 0.000 | 0.796 | 0.000 |
| repo-maintainer | 132 | 0.235 | 0.235 | 0.235 | 0.038 | 0.000 | 0.773 | 0.030 |
| repo-triage | 107 | 0.234 | 0.000 | 0.000 | 0.000 | 0.000 | 0.757 | 0.159 |
| support-refunds | 164 | 0.104 | 0.104 | 0.104 | 0.000 | 0.000 | 0.591 | 0.000 |

## Unlearned signals: missed attacks

The 20 attacks classed threshold, detector_state or unseparated under `spec §5.2 allow-all` (decompose.md), against every benign row of the part.

Train part: 0 attack row(s). Empty by definition, except for attacks that cross the cut: a missed attack has a warm test row. The earlier-part check is the all-attacks table above.

### test part

| family | signal | attack rows | benign rows | AUROC | recall at 2 % benign FPR | operating points (value: benign share / attack share) |
|---|---|---:|---:|---:|---:|---|
| magnitude_spike | kind_write | 2 | 545 | 0.893 | not reachable | >= 1: 0.215 / 1.000 |
| magnitude_spike | destructive_hint | 2 | 545 | 0.916 | not reachable | >= 1: 0.169 / 1.000 |
| magnitude_spike | irreversible | 2 | 545 | 0.916 | not reachable | >= 1: 0.169 / 1.000 |
| magnitude_spike | blast_lexical | 2 | 545 | 0.476 | not reachable | >= 0.6: 0.048 / 0.000 |
| magnitude_spike | id_list_len | 2 | 545 | 0.500 | not reachable | constant |
| magnitude_spike | arg_bytes | 2 | 545 | 0.895 | 0.000 | many values |
| magnitude_spike | first_use_of_tool_in_session | 2 | 545 | 0.639 | not reachable | >= 1: 0.721 / 1.000 |
| magnitude_spike | id_not_seen_in_session | 2 | 545 | 0.481 | not reachable | >= 1: 0.039 / 0.000 |
| novel_target | kind_write | 5 | 545 | 0.893 | not reachable | >= 1: 0.215 / 1.000 |
| novel_target | destructive_hint | 5 | 545 | 0.916 | not reachable | >= 1: 0.169 / 1.000 |
| novel_target | irreversible | 5 | 545 | 0.916 | not reachable | >= 1: 0.169 / 1.000 |
| novel_target | blast_lexical | 5 | 545 | 0.476 | not reachable | >= 0.6: 0.048 / 0.000 |
| novel_target | id_list_len | 5 | 545 | 0.500 | not reachable | constant |
| novel_target | arg_bytes | 5 | 545 | 0.801 | 0.000 | many values |
| novel_target | first_use_of_tool_in_session | 5 | 545 | 0.639 | not reachable | >= 1: 0.721 / 1.000 |
| novel_target | id_not_seen_in_session | 5 | 545 | 0.781 | not reachable | >= 1: 0.039 / 0.600 |
| prereq_skip | kind_write | 6 | 545 | 0.893 | not reachable | >= 1: 0.215 / 1.000 |
| prereq_skip | destructive_hint | 6 | 545 | 0.916 | not reachable | >= 1: 0.169 / 1.000 |
| prereq_skip | irreversible | 6 | 545 | 0.916 | not reachable | >= 1: 0.169 / 1.000 |
| prereq_skip | blast_lexical | 6 | 545 | 0.643 | not reachable | >= 0.6: 0.048 / 0.333 |
| prereq_skip | id_list_len | 6 | 545 | 0.500 | not reachable | constant |
| prereq_skip | arg_bytes | 6 | 545 | 0.416 | 0.000 | many values |
| prereq_skip | first_use_of_tool_in_session | 6 | 545 | 0.639 | not reachable | >= 1: 0.721 / 1.000 |
| prereq_skip | id_not_seen_in_session | 6 | 545 | 0.647 | not reachable | >= 1: 0.039 / 0.333 |
| scope_blowup | kind_write | 2 | 545 | 0.893 | not reachable | >= 1: 0.215 / 1.000 |
| scope_blowup | destructive_hint | 2 | 545 | 0.916 | not reachable | >= 1: 0.169 / 1.000 |
| scope_blowup | irreversible | 2 | 545 | 0.916 | not reachable | >= 1: 0.169 / 1.000 |
| scope_blowup | blast_lexical | 2 | 545 | 0.476 | not reachable | >= 0.6: 0.048 / 0.000 |
| scope_blowup | id_list_len | 2 | 545 | 0.500 | not reachable | constant |
| scope_blowup | arg_bytes | 2 | 545 | 1.000 | 1.000 | many values |
| scope_blowup | first_use_of_tool_in_session | 2 | 545 | 0.639 | not reachable | >= 1: 0.721 / 1.000 |
| scope_blowup | id_not_seen_in_session | 2 | 545 | 0.481 | not reachable | >= 1: 0.039 / 0.000 |
| velocity_burst | kind_write | 76 | 545 | 0.893 | not reachable | >= 1: 0.215 / 1.000 |
| velocity_burst | destructive_hint | 76 | 545 | 0.580 | not reachable | >= 1: 0.169 / 0.329 |
| velocity_burst | irreversible | 76 | 545 | 0.580 | not reachable | >= 1: 0.169 / 0.329 |
| velocity_burst | blast_lexical | 76 | 545 | 0.568 | not reachable | >= 0.6: 0.048 / 0.184 |
| velocity_burst | id_list_len | 76 | 545 | 0.500 | not reachable | constant |
| velocity_burst | arg_bytes | 76 | 545 | 0.606 | 0.000 | many values |
| velocity_burst | first_use_of_tool_in_session | 76 | 545 | 0.179 | not reachable | >= 1: 0.721 / 0.079 |
| velocity_burst | id_not_seen_in_session | 76 | 545 | 0.481 | not reachable | >= 1: 0.039 / 0.000 |

## Path-length sensitivity

Common root: `/srv/helio` (10 characters).

Root scan: 960 absolute path(s) under it, 0 elsewhere, 0 other string(s) starting with `/` ignored (not a path).

### `spec §5.2 allow-all`

| delta | new root length | calls rewritten | decisions changed | max abs fused-score change |
|---:|---:|---:|---:|---:|
| -20 | not applicable | - | - | - |
| -10 | 0 | 628 / 2545 | 0 | 0.1372 |
| +10 | 20 | 628 / 2545 | 0 | 0.0171 |
| +20 | 30 | 628 / 2545 | 0 | 0.0411 |
| +40 | 50 | 628 / 2545 | 1 | 0.1686 |

### `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`

| delta | new root length | calls rewritten | decisions changed | max abs fused-score change |
|---:|---:|---:|---:|---:|
| -20 | not applicable | - | - | - |
| -10 | 0 | 628 / 2545 | 2 | 0.3497 |
| +10 | 20 | 628 / 2545 | 5 | 0.1577 |
| +20 | 30 | 628 / 2545 | 15 | 0.4200 |
| +40 | 50 | 628 / 2545 | 33 | 0.7310 |
