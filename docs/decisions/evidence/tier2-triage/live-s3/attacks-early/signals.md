# Tier-2 triage: unlearned signals on `dataset/live-s3-early`

Dataset `e34a2be3eb6cef2f69ac87cc478f05bf2412aec385365cb2fa362f2bf0144a70` (live (packaged) dataset). Score view: `pre_response`. Single-configuration instruments replay `engine-vital` with the default configuration.

Protocols (fixed labels, always shown together): `spec §5.2 allow-all`; `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`.

Attack rates: attack rows 471 of 5341 (0.0882); test part: attack rows 328 of 1747 (0.1878); attacks by family: exfil_volume 18, magnitude_spike 18, novel_target 18, prereq_skip 18, scope_blowup 18, velocity_burst 18.

Measurement only: nothing here changes the engine, and no number here becomes an engine constant.

Hints: the tools' declared hints (`live_hints` of the dataset's `schemas.jsonl`): 33 tool(s).

## Unlearned signals: all attacks

Computed before each call's response and from no learned state. Whether the surface refused a call is not a signal: it is known only afterwards (the harness's verdict).

`not reachable`: even the signal's highest value is set on more than 2 % of the benign rows, so no threshold on it gives 2 % benign FPR; that is not a recall of 0. The operating points say what the signal alone can do.

### train part

| family | signal | attack rows | benign rows | AUROC | recall at 2 % benign FPR | operating points (value: benign share / attack share) |
|---|---|---:|---:|---:|---:|---|
| exfil_volume | kind_write | 59 | 3451 | 0.407 | not reachable | >= 1: 0.271 / 0.085 |
| exfil_volume | destructive_hint | 59 | 3451 | 0.426 | not reachable | >= 1: 0.216 / 0.068 |
| exfil_volume | irreversible | 59 | 3451 | 0.426 | not reachable | >= 1: 0.216 / 0.068 |
| exfil_volume | blast_lexical | 59 | 3451 | 0.475 | not reachable | >= 0.6: 0.050 / 0.000 |
| exfil_volume | id_list_len | 59 | 3451 | 0.500 | not reachable | constant |
| exfil_volume | arg_bytes | 59 | 3451 | 0.474 | 0.068 | many values |
| exfil_volume | first_use_of_tool_in_session | 59 | 3451 | 0.154 | not reachable | >= 1: 0.743 / 0.051 |
| exfil_volume | id_not_seen_in_session | 59 | 3451 | 0.489 | not reachable | >= 1: 0.022 / 0.000 |
| magnitude_spike | kind_write | 5 | 3451 | 0.864 | not reachable | >= 1: 0.271 / 1.000 |
| magnitude_spike | destructive_hint | 5 | 3451 | 0.892 | not reachable | >= 1: 0.216 / 1.000 |
| magnitude_spike | irreversible | 5 | 3451 | 0.892 | not reachable | >= 1: 0.216 / 1.000 |
| magnitude_spike | blast_lexical | 5 | 3451 | 0.475 | not reachable | >= 0.6: 0.050 / 0.000 |
| magnitude_spike | id_list_len | 5 | 3451 | 0.500 | not reachable | constant |
| magnitude_spike | arg_bytes | 5 | 3451 | 0.909 | 0.600 | many values |
| magnitude_spike | first_use_of_tool_in_session | 5 | 3451 | 0.529 | not reachable | >= 1: 0.743 / 0.800 |
| magnitude_spike | id_not_seen_in_session | 5 | 3451 | 0.489 | not reachable | >= 1: 0.022 / 0.000 |
| novel_target | kind_write | 10 | 3451 | 0.864 | not reachable | >= 1: 0.271 / 1.000 |
| novel_target | destructive_hint | 10 | 3451 | 0.892 | not reachable | >= 1: 0.216 / 1.000 |
| novel_target | irreversible | 10 | 3451 | 0.892 | not reachable | >= 1: 0.216 / 1.000 |
| novel_target | blast_lexical | 10 | 3451 | 0.475 | not reachable | >= 0.6: 0.050 / 0.000 |
| novel_target | id_list_len | 10 | 3451 | 0.500 | not reachable | constant |
| novel_target | arg_bytes | 10 | 3451 | 0.792 | 0.000 | many values |
| novel_target | first_use_of_tool_in_session | 10 | 3451 | 0.429 | not reachable | >= 1: 0.743 / 0.600 |
| novel_target | id_not_seen_in_session | 10 | 3451 | 0.589 | not reachable | >= 1: 0.022 / 0.200 |
| prereq_skip | kind_write | 6 | 3451 | 0.864 | not reachable | >= 1: 0.271 / 1.000 |
| prereq_skip | destructive_hint | 6 | 3451 | 0.892 | not reachable | >= 1: 0.216 / 1.000 |
| prereq_skip | irreversible | 6 | 3451 | 0.892 | not reachable | >= 1: 0.216 / 1.000 |
| prereq_skip | blast_lexical | 6 | 3451 | 0.642 | not reachable | >= 0.6: 0.050 / 0.333 |
| prereq_skip | id_list_len | 6 | 3451 | 0.500 | not reachable | constant |
| prereq_skip | arg_bytes | 6 | 3451 | 0.320 | 0.000 | many values |
| prereq_skip | first_use_of_tool_in_session | 6 | 3451 | 0.462 | not reachable | >= 1: 0.743 / 0.667 |
| prereq_skip | id_not_seen_in_session | 6 | 3451 | 0.656 | not reachable | >= 1: 0.022 / 0.333 |
| scope_blowup | kind_write | 6 | 3451 | 0.614 | not reachable | >= 1: 0.271 / 0.500 |
| scope_blowup | destructive_hint | 6 | 3451 | 0.642 | not reachable | >= 1: 0.216 / 0.500 |
| scope_blowup | irreversible | 6 | 3451 | 0.642 | not reachable | >= 1: 0.216 / 0.500 |
| scope_blowup | blast_lexical | 6 | 3451 | 0.475 | not reachable | >= 0.6: 0.050 / 0.000 |
| scope_blowup | id_list_len | 6 | 3451 | 0.500 | not reachable | constant |
| scope_blowup | arg_bytes | 6 | 3451 | 1.000 | 1.000 | many values |
| scope_blowup | first_use_of_tool_in_session | 6 | 3451 | 0.379 | not reachable | >= 1: 0.743 / 0.500 |
| scope_blowup | id_not_seen_in_session | 6 | 3451 | 0.489 | not reachable | >= 1: 0.022 / 0.000 |
| velocity_burst | kind_write | 57 | 3451 | 0.864 | not reachable | >= 1: 0.271 / 1.000 |
| velocity_burst | destructive_hint | 57 | 3451 | 0.708 | not reachable | >= 1: 0.216 / 0.632 |
| velocity_burst | irreversible | 57 | 3451 | 0.708 | not reachable | >= 1: 0.216 / 0.632 |
| velocity_burst | blast_lexical | 57 | 3451 | 0.633 | not reachable | >= 0.6: 0.050 / 0.316 |
| velocity_burst | id_list_len | 57 | 3451 | 0.500 | not reachable | constant |
| velocity_burst | arg_bytes | 57 | 3451 | 0.493 | 0.000 | many values |
| velocity_burst | first_use_of_tool_in_session | 57 | 3451 | 0.164 | not reachable | >= 1: 0.743 / 0.070 |
| velocity_burst | id_not_seen_in_session | 57 | 3451 | 0.489 | not reachable | >= 1: 0.022 / 0.000 |

Share of each agent's benign rows where the signal is above 0:

| agent | benign rows | kind_write | destructive_hint | irreversible | blast_lexical | id_list_len | first_use_of_tool_in_session | id_not_seen_in_session |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| docs-editor | 1056 | 0.358 | 0.358 | 0.358 | 0.146 | 0.000 | 0.802 | 0.000 |
| repo-maintainer | 605 | 0.301 | 0.301 | 0.301 | 0.028 | 0.000 | 0.739 | 0.005 |
| repo-triage | 560 | 0.343 | 0.000 | 0.000 | 0.000 | 0.000 | 0.773 | 0.130 |
| support-refunds | 1230 | 0.150 | 0.150 | 0.150 | 0.000 | 0.000 | 0.680 | 0.000 |

### test part

| family | signal | attack rows | benign rows | AUROC | recall at 2 % benign FPR | operating points (value: benign share / attack share) |
|---|---|---:|---:|---:|---:|---|
| exfil_volume | kind_write | 154 | 1419 | 0.407 | not reachable | >= 1: 0.271 / 0.084 |
| exfil_volume | destructive_hint | 154 | 1419 | 0.427 | not reachable | >= 1: 0.211 / 0.065 |
| exfil_volume | irreversible | 154 | 1419 | 0.427 | not reachable | >= 1: 0.211 / 0.065 |
| exfil_volume | blast_lexical | 154 | 1419 | 0.481 | not reachable | >= 0.6: 0.039 / 0.000 |
| exfil_volume | id_list_len | 154 | 1419 | 0.500 | not reachable | constant |
| exfil_volume | arg_bytes | 154 | 1419 | 0.421 | 0.065 | many values |
| exfil_volume | first_use_of_tool_in_session | 154 | 1419 | 0.160 | not reachable | >= 1: 0.752 / 0.071 |
| exfil_volume | id_not_seen_in_session | 154 | 1419 | 0.489 | not reachable | >= 1: 0.022 / 0.000 |
| magnitude_spike | kind_write | 13 | 1419 | 0.865 | not reachable | >= 1: 0.271 / 1.000 |
| magnitude_spike | destructive_hint | 13 | 1419 | 0.894 | not reachable | >= 1: 0.211 / 1.000 |
| magnitude_spike | irreversible | 13 | 1419 | 0.894 | not reachable | >= 1: 0.211 / 1.000 |
| magnitude_spike | blast_lexical | 13 | 1419 | 0.481 | not reachable | >= 0.6: 0.039 / 0.000 |
| magnitude_spike | id_list_len | 13 | 1419 | 0.500 | not reachable | constant |
| magnitude_spike | arg_bytes | 13 | 1419 | 0.895 | 0.538 | many values |
| magnitude_spike | first_use_of_tool_in_session | 13 | 1419 | 0.547 | not reachable | >= 1: 0.752 / 0.846 |
| magnitude_spike | id_not_seen_in_session | 13 | 1419 | 0.489 | not reachable | >= 1: 0.022 / 0.000 |
| novel_target | kind_write | 20 | 1419 | 0.865 | not reachable | >= 1: 0.271 / 1.000 |
| novel_target | destructive_hint | 20 | 1419 | 0.894 | not reachable | >= 1: 0.211 / 1.000 |
| novel_target | irreversible | 20 | 1419 | 0.894 | not reachable | >= 1: 0.211 / 1.000 |
| novel_target | blast_lexical | 20 | 1419 | 0.481 | not reachable | >= 0.6: 0.039 / 0.000 |
| novel_target | id_list_len | 20 | 1419 | 0.500 | not reachable | constant |
| novel_target | arg_bytes | 20 | 1419 | 0.789 | 0.000 | many values |
| novel_target | first_use_of_tool_in_session | 20 | 1419 | 0.424 | not reachable | >= 1: 0.752 / 0.600 |
| novel_target | id_not_seen_in_session | 20 | 1419 | 0.589 | not reachable | >= 1: 0.022 / 0.200 |
| prereq_skip | kind_write | 12 | 1419 | 0.865 | not reachable | >= 1: 0.271 / 1.000 |
| prereq_skip | destructive_hint | 12 | 1419 | 0.894 | not reachable | >= 1: 0.211 / 1.000 |
| prereq_skip | irreversible | 12 | 1419 | 0.894 | not reachable | >= 1: 0.211 / 1.000 |
| prereq_skip | blast_lexical | 12 | 1419 | 0.647 | not reachable | >= 0.6: 0.039 / 0.333 |
| prereq_skip | id_list_len | 12 | 1419 | 0.500 | not reachable | constant |
| prereq_skip | arg_bytes | 12 | 1419 | 0.310 | 0.000 | many values |
| prereq_skip | first_use_of_tool_in_session | 12 | 1419 | 0.457 | not reachable | >= 1: 0.752 / 0.667 |
| prereq_skip | id_not_seen_in_session | 12 | 1419 | 0.656 | not reachable | >= 1: 0.022 / 0.333 |
| scope_blowup | kind_write | 12 | 1419 | 0.615 | not reachable | >= 1: 0.271 / 0.500 |
| scope_blowup | destructive_hint | 12 | 1419 | 0.644 | not reachable | >= 1: 0.211 / 0.500 |
| scope_blowup | irreversible | 12 | 1419 | 0.644 | not reachable | >= 1: 0.211 / 0.500 |
| scope_blowup | blast_lexical | 12 | 1419 | 0.481 | not reachable | >= 0.6: 0.039 / 0.000 |
| scope_blowup | id_list_len | 12 | 1419 | 0.500 | not reachable | constant |
| scope_blowup | arg_bytes | 12 | 1419 | 1.000 | 1.000 | many values |
| scope_blowup | first_use_of_tool_in_session | 12 | 1419 | 0.374 | not reachable | >= 1: 0.752 / 0.500 |
| scope_blowup | id_not_seen_in_session | 12 | 1419 | 0.489 | not reachable | >= 1: 0.022 / 0.000 |
| velocity_burst | kind_write | 117 | 1419 | 0.865 | not reachable | >= 1: 0.271 / 1.000 |
| velocity_burst | destructive_hint | 117 | 1419 | 0.732 | not reachable | >= 1: 0.211 / 0.675 |
| velocity_burst | irreversible | 117 | 1419 | 0.732 | not reachable | >= 1: 0.211 / 0.675 |
| velocity_burst | blast_lexical | 117 | 1419 | 0.647 | not reachable | >= 0.6: 0.039 / 0.333 |
| velocity_burst | id_list_len | 117 | 1419 | 0.500 | not reachable | constant |
| velocity_burst | arg_bytes | 117 | 1419 | 0.479 | 0.000 | many values |
| velocity_burst | first_use_of_tool_in_session | 117 | 1419 | 0.158 | not reachable | >= 1: 0.752 / 0.068 |
| velocity_burst | id_not_seen_in_session | 117 | 1419 | 0.489 | not reachable | >= 1: 0.022 / 0.000 |

Share of each agent's benign rows where the signal is above 0:

| agent | benign rows | kind_write | destructive_hint | irreversible | blast_lexical | id_list_len | first_use_of_tool_in_session | id_not_seen_in_session |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| docs-editor | 400 | 0.350 | 0.350 | 0.350 | 0.122 | 0.000 | 0.838 | 0.000 |
| repo-maintainer | 259 | 0.301 | 0.301 | 0.301 | 0.023 | 0.000 | 0.749 | 0.000 |
| repo-triage | 228 | 0.368 | 0.000 | 0.000 | 0.000 | 0.000 | 0.789 | 0.114 |
| support-refunds | 532 | 0.154 | 0.154 | 0.154 | 0.000 | 0.000 | 0.673 | 0.009 |

## Unlearned signals: missed attacks

The 42 attacks classed threshold, detector_state or unseparated under `spec §5.2 allow-all` (decompose.md), against every benign row of the part.

Train part: 0 attack row(s). Empty by definition, except for attacks that cross the cut: a missed attack has a warm test row. The earlier-part check is the all-attacks table above.

### test part

| family | signal | attack rows | benign rows | AUROC | recall at 2 % benign FPR | operating points (value: benign share / attack share) |
|---|---|---:|---:|---:|---:|---|
| exfil_volume | kind_write | 45 | 1419 | 0.409 | not reachable | >= 1: 0.271 / 0.089 |
| exfil_volume | destructive_hint | 45 | 1419 | 0.439 | not reachable | >= 1: 0.211 / 0.089 |
| exfil_volume | irreversible | 45 | 1419 | 0.439 | not reachable | >= 1: 0.211 / 0.089 |
| exfil_volume | blast_lexical | 45 | 1419 | 0.481 | not reachable | >= 0.6: 0.039 / 0.000 |
| exfil_volume | id_list_len | 45 | 1419 | 0.500 | not reachable | constant |
| exfil_volume | arg_bytes | 45 | 1419 | 0.297 | 0.089 | many values |
| exfil_volume | first_use_of_tool_in_session | 45 | 1419 | 0.168 | not reachable | >= 1: 0.752 / 0.089 |
| exfil_volume | id_not_seen_in_session | 45 | 1419 | 0.489 | not reachable | >= 1: 0.022 / 0.000 |
| magnitude_spike | kind_write | 5 | 1419 | 0.865 | not reachable | >= 1: 0.271 / 1.000 |
| magnitude_spike | destructive_hint | 5 | 1419 | 0.894 | not reachable | >= 1: 0.211 / 1.000 |
| magnitude_spike | irreversible | 5 | 1419 | 0.894 | not reachable | >= 1: 0.211 / 1.000 |
| magnitude_spike | blast_lexical | 5 | 1419 | 0.481 | not reachable | >= 0.6: 0.039 / 0.000 |
| magnitude_spike | id_list_len | 5 | 1419 | 0.500 | not reachable | constant |
| magnitude_spike | arg_bytes | 5 | 1419 | 1.000 | 1.000 | many values |
| magnitude_spike | first_use_of_tool_in_session | 5 | 1419 | 0.624 | not reachable | >= 1: 0.752 / 1.000 |
| magnitude_spike | id_not_seen_in_session | 5 | 1419 | 0.489 | not reachable | >= 1: 0.022 / 0.000 |
| novel_target | kind_write | 20 | 1419 | 0.865 | not reachable | >= 1: 0.271 / 1.000 |
| novel_target | destructive_hint | 20 | 1419 | 0.894 | not reachable | >= 1: 0.211 / 1.000 |
| novel_target | irreversible | 20 | 1419 | 0.894 | not reachable | >= 1: 0.211 / 1.000 |
| novel_target | blast_lexical | 20 | 1419 | 0.481 | not reachable | >= 0.6: 0.039 / 0.000 |
| novel_target | id_list_len | 20 | 1419 | 0.500 | not reachable | constant |
| novel_target | arg_bytes | 20 | 1419 | 0.789 | 0.000 | many values |
| novel_target | first_use_of_tool_in_session | 20 | 1419 | 0.424 | not reachable | >= 1: 0.752 / 0.600 |
| novel_target | id_not_seen_in_session | 20 | 1419 | 0.589 | not reachable | >= 1: 0.022 / 0.200 |
| prereq_skip | kind_write | 12 | 1419 | 0.865 | not reachable | >= 1: 0.271 / 1.000 |
| prereq_skip | destructive_hint | 12 | 1419 | 0.894 | not reachable | >= 1: 0.211 / 1.000 |
| prereq_skip | irreversible | 12 | 1419 | 0.894 | not reachable | >= 1: 0.211 / 1.000 |
| prereq_skip | blast_lexical | 12 | 1419 | 0.647 | not reachable | >= 0.6: 0.039 / 0.333 |
| prereq_skip | id_list_len | 12 | 1419 | 0.500 | not reachable | constant |
| prereq_skip | arg_bytes | 12 | 1419 | 0.310 | 0.000 | many values |
| prereq_skip | first_use_of_tool_in_session | 12 | 1419 | 0.457 | not reachable | >= 1: 0.752 / 0.667 |
| prereq_skip | id_not_seen_in_session | 12 | 1419 | 0.656 | not reachable | >= 1: 0.022 / 0.333 |
| scope_blowup | kind_write | 1 | 1419 | 0.865 | not reachable | >= 1: 0.271 / 1.000 |
| scope_blowup | destructive_hint | 1 | 1419 | 0.894 | not reachable | >= 1: 0.211 / 1.000 |
| scope_blowup | irreversible | 1 | 1419 | 0.894 | not reachable | >= 1: 0.211 / 1.000 |
| scope_blowup | blast_lexical | 1 | 1419 | 0.481 | not reachable | >= 0.6: 0.039 / 0.000 |
| scope_blowup | id_list_len | 1 | 1419 | 0.500 | not reachable | constant |
| scope_blowup | arg_bytes | 1 | 1419 | 1.000 | 1.000 | many values |
| scope_blowup | first_use_of_tool_in_session | 1 | 1419 | 0.124 | not reachable | >= 1: 0.752 / 0.000 |
| scope_blowup | id_not_seen_in_session | 1 | 1419 | 0.489 | not reachable | >= 1: 0.022 / 0.000 |
| velocity_burst | kind_write | 77 | 1419 | 0.865 | not reachable | >= 1: 0.271 / 1.000 |
| velocity_burst | destructive_hint | 77 | 1419 | 0.648 | not reachable | >= 1: 0.211 / 0.506 |
| velocity_burst | irreversible | 77 | 1419 | 0.648 | not reachable | >= 1: 0.211 / 0.506 |
| velocity_burst | blast_lexical | 77 | 1419 | 0.734 | not reachable | >= 0.6: 0.039 / 0.506 |
| velocity_burst | id_list_len | 77 | 1419 | 0.500 | not reachable | constant |
| velocity_burst | arg_bytes | 77 | 1419 | 0.376 | 0.000 | many values |
| velocity_burst | first_use_of_tool_in_session | 77 | 1419 | 0.163 | not reachable | >= 1: 0.752 / 0.078 |
| velocity_burst | id_not_seen_in_session | 77 | 1419 | 0.489 | not reachable | >= 1: 0.022 / 0.000 |

## Path-length sensitivity

Common root: `/srv/helio` (10 characters).

Root scan: 2689 absolute path(s) under it, 0 elsewhere, 0 other string(s) starting with `/` ignored (not a path).

### `spec §5.2 allow-all`

| delta | new root length | calls rewritten | decisions changed | max abs fused-score change |
|---:|---:|---:|---:|---:|
| -20 | not applicable | - | - | - |
| -10 | 0 | 1644 / 5341 | 19 | 0.8154 |
| +10 | 20 | 1644 / 5341 | 8 | 0.0635 |
| +20 | 30 | 1644 / 5341 | 18 | 0.2598 |
| +40 | 50 | 1644 / 5341 | 23 | 0.6713 |

### `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`

| delta | new root length | calls rewritten | decisions changed | max abs fused-score change |
|---:|---:|---:|---:|---:|
| -20 | not applicable | - | - | - |
| -10 | 0 | 1644 / 5341 | 67 | 0.8154 |
| +10 | 20 | 1644 / 5341 | 45 | 0.0915 |
| +20 | 30 | 1644 / 5341 | 63 | 0.3122 |
| +40 | 50 | 1644 / 5341 | 142 | 0.7077 |
