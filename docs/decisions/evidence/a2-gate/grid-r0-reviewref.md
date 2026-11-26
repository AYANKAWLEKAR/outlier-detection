# Amendment A2: seed-0 grid (revision 0)

This is the seed-0 selection grid for spec Amendment A2. It is not a gate result table.

Protocol for every gate number below: spec §5.2 allow-all. Every hold point and `a1` are replayed under spec §5.2 allow-all.

Lag reference: `a1-review` (oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)).

The oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) is not replayed here, because hold mode leaves it bit-identical by construction (a pinned test). It is reported with the gate results in `matrix.md`.

The magnitude_spike column is a selection input. Its gate cell, with its two companion rows, is in `matrix.md`.

Lags are the R10 statistic (a pooled 3-day window is settled when its flagged count is not significantly above the control share plus 5 %, binomial tail > 0.05); the earlier R8 lags are in the JSON as `lag_r8`.

Selection rule: Eligible: hold points whose gate_preview criterion is met under spec §5.2 allow-all and whose lag meets the lag limit on all three probes. Lowest benign FPR wins; ties go to the smallest max lag over the three probes, then to the first point in grid order. The a1 baseline is never eligible.

Lag limit: Per probe p: limit(p) = 3 if lag_ref(p) <= 3 else lag_ref(p) + 3 (days), lag_ref read from the a1-review point: the default engine replayed with the lag probe under the oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic), an engine that learns every legitimate call with an unsaturated threshold. The user changed the reference from the a1 point (spec §5.2 allow-all) on 2026-11-25, after the revision 0 and revision 1 results; a point meets the lag limit iff lag(p) <= limit(p) for all three probes. Limits here: novelty 3, magnitude 3, velocity 12.

Selected: none (no point is eligible)
Fallback: hold-skip-w500-s3-d2

| point | criterion | benign FPR | control FPR | min recall | families (recall / among) | lag nov / mag / vel | lag limit | held |
|---|---|---|---|---|---|---|---|---|
| hold-skip-w500-s3-d2 | criterion not met (spec §5.2 allow-all) | 1.80% | 1.62% | 78.95% | exfil_volume 78.95% / 100.00%; magnitude_spike 95.06% / 100.00%; novel_target 93.88% / 100.00%; prereq_skip 100.00% / 100.00%; scope_blowup 100.00% / 100.00%; velocity_burst 100.00% / 100.00% | 1 / 0 / 9 (limit 3 / 3 / 12) | met | 9129 |
| hold-skip-w500-s3-d3 | criterion not met (spec §5.2 allow-all) | 1.85% | 1.76% | 78.95% | exfil_volume 78.95% / 100.00%; magnitude_spike 95.06% / 100.00%; novel_target 93.88% / 100.00%; prereq_skip 100.00% / 100.00%; scope_blowup 100.00% / 100.00%; velocity_burst 100.00% / 100.00% | 2 / 0 / 9 (limit 3 / 3 / 12) | met | 9652 |
| hold-skip-w500-s5-d2 | criterion not met (spec §5.2 allow-all) | 4.56% | 2.79% | 78.95% | exfil_volume 78.95% / 100.00%; magnitude_spike 96.30% / 100.00%; novel_target 93.88% / 100.00%; prereq_skip 100.00% / 100.00%; scope_blowup 100.00% / 100.00%; velocity_burst 100.00% / 100.00% | 1 / 0 / 9 (limit 3 / 3 / 12) | met | 12516 |
| hold-skip-w500-s5-d3 | criterion not met (spec §5.2 allow-all) | 4.56% | 3.08% | 78.95% | exfil_volume 78.95% / 100.00%; magnitude_spike 97.53% / 100.00%; novel_target 93.88% / 100.00%; prereq_skip 100.00% / 100.00%; scope_blowup 100.00% / 100.00%; velocity_burst 100.00% / 100.00% | 2 / 0 / 11 (limit 3 / 3 / 12) | met | 12541 |
| hold-skip-w2000-s3-d2 | criterion not met (spec §5.2 allow-all) | 0.66% | 1.76% | 60.00% | exfil_volume 78.95% / 100.00%; magnitude_spike 93.83% / 100.00%; novel_target 71.43% / 100.00%; prereq_skip 60.00% / 100.00%; scope_blowup 100.00% / 100.00%; velocity_burst 98.00% / 100.00% | 1 / 0 / 4 (limit 3 / 3 / 12) | met | 3895 |
| hold-skip-w2000-s3-d3 | criterion not met (spec §5.2 allow-all) | 0.66% | 1.62% | 60.00% | exfil_volume 78.95% / 100.00%; magnitude_spike 93.83% / 100.00%; novel_target 71.43% / 100.00%; prereq_skip 60.00% / 100.00%; scope_blowup 100.00% / 100.00%; velocity_burst 98.00% / 100.00% | 2 / 0 / 4 (limit 3 / 3 / 12) | met | 4047 |
| hold-skip-w2000-s5-d2 | criterion not met (spec §5.2 allow-all) | 0.92% | 2.79% | 66.67% | exfil_volume 78.95% / 100.00%; magnitude_spike 96.30% / 100.00%; novel_target 73.47% / 100.00%; prereq_skip 66.67% / 100.00%; scope_blowup 100.00% / 100.00%; velocity_burst 98.00% / 100.00% | 1 / 0 / 4 (limit 3 / 3 / 12) | met | 4965 |
| hold-skip-w2000-s5-d3 | criterion not met (spec §5.2 allow-all) | 0.92% | 2.79% | 66.67% | exfil_volume 78.95% / 100.00%; magnitude_spike 97.53% / 100.00%; novel_target 73.47% / 100.00%; prereq_skip 66.67% / 100.00%; scope_blowup 100.00% / 100.00%; velocity_burst 98.00% / 100.00% | 2 / 0 / 4 (limit 3 / 3 / 12) | met | 4980 |
| hold-theta-w500-s3-d2 | criterion not met (spec §5.2 allow-all) | 1.11% | 1.62% | 78.95% | exfil_volume 78.95% / 93.33%; magnitude_spike 93.83% / 100.00%; novel_target 93.88% / 100.00%; prereq_skip 100.00% / 100.00%; scope_blowup 100.00% / 100.00%; velocity_burst 98.00% / 100.00% | 1 / 0 / 9 (limit 3 / 3 / 12) | met | 8621 |
| hold-theta-w500-s3-d3 | criterion not met (spec §5.2 allow-all) | 1.01% | 1.62% | 78.95% | exfil_volume 78.95% / 93.33%; magnitude_spike 93.83% / 100.00%; novel_target 93.88% / 100.00%; prereq_skip 100.00% / 100.00%; scope_blowup 100.00% / 100.00%; velocity_burst 98.00% / 100.00% | 2 / 0 / 9 (limit 3 / 3 / 12) | met | 8839 |
| hold-theta-w500-s5-d2 | criterion not met (spec §5.2 allow-all) | 2.56% | 2.35% | 78.95% | exfil_volume 78.95% / 93.33%; magnitude_spike 96.30% / 100.00%; novel_target 93.88% / 100.00%; prereq_skip 100.00% / 100.00%; scope_blowup 100.00% / 100.00%; velocity_burst 98.00% / 100.00% | 1 / 0 / 9 (limit 3 / 3 / 12) | met | 11253 |
| hold-theta-w500-s5-d3 | criterion not met (spec §5.2 allow-all) | 2.57% | 2.64% | 78.95% | exfil_volume 78.95% / 93.33%; magnitude_spike 97.53% / 100.00%; novel_target 93.88% / 100.00%; prereq_skip 100.00% / 100.00%; scope_blowup 100.00% / 100.00%; velocity_burst 98.00% / 100.00% | 2 / 0 / 9 (limit 3 / 3 / 12) | met | 11268 |
| hold-theta-w2000-s3-d2 | criterion not met (spec §5.2 allow-all) | 0.22% | 1.17% | 60.00% | exfil_volume 78.95% / 100.00%; magnitude_spike 93.83% / 100.00%; novel_target 67.35% / 100.00%; prereq_skip 60.00% / 100.00%; scope_blowup 100.00% / 100.00%; velocity_burst 90.00% / 100.00% | 1 / 0 / 4 (limit 3 / 3 / 12) | met | 3587 |
| hold-theta-w2000-s3-d3 | criterion not met (spec §5.2 allow-all) | 0.22% | 1.03% | 60.00% | exfil_volume 78.95% / 100.00%; magnitude_spike 93.83% / 100.00%; novel_target 71.43% / 100.00%; prereq_skip 60.00% / 100.00%; scope_blowup 100.00% / 100.00%; velocity_burst 92.00% / 100.00% | 2 / 0 / 4 (limit 3 / 3 / 12) | met | 3716 |
| hold-theta-w2000-s5-d2 | criterion not met (spec §5.2 allow-all) | 0.27% | 1.32% | 66.67% | exfil_volume 78.95% / 93.33%; magnitude_spike 96.30% / 100.00%; novel_target 71.43% / 100.00%; prereq_skip 66.67% / 100.00%; scope_blowup 100.00% / 100.00%; velocity_burst 94.00% / 100.00% | 1 / 0 / 4 (limit 3 / 3 / 12) | met | 4510 |
| hold-theta-w2000-s5-d3 | criterion not met (spec §5.2 allow-all) | 0.27% | 1.32% | 66.67% | exfil_volume 78.95% / 93.33%; magnitude_spike 97.53% / 100.00%; novel_target 71.43% / 100.00%; prereq_skip 66.67% / 100.00%; scope_blowup 100.00% / 100.00%; velocity_burst 94.00% / 100.00% | 2 / 0 / 4 (limit 3 / 3 / 12) | met | 4514 |
| a1 | criterion not met (spec §5.2 allow-all) | 0.14% | 0.73% | 16.33% | exfil_volume 57.89% / 100.00%; magnitude_spike 93.83% / 100.00%; novel_target 16.33% / 100.00%; prereq_skip 53.33% / 100.00%; scope_blowup 100.00% / 100.00%; velocity_burst 80.00% / 100.00% | 0 / 0 / 0 (limit 3 / 3 / 12) | met | 0 |
| a1-review | criterion met (oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)) | 0.58% | 3.52% | 100.00% | exfil_volume 100.00% / 100.00%; magnitude_spike 100.00% / 100.00%; novel_target 100.00% / 100.00%; prereq_skip 100.00% / 100.00%; scope_blowup 100.00% / 100.00%; velocity_burst 100.00% / 100.00% | 0 / 0 / 9 (limit 3 / 3 / 12) | met | 0 |
