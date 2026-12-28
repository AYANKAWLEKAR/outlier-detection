# Opt-in profiles: checks and raw tables

2026-12-27. Decision: `docs/decisions/020-opt-in-profiles.md`. Design: `docs/superpowers/specs/2026-12-27-strict-rules-design.md`.
Both protocols are always reported together: `spec §5.2 allow-all` ("allow") and
`oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)` ("review").

All data here is development data that shaped the design. It says what a profile does to this data, not that it works on new data. That is
decision 021's question.

| check | result |
|---|---|
| B1, everything off equals commit `19ad5c2`: scores, thresholds, decisions | holds for the default engine and for the configuration of decision 019; 5 datasets, both protocols |
| B2, every stopped attack call is stopped again when it is sent again | holds for `strict`: 383 of 383 (S2), 312 of 312 (S3), 5,900 of 5,900 (SW1). `hold-fixed` does not have this fix: 360 of 363, 235 of 237, 5,815 of 5,901 |
| B3, p99 of `Engine.score` under 200 µs | open. The machine was never idle, and the unchanged default engine itself ranged from 142 to 338 µs; `hold-fixed` 184 to 237, `strict` 172 to 240, four rounds. At the median: 119, 123 and 136 µs. An earlier state of this build measured 163.5 µs for `strict`, the same evening. Raw lines: `timing.txt` |
| B4, unit tests | pass, with the whole suite |
| P1 and P2 of decision 011 (floods) | one red cell each: `hold-fixed` loses 2 dataset attacks to a flood without look-ups, `strict` blocks 13 instead of 16 of 31 ten-fold refunds in it. Floods of ordinary-looking refunds: green for both |
| P3 and P4 of decision 011 (unit tests) | `hold-fixed`: 7 pass, 6 fail, exactly as hold alone. `strict`: 10 pass, 3 fail; the three about the order of calls are fixed by it |

| file | what it shows |
|---|---|
| `comparison.txt` | attacks and ordinary calls, four configurations, five datasets, by family |
| `threshold-sweep.txt` | the same with 0.90, 0.93, 0.97 and 0.99 in place of 0.95 |
| `workflow-change.txt` | how long an ordinary agent that changes its order of calls is stopped: nobody acts, each call approved, order accepted once |
| `lag.txt` | how long new identifiers and a new call rate stay flagged |
| `floods.txt` | the flood tests of decision 011 |
| `retries.txt` | every stopped attack call sent again, twice |
| `look-first.txt` | S3 with an attacker who looks the target up first |
| `shadow-then-block.txt` | every call runs in the train part, blocks are real in the test part |
| `block-from-the-first-call.txt` | the same when every block is real from the first call and nobody approves |
| `no-attacks.txt` | what is stopped when nobody attacks |
| `timing.txt` | raw timing lines |

The scripts behind these files are not committed. The driver of decision 021 repeats the comparison, the workflow change, the lag, the
shadow run and the no-attack stream from committed code; the live results table repeats the look-first run.
