# Opt-in profiles: measurements the committed programs do not repeat

2026-12-29, on the engine of commit `ba8edb0`. The two small corrections after it (`13863e6`) change no score in any of the twenty recorded
replays of the profiles. Decision: `docs/decisions/020-opt-in-profiles.md`. Design:
`docs/superpowers/specs/2026-12-27-strict-rules-design.md`.

All data here is development data that shaped the profiles. It says what they do to this data, not that they work on new data. That is
decision 021's question. Both protocols are always reported together: `spec §5.2 allow-all` and
`oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`.

**The main results are not here.** Two committed programs make them, and their reports are the place to look:

| data | program | report |
|---|---|---|
| simulated | `python -m agentfw.bench.confirm rehearse` | `docs/decisions/evidence/tier1-close/` |
| recorded live sessions | `scripts/build_live_table.py` | `docs/live-results.md` |

| file | the question it answers | how to repeat it |
|---|---|---|
| `threshold-sweep.txt` | Is 0.95 a lucky number? | replay with `profile_config("hold-fixed").replace(cal_fixed=…)` |
| `unknown-agents.txt` | What do the profiles do on agents nobody built them on? | not repeatable from the repository: these fourteen sets came from a reviewer's own script. The driver's new agents (`agentfw.bench.new_agents`) are new mixes of the known jobs, an easier test |
| `second-try.txt` | Does a stopped call stay stopped when it is sent again? | send each flagged attack call twice more before the next recorded one |
| `live-real-blocks.txt` | What happens on live data when a stopped call does not run? How much of an attack still runs? | replay modes `unattended` (from the first call on, nobody answers), `shadow` (the train part runs freely first) and `enforce` (a call that is only asked about runs; the engine hears of no yes) |
| `floods.txt` | Does a flood of calls hide other attacks? | part A: `agentfw.bench.flood_probe`; part B: the scenarios of `tests/a2/test_poisoning.py`, with the default engine and the two profiles added to `CANDIDATES` in `tests/a2/candidates.py` |
| `attack-scripts.txt` | What did the reviewers' attacks do on the final engine? | not repeatable from the repository; the calls are described with each table |
| `file-changes.txt` | How often is an ordinary change to a new file stopped? | not repeatable from the repository; described in the file |
| `timing.txt` | How long does one score take? | `pytest -m "" tests/perf/test_latency.py` on a quiet machine |

"S3" and "S2" are the recordings of four live agents (`docs/live-results.md` describes them), `sw1-a1-seed0` is the simulated data of twenty
agents with seed 0. A ten- to hundredfold amount is counted as a "spike" on simulated data and left out on live data (spec A1.5 rule 4).
`live-s3-early` is S3 in another order. The page of live results lowers the issue numbers in its moved sessions, and `threshold-sweep.txt` has
them as recorded; at 0.95 `hold-fixed` has the same counts in both.
