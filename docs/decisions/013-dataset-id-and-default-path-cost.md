# 013 — The published dataset id, and the default path's cost after the merge

Status: **decided by the user (2026-12-12).** Two questions were left open when trajectory
monitoring and Amendment A2 were merged onto one branch. Asked which dataset id is published,
the user answered: "use the commited docs". Told what the trajectory code costs the default
path, the user answered: "path cost is acceptable".

## 1. Which id a dataset is published under

### Context

Since trajectory monitoring the generator writes two more fields into `traces.jsonl`: a
session's first call carries `task_ids`, and a response's meta carries its fingerprint `fp`. The
calls themselves did not change. For `sw1_config(0)`:

| what is hashed | sha256 (first 12) |
|---|---|
| `traces.jsonl` as the generator writes it now | `c497aa4fbbef` |
| the same file without `task_ids` and `response_meta.fp` | `a455b10c705d` |
| `traces.jsonl` as written before the two fields existed | `a455b10c705d` |

The committed documents (README, leaderboard, writeup, decision 008, decision 011,
`docs/decisions/evidence/a1-gate/matrix.json`, the A2 evidence) name SW1 seed 0 as
`a455b10c705d`. Reports, the leaderboard script and the evidence scripts recorded the sha of the
file as written, so a rebuild from a regenerated dataset would have printed `c497aa4fbbef` beside
numbers that did not move.

### Decision

The committed documents stand. A dataset is published under the sha256 of its traces without
`task_ids` and `response_meta.fp`:

- `agentfw.bench.dataset.dataset_id` computes it
  (`agentfw.synth.generate.pre_trajectory_traces_sha`). For a dataset written before the two
  fields existed it is the file's own sha256. A packaged (recorded) dataset, or a directory
  without `traces.jsonl`, is named by the sha its manifest records.
- `meta.dataset_sha` of every report (`agentfw.bench.run`), the leaderboard script's dataset
  check (`scripts/build_leaderboard.py`) and the cells of the gate evidence
  (`docs/decisions/evidence/a1-gate/measure.py`, `docs/decisions/evidence/a2-gate/measure.py`,
  `docs/decisions/evidence/a2-gate/grid.py`) record that id.
- The dataset's `manifest.json` still records the sha256 of each file as written. That sha
  holds the two fields' bytes; the README names it for SW1 seed 0 (`c497aa4fbbef`), and the fast
  tests pin it for two small datasets (`tests/synth/test_generate.py`).

No committed number, table or evidence file changes.

### What is not changed

- The leaderboard header still reads "sha256 of traces.jsonl" after the id, as the committed
  `docs/leaderboard.md` has it. For a dataset written since trajectory monitoring that phrase is
  short for "of traces.jsonl without the two trajectory fields".
- `python -m agentfw.bench.trajectory` names its datasets by the sha of the file as written
  (`traces sha` in `docs/trajectory-benchmark.md`). Those datasets were first written with the
  two fields, and that benchmark reads them, so the committed ids there stand as they are.
- `labels.jsonl` is not part of the id, before or after. A dataset generated since the
  platform-independent uniform draws differs from one generated before them in the last digit
  of `strength` in 201 label rows of SW1 seed 0; label, family and attack id are equal in every
  row.

## 2. The default path's cost

### Context

With every trajectory switch off, the trajectory code still does work on each call: the
normalizer and the session tracker record ledger references, a call fingerprint and the recent
ring, and `Engine.score` builds a `TrajectoryInfo`. No score, threshold or decision changes:
the default engine's pinned results and the published score hashes are unchanged.

`Engine.score` latency of the default engine, 10,000 scored calls, each tree run alone on mains
power, three rounds (2026-12-10; budget: p99 below 200 µs):

| tree | p50, µs | p99, µs |
|---|---|---|
| Amendment A2 alone (no trajectory code) | 103.3, 104.5, 107.5 | 124.3, 126.1, 138.1 |
| trajectory monitoring alone | 116.5, 116.5, 115.3 | 141.1, 139.1, 136.6 |
| both merged | 116.1, 116.0, 115.6 | 143.4, 141.6, 138.8 |

The merge adds nothing to trajectory monitoring's own cost. That cost is about 12 µs at the
median against a tree without the trajectory code. The work the normalizer and the session
tracker do happens before `Engine.score` and is not in these figures.

### Decision

The cost is accepted. The default path is not changed to skip the trajectory bookkeeping.

### Still open

- The normalizer's and the session tracker's per-call work is outside what the latency tests
  measure.
- A default-engine replay of SW1 seed 0 logs "artifact ledger for session ... exceeded 2000
  exact entries" 18 times, although no enabled feature reads the ledger.
