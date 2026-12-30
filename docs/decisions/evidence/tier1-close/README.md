# The one-time read of decision 021: protocol, rehearsals, result

| file | what it is |
|---|---|
| `protocol.json` | what the read computes, on which seeds, and which profiles are judged, in order. `code` is the git tree of `agentfw/` it was frozen with. The driver refuses to read with any other |
| `rehearsal-0-new-100.md`, `.json` | the whole protocol on seed 0, which guided every choice, and one draw of ten new agents |
| `rehearsal-150-151-152-new-153-154-155-156-157-158-159-160-161-162.md`, `.json` | the whole protocol on three seeds and ten draws that nobody had generated before |
| `read-started.json` | the start of the read (commit, time, seeds), written before any of its data existed, and its end |
| `results.json` | every number of the read, the verdict, and a hash of the scores of each replay |
| `results.md` | the same as text, written by the driver from that file. To quote the result, take the paragraph in decision 021: the verdict here leaves out much of what has to stand beside it |
| `development-seeds.txt` | the profiles on seeds 0, 100, 101 and 102, on which the engine was changed: attacks per family, how long new behaviour stays flagged, and a dropped look-up under real blocks |

**A rehearsal is no evidence for the engine.** Seed 0 is the data the engine was built on. Seeds from 100 on are open: whoever finds a fault there may repair
it. The rehearsals show that the driver runs to its end, that its numbers equal the ones measured by other means, and what to expect.

## What they said

| | seed 0, one draw of new agents | seeds 150, 151, 152, ten draws |
|---|---|---|
| `hold-fixed`, then `strict`: spec A1.7 under both protocols | both meet it | both meet it on each of the three seeds |
| the default engine, with the reviewer | meets it | meets it on two of three seeds |
| the default engine, allow-all | does not | on none of the three |
| ordinary calls blocked, allow-all / reviewer: `hold-fixed` | 0.83 % / 0.57 % | 0.83 % / 0.54 % |
| the same: `strict` | 0.84 % / 0.61 % | 0.84 % / 0.63 % |
| limit for new ordinary behaviour (A6.3), both profiles | kept | kept, added up and on each seed by itself (on seed 150 a new call rate took 6 of the 9 days allowed there) |
| new agents, both profiles under both protocols | the draw meets it | 8 of the 8 draws that can, the spikes left out. Draws 153 and 154 happen to hold no skipped look-up, so nothing can meet it there |
| the same: the default engine, with the reviewer / allow-all | meets it / does not | 5 of 8 / 0 of 8 |

The counts per family are in the reports. Those on spikes stand there beside the two rows that spec A1.5 rule 4 asks for.

**What was changed after them.** Nothing in the engine, the data or the counting. The report of the second rehearsal did not say that two draws cannot
meet the criterion: a sentence and one column were added (`agentfw/bench/confirm_report.py`), its text was written again from its JSON with `report`, and
the first rehearsal was run again from the start with the final code. Every value came out as before. The two JSON files
therefore name different code: `f9a6d4eb8132` is `agentfw/` as the protocol pins it, `01f4769ba91d` the same but for that file. The commits in them were made in a
scratch copy, because the driver runs only from a commit that holds the protocol, and are not in this repository.

## The read

It ran once, on 29 December 2026 from 16:33 to 17:08 (UTC-5): 172 replays and 48 probes in 35 minutes. Nothing failed and nothing was started a second
time. Noted by hand, because no result file holds it: the laptop was the one described under "Do it again", five replays ran at a time, and the data
takes 11 GB. What came out is in `docs/decisions/021-confirmation-read.md` under "Result".

| commit | what it holds |
|---|---|
| `7729ba1` | the protocol and decision 021, before any of the data existed |
| `af945bd` | the start, committed while the read was at work |
| `72ed47e` | the result as it came out |

`agentfw/` is the same in all three, and it is the tree that the protocol names. The data and the score table of every replay are kept outside git, so a
later question needs no second read.

## How the result was checked

Nothing was replayed for it. The session that ran the read counted rules 1 to 4 again from the score tables and the labels, with a program that uses
nothing of this project. Three separate AI reviewers then did so with programs of their own, each alone: one the judged cells, one what is only
described, one whether the read kept its rules and whether its report claims too much. All 172 score tables have the hashes that `results.json` names,
and between the freeze and the result only `read-started.json`, `results.json` and `results.md` changed.

**The verdict stands: every count and every day that decides came out the same.** What the reviewers found beside it:

- **The verdict in `results.md` is too short to be quoted alone.** Its first sentence says neither "amended criterion" nor "opt-in" and names no seeds.
  The section is silent on the live data, new agents, real blocks, floods and the stream without attacks, and the report does not call speed open.
- **One column of `results.md` is not what its heading says.** The top-1 share of the spikes counts spikes of every size (D-027 has it so), while the
  recall beside it counts those of 10 to 100 times the usual. For these alone, seven values in the tables of the sensitivity data would be 0.01 or
  0.02 higher. No rule uses that column.
- **The days of a dropped look-up cannot be worked out from `results.json`.** They compare the changed calls with the agent's other calls of the same
  tool, and the file keeps only the count over all its tools. With that share taken from the main score tables, 62 of the 63 days come out as printed.
  They are not judged.
- **The simulator leaves a trace.** Exactly one call of each exfiltration, and no other call, lacks the fingerprint of its answer
  (`agentfw/synth/attacks.py`). No engine of the read looks at fingerprints. One that did would find these attacks for free.

Two more AI reviewers then read the README, `status.md`, decision 021 and the other changed documents against the result file and against the rules on
what may be said. They found no wrong number. What they found missing or hard to understand was added or rewritten.

Five more, who had not seen the texts before, then read them again: one as a newcomer, one for the numbers, one as a skeptic, two for the pages that
build on them. They worked out about 300 statements anew and found no wrong number in the README, `status.md` and decision 021. They listed 100 things
that were unclear, missing or said too strongly. The most important: on seed 6 the profiles miss the criterion under real blocks for a second reason
(2.3 % of the ordinary calls blocked), and the list of what got worse since the rehearsal was not complete. One sentence was false, in
`docs/writeup.md` and older than the read: it said that a deployment lies between the two protocols. All of this is corrected.

**Not checked:** the daily counts for new behaviour, the dropped look-up and the floods from the single calls, because no score table of those probes is
kept; that nobody had generated these seeds before, which no file can show; and speed.

## Do it again

The first took 15 minutes and 4 GB of disk, the second 41 minutes and 11 GB, on a laptop with 14 cores and 26 GB of memory, four replays at a time:

```bash
python -m agentfw.bench.confirm rehearse --protocol docs/decisions/evidence/tier1-close/protocol.json --data <folder outside git> --workers 4 \
  --seeds 150 151 152 --new-agents 153 154 155 156 157 158 159 160 161 162
python -m agentfw.bench.confirm report --results docs/decisions/evidence/tier1-close/<name>.json   # writes the text again, computes nothing
```

Seeds 1 to 99 are refused by `rehearse`. The read had two flags of its own. It is over: the driver refuses another while `results.json` is in the
history of the repository, and after a verdict nothing is computed again (decision 021).
