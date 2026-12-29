# The one-time read of decision 021: protocol and rehearsals

| file | what it is |
|---|---|
| `protocol.json` | what the read computes, on which seeds, and which profiles are judged, in order. `code` is the git tree of `agentfw/` it was frozen with. The driver refuses to read with any other |
| `rehearsal-0-new-100.md`, `.json` | the whole protocol on seed 0, which guided every choice, and one draw of ten new agents |
| `rehearsal-150-151-152-new-153-154-155-156-157-158-159-160-161-162.md`, `.json` | the whole protocol on three seeds and ten draws that nobody had generated before |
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

## Do it again

The first took 15 minutes and 4 GB of disk, the second 41 minutes and 11 GB, on a laptop with 14 cores and 26 GB of memory, four replays at a time:

```bash
python -m agentfw.bench.confirm rehearse --protocol docs/decisions/evidence/tier1-close/protocol.json --data <folder outside git> --workers 4 \
  --seeds 150 151 152 --new-agents 153 154 155 156 157 158 159 160 161 162
python -m agentfw.bench.confirm report --results docs/decisions/evidence/tier1-close/<name>.json   # writes the text again, computes nothing
```

Seeds 1 to 99 are refused by `rehearse`. The read itself needs two flags of its own and is described in
`docs/decisions/021-confirmation-read.md`.
