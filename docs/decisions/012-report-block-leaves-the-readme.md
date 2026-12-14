# 012 — The report block and the gate table leave the README

Status: **decided by the user (2026-12-10).** Asked which side should give way, the README as
rewritten on 2026-12-09 or the spec sentence quoted below, the user chose: "Keep new README".

When this record was written (2026-12-10) the numbers 010 and 011 were taken by decision records
on two feature branches not yet merged into main (trajectory monitoring and Amendment A2).

## Context

Spec §5.6 says: "The README embeds the latest `report.md`." Until 2026-12-09 the README did: it
held the seed-0 dual-protocol gate table and, between the markers `<!-- report:start -->` and
`<!-- report:end -->`, the benchmark report of the leaderboard's `engine` run.

On 2026-12-09 the README was shortened. The table and the report moved, with their text unchanged,
into `docs/review-benchmark-details.md`, and the README kept the Tier-1 status in prose with a link
to that file. The move dropped the two markers, and the tests that pin the published numbers to
their sources still read the README, so `main` failed its own gate.

## Decision

1. **`docs/review-benchmark-details.md` is where the report block and the seed-0 dual-protocol
   table stand.** The README links to it and holds neither.
2. **This record supersedes the spec sentence above.** Read it as: the details file embeds the
   latest `report.md`, and the README links to the details file. The spec text itself is not
   edited here.
3. **Spec A1.5 binds both files as it bound the README.** The README is checked whole. The details
   file is checked above its report block, and the block itself as the README's block was.
4. **`python -m agentfw.bench.run --update-readme` rewrites the block in the details file.** The
   flag keeps its name. The README is not written by it any more.

## What changed with this record

- The two markers are back, in the details file, around the same report text.
- `agentfw/bench/report.py` names the file (`REPORT_DOC`), and `agentfw/bench/run.py` passes it to
  `update_readme`.
- `tests/bench/test_docs_numbers.py`: every check that read the table or the block in the README
  reads the details file, with the same assertions. The checks of wording that ran on the README
  still run on it, now on the whole file. See the next section for what is no longer asserted of
  the README.
- `tests/bench/test_report.py`: the end-to-end test of the flag expects the details file to be
  rewritten and the README to be left alone.
- `tests/acceptance/test_tier2_exit.py` looks for the start marker in the details file. That one
  assertion is no longer the wording of its task brief. The test is skipped until the live dataset
  exists, so the changed line has not been run.
- `docs/writeup.md` section 7 names the details file as the source of one number, where it named
  the README's report block.

## What is no longer asserted of the README

- That it quotes every seed-0 gate cell and the dataset hash. It quotes none. The details file is
  held to this instead.
- That it quotes at least one gate cell. If it gains one, the cell is still checked against
  `matrix.json`.
- That it holds eight dual-protocol table rows. The expected count for the README is now zero, so a
  gate table added to it fails the test until the count is changed on purpose.

New assertions: the README carries both protocol labels and the original-criterion label, links to
the details file, and holds no report marker; the details file links back to the README.

## Not changed

No number, table row, sentence of the report or sentence of the README changed. No engine code,
constant or acceptance threshold changed. Decision 008, the leaderboard and the evidence files are
untouched.

## Still owed

- A pointer in `docs/spec.md` §5.6 to this record. It is left out for now because an open branch
  pins the spec text before its own amendment by hash.
- The failure message of `tests/acceptance/test_tier1_exit.py` lists the documents to re-measure
  when a default changes and does not name the details file.
