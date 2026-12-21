# Triage iteration NN: <one-line title>

Copy this file to `iter-NN.md` for each triage iteration. Fill every heading; write "none" rather
than deleting one. Protocol labels are always the fixed strings `spec §5.2 allow-all` and
`oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`, shown
together; a pass under the reviewer is never called the gate being met.

## Hypothesis

<What you expect to change, and why, in one or two sentences.>

## What prompted it

<The instrument output that prompted this: file reference and the row or cell, e.g.
`sw1-seed0/decompose.md`, family `novel_target`, class `threshold`.>

## Change

<Switch name (default off) and where it is defined, or "measurement only".>

## Constants

<Each constant with its source (a spec section, a decision record, an earlier frozen value).
None may be taken from a signal-table threshold or a matrix cell.>

## Development data

<Dataset ids and their attack rates (as printed in the instrument headers). S1 and S2 are
development data; SW1 seed 0 is the selection seed.>

## Results under both protocols

<The matrix rows (both protocol tables) of the baseline and the change, same dataset, same score
view.>

## Latency

<The `Engine.score` latency rows with the load average beside each, labelled `not idle` when
load1 > 2.0. Diagnostic only; the spec §6.11 criterion is `tests/perf/test_latency.py`.>

## Confirmation data

<A collection frozen before this change. None exists yet.>

## What it does not show

<Limits: one seed, development data only, live-data cells not scored below 10 attacks, the
magnitude_spike cell withheld, etc.>

## Verdict

<Kept for further work / dropped / inconclusive, and why. Never "confirmed" on development
data.>

## Needs the user's approval?

<Yes when it adds a switch or a constant to the engine, or proposes a configuration as a
candidate; otherwise no.>
