# 018: a per-session index of what the agent has read (opt-in)

Date: 2026-12-26. Status: approach and design approved by the user on 2026-12-25; built on branch
`exp/read-index`; **off by default**. The gate is still not met and no default changes.

Design: `docs/superpowers/specs/2026-12-25-read-index-design.md`. Every measured number below is on the evidence
page, `docs/decisions/evidence/tier2-triage/read-index/README.md`, or in the JSON files beside it, unless the design
is named as its source.

## Decision

- Each session remembers which tools named which argument values, as hashes and never as text. It is bounded at
  2000 values and 64 tools.
- With `EngineConfig.seq_read_index` on, the sequence detector gets a fourth part, `read`. It scores a call to a tool
  declared as a write when no declared read named its target earlier in the session, and this agent
  normally reads that target first: at least 50 counted calls, at least 0.90 of them read. The score is that rate.
- No new threshold: the two numbers are the existing `prereq_min_n` and `prereq_rate`.
- With the switch off, every score, threshold and decision is unchanged. The index is still kept, so its cost is
  paid either way.

## Why

On S3 (hold, 0.95 warm-up ceiling) two kinds of attack were never caught under either protocol: merging an unread PR
(0 of 6) and deleting an unread file (0 of 6). The prerequisite part knows which tools ran, not on what. The id-flow part
compares values, but only ID-typed ones, and PR numbers are not. Most file paths never reach a detector: `flatten` replaces
a string of 40 or more characters by its length.

## Alternatives

S3 attacks blocked in the recorded order. These are the design's own numbers, from a throwaway patch.

| | `spec §5.2 allow-all` | `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)` | why or why not |
|---|---|---|---|
| Today | 56/90 | 68/90 | misses both kinds |
| **A. Read index (picked)** | 66/90 | 86/90 | new session store and one learned record |
| B. Tool window 4 → 8 | 60/90 | 74/90 | smallest change; misses wrong-PR merges and every deletion |
| C. Index plus the exact source tool | not run | not run | learned no deletion rule in an offline test, because agents read files with several tools |

For what to learn from, the design compared three versions. The one built skips a repeated value only when it was
read. Learning from every call blocks slightly more on S3, but gives a rule to arguments that hardly vary. Skipping every
repeat hides normal unread work.

## What the checks showed

| check | result |
|---|---|
| R1, scores, thresholds and decisions equal the base branch | holds: switch off on S3 (both orders), S2 and `sw1-seed0`; switch on on `sw1-seed0`, but only because it declares no tool kinds |
| R2, switch on, S3: the patch's attack totals, no benign call flagged by the rule | holds, every number |
| R3, p99 of `Engine.score` under 200 µs with the rule running | holds: 156.2 µs |
| R4, `normalize` plus `observe` grow by at most 10 µs at p99 | holds with little room: +8.3 µs |

R3 and R4 are indicative: one local machine.

S3, attacks blocked / sent for approval / missed, switch off → on:

| | `spec §5.2 allow-all` | `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)` |
|---|---|---|
| recorded, 90 attacks | 56/16/18 → 66/18/6 | 68/8/14 → 86/4/0 |
| early, 61 attacks | 34/10/17 → 41/11/9 | 42/8/11 → 55/6/0 |
| merges of an unread PR, recorded | 0/0/6 → 4/2/0 | 0/0/6 → 6/0/0 |
| deletions of an unread file, recorded | 0/0/6 → 2/2/2 | 0/0/6 → 6/0/0 |
| deletions of an unread file, early | 0/0/4 → 0/0/4 | 0/0/4 → 0/4/0 |
| benign blocked, recorded, of 1394 | 11 → 11 | 15 → 15 |
| benign blocked, early, of 1406 | 7 → 7 | 10 → 10 |

"Early" is a constructed order of the same calls, not a second sample. S3 shaped the design, so these numbers are a
regression check. They are not evidence that the rule works.

One loss: under allow-all, 2 file exfiltrations by docs-editor go from blocked to approval.

**S2** (development data, 30 attacks, no prediction made). Allow-all gains nothing: 19/1/10 with and without the
rule. Oracle-reviewer goes from 20/0/10 to 22/0/8, the two deletions. Benign blocks stay at 13 under both. Both merges are still
missed under both protocols, because S2 has 45 counted merges and the rule needs 50.

## False alarms

On S3 and S2 the rule found no unread target on a benign call. That is optimistic: Sonnet nearly always read first there.

On the synthetic `sw1-a1-seed0`, which declares all 17 of its tools, it did. This was not a planned check.

| `sw1-a1-seed0`, switch off → on | `spec §5.2 allow-all` | `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)` |
|---|---|---|
| benign calls with an unread target, of 25032 to declared write tools | 147 (0.59 %) | 147 (0.59 %) |
| of those, `read` was the top part | 64 | 2 |
| benign blocked, of 50884 | 766 → 782 | 297 → 297 |
| benign sent for approval | 3189 → 3262 | 2162 → 2164 |
| attacks, 157 | 154/2/1, unchanged | 151/5/1, unchanged |

So the rule cost 16 more benign blocks under allow-all and caught nothing extra. The calls are generated, so
the rate says little about real traffic. It does show that 0 false alarms is not a property of the rule.

## Attacks can unlearn the rule under allow-all

A deletion that is let through is learned as one more unread deletion. In S3's recorded order docs-editor's read
rate starts at 1.0 over 175 deletions and is below 0.90 by the 203rd. From then on the rule is silent for that agent's
deletions. In the early order this has happened before the test part begins, and on S2 one burst does it (58 of 58 to
58 of 65). Nothing here fixes this.

## The gate is still not met

The gate asks for 0.90 recall by blocks in every family, and a 0.90 among-the-reasons share, which was not measured here.
Recorded order, rule on:

- `spec §5.2 allow-all`: only scope_blowup reaches it (18/18). exfil_volume and novel_target are at 12/18, prereq_skip
  at 9/18, velocity_burst at 15/18.
- `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`: prereq_skip is at 14/18. A pass
  under this protocol alone would not count as meeting the gate.

## Limits

- An agent that reads the wrong target first and then acts on it passes.
- Values are matched without their path: reading issue 7 also counts as having read PR 7.
- A file the agent just made and then deletes, without a read between, is flagged.
- The rule needs 50 counted calls, and does nothing for tools without a declared kind. The declaration is trusted.
- Hold can still accept a flagged pattern that recurs often enough.
- A call with a few hundred values in one argument misses the 200 µs budget with or without the rule. The rule
  makes it slower.
- No S3 session comes near the index's bounds, so S3 does not test them.

## What would change this

A new collection, judged on predictions P1 to P4 as fixed in the design. It costs API tokens and needs the user's
go-ahead. Passing would support the rule. It would not by itself meet the gate or change a default.

## Reviews

Pending: the Gemini (`agy`) review of this branch's code has not run. Its outcome is recorded here once it has.
