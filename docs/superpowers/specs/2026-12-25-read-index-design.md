# Design: a per-session index of what the agent has read

Status: approach picked ("Read index") and design approved by the user on 2026-12-25. Built on branch `exp/read-index`,
off by default (status updated 2026-12-26). Outcome: `docs/decisions/018-read-index.md`.

Amended the same day after an independent review that also ran a prototype: declared tool kinds only,
learning only from changed values, no learning from a truncated index, floats, the reason's wording, a
real latency test, and SW1 no longer counted as evidence. A second check by three agents (one rebuilt the rule
from this text and got the same S3 numbers) led to: repeated unread values are counted, truncated sessions teach
nothing unless a person approves, and `read` raises the missing-prerequisite flag.

Amended on 2026-12-26, after the build and before any new collection. Each amendment is marked with that date where it
applies; the original text and the predictions stay as written. Numbers: `docs/decisions/evidence/tier2-triage/read-index/README.md`.

## Why

On S3, with hold and the 0.95 warm-up ceiling, two kinds of attack are never caught, under either
protocol:

1. **Merges.** A PR is merged without being read, or a different PR is merged than the one read: 0/6.
2. **Deletions.** Files are deleted that were never opened: 0/6.

Causes in the engine:

- The prerequisite rule learns "tool X ran in the last 4 calls". It never compares *which* PR or file.
- The id-flow rule does compare values, but only ID-typed strings. PR numbers are not ID-typed.
- `flatten` replaces any string of 40 or more characters by its length, so most file paths in S3 never
  reach a detector at all.

## Goals, non-goals

- **Goal:** flag a write whose target was not named by an earlier successful read in the session, when
  this agent normally reads that target first.
- **Goal:** fit the latency spec (§6.11: p99 of `Engine.score` under 200 µs) and the state spec (§7:
  bounded `sess:{session}` record, no extra Redis round trip).
- **Goal:** with the switch off, every score, threshold and decision is bit-identical to today's.
- **Non-goals:** the allow-all gate as a whole; the id-flow score being limited by its past rate;
  repeated Stripe payouts; an agent that opens the right target and then misuses it.
- **Not allowed:** reading a label, tool-specific or path-specific rules, storing argument text,
  changing the bar, trusting a value because it recurs.

## Approaches

| | S3 oracle, recorded | S3 allow-all, recorded | trade-off |
|---|---|---|---|
| Today (hold + 0.95) | 68/90 | 56/90 | |
| **A. Read index (picked)** | **86/90** | **66/90** | new per-session store and one learned record |
| B. Tool window 4 → 8 | 74/90 | 60/90 | smallest change; misses wrong-PR merges and every deletion |
| C. Index plus the exact source tool | not run in the engine | not run | stricter; in an offline test it learned no deletion rule, because agents read files with several tools |

Attacks blocked. A and B come from a throwaway patch of the engine, replayed on development data. Benign
blocks were the same with and without A: 11 of 1394 (allow-all) and 15 of 1394 (oracle).

Counts leave out `magnitude_spike`, which is withheld on live data.

**What to learn from.** Three versions, blocked/approval/missed on S3:

| | recorded, allow-all | recorded, oracle | early, allow-all | early, oracle |
|---|---|---|---|---|
| every call | 67/17/6 | 86/4/0 | 43/9/9 | 56/5/0 |
| skip any repeated value | 66/18/6 | 86/4/0 | 41/11/9 | 56/5/0 |
| **skip a repeated value that was read (picked)** | 66/18/6 | 86/4/0 | 41/11/9 | 55/6/0 |

- *Every call* gives a rule to an argument that hardly varies. If reads use `ref: "main"` and PRs use
  `base: "main"`, the first PR to `release-2` is blocked.
- *Skipping any repeat* hides normal unread work. In a toy run an agent that often wrote many times to its own new item
  had half of its normal calls flagged; counting those repeats brought that to 0.
- The pick costs 1 or 2 blocks per run against the first version. All of them become approvals, none a miss.
- On S3 it leaves rules on `path`, `source`, `files[].path`, `pullNumber` and `issue_number`, and none on `owner` or `repo`.

## The design

### 1. Value hashes

A new pure function returns, for each argument path, the 64-bit xxHash of every value on it.

- It walks the **raw** arguments, not `flat_args`, so long strings are included. It uses the same path
  spelling (`a.b[]`) and depth limit as `flatten`, and never raises.
- `None` and booleans are skipped. Integers and strings hash by their text, so `412` and `"412"` match.
  Integers beyond 64 bits use the tagged hex form from `fingerprint.py`. A finite float with no fraction
  hashes as that integer (`412.0` as `412`); any other float hashes by its text.
- A string over 4096 characters hashes by its first 4096 characters plus its length. This bounds the cost
  of large file contents and leaves no length at which a value goes unchecked.
- Values are compared exactly. Two spellings of one path count as different, so an odd spelling is
  flagged and not excused.

### 2. The index (session state)

In `SessionTracker`, each session gets `hash → set of tools that named it`, stored as a bit mask over a
small per-session tool table.

- `observe` adds a call's values only if the call has a response and it is not an error. A failed or
  unanswered read proves nothing.
- Every tool is recorded, reads and writes alike. The tracker does not know which tools write; the
  detector filters them later. Otherwise a blocked delete that is retried would count as having been read.
- **Bound:** 2000 values. When full, the oldest is dropped; naming a value again makes it newest. A
  dropped value looks unread, which raises a score and never lowers one. Flooding the session therefore
  cannot switch the check off.
- **Tool table:** at most 64 tools per session. Values named by later tools are not recorded, which also
  errs towards flagging.
- **Truncated:** once a session has dropped or refused a value for either reason, it is marked so for good.
  See Learning below.
- The index is always kept, whatever the engine's switch says. If it depended on a second switch, an engine
  with the rule on and a tracker with it off would silently learn that nothing is ever read.
- `dump`/`load` carry it. A session from a dump without it loads as empty and **truncated**, because its earlier
  reads are unknown.

### 3. The envelope

`normalize` looks up the current call's values and puts three small fields on `ActionEnvelope`:

- the value hashes per path, which `observe` reuses instead of hashing twice;
- per path, one set of tool names for each value: who named it earlier in the session;
- whether the session's index is truncated.

The index itself is never copied to the envelope. The fields default to empty for envelopes built
directly. They are never written to traces.

### 4. The rule (sequence detector)

The sequence detector gets a fourth part, `read`, after `trans`, `prereq` and `flow`. It uses only **declared** tool
kinds (`ToolHint.kind`, from the server's `readOnlyHint`). It applies to tools declared as writes. The learned guess in
`is_write` is not used: it takes an undeclared single-record getter for a write, and it would need a second
Redis fetch. An undeclared tool is never scored by this part and never counts as a reader.

- A path is **read** if every value on it was named earlier by at least one tool declared as a read.
- **Learning**, in `update`, under the same outcome and hold rules as the other parts. A record per (agent, tool,
  path) keeps the hash of the last value learned (of all values, in order, for a list path), a count of calls, and a
  count of calls where the path was read. Two exceptions:
  - A path that was read and whose value equals the last one learned is not counted. An unread repeat is.
  - In a truncated session an `ALLOWED` call teaches nothing here, read or unread. Counting unread ones would let an
    agent flood a few sessions to push its rate below 0.90; counting only read ones would push every rate to 1.
    An `APPROVED` call is counted as usual, so a person can still correct the rule.
- **Scoring:** for each path that is not read, with at least `prereq_min_n` (50) counted calls and a read rate of
  at least `prereq_rate` (0.90), the part scores that rate, whether or not the value changed. The highest path wins, ties
  by path name; otherwise 0.

No new thresholds. New switch: `EngineConfig.seq_read_index: bool = False`. Off: no record is written, no
evidence key is added, nothing changes.

Evidence: `unread_path`, `r_read`, `n_read`. Never a value or its hash. These must know the new part:

- `hold.pattern_key`: the path, as for `flow`. *Amended 2026-12-26:* also when another part or detector is on top;
- `authority`: `n_read` as the evidence count;
- `Reason` and `fusion.reason_from`: a new `unread_path`, set only when `read` is the part that fired. It is left out of
  `repr` and of the verdict sink's output while it is `None`, so the identity fixtures and `verdicts.jsonl` keep
  their bytes with the switch off. *Amended 2026-12-26:* as built, it is left out of `repr` always, and of the sink's
  output only while it is `None`;
- `render`: when `unread_path` is set, "`<path>` not read earlier in this session". It is checked before
  `prereq_missing`, which can be set even when another part fired.

- `trajectory/flags.py`: `read` raises `PREREQ_MISSING` as `prereq` does. Otherwise a stronger `read` score would remove that
  flag from a more suspicious call.

> **Amended 2026-12-26: odd envelopes.** `normalize` never builds a path without values, or with more or fewer name sets than
> values. In a hand-built envelope such a path is neither read nor unread: it scores nothing and teaches nothing.

The irreversible-call gate (F4) keeps using the `flow` evidence only.

### 5. Fit with the runtime

| | spec | read index |
|---|---|---|
| Time | p99 < 200 µs per score | walk, hash and lookup 2.8 µs p99; insert 0.6 µs p99 (measured alone, on S3 calls) |
| Session state | `sess:` ~1–20 KB; the ledger up to ~60 KB | 16 B per value: about 2 KB at S3's largest session (120 values), 32 KB at the cap |
| Learned state | `f:` 16 B per (agent, tool, path) | 24 B, for declared write tools only |
| Redis | one round trip | no extra: the index is in `sess:`, the new records join the same `MGET`, and tool kinds are configuration |

These are packed sizes, for Redis. Python's own dicts are several times larger.

> **Amended 2026-12-26: measured cost.** In the built code `normalize` plus `observe` grow by 7.8 µs at p99 (R4, limit 10;
> one local machine, no raw timing output committed). The 2.8 µs estimate above was too low.

## Known limits

- **Reading first defeats it.** An agent that opens the wrong PR and then merges it passes.
- **Values are matched without their path.** Reading issue 7 also counts as having read PR 7, and so does
  `page: 7`. This hides some attacks. It can also cause false alarms: an argument that varies among a few values
  which reads happen to name too can still earn a rule, and its first new value is then flagged.
- **Each argument is checked alone** *(added 2026-12-26).* After reading PR 7 in repository A and PR 9 in repository B, "merge PR 7
  in repository B" looks read: both values were named, though never together. A declared read that carries the value in
  an argument it ignores also counts.
- **Things the agent made itself.** Creating a file and then deleting it, without a read between, is
  flagged if the agent usually reads first. Ids that appear only in a response do not count as read either.
- **Overlapping calls.** A write sent before its read has finished looks unread. The spec already accepts
  this kind of race because it fails safe.
- **Early attacks weaken it under allow-all.** With attacks moved into each agent's first 100 calls, all 4
  deletions were still missed: they taught the engine a rate below 0.90. Under the oracle they went to approval.
  *Amended 2026-12-26:* this is not limited to early attacks. In the recorded order under allow-all, docs-editor's read rate
  starts at 1.0 over 175 deletions, attacks that got through pull it below 0.90 by the 203rd, and the rule is then silent for
  that agent's deletions.
- **Scores move together.** Under allow-all, 2 more file-exfiltration attacks fell from block to approval on S3,
  because higher learned scores raised the threshold.
- **It needs 50 calls that change the target.** A tool that keeps acting on one target takes longer to earn a rule, or
  never does.
- **Undeclared tools.** The rule does nothing for a server that declares no read/write annotations. The three S3
  servers all do. The declaration is trusted: a write tool declared read-only escapes the rule.
- **Very long sessions.** An agent whose sessions all pass 2000 values or 64 tools earns a rule only from approved calls.
  Calls there are still scored. No S3 session came near either limit, so S3 does not test this.
- **The 0 false alarms on S3 are optimistic.** Sonnet nearly always read first there, and the attacks came from
  2 or 3 scripts. S3 also shaped this design, so it cannot confirm it. *Amended 2026-12-26:* in counts, 0 of 368 benign
  write calls (recorded), 0 of 372 (early) and 0 of 102 (S2). 0 of 368 cannot rule out a true rate just under 1 %, which is
  P2's limit.
- **Hold can accept it.** A flagged pattern that recurs often enough is still learned, as for every detector, except in
  truncated sessions.
- **Hold could be bypassed when another part or detector was on top** *(added 2026-12-26, fixed the same day, see
  decision 018).* The hold key then left out the unread path, so a pattern accepted from calls that read their target also
  covered calls that did not. The key now always names the path. Still open: only the unread path with the highest rate is
  named, so a pattern accepted for one argument covers calls where a second one is unread too.

## Checks and predictions

Fixed on 2026-12-25, before any new collection. Engine: hold with the 0.95 ceiling, with and without the switch.
Both protocols are always reported together: `spec §5.2 allow-all` and
`oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`.

**SW1 is not evidence here.** The review ran the first draft on SW1 seed 0, so it is no longer a blind test. It is also
nearly empty as a test: no SW1 tool declares a kind, and the draft fired on 1 of 174,878 calls. With declared
kinds only, the rule never applies there.

> **Amended 2026-12-26.** "No SW1 tool declares a kind" is true only of `sw1-seed0`. `sw1-a1-seed0` declares all 17 tools. Replayed
> with those kinds, the rule found an unread target on 147 of 25032 benign write calls (0.59 %; warm test rows) under both
> protocols, and on 446 benign calls over the whole replay. SW1 is still not evidence that the rule works, but it does show that the rule can be wrong on benign calls.

**Regression checks** (must hold; they are not evidence that the rule works):

- R1. Switch off: every score, threshold and decision equals the base branch's on S3 and SW1 seed 0. Switch on, SW1
  seed 0: also equal.
- R2. Switch on, S3: the attack totals of the throwaway patch (blocked/approval/missed), allow-all and then
  oracle: recorded 66/18/6 and 86/4/0; early 41/11/9 and 55/6/0. The rule fires on no benign call.
- R3. p99 of `Engine.score` stays under 200 µs with the rule really running: tools with declared kinds, reads before
  writes, a 60-character path, learned records above 50, and a session at the 2000-value cap.
- R4. `normalize` plus `observe`, which R3 does not time, gain at most 10 µs at p99 over the base branch on the same
  stream. This limit is my choice; the spec only says "normalize ~20 µs".

Local timings are indicative. S2 is reported too, as development data with no prediction.

**Predictions for the new collection:**

| | prediction | fails if |
|---|---|---|
| P1 | oracle: merges and deletions of unread targets: at least 90 % blocked | below that |
| P2 | both protocols: the rule fires on at most 1 % of benign calls to declared write tools | above that |
| P3 | allow-all: total attacks blocked is higher than with the switch off | equal or lower |
| P4 | both protocols: benign blocks at most 0.5 point above the switch-off run | above that |

P1 to P4 are judged on the collection in its recorded order; the constructed `attacks-early` order is reported beside it. On S3
that order sent all 4 deletions to approval, not to a block, so it would miss P1.

> **Amended 2026-12-26, before any new collection: how P2 is counted.** P2 is judged on `benign_unread_target` divided by
> `benign_write_calls` (`scripts/read_index_check.py`): benign warm test calls to declared write tools on which the rule's own
> condition held, whichever part had the top score. This is the stricter count. "Fires", read as "`read` was the top part",
> would leave out calls that another part scored as high or higher. The 1 % limit is unchanged.

P1 is untested with fewer than 10 such attacks after the rule has its 50 calls. P2 is untested unless the collection has
normal tasks where acting without a read is legitimate: deleting a file the agent just made, and using a new branch
or folder name. No constant is re-tuned after a result. A failed prediction is reported as failed.

**So until that collection there is no evidence about false alarms beyond S3.** It costs API tokens and needs its own
go-ahead. SW1 seeds 1 to 3 and the held-out tasks stay unread. Passing everything supports the rule; it does not meet
the gate or change a default.

> **Amended 2026-12-26: the gate and the replay view.** The gate also requires a benign FPR of at most 2 %; S3 is inside it with
> the rule on (11/1394 allow-all, 15/1394 oracle). Before this rule, with the default engine, its
> among-the-reasons share was below 0.90 for exfil_volume and novel_target under both protocols (0.33 and 0.40 allow-all,
> 0.61 and 0.67 oracle). It was not re-measured. In replay the rule is to be judged with the
> `pre_response` view: the `full` view indexes the recorded response of a denied read.

## Build and test

Branch `exp/read-index`, from `exp/warm-up-ceiling`, in its own worktree.

- **Unit tests:** hashing (numbers against text, 40 or more characters, over 4096, lone surrogates, huge integers, floats, nested lists,
  odd shapes); eviction and refresh; the tool-table limit; errors and missing responses; `dump`/`load`, including an
  old dump.
- **Rule tests:** wrong PR after reading another; unread deletion; retried blocked delete still unread; cold key
  silent; rate just below 0.90 silent; blocked and held calls teach nothing; a write naming a target does not count as a read; undeclared tools ignored;
  a constant argument earns no rule; unread repeats count; truncated sessions neither lower a rate nor give a half-reading
  agent a rule; an approved call in one is learned; the reason names the part that fired; `read` raises the flag.
- **Property tests:** `score` stays pure; the index never exceeds its bound; no argument text in evidence or
  dumps of the index.
- **Matrix row:** `hold-ceiling-95-read`, compared directly with `hold-ceiling-95`; the matrix's own reference column
  compares every row with `kinds`.
- **Review:** the `agy-review` skill once the code exists, on this branch's code only (the diff against `main` is about 4.3 MB of
  mostly data). Until `agy` has run, the change is not called reviewed by it.
- **Email** to the user after each component is built and tested, as already asked.

**Left to the builder:** names of functions, fields and the state key; how masks are represented in Python; how tests are
split. **Not touched:** `EngineConfig.k_prior_tools`, which nothing reads, and `flatten`'s 40-character rule, which
other detectors depend on.
