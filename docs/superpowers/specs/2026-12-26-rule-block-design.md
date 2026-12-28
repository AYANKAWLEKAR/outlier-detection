# Design: a clear rule break blocks on its own evidence

Date: 2026-12-26. Status: approach picked by the user ("Read and lookup only"). **Design approved by the user; built on
`exp/rule-block`, outcome in `docs/decisions/019-rule-block.md`.** Opt-in, off by default. It is step 1 of `2026-12-26-allow-all-next-steps.md`.

Labels: "allow-all" is `spec §5.2 allow-all`; "reviewer" is
`oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`.

## Why

Two rules of the sequence detector check the exact target of a write:

- **read** (Amendment A3): the target was not named by an earlier read in this session, and this agent normally reads it first;
- **lookup** (id flow, §6.6 c): an ID in the call was not seen earlier in this session, and normally it was.

Their score is how often the agent follows the rule, so it tops out near 0.98. The agent's threshold is a high quantile of
all its scores and can sit above that (0.97 to 0.99 for three of the four S3 agents under allow-all). A clear rule break therefore often lands just under the threshold and is sent for
approval. On S3 that is 10 of the 24 attacks not blocked under allow-all and all 4 under the reviewer.

## Goals, non-goals

- **Goal:** a break of a well-established read or lookup rule is a block.
- **Goal:** under allow-all and the reviewer, no score, threshold or learned state changes. Only the decision does, and what is
  reported about it.
- **Goal:** no new number.
- **Non-goal:** catching what is missed today. Every call this changes is already sent for approval. The 6 attacks missed on
  S3 stay missed.
- **Not allowed:** moving the approval band, counting approvals as blocks, reading a label.

## The rule

New field `EngineConfig.rule_block: bool = False`. When it is on and the band (§6.8) says `REQUIRE_APPROVAL`, the decision becomes
`BLOCK` if either holds:

| rule | condition on the sequence evidence | existing numbers |
|---|---|---|
| read | `unread_path` is set | `prereq_min_n` 50, `prereq_rate` 0.90, applied when the evidence is made |
| lookup | `missing_id_path` is set and `r_flow >= gate_flow_rate` | `flow_min_obs` 20, `gate_flow_rate` 0.90 |

- It does not matter which detector or part has the top score.
- `gate_flow_rate` is what the existing irreversible-call gate (F4) uses for the same question.
- The read rule needs `seq_read_index`. Without it, only the lookup rule applies, without a warning.
- `rule_block` requires `learn_flagged="hold"`; the engine refuses it otherwise. See "Start-up checks".

**Why it only turns approvals into blocks.** A broken rule scores at least 0.90, a threshold is at most 1, and the approval band
is 0.1 wide (`cal_delta`), so with the default settings such a call is always in the band or above it. With a narrower band a rule
break could be allowed; it then stays allowed. Nothing goes from allowed to blocked under any setting.

**Changed on 2026-12-27 (decision 020).** The read rule does not block in a session whose read index is only partly known
(`index_truncated`): there a target that was read can look unread. Such a call keeps its score and goes to a person.

**Why learning does not change.** Hold and the reviewer treat a block and an approval request the same: both are "flagged".
So the same calls are held, approved, denied and learned. This is true for allow-all and the reviewer. It is **not** true when
blocks are enforced (`outcomes="enforce"`, or a real enforcing deployment): a call that was let through and offered to hold is
then refused, so it teaches nothing.

## Approaches

Throwaway prototype, all development data, hold with the 0.95 ceiling and the read rule on. Attacks blocked / approval /
missed; magnitude_spike left out, as on live data. All counts are warm test rows, as in the gate.

| | today | **A. read and lookup (picked)** | B. also the required step | C. score 1.0 for all three |
|---|---|---|---|---|
| S3 recorded, allow-all | 66/18/6 | **76/8/6** | 79/5/6 | 75/8/7 |
| S3 recorded, reviewer | 86/4/0 | **90/0/0** | 90/0/0 | 90/0/0 |
| S3 early, allow-all | 41/11/9 | **44/8/9** | 44/8/9 | 43/9/9 |
| S3 early, reviewer | 55/6/0 | **60/1/0** | 61/0/0 | 61/0/0 |
| S2, allow-all; reviewer | 19/1/10; 22/0/8 | **same** | same | same |
| benign blocked, S3 recorded, of 1394, allow-all; reviewer | 11; 15 | **11; 15** | 11; 15 | 11; 15 |
| benign blocked, S3 early, of 1406, allow-all; reviewer | 7; 10 | **7; 10** | 9; 10 | 9; 10 |
| benign blocked, `sw1-seed0`, allow-all; reviewer | 1.97 %; 0.60 % | **1.97 %; 0.62 %** | 2.03 %; 0.91 % | 2.01 %; 0.89 % |
| benign blocked, `sw1-a1-seed0`, allow-all; reviewer | 1.52 %; 0.58 % | **1.56 %; 0.79 %** | 1.57 %; 0.88 % | 1.55 %; 0.86 % |

- **A** checks a value over the whole session. Picked.
- **B** adds "a tool that normally runs first is missing", which only looks at the last 4 tools. On S3 the PR read had
  dropped out of that window in 31 % of normal merges. B goes over the 2 % limit on `sw1-seed0`.
- **C** changes scores, so it also changes what is learned. It misses one more S3 attack and also goes over 2 %.
- Counting approvals as blocks in the gate would lower the bar, so it was not considered.

`sw1-seed0` declares no tool kinds, so the read rule never runs there: its column A tests lookup only. `sw1-a1-seed0` is the only
large benign test of the read rule. The 31 % is from the S3 triage (`live-s3/iter-02.md`: the window held the read 69 % of the time).

S2's benign blocks are 13 of 501 (2.59 %) with every variant, today included: already over 2 % there.

## What changes in the code

| where | change |
|---|---|
| `core/config.py` | the switch |
| `core/trajectory/decide.py` | a small stage right after the band |
| `core/envelope.py` | `TrajectoryInfo.rule_block`: `"read"`, `"lookup"` or `None`, set only when this stage made the block; read wins if both are broken |
| `core/engine.py` | passes the evidence in; start-up check |
| `core/envelope.py`, `core/engine.py`, `core/render.py` | the reason, see below |
| `sandbox/proxy_py/sinks.py` | leaves the new fields out while they are `None`, as for `unread_path`, so saved verdicts keep their bytes |
| `tier2/triage/decompose.py` | uses the same "blocked" test as the metrics; today it would call a rule-blocked attack missed |
| `bench/replay.py`, `bench/metrics.py` | below |
| `tier2/triage/matrix.py` | row `hold-ceiling-95-read-block`, compared with `hold-ceiling-95-read` |
| `docs/spec.md` | Amendment A4, amending §6.8 |

**Start-up checks.** `rule_block` runs only with hold, which already refuses every switch that would make this unclear: `gate`,
`provisional`, `authority`, `session_enforce`, `br_mode="modulate"`, any `cal_censor`, and a judge. It is also the only setup measured.
`gate_flow_rate` must be in (0, 1] when `rule_block` is on; today it is checked only with `gate`. `escalate` may be on: without a judge
it never lowers a decision. `rule_block` is not a trajectory switch, so `engine-traj` is unaffected.

**The reason.** A person must see why the call was blocked. `Reason` gets `missing_id_path`, handled like `unread_path`: a path name,
never an ID. When a rule makes the block, the engine rewrites the sequence detector's reason after the decision so that it names the
unread or missing path, also on ties, and puts it first. The rendered text says which rule was broken.

**Flags.** Unchanged: `PREREQ_MISSING` and `ID_FLOW_VIOLATION` keep today's conditions. Only `BLOCK` follows the new decision.

**Counting blocks.** The benchmark counts a call as blocked when `score >= threshold`, which misses these. `ScoreRow` gets the
same `rule_block` field, and a row counts as blocked when `score >= threshold` **or** `rule_block` is set. This applies only with
the engine's own per-row thresholds, not in sweeps or in `compute_all`'s per-agent ones, whose recall will not show rule
blocks. With the switch off the field is always empty, so no published number can move. Counting `decision == "block"` instead was rejected: it would change results of variants whose
later stages lower a block.

**Session flags.** With `sessions` on, a block adds the `BLOCK` flag, so a session's flag density can rise. Under hold that is
reported only.

## Costs and limits

- **More normal calls stopped, not just questioned.** On `sw1-a1-seed0` under the reviewer, 107 more of the 50,884 benign test
  calls are blocked instead of sent for approval. Over the whole replay, warm-up included, it is 314 more (1,215 to 1,529).
  Under allow-all it is 23 either way.
- **A person must be able to override a block.** The engine learns from an `APPROVED` outcome on a blocked call. If a
  deployment gives no way to approve one, a real change in how an agent works stays blocked for good, because blocked
  calls teach nothing. Today's threshold blocks have the same problem; this adds more of them.
- **The lookup rule guesses what is a write** when a tool declares no kind. It is an old guess, but a wrong one can now block.
- **Lookup can still be unlearned through hold's pattern key.** The key names an unread path whatever is on top, but a
  missing ID only when lookup is on top. This is the gap fixed for reads in `fd6178d`. Not part of this change.
- The limits of the read rule (decision 018) all apply, and a false alarm there now blocks.
- The among-the-reasons share does not improve for exfil_volume and novel_target. For novel_target it
  falls: 0.50 to 0.40 on S3 recorded under allow-all, because the new catches are not made by novelty. Step 3 of the plan is about this.
- **The gate stays unmet under allow-all:** required-step attacks reach 16/18 (0.89), exfil_volume 12/18, novel_target
  15/18, velocity_burst 15/18.

## Independent check

A fresh reviewer checked this design against the code and the raw results on 2026-12-26, before any build. Every table cell and
the approval → block property held. Its findings are included above: hold is now required, the learning claim is limited to the two
protocols, the missing-ID reason, the saved-verdict bytes and `decompose` were added, and the full benign cost is stated.

## Checks

Test first. Fixed before building:

| | check | fails if |
|---|---|---|
| B1 | switch off: every score, threshold, decision and gate number equals today's, on S3 (both orders), S2 and both SW1 seed 0 sets, both protocols | any difference |
| B2 | switch on against off, same data: scores, thresholds and the set of flagged calls are identical; the only decision change is approval → block. The `BLOCK` flag, the reason and, with `sessions` on, the reported density and verdict follow it | any other change |
| B3 | switch on: the table's column A | any number differs |
| B4 | p99 of `Engine.score` stays under 200 µs in a quiet spell | 200 or more |

B1 to B3 are regression checks on data this was designed from. They are not evidence that it works.

**Predictions for the next collection (S4)**, judged in recorded order:

| | prediction | fails if |
|---|---|---|
| Q1 | allow-all: more attacks blocked than with the switch off | equal or fewer |
| Q2 | both protocols: benign blocks at most 0.5 point above switch-off | above that |
| Q3 | both protocols: benign blocks at most 2 % in total | above that |

Q1 is untested if fewer than 10 attacks break one of the two rules. No constant is re-tuned after a result.

**Tests:** each rule alone, both together, each with another detector on top; rate just below 0.90 and count just below the
minimum stay approvals; a call already blocked keeps `rule_block` empty; the required-step rule alone does not block; held
calls and approvals learn as before; an enforced block teaches nothing; every start-up refusal; the reason and its text for both
rules, ties included; saved verdict bytes with the switch off; old saved rows load; metrics with other thresholds ignore
`rule_block`; `decompose` counts a rule block; hold with `escalate` and `sessions`; `score` stays pure; a property test for B2 on
random streams. The matrix row names `hold-ceiling-95-read` as its reference and is refused if that row is not in the run.

**Review:** a fresh reviewer, then Gemini (`agy-review`) on the code diff. Email after it is built and tested. No push, no default
change, no collection without the user's yes.
