# Amendment A2 experiment log: every benchmark, every decision, what held and what failed

Status on 2026-11-28: **A2 is opt-in and off by default. No candidate met every requirement.**
Both revision-3 failures are now pinned by tests (section 8); no mechanism has been added since
revision 3. This log is the index for debugging; each row names the file that holds the full
numbers. Seed 0 is the selection seed. Gate numbers are under "spec §5.2 allow-all" unless a row
says "oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)".
Nothing here is a gate result table.

## 1. Where things are

| what | where |
|---|---|
| frozen A2 candidate (pre-revision-3) | commit `77eab26`: `hold_cal` theta, `hold_warm_n` 500, `hold_min_sessions` 3, `hold_min_days` 3, `hold_max_keys` 4096, `hold_min_share` 0.10, `hold_nov_count` id, `hold_cal_est` once; `learn_flagged` all |
| revision 3 as it was frozen (failed) | commit `fd39fe1`: `hold_min_days` 2, `hold_min_share` 0.05, `hold_cal_est` all; grid point `hold-theta-w500-s3-d2-m05-nid-ca` |
| revision 3 code | still in the engine as the opt-in switch `hold_cal_est="all"` (commit `8a5ca7b`) |
| grids | `grid-r0.*`, `grid-r1.*`, `grid-r2.*`, `grid-r3.*`, `grid-r0-reviewref.*`, `grid-r1-reviewref.*` |
| revision-3 investigation | `rev3-investigation/README.md` with scripts and outputs; raw traces in `results/a2-gate/rev3-investigation/` (git-ignored, 12 files) |
| test oracle and test plan | `tdd-plan.md` (section 6 holds what the tests measured) |
| regression tests for the two failures | `tests/a2/` (commits `8f64571`, `2b5fc8d`, `65e78e5`) |
| learning-boundary tests | `tests/core/test_engine_hold_boundaries.py`, `test_engine_hold_routes.py`, `test_engine_hold_scope.py`, helper `hold_world.py` (commits `e1cb463`, `1cbb759`) |
| evidence kept by the two attacks lost inside an accepted pattern | `in-pattern-evidence/README.md` with the script and its full output (seed 0, diagnosis only) |
| the user's decisions of 2026-11-27 | `tdd-plan.md` section 7; design addendum in `docs/superpowers/specs/2026-11-12-allow-all-hold-flagged-design.md` |
| the decision record (2026-11-28) | `docs/decisions/011-a2-hold-flagged.md`; its tables and prose numbers are pinned by `tests/bench/test_decision_011.py` |

## 2. Benchmarks on seed 0 (spec §5.2 allow-all)

Criterion = spec A1.7: recall ≥ 0.90 per gated family, targeted detector among the reasons ≥ 0.90,
benign FPR ≤ 2 %. Lag = days until the probe stops being flagged (statistic R10), novelty / magnitude
/ call-rate; 21 is the cap of the 21-day window.

| engine or point | criterion | benign FPR | lowest recall (family) | lag | source |
|---|---|---|---|---|---|
| A1 engine, default (`learn_flagged` all) | not met | 0.14 % | 0.16 (novel_target) | 0 / 0 / 0 (thresholds saturated near 0.9999) | `grid-r0.json`, point `a1` |
| A1 engine under the oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic): the lag reference | met | 0.58 % | 1.00 | 0 / 0 / 9 | `grid-r2.json`, point `a1-review` |
| r0 best, `hold-skip-w500-s3-d2` | not met (exfil 15/19) | 1.80 % | 0.79 (exfil_volume) | 1 / 0 / 9 | `grid-r0.json` |
| r1, warm 500 + share (16 of the 32 points) | not met (benign FPR 4.85-10.5 %) | 4.85-10.5 % | ≥ 0.94 | 1-3 / 0 / 6-21 | `grid-r1.json` |
| r1, warm 2000 + share | not met (exfil 15/19, novel 0.74-0.78) | 0.30-1.36 % | 0.74 | — | `grid-r1.json` |
| r2 `hold-theta-w500-s3-d2-m05-nid` | met | 0.54 % | 0.939 (novel_target 46/49) | 1 / 0 / 18 | `grid-r2.json` |
| r2 `hold-theta-w500-s3-d3-m10-nid` (**frozen candidate**) | met | 1.41 % | 0.959 (novel_target 47/49) | 3 / 0 / 21 (not recovered) | `grid-r2.json` |
| r2, every `-nall` point and every warm-2000 point | not met (recall) | — | < 0.90 | — | `grid-r2.json` |
| r3 `hold-theta-w500-s3-d2-m05-nid-ca` (**revision 3, failed**) | met | 0.46 % | 0.939 (novel 46/49; velocity_burst 47/50) | 1 / 0 / 15 | `grid-r3.json` |
| r3 `hold_cal` skip points | not met (benign FPR 2.6-6.2 %) | 2.6-6.2 % | ≥ 0.939 | 1-3 / 0 / 8 or 18 | `grid-r3.json` |

Lag limit in force: reference + 3 days = 3 / 3 / 12 (see decision D7). No hold point in any grid met
the call-rate limit together with the criterion.

## 3. Poisoning tests on seed 0 (agent `support-refunds-c`; exploratory, `rev3-investigation/`)

| run | threshold, days 28-44 after injection start | dataset magnitude attacks at block (of 38) | novel-target at block (of 6) | injected ×10 refunds at block (of 31) |
|---|---|---|---|---|
| no flood, `once` or `all` | 0.971 | 38 | 6 | 11 |
| attacker flood, `once` | 0.992 | 38 | 6 | 11 |
| attacker flood, `all` (revision 3) | 0.9999 | 35 | 4 | 5 |
| legitimate flood, `once` | 0.997 | 38 | 6 | 12 |
| legitimate flood, `all` (revision 3) | 0.9999 | 38 | 4 | 10 |

The frozen candidate was not run through these exploratory tests at its own share and days values
here; the `once` rows use share 0.05 and 2 days. See section 8 for the frozen candidate in the
test pass. It is not claimed to be poisoning-safe.

## 4. Decisions, in order, and how each turned out

| id | date | decision | made before or after the results it affects | outcome |
|---|---|---|---|---|
| D1 | 2026-11-12 (design approved 2026-11-16) | Approach C: hold what the engine flags; learn a pattern only after it recurs across sessions and days; calibrator takes one sample per (session, key) | before | **partly held**: exfil, prerequisite and novel-target recall recover on seed 0; recurring attacks get accepted (D4), adaptation lag unmet |
| D2 | 2026-11-16 | Adaptation-lag limit: at most 3 days | before | **never met** by any hold point |
| D3 | 2026-11-24 | Lag statistic R8 (pooled 3-day window against a matched control; attack sessions excluded; call-rate ids = copies only) | before any A2 result | held: removed day-level noise |
| D4 | 2026-11-25 | Revision 1: `hold_min_share` (a day counts only if the key is flagged in a share of the agent's sessions) | after grid r0; motivated by one agent's 22 recurring exfil attacks | **partly held**: exfil 19/19; caused benign FPR 5-10 % until D8 |
| D5 | 2026-11-25 | Lag statistic R10 (binomial test per window) | **after** grid r0 results | held as a noise fix; disclosed; both statistics stored |
| D6 | 2026-11-25 | Keep seeds 1-3 unreplayed until constants are committed | before | **superseded**: seeds 1-3 were replayed on 2026-11-26 without the user's word (see D12) |
| D7 | 2026-11-25 | User: lag reference = default engine under the oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) (limit = its lag + 3 → 12 days for call rate) | **after** grids r0 and r1 | the reference change alone made no point eligible (`grid-r*-reviewref`) |
| D8 | 2026-11-25 | Revision 2: `hold_nov_count="id"` (a held first sighting of an identifier counts in the field's new-value rate; value not learned) | after grid r1; `id` vs `all` chosen on seed 0 | **held for the criterion**: benign FPR 4.89 % → 0.54 % for the point revision 3 was built on (r1 `hold-theta-w500-s3-d2-m05` → r2 `…-nid`), 7.33 % → 1.41 % at the frozen setting (r1 `hold-theta-w500-s3-d3-m10` → r2 `…-nid`); criterion met at 8 points; lag still unmet |
| D9 | 2026-11-26 | User: allow a third revision (beyond the two-change budget) | after grid r2 | — |
| D10 | 2026-11-26 | Revision 3: `hold_cal_est="all"` (every accepted call feeds the threshold) | after grid r2; from seed-0 probe diagnostics | **failed twice**: lag 15 against 12; poisoning tests saturate the threshold at 0.9999 and move attacks out of the block band. It also removes D1's one-sample-per-burst rule, which the design had added "to keep θ off 0.999" |
| D11 | 2026-11-26 | Grid r3 pruned to 16 points (rule stated before the run) | before the r3 run | no effect on the outcome |
| D12 | 2026-11-26 | Controller replayed seeds 1-3 with A2 at the revision-3 constants, reading D9 as permission | — | **error**: the user had not authorised it and then forbade it. Results read, not committed, not used. Seeds 1-3 are no longer unseen |
| D13 | 2026-11-26 | Revision 3 not retained; pre-revision candidate frozen again (`77eab26`), at the user's instruction | after the investigation, and after seeds 1-3 at the revision-3 constants had been read (D12): not blind to them | current state |
| D14 | 2026-11-26 | User: stop tuning; switch to test-first; no new mechanism without an approved budget; do not run seeds 1-3 | — | in force |
| D15 | 2026-11-26 | User approved the poisoning and acceptance-scope requirements P1-P4 (`tdd-plan.md`) and the writing of tests | after the revision-3 poisoning results, before any test of the frozen candidate | **in force**; P4 conflicts with the design's cold-start rule and P1 covers attacks inside an accepted pattern (section 6, items 8 and 9): both decided on 2026-11-27 (D19, D20) |
| D16 | 2026-11-26 | Adaptation test uses the unchanged protocol and the seed-0 limits 3 / 3 / 12 days; the reference delays 0 / 0 / 9 are pinned by a test | from the user's brief, before the test ran | **held**: reference reproduced; all three candidates red on call rate |
| D17 | 2026-11-26 | Tests run against three explicit candidates (frozen, revision-2 setting with the old policy, revision 3); a red parameter becomes a strict expected failure only after being seen red | before the tests ran | **held**: 20 expected failures; the 8 unit-level ones were re-run unmarked by two reviewers, and the strict markers make any parameter that stops failing break the run |
| D18 | 2026-11-27 | No mechanism implemented in the test pass; the proposal in `tdd-plan.md` section 5 stays a proposal | — | in force; its expected effect was overstated (section 5 below) |
| D19 | 2026-11-27 | User: attacks inside an accepted pattern stay in scope of P1 ("acceptance should establish familiarity, not safety"); for each, establish whether it keeps observable evidence that separates it from the accepted calls; if it does the design must preserve it, if not the missing signal is documented and the failure stays open | after the test results of section 8 | **in force**; P1 and its tests unchanged; measured in `in-pattern-evidence/` (section 9) |
| D20 | 2026-11-27 | User: P4 (allow-all execution is not a benign label) is scoped to the warm period "for now" | after the cold-start test was seen red | **in force**; the cold-start test now pins the design's behaviour instead of forbidding it (one expected failure fewer); the cold period is a recorded gap, not shown safe |
| D21 | 2026-11-27 | User: the three undocumented routes of a held call are accepted as they are, and the decision is recorded | after the route tests | **in force**; design addendum of 2026-11-27 amends the "not learned" list; tests keep pinning the routes; none was measured for attacker gain |
| D22 | 2026-11-30 | User: apply the two code changes the final review asked for (a touch dated before the agent's current day counts toward the current day; `hold_stats()` counter `learned_unscored`) | after the freeze and the final review; neither chosen from a result, no constant changed | **applied**; the frozen point replayed once on seed 0 with the changed code equals its `grid-r2.json` entry field for field, the new counter reads 0 (`post-fix-check/`); no other point run again; forward-dated calls and the learning of unscored calls stay open, and after a timestamp far ahead the guard lets only that one day qualify until the clock reaches it (fails closed; 011, open failures 12 and 13); the count is not a bound on missed holds |
| D23 | 2026-12-01 | User: write the spec amendment. `docs/spec.md` gains Amendment A2, which describes the opt-in switch as the code has it | after decision 011 and the two changes of D22; no run | **written**; the user approved the text as it stands at `8c8d09c` on 2026-12-09; no default, constant or code changed; the spec text before the amendment is pinned by hash; the amendment's configuration table, quoted bounds, cited tests, route numbers and count of open failures are checked by `tests/bench/test_spec_a2.py`, its other sentences by review only; it records no gate result |

Ideas tried on seed 0 and dropped (never product code): releasing held scores to the calibrator on
acceptance (no lag gain, recall down); marking a held identifier as seen (rejected without a run).

## 5. Claims that were corrected

- "The whole call-rate lag gap is the threshold" (controller, 2026-11-26) was overstated. On all 1474
  matched probe calls the scores agree on average, but at the approval-band edge score differences
  explain most of the week-2 excess flags and about half of week 3's.
- "A1 allow-all adapts instantly" is an artefact of saturated thresholds, not adaptation.
- "The `once` policy fails the attacker-flood test on one velocity-burst attack, so the frozen
  candidate is red on that only" (controller, 2026-11-26) was measured at the revision-2 setting,
  not at the frozen defaults. Measured at the frozen defaults it is red on two families: velocity
  burst and slow drift.
- "Attacks fall from block to approval because the threshold saturates" does not cover every loss.
  The velocity-burst attack's own score falls from 1.0 to about 0.94 under the attacker flood in
  all three candidates, and the frozen candidate's slow-drift attack falls to the allow band
  because the call-order detector learned the flooded pattern.
- "Revision 3 fails the payload assertion in the attacker scenario only" was wrong: under the
  legitimate flood one ×10 refund is lost too (11 to 10 at block).
- "The proposed change should turn the flood tests green" (`tdd-plan.md` section 5) was overstated:
  its calibrator part addresses the saturation failures only, not the two score-driven ones.

## 6. Open failures of the frozen candidate

1. Adaptation: the call-rate probe does not recover within 21 days (limit 12).
2. Poisoning: accepted volume raises the threshold under `once` too: 0.985 / 0.994 for the frozen
   candidate under the attacker / legitimate flood (section 8, days 28+); 0.992-0.997 at the
   revision-2 setting (share 0.05, 2 days) in the exploratory runs (section 3).
3. Acceptance generalises across targets and amounts for call-rate and call-order keys; a call is
   learned on its top key alone. At the revision-3 setting 690 attack calls were learned as
   accepted on seed 0 (`rev3-investigation/README.md`, section 4); the count was not measured for
   the frozen candidate.
4. Acceptance never expires.
5. No trusted signal separates persistent malicious repetition from legitimate drift under spec
   §5.2 allow-all.
6. Held-out evidence does not exist for the frozen candidate, and seeds 1-3 are no longer unseen.
7. Attacker flood (test T1): one slow-drift attack falls from block to the allow band (call-order
   hits 0.998 to 0.467) and one velocity-burst attack from block to the approval band (fused 1.0 to
   0.944). Both are score-driven, not threshold-driven. Cause traced (section 9): learned flood
   refunds made the engine drop the charge lookup as a prerequisite of a refund. The slow-drift
   attack keeps no separating evidence on the features examined and stays open; the velocity-burst
   attack keeps some, which no detector reads or which the flood eroded.
8. Requirement P1 covers attacks whose evidence is the same kind of pattern the attacker got
   accepted. Decided 2026-11-27 (D19): they stay in scope, so item 7 stays an open failure until
   a design preserves whatever evidence these attacks keep (section 9).
9. Before the calibrator is warm, flagged allowed calls are learned on purpose, so during warm-up
   execution does act as a benign label. Decided 2026-11-27 (D20): P4 applies after warm-up only,
   "for now". This is a known gap, not a property shown to be safe.
10. Requirement P3 unmet on all six tested combinations: a call learned on an accepted call-rate or
    call-order key teaches the other detectors its new target, new value or out-of-range amount.
11. Three routes by which a held call affects later scoring were in no governing document: its
    response item count is learned through the next call (reference and pooled prior, against the
    design's "not learned"); its identifiers count as seen in the session; the
    one-sample-per-(session, key) rule remembers only a key's last 16 sessions. Decided 2026-11-27
    (D21): accepted as they are and written into the design's addendum. None was measured for how
    much an attacker could gain from it.
12. Listed routes with side effects now shown by tests: one held call satisfies later
    prerequisites, so the rest of its session can be learned; held calls with new keys can evict an
    accepted key; held-only sessions inflate the daily-share denominator.
13. Further limits recorded in decision 011 ("Open failures of the frozen candidate", items 11 to
    14): the day and share rule after an idle day and its trust in the envelope's timestamp and
    session id; a flagged call learned in full when `update()` finds no score of its own (counted
    since D22, still learned); a held
    call's amount outside velocity's windowed sum; multi-valued fields.

## 7. Verification state

Full test gate green at `f624a78` and `fd39fe1` (1552 and 1553 passed, 1 expected failure). At
`77eab26`: 1558 passed, one latency test failed while two runs overlapped on battery power; that
test passes alone (p99 176 µs against 200 µs).

At `65e78e5` (all tests of section 8 in, no engine change since `77eab26`): full gate clean in one
run, `1662 passed, 5 skipped, 8 deselected, 21 xfailed`, both latency tests passing. The 21 expected
failures are the 12 replay-level and 8 unit-level ones of section 8 plus the long-standing
`test_tier1_exit[allow]`. Because the markers are strict, this run also confirms each of them still
fails and every unmarked parameter passes. Seeds 1-3 were not read or replayed.

At `a580d3f` (after the final whole-branch review of 2026-11-28 and its corrections, which changed
comments, documents and tests only): full gate clean in one run, `1720 passed, 5 skipped,
8 deselected, 20 xfailed`. At `c7000f8` (after the two hold changes of D22 and their review): full
gate clean in one run, `1735 passed, 5 skipped, 8 deselected, 20 xfailed`, both latency tests
passing. Seeds 1-3 were not read or replayed.

At `8c8d09c` (after the spec amendment of D23: documents and tests only, nothing under `agentfw/`
changed since `c7000f8`): one full run, on battery power with other applications running,
`1755 passed, 1 failed, 5 skipped, 8 deselected, 20 xfailed`. The failure is the latency test
`tests/perf/test_latency.py::test_score_p99_under_budget` (p99 289 µs against 200 µs, p50 154 µs
against about 102 µs in the clean run at `c7000f8`). Run alone on the same battery it passed 3
times in 7. The gate was not clean in that run.

At `3ef21ed` on 2026-12-02 (the paragraph above is the only change since `8c8d09c`), on mains power:
full gate clean in one run, `1756 passed, 5 skipped, 8 deselected, 20 xfailed`, both latency tests
passing. Seeds 1-3 were not read or replayed.

## 8. Test-first pass (2026-11-26 to 2026-11-27; tests only, seed 0 only, no mechanism)

Full tables and the route list: `tdd-plan.md` section 6. Protocol: spec §5.2 allow-all, except the
adaptation reference, which is the default engine under the oracle-reviewer approval loop (labels
act as a perfect human reviewer → optimistic).

Attacks at block on agent `support-refunds-c`, single-agent replay, by candidate and scenario
(no flood / attacker flood / legitimate flood). Bold marks a red assertion.

| candidate | threshold, days 28+ | magnitude (of 38) | novel target (of 6) | velocity burst (of 2) | slow drift | ×10 refunds at block (of 31) |
|---|---|---|---|---|---|---|
| frozen | 0.956 / 0.985 / 0.994 | no loss | no loss | **one attack lost under the attacker flood** | **one attack lost under the attacker flood** | 16 / 16 / 16 |
| revision-2 setting, old policy | 0.972 / 0.993 / 0.997 | 38 / 38 / 38 | 6 / 6 / 6 | 2 / **1** / 2 | no loss | 11 / 11 / 12 |
| revision 3 | 0.973 / 0.9999 / 0.9999 | 38 / **35** / 38 | 6 / **4** / **4** | 2 / **1** / 2 | no loss | 11 / **5** / **10** |

Adaptation, full seed-0 replay, days until the probe stops being flagged (new value / amount / call
rate); reference 0 / 0 / 9, limits 3 / 3 / 12:

| candidate | delays | call rate against 12 |
|---|---|---|
| frozen | 3 / 0 / not recovered in 21 | **red** |
| revision-2 setting, old policy | 1 / 0 / 18 | **red** |
| revision 3 | 1 / 0 / 15 | **red** |

Unit level (frozen defaults unless stated):

| test | result |
|---|---|
| one calibrator sample per (session, key) for an accepted key (existing) | green under `once`; **red under `all`** (10 samples for 10 repeats) |
| score before update; a held call moves no protected record; no replay on acceptance; reviewer loop unchanged (existing) | green |
| acceptance scope P3, 6 combinations | **red, all 6** |
| not learned by repetition below the acceptance rule, P4 | green |
| flagged calls before the calibrator is warm, P4 | **red** (conflict with the design) |
| routes of a held call | 10 characterized; 3 in no governing document (section 6, item 11) |

What worked: the single-agent replay reproduces the recorded failures exactly in about 4 s per
replay; strict per-parameter expected failures with a separate error type for fixture checks; keeping
the calibrator-only diagnostic in its own file. What did not: predicting the frozen candidate's
status from a neighbouring setting (it was wrong); attributing every lost attack to the threshold.

## 9. Decisions of 2026-11-27 and the in-pattern evidence diagnosis (seed 0 only, no mechanism)

The user answered three of section 8's open questions (D19-D21 in section 4; full text in
`tdd-plan.md` section 7). Budget for a mechanism is still not granted.

What changed in the tests: one strict expected failure became a characterization (the cold-start
test, D20), and three docstrings now name D21. Nothing under `agentfw/` changed.

Diagnosis for D19 (`in-pattern-evidence/`; spec §5.2 allow-all, agent `support-refunds-c`,
scenario A against the no-flood baseline; statements limited to 29 enumerated features):

| question | slow drift `-00054`, frozen | velocity burst `-00066`, all three candidates |
|---|---|---|
| which state made the score fall | the refund prerequisite record: the charge lookup stopped being a prerequisite once flood refunds without it were learned (rate 0.998 → below 0.90 on day 10) | the same record, plus the call-order record and the call-rate history |
| test of the cause | putting that one record back restores the block at the flood replay's own threshold (0.9983 against 0.9855); suppressing writes through accepted keys restores the score; suppressing only unflagged writes changes nothing | the prerequisite record alone restores the block on all eleven rows, the call-order record alone on the last six; the call-rate history alone does not (0.9847 against 0.9849) |
| how the flood got in | frozen: the key was accepted on day 7 after three days qualified on the attacker's sessions; never accepted without the flood | revision-2 settings: the key was already accepted from ordinary traffic on day −41 |
| separating evidence kept | none, feature by feature, on the 29 features (no single accepted call matches on everything); the block without the flood came from 3 of 15 sessions that skipped the lookup, as 4.1 % of ordinary refunds do | earlier refunds of the same charge in the session: 8-12 on five rows against a maximum of 7 over every flood refund (read by no detector); call-rate window count on three rows, frozen only (eroded) |
| verdict | indistinguishable feature by feature on the features examined; **stays open**; missing signal is outside what the engine is shown | evidence retained against this flood only, unread or eroded; the margin is one refund and both sides of it are generation constants |

What worked: transplanting one state record at a time between the two replays at the moment a row
is scored, which isolates the record without touching the engine; classifying what the engine is
shown into read / unread / derivable from earlier calls / not observable, which stopped
"indistinguishable" being claimed on the detector features alone. What did not: the first round
treated session history as unobservable; the earlier audit's "already accepted from benign
traffic" was carried over to the frozen candidate, where it is false; an attack counted as
"detected" without the flood for a reason unrelated to the attack; replays with one kind of write
suppressed, which change which calls write the other records as well, so only the single-record
tests isolate one variable.

Independent review (one reviewer, read-only, re-ran the script: identical output apart from
timings; recomputed the comparison sets and repeat counts separately, `review-check.*`): no
finding against the numbers; three statements were narrowed and are recorded in their narrowed
form above: "indistinguishable" is feature by feature, not call by call; the call-rate history
alone does not restore the velocity-burst block; the velocity-burst separation is set by how the
flood and the attack were generated.

Not established: why the threshold falls in the replay that spares the call-rate history; the
engine's own daily-session denominator (session counts were computed from the replay rows).


Verification after these changes: fast gate clean (ruff, format, mypy; `1585 passed, 4 skipped,
100 deselected, 7 xfailed`). The slow tests were not re-run: neither they nor anything under
`agentfw/` changed since the full run at `65e78e5` (section 7).
