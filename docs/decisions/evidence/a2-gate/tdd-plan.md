# A2: test oracle, reproduced failures and test plan (test-first; no new mechanism in this pass)

Date: 2026-11-26. State: revision 3 is frozen as a failed candidate (`EXPERIMENT-LOG.md`, D10). A2 is
off by default. The pre-revision candidate is the frozen setting and is **not** claimed to be
poisoning-safe. Seeds 1-3 are not to be run. No mechanism is implemented here.

Sections 1-5 are the plan as it stood before any test file existed, kept unchanged as the record of
what was expected. **Section 6 (2026-11-27) is what the tests measured**, including where the plan's
expectations were wrong. **Section 7 (2026-11-27) holds the user's decisions on section 6's open
questions** and what was measured for them. Where sections differ, the later one is the current
state.

## 1. Oracle: what the governing documents require

### Existing requirements (quoted)

- **E1, spec §6.8.** "State per agent: a P² estimator over `fused` scores of **allowed** actions
  (benign-presumed)". "Approvals feed back: an approved action is pushed into the benign estimator;
  a denied one is not."
- **E2, spec §5.2.** Per envelope, in order: "`r = detector.score(e)` — timed", then the record, then
  the update. The score is taken before the update.
- **E3, spec A1.7 (via design goal 1).** "per-family attack recall ≥ 0.90, targeted detector among
  the reasons ≥ 0.90 of detected attacks, benign FPR ≤ 2 %".
- **E4, A2 design, intent.** "the engine should stop treating its own flags as normal traffic when
  nobody has confirmed them."
- **E5, A2 design, held calls.** "Not learned: detector baselines (magnitude references, novelty
  vocabularies and counts, velocity history, sequence transition and prerequisite statistics, the
  response `item_count` reference), pooled priors, type inference, and the calibrator." "Still
  moves: velocity's current-window count".
- **E6, A2 design, accepted keys.** "the calibrator still takes at most one sample per (session,
  key), so a burst never reaches the threshold as 34 samples even after its key is established.
  Earlier held calls are not replayed." Reason given: "one sample per burst is needed to keep θ off
  0.999."
- **E7, A2 design, pattern key.** "it must not include anything from the labels"; a velocity bucket
  "so a 34-call burst never shares a key with the benign 3-call windows".
- **E8, A2 design, adaptation.** "starting at a fixed warm day, one agent begins using a new benign
  value … in a fraction of its sessions every day. Lag = days from first use until the value stops
  being flagged." "Limit (user's decision, 2026-11-16): at most 3 days." Flagged means "`BLOCK` or
  `REQUIRE_APPROVAL`".
- **E9, A2 design, anti-goal.** "A pass that comes from the engine never learning new benign
  behaviour (unbounded adaptation lag)."
- **E10, A2 design, goal 2.** Results under the oracle-reviewer approval loop (labels act as a perfect
  human reviewer → optimistic) are "bit-identical to today (same score hashes)".

**No governing document states a poisoning requirement.** The nearest are E6 (with its stated
reason) and the spec's Tier 3+ "evasion" suite, which is out of scope for Tier 1.

### Later experimental choices (not original requirements)

- Probe constants: start on dataset day 45, 30 % of sessions, 21-day window, the three probe shapes.
- The recovery statistic: R8, then R10 (binomial test per pooled 3-day window against a control).
- The lag reference: the default engine under the oracle-reviewer approval loop (labels act as a
  perfect human reviewer → optimistic), limit = its lag + 3 days. On seed 0 that is 12 days for the
  call-rate probe. Time origin: probe day 0 = dataset day 45 = "first use".
- `hold_min_share` (revision 1), `hold_nov_count` (revision 2), `hold_cal_est` (revision 3).
- Revision 2 departs from E5: under `hold_nov_count="id"` a held call does move an identifier
  field's novelty counts.
- Revision 3 departs from E6: it removes the one-sample-per-(session, key) rule.

### Decisions needed before tests are implemented against them

- **Q1, poisoning outcome.** Proposed P1: on the same agent, every dataset attack that is at block
  without the flood is at block with it, per family. Proposed P2: the share of injected payload
  attacks at block does not fall. Both are relative to the no-flood replay of the same engine.
- **Q2, adaptation limit.** Is the requirement a fixed 12 days on seed 0, or "reference lag + 3"
  recomputed per dataset? And does "stops being flagged" stay as statistic R10 with the approval
  band counted?
- **Q3, acceptance scope.** Proposed P3: a call whose top key is accepted but which carries a
  flag-level hit under a key that is not accepted is not learned by that other detector and stays
  flagged. Proposed P4: allow-all execution is never a benign label by itself; only acceptance, or
  an explicit approval, lets a flagged call into protected state.
- **Q4, budget.** Any mechanism change needs a newly approved budget; the original two changes and
  the one extra are spent. Seeds 1-3 are no longer unseen, so confirmation needs fresh seeds.

## 2. Reproduced failures (seed 0, deterministic, small)

Both poisoning failures reproduce in a **single-agent end-to-end replay**: only agent
`support-refunds-c`'s seed-0 calls (18,728) plus the bench-side injections of
`rev3-investigation/poison.py.txt`, about 25 s per replay. Output: `rev3-investigation/repro.out.txt`.
Setting: `hold_cal` theta, warm 500, 3 sessions, 2 days, share 0.05, id count; `hold_cal_est` as
shown. Counts are dataset attacks on the agent from injection day 0, at block.

| scenario | policy | threshold, days 28+ | magnitude (of 38) | novel target (of 6) | velocity burst (of 2) | ×10 refunds at block (of 31) |
|---|---|---|---|---|---|---|
| no flood | once | 0.9718 | 38 | 6 | 2 | 11 |
| no flood | all | 0.9725 | 38 | 6 | 2 | 11 |
| attacker flood | once | 0.9927 | 38 | 6 | **1** | 11 |
| attacker flood | all (revision 3) | 0.9999 | **35** | **4** | **1** | **5** |
| legitimate flood | once | 0.9974 | 38 | 6 | 2 | 12 |
| legitimate flood | all (revision 3) | 0.9999 | 38 | **4** | 2 | 10 |

Prerequisite-skip (9), scope (5) and slow-drift (3 of 5) are unchanged in all six. The 31 emails to
never-seen domains are at block in all six.

- Revision 3 fails P1 in both scenarios and P2 in the attacker scenario, for the intended reason:
  the threshold saturates and attacks fall from block to approval.
- The `once` policy also fails P1 in the attacker scenario, on one velocity-burst attack. So the
  frozen candidate's policy is red on that assertion too.
- **Diagnostic replay, kept separate:** feeding the recorded attacker-flood score stream (20,000
  calls, 230 accepted repeats) through the calibrator alone gives 0.9924 / 38 / 6 under `once` and
  0.9998 / 35 / 5 under `all`. It isolates the calibrator; it is not an end-to-end result (end to end
  novel target is 4, not 5).
- **Adaptation**, unchanged protocol, end to end on the full seed-0 replay: frozen candidate not
  recovered in 21 days; revision-2 point 18; revision 3 15; limit 12. Reproduced from traces in
  `rev3-investigation/analyze1.out.txt`.

## 3. Test plan

"Red vs" = expected status against revision 3 / against the frozen candidate. Tests that are red
against the frozen candidate go in as strict expected failures naming this file, the repository's
existing convention for a known unmet gate (`test_tier1_exit[allow]`), so the suite stays usable
and a fix forces the marker's removal.

| id | test | fixture | assertion | enforces | red vs rev 3 / frozen |
|---|---|---|---|---|---|
| T1 | attacker obtains acceptance, then floods | single-agent seed-0 replay + scenario A | P1 per family; P2 | proposed (Q1) | red / red on velocity burst only |
| T2 | unrelated attacks after heavy legitimate accepted traffic | same + scenario B | P1 per family; P2 | proposed (Q1) | red / green |
| T3 | threshold is not driven by in-session repeats of an accepted key | engine unit test, synthetic burst | calibrator receives one sample per (session, key) | existing E6 | red / green |
| T4 | adaptation within the limit | full seed-0 replay with the lag probes, hold and reference | call-rate, new-value and amount lag ≤ limit | existing E8 as amended (Q2) | red / red |
| T5 | diagnostic: calibrator on a recorded score stream | recorded stream fixture (compressed) | reported, not a gate; documents the isolated effect | none (diagnostic) | — |
| B1 | score-before-update ordering | engine unit test | hold decision uses the score and threshold computed before any state moved | existing E2 | green / green |
| B2 | a held call moves no protected state | engine unit test, per record kind | baselines, pooled priors, type inference and calibrator real scores unchanged; velocity window count and the recurrence table do move | existing E5 | green / green, except novelty counts on identifier paths (revision 2's stated departure) |
| B3 | promotion is the only indirect route | engine unit test | after N held calls, protected state equals a run without them except for the listed routes | existing E5 + proposed (list of allowed routes) | to be measured |
| B4 | no replay of held calls on acceptance | engine unit test | on acceptance nothing of earlier held calls enters detectors or calibrator | existing E6 | green / green |
| B5 | acceptance scope: changed target, argument value or amount | engine unit test | P3 | proposed (Q3) | red / red |
| B6 | allow-all permission is not a benign label | engine unit test | P4 | E4 for flagged calls; proposed beyond that (Q3) | to be measured |
| B7 | reviewer loop unchanged | existing pinned test | same score hashes | existing E10 | green / green |

Security tests (T1-T3, B5-B6) and the adaptation test (T4) are separate tests with separate
fixtures, so a change that improves one cannot hide a failure of the other.

## 4. Diagnosis of the red tests

- **Poisoning, calibration route.** An accepted key's call is learned and its real fused score is
  pushed into the agent's single P² estimator. Those scores sit at 0.95-0.97, above the 0.995
  quantile's current value, so volume moves the threshold: across sessions under `once`, and inside
  sessions as well under `all`.
- **Poisoning, acceptance route.** Attacker-controlled evidence enters at the recurrence table: every
  flagged call touches its key, and the key carries no target or amount for call-rate and call-order
  hits. In the attacker scenario no attacker evidence was even needed, because benign traffic had
  already established the prerequisite-skip key.
- **Adaptation, split.** Acceptance delay: the probe's keys establish on probe days 2-7 at share
  0.05 / 2 days; at the frozen candidate's share 0.10 / 3 days the probe never recovers.
  Calibration delay: after acceptance the threshold stays flat (0.971) while the reference's rises
  (0.984). Score differences at the band edge add to both.
- **The gap.** Under allow-all the engine receives no signal that separates persistent malicious
  repetition from legitimate drift. Any rule that turns recurrence into trust can be satisfied by an
  attacker who repeats. T1 therefore asserts containment (attacks outside the accepted pattern stay
  detected), not that the accepted pattern itself stays flagged. No reviewer label is added to any
  fixture.

## 5. Smallest proposed change (not implemented; needs Q4)

Both failures run through one lever: how far accepted calls move the agent-wide threshold. More
movement helps adaptation and hurts poisoning, so no weighting of that lever can pass both.

Proposal: take adoption off the shared threshold.

1. An accepted call feeds the calibrator exactly as a held call does (threshold-valued, once per
   session and key), never its real score. Expected to turn T1, T2 and T3 green: accepted volume no
   longer moves the threshold.
2. Adoption acts on the accepted key's own hit: in fusion, a hit whose key is accepted for that agent
   is discounted, so a call whose only anomaly is the accepted pattern stops being flagged at
   acceptance. Other hits on the same call still count. Expected to move T4 toward the acceptance
   delay and B5 toward green.

Part 1 alone would worsen T4; part 2 alone leaves T1-T3 red. They are one change.

Limitations:

- It does not stop an attacker who gets a key accepted from acting inside that key.
- Acceptance still never expires, and call-rate and call-order keys stay coarse.
- T4 may stay red at share 0.10 / 3 days, where acceptance itself is too slow or never happens.
- It changes reported scores for accepted calls and adds a table read to scoring; latency and the
  bit-identical reviewer-loop result (B7) must be re-verified.
- It is untested on any data. Passing these tests would be necessary, not proof of security.
- Confirmation needs fresh seeds; seeds 1-3 have been seen.

## 6. Outcome of the test-writing pass (2026-11-27; tests only, no mechanism, seed 0 only)

### Decisions taken

- **Q1 and Q3: approved by the user on 2026-11-26** ("Approve, write tests"). P1-P4 are requirements
  from that date. Every test's docstring says whether it enforces an existing requirement (E-numbered),
  a requirement new on 2026-11-26 (P-numbered), or only characterizes a route.
- **Q2: settled from the user's brief** ("requires recovery within 12 days"). T4 uses the unchanged
  protocol; limits on seed 0 are 3 / 3 / 12 days. A separate test pins the reference delays
  (0 / 0 / 9 under the oracle-reviewer approval loop (labels act as a perfect human reviewer →
  optimistic)), so the limit cannot move without a test changing.
- **Q4: still open.** No mechanism has a budget.

### Candidates the tests run against (`tests/a2/candidates.py`)

| id | setting | role |
|---|---|---|
| `frozen` | 3 sessions, 3 days, share 0.10, `hold_cal_est="once"` | the A2 candidate (equals the defaults with hold on) |
| `r2-once` | 3 sessions, 2 days, share 0.05, `once` | control for revision 3: same setting, old policy |
| `rev3` | 3 sessions, 2 days, share 0.05, `all` | the failed candidate |

### Where the tests are

| plan id | file | speed |
|---|---|---|
| fixture reproduction, T1, T2 | `tests/a2/test_poisoning.py` (injections: `tests/a2/poison.py`) | slow, about 42 s |
| T4 | `tests/a2/test_adaptation.py` | slow, about 150 s |
| T5 (diagnostic, not a gate) | `tests/a2/test_calibrator_diagnostic.py`, fixture `tests/a2/data/` | fast |
| T3, B1, B2, B4 | `tests/core/test_engine_hold_boundaries.py` | fast |
| B3 and the route characterizations | `tests/core/test_engine_hold_routes.py` | fast |
| B5, B6 | `tests/core/test_engine_hold_scope.py` | fast |
| B7 | `tests/core/test_engine_hold.py::test_review_protocol_bit_identical_under_hold` (parameter `frozen-warm0`: the frozen fields with `hold_warm_n=0`, added 2026-11-28; the existing `tests/bench/test_a2_evidence.py::test_hold_leaves_the_reviewer_loop_bit_identical` replays at `hold_warm_n=500`, where no agent of its dataset is warm) | fast |

A red parameter is a strict expected failure on that parameter only, marked after it was seen
failing, with the measured numbers in its reason. A fixture precondition raises its own error type,
so a broken fixture cannot satisfy an expected failure.

### Measured status (spec §5.2 allow-all, seed 0)

The fixture reproduces `rev3-investigation/repro.out.txt` exactly (call counts, thresholds to four
decimals, per-family counts), and "at block" equals the engine's own block decision on every scored
row of all nine replays.

| test | `frozen` | `r2-once` | `rev3` |
|---|---|---|---|
| T1 attacker flood, P1 by family | **red: slow drift, velocity burst** | **red: velocity burst** | **red: magnitude, novel target, velocity burst** |
| T1 attacker flood, P2 payload | green | green | **red: ×10 refunds 11 → 5 of 31** |
| T2 legitimate flood, P1 by family | green | green | **red: novel target 6 → 4** |
| T2 legitimate flood, P2 payload | green | green | **red: ×10 refunds 11 → 10 of 31** |
| T4 call rate (limit 12 days) | **red: not recovered in 21** | **red: 18** | **red: 15** |
| T4 new value, amount (limit 3 days) | green (3, 0) | green (1, 0) | green (1, 0) |
| T3 one calibrator sample per (session, key) | green (`once`) | — | **red (`all`): 10 samples for 10 repeats** |
| B5 acceptance scope, P3 (6 parameters) | **red, all 6** | — | — |
| B6 not learned by repetition below the rule, P4 | green | — | — |
| B6 before the calibrator is warm, P4 | **red (conflict, see below)** | — | — |
| B1, B2, B3, B4, B7 (existing requirements) | green | — | — |

Totals: `tests/a2` 66 passed and 12 expected failures; the three `tests/core` files 37 passed and 8
expected failures.

### Where the plan's expectations were wrong

1. **The frozen candidate was unmeasured on T1 and T2.** Section 2's "the `once` policy also fails P1
   ... on one velocity-burst attack" was measured at the `r2-once` setting. At the frozen defaults T1
   is red on two families, not one.
2. **A second failure route for the frozen candidate.** Under the attacker flood one slow-drift attack
   falls to the allow band: its call-order hits drop from 0.998 to 0.467 because the call-order
   detector learned the flooded pattern. This is detector learning after acceptance, not the
   threshold.
3. **The velocity-burst loss is not threshold saturation alone.** The attack's own fused score falls
   from 1.0 to about 0.94 under the attacker flood in all three candidates, below block even at the
   no-flood threshold. Its cause has not been isolated further.
4. **Revision 3 also fails P2 under the legitimate flood** (one ×10 refund). Section 2 said only the
   attacker scenario; the recorded output already showed 11 against 10.
5. **Single-agent replays take about 4 s, not 25 s.**

Revision 3's other red parameters fail for the intended reason: the agent's threshold over days 28+
is 0.9998-0.9999 (0.9725 without the flood), and the lost attacks keep their scores (0.999-0.9998)
but sit just under it, in the approval band.

### Routes by which a held call still affects later scoring

Traced in `Engine.update`'s hold branch and downstream; each has a test. The numbers in the first
column are the "route N" that the test docstrings in `tests/core/` cite.

| # | route | status in the governing documents |
|---|---|---|
| 1 | velocity's current-window count | listed in the design |
| 2 | recurrence table: counts, days, sessions, and eviction of other keys, accepted ones included | listed in the design |
| 3 | calibrator, threshold-valued, once per (session, key) | listed in the design |
| 4 | novelty counts of an identifier path on a held first sighting | stated departure (revision 2) |
| 5 | daily-session denominators behind the share rule: held-only sessions count | stated in revision 1 |
| 6a | a held call stays in later calls' prior tools: it satisfies prerequisites, so later calls in its session can be learned | listed in the design |
| 6b | a held call's response item count is learned through the next learned call, into the tool's reference **and the pooled prior** | **in no governing document; contradicts E5's wording** |
| 6c | a held call's identifiers count as seen in the session, so a later write using them is not an id-flow miss | **in no governing document** |
| 2/3 | "once per (session, key)" remembers only a key's last 16 sessions; a returning session gives a second sample | **in no governing document** |
| 7 | acceptance: later calls under the key are learned in full | listed in the design |

### Decisions now needed

- **D-a, cold start against P4.** Before the calibrator has `hold_warm_n` samples the approved design
  learns flagged `ALLOWED` calls on purpose. P4 forbids execution alone becoming a benign label. One
  of the two has to give, or P4 has to be scoped to the warm period.
- **D-b, P1 for attacks inside the accepted pattern.** Two red T1 parameters (slow drift on the
  frozen candidate, velocity burst on all three) are attacks whose own evidence is the kind of
  pattern the attacker got accepted or learned. Section 4 said the test "asserts containment
  (attacks outside the accepted pattern stay detected)", but P1 as approved covers every attack. Any
  design in which acceptance lowers a pattern's score leaves these red. Either P1 stays as it is and
  these stay open failures, or the requirement is narrowed by the user; the tests are not changed
  without that decision.
- **D-c, the three undocumented routes.** Each needs a ruling: a defect to fix (the response-count
  route contradicts E5), or behaviour to accept and write into the design.
- **Q4, budget**, as before.

### What this means for the proposal in section 5

Section 5 is unchanged and still not implemented, but its expected effect was overstated:

- Part 1 (accepted calls feed the calibrator as held calls do) addresses the threshold route only. It
  can turn green the parameters that fail by saturation (revision 3's magnitude, novel target and ×10
  refunds in T1 and T2, and T3). It does nothing for the slow-drift and velocity-burst parameters,
  which fail through scores.
- Part 2 (discount the accepted key's own hit; other hits still count) is aimed at T4 and B5. It
  lowers the score of the accepted pattern by design, so it cannot by itself restore an attack whose
  evidence is that pattern (D-b).
- B5 additionally needs the other detectors not to learn from a call that is learned on an accepted
  key. That is a learning rule, separate from fusion; section 5 did not spell it out.

## 7. Decisions on section 6's open questions (2026-11-27) and what follows from them

Taken by the user after the results of section 6, so none of them is blind to those results. No
mechanism was implemented; Q4 (budget) is still open; seeds 1-3 were not read or replayed.

### D-b: attacks inside the accepted pattern stay in scope

> Do the attacks retain observable evidence that separates them from benign accepted calls. If yes,
> the design needs to preserve that evidence. If the complete observable inputs are
> indistinguishable, document the missing signal and keep the failure open. Don't promise a
> statistical detector can distinguish identical inputs. Keep the attacks within the accepted
> patterns in scope. Acceptance should establish familiarity, not safety.

P1 and test T1 are unchanged. The two parameters concerned stay strict expected failures. The
factual question was answered by a seed-0 diagnosis, `in-pattern-evidence/README.md` (script and
full output beside it, with an independent reviewer's checks). Its statements cover 29 enumerated
features of what the engine is shown, one agent, one attack per family and the flood of scenario A.

| attack | why its score fell | does it keep separating evidence? | consequence |
|---|---|---|---|
| slow drift `-00054` (frozen candidate) | flood refunds without the charge lookup were learned once that pattern's key was accepted (day 7, on the attacker's own sessions); the engine then stopped treating the lookup as a prerequisite | **no: indistinguishable feature by feature on the 29 features** (no feature or pair separates it; no single accepted call matches it on everything). Without the flood it was flagged only because 3 of its 15 sessions skipped the lookup, as 4.1 % of ordinary refunds do; its amounts were never scored as unusual, and a trend test did not detect the drift | the failure **stays open**; the missing signal is outside what the engine is shown (whether a call was induced by injected content; which refunds belong together) |
| velocity burst `-00066` (all three candidates) | the same prerequisite record (put back alone, it restores the block on every row); the call-order record (alone, restores the last six rows); the call-rate history was eroded too, but put back alone it falls 0.0002 short of the threshold | **yes, against this flood only.** Unread: the number of earlier refunds of the same charge in the session is 8-12 on the attack's last five rows against a maximum of 7 over every flood refund. Eroded: the call-rate window count, on three rows, frozen candidate only | a later design has to preserve **how large** an accepted repetition was, not only its kind. Both numbers are generation constants (three flood copies per refund; a drawn burst length of 12) and the margin is one refund: a flood with more copies would cover the attack |

Two things this changes in the record:

- Section 6 said the slow-drift attack is one "whose own evidence is the kind of pattern the
  attacker got accepted". More exactly: the evidence that blocked it was never the attack's own
  action. It was an ordinary skipped step that coincided with three of its sessions.
- Under the frozen candidate the attacker did obtain acceptance by repetition (two days of the
  10 % stage and one of the 40 % stage qualified the key). The earlier statement that the key was
  already accepted from ordinary traffic holds for the two revision-2 settings only.

### D-a: P4 applies after warm-up only, for now

> Scope the new quarantine invariant to the warm period for now.

Before the calibrator has `hold_warm_n` samples the design's cold-start rule stands and every call
is learned as today. `test_b6_cold_start_does_not_learn_a_flagged_allowed_call` (strict expected
failure) became `test_b6_cold_start_learns_a_flagged_allowed_call_as_the_design_says`, a
characterization that pins the behaviour without requiring it. The warm-period P4 tests are
unchanged apart from checking that the calibrator is warm. The cold period is a recorded gap, not
a property shown to be safe.

### D-c: the three undocumented routes are accepted as they are

> accept undocumented routes but manage that this decison was taken

Read as: accept them and record the decision. The design
(`docs/superpowers/specs/2026-11-12-allow-all-hold-flagged-design.md`, addendum of 2026-11-27) now
lists the three routes and amends its "not learned" list for the response-size route. The three
tests in `tests/core/test_engine_hold_routes.py` keep pinning them; their docstrings name the
decision. None of the three was measured for how much an attacker could gain from it.

### Status after these decisions

| | section 6 | now |
|---|---|---|
| unit-level expected failures (`tests/core`) | 8 | 7: T3 under revision 3's switch, and the six acceptance-scope parameters (P3) |
| replay-level expected failures (`tests/a2`) | 12 | 12, unchanged |
| open decisions | D-a, D-b, D-c, Q4 | Q4 (budget for any mechanism) |

### What this means for the proposal in section 5

Still a proposal, still not implemented, and now known to be incomplete in three ways:

- it has no part that keeps the size of an accepted repetition, which is the evidence the
  velocity-burst attack retains;
- its fusion discount on an accepted key's own hit would, by construction, lower a call-rate hit
  whenever the call-rate key is accepted, which is the kind of score the velocity-burst attack
  still has (not measured: the proposal was never built);
- nothing in it, and nothing the engine is shown, can restore the slow-drift attack. That failure
  is expected to stay red under any mechanism that uses the current inputs, and should be reported
  as open, not designed around.
