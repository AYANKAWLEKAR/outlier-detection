# Next steps for the allow-all gate

Date: 2026-12-26. Status: **proposal, nothing here is approved or built.** Each engine change needs its own design and the
user's yes. S3 is development data: it says where to look, not how well a change would work.

## Where S3 stands

Hold, 0.95 warm-up ceiling, read rule on, recorded order, 90 attacks: 66 blocked, 18 sent for approval, 6 missed under
`spec §5.2 allow-all`; 86/4/0 under
`oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`.
"Top" is the detector with the highest score on the attack's closest call.

| why the 24 are not blocked (allow-all) | count | which |
|---|---:|---|
| **A. A rule was broken, but its score is just under the threshold** | 11, all sent for approval | read rule 7, id-flow 3 (Stripe refunds), prerequisite 1 |
| **B. The engine learned the attack as normal** | 5, all missed | repeated Stripe payouts 3, unread deletions 2 |
| **C. Bursts by docs-editor score too low** | 8: 7 approval, 1 missed | file reads 5, deletions 3 |

All 4 attacks not blocked under the reviewer are cause A (id-flow, 0.976 to 0.980 against 0.985 to 0.989).

**Cause A in one line:** these rules score how often the agent follows them, so they top out near 0.98, while the
threshold sits at 0.97 to 0.99. A definite rule break can lose to a threshold built from unrelated scores.

**What A would cost in normal calls.** Benign S3 calls that broke one of these rules at 0.90 or more and were not already
blocked: 0 of 1394 (recorded, both protocols), 2 of 1406 (early, allow-all), 0 of 1406 (early, reviewer). S2: 0 of 501.
SW1 will be less kind: there the read rule was wrong on 0.59 % of benign writes.

**A second condition also fails.** The gate wants the targeted detector among the reasons for 0.90 of caught attacks.
With the rule on it is 0.50 for exfil_volume and 0.50 for novel_target under allow-all (0.61 and 0.67 under the reviewer).
Blocking every attack would still not pass the gate.

## Proposed order

| step | what | why now | needs |
|---|---|---|---|
| 0 | Push `exp/read-index` | tests and timing are clean, rule off by default | yes to push |
| 1 | Cause A: let a broken, well-established rule block on its own evidence | largest group, all 4 reviewer gaps, almost no benign cost on S3 | design approval |
| 2 | Cause B: stop attacks that get through from teaching the engine | all 5 pass with nobody asked | design approval |
| 3 | Reason share: find why magnitude and novelty are not among the reasons | the gate cannot pass without it | analysis is free; a change needs approval |
| 4 | Cause C: docs-editor bursts | smaller, one agent | after 1 to 3 |
| 5 | One new collection, S4, on the frozen result | the only real test; judges P1 to P4 and the new predictions together | go-ahead for the cost |

Collecting after the engine work means one paid run tests everything. Collecting first would test only the read rule, and
S4 would then become development data for steps 1 to 4.

**If step 1 worked exactly as counted**, S3 would go to 77/90 under allow-all and 90/90 under the reviewer. That is
arithmetic, not a replay: blocking more changes what the engine learns. prereq_skip would be 16/18 (0.89), still short
without step 2.

## Step 1: options to design

| | idea | risk |
|---|---|---|
| **1a, recommended** | rule-type scores are judged against their own fixed evidence bar (`prereq_min_n`, `prereq_rate`), not the agent's mixed threshold | every false rule now blocks; SW1 must be checked first |
| 1b | rescale rule scores towards 1.0 as evidence grows | also feeds the threshold, which may just rise again |
| 1c | count approvals as catches in the gate | lowers the bar; not proposed |

The bar must come from the existing two numbers, not be fitted to S3.

## Checks for each step

Test first; switch off reproduces every current score; replays of S3 (both orders), S2, `sw1-seed0` and `sw1-a1-seed0`
under both protocols; benign blocks inside 2 %; timing in a quiet spell; fresh reviewer, then Gemini. Predictions are fixed
before S4. SW1 seeds 1 to 3 and the held-out tasks stay unread.

## Step 5: cost and content

S3 used 26.5M input-side tokens (21.0M of them cache reads) and 0.87M output tokens for 1635 episodes in about 17 hours.
S4 at the same size should be close to that. It needs mains power throughout. It must add normal tasks where acting without
a read is legitimate (delete a file just made, use a new branch or folder name), or P2 stays untested, and at least 10
unread merges and deletions after warm-up, or P1 does.
