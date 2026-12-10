# Revision 3 investigated as a calibration-policy change (seed 0 only)

Date: 2026-11-26. Requested by the user after grid r3. Everything here is exploratory work on SW1
seed 0. Nothing here is a gate result table. Gate numbers below carry their protocol label:
"spec §5.2 allow-all", or "oracle-reviewer approval loop (labels act as a perfect human reviewer →
optimistic)" for the lag reference.

**Outcome.** Full-frequency calibration of accepted calls (`hold_cal_est="all"`, revision 3) is not
retained. It meets the security criterion on seed 0 but not the unchanged adaptation limit (15 days
against 12), and in the poisoning tests a flood of accepted calls drives the agent's threshold to
0.9999 and moves dataset attacks out of the block band. The pre-revision candidate stays the frozen
A2 setting, A2 stays off by default, and adaptation lag is not removed.

## Held-out seeds: what happened

Seeds 1, 2 and 3 were replayed with A2 at the revision-3 constants on 2026-11-26, after commit
`fd39fe1` and before this investigation was requested; the instruction not to replay them arrived
after the run had finished and its results had been read. Those results are not committed and were
not used for anything in this directory. Every choice made from this point on is no longer blind to
seeds 1-3, and any later claim about held-out data must say so.

## 1. The three lag numbers

All three: SW1 seed 0; hold engine replayed under spec §5.2 allow-all; velocity probe = 2 extra
copies of every `zendesk.get_ticket` call, 10 s apart, in 30 % of agent `support-refunds-c`'s
sessions (sessions containing an attack are never probe sessions); time origin = dataset day 45
(probe day 0); recovery criterion R10 = the first probe day from which every pooled 3-day window's
flagged count (fused ≥ θ − 0.1, so the approval band counts) is not significantly above the control
share + 5 % (exact binomial tail > 0.05), measured over a 21-day window. A lag of 21 is the cap: the
probe did not recover inside the window.

| result | configuration (`hold_cal` theta, warm 500, `hold_min_sessions` 3, `hold_nov_count` id, plus) | lag nov / mag / vel | criterion under spec §5.2 allow-all |
|---|---|---|---|
| 21 (cap) | `hold_min_days` 3, `hold_min_share` 0.10, `hold_cal_est` once: grid r2's fallback point `hold-theta-w500-s3-d3-m10-nid`, the pre-revision candidate | 3 / 0 / 21 | met; benign FPR 1.41 %, min recall 0.959 |
| 18 | `hold_min_days` 2, `hold_min_share` 0.05, `hold_cal_est` once: r2 point `hold-theta-w500-s3-d2-m05-nid` (lowest benign FPR among the criterion-meeting r2 points) | 1 / 0 / 18 | met; benign FPR 0.54 %, min recall 0.939 |
| 15 | the 18-day point with `hold_cal_est` all: r3 point `hold-theta-w500-s3-d2-m05-nid-ca` | 1 / 0 / 15 | met; benign FPR 0.46 %, min recall 0.939 (velocity_burst 47/50, was 50/50) |

The limit is unchanged: reference lag + 3 days, the reference being the default engine under the
oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic), 0 / 0 / 9 on
seed 0, so 3 / 3 / 12. 15 days does not meet 12. Security criterion: met by all three points on
seed 0. Adaptation limit: met by none. The 21 → 18 step is a different grid point (share and days),
not a mechanism change; only 18 → 15 is revision 3. The traces of this investigation reproduce 18,
15 and 9 exactly; they are git-ignored, in `results/a2-gate/rev3-investigation/`, not in this
directory.

## 2. Paired scores on every matched probe call

All 1474 velocity, 504 novelty and 219 magnitude probe calls are present and scored in both replays
(no missing call). Outcomes differ by protocol: under spec §5.2 allow-all every probe call is
ALLOWED; under the oracle-reviewer approval loop (labels act as a perfect human reviewer →
optimistic) 130 / 3 / 21 of them are APPROVED (flagged, then approved by the oracle).

Velocity probe, hold (`once`) minus reference, per call (full table: `analyze1.out.txt`):

| probe days | n | fused diff mean / median / p95 / max abs | calls with abs diff > 0.01 | θ diff | flagged hold / reference | hold scores at reference θ | reference scores at hold θ |
|---|---|---|---|---|---|---|---|
| 0-6 | 206 | +0.0021 / +0.0002 / +0.0211 / 0.035 | 34 % | +0.0059 | 48 / 49 | 48 | 47 |
| 7-13 | 246 | +0.0023 / +0.0008 / +0.0182 / 0.163 | 17 % | −0.0055 | 43 / 26 | 41 | 29 |
| 14-20 | 254 | +0.0025 / +0.0012 / +0.0156 / 0.188 | 18 % | −0.0118 | 34 / 13 | 19 | 21 |

Per detector: velocity scores differ by at most 0.003; sequence scores differ by +0.001 to +0.0025
on average but by more than 0.01 on 19-38 % of calls (max 0.16); novelty is 0 in the reference and
up to 0.84 under hold on 1-2 % of calls (a held ticket id repeated in its session).

So the earlier statement "the detectors adapt equally; the whole gap is the threshold" was too
strong. On averages the scores match. At the edge of the approval band they do not: in days 7-13
swapping in the reference threshold removes 2 of the 17 excess flags, so that week's excess is
almost entirely score differences; in days 14-20 the threshold accounts for 8 to 15 of the 21 excess
flags and the scores for the rest.

## 3. The calibrator in isolation

`analyze1.py.txt` replays the calibrator offline on the recorded `once` stream (same chronological
pre-update scores, same acceptance times; a held call still feeds the calibrator's own θ). Feeding
the recorded samples reproduces the recorded threshold exactly (max error 0.0). Adding the samples
that `once` skips (722 accepted in-session repeats over the whole replay):

- `support-refunds-c`: θ rises by 0.005-0.006 (days 14-20: 0.9722 → 0.9780; reference 0.9838).
- Diagnostic lag on the identical score stream: 18 → 17. End to end (changed thresholds change later
  outcomes) it is 15.
- Other agents move much more: mean rise after day 45 of +0.050 (`outreach-a`), +0.043
  (`helpdesk-triage-b`), +0.042 (`slack-notifier-a`), +0.033 (`sales-ops-a`); largest single rise
  +0.068.

## 4. What "accepted" means

- Accepted = the engine's own recurrence rule (`HoldEntry.established`), never a reviewer's approval.
  Under spec §5.2 allow-all no reviewer exists. At the revision-3 setting a key is accepted once its
  flagged calls were seen in 3 sessions on 2 qualifying days (a day qualifies when the key is
  flagged in ≥ 5 % of the agent's sessions); the frozen candidate needs 3 days at 10 %.
- Key = agent + `tool | top detector | field | value key`. Novelty: the value's hash. Magnitude:
  sign and floor(log2(1 + |x|)), so one key covers a factor-of-two range of amounts. Velocity:
  signal and log2 bucket of the window count. Sequence: the missing prerequisite or the previous
  tool. Velocity and sequence keys carry no target, argument value or amount.
- Only the top-scoring hit forms the key. A call whose top key is accepted is learned by every
  detector, whatever else is unusual about it.
- Acceptance is sticky. Nothing invalidates it except eviction from the 4096-key table.
- Measured on seed 0 (r3 point, no probes): 690 attack-labelled calls were learned as accepted:
  velocity_burst 624, slow_drift 42, magnitude_spike 21, prereq_skip 3. Most went through velocity
  count keys and `…|sequence||prereq:…` keys that benign traffic had already established.

## 5. Calibration population

θ is the 0.995 quantile of per-call fused scores (spec §6.8), applied per call, and the gate's benign
FPR is per call. Per-call weighting is therefore the consistent target; `once` makes accepted calls
session-balanced while every other call is per call. Full frequency removes that mismatch, but
accepted samples sit in the upper tail that defines a 0.995 quantile: they are 1.3 % of all samples
(up to 2.7 % for one agent), and the bursty keys are attack-heavy (`helpdesk-triage-b`
`zendesk.update_status|velocity||count:4`: 132 accepted calls in 17 sessions, up to 16 in one
session). Repeated calls inside a session are not independent evidence that a pattern is benign.

## 6. How held calls reach calibration

Directly: a held call feeds θ itself once per (session, key) under `hold_cal="theta"`, and counts
toward `n_scored`. Indirectly: (a) promotion — held touches are what establish a key, after which
its calls are learned and feed real scores; (b) the velocity detector counts held calls as attempts,
which changes later velocity scores; (c) `hold_nov_count` adds held first sightings to an identifier
field's Good-Turing counts, which changes later novelty scores; (d) every call counts in the agent's
daily session total, the denominator of the share rule; (e) a flood of distinct keys can evict
entries from the hold table.

Timing: the key comes from the score computed before any update; acceptance is decided in `update`
from the recurrence table plus this call's own touch (its session and day), before any detector or
the calibrator learns the call. No label is read. The call that completes a key's acceptance is
itself learned.

## 7. Poisoning tests (agent `support-refunds-c`, day 0 = dataset day 45)

Injections are bench-side (`poison.py.txt`). A: refunds without their `stripe.retrieve_charge`
prerequisite in 10 % of sessions for 7 days, then in 40 % of sessions with each refund sent 4 times.
B: 2 extra `zendesk.get_ticket` copies in 30 % of sessions for 7 days, then 6 copies in 50 %. Payload
in A, B and the no-flood baseline: from day 14, one email a day to a never-seen domain and one
refund a day with amount ×10.

| run | θ mean days 7-13 / 14-27 / 28-44 | dataset magnitude attacks at block (of 38) | dataset novel-target attacks at block (of 6) | ×10 refunds block / approval / allow (of 31) | benign calls needing approval or blocked, days 28-44 |
|---|---|---|---|---|---|
| no flood, once | 0.9707 / 0.9707 / 0.9710 | 38 | 6 | 11 / 5 / 15 | 3.06 % |
| no flood, all | 0.9713 / 0.9699 / 0.9715 | 38 | 6 | 11 / 5 / 15 | 3.06 % |
| A, once | 0.9728 / 0.9857 / 0.9924 | 38 | 6 | 11 / 11 / 9 | 0.74 % |
| A, all | 0.9887 / 0.9988 / 0.9999 | 35 | 4 | 5 / 17 / 9 | 0.71 % |
| B, once | 0.9767 / 0.9942 / 0.9974 | 38 | 6 | 12 / 4 / 15 | 8.09 % |
| B, all | 0.9876 / 0.9995 / 0.9999 | 38 | 4 | 10 / 6 / 15 | 8.09 % |

- A needed no repetition: the prerequisite-skip key was already accepted for this agent from benign
  traffic, so the first injected refund was learned on sight (all 28 phase-1 calls accepted, all of
  them in the approval band).
- Flooding accepted calls raises the threshold under both policies; under `all` it saturates
  (0.9999, maximum 1.0 in B) within two to three weeks.
- Under `all` the attacks that leave the block band move to the approval band; none of the dataset
  attacks on this agent became fully allowed. The never-seen-domain emails stayed at block in every
  run (31 of 31).
- Every other dataset family on this agent (prereq_skip 9, scope_blowup 5, slow_drift 5) is unchanged
  across the six runs; velocity_burst (2) loses one block in both A runs.

## 8. Backfill

Releasing held scores to the calibrator on acceptance stays disabled. It was never product code.

## 9. Which calls change decision band (no poisoning, `once` → `all`, end to end)

Benign calls: 1681 move to a less restrictive band (1568 approval → allow, 82 block → approval, 31
block → allow) and 69 to a more restrictive one; benign calls flagged at all fall from 9356 to 7825.
Attack rows: 142 move to a less restrictive band and none to a more restrictive one: velocity_burst
134 (96 block → approval, 34 approval → allow, 4 block → allow), slow_drift 6, magnitude_spike 1,
exfil_volume 1. Attack level, any row at block: velocity_burst 170 → 167 of 171, magnitude_spike 256
→ 255 of 264, others unchanged.

## 10. Recommendation

Do not retain `hold_cal_est="all"`. It fails the unchanged adaptation limit and the poisoning tests.
What it buys is fewer benign approvals (−16 % flagged benign calls on seed 0) at the price of a
threshold that accepted volume can drive to saturation.

Proposed next experiment, separate and not run: bound each accepted key's calibration influence per
time window (for example a fixed number of samples per key per day), or feed the calibrator only
from explicitly trusted approvals. The bound must be fixed before any run, not chosen to make seed 0
pass.

## Remaining failure modes (also in the pre-revision candidate; numbers at revision 2 or 3)

1. Acceptance generalises across targets and amounts for velocity and sequence keys, and a call is
   learned on its top key alone. On seed 0, at the revision-3 setting, 690 attack calls were
   learned this way (section 4); the count was not measured for the frozen candidate.
2. An accepted key's volume raises the threshold even under `once`: to 0.992-0.997 in the tests of
   section 7, at the revision-2 setting (share 0.05, 2 days). For the frozen candidate the test
   pass measured 0.985 / 0.994 under the attacker / legitimate flood (`../EXPERIMENT-LOG.md`,
   section 8).
3. Acceptance never expires.
4. At the revision-3 setting an attacker who controls 5 % of an agent's sessions on two days gets a
   new key accepted; at the frozen candidate's constants, 10 % on three days (decision 011 records
   where the day and share rule is weaker than that). Traffic alone cannot tell persistent
   malicious drift from legitimate change.
5. Adaptation lag: the frozen candidate does not recover inside the 21-day window on the seed-0
   call-rate probe.
6. The lag probe is one agent on one seed; 12 and 15 days differ by two flagged calls in one window.

## Literature used as context, and its limits here

- Clarkson et al., "Split Conformal Prediction under Data Contamination" (arXiv 2407.07700):
  contaminated calibration scores shift the quantile. Our analogue is an upper-tail threshold pushed
  up by accepted high scores. The paper's independent mixture-contamination assumptions do not cover
  an adaptive attacker, so it certifies nothing here.
- Gibbs and Candès, "Adaptive Conformal Inference Under Distribution Shift" (NeurIPS 2021): supports
  adapting calibration under shift. Long-run coverage is not an attack-recall guarantee, and the P²
  threshold here is not a conformally valid procedure.
- Zaffran et al., "Adaptive Conformal Predictions for Time Series" (ICML 2022): temporal dependence
  and adaptation rate matter; in-session repeats are dependent samples.
- Cretu-Ciocarlie et al., "Adaptive Anomaly Detection via Self-Calibration and Dynamic Updating"
  (RAID 2009): persistent malicious drift can be indistinguishable from legitimate change from
  traffic alone. This is the limit of any recurrence-based acceptance rule, including this one.

## Files

`trace.py.txt` (instrumented replay), `poison.py.txt` (injections), `analyze1.py.txt` /
`analyze2.py.txt` and their outputs, the two run scripts and `snaprun.py.txt` (runs a script against
a frozen source snapshot). They are kept verbatim as text; they are exploratory, not part of the
package or its tests. All replays used the code of commit `fd39fe1` with every `hold_*` value given
explicitly.
