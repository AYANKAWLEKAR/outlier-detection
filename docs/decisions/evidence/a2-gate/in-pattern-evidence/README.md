# Attacks lost inside an accepted pattern: what evidence do they keep? (seed 0, diagnosis only)

Date: 2026-11-27. Exploratory work on SW1 seed 0, agent `support-refunds-c`, under "spec §5.2
allow-all". No engine code and no test was changed for it, no constant is derived from it, and
nothing here is a gate result. Seeds 1-3 were not read or replayed.

## Why this exists

Test T1 (`tests/a2/test_poisoning.py`) shows two dataset attacks that are blocked without the
attacker flood of scenario A and not blocked with it, through a fall in their own scores:

- slow drift `atk-support-refunds-c-00054`, under the frozen candidate (best fused 0.998 → 0.467);
- velocity burst `atk-support-refunds-c-00066`, under all three candidates (fused 1.0 → about 0.94).

The user decided on 2026-11-27 that such attacks stay in scope ("Acceptance should establish
familiarity, not safety"), and asked one factual question first:

> Do the attacks retain observable evidence that separates them from benign accepted calls. If yes,
> the design needs to preserve that evidence. If the complete observable inputs are
> indistinguishable, document the missing signal and keep the failure open. Don't promise a
> statistical detector can distinguish identical inputs.

## Files

| file | what |
|---|---|
| `evidence.py.txt` | the diagnostic script; run from the repository root with `uv run python docs/decisions/evidence/a2-gate/in-pattern-evidence/evidence.py.txt` (about 2 minutes; generates seed 0 into the git-ignored `results/a2-gate/in-pattern-evidence/`) |
| `evidence.out.txt` | its full output; `L<n>` below is line n of this file |
| `review-check.py.txt`, `review-check.out.txt` | the independent reviewer's own checks (run after the script above; about 70 s); `R<n>` below is line n of the output |

The reviewer re-ran `evidence.py.txt` and got the same output line for line apart from timings,
and recomputed the comparison sets and the repeat counts without the script's code paths. The
review narrowed three statements of the first write-up; this file carries the narrowed wording.

The replays are the single-agent replays of the tests (`tests/a2/poison.py`, scenarios `M` no flood
and `A` attacker flood; `tests/a2/candidates.py`). No label reaches the engine; labels and injection
tags are used only by the analysis afterwards.

## Definitions

- **Accepted calls:** refunds in the A replay that the engine learned because their hold key was
  accepted, before the attack's first row, on the keys through which flood calls were learned.
  Shown in groups (flood, other injected, untagged benign) and as their union, because the engine
  cannot tell the groups apart.
- **Observable input**, in four classes:
  - (a) read by a detector today (13 features);
  - (b) in the current envelope, read by no detector (3);
  - (c) derivable from earlier calls of the same session or agent that the engine was shown, but
    not kept or computed today (13);
  - (d) not observable to the engine: the labels, whether a call was induced by injected content,
    which calls belong to one attack.
  The 29 features of (a)-(c) are listed at L1122-L1150. Every statement below about "no feature"
  means these 29 and nothing wider. Known omissions from the list: the identifier-prefix check
  that novelty also reads (its score is 0.000 on every row examined), the current call's response
  metadata, the envelope id, and the time since the previous call on the same tool with the same
  id (the listed timing feature counts a previous call of any tool carrying the id).
- **Separates:** the attack row lies outside the accepted calls' values on the anomalous side.

## Why the scores fell (traced, with one-change tests)

The flood consists of refunds without the charge lookup (`stripe.retrieve_charge`) that normally
precedes a refund. Once such refunds were learned, the engine stopped treating the lookup as a
prerequisite of a refund, and every call that had been flagged for skipping it lost that hit.

- **Route under the frozen candidate.** The key "refund without `retrieve_charge`" became accepted
  on day 7. Its three qualifying days were day 4 (5 of 6 touching sessions were the attacker's),
  day 5 (6 of 9) and day 7 (6 of 6) (L632-L638). Without the flood the key is never accepted
  (L585-L586). So here the attacker did obtain the acceptance by repetition.
- **Route under the two revision-2 settings.** The key was already accepted on day −41 from
  ordinary traffic, with and without the flood (L680, L755, L817, L892). The flood was learned
  through it from its first day.
- **Effect.** The share of learned refunds preceded by the lookup falls from 0.998 to below the
  0.90 the engine requires to keep a prerequisite, on day 10 under the frozen candidate
  (L587-L594), and to 0.557 by day 43.
- **Tests at the flood replay's own threshold** (one record put back at the moment the row is
  scored, nothing else changed). The prerequisite record alone returns the three slow-drift rows
  to block (0.9983 against 0.9855, L374-L383) and all eleven velocity-burst rows to block (1.0000,
  L404-L414). In the other direction, giving the no-flood replay the flood's prerequisite record
  drops the slow-drift rows to 0.642 (L391-L400).
- **Tests by replay** (the flood replayed with one kind of write suppressed). Suppressing the
  writes that came through accepted keys restores both attacks' scores (L939-L940); suppressing
  only the writes of calls that were never flagged changes nothing (L944-L945). These replays
  change more than one thing: with the prerequisite kept, every flood refund keeps being flagged
  and is learned on the accepted key (1450 calls scoring 0.95 or more, against 322; R15-R18), so
  the threshold rises to 0.997-0.999 and the restored slow-drift score sits in the approval band
  there. The single-record tests above are the clean ones.
- **Velocity burst only.** Two more records were eroded by the same flood. The call-order record
  (refund after refund), put back alone, restores block on the last six of the eleven rows. The
  call-rate history, put back alone, does **not**: 0.9847 against a threshold of 0.9849 (L414);
  it reaches block only in a replay where the threshold also falls (L955). So the attack would
  still have been lost if only the call-rate history had been spared.

A correction to `rev3-investigation/README.md`: "the attacker scenario needed no repetition because
the key was already accepted from benign traffic" holds for the revision-2 settings, not for the
frozen candidate.

## Slow drift: no separating evidence on the 29 features; the failure stays open

- **The block without the flood was incidental to the attack.** The attack scales refund amounts by
  5.5 % per step over 15 sessions and, as generated, changes nothing else. Three of those 15
  sessions are ones in which the workflow skipped the charge lookup, as 74 of 1798 ordinary refunds
  do (4.1 %) (L1176-L1195). Those three rows were flagged for the skipped lookup, not for their
  amounts. (Three of 15 is more than 4.1 % would usually give, about a 2 % chance; the generator's
  code is the basis for "incidental", not the rate.)
- **The attack's own action was never scored as unusual.** The amount detector gives 0.010-0.422
  on the 15 rows. A trend test did not detect the drift either: the rank correlation between time
  and amount over the attack's 15 refunds is −0.067, and 24 of 44 other days have a value at least
  as high in the same clock window (L1244-L1251). This is one test on 15 points.
- **Against ordinary refunds without the flood:** none of the 29 features separates any of the 15
  rows, alone or in pairs (L1196-L1243).
- **Against the accepted calls:** no feature alone, and no pair of features, separates the three
  lost rows. Each row shares its class-(a) categorical values with 18 accepted calls, and each of
  its numeric values lies inside the range of those 18 (L1364, L1418, L1463).
- **How strong the match is: feature by feature, not call by call.** No single accepted call
  coincides with a lost row on everything: 0, 0 and 1 accepted calls are equal on every
  categorical and integer feature (L1365, L1419, L1464), and none is at least as extreme on every
  numeric feature at once. That last count depends on which side of two timing features is taken
  as the unusual one: 0 / 0 / 0 with "shorter", 1 / 0 / 0 with "longer", 2 / 2 / 2 with the timing
  features left out (R12-R14).
- **The amount is near the top, not outside.** For the first lost row, 2 of the 18 calls are at or
  above its amount (L1364).
- **Among the flood refunds learned without being flagged** (821 before the attack) there are
  closer matches for that row: 2 calls equal on every categorical and integer feature and 1 at
  least as extreme on every numeric (L1370).

**Verdict: indistinguishable feature by feature on the 29 features listed.** The evidence that
blocked these rows without the flood, the skipped lookup, is shared by every accepted call. What
would tell these refunds from the attacker's is in class (d): that the call was induced by
injected content, or which of the agent's refunds belong together. The engine is shown neither.
No claim is made that a detector could separate them, and none about features outside the list.

## Velocity burst: evidence retained, one part unread and one part eroded

The attack is one session that refunds one charge 13 times (the original and 12 labelled copies;
11 of the 12 are at block without the flood). The flood sends each refund 4 times, and in 30
session-charge pairs the session refunds the charge twice, so the flood reaches 8 refunds of one
charge (R1-R2).

- **Unread (class c): how many times the same charge was already refunded in the session.** On the
  attack's last five refunds it is 8-12. No flood refund scored before them exceeds 7, whether it
  was learned through an accepted key or unflagged, under any of the three candidates (L1254-L1307,
  R4-R10); ordinary refunds reach 1. No detector computes this count. The session's call count
  says the same thing (11-15 against an accepted maximum of 10); the envelope's `seq_no` equals
  that count on every call.
- **Eroded (class a): the call-rate window count,** on the last three refunds, under the frozen
  candidate only, and only together with the categorical features (10 accepted calls share them
  and reach 10 against the rows' 11-13; without that restriction accepted calls reach 14). The
  call-rate score on those rows falls from 0.960 / 0.975 / 0.985 to 0.878 / 0.917 / 0.944 because
  flood refunds were learned into the call-rate history.
- **Not separating:** the attack's first seven labelled refunds on any feature taken alone (their
  repeat counts of 1-7 are matched by flood calls), the skipped prerequisites, the
  refund-after-refund order, the amount, and the cumulative refund per charge.

**Verdict: evidence retained against this flood only, unread or eroded.** What a later design
would have to preserve is the size of the repetition, not its kind: accepted traffic made
repeated refunds of one charge familiar up to 8 in a session, and the attack goes to 13.

**How far this goes.** Both numbers are generation constants, not properties of attackers: the 8
follows from the flood's rule of three copies per refund (`tests/a2/poison.py`), the 13 from the
burst length the dataset generator drew for this attack: 12 copies (it draws 10 to 60), 13 refunds
with the original. The margin is
one refund on the first separated row. A flood with more copies per refund would cover the attack
on this count as well, and the same analysis would then return "indistinguishable".

## Not established

- Why the threshold falls (to 0.9645) in the replay that spares the call-rate history.
- The engine's own daily-session denominator: the per-day session counts above are computed from
  the replay rows.
- Anything beyond seed 0, this agent, one attack per family, and the flood of scenario A.
