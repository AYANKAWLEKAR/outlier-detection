# 014 — Hold mode runs with three trajectory switches; the blanket start-up refusal is removed

Status: **decided by the user (2026-12-13).** When trajectory monitoring and Amendment A2 were
merged onto one branch, the engine refused `learn_flagged="hold"` together with any trajectory
switch or the `vital` detector, by a ruling made during the merge and not by spec text. The research report
`docs/superpowers/specs/2026-12-12-hold-x-trajectory-research.md` put decisions numbered 1 to 21 to the user (its section 7; its item 11a, on scoping session records by agent, is needed before `session_enforce` only and is not ruled on here). The user answered: "remove the startup refusal added in the merge so that held
call is judged alongside stream at that point still with low latency requirement. For decisions
1-20 use the reccomendation."

Hold mode stays an opt-in, experimental switch that is off by default, every trajectory switch
stays off by default, and nothing here claims hold mode is poisoning-safe. This record holds no
gate result.

## Context

Hold mode (spec Amendment A2, decision 011) and the trajectory features (decisions 009 and 010)
were each built and measured with the other off. Simply deleting the refusal would have been
wrong in both directions (report, section 2.1): a trajectory stage that lowers the response
(a provisional allow, an authority cap, a judge's allow) would have un-flagged the most anomalous
calls, which hold would then have learned in full; a stage that raises it (a gate block, a
modulated threshold, an enforced halt) would have held quiet calls under unrelated pattern keys.

Three independent designs converged on one rule, which survived six critiques: hold decides from
a scoring fact, the §6.8 band on the agent's own threshold, and never from the trajectory
pipeline's final decision; no trajectory signal ever grants, speeds up or releases learning.

## Decision

The numbers are the items of the report's section 7. Items 1 to 20 take the report's
recommendation; item 21 does not.

1. **"Flagged", for hold, is the §6.8 band on the agent's own threshold** (`fused ≥ θ − δ`), not
   the final decision of the trajectory pipeline. With the switches this record allows the two are
   the same thing, so this is wording now (spec A2.1 step 2) and becomes a code rule only when a
   decision-changing switch is ever lifted.
2. **The pattern key is built from the four fused detectors only.** A score that is reported and
   not fused (the `vital` detector) cannot name a key.
3. **The calibrator sample for a held call stays the agent's own θ.** Spec A2.1 step 5 keeps its sentence and gains one that says this θ is the agent's own threshold.
4. **A held call is a step of its session.** With `sessions` on it is recorded in its session's
   flag window, call count, verdict and fused mass with the flags of its own score, like every
   executed call. Spec A2.4 records this as prose under route 6.
5. **`learned_unscored` counts with the session gate open too.** Count only: a flagged call that
   reaches `update` without its own score is still learned in full (decision 011, open failure 13).
6. **Lifting a switch is the lifting of a refusal, not a further mechanism** (6a). The seed-0
   measurement plan of the report's section 8 is approved (6b). The lifts themselves are approved
   for `br_mode="score"`, `escalate` without a judge, and `sessions` in shadow (6c); for `vital`
   see item 17.
7. **A call that only a trajectory stage flags is learned as with hold off.** Holding it would be
   a new mechanism. No such stage can run with hold today.
8. **`authority`, `provisional` and a judge stay refused with hold.** With any of them the engine
   itself allows a band-flagged call, so hold would start deciding by recurrence under the
   oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic), where
   decision 011 requires hold to change nothing.
9. **A judge's allow is not a reviewer's label.** The engine refuses a judge with hold, as a
   constructor argument and when assigned later.
10. **The tool-kind routes are documented, not guarded** (spec A2.4, under route 6): a held call
    never writes its tool's `has_id_arg` record, and the call that follows a held call, when it is
    learned, sets `has_item_count` for the held call's tool.
11. **T-51, option (a): a halted session record is evicted after a long idle time while
    `session_enforce` is off.** The limit is the new `sess_halted_idle_ms`, 24 hours by default; where it is read, the engine refuses a value that is not longer than `sess_idle_ms`. With `session_enforce` on a halted record is never
    evicted, as before. This amends ruling T-15. `Engine.session_stats()` reports the halted
    records stored and evicted.
12. **"Seed 0" means SW1 seed 0, dataset `a455b10c705d`,** from a copy that carries
    `schemas.jsonl`. The trajectory bench seed 0 (as-written traces sha `1d4c1873497b`) is read for
    one run only, the false-halt run of item 20. Bench seed 1 is not read for this work.
13. **"Blocked", for P1 and P2, stays the score rule** (`fused ≥ θ`). No test changed.
14. **The refusal is an explicit classification of (switch, value) pairs:** lifted, refused, or
    not a trajectory switch. A switch or mode value added later without a classification fails
    `tests/core/test_engine_hold.py`.
15. **No budget for `flow_ledger` or `seq_age_discount` with hold.** Both move scores, so each
    would be a different scoring candidate.
16. **Monitoring levels, when they are built, are presets in the bench registry,** not a public
    config concept, with the admission rule that a feature which changes a score is a scoring
    variant and re-opens every measurement. No preset is added by this record.
17. **T-30 is decided before `vital` is lifted with hold.** T-30 is not decided, so `vital` stays
    refused with hold.
18. **Tool-kind hints.** For `br_mode="score"` and `escalate` the user accepts that what they
    report under hold is computed from tool-kind records that held calls starve or flip; how often
    that happens on seed 0 is reported below. For `sessions`, the measurement is also made with
    the catalog's declared tool kinds, against a hold-alone reference with the same kinds.
19. **Existing assertions changed, each approved:** the three lifted parameters of
    `test_hold_refuses_each_trajectory_switch` no longer raise, and the bookkeeping test takes the
    classification of item 14. No bar and no other assertion changed.
20. **The false-halt run on the trajectory bench seed 0 is approved,** and its result is reported
    below. The session thresholds were chosen without hold and are not changed.
21. **The blanket refusal is removed** (the report recommended keeping it and shrinking it lift by
    lift). What stands in its place is the classification of item 14.

## What the engine does now

With `learn_flagged="hold"`:

| switch or component | with hold | reason |
|---|---|---|
| `br_mode="score"` | runs | reports the blast radius; changes no score, threshold or decision |
| `escalate`, no judge | runs | marks irreversible flagged calls; without a judge it changes no decision |
| `sessions` (shadow) | runs | records and reports session flags and verdicts; blocks nothing |
| `vital` detector | allowed since decision 015 | T-30 decided on 2026-12-14 (item 17) |
| a judge | refused | its allow would be learned as if it were a label (items 8, 9) |
| `authority`, `provisional` | refused | they allow band-flagged calls (item 8) |
| `br_mode="modulate"` | refused | net-negative as built (decision 010); no safe calibrator sample |
| `gate`, `session_enforce` | refused | the rule is designed (items 1, 7); the preconditions are unmet |
| `flow_ledger`, `seq_age_discount` | refused | they move scores (item 15) |

The preconditions for `gate` and `session_enforce` are in the report's section 5.4: declared tool kinds, an owner ruling on the tool-kind routes (item 10 rules "document"), a stated rule for an enforcing caller, tests with schema hints, and for `session_enforce` also the halt-rate report under hold (now measured on seed 0), T-47 and a decision on scoping session records by agent.

## How the user's two instructions were read together

These readings are this work's, not the user's words. Each is small to change.

- "Remove the startup refusal" and "for decisions 1-20 use the recommendation" pull apart where
  the report recommends that a switch stays refused. They are read as: the blanket refusal of the
  merge is removed, and a narrow refusal stands wherever the report asks for one. Items 8 and 9
  name `authority`, `provisional` and a judge; item 15 names `flow_ledger` and
  `seq_age_discount`; item 17 names `vital`. For `br_mode="modulate"`, `gate` and
  `session_enforce` there is no numbered item: they follow from item 6c, which approves three
  lifts and no more, and from the report's section 5.4, which lists the first as "keep refused"
  and the other two as "not now". If "remove the refusal" meant "refuse nothing", these three
  are the ones to revisit.
- Item 17's recommendation is "decide T-30 first". Decision 010 gives T-30 three options and no
  recommendation, and the user has not chosen one, so `vital` stays refused with hold.
- Item 18(a) asks for declared tool kinds before `sessions` is used with hold. The engine does
  not enforce this: it does not know its tools at start-up, and what is at stake is a report
  (shadow session flags), not a decision. It is honoured in the measurement, which was made with
  and without the catalog's declared kinds. What the engine therefore allows, with kinds not
  declared, is recorded by a test
  (`tests/core/test_engine_hold_trajectory.py::test_a_learned_tool_kind_that_held_calls_starve_adds_session_flags_declared_kinds_do_not`):
  a read tool whose list-shaped responses arrive only on held calls that end their session keeps
  looking like a write, so its later calls on unseen identifiers enter their session windows
  with the `BLOCK` and `ID_FLOW_VIOLATION` flags, where declared kinds give none. In a probe
  this lasted until the hold rule accepted the key. A kind record flipped the other way can
  bring a `PREREQ_MISSING` flag forward that the identifier-flow score had out-scored; that case
  also occurs with hold off. Both add session flags in shadow; neither changes a score or a
  decision compared with hold alone. Whether declared kinds should be required is left with the
  user (`docs/next-steps.md`).
- "Still with low latency requirement": the p99 budget of 200 µs for `Engine.score` is unchanged
  and is now also measured for hold with the three switches (`tests/perf/test_latency.py`).
- The 24 hours of item 11 are this record's choice. The recommendation says "a long TTL" and
  names no value.

## What was measured

Seed 0 only: `docs/decisions/evidence/hold-x-trajectory/` (script, `results.json`, README). The
expectations and the stop rule were written before the runs (report, section 8). Fifteen replays:
eleven on SW1 seed 0 (dataset `a455b10c705d`), four on the trajectory bench seed 0.

- **Hold alone reproduces its recorded evidence** (score hash `3ba2896365fc`, every hold counter,
  the adaptation lags), and loading the dataset's schema hints changes no score, threshold, decision, hold counter or store record for it (the flags it reports do change).
- **Hold with the three switches equals hold alone** under spec §5.2 allow-all: every score,
  threshold and decision, every hold counter, the adaptation lags, and every store record that is
  not a session record. The check is not vacuous: calls were held, escalated and recorded in
  session windows in that replay.
- **Under the oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)**
  hold with the three switches has the same scores, thresholds and decisions as the three switches alone, and nothing is held (the stores differ by hold mode's own records).
- **With the catalog's declared tool kinds** (item 18) hold with the three switches again equals
  hold alone. Declaring kinds does change hold alone's scores and thresholds, as a scoring input
  would; the gate-preview cells do not move.
- **Learned tool kinds disagree with the catalog for about a third of the (agent, tool) pairs,
  with hold mode off as with it on.** On this seed the counts with hold mode on and off differ by one pair.
  So the disagreement that item 18 accepts comes from how kinds are learned, not from held calls.
- **More benign sessions warn and halt in shadow with hold mode on** under spec §5.2 allow-all,
  on SW1 seed 0 and on the bench seed 0 (item 20): a held pattern is not learned, so it keeps
  being flagged. The benign halt rates, with and without hold, are in the evidence README; all are below the 1% limit of the selection rule that decision 010 applied on the calibration partition (that rule's own choice was not adopted: the engine keeps 0.33 and 0.6), and no acceptance test applies that limit to these runs.

The stop rule did not trigger. None of this is a held-out result, and none of it bears on the
Tier-1 gate: the three switches move no score, so hold with them has hold alone's numbers and
hold alone's 14 open failures.

Not run: the three single-agent poisoning scenarios with the switches on, and a latency
measurement on SW1 (the perf test measures hold with the three switches on a synthetic stream).

## Not changed

- Every default. `learn_flagged` is `"all"`, every trajectory switch is off, `vital` is opt-in.
- Every score, threshold, decision and state record of the default engine, of hold alone, and of
  any trajectory configuration without hold, with these exceptions, all from item 11:
  - a halted session record now leaves a shadow-mode store after 24 idle hours, and a session
    that calls again after that starts a fresh record, so its verdict is no longer "halt";
  - eviction goes by the timestamps of the calls, as it already did for records that are not
    halted: a forward-dated call that falls on a sweep evicts older halted records too;
  - a configuration that opens the session gate without `session_enforce` and sets
    `sess_idle_ms` to 24 hours or more must now also raise `sess_halted_idle_ms`, or the engine
    refuses to start.
- `EngineConfig` has one more field, so `scripts/build_leaderboard.py --reuse` treats engine
  reports written before this change as stale and replays them once.
- Every bar: spec A1.7, the adaptation-lag limits, P1 to P4, the latency budget, the F2 bar for
  `vital`, the escalation-rate bar, the session thresholds.
- The 14 open failures of decision 011. This record fixes none of them.
- Held-score backfill stays disabled. No trajectory signal grants or releases learning.

## Still open

- T-30, and with it `vital` under hold.
- Everything the report's section 9 did not determine and this record's measurement did not
  settle: `docs/next-steps.md`.
- The Tier-1 gate under spec §5.2 allow-all, which this record does not move: `docs/next-steps.md`.
