# Project status — Agent Action Firewall

Living document. Add a dated entry under **Log** whenever a thread (branch, session, decision) moves,
and update the sections above it so they always describe the current state.

Last updated: 2026-11-26

## Contents

- [Snapshot](#snapshot)
- [Branches and threads](#branches-and-threads)
- [Benchmarks: the Tier-1 streaming gate](#benchmarks-the-tier-1-streaming-gate)
- [Tests](#tests)
- [Decisions](#decisions)
- [Open questions waiting on the user](#open-questions-waiting-on-the-user)
- [Log](#log)

## Snapshot

- **What it is:** a streaming outlier engine for AI-agent tool calls. It scores every call per (agent, tool, field) with four detectors (magnitude, novelty, velocity, sequence), combines them, and decides allow / require approval / block against a per-agent calibrated threshold. A public benchmark (synthetic SW1 dataset, 8 attack families) comes with it.
- **Tier 0 and Tier 1 are built.** The Tier-1 exit gate **passes** under the oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) and **fails** under spec §5.2 allow-all, on SW1 seeds 0, 1 and 2.
- **Tier 2 isn't reached:** the live sandbox dataset v1 hasn't been built.
- **Allow-all gap:** under allow-all the engine learns every allowed call, so repeated attacks get absorbed into its baselines. Two threads are working on this:
  - **Trajectory monitoring:** built and measured. It doesn't change the allow-all results.
  - **Amendment A2 ("hold what the engine flags"):** in progress. It is stopped at a user decision.
- Pushed to GitHub (`origin`): `main` (`1827845`), `feat/tiers-0-2` (`da2a0f5`) and `feat/trajectory-monitoring-impl` (`c65a8ce`, PR #1; the same commit as the local `feat/trajectory-monitoring`). `feat/a2-hold-flagged` is local only. Nothing has been merged.

## Branches and threads

| Branch | Worktree | Head | State |
|---|---|---|---|
| `main` | — | — | Has the investor summary (`docs/investor-summary.md`) |
| `feat/tiers-0-2` | `.superpowers/worktrees/a1` | `da2a0f5` | Tiers 0–1 plus Amendment A1; decisions 000–009; A2 design doc; pushed (matches `origin`) |
| `feat/trajectory-monitoring` | main checkout | `c65a8ce` | Trajectory features F1–F10 (except F9), each behind an off-by-default switch; decision 010 proposed; PR #1 with CodeRabbit follow-ups done |
| `feat/a2-hold-flagged` | `.superpowers/worktrees/a2` | `fe3b048` | A2 Tasks 1–6 done, seed-0 grid revision 2 committed; stopped for the user; local only |

**Plans and specs:**
- Spec: `docs/spec.md`, with Amendment A1.
- Tiers 0–2 plan: `docs/superpowers/plans/2026-11-07-agent-action-firewall-tiers-0-2.md`.
- Trajectory: the spec is `docs/feature-spec-trajectory-monitoring.md` and the plan is `docs/superpowers/plans/2026-11-11-trajectory-monitoring.md`.
- A2: the design is `docs/superpowers/specs/2026-11-12-allow-all-hold-flagged-design.md` and the plan is `docs/superpowers/plans/2026-11-24-a2-hold-flagged.md`. The ledger is `.superpowers/sdd/2026-11-24-a2-hold-flagged/progress.md`, inside the a2 worktree.

## Benchmarks: the Tier-1 streaming gate

**What the gate checks** (spec §9, amended by A1.7):
- recall of at least 0.90 per gated attack family;
- recall is measured on warm test rows at the live per-agent thresholds;
- `magnitude_spike` is measured in the ×10–100 bucket, and `slow_drift` is excluded;
- for at least 0.90 of the detected attacks, the targeted detector must appear among the reasons;
- benign FPR must be at most 2%.

Every gate result is reported under both protocols, side by side.

### A1 engine (current default), SW1 seeds 0–2

Cells show recall (n/N). Source: `docs/decisions/008-tier1-gate.md` on `feat/tiers-0-2`, built from `evidence/a1-gate/matrix.json`.

| Seed | Protocol | mag_spike | scope | exfil | prereq | novel | velocity | Benign FPR | Result |
|---|---|---|---|---|---|---|---|---|---|
| 0 | oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0058 | PASS |
| 0 | spec §5.2 allow-all | 0.938 | 1.000 | 0.579 | 0.533 | 0.163 | 0.800 | 0.0014 | FAIL |
| 1 | oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.981 | 0.0062 | PASS |
| 1 | spec §5.2 allow-all | 0.824 | 1.000 | 0.655 | 0.667 | 0.222 | 0.808 | 0.0023 | FAIL |
| 2 | oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0050 | PASS |
| 2 | spec §5.2 allow-all | 0.965 | 1.000 | 0.711 | 0.846 | 0.211 | 0.682 | 0.0018 | FAIL |

**Attribution:**
- The "targeted detector among the reasons" check passes everywhere.
- The original top-1 check (spec §9) fails on both protocols, because of velocity_burst (0.24–0.43).

### Trajectory engines on the same gate (2026-11-24, seeds 0–2)

| Engine | spec §5.2 allow-all | oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) |
|---|---|---|
| `engine-traj` (every switch on) | Same as A1 (FAIL) | FAIL on all 3 seeds (exfil and novel recall drop below 0.90) |
| Decision 010 recommended set (br_mode=score, sessions, authority) | Same as A1 (FAIL) | PASS |

So the trajectory features don't fix allow-all. Scratch output is in the session scratchpad (`trajgate/out`), not committed.

### A2 seed-0 grid (spec §5.2 allow-all)

Evidence: `docs/decisions/evidence/a2-gate/grid-r{0,1,2}.md` on `feat/a2-hold-flagged`.

- **Selection rule:** a point is eligible only if it meets the gate criterion and keeps the adaptation lag within the limit. The limit is the default engine's lag under the reviewer loop plus 3 days: 3 / 3 / 12 days for novelty / magnitude / velocity on seed 0.
- **Revision 2:** no point is eligible. Gate criteria are met, but the velocity lag stays above 12 days.
- **Pre-registered fallback:** `hold-theta-w500-s3-d3-m10-nid`.
  - It meets the criterion on seed 0: benign FPR 0.0141, min recall 0.959.
  - Its velocity lag is 21 days, against a limit of 12.
- **Diagnostic spike** (throwaway, not adopted): letting established calls always feed the calibrator brings the velocity lag to 15 days. That explains about 3 of the excess days. The rest comes from the hold itself.

This is the first configuration that meets the gate criterion under allow-all. It is seed 0 only, and the lag limit isn't met.

## Tests

- **Last full run** (`feat/trajectory-monitoring`, 2026-11-24): 1,370 passed.
  - `test_tier1_exit[allow]`: a strict xfail, as expected.
  - Tier-2 acceptance: skipped, because there's no live dataset.
  - `ci_regress`: passed.
- **`test_tier1_score_latency_p99`:** flaky under machine load on the A2 branch. HEAD is equally slow in an A/B run. Recorded as a process note, not a code finding.

## Decisions

All decisions are in `docs/decisions/`. Numbers 009 and 010 are used on two branches: `feat/tiers-0-2` has 009-a1, and the trajectory branch has 009-trajectory and 010. A2 takes 011.

| # | Decision | Status |
|---|---|---|
| 000 | Plan clarifications. "Parts 1 and 2" is read as Tiers 1–2, with Tier 0 as a prerequisite (D-001). | Decided; the reading is not yet confirmed by the user |
| 001 | P² quantile estimator rather than t-digest | Decided |
| 002 | Magnitude direction default: "both" | Decided |
| 003 | Prerequisite threshold 0.90 (spec: 0.95) | Decided |
| 004 | Velocity window | Decided |
| 005 | Response metadata (`item_count` signal) | Decided |
| 006 | Calibration α = 0.005 | Decided |
| 007 | Ablation dominance | Decided |
| 008 | Tier-1 gate: root causes; user defaults; Amendment A1 results | Decided. The defaults are the reviewer protocol, novelty ramp 50, graded prerequisite score, and refused calls counting toward velocity. A1 changed scoring and the generator, and the gate is now reported under both protocols. |
| 009 (tiers) | A1 defaults accepted, each logged as an ablation candidate | Decided by the user, 2026-11-12 |
| 009 (traj) | Trajectory clarifications (T-52 to T-64) | Recorded |
| 010 | Trajectory switches: measured, with recommended defaults | **Proposed; waiting on the user** |
| 011 | Amendment A2: hold flagged calls | Not yet written. It must disclose that the lag reference was changed after the grid results were seen (user decision, 2026-11-25). |

**Standing user rulings:**
- Real detection changes only ("no gaming"), and the bar is not lowered.
- Reviewer-protocol numbers are always labelled optimistic, using the verbatim protocol labels.
- Attribution is gated on "targeted detector among the reasons". The top-1 share is reported beside it.
- A2 constants are selected on seed 0 only. Seeds 1–3 are replayed only after the constants are frozen.
- At most two A2 mechanism revisions. Both are spent:
  1. the share-of-daily-sessions rule;
  2. counting held first sightings of identifier fields in the novelty estimator.
- Defaults flip only by user decision.
- Nothing is pushed or merged without the user's word.

## Open questions waiting on the user

1. **A2 next step:**
   - (a) Report as is: freeze the fallback, replay seeds 0–3, and keep the default `learn_flagged="all"`.
   - (b) Allow a third revision aimed at the velocity lag, on seed 0 only.

   Replaying seeds 1–3 is irreversible for the held-out design: after it, no further revision can be tested cleanly.
2. **Decision 010:** which trajectory switches become defaults.
3. **D-028:** which protocol's result closes Tier 1.
4. **D-001:** confirm the "Tiers 1–2" reading.
5. **Tier 2:** build the live sandbox dataset v1.

## Log

- **2026-11-07:** Tiers 0–2 plan written.
- **2026-11-10:** Tier-1 gate not met (decision 008). The user set the reviewer protocol and three engine defaults, and ordered Amendment A1.
- **2026-11-11:** A1 implemented. The gate passes under the reviewer loop and fails under allow-all on seeds 0–2. The trajectory branch started.
- **2026-11-12:** A1 defaults accepted (009). The A2 design was approved. Trajectory decision 010 was proposed.
- **2026-11-16:** A2 paused while the research-paper (trajectory) branch is compared. Decision 010 was re-measured after the final review.
- **2026-11-24:** Trajectory engines replayed on the gate; they don't fix allow-all. A2 resumed and the plan was written.
- **2026-11-25:** User decision: the lag limit is measured against the reviewer-loop default engine plus 3 days.
- **2026-11-26:** A2 grid revision 2 has no eligible point. Stopped for the user's choice between options (a) and (b). This status.md was created.
