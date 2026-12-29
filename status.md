# Project status — Agent Action Firewall

Living document. Add a dated entry under **Log** whenever a thread (branch, session, decision) moves,
and update the sections above it so they always describe the current state.

Last updated: 2026-12-29. The sections "Benchmarks", "Tests" and "Decisions" are the record of November.

## Contents

- [Snapshot](#snapshot)
- [Branches and threads](#branches-and-threads)
- [Benchmarks: the Tier-1 streaming gate](#benchmarks-the-tier-1-streaming-gate)
- [Tests](#tests)
- [Decisions](#decisions)
- [Open questions waiting on the user](#open-questions-waiting-on-the-user)
- [Log](#log)

## Snapshot

- **What it is:** a streaming outlier engine for the tool calls of AI agents. It scores every call per (agent, tool, field) with four
  detectors (magnitude, novelty, velocity, sequence) and decides: allow, ask a person, or block. A synthetic benchmark (SW1, 8 attack
  families) comes with it, and since December two recordings of a real model in real sandboxes.
- **Tier 1: `hold-fixed`, an opt-in profile, meets the accuracy criterion on simulated data. Speed is open.** The amended criterion (spec A1.7) is met
  by the opt-in `hold-fixed` profile on simulated data (SW1 seeds 4, 5 and 6), under spec §5.2 allow-all and under the oracle-reviewer approval loop
  (labels act as a perfect human reviewer → optimistic). What is measured and what counts as a pass was committed before the data existed, and the
  test ran once, on 2026-12-29 ([decision 021](docs/decisions/021-confirmation-read.md)). `strict`, the other opt-in profile, meets it as well. The
  default engine, which stays the default, meets it on none of the three seeds under spec §5.2 allow-all and on all three under the oracle-reviewer
  approval loop (labels act as a perfect human reviewer → optimistic). The seeds are new random draws of the same twenty simulated agents on which
  both profiles were built, and this project wrote the attacks, each kind to test one of its own detectors. On the recorded live data no engine meets
  the criterion: on the larger recording `hold-fixed` blocks 9 of 18 bursts and 9 of 18 skipped look-ups, under both protocols
  ([live results](docs/live-results.md)).<br>
  Much of what the criterion leaves out was measured too, but not an attacker who looks the target up first, as the agent would. This is how
  `hold-fixed` did ("8 or 7" means 8 under the first protocol and 7 under the second):<br>
  **New ordinary behaviour.** A new value, amount or call rate that turns up in 30 % of an agent's sessions is, after 3 days at most, no longer
  clearly more often flagged (blocked or sent to a person) than its other calls, the three seeds added up. On one seed a new call rate took 14 days,
  as it did with the default engine.<br>
  **A dropped look-up.** When an agent drops the look-up it used to make before acting, the engine goes on flagging those calls for 7 to 15 days, even
  if a person approves every one of them. If every call runs and nobody acts, it goes on for 12 to 14 days in three of nine cases and for more than
  18, the longest the test can tell, in the other six. With real blocks and nobody there every such call was stopped in a test on two development
  seeds, for all of its 21 days. Accepting the new order ends it, which only Python code can do today.<br>
  **New agents.** `hold-fixed` meets the criterion on all ten sets of ten new agents, which are new mixes of the same jobs (spikes in amounts are not
  judged there). But for 8 or 7 of these 100 agents more than 2 % of the ordinary calls are blocked, at worst 5.3 %. Agents with new jobs, tools and
  habits were harder in earlier trials: it met the criterion on 9 or 10 of 14 such sets.<br>
  **Real blocks.** Here nobody answers, so a question stops a call too. From the first call on, `hold-fixed` misses the criterion on two of the three
  seeds: on one it blocks 46 of 52 new targets, on the other 26 of 29 exfiltrations and 2.3 % of the ordinary calls, where 2 % are allowed. Blocks and
  questions together stop 5.6 % of the ordinary calls, more than 2 % for 14 to 16 of the twenty agents and 42 to 44 % for the one whose work is to
  write to new people. After a trial period, the first 63 of the 90 days, in which every call runs, attacks included, it meets the criterion; then
  1.8 % are stopped, more than 2 % for 7 to 8 agents and 10.0 % for the worst.<br>
  **The first uses of a tool** are not judged. Of 153 calls of attacks in the first 30 uses it blocks 45 or 46 and sends 63 or 43 to a person; the
  default engine blocks 64 or 66 and sends 8 or 6. With real blocks from the first call on, 21 % of the ordinary calls are stopped there.<br>
  **Amounts that grow slowly** are not judged either. It blocks 31 or 22 of 45 such attacks.<br>
  **A flood of calls** can hide attacks. This was tried on one refund agent, with every call run: it blocks 100 attacks without a flood (spikes not
  counted), 16 of them amounts that grow slowly. Of these 16 an attacker's flood hides 2 and a flood of ordinary calls 3; the other 84 stay
  blocked.<br>
  **A stream without attacks.** 0.5 to 1.1 % of the ordinary calls are blocked, at worst 3.7 % for one agent.<br>
  **Speed** is measured apart and is still open. Scoring a call with `hold-fixed` takes 160 µs at the 99th percentile on a quiet laptop, the median of
  seven rounds, of which two were over the limit of 200 µs; `strict` takes 204 µs.
- **Tier 2: started, exit not reached.** 4 agents, 2,259 sessions, 7,886 calls, 171 attacks recorded on Stripe test mode, a private
  GitHub repository and a file server. [docs/live-results.md](docs/live-results.md) shows the default engine, the two profiles and simple
  baselines on them. No engine meets the Tier-1 criterion there, and on the larger recording fixed rules with simple limits block at least as
  many attacks as `hold-fixed`.
- **Nothing blocks a real agent yet.** Every result comes from replaying recorded or simulated calls. An attack counts as blocked as soon as one of its
  calls is; calls before that one may already have run.
- **Try it on your own log:** `agentfw replay`, offline ([docs/replay-report.md](docs/replay-report.md)).
- What comes next, and what each step waits for: [docs/roadmap.md](docs/roadmap.md).

## Branches and threads

Since December (newest first):

| Branch | State |
|---|---|
| `exp/tier2-start` | log replay, roadmap, planner and design of the next collection; built on `exp/tier1-close`; pushed, with a pull request against it |
| `exp/tier1-close` | final engine with the two opt-in profiles, the one-time read and its result, the live results page, decisions 020 and 021; pushed, with a pull request against `exp/read-index` |
| `exp/rule-block` | a clear break of the read or look-up rule blocks (decision 019); contained in `exp/tier1-close` |
| `exp/read-index` | each session remembers what it has read (decision 018); pushed; contained in `exp/tier1-close` |
| `exp/warm-up-ceiling` | a ceiling on what the threshold learns in the first 500 calls; collections S2 and S3; pushed |
| `exp/tier2-allow-all` | the sandbox harness and collection S1; pushed |
| `claude/exciting-volta-hxu10r` | the Stripe pilot, PR 4 |

November:

| Branch | Worktree | Head | State |
|---|---|---|---|
| `main` | — | — | Has the investor summary (`docs/investor-summary.md`) |
| `feat/tiers-0-2` | `.superpowers/worktrees/a1` | `da2a0f5` | Tiers 0–1 plus Amendment A1; decisions 000–009; A2 design doc; pushed (matches `origin`) |
| `feat/trajectory-monitoring` | main checkout | `c65a8ce` | Trajectory features F1–F10 (except F9), each behind an off-by-default switch; decision 010 proposed; PR #1 with CodeRabbit follow-ups done |
| `feat/a2-hold-flagged` | `.superpowers/worktrees/a2` | `fe3b048` | A2 Tasks 1–6 done, seed-0 grid revision 2 committed; stopped for the user; local only |

**Plans and specs:**
- Spec: `docs/spec.md`, with Amendments A1 to A6 (A6 is in force since 2026-12-29).
- Opt-in profiles and the start of Tier 2 (current): the design is `docs/superpowers/specs/2026-12-27-strict-rules-design.md` and the plan is `docs/superpowers/plans/2026-12-27-tier1-close-tier2-start.md`.
- Tiers 0–2 plan: `docs/superpowers/plans/2026-11-07-agent-action-firewall-tiers-0-2.md`.
- Trajectory: the spec is `docs/feature-spec-trajectory-monitoring.md` and the plan is `docs/superpowers/plans/2026-11-11-trajectory-monitoring.md`.
- A2: the design is `docs/superpowers/specs/2026-11-12-allow-all-hold-flagged-design.md` and the plan is `docs/superpowers/plans/2026-11-24-a2-hold-flagged.md`. The ledger is `.superpowers/sdd/2026-11-24-a2-hold-flagged/progress.md`, inside the a2 worktree.

## Benchmarks: the Tier-1 streaming gate

*Record of November: the default engine on seeds 0 to 2. What came after it is in the [Snapshot](#snapshot).*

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

*Record of November. The latest runs are in the [Log](#log).*

- **Last full run** (`feat/trajectory-monitoring`, 2026-11-24): 1,370 passed.
  - `test_tier1_exit[allow]`: a strict xfail, as expected.
  - Tier-2 acceptance: skipped, because there's no live dataset.
  - `ci_regress`: passed.
- **`test_tier1_score_latency_p99`:** flaky under machine load on the A2 branch. HEAD is equally slow in an A/B run. Recorded as a process note, not a code finding.

## Decisions

*Record of November. The later decisions, from 011 on, are files in `docs/decisions/`. Seeds 1 to 3 are closed (decision 021).*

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

1. **Speed.** The limit is 200 µs at the 99th percentile. On a quiet laptop `hold-fixed` takes 160 µs, the median of seven rounds, of which two were
   over the limit. Is that enough to close Tier 1, or is it measured again on a server?
2. **The next live collection** (S4, about $134 and 28 hours, and a good deal of building before it).
3. **Decision 010:** which trajectory switches become defaults.
4. **What a change of default needs.** Decision 011's rule asks for seeds 1 to 3 (closed) and for unchanged results under the other
   protocol (impossible for a new default). It has to be restated before any default can change.
5. **D-001:** confirm the "Tiers 1–2" reading.

Settled since November: A2's next step (decision 011: opt-in, default unchanged); D-028 (spec Amendment A6, in force with the user's yes of
2026-12-29: one configuration has to pass under both protocols, and an opt-in profile may be judged); the one-time read of SW1 seeds 4, 5 and 6 and of
ten sets of new agents (decision 021).

## Log

- **2026-11-07:** Tiers 0–2 plan written.
- **2026-11-10:** Tier-1 gate not met (decision 008). The user set the reviewer protocol and three engine defaults, and ordered Amendment A1.
- **2026-11-11:** A1 implemented. The gate passes under the reviewer loop and fails under allow-all on seeds 0–2. The trajectory branch started.
- **2026-11-12:** A1 defaults accepted (009). The A2 design was approved. Trajectory decision 010 was proposed.
- **2026-11-16:** A2 paused while the research-paper (trajectory) branch is compared. Decision 010 was re-measured after the final review.
- **2026-11-24:** Trajectory engines replayed on the gate; they don't fix allow-all. A2 resumed and the plan was written.
- **2026-11-25:** User decision: the lag limit is measured against the reviewer-loop default engine plus 3 days.
- **2026-11-26:** A2 grid revision 2 has no eligible point. Stopped for the user's choice between options (a) and (b). This status.md was created.
- **2026-11-28 to 12-09:** A2 recorded as opt-in (decision 011). Seeds 1 to 3 had been replayed once, in error, on 2026-11-26; they stay closed since.
- **2026-12-13 to 12-16:** hold mode runs with three trajectory switches (014, 015); scope of a combined benchmark (016, not built);
  first pilot on Stripe test mode.
- **2026-12-19:** Tier 2 becomes real sandboxes (017).
- **2026-12-21 to 12-24:** collections S1 to S3: Claude Sonnet as four agents on Stripe, GitHub and files. Under allow-all the gate is
  still not met on them.
- **2026-12-24:** warm-up ceiling. **2026-12-26:** read index (018). **2026-12-27:** rule block (019).
- **2026-12-27 to 12-29:** the two opt-in profiles, four rounds of review, two more of how they count, and reviews by a second model; spec Amendments A4 to A6; decisions
  020 and 021; live results page. The one-time read was rehearsed
  in full on seeds 150, 151 and 152.
- **2026-12-28:** log replay, roadmap, licence (Apache-2.0), where the next integrations come from (022), and the design of collection S4,
  which has not been run.
- **2026-12-29:** the user said yes to the one-time read. It ran once, on SW1 seeds 4, 5 and 6 and on ten sets of new agents, and spec Amendment A6 is in
  force. What came out is at the top of this page and in decision 021. No default changed.
- **2026-12-29, evening:** the texts on the read were checked again by five AI readers who had not seen them. No wrong number here, in the README or
  in decision 021, but 100 things unclear, missing or said too strongly, and one false sentence in `docs/writeup.md`. Corrected
  ([how it was checked](docs/decisions/evidence/tier1-close/README.md#how-the-result-was-checked)).
- **2026-12-29, night:** with the user's yes `exp/tier1-close` and `exp/tier2-start` were pushed, each with a pull request against the branch
  below it. Nothing is merged.
