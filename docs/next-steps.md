# Next steps

**What comes next, and what each step waits for, is now in [roadmap.md](roadmap.md) (2026-12-29).** This file stays as the record of what was
planned on 2026-12-13.

Written 2026-12-13 with [decision 014](decisions/014-hold-with-trajectory.md), at the user's
request: "Write the "what was not determined" as a next step document along side the allow-all
gate failure", and "next goal is to implement more accurate datasets for the combined protocols to
benchmark on."

This file adds no gate result and decides nothing: part 1 restates decision 008's table in words, without its numbers, and the companion rows of the magnitude cell are in that record. Every step below that would add a requirement,
a mechanism, a dataset or a run needs the user's approval first. The two protocols are named by
their fixed labels: spec §5.2 allow-all, and the oracle-reviewer approval loop (labels act as a
perfect human reviewer → optimistic). Their results are always read together.

Three parts:

1. the open Tier-1 result under spec §5.2 allow-all;
2. what the work on combining hold mode with the trajectory switches did not determine;
3. the next goal: datasets on which the combined protocols can be benchmarked.

## 1. The Tier-1 result under spec §5.2 allow-all

This part is about the default engine. What two opt-in profiles reached on simulated data is in
[decision 021](decisions/021-confirmation-read.md).

### Where it stands

The record is [decision 008](decisions/008-tier1-gate.md) (the table under "Tier-1 gate under both protocols, SW1 seeds 0, 1 and 2", with every cell and its counts, and the table under "Companion rows (spec A1.5 rule 4)" for the magnitude cell) and spec A1.12. In short, for the
default engine on SW1 seeds 0, 1 and 2:

| family | spec §5.2 allow-all | oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) |
|---|---|---|
| magnitude_spike 10-100 | below the bar on seed 1 only | at the bar on every seed |
| scope_blowup | at the bar on every seed | at the bar on every seed |
| exfil_volume | below the bar on every seed | at the bar on every seed |
| prereq_skip | below the bar on every seed | at the bar on every seed |
| novel_target | below the bar on every seed, the lowest cell of the table | at the bar on every seed |
| velocity_burst | below the bar on every seed | at the bar on every seed |

"The bar" is the recall bar of spec A1.7. On all three seeds the amended criterion (spec A1.7) passes under the oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) and fails under spec §5.2 allow-all: a pass under one protocol next to a fail under the other. One configuration has to pass under both to close Tier 1 (D-028, answered on 2026-12-29; spec Amendment A6). The
acceptance test keeps the spec §5.2 allow-all parameter as a strict expected failure
(`tests/acceptance/test_tier1_exit.py`).

The documented cause is the protocol, not a missing signal (decision 008, "What is still not met",
item 1; spec A1.0 cause (a)): every call is allowed, so every attack row is learned, by the
calibrator and by the detector state. Most agents' thresholds then climb until only fused scores of about 1 are flagged (under spec §5.2 allow-all, decision 008 records 18 of 20 agents on seed 0, by manual inspection).

What has been tried:

- **Censoring the calibrator** (`cal_censor`, `outcomes="enforce"`): rejected by the evidence. The
  threshold ratchets down or freezes (decision 008, "The censoring ratchet").
- **Hold what the engine flags** (spec Amendment A2, [decision 011](decisions/011-a2-hold-flagged.md)):
  an opt-in switch, off by default. On the selection seed it lifts the weakest family at a cost in
  false positives and in adaptation; no candidate met every requirement set before the runs; it has
  14 open failures; it has no held-out result of its own (the two profiles that contain it have one
  since 2026-12-29, decision 021); it is not claimed to be poisoning-safe.
- **The trajectory switches** (decision 010): they were never measured on the gate metric, and no record shows one adding signal for a failing family (research report, section 6.3). Under spec
  §5.2 allow-all only `flow_ledger` and `seq_age_discount` move a per-call score at all.
- **Hold together with the three allowed trajectory switches** (decision 014): the switches move no cell relative to hold alone, by construction and by measurement on seed 0. What it gives the triage is a clean comparison: hold alone against the
  default engine, with no trajectory variable in between.

### What a triage has to settle, in order

No design is proposed here. These are the questions, each with the record that bears on it.

1. **What counts as a fix.** The user's standing rules: real detection changes, no gaming; the bar
   is not lowered; no cap on velocity or magnitude scores (decision 008, item 2); no reviewer labels
   added to fixtures and no trust from recurrence alone; no rule fitted to the observed seed-0
   trace; held-score backfill stays disabled; a statistical detector is not promised to separate
   identical inputs; acceptance establishes familiarity, not safety.
2. **Which decisions the triage needs before it starts.** ~~D-028 (which protocol closes Tier 1)~~ (answered on 2026-12-29: both, spec Amendment A6); a
   budget for any further mechanism (decision 011, item 8: none is approved); fresh seeds for any
   confirmation (seeds 1 to 3 are no longer unseen, and 4 to 6 are used up).
3. **Where the cause can live.** The gate metric reads the fused score against the agent's own
   threshold. So a cell can move only through scoring or through what is learned. No decision-only
   or observe-only switch can move one.
4. **Which of hold mode's open failures block it from being the answer.** Grouped by theme, with decision 011's numbers:
   - adaptation: the call-rate probe does not recover within the window (failure 1);
   - poisoning inside an accepted pattern, and what an accepted key teaches the other detectors
     (failures 2, 3, 5); for the slow-drift case no feature or pair of the 29 examined separates
     the attack, so that failure stays open by the evidence;
   - accepted volume raises the threshold (failure 4);
   - no trusted signal separates persistent malicious repetition from legitimate drift (failure 6);
   - the session and table side effects of a held call (failure 7);
   - the cold period (failure 8);
   - evidence: one seed, one agent, one flood of each kind, no held-out result of its own (failures 9, 10);
   - the day and share rule after an idle day, and its trust in the envelope's timestamp and
     session id (failures 11, 12);
   - calls that reach `update` without their own score (failure 13);
   - the windowed money sum does not see held calls (failure 14).
5. **What is not recorded and would be needed.** How many agents saturate under spec §5.2 allow-all on seeds 1 and 2 on the implementation (decision 008 covers seed 0, by manual inspection of an uncommitted file; spec A1.11 has a prototype figure for seed 1 and nothing for seed 2); the cause of the magnitude drop on seed 1; any measurement of the frozen hold candidate
   on a seed it was not chosen on.

## 2. What the hold × trajectory work did not determine

The source is section 9 of
`docs/superpowers/specs/2026-12-12-hold-x-trajectory-research.md`. Each item is restated with
where it stands after decision 014 and the next step. "Measured" refers to `docs/decisions/evidence/hold-x-trajectory/` (seed 0 only: SW1 seed 0, and the trajectory bench seed 0 for the four false-halt replays).

| # | not determined (report, section 9) | where it stands now | next step |
|---|---|---|---|
| 1 | Any size on SW1: how many calls fall in each disagreement class, how far warn and halt rates move under hold, how often a `vital` score tops the fused scores on a flagged call | Partly measured. With the three allowed switches there is no disagreement class: the decision is the band. Warn and halt counts with and without hold are in the evidence README. The `vital` part is not measured: when this was written `vital` was refused with hold; it runs with it since decision 015 | Measure `vital` under hold |
| 2 | Whether isolation holds at SW1 size | Measured: it holds on seed 0 (M1, M2, M4) | One seed. Repeat on a fresh seed when one is generated for a confirmation (seeds 4 to 6 were, on 2026-12-29, without this; they are used up) |
| 3 | Whether loading schema hints changes any fused score for the frozen candidate | Measured: it changes nothing (M0) | None |
| 4 | Whether declared `kind` hints change the frozen candidate's seed-0 numbers | Measured: scores, thresholds and decisions change; the hold counters and the gate-preview cells do not | Decide whether declared kinds become part of the benchmark (part 3, point 1). If so, every recorded number is measured again with them |
| 5 | How often the tool-kind routes occur on SW1, and whether session ids are unique per agent in the traces | Partly measured: the learned kind disagrees with the catalog for 41 of 113 (agent, tool) pairs with hold on and 42 with it off, so held calls account for one pair. How often each route fires was not counted. Session-id uniqueness was not checked | Count the two routes per tool in a replay; check session ids per agent in the traces. Both are read-only on seed 0 |
| 6 | Whether the flow-rate bias with the gate on a cold key actually occurs | Not determined. `gate` stays refused with hold | A probe of the gate's prerequisite branch with schema hints, before any decision to lift `gate` |
| 7 | Whether any existing test would fail under the proposed rules | Settled: the fast and the slow suites were run on the implementation; the results are in the message of the commit that carries this file | None |
| 8 | Latency and state size with hold on | Latency: measured by the perf test for hold with the three switches, under the unchanged budget, on a synthetic stream. Hold alone, the cost of `update`, and state size are not measured | A latency case for hold alone and for `update`; a state-size figure for the hold record and the session records on SW1 |
| 9 | The Go port, where the escalated score can differ from the fast score | Not determined. The Python engine has one fused score per call | A ruling on which score the band is taken on, before hold mode is ported |
| 10 | Which statistic of θ the `theta` field of the frozen candidate's evidence file holds | Not determined | Read `grid.py` where it writes the field and state it in the A2 evidence README |
| 11 | Two standing constraints are the user's instructions without a decision record: no trust from recurrence or reviewer labels in fixtures (partly recorded as a description of the A2 test design, `docs/decisions/evidence/a2-gate/tdd-plan.md`), and no seed-0 hard-coding or trace-fitted caps (no committed statement found) | Both are restated in this file (part 1, point 1) as the user's rules. They are still not in a decision record | Add them to decision 011 or to a new record, in the user's words |
| 12 | The escalated share of calls, `vital`'s `STALL` rate and session warn and halt rates with hold on | Partly measured: escalated rows and warn and halt rates with hold on are in `results.json`. `STALL` is not: `vital` was refused with hold until decision 015 | As item 1 |
| 13 | No design for the triage of the Tier-1 result under spec §5.2 allow-all, or for monitoring levels | Still none. Part 1 above lists what a triage has to settle. Monitoring levels are to be registry presets with an admission rule (decision 014, item 16) | The user's stated next goal is the datasets (part 3); where the triage comes in that order is the user's to say |
| 14 | The report's probe figures were not re-run by its author | The claims that mattered for the lift were re-run at full size (items 2 to 4). Probe figures about refused switches were not | Re-run a probe only when its switch is proposed for lifting |

### Decisions this leaves with the user

1. ~~**T-30**~~ decided on 2026-12-14 (decision 015): only a contiguous run of identical calls is a loop; `vital` runs with hold.
   The loop, spin and stall flags of the session monitor are not measured together with hold (rows 1 and 12 above).
2. **Whether the 24-hour limit for halted session records in shadow is the right value**
   (decision 014, item 11). It is this work's choice.
3. **Whether declared tool kinds become a requirement** for `sessions` with hold in the engine,
   and not only in the measurement (decision 014, reading of item 18).
4. **T-47** (decision 010), which stands between the engine and `session_enforce`, with or without hold. `gate` waits for enforced approvals (decision 010) and, with hold, for the preconditions in decision 014. T-38 concerns `provisional`, which stays refused with hold.
5. ~~**D-028**: which protocol's result closes Tier 1.~~ Answered on 2026-12-29: one configuration has to pass under both (spec Amendment A6).

## 3. Next goal: datasets for benchmarking the combined protocols

Everything in this part is a proposal to be approved, changed or dropped. It lists what the
current datasets cannot show about an engine that runs hold mode and trajectory switches together.

### 3.1 What the current datasets cannot show

| gap | what exists today | why it matters for hold mode with trajectory switches |
|---|---|---|
| Tool kinds are not in the dataset | `schemas.jsonl` carries each tool's MCP annotations and no `kind`; the synth catalog declares a kind for all 17 tools, and the bench never passes it to the engine | The engine then learns read or write from its own records. On SW1 seed 0 the learned kind disagrees with the catalog for 42 of 113 (agent, tool) pairs with the default engine and 41 with hold mode on, and declaring the kinds changes scores and thresholds (evidence README) |
| Seeds nobody has read | SW1 seeds 0 to 3 exist; seed 0 is the selection seed; seeds 1 to 3 were replayed with hold mode once, in error (decision 011), and seeds 1 and 2 are also seeds of the Tier-1 record (decision 008). The trajectory bench has seeds 0 and 1, and both were read to measure the trajectory switches (decision 010). Since 2026-12-29 seeds 4 to 6, and 14 to 23 for new agents, are read too, once, for the opt-in profiles (decision 021); 7 to 13 and 24 to 99 are unread | No number for hold mode, alone or combined, is a held-out number, except those of decision 021 for the profiles that contain it (2026-12-29). Decision 011, open failures 9 and 10 |
| Two datasets, each built for one feature | SW1 was built for the per-call detectors and holds no runaway or splice sessions. The trajectory bench is SW1's eight families plus loop, spin, stall and splice, and no hold constant was chosen on it | The session thresholds were chosen without hold, the hold constants without session families. No single dataset has a calibration split and a test split for both |
| One agent and one flood per poisoning scenario | Three single-agent scenarios (`tests/a2/test_poisoning.py`) | Says nothing about a flood spread over agents, a flood that also drives a session to halt, or an attacker who uses shadow halts as a signal |
| Legitimate drift has one shape | The adaptation probes inject one shift per signal, on one agent each | One of hold mode's recorded costs is slow adaptation (decision 011, open failure 1). A benchmark needs drift that is labelled as legitimate, in several shapes (a new counterparty set, a seasonal volume step, a new workflow), to separate it from persistent malicious repetition as far as the inputs allow |
| Session structure is unexamined for hold | Whether session ids are unique per agent in the traces was not determined, and how often an agent has a day without sessions was not counted | The day and share rule and the 16-session list are exercised at one operating point. Decision 011, open failures 11 and 12 |
| Outcomes are all-or-nothing | spec §5.2 allow-all executes everything; the oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) reviews every flagged call perfectly | A deployment is neither, and it need not lie between the two: with real blocks and nobody there to answer, the default engine stops far more ordinary calls than under either ([decision 021](decisions/021-confirmation-read.md#result)). This is a protocol question, not a dataset one, but it decides what a "combined protocol" benchmark must carry (below) |
| Calls without their own score never occur | Every replayed call is scored, then updated, in order | Overlapping calls on a shared engine, restarts between score and update, and a second update are the cases hold mode learns in full (failure 13); the replay cannot measure how often they would occur |
| No absolute false-halt requirement on a test population | The 1% limit belongs to a selection rule applied on the calibration partition (decision 010 did not adopt that rule's choice); the trajectory exit test reads bench seeds 0 and 1 and asserts the shape of the false-halt curve, not an absolute limit | A combined engine has no acceptance number for sessions it halts in error |

### 3.2 What "more accurate" could mean: to be chosen by the user

These are different pieces of work. They are listed with what each would cost and what it would
buy, and none is started.

1. **Declared tool kinds in the dataset.** Write `kind` into `schemas.jsonl` (new bytes for that file and a new sha for it in the manifest; the dataset id of decision 013 hashes `traces.jsonl` only, so the id alone would not tell the two apart) or derive it when the bench loads the catalog or the
   `readOnlyHint` annotation (no dataset change).
   Smallest step, and a precondition that decision 010 names before `gate`, `escalate`, `provisional` and `br_mode="modulate"` are measured again for a default, and that decision 014 names for `gate`, `session_enforce` and `vital` with hold. It changes a scoring input, so every number measured without
   kinds has to be measured again with them and reported beside the old one.
2. **One benchmark for the combined engine.** A single generator configuration with SW1's eight
   families and the runaway and splice families, with a calibration partition and a test partition
   that both hold mode and the session settings are chosen and measured on. It replaces "SW1 for
   hold, the bench for sessions".
3. **Fresh seeds, generated after a freeze.** Generated only once a candidate and its evaluation
   protocol are frozen, and read once. This is the user's standing rule, restated. Seeds 4 to 6, and
   14 to 23 for new agents, were read that way on 2026-12-29 for the two opt-in profiles
   (decision 021); 7 to 13 and 24 to 99 are left for any other candidate.
4. **Benign realism for hold mode.** Labelled legitimate drift in several shapes; idle days and
   weekends; longer sessions; agents that share tools. The aim is to measure what hold mode costs
   an honest agent, which today rests on one probe per signal.
5. **Attack realism for the combined engine.** Floods spread over several agents; a patient
   attacker who stays inside an accepted pattern; attacks that span sessions; attacks shaped to
   avoid or to cause a session halt. Decision 011 already states that for the slow-drift case the
   inputs do not separate the attack, so a dataset cannot fix that failure: it can only measure it
   honestly.
6. **Protocols between the two extremes.** An explicit third protocol, for example a reviewer who
   sees only a share of the flagged calls, answers late, or is sometimes wrong. This is a spec
   amendment (A1.5 fixes the two labels and the reporting rule), not a dataset, and it needs its
   own approval and its own fixed label.
7. **Real traffic.** The Tier-2 live sandbox dataset v1 is not built; it needs a real LLM and
   sandbox accounts, and the standing rule is no real Stripe, Salesforce, Slack or LLM calls and no credentials.

### 3.3 Rules any new dataset inherits

- Generated by a committed configuration and seed; named by `dataset_id`; the as-written traces
  sha recorded beside it (decision 013).
- The split between selection data and confirmation data is fixed before any run, and a seed that
  guided a change becomes development data.
- No reviewer labels in fixtures that the engine could learn trust from; no pattern taken from an
  observed trace; no cap chosen because it passes one trace.
- Both protocols reported together under their fixed labels; one seed supports no default.
- No real Stripe, Salesforce, Slack or LLM calls and no credentials.
  On branch `exp/tier2-allow-all` this is replaced by decision 017: real calls only against guarded
  sandboxes, with Claude Sonnet as the acting model.

### 3.4 Design questions: answered by the user on 2026-12-14

Recorded in `docs/decisions/016-combined-benchmark-scope.md`.

1. **"The combined protocols" means the combined engine** (hold mode with the trajectory
   switches), measured under the two existing protocols. A protocol between them (3.2, point 6)
   is not part of this work.
2. **Order: 3.2 point 1, then point 2, then point 3 at a freeze.** Declared tool kinds first, then
   one benchmark for the combined engine, then fresh seeds once a candidate and its evaluation
   protocol are frozen. Points 4 to 7 are not scheduled.
3. **The SW1 generator is maintained as it is.** SW1 stays reproducible byte for byte; the new
   benchmark is a separate configuration beside it and changes no generator default.
4. **T-30 is decided** (decision 015): `vital` runs with hold and can be part of the combined
   engine the benchmark is designed for.
5. **Triage through Tier 2** (decision 017, 2026-12-19): the allow-all triage starts now, on
   real-sandbox data, and is no longer preceded by the combined-engine benchmark.
6. **Departed from on 2026-12-29:** seeds 4 to 6 were read for the opt-in profiles before points 1
   and 2, with the user's yes (decision 021).
