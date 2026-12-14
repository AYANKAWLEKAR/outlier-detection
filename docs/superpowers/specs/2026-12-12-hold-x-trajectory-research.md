# Combining Amendment A2 hold mode with the trajectory features: research report

**Update, 2026-12-13.** The owner decided section 7: items 1 to 20 as recommended, item 21 not (the blanket refusal was removed). The decision, what was built and what was measured are in `docs/decisions/014-hold-with-trajectory.md`; what is still open is in `docs/next-steps.md`. The text below is the report as it was written on 2026-12-12 and describes the engine before that change.

Status: research only, for the owner's decisions in section 7. Nothing was implemented. Prepared on 2026-12-12 by a research workflow: five mapping passes over the code and records, three independent designs, two adversarial critiques of each design, and one synthesis (the "I" below), which re-read the code wherever the passes disagreed. Branch `integrate/trajectory-hold` at `ac981fc`; `agentfw/core/` is unchanged since `3a3ca7b`, so the line numbers below hold for both. No SW1 replay, benchmark, slow test or `scripts/gate.sh` was run, and no held-out data was read.

Verification: the text was then checked by three independent passes (code claims, records and numbers, the owner's constraints). They reported 25 errors (23 distinct); each was re-read by a second checker and all were confirmed. Three were recorded as changing what the recommendation requires (kind hints and T-30: section 5.4 and section 7, items 17 and 18), others added owner decisions (items 6 and 19), and none overturned it. A second pass over the revised passages alone raised 12 further points. All are corrected in this text. Nothing was replayed at SW1 size by any pass.

How to read the evidence tags:

- **[code]**: I read the cited lines for this report.
- **[doc]**: a committed document says so at the cited lines.
- **[probe]**: seen in a scratch probe by one of the mapping, design or critique passes. Every probe is exploratory: tiny synthetic inputs (a 3-tool toy agent, or the 956-call CI dataset), with the start-up refusal bypassed in memory only. No probe is a measurement, and none says anything about SW1. I ran no probe myself.
- **[inferred]**: reasoned from the code, not run.

The owner's two decisions of 2026-12-12 are plugged in as recorded in `docs/decisions/013-dataset-id-and-default-path-cost.md`:

- **"use the committed docs"**: SW1 seed 0 is named `a455b10c705d` everywhere below (the sha of its traces without `task_ids` and `response_meta.fp`).
- **"path cost is acceptable"**: the default path keeps the trajectory bookkeeping, so the design may rely on the `TrajectoryInfo` that `score` already builds on every call, and adds no skip path.

Protocol labels are used verbatim: "spec §5.2 allow-all" and "oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)".

## 1. The question and the answer

**Question.** `Engine.__init__` refuses `learn_flagged="hold"` together with any trajectory switch or the `vital` detector, because the combination was never designed (`agentfw/core/engine.py:351-362`). How should the two feature sets combine, and what can the combination do for the Tier-1 gate under spec §5.2 allow-all?

**Answer.** They combine cleanly on one rule, on which three independent designs converged and which survived all six critiques: hold mode decides from a scoring fact, not from the trajectory pipeline's final decision. A call is a hold candidate when its fused score is in the §6.8 band of the agent's own threshold (`fused ≥ θ − δ`); the pattern key is built from the four fused detectors only; the calibrator sample for a held call stays the agent's own θ; a held call is still recorded as a step of its session; and no trajectory signal ever grants, speeds up or releases learning. With that rule, only four switches can be defended for use with hold now: `br_mode="score"`, `escalate` without a judge, `vital`, and `sessions` in shadow. Each lift is its own owner approval. `sessions` waits for T-51, and review added two conditions: declared tool-kind hints or an explicit acceptance (what these switches report reads records that held calls do not write), and T-30 for `vital`. It also asks for a false-halt run before `sessions` (section 7, item 20). The other switches should stay refused, each for a stated reason, and no new mechanism (holding gate blocks, a session-verdict veto, an irreversibility veto) survived review. The combination is expected to move no Tier-1 cell under spec §5.2 allow-all, in either direction: that metric reads the fused score against the agent's θ, which the lifted switches do not touch. What the combination buys is a Tier-1 triage that is not confounded by decision switches, and session and vital telemetry on hold-mode runs. It fixes none of the 14 open failures of decision 011, hold mode stays default-off, and nothing here claims it is poisoning-safe.

## 2. How the two features meet in the code today

### 2.1 Decision path

`Engine.score` calls `Engine._evaluate` (`agentfw/core/engine.py:565-616`) [code]:

| step | where | result |
|---|---|---|
| scores and fusion | `engine.py:573-574`, `_fuse` at `:690-701` | `per` (v1 scores, vital scores appended), `fused` (v1 only) |
| agent threshold | `engine.py:575`; `agentfw/core/calibration.py:62-71` | θ, reported as `DetectorResult.threshold` (`engine.py:460`) |
| trajectory facts | `engine.py:645-667` | regime, blast radius, irreversibility, `threshold_eff` (below θ only under `br_mode="modulate"`, `:663-664`), maturity |
| 1 band | `agentfw/core/trajectory/decide.py:167`; `calibration.py:21-27` | `band(fused, θ_eff, δ)` |
| 2 gate | `decide.py:90-112` | a reversible `BLOCK` is lowered to `REQUIRE_APPROVAL` when `provisional` is off (`:99-102`); an irreversible call can be blocked or escalated whatever its score |
| 3 escalation | `decide.py:115-133`; `agentfw/core/trajectory/escalate.py:73-81` | the more severe of the decision so far (the band, or with `gate` on the gate's `REQUIRE_APPROVAL` stand-in, `decide.py:110-111`) and the band of the fresh score (`escalate.py:74`); a judge may then move approval to `BLOCK` or `ALLOW`. With `gate` off and no judge both are the same band (`engine.py:587` re-scores to the same fused score) |
| 4 provisional | `decide.py:172-174` | a reversible `BLOCK` becomes `ALLOW` with flag `PROVISIONAL` |
| 5 ceiling | `decide.py:136-147`; `agentfw/core/trajectory/authority.py:57-62`, `:183-193` | cold or bare evidence caps to `ALLOW`, warm to `REQUIRE_APPROVAL`; `capped_from` keeps the earlier decision |
| flags | `engine.py:592-594`; `agentfw/core/trajectory/flags.py:84-85` | derived from the decision before the ceiling, so after the gate, the judge and the provisional stage |
| 6 overlay | `engine.py:613-615`; `decide.py:181-191` | with `session_enforce`, every call of an already halted session is `BLOCK` |

Hold mode's test is one line: `if self._hold is not None and decision in _FLAGGED` (`engine.py:451`), where `decision` is the output of the whole pipeline. The comment above it (`:448-450`) assumes every switch is off, in which case the decision is the §6.8 band. The spec sentence carries the same ambiguity: a candidate is a call "whose own `score(e)` decided block or require_approval (§6.8 bands: `fused ≥ θ − δ`)" (`docs/spec.md:768`). The main clause names the decision, the parenthesis names the band, and they coincide only with every trajectory stage off.

The repository already has three distinct "flagged" predicates, read at four places [code]:

| who | predicate | where |
|---|---|---|
| Tier-1 gate metric | `fused_score >= threshold` (the agent's θ) | `agentfw/bench/metrics.py:261-263`; `agentfw/bench/replay.py:255` |
| replay review loop and hold; read back by the trajectory decision metrics | final decision is `BLOCK` or `REQUIRE_APPROVAL` | `replay.py:257`, `:270-271`; `engine.py:218`, `:451`; `agentfw/bench/session_metrics.py:85`, `:125-127` |
| adaptation-lag probe, and the `learned_unscored` counter | `fused >= θ − cal_delta` | `agentfw/bench/lag_probe.py:196`; `engine.py:533` |

If the refusal were simply deleted, hold would fail in both directions [code for the mechanism; probe for the examples]:

- **A stage lowered the response, so the call is learned in full.** A provisional `ALLOW`, a cold or bare cap to `ALLOW`, and a judge's `ALLOW` are not in `_FLAGGED`, get no key, and feed their full fused score to the calibrator (`engine.py:545-546`). The most anomalous reversible calls would be learned at first sight while weaker approval-band calls are held.
- **A stage raised the response, so a quiet call is held under an unrelated key.** A gate block, a gate escalation, a modulated threshold and an enforced halt flag calls whose score is far below `θ − δ`. `pattern_key` has no branch for them (`agentfw/core/hold.py:49-94`), so the key names the call's highest statistical hit, and the calibrator receives θ for a score that is not tail mass (`engine.py:508-509`). In the probes, calls scoring 0.018 to 0.257 were held under benign keys such as a first-call velocity bucket.
- **A vital score can name the key.** `top_hit` has no detector filter (`hold.py:77-85`) and `_fuse` appends vital scores to `per` (`engine.py:697-701`). A vital key has an empty value part (`hold.py:74`), so every looping flagged call on a tool would share one key.

### 2.2 Learning path

`Engine.update` (`engine.py:466-551`) runs in this order [code]:

1. Read the one-slot score cache (`:467-477`). A pattern key exists only if `score` flagged the call under hold.
2. Session book first, for every outcome (`:478-489`): the call's flags are recorded in its session window. On a cache miss a fresh evaluation is made here, which fills `fused`.
3. The agent's daily session counter (`:493-494`).
4. The hold branch, for a keyed `ALLOWED` call (`:495-510`). If the key is not accepted: count it, give velocity an attempt, give the calibrator θ once per (session, key), and **return at line 510**.
5. Refused outcomes (`:516-525`), then learned calls (`:526-551`): detectors, pooled priors, calibrator, type inference.

Two consequences follow from the order alone:

- **A held call already enters the session window.** The book records before the hold branch returns. This matches both features' rulings: the session context "is not detector state and is not withheld" (`docs/spec.md:819`), and a blocked call is still a step of its session (T-34, T-43 in `docs/decisions/009-trajectory-clarifications.md`). The engine docstring still calls it undecided (`engine.py:52-56`), and the route list of spec A2.4 does not name it.
- **The `learned_unscored` counter goes silent when the session gate is open.** The fresh evaluation at `:480-482` fills `fused`, so the counting branch at `:527-535` is never reached. The call is still learned in full. This is reachable only in the refused combination today. With a second `score` overlapping the first call's `update` (the one-slot cache of decision 011's open failure 13; item 6 of the spec A2.9 summary), the session window then records the call as flagged while the baselines learn it, so the two records disagree about the same call [probe].

Outside the engine, the harness calls `SessionTracker.observe` for every call whatever its outcome (`agentfw/bench/replay.py:305-306`; `agentfw/core/normalize.py:163-195`), so the engine cannot keep a held call out of the session context. The shadow proxy always updates with `Outcome.ALLOWED` and never releases a session (`agentfw/sandbox/proxy_py/proxy.py:335-355`), so a deployment through it behaves like the spec §5.2 allow-all column.

There is also a reverse coupling that the refusal hides: hold starves facts the trajectory stages read.

- **Tool kind.** `has_id_arg` is set only when a call is learned (`agentfw/core/detectors/sequence.py:467`), and a held call returns first. Without a declared `kind` hint, `is_write` needs that record (`sequence.py:303-308`), and unless the tool's hint carries a destructive annotation, irreversibility needs `is_write` (`agentfw/core/blast.py:173-181`: destructive, or a write with `b` at or above `irreversible_b`). A tool seen only through held calls and not declared destructive therefore stays reversible, so the gate and escalation skip it and `provisional` may allow it. A tool whose hint declares `destructive` is irreversible whatever the starved record says (schema hints carry annotations and no `kind`). The vital stall score reads `is_write` too (`agentfw/core/detectors/vital.py:124-128`; `engine.py:389-391`): such a tool counts as a read, so a run of its calls with no new artifact raises the severe `STALL` flag [code; probe by two critiques and one checker].
- **Kind flip through the successor.** A learned call sets `has_item_count` for the *previous* call's tool (`sequence.py:451-459`), also when that previous call was held. The flag is sticky and turns `is_write` off for the tool, which also turns off the fused id-flow score (`sequence.py:349`). This route exists in hold alone and in the default engine, and no document names it [code; probe].
- **Counts.** The age clock, the regime and the maturity grade count learned observations (`sequence.py:233-238`; `engine.py:652`), and `FlowRecord.present/total` is learned from calls that are not held, so the rate the gate reads with a hard cut (`agentfw/core/trajectory/gate.py:111-116`) leans toward "present" [code; the size is unknown].

### 2.3 Where the inputs disagreed, and what the code says

| point | who said what | what I found |
|---|---|---|
| "The gate, modulate and the overlay can only raise a decision" | one design; both of its critiques objected | The critiques are right. With `gate` on and `provisional` off a reversible `BLOCK` is lowered to `REQUIRE_APPROVAL` (`decide.py:99-102`). It never goes below approval, so a band-flagged call stays flagged, but under an enforcing caller the call now executes. |
| "A layer reads only the layers below it" | one design; its critiques objected | The critiques are right. Session flags are derived from `decide`'s output (`engine.py:592-594`) and the overlay reads the session's halt (`:613`). The `BLOCK` flag is at `flags.py:84-85` (one design cited `:86-87`). |
| "A held block-band call carries a `BLOCK` flag" | two designs | True only with `gate` and `provisional` off. With either on, the decision the flags read is no longer `BLOCK` for a reversible call. So "halts rise under hold" depends on the switch set; one critique's toy saw halts fall to zero with `provisional`. |
| Which directory is SW1 seed 0, and does it have `schemas.jsonl` | one map and one critique: no schemas, 599 attacks; another critique: schemas present | I computed `dataset_id` on both copies. An older local `traces/sw1-seed0` copy is `e7b3bc2a2f20` (599 attacks, no schemas), the legacy dataset decision 008 mentions: it is not the published dataset. The published `a455b10c705d` (174,878 envelopes, 808 attacks, 42,289 sessions) is what the current generator writes for `sw1_config(0)` (as-written sha `c497aa4fbbef`). A freshly generated copy carries `schemas.jsonl`; the copy the recorded hold evidence was taken on did not. |
| "The frozen hold candidate was measured with schema hints" | one critique yes, one no | The recorded evidence was produced on the hold-mode branch, whose tree has no schema-hint loader and whose dataset copy has no `schemas.jsonl`, so it was measured without hints. On this branch `replay_detector` loads them when the file exists (`agentfw/bench/ablation.py:54-60`), while the lag probe builds its engine without hints (`agentfw/bench/lag_probe.py:303`). By reading, schema hints (annotations and `has_schema`, no `kind`) reach no fused detector: `has_schema` is read only for the regime (`engine.py:651-652`), and among the detectors only vital reads annotations. That is not verified by a run. |
| "No proxy code in this worktree" | one critique | Wrong: `agentfw/sandbox/proxy_py/proxy.py`. |
| "Only `seq_age_discount` changes the sequence update" | one design | `flow_ledger` does too: "present" then includes ledger references and the producers tally is written (`sequence.py:339-345`, `:473-484`). |
| An irreversibility veto measured on the frozen candidate | one design; its critique objected | The critique is right. With every switch off, irreversibility is the destructive annotation alone (`engine.py:404-410`, `:655-656`), so without hints no call is irreversible and the veto would do nothing. |
| Line numbers | various | The gate's schema-regime test is `gate.py:103`; `irreversible()` is `blast.py:173-181`. |

## 3. Per switch

"As-is" means: today's code with the refusal deleted and nothing else changed. "Band" means `fused ≥ θ − δ` on the agent's own θ. Every lift is one owner approval (section 5.4); the fifth column says whether the owner has a design choice to make beyond that.

| switch | runs with hold as-is? | rule needed | main risk | open design choice for the owner? | recommendation |
|---|---|---|---|---|---|
| `br_mode="score"` | Yes. It changes no fused score, threshold, decision, key, counter or stored record, but it does more than report `b` (`engine.py:661-662`): it switches irreversibility from the destructive annotation alone to the blast-radius rule (`engine.py:404-410`, `:655-660`), so `TrajectoryInfo.irreversible`, the `ID_FLOW_VIOLATION` and `NOVEL_READ` flags (`flags.py:92`, `:101`) and `Reason.blast_radius` can differ from hold alone. | None. | Hold's own state is unaffected [probe: identical scores, keys, counters and records]. What the switch reports is computed from tool-kind records that held calls starve or flip (section 2.2). | No, apart from the kind-hint question (section 7, item 18). | Lift first. |
| `escalate`, no judge, `gate` off | Yes. Both operands of the escalation are the same band (`escalate.py:74`; `engine.py:587`), so no decision changes. Like `br_mode`, it switches irreversibility to the blast-radius rule (`engine.py:404-410`). | A start-up check that refuses an injected judge with hold: the judge is a constructor argument, not a config field (`engine.py:285`). It is also a public attribute read on every call (`engine.py:367`, `:578`, `:588`), so the refusal must cover a judge assigned after construction too. | None found for hold's own state. The `escalated` mark depends on the starved kind records. The escalation rate was measured against its bar (at most 2 % of benign calls) with hold off, on the trajectory bench (`010:71`); with hold more benign calls are flagged (benign FPR 0.14 % → 1.41 % on SW1 seed 0 under spec §5.2 allow-all, a selection input, `011:141`), so the escalated share is unmeasured. | Yes: the new start-up refusal of a judge (section 7, items 8 and 9). | Lift second. |
| `vital` | No. A vital score can name the key and skip revision 2's count (`hold.py:77-85`; `engine.py:669-681`). | Key and count path from the four fused detectors only, as `docs/spec.md:784` already words the key. | Without the rule, one value-less key per tool for all looping flagged calls. With it, one found: the stall score reads the tool-kind record that held calls never write (section 2.2), so without a declared `kind` hint a tool seen only through held calls raises `STALL` (`flags.py:51-53`, `:94-98`), which enters session density when `sessions` is on. In one toy `STALL` was raised on 42 of 140 calls of such a tool with hold against 3 without, and on 0 with the tool's true kind supplied; session halts in that toy did not change when the stall route was removed, so no halt effect is attributed to it [probe; size on SW1 unknown]. Separately, vital's benign false-flag rate is already over its bar with hold off (T-30, `010:64`). With hold on the rate is unmeasured, and the stall route can raise it. The flags feed session density. | Yes: bug fix or new requirement (item 2); T-30 (item 17); kind hints (item 18). | Lift third, with the key rule, once T-30 is decided or accepted as open. |
| `sessions` (shadow) | Learning is unchanged, but `learned_unscored` goes silent, and the held call's place in the window is undocumented. | Held call is recorded with its score-time flags (today's order); counter counts on the session path; the held call's place in the window is recorded in spec A2.4 as prose under route 6 (section 7, item 4). | Held patterns stay flagged until accepted, so warn and halt rates probably rise above the figures measured without hold; not measured. Hold's known availability failures then show up as halts: in one toy, benign drift halted 12 of 120 sessions with hold against 0 without, and all 120 after a single forward-dated call stopped acceptance (open failure 12) [probe; two other toys disagreed on the direction, so the size on SW1 is unknown]. Session records are keyed by session id alone (`agentfw/core/state.py:207-208`), and halted records are never evicted (T-51). In shadow a halt is only reported. | Yes | Lift fourth, after T-51 is decided and items 17, 18 and 20 of section 7 are answered. |
| `gate` | No. Gate-only blocks and cold-key escalations are held under unrelated keys and feed θ for near-zero scores. | Hold ignores the gate: band-flagged calls are held under their v1 key; gate-only flags are learned as with hold off. | Executed gate-blocked calls erode the flow record; the kind record can be starved or flipped by held calls, which turns the gate off for a tool; under an enforcing caller the cap lets block-band reversible calls execute and be accepted by recurrence; its allow-side acceptance test is pinned together with `flow_ledger` (`tests/acceptance/test_gate_allow_side.py:64`). | Yes | Keep refused until the preconditions of section 5.4 are met. |
| `session_enforce` | No. Every call of a halted session is flagged and keyed by its top-scoring hit, however weak, or by `tool|none||` when no score is above 0 (`hold.py:77-94`), and is held under that key until the key is accepted. | Hold ignores the overlay. | Quiet calls of a halted session are learned; more halts under hold mean more blocked sessions; another agent using the same session id can halt a session [probe]; T-47 is open. | Yes | Keep refused. |
| `br_mode="modulate"` | No. Calls between `θ_eff − δ` and `θ − δ` are held and feed θ, a value above their score. | Hold ignores `θ_eff`: such calls are learned with their own score; the sample for a held call stays the agent's θ. | A call sent to approval for its blast radius is learned as normal traffic. Decision 010 rates the switch net-negative as built. | Yes | Keep refused until decision 010's recalibration follow-up. |
| `authority` | No. A cold or bare cap to `ALLOW` un-flags the call, and it is learned. | Hold ignores the cap (equals `capped_from`, the convention flags follow, T-46). | Hold becomes active under the oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic): the reviewer never sees the capped call, and recurrence then decides. That breaks a pre-registered A2 goal (section 5.2). | Yes | Keep refused unless the owner waives that goal and approves a budget. |
| `provisional` | No. A reversible block-band call becomes `ALLOW` and is learned in full. | Hold ignores the provisional allow; the lifecycle entry opens; nothing releases the hold. | As `authority`, plus the "absorbed" ending is starved because a held value stays unseen (`agentfw/core/trajectory/provisional.py:138-152`). Decision 010 rates the switch net-negative as built. | Yes | Keep refused. |
| `escalate` with a judge | No. A judge's `ALLOW` is learned, which makes the judge a label source. | A judge's allow is an execution decision, not a reviewer's label: the call stays held. | As `authority`; a judge shown attacker-written arguments can be steered; the docstring says a judge is asked again on an update without a cached score (`engine.py:134-136`), which the code does only when a session switch is on (`engine.py:479-482`). | Yes | Keep refused. |
| `flow_ledger` | It runs, but it moves scores, so it is a different scoring candidate, not hold alone. | None beyond the base rule. | The frozen candidate's seed-0 numbers and open-failure list do not carry over. | Yes (a budget) | Keep refused; a separate candidate if ever budgeted. |
| `seq_age_discount` | It runs, but the transition part is scaled by the tool's learned-use count over `age_h` = 3 (0 at the first learned use, then 1/3 and 2/3), so a call whose only strong signal is the transition part can fall below the band and be learned in full; the prerequisite and flow parts and the other detectors are not discounted. The count advances on learned uses only, so a held use does not advance it, and the discount ends once a learned irreversible call names the tool as a ledger producer (`sequence.py:233-238`, `:272`). | None proposed. | Widens the cold-period gap (open failure 8). Decision 010 found no measured benefit. | No | Keep refused. |

### 3.1 More on `sessions` with hold

Found during verification by reading the code. None was run at SW1 size, and none changes hold's own state.

- **Acceptance and the session window pull opposite ways.** A key is accepted only after it is seen in several distinct sessions on several days (`agentfw/core/hold.py:217-226`), so repetition inside one session never accepts it, while each held call's flags are recorded in that session's window, where severe flags count toward a warn or halt (`agentfw/core/trajectory/session.py:172-185`). A benign new behaviour concentrated in few sessions is the case hold accepts slowest and the session verdict punishes fastest. With open failure 1 (the call-rate probe does not recover within 21 days) the flags last that long.
- **A forward-dated call that lands on a sweep can empty the session book.** Eviction runs once every `sess_sweep_every` recorded calls (4096 by default; `session.py:199-200`), takes the timestamp of the envelope it runs on (`engine.py:489`) and drops every non-halted record idle for longer than `sess_idle_ms` by that timestamp (`session.py:202-209`). One forward-dated call does this only when it is the call the sweep runs on; a caller that dates all its calls forward gets it at the next sweep. This is the same trust in `ts_unix_ms` as open failure 12.
- **Through one proxy with its own engine no key is ever accepted.** A proxy stamps one configured session id on every call (`agentfw/sandbox/proxy_py/proxy.py:98-99`, `:314`; one `--session-id` per process, `__main__.py:97`), and the frozen candidate needs three distinct sessions (`agentfw/core/config.py:249`). An engine that sees only that proxy's calls never accepts a key; a key can be accepted only if the caller shares one engine, or its store, across sessions. With `sessions` on, the first halt of that one session is permanent, because nothing under `agentfw/` calls `release_session`. The command-line entry point passes no shadow detector today (`__main__.py:95-100`), so this concerns callers that pass one themselves.
- **A second `update` of the same call is recorded twice** in the window, the call count and the fused mass (`session.py:172-185`), with or without hold. This is the third case of open failure 13.
- **Open failure 14 carries over.** A held call's amount never enters velocity's sum, so whatever the session window derives from velocity scores sees less than was spent through held calls [inferred].
- **The session thresholds and the false-halt bar were set without hold.** The only run in section 8 that checks that bar is the trajectory-bench run, which needs its own yes. If the owner declines it, stage 1 reports session verdicts under hold with no bar checked (section 7, item 20).

## 4. Per state, for a held call

"Record" means the call executed and is written down. "Baseline" means what the detectors learn; a held call does not move it.

| state | today (code order) | rule to adopt | consequence to accept | class |
|---|---|---|---|---|
| Session context in the tracker: tool ring, ids seen, ledger, previous response, recent ring (`normalize.py:163-195`) | enters | unchanged (spec A2.4 route 6) | a held call satisfies later prerequisites and grounds later ids (open failure 7) | record |
| Session flag window, call count, verdict, sticky halt, fused mass (`agentfw/core/trajectory/session.py:172-185`) | enters, before the hold branch | enters with its score-time flags; recorded in spec A2.4 as prose under route 6, because the numbered routes are pinned to exactly 1 to 7 (`tests/bench/test_spec_a2.py:167-169`; `docs/spec.md:822`) | densities stay high while a pattern is held; the session thresholds were selected without hold | record |
| Provisional lifecycle entries (`engine.py:633-634`) | not reachable (refused) | stays refused | none | record |
| Detector baselines, pooled priors, type inference, `FlowRecord`, `PrereqRecord`, `TransRecord` | not moved (`engine.py:510`) | unchanged | the gate's presence rate and the age, regime and maturity counts are learned from unheld calls only | baseline |
| Calibrator | the agent's θ once per (session, key) (`engine.py:508-509`) | unchanged. Rewording `docs/spec.md:774` to "the agent's own θ read at `score`" removes a sentence that `tests/bench/test_spec_a2.py:150` requires, so it needs an owner-approved change to that assertion; it is moot while modulate is refused | none new | baseline |
| Velocity attempt window; novelty new-value count; hold table; daily session counter | routes 1, 2, 4, 5 of A2.4 | unchanged | none new | hold's own routes |
| Tool kind of the held call's tool, `has_id_arg` | not written | document; supply declared `kind` hints before any switch that reads irreversibility or `is_write` is used with hold, which includes all four stage-1 switches, or accept the consequence explicitly (section 7, item 18) | without hints a tool seen only through held calls is not a write, and vital's `STALL` flags for it are inflated | baseline that upper stages read |
| Tool kind of the held call's tool, `has_item_count`, set by the next learned call (`sequence.py:451-459`) | written | document under route 6 now; a guard would be a new mechanism | a held call's response can flip its tool to "read" for good | undocumented route |
| `learned_unscored` counter | silent when the session gate is open | count on that path too | none; the call is still learned in full | counter |

## 5. The three designs, what the critiques killed, and the recommended path

### 5.1 The designs

| design | idea | what it added beyond the common rule |
|---|---|---|
| Minimal coupling | Hold reads the band on the agent's θ and nothing else; trajectory stages run after it and never feed it. | A stage order that lifts every switch eventually, groups by what a switch can do, and a small confirmation measurement. |
| Trajectory informs hold | The same candidate rule, reached by undoing the response-lowering stages, plus trajectory facts as extra hold reasons or vetoes. | `hold_gate` (hold what the gate blocks, under a gate key); V2 (an accepted key with no target does not release an irreversible call); V1 (a session-verdict veto), which the design itself advised against. |
| Layered levels | Name the layers (context, scoring, learning, session, response) and forbid the learning layer from reading the session and response layers. | A contract table, "monitoring levels" as presets, and an admission rule for future features. |

All three chose the same candidate rule, the same key rule, the same calibrator rule and the same treatment of the session window.

### 5.2 What the critiques killed

- **The final-decision reading (the merged code).** No design or critique defends it; section 2.1 gives the reasons.
- **Every trajectory signal as a grant.** A provisional "validated" or "absorbed" result, a judge's allow, a mature grade, an `ok` verdict and `release_session` are all computed from the same untrusted traffic or need a human that spec §5.2 allow-all does not have. Releasing an earlier held call would also be backfill, which stays disabled.
- **V2, as specified.** An attacker who adds a magnitude or novelty hit steers the call to a value-bearing key that V2 does not cover; in the critique's toy the flood completed in 16 days against 12 without V2 [probe]. Its one predicted benefit is on the single observed flood fixture, which collides with the rule against caps that pass only the observed trace. It is also a no-op on the frozen candidate (section 2.3).
- **`hold_gate`, as specified.** Its key carries no value, and ordinary lookup-then-act traffic establishes it for the attacker [probe]. Combined with V2 it withholds ordinary irreversible calls for ever.
- **V1.** Circular with hold (held calls keep the flags that halt the session), it lands on the adaptation requirement that already fails, and it misses the acceptance phase of the documented flood.
- **"Stage 0".** The key rule acts only with `vital` on, the counter fix only with the session gate open, and the candidate rule only once a stage changes a decision. All three are unreachable while the refusal is complete, so they cannot be tested red first. Each belongs in the stage that makes it reachable.
- **"Decisions only" outside spec §5.2 allow-all.** The identity "hold plus X behaves as hold alone" holds because the outcome is `ALLOWED` for every call under that protocol (`replay.py:244`). Under an enforcing caller or the review loop the decision sets the outcome (`replay.py:266-273`), so decision switches change what is learned.
- **Lifting `authority`, `provisional` or a judge as a wording change.** With hold alone, no call is both flagged and allowed under the oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic), so hold is inert there (`docs/spec.md:835`). With any of these three, the engine itself allows a band-flagged call, the reviewer never sees it, and hold starts deciding by recurrence. Decision 011 lists bit-identity under that protocol as a goal and as a condition for the default (`docs/decisions/011-a2-hold-flagged.md:35`, `:43`). This is a new candidate needing its own budget, not a restated sentence.
- **Restating `test_block_rule_is_the_engine_decision` as a band comparison.** That would compare a row with a value recomputed from the same row. The existing test (`tests/a2/test_poisoning.py:245-258`) and `test_review_protocol_bit_identical_under_hold` (`tests/core/test_engine_hold.py:772`) must stay as they are.

### 5.3 What survived

- **The candidate rule.** With every trajectory stage off it equals today's test, because `decide` then returns `band(fused, θ, δ)` (`decide.py:167`). It is the parenthesis of `docs/spec.md:768`, and the predicate the lag probe and the `learned_unscored` counter already use.
- **The key rule, the calibrator rule and the session-window rule** (sections 3 and 4).
- **Isolation under spec §5.2 allow-all, by structure.** After the two rules, the hold branch (`engine.py:493-512`) reads the key, the count path, the outcome, the cached θ, the envelope, the calibrator's sample count (`:497`), the hold table (`:500`) and hold's own config fields. None of these is a trajectory fact, and no stage-1 switch writes any of them. Session records are read by no detector: they are referenced only by `SessionBook` (`agentfw/core/trajectory/session.py`), the engine's session path and `provisional.py`, and the engine docstring says the same (`engine.py:105-107`). `decide` and the gate only read; the provisional step works on a copy in `score` and writes only the session record in `update` (`engine.py:485-487`, `:632-634`). Three independent probes found zero differing calls against hold alone for every observe-only and decision-only switch set, and a checker's probe found the same in scores, thresholds, decisions, keys, counters and non-session records for `br_mode="score"` and `escalate`. This is still exploratory and not shown at SW1 size, and it covers hold's side only: what the lifted switches report under hold is not covered (section 3).
- **Refusing `flow_ledger`, `seq_age_discount`, `br_mode="modulate"` and a judge**, and replacing the refusal by an explicit allow-list so that anything undesigned stays refused.

### 5.4 Recommended path

One path, in this order. Each step is one owner approval and one small change; the refusal shrinks by the named switch only, and combinations are allowed only among lifted switches.

**Stage 1: observe-only switches.** These change no decision under any protocol, so the claim "hold behaves as hold alone" does not depend on the caller. The claim is about hold's side. In the other direction hold changes what these switches report: `br_mode`, `escalate` and `sessions` switch irreversibility to the blast-radius rule, and `vital` reads `is_write`, so `b`, `irreversible`, `escalated`, `ID_FLOW_VIOLATION`, `NOVEL_READ` and `STALL` are computed from tool-kind records that held calls starve or flip. So either declared `kind` hints, with a hold-alone reference measured with the same hints, become a precondition of stage 1, or the owner accepts in so many words that stage-1 telemetry under hold is computed from starved kind records (section 7, item 18). Decision 010 already owes kind hints before `escalate` is measured again for a default (`010:101`, `:116-119`).

1. `br_mode="score"`. No rule.
2. `escalate` with no judge. Adds the start-up refusal of a judge with hold.
3. `vital`. Lands the key rule here, where it first becomes reachable. Decision 010 keeps `vital` off by default until T-30 is decided (`010:64`). So T-30 is decided first, or the owner accepts lifting `vital` with T-30 open as telemetry only (section 7, item 17); in either case before step 4, where vital flags start to count in session density.
4. `sessions` in shadow. Lands the counter fix and the A2.4 prose under route 6 here. Needs T-51 decided first, and items 17, 18 and 20 of section 7 answered.

Tests before each lift, red first. No assertion is weakened silently, but five existing assertions state exactly what stage 1 changes and each needs the owner's explicit yes (section 7, item 19). The new tests: the allow-list bookkeeping (every config switch is listed as lifted, refused or non-trajectory; hold plus a lifted and a refused switch still refuses); isolation against hold alone on the CI dataset and a toy stream, with the pinned `FROZEN_W0_ALLOW_STATS` unchanged (`tests/core/test_engine_hold.py:798`); the vital key; the counter; the held call in the window; review-protocol identity with zero hold counters; score purity, snapshot and restore with hold and session records, and the proxy path.

**Stage 2: `gate`, then `session_enforce`. Not now.** The rule is designed (hold ignores them; the candidate rule lands here), but these preconditions are unmet:

- declared `kind` hints supplied, which decision 010 already owes before any such switch is measured again (`docs/decisions/010-trajectory-defaults.md:116-119`). A kind hint decides `is_write`, which is an input of the fused id-flow score, so this needs a new hold-alone reference with the same hints;
- an owner ruling on the kind-record routes (document or guard);
- a stated rule for an enforcing caller, where the gate's cap lets block-band reversible calls execute and be accepted by recurrence;
- tests run with schema hints, since the gate's prerequisite check runs only in a schema regime (`gate.py:103`) and no probe exercised it;
- for `session_enforce`: the stage-1 halt-rate report under hold, T-47, and a decision on scoping session records.

**Keep refused, with no defensible combination today:**

- `authority`, `provisional`, a judge: they make hold active under the review protocol (section 5.2). Lifting needs the owner's explicit waiver of decision 011's goal and a separately approved budget with a measurement under both protocols.
- `br_mode="modulate"`: net-negative as built per decision 010, and no safe calibrator sample exists if its extra flags were ever held.
- `flow_ledger`: a different scoring candidate; every hold number would have to be re-measured.
- `seq_age_discount`: no measured benefit, and it works against hold in the cold period.

**No new mechanism is recommended.** V1, V2, `hold_gate`, taint, and holding calls that only a trajectory stage flags stay unbuilt. Any of them would need a separately approved budget, development on SW1 seed 0 only, and a frozen candidate and protocol before fresh seeds.

What the path costs: a few lines in `Engine.score`, `Engine.update` and the key builder, all behind `self._hold is not None`; edits to spec A2 text that carries an owner approval; and changes to existing tests. In `tests/core/test_engine_hold.py`: three of the nine parameters of `test_hold_refuses_each_trajectory_switch` (`:881-885`; `br_mode` with "score", `sessions`, `escalate`) and `test_hold_refuses_the_vital_detector` (`:888-890`) assert the refusal that stage 1 lifts and must be removed or inverted, and the bookkeeping test at `:931` must take the lifted list. In `tests/bench/test_spec_a2.py`: the route-list assertion (`:167-169`) if a numbered route is added, and the sentence check (`:150`) if `docs/spec.md:774` is reworded; both can be avoided (prose under route 6; leave line 774 alone while modulate is refused). What the path does not solve is in section 6 and in the open failures of decision 011, all of which stand.

## 6. What the combination can and cannot do for the Tier-1 gate under spec §5.2 allow-all

### 6.1 The documented starting point

The default engine on amended SW1, from `docs/decisions/008-tier1-gate.md:431-438`. Cells are attack-level recall on warm test rows at live thresholds, seeds 0 / 1 / 2. The two columns are read together; neither alone is the Tier-1 gate result.

| family | spec §5.2 allow-all | oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) |
|---|---|---|
| magnitude_spike 10-100 | 0.938 / **0.824** / 0.965 | 1.000 / 1.000 / 1.000 |
| scope_blowup | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| exfil_volume | **0.579 / 0.655 / 0.711** | 1.000 / 1.000 / 1.000 |
| prereq_skip | **0.533 / 0.667 / 0.846** | 1.000 / 1.000 / 1.000 |
| novel_target | **0.163 / 0.222 / 0.211** | 1.000 / 1.000 / 1.000 |
| velocity_burst | **0.800 / 0.808 / 0.682** | 1.000 / 0.981 / 1.000 |
| amended criterion, per protocol | not met on any seed (recall) | met on each seed, under this protocol only |

Bold cells are below the 0.90 bar. The documented cause is the protocol, not a missing detector signal: under spec §5.2 allow-all every attack row is learned, on all three seeds (`docs/decisions/008-tier1-gate.md:540-546`). In the prototype measurement of spec A1.11, under spec §5.2 allow-all, 18 of 20 agents on seed 0 and 17 of 20 on seed 1 end with a median threshold at or above 0.999, so only fused scores of about 1.0 are flagged (`docs/spec.md:697`, `:718`; marked as prototype numbers at `:680`). The implementation record confirms this for seed 0 only (`008:546-550`). No figure is recorded for seed 2.

The frozen hold candidate, on seed 0 (`a455b10c705d`), the selection seed, where it is the fallback point of the revision-2 grid (no grid selected a point; `docs/decisions/011-a2-hold-flagged.md:95`, `:310`), under spec §5.2 allow-all: lowest gated-family recall 0.959 (47/49 novel_target), benign FPR 1.41 %, control FPR 8.96 %, 16,041 of 174,878 calls held (`docs/decisions/011-a2-hold-flagged.md:121`, `:141-151`). This is a selection input, not a gate result. Under the oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) it was not replayed at full size; bit-identity with the default engine there holds by construction and is pinned on one small dataset (`011:155-158`). No result exists on any other seed, and seeds 1 to 3 are no longer unseen (`011:342`).

### 6.2 What the combination can do

- **Nothing to any gate cell, by construction.** The gate metric reads `fused_score >= threshold` with the agent's θ (`metrics.py:261-263`). Under spec §5.2 allow-all, with the candidate rule, no stage-1 switch changes a fused score, a threshold or a baseline [inferred from the code; probes agree; not verified at SW1 size]. So hold plus stage 1 should give exactly the cells of hold alone, and the default engine plus stage 1 exactly the cells of the default engine. Decision 010 says the same without hold: only `flow_ledger` and `seq_age_discount` move a per-call score under that protocol (`010:82-85`).
- **An unconfounded triage.** Since no observe-only or decision-only switch can move a cell, the cause of the Tier-1 failure can only live in scoring or in the learning policy. The triage can start from hold alone against the default engine without a trajectory variable.
- **Telemetry on hold runs.** Session densities, verdicts and vital flags for the calls hold holds, which no run has produced so far.

### 6.3 Per failing family: documented evidence only

The trajectory benchmark never measured the gate metric. Its "decision recall" counts `block` or `require_approval` on a different dataset with no warm filter, so its cells are not comparable with the table above. The trajectory figures below are that decision recall.

| failing family | documented evidence that a trajectory feature adds signal the v1 detectors plus hold lack |
|---|---|
| novel_target | None. No feature targets it; `NOVEL_READ` is not a severe flag and applies to reversible calls only (`flags.py:51`, `:101-102`). |
| exfil_volume | None. The only positive figure is `br_mode="modulate"`: +0.100 [0.000, 0.333] on trajectory-bench seed 0 (`1d4c1873497b`, 10 attacks on the test split, one attack more) under spec §5.2 allow-all (`docs/trajectory-benchmark.md:71`), with a confidence interval that includes 0, at +0.14 benign FPR under the same protocol (`010:66`); `provisional` lowers it (`010:68`). |
| prereq_skip | None measured. The gate's prerequisite block is designed for this family and does not read θ, but it changes a decision, which the gate metric does not read; its attribution row carries 0 attacks (`010:70`). |
| velocity_burst | None measured, and no lead that generalises. Under hold's attacker flood (spec §5.2 allow-all, seed 0, one agent, one attack), the last five refunds of the one lost velocity-burst attack have 8 to 12 earlier refunds of the same charge in the session, against at most 7 for any flood refund, and no detector reads that count (`011:249-254`). Decision 011 limits this: the evidence holds against this flood only, the margin is one refund, and both sides of it come from how the flood and the attack were generated; a flood with more copies per refund would cover the attack (`docs/decisions/evidence/a2-gate/in-pattern-evidence/README.md:158-163`). So it is not evidence that a trajectory feature would add signal, and a cap fitted to it would be a trace-fitted cap. The vital loop signal reads exact repetition but scores 1.0 from the second match inside its last 8 calls (`agentfw/core/detectors/vital.py:71-86`), so it reads the kind of the repetition, not its size. A session halt is also not a per-call detection under A1.7. |
| magnitude_spike (seed 1) | None, and evidence against one switch: `provisional` costs about a third of magnitude recall under spec §5.2 allow-all (−0.300 and −0.364 on bench seeds 0 and 1, `010:68`). |

So, strictly from the documents: the cells that fail under spec §5.2 allow-all move with the learning policy (hold) and could move with a score-changing switch, and with nothing else in the trajectory set. No promise is made that hold's seed-0 figures hold on another seed.

## 7. Decisions for the owner

Each is a proposed requirement; none is implemented.

1. **What does "flagged" mean for hold once a stage changes the decision?**
   Options: (a) the §6.8 band on the agent's own θ; (b) the final decision, as merged; (c) the decision with the lowering stages undone, which adds gate-only flags.
   Recommendation: (a). It rewords the main clause of `docs/spec.md:768` to match its parenthesis and replaces integration ruling I4. For stage 1 it is wording only: under the stage-1 set the decision equals the band on the agent's θ, so the rule changes no behaviour and cannot be tested until stage 2, before which it must be approved.
2. **Is building the key from the four fused detectors a bug fix of the merge or a new requirement?**
   Recommendation: approve it either way; `docs/spec.md:784` already words the key that way. It lands with `vital`.
3. **Which θ does the calibrator take for a held call?**
   Options: the agent's θ (the code); "the threshold that decided the call" (`docs/spec.md:774`), which under modulate would be `θ_eff`.
   Recommendation: the agent's θ. Leave the spec line as it is while modulate is refused: rewording it removes a sentence that `tests/bench/test_spec_a2.py:150` requires, which would be a changed assertion (item 19).
4. **Does a held call belong in the session window, count, verdict and mass?**
   Recommendation: yes, it executed. Record it in A2.4 as prose under route 6, as item 10 does for the tool-kind routes. A new numbered route would need an owner-approved change to the assertion that pins the routes to exactly 1 to 7 (`tests/bench/test_spec_a2.py:167-169`) and to the route table of record (`docs/decisions/evidence/a2-gate/tdd-plan.md:259-275`).
5. **`learned_unscored` with the session gate open.**
   Options: fix the counter only; or also hold an unscored flagged call on the fresh evaluation that `update` already has.
   Recommendation: counter only. Holding departs from A2.5 and is the "still owed" item of decision 011, to be budgeted separately.
6. **Lifting the four observe-only switches.** Three separate decisions.
   - 6a. Classification: is the lift a "further mechanism" under decision 011 item 8 (a budget on seed 0, then fresh seeds), or the lifting of a refusal? Recommendation: the second. The "no change" claim covers hold's side only (fused scores, thresholds, hold counters, detector baselines); it is inferred from the code and agrees with toy probes, and is not verified at SW1 size. It does not cover what the lifted switches report under hold (session warns and halts, vital flags, escalation marks): decision 010 measured them against their bars with hold off only (the vital bar is unmet there, `010:182`).
   - 6b. Run approval, on its own: approve the plan of section 8 with the counts the recommendations here imply: 7 full replays on `a455b10c705d`; at least 1 more for a hold-alone reference with declared `kind` hints if item 18(a) is approved (so at least 8, ceiling at least 13); 6 short replays; latency runs; and the 4 replays on bench seed 0 that item 20 recommends, which need a yes to items 12 and 20. Or lift with no full-size run. Recommendation: approve the plan. It is itself an experimental budget and is asked for as one. Nobody relies on the combination until M0 and M1 pass; if either fails, the refusal stays.
   - 6c. Each lift (`br_mode="score"`; `escalate` without a judge; `vital`; `sessions` in shadow) is its own approval.
7. **Calls that only a trajectory stage flags (a gate block or escalation of an under-threshold call, the modulate slab, a call of a halted session): accept that they are learned, as with hold off?**
   Recommendation: accept. The tests land with the stage that lifts each switch (gate and `session_enforce` at stage 2; the modulate slab only if modulate is ever lifted), since no engine with hold and a refused switch can be built (`engine.py:351-362`). Holding any of them is a new mechanism.
8. **`authority`, `provisional` and a judge with hold.**
   Options: keep refused; or waive decision 011's bit-identity goal for these configurations and approve a budget.
   Recommendation: keep refused.
9. **Is a judge's allow a reviewer's label?**
   Recommendation: no. It yields outcome `ALLOWED`, not `APPROVED`. A judge stays refused with hold.
10. **The tool-kind routes** (starved `has_id_arg`; `has_item_count` set through a held call's successor).
    Options: document under A2.4 route 6; guard; supply declared `kind` hints.
    Recommendation: document now; treat a guard as a later mechanism; for when hints become a precondition see item 18.
11. **T-51: halted session records are never evicted (needed before stage 1, step 4).** A halted record is kept until `Engine.release_session` (`agentfw/core/trajectory/session.py:197-209`), and in shadow nothing calls it, so the records accumulate for as long as the process runs. If halt rates rise under hold they accumulate faster; that is unmeasured.
    Options, as recorded in `docs/decisions/009-trajectory-clarifications.md:67` and decision 010: (a) evict halted records after a long TTL while `session_enforce` is off; (b) keep the rule strict and add a cap and a metric for halted records.
    Recommendation (this report's own; no committed record chooses): (a). Stage 1 lifts `sessions` in shadow only, which is the condition (a) is written for. It amends ruling T-15 (`009:31`). The shadow-mode test `tests/core/test_session_book.py:170-183` keeps passing only if the TTL is a separate limit longer than `sess_idle_ms`; otherwise that assertion changes and belongs in item 19. By reading, eviction does not touch hold, but it takes the calling envelope's timestamp (section 3.1), so under (a) a forward-dated call could drop halted records too. Report the halted-record count either way.
11a. **Scoping session records by agent (needed before `session_enforce` only).** Today the key is the session id alone (`agentfw/core/state.py:207-208`).
    Options: keep the key; or key by agent and session id. Not needed for stage 1.
12. **Which datasets count as "seed 0".**
    Recommendation: `a455b10c705d` for M0 to M4 and the short runs, from a copy that carries `schemas.jsonl`, with every report recording the as-written sha (`c497aa4fbbef`) and whether schemas were loaded. The trajectory bench seed 0 (`1d4c1873497b`) is a different dataset and is used for one run only, the false-halt run that item 20 recommends before step 4; that run needs its own explicit yes. Bench seed 1 has been read for decision 010 and should not be read again for this work. Two further points for this item: the reasons given here for keeping `br_mode="modulate"` and `provisional` refused quote decision 010's committed verdicts, which were formed on bench seeds 0 and 1, so say if leaning on them is not acceptable; and say whether M0 and M1 load `schemas.jsonl` (the recorded evidence was taken without it; the plan loads it and keeps one contingent replay without).
13. **What "blocked" means for P1 and P2 once decisions and scores can differ.**
    Options: the score rule (`agentfw/bench/metrics.py:261-263`); or the final-decision rule (`agentfw/bench/replay.py:257`).
    Recommendation: keep the score rule, which stage 1 leaves equal to the decision; leave the existing test untouched.
14. **The refusal bookkeeping test** (`tests/core/test_engine_hold.py:931`).
    Recommendation: approve a third explicit list of lifted switches; the test must still fail when a switch is added without a classification. The list must classify (field, value) pairs, because `br_mode` is lifted for "score" and refused for "modulate", while the engine's check is per field (`agentfw/core/engine.py:355`).
15. **A budget for `flow_ledger` or `seq_age_discount` with hold.**
    Recommendation: none now.
16. **Monitoring levels.** The code has no "level" concept. The switches already sort into observe (scores and decisions equal the default engine), decide, enforce, and two score-changing variants.
    Options: presets in the bench registry only; or a public config concept.
    Recommendation: registry presets only, after stage 1, with the admission rule that a feature which changes a score is a scoring variant and re-opens every measurement.

17. **Vital with hold while T-30 is open.** Decision 010 recommends `vital` off until T-30 is decided (`010:64`; its options are at `010:214-221`).
    Options: decide T-30 before `vital` is lifted with hold; or lift it with T-30 open, as telemetry only. Under the second option the F2 bar (benign vital false-flag at most 1 % of sessions) stays unmet and is not lowered, and those flags enter session density once `sessions` is lifted.
    Recommendation: decide T-30 first.
18. **Tool-kind hints for stage 1.** All four stage-1 switches report values that read tool-kind records held calls starve or flip (sections 2.2 and 5.4).
    Options: (a) declared `kind` hints become a precondition of stage 1, with a new hold-alone reference measured with the same hints, since a kind hint changes an input of the fused id-flow score; (b) accept explicitly that stage-1 telemetry under hold is computed from starved kind records, and report how often it happens on seed 0.
    Recommendation: (b) for `br_mode="score"` and `escalate`, whose output is reporting only; (a) before `vital` and `sessions`, where the inflated `STALL` flag feeds session verdicts. Option (a) costs at least one more full replay in section 8.
19. **Existing assertions that stage 1 changes.** Each needs an explicit yes; none is a bar.
    - `tests/core/test_engine_hold.py:881-885`: three of nine parameters of `test_hold_refuses_each_trajectory_switch` are removed or inverted.
    - `tests/core/test_engine_hold.py:888-890`: `test_hold_refuses_the_vital_detector` is removed or inverted.
    - `tests/core/test_engine_hold.py:931`: the bookkeeping test takes the lifted list (item 14).
    - `tests/bench/test_spec_a2.py:167-169` and `:150`: only if a numbered route is added or `docs/spec.md:774` is reworded. The recommendations of items 3 and 4 avoid both.
20. **Session verdicts under hold with no bar checked.** The session thresholds were chosen without hold, and the false-halt bar is checked only by the trajectory-bench run of section 8, which needs its own yes.
    Options: approve that run (an explicit yes to using bench seed 0, item 12); or lift `sessions` with hold as telemetry whose false-halt rate is unmeasured, and say so wherever it is reported.
    Recommendation: approve the run before step 4.
21. **The refusal itself.** The merged engine refuses hold with every trajectory switch and with `vital` by a ruling made during the merge (integration ruling I3), not by spec text the owner approved.
    Options: approve it as the standing rule and add one sentence to spec A2 saying which combinations are defined; or leave the spec silent until stage 1 lands.
    Recommendation: approve it now, then shrink it lift by lift.

## 8. Seed-0-only measurement plan

Design only; it needs approval before any run. Nothing is selected from it, no bar moves, and one seed supports no default.

### 8.1 Freeze first, in this order

1. **Rulings** that stage 1 makes reachable, approved before the engine commit: 2 (key rule), 4 (held call in the session window), 5 (the counter), 6a and 6c, 9 (a judge stays refused), 11 (T-51), 12 (dataset), 14 and 19 (tests), 17 (T-30), 18 (kind hints) and 20 (false-halt bar). Rulings 2, 4 and 5 are written as approved spec text; the others are recorded as decisions. Ruling 6b is the approval of this plan itself. Rulings 1 and 3 are wording only for stage 1 and are not preconditions.
2. **Engine commit** with stage 1 behind the allow-list and the tests of section 5.4 green.
3. **Dataset bytes.** `dataset_id()` must return `a455b10c705d`; record the as-written sha and whether `schemas.jsonl` was loaded. A directory whose id is `e7b3bc2a2f20` (the legacy dataset) must not be used.
4. **Harness.** The gate replay and the lag-probe replay must build the same engine. Today the lag probe passes no hints and cannot enable `vital` (`lag_probe.py:303`). Reports carry the score rule and the decision rule side by side, the hold counters, and activity counts (vital flags, session records, warns, halts).
5. **Bars, unchanged:** the A1.7 cells, lag limits 3 / 3 / 12 days, P1 to P4, the latency budget, the F2 bar for vital (benign false-flag at most 1 % of sessions; unmet today and not lowered) and the escalation-rate bar (2 % of benign calls).
6. **Comparison and stop rules** as below. Everything is reported, including failures.

### 8.2 Runs

All on `a455b10c705d`, 174,878 calls per full replay, except the last bullet below. "Set" is the four stage-1 switches together.

| id | configuration and protocol | replays | pre-registered expectation |
|---|---|---|---|
| M0 | frozen hold candidate alone, spec §5.2 allow-all | 1 | reproduces the recorded score hash and hold counters of `docs/decisions/evidence/a2-gate/post-fix-check/hold-theta-w500-s3-d3-m10-nid.json` |
| M1 | hold + set, spec §5.2 allow-all | 1 | per-row fused score and θ, hold counters and every non-session record equal M0; activity counts above zero, or the check is vacuous |
| M2 | hold + set, and set alone, oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) | 2 | scores bit-identical between the two; `held` is 0 |
| M3 | set alone, spec §5.2 allow-all | 1 | reference for the session report: warn and halt rates by session class, with hold (from M1) and without. Report only |
| M4 | lag probe: hold alone, and hold + set, spec §5.2 allow-all | 2 | hold alone reproduces the recorded lags (3 / 0 / 21 days); the two replays are equal row for row |

- **Full replays: 7**, about 1.22 million calls (the two lag replays add the injected probe calls).
- **Contingent:** 1 more if M0 does not reproduce (the same run without schema hints, to isolate them); up to 4 more to bisect a mismatch in M1 switch by switch. Ceiling: 12.
- **If item 18(a) is approved:** at least 1 more full replay, hold alone with declared `kind` hints. It becomes the reference M1 is compared with; M0 still checks that the recorded evidence reproduces. Ceiling then at least 13.
- **Short runs:** the three single-agent poisoning scenarios (18,728 + 20,000 + 24,968 calls; `tests/a2/test_poisoning.py:83-88`) for hold alone and hold + set, 6 replays, about 127,000 calls, expecting row-for-row equality; and latency in the perf-test shape (15,000 calls each) for both, with the cost of `update` reported beside `score`.
- **Recommended before step 4 (item 20), only with an explicit yes to items 12 and 20:** the trajectory bench seed 0, hold + `sessions` + `vital` and the same without hold, under both protocols: 4 replays, about 710,000 calls. This is the only place the false-halt bar is defined.

**Stop rule.** If M0 fails to reproduce or M1 shows any difference, no lift goes ahead: the central claim is false at full size and the refusal stays. The contingent replays are then diagnosis only (which input or which switch differs); their result cannot rescue the lift without a new owner decision.

**What a pass means.** Stage 1 inherits hold alone's score-based numbers under spec §5.2 allow-all, including its 14 open failures. It says nothing about any other seed. Any confirmation needs fresh seeds (4 or higher), generated after the candidate and protocol are frozen.

**Not in this plan.** Stage 2 and every refused switch. For scale: measuring all eleven switches with and without hold, under both protocols with lag, on SW1 seed 0 and the trajectory bench seed 0, was costed by one mapping pass at a minimum of 105 full replays. That minimum reuses decision 010's rows without hold instead of re-running them; re-running them makes it 131, and up to 12 more if each switch needs its own lag reference under the review protocol. That matrix is not recommended.

## 9. What was not determined

- Any size on SW1: how many calls fall in each disagreement class, how far warn and halt rates move under hold, how often a vital score tops the fused scores on a flagged call.
- Whether isolation holds at SW1 size. It follows from the code and three toy probes agree, but nothing was replayed.
- Whether loading schema hints changes any fused score for the frozen candidate. By reading it does not; M0 would settle it.
- Whether declared `kind` hints change the frozen candidate's seed-0 numbers. They change a scoring input, so they probably do for some tools; not measured.
- How often the tool-kind routes occur on SW1 (a tool seen only through held calls; a write whose response carries an item count), and whether session ids are unique per agent in the traces.
- Whether the flow-rate bias with the gate on a cold key actually occurs; it is inferred from the code and no probe ran the gate's prerequisite branch with schema hints.
- Whether any existing test would fail under the proposed rules. No test was run against them.
- Latency and state size with hold on. Spec A2.7 pins no latency figure for hold (`docs/spec.md:862`).
- The Go port, where the escalated score can differ from the fast score, so "the fused score" has two candidates.
- Which statistic of θ the `theta` field of the frozen candidate's evidence file holds.
- Three standing constraints are treated as binding. "Held-score backfill disabled" has a committed source (`docs/decisions/evidence/a2-gate/rev3-investigation/README.md:155-157`; `docs/decisions/011-a2-hold-flagged.md:72-74`). The other two (no trust from recurrence or reviewer labels in fixtures; no seed-0 hard-coding or trace-fitted caps) are the owner's instructions as given to this work; the first is partly recorded as a description of the A2 test design (`docs/decisions/evidence/a2-gate/tdd-plan.md:146-150`), and no committed statement of the second was found.
- The escalated share of calls, vital's `STALL` rate and session warn and halt rates with hold on. They were measured with hold off only.
- The owner's next two goals get no design here: triage of the Tier-1 failure under spec §5.2 allow-all (section 6 only says where its cause can and cannot live), and monitoring levels for an all-in-one engine (item 16 only says what the switches already sort into).
- I did not re-run any probe. Probe figures quoted here come from the mapping, design and critique passes; where two of them disagreed I went by the code, as listed in section 2.3.
