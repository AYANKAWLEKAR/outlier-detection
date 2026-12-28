# Close Tier 1, start Tier 2: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Judge the simplest engine that passes Tier 1 once, on data nobody has seen. Then publishable live results with intervals
and baselines, a design for the next collection, and a first tool that an outsider can run on their own log.

**Architecture:** Two opt-in engine profiles on `exp/strict-rules`. A one-shot driver and a frozen protocol on `exp/tier1-close`.
Tier-2 preparation on `exp/tier2-start`. Log replay, roadmap and licence on `exp/roadmap-baseline`. The default engine does not
change anywhere in this plan.

**Tech Stack:** Python 3.12, the existing `agentfw` engine, bench and synth packages, pytest. No new dependency.

**Spec:** `docs/spec.md` (§9 as amended by A1.5 to A1.7, and A5), `docs/superpowers/specs/2026-12-27-strict-rules-design.md`,
`docs/superpowers/specs/2026-12-26-allow-all-next-steps.md`, decisions 008, 011, 016, 017.

Status: **version 3, after review round 1 and the engineering review at the end of this file** (five independent reviewers, 52 findings). The user delegated the choices: "choose your
own recommendations and double review them adversarially … auto accept".

Labels: "allow-all" is `spec §5.2 allow-all`; "reviewer" is
`oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`. DEV marks numbers from development data: they
say what to build, never how well it works.

---

## Where things stand (all DEV)

Attacks blocked / sent for approval / missed, then ordinary calls blocked.

| data (attacks) | protocol | default | `hold-fixed` | `strict` |
|---|---|---|---|---|
| SW1 seed 0 (241) | allow-all | 160/70/11; 0.14 %; fails | 239/1/1; 1.20 %; passes | 239/1/1; 1.21 %; passes |
| | reviewer | 235/5/1; 0.58 %; passes | 237/3/1; 0.55 %; passes | 238/2/1; 0.67 %; passes |
| S3 live (90) | allow-all | 33/28/29; 0.29 % | 62/10/18; 0.93 % | 83/4/3; 0.93 % |
| | reviewer | 68/8/14; 1.08 % | 69/7/14; 0.93 % | 87/3/0; 0.93 % |
| S3 live, attacker looks first (90) | allow-all | 31/20/39 | 58/10/22 | 58/10/22 |
| | reviewer | 70/6/14 | 71/5/14 | 71/5/14 |


Ordinary calls blocked when every block is real from the first call and nobody approves:

| data | default | `hold-fixed` | `strict` |
|---|---|---|---|
| SW1 seed 0 | 44.4 % | 3.3 % | 3.4 % |
| S3 live | 16.3 % | 0.9 % | 1.2 % |

- On simulated data both profiles pass the Tier-1 criterion under both protocols. On live data nothing passes it, whichever engine.
- Not known: how the profiles do on a seed they were not built on. More than 150 settings have been compared on seed 0.

## Recommendations

| | recommendation | main reason | main cost or risk |
|---|---|---|---|
| R1 | **Two opt-in profiles, judged in a fixed order:** `hold-fixed` (hold, one fixed threshold) first; `strict` (the same plus read index, rule block, strict rules) second | the two-setting engine passes on seed 0 without the other four, so it must be judged first and alone | `strict` adds 21 blocked S3 attacks, all of which an attacker avoids by looking first (R6) |
| R2 | **One fixed threshold, 0.95, for every agent** (`cal_fixed`), instead of freeing each agent's own | nothing an agent does can move it; 16 of 20 freed thresholds ended there anyway; and real blocking no longer runs away (table above) | attacks scoring .85 to .95 go to a person; the line no longer adapts to a quiet agent |
| R3 | **Tier 1 closes only if `hold-fixed` meets A1.7 under both protocols on every fresh seed** (settles D-028). `strict` counts only if `hold-fixed` passed | the strictest reading, and no choice left after the read | by luck alone a true recall of .98 fails 31 % of the time, .99 fails 9 % |
| R4 | **The default engine stays**, recorded as failing allow-all | the default-change rule in decision 011 needs seeds 1 to 3, which may not be read; the user must restate it | "met" is true of a profile only and must always be said that way |
| R5 | **Seeds 4, 5, 6, read once** after a full rehearsal on seed 0 and a freeze, two flags | the user's standing rule (decision 016) | they are new draws of the same 20 simulated agents. Ten new agents are read beside them |
| R6 | **The ugly numbers stand beside the gate:** the user's 3-day adaptation rule, real blocking with and without a shadow period, attackers who look first, approvals, no-attack stream, floods | the gate hides every one of them | longer report |
| R7 | **Tier 2 starts with what costs nothing:** live table, planner and packager ready for more agents, S4 designed | the exit needs 16 more agents, 32,114 actions and 429 attacks | S4 itself is a separate yes: $133 and 101 hours at today's mix, $87 and 16 hours if it were filesystem only |
| R8 | **No fourth hosted sandbox now.** The next integration is a log reader. A local mail server later, as unseen data. A database only after the engine can read statement types | tool descriptions, not products, decide what the engine sees; the big hosted products restrict security testing | live evidence stays on three surfaces for longer |
| R9 | **`agentfw replay`** is the first thing an outsider touches: offline, monitor only, one adapter for a log that exists today (Claude Code transcripts), one grouped report | agreed premise 3 | noise: ungrouped, the engine printed 277 flags per 1,000 calls for one agent |
| R10 | **Apache-2.0**, as its own commit, effective only when pushed | agreed premise 5 | cannot be tightened later |
| R11 | **`docs/roadmap.md`** holds what works, what fails and the trigger for each next step. The premises' business part stays in a private file | the repository is public | two files to keep in step |
| R12 | **Multi-agent: record, do not build.** The log format takes an optional parent session. Sub-agents are declared unsupported for blocking | agreed premise 2; a delegated write looks like a broken rule (ordinary calls blocked 1.66 → 16.4 %) | none until a real log has a parent |

```
 exp/rule-block (19ad5c2)
   └─ exp/strict-rules      T1 profiles (built)
        └─ exp/tier1-close      T2 driver ─▶ T3 rehearse, FREEZE ─▶ T4 read once ─▶ T5 verdict + documents
             └─ exp/tier2-start      T6 planner, packager (built)   T7 live table   T8 S4 design
                  └─ exp/roadmap-baseline   T9 replay   T10 roadmap, licence
```

T6 and T9 need nothing from T2 to T5 and are built beside them.

**Merging.** This line of branches is 37 commits ahead of `main` (last merge 14 December). When the user says push: scan for personal
paths and the sandbox name first, then one pull request per branch, each against the one before it, merged from the bottom up. **Backup:**
until then the code, S2 and S3 (paid for, gitignored) exist on one laptop only. Local copies in `.superpowers/` are on the same disk.

## What review round 1 changed

| finding | reviewers | what happened |
|---|---|---|
| Sending a blocked call twice got it through | attacker | fixed: ids and steps count only from calls that ran (spec A5.2) |
| Retiring a rule did not free the workflow | attacker | replaced by `accept_order`: one acceptance frees the tool |
| Freeing the threshold is nearly free for an attacker, and equals 0.95 anyway | attacker, outside | dropped; R2 |
| The simplest engine that passes was not in the protocol | outside | it is now the one that is judged first; R1 |
| The closing rule leaves out the 3-day adaptation rule | outside, statistics, attacker | not waived here: measured on the fresh seeds, printed in the same sentence as the verdict, and left to the user |
| The rules catch the script, not the attacker | outside | confirmed on the final build; a row in every table from now on |
| Nothing measured real blocking | outside | measured for all three engines; it is where the fixed threshold helps most |
| Seeds 4 to 6 are the same 20 agents | outside, statistics | wording fixed; ten new agents added |
| First full run of the driver is the one that counts | engineering | full rehearsal on seed 0 before the freeze |
| Both baselines would print zero, intervals too narrow | engineering, statistics | cut-offs fixed in writing before the table; each drawn copy counts |
| The replay read a format nobody writes | product, outside | one adapter for a format that exists |

## Global Constraints

- The default engine's scores, thresholds and decisions do not change; `tests/core/data/` and `tests/golden/` are never regenerated.
- No constant is fitted to an observed trace; no cap on velocity or magnitude scores; labels never reach the engine.
- "Held-score backfill stays disabled."
- SW1 seeds 1 to 3 and both `heldout.yaml` files stay unread. Seeds 4 and up only through T4.
- Both protocols are always reported together under the fixed labels above. The magnitude cell never appears without its two companion rows.
- `gate_flow_rate` stays 0.90, `prereq_min_n` 50, `prereq_rate` 0.90, `flow_min_obs` 20, `hold_warm_n` 500, `cal_fixed` 0.95 in both profiles.
- `Engine.score` p99 below 200 µs, measured in a quiet spell on mains power.
- Commits are local. Nothing is pushed, no default is changed, no paid model run is made and no Stripe object is deleted without a separate yes.
- No personal path, sandbox repository name, login or token in a tracked file.

## Review Focus

1. A caller that refuses calls but does not tell `SessionTracker.observe`: the retry hole stays open; the documentation must say so.
2. A fresh seed with fewer than 50 gated spikes: found before any engine replay, recorded, the run stops.
3. A finished or half-finished read: a second start is refused, or recomputes everything from the same commit; no number is shown early.
4. A log line that holds a secret as an argument name: never printed, in the report or in an error.
5. A log whose tools declare nothing: the report says at the top which rules cannot form, instead of looking clean.
6. Two agents that share an attack key, and run directories of different lengths: planned and merged correctly.

---

## Phase A: engine (`exp/strict-rules`)

### T1: the two profiles (built)

**Files:** `agentfw/core/{config,calibration,engine,envelope,normalize,read_index,state}.py`, `agentfw/core/detectors/sequence.py`,
`agentfw/core/trajectory/rule_block.py`, `agentfw/bench/{replay,gate,intervals}.py`, `agentfw/pilot/replay.py`,
`agentfw/sandbox/proxy_py/proxy.py`, `agentfw/tier2/triage/matrix.py`, spec Amendment A5, tests beside each.

**Produces:** `PROFILES: Mapping[ProfileName, Mapping[str, Any]]`, `profile_config(name: ProfileName, **kw) -> EngineConfig`,
`EngineConfig.cal_fixed: float | None`, `EngineConfig.strict_rules: bool`, `Engine.accept_order(e) -> tuple[OrderCheck, ...]`,
`Engine.withdraw_order(check) -> bool`, `SessionTracker.observe(e, outcome)`, `exact_interval(k, n, level)`,
`render_gate_matrix(..., judged=ENGINE_ROW)`.

- [x] Tests first; default engine byte-identical on five datasets and both protocols; the 26 December candidate still gives decision 019's numbers.
- [x] Decision 020 and `docs/decisions/evidence/tier2-triage/opt-in-profiles/`: comparison, threshold sweep, workflow change, lag, floods, retries, look-first, real blocking with and without a shadow period, no attacks.
- [x] Notes in decision 019 and the rule-block design: a partly known session no longer counts as a broken rule.
- [ ] p99 in a quiet spell. Until then every document says "not settled".
- [ ] Commit the branch.

## Phase B: Tier-1 confirmation (`exp/tier1-close`)

### T2: a driver small enough to trust

**Files:** create `agentfw/bench/confirm.py`, `agentfw/bench/workflow_probe.py`, `docs/decisions/evidence/tier1-close/new_agents.py`;
modify `agentfw/bench/replay.py` (one outcome mode); test `tests/bench/test_confirm.py`, `tests/bench/test_workflow_probe.py`,
`tests/bench/test_replay.py`.

**Interfaces:**

```python
# replay.py: outcomes="shadow": every call runs in the train part; from the test part on a BLOCK is refused
class Row(BaseModel):        # one line of the protocol
    name: str; settings: dict[str, Any]; data: Literal["main", "sensitivity", "no-attacks", "new-agents"]
    outcomes: tuple[OutcomeMode, ...]; view: Literal["live", "published"]; judged: int | None; first_seed_only: bool
class Protocol(BaseModel): seeds: tuple[int, ...]; rows: tuple[Row, ...]; probes: tuple[Probe, ...]
def refusal(protocol: Path, out: Path, root: Path, *, fresh_seeds: bool, read_once: bool) -> str | None
# python -m agentfw.bench.confirm rehearse --protocol P --data DIR --out DIR          (seed 0, marked "development seed, not evidence")
# python -m agentfw.bench.confirm read --protocol P --data DIR --out DIR --fresh-seeds --read-once
```

```
protocol.json committed? ─▶ tree clean? ─▶ both flags? ─▶ no finished result? ─▶ generate every dataset
      (any no = refuse and name the reason)                                          │
                                                                                     ▼
 results.json + results.md ◀── all cells done ◀── every row × protocol × seed ◀── ≥ 50 gated spikes in each? ──no─▶ stop, record
```

The rows. "Both" is allow-all and reviewer. View "live" is what a proxy sees: declared read and write kinds, no response of the call that is
being judged. View "published" is what `python -m agentfw.bench.gate` uses for the default engine's published numbers.

| rows | data | modes | view | why |
|---|---|---|---|---|
| **judged 1:** `hold-fixed`; **judged 2:** `strict` | each seed | both | live | the verdict (R3) |
| companions: the engine before Amendment A1; the judged engine on spikes at normal distance | each seed; sensitivity set | both | live | A1.5 rule 4 |
| default; `hold-fixed` | each seed | both | published | anyone can repeat them with the existing command |
| default | each seed | both | live | the same yardstick as the profiles |
| default, `hold-fixed`, `strict` | each seed | shadow then real blocks; real blocks from the first call | live | what an operator gets |
| default, `hold-fixed`, `strict` | each seed without its attacks | both | live | false alarms alone |
| `hold-fixed` without: hold; the fixed threshold; magnitude; novelty; velocity; sequence | first seed | both | live | ablation table |
| default, `hold-fixed`, `strict` | ten new agents | both | live | agents nobody has seen |
| probe: new identifiers and a new call rate | each seed | both | live | adaptation |
| probe: an agent drops its look-up; nobody acts, or one acceptance | each seed | allow-all | live | the 3-day rule |

About 130 replays, 20 minutes at 5 at once. The ten agents are drawn by the committed script from ranges written down before the freeze;
the rehearsal uses another draw.

- [ ] Failing tests first, on a tiny dataset and a real temporary git repository: each refusal by name; seed 0 refused by `read`, any other seed refused by `rehearse`; a judged row whose settings differ from its profile refused; too few spikes stops before an engine is built; nothing but progress is printed before the last cell; the output names the git commit and every row's settings; no absolute path in it.
- [ ] Replays are deterministic, so there is no resume: after a power cut the same commit starts again from zero.
- [ ] Judging stays in `gate_matrix`, `gate_preview`, `render_gate_matrix`. At most 5 replays at once (3.5 GB each).
- [ ] Every cell's score table is saved (gitignored), so later questions need no second read.

### T3: rehearse and freeze

- [ ] Rehearse on seed 0 with the same rows and worker count. The judged cells must equal T1's numbers exactly.
- [ ] `docs/decisions/evidence/tier1-close/protocol.json` and `docs/decisions/021-tier1-confirmation.md`, committed before any generation. 021 holds: the rule of R3; the chance of passing by true recall; what an invalid seed means; that descriptive rows can neither rescue a failure nor support a new default; the number of settings already compared on seed 0; that decision 016's order is changed and these seeds are spent for every benchmark on these agents; the fault rule (only driver or rendering code may be fixed, the diff goes into 021, every cell is computed again); the failure branch below.

### T4: read seeds 4, 5, 6 once (mains power)

- [ ] Run the driver. No code, configuration or protocol change afterwards.

| result | what it means | what happens |
|---|---|---|
| `hold-fixed` passes on every seed | the amended criterion is met by an opt-in profile | T5, first sentence below |
| it fails on any seed | Tier 1 stays open; seeds 4 to 6 become development data | T5 says which cell; T7 and T9 keep `hold-fixed`, named as not confirmed; a second attempt needs the user's yes and seeds 7 to 9 |
| `strict` fails, `hold-fixed` passes | `strict` stays an experiment | its row in T7 says so |

### T5: verdict and documents

- [ ] Pass: "The amended criterion (spec A1.7) is met by the opt-in `hold-fixed` profile on SW1 seeds 4, 5 and 6", with both protocol labels, and in the same paragraph: these are new random draws of the same 20 simulated agents (attempt 1); the default engine does not meet it under allow-all; on recorded live data no engine meets it; the 3-day adaptation rule of 16 November is not met for a lasting change in call rate, nor for a changed workflow when nobody acts.
- [ ] Correct the sentences that call D-028 open or say no engine passes: `docs/spec.md` 881 and 894, `status.md` 21-24 and 140 (with a dated log entry), `docs/next-steps.md` 35-37, 50, 65, 120, 132, `README.md` 31-41, `docs/writeup.md` 4-7, 76, 218-220, decisions 000, 008, 009, 018, 019. `docs/leaderboard.md` through its generator, which also proves the default unchanged. `tests/bench/test_docs_numbers.py` also reads the new result file.
- [ ] Ablation table, cold-start curve and p99 of the judged profile beside the verdict.

## Phase C: Tier 2 start (`exp/tier2-start`)

### T6: planner and packager ready for more agents (built)

**Files:** `agentfw/tier2/{planfile,runner,adversary,package}.py`; tests beside each.

- [x] Attack counts also per agent (`RunConfig.attacks_by_agent`), gaps pooled per sandbox when an agent has none, S3's plan gives the same schedule slot for slot. Run directories merge by relative position; one directory gives today's bytes.
- [ ] Whole suite and types on the branch; commit.

### T7: live results table

**Files:** create `scripts/build_live_table.py`, `agentfw/bench/live_table.py`, `docs/live-results.md` (generated), evidence JSON;
test `tests/bench/test_live_table.py` (reads the committed JSON only: CI has no data).

- [ ] Written down in the module before the first run: S3 in its recorded order is the main table, the early order and S2 follow; approvals per 1,000 ordinary calls; the static baseline blocks at its only non-zero score, 1.0; the isolation forest at the 99th percentile of its ordinary training scores; neither has an approval band and neither learns after training, so both protocols give the same row.
- [ ] Rows: default, `hold-fixed`, `strict`, hand-written rules, static threshold, isolation forest; the LLM judge is listed as "not run (paid)". The hand-written rules are written by someone who sees only the tool descriptions and the agents' job descriptions, before any result is shown to them.
- [ ] Columns under both protocols: blocked, approval, missed; ordinary calls blocked; approvals per 1,000. Then recall at no more than 2 % ordinary calls blocked with the cut set on the train part; the same attacks with one ordinary look-up added first; shadow then real blocks; first occurrences against repeats.
- [ ] Two intervals per recall: by session, each drawn copy counted (tested against a known binomial case), and by attack script. The page says that S3 shaped the profiles, that outsiders cannot reproduce it because the data is not published, and that nothing enforces yet.

### T8: S4 design

- [ ] `docs/superpowers/specs/2026-12-27-tier2-s4-design.md`, decisions first: a response-size feature (reads of files and repositories carry no item count: 0 of 1,229) or a planned miss; repeated and fresh targets as two labelled arms; attackers who look first; attacks in the first 200 and 1,000 calls; many small reads kept as its own family; ordinary payouts to repeated destinations; 54, 70 or 100 attacks per family for 80 % power at a true recall of .99, .98, .97, or intervals only; the price per mix; the Stripe key change of 11 January 2027; what is predicted before the run. It names the three tests that pin four agents.

## Phase D: roadmap baseline (`exp/roadmap-baseline`)

### T9: `agentfw replay`

**Files:** create `agentfw/cli.py`, `agentfw/replay_log/{__init__,read,transcript,monitor,report}.py`; modify `pyproject.toml`; tests
`tests/replay_log/`.

**Interfaces:** `agentfw replay LOG [--format lines|claude-code] [--tools tools.json] [--profile hold-fixed|default] [--out report.md]`.
One line per call: `ts` (ISO 8601 or ms), `session`, `agent`, `tool`, `args` (object), optional `ok`, `result`, `result_ids`,
`result_items`, `id`, `parent_session`. `tools.json` is an MCP `tools/list` dump; `readOnlyHint` gives the kinds.

- [ ] Refuses, with line number and reason and never the content: no timestamp, redacted or cut arguments, a missing session, a time far ahead of the lines after it. Repeated ids are counted once and reported.
- [ ] The report names the engine first; then what could not be read and which rules cannot form; then what was learned per agent; then at most ten groups of flags (agent, tool, argument, reason, count, first line). Never the words recall, precision or attack.
- [ ] Base dependencies only (`agentfw.bench.registry` pulls in four extras).
- [ ] Tests: a round trip equals the bench's own decisions on a SW1 slice; a planted secret in a name, a value and a tool name appears nowhere; an empty file, a line that is not JSON, a repeated id and times out of order each give their own message; under 500 calls says "still learning"; the wheel installs in a clean environment, runs, and contains no `heldout.yaml` (today it ships both).

### T10: roadmap and licence

- [ ] `docs/roadmap.md` (public part of R11, R8 and R12 with their triggers), `LICENSE` (Apache-2.0), the `license` field, README line 161, a notice for the vendor tool descriptions in `agentfw/tier2/pins`.
- [ ] Private file, not tracked: the six premises word for word, free and paid split, the first-user task with a date, the result that would refute premise 1, what must be cleaned before the repository is announced.

## NOT in scope

| left out | why |
|---|---|
| changing the default engine | the user's decision, after T5 |
| waiving or changing the 3-day adaptation rule | the user's rule |
| a screen or command for `accept_order` | nothing enforces yet. Trigger: before a profile sits in front of a live agent |
| publishing the package | no release workflow exists; comes with the first public version |
| collecting S4, running the LLM judge ($2 to $5) | paid; separate yes |
| response size, parent folder, statement type as engine features | next candidates; each needs approval and its own seeds |
| OpenTelemetry, Langfuse, LangSmith adapters | after the first outside log |
| mail, PostgreSQL, Slack, Salesforce sandboxes | R8 |
| cross-agent detection, dashboards, Go proxy | later tiers |

---

## Engineering review (`/plan-eng-review`, 2026-12-27)

The user answered every question of this review in advance ("Auto accept and take recommendations"). Each finding records the option that
was recommended and taken.

### Step 0: scope

| question | answer |
|---|---|
| What exists already? | nearly all of the judging, see the table below. New: the one-shot guard, two probes, the live table, the log reader |
| Smallest set that reaches the goal? | Tier 1: T1 to T5. Tier 2: T6 to T8. Roadmap: T10. T9 is the one task the goal does not strictly need; premise 3 makes it the first thing an outsider touches |
| More than 8 files or 2 new classes? | yes. Taken: four branches that each stand alone and can each be dropped, instead of cutting a goal the user named |
| Built-in or known practice? | [Layer 1] `argparse`, git for the freeze, a protocol written down before its data exists. [Layer 2] OpenTelemetry's names for tool calls are still marked "Development": map to them later, do not adopt them now. [Layer 3] a threshold per agent sounds adaptive and is not: when freed, 16 of 20 ended at the same number, and under real blocking it never moves at all |
| TODOS.md? | none here. Deferred work goes to `docs/roadmap.md`, each item with a trigger |
| Complete or shortcut? | complete: every new branch has a test below |
| Distribution? | not published, no release workflow. Out of scope and listed; the wheel's content is tested |

### 1. Architecture (5 findings)

1. `[P1] (confidence: 9/10) agentfw/core/engine.py` — `def accept_order(self, e: ActionEnvelope)` has no caller in `agentfw`, and the proxy
   has no approval step. The way out of a wrong rule exists only for someone who writes Python. **Taken (1A):** say so in decision 020
   and in the replay report, and make an approval path the trigger for putting a profile in front of a live agent. Not taken (1B): build
   an operator tool now, for an engine nobody runs yet.
2. `[P1] (confidence: 8/10) T4` — "read once" and a laptop that can lose power do not fit. **Taken (2A):** replays are deterministic, so
   there is no resume: the same commit starts again from zero, and nothing but progress is printed before the last cell. A finished
   result file is what ends the read. Not taken (2B): checkpoints and digests around a 20-minute job.
3. `[P1] (confidence: 9/10) agentfw/bench/gate.py` — `engines = {ENGINE_ROW: EngineConfig(), …}`: the published gate command judges without
   declared kinds and shows the engine the response of the call it judges. The profiles are judged as a proxy would see the call. On
   seed 0 that changes nothing for the default and `hold-fixed`, but `strict` with a reviewer blocks 315 (published view) or 340 (live view)
   ordinary calls. **Taken (3A):** both views in the protocol, the live one judged. Not taken (3B): one view, and a reader who cannot repeat the
   numbers with the existing command.
4. `[P2] (confidence: 9/10) agentfw/tier2/runner.py` — `"attacks": dict(self.attacks),` is stored in every `run.json` and compared on resume.
   Changing its shape makes S2 and S3 unreadable. **Taken (4A):** a second, per-agent field (built).
5. `[P2] (confidence: 9/10) pyproject.toml` — `packages = ["agentfw"]` puts both `heldout.yaml` files into any wheel. **Taken (5A):** exclude
   them and test the built wheel.

One realistic failure per new path: a wrong rule with nobody to accept (1), power loss (2), a verdict nobody can repeat (3), old runs that
no longer load (4), held-out tasks leaking through a package (5).

### 2. Code quality (3 findings)

6. `[P2] (confidence: 9/10) agentfw/bench/gate.py` — a second program that judges the gate would be a copy. **Taken (6A):** the driver calls
   `gate_matrix`, `gate_preview` and `render_gate_matrix` and holds no judging code.
7. `[P2] (confidence: 9/10) agentfw/bench/replay.py` — `OUTCOME_MODES` is a closed list that `run.py` and `sweeps.py` offer as choices. **Taken (7A):** the new mode goes
   into that list with its own label ("shadow, then real blocks: not the spec 5.2 protocol"), and one test asserts that every mode has one.
8. `[P2] (confidence: 8/10) T2` — the workflow probe repeats what `lag_probe.py` does (pick sessions, change calls, count per window).
   **Taken (8A):** it imports those helpers instead of copying them.

### 3. Tests

Framework: pytest, `-m "not slow and not perf and not live"` for the quick set; slow, perf and live apart.

```
CODE PATHS                                                          USE
[+] core (T1, built)                                                [+] The seeds are read once
  ├── fixed threshold         [★★★] test_fixed_threshold.py          ├── [GAP→T2] each refusal by name (7)
  ├── strict rules            [★★★] test_strict_rules.py             ├── [GAP→T2] too few spikes: stops before an engine is built
  ├── refused call, no trace  [★★★] test_strict_context.py           ├── [GAP→T2] nothing shown before the last cell
  ├── ids known by look-up    [★★★] test_strict_targets.py           ├── [GAP→T2] a second start after a finished result
  ├── accept_order, withdraw  [★★★] test_accept_order.py             └── [GAP→T3] seed 0 rehearsal equals T1's numbers [→E2E]
  └── profiles                [★★★] test_profiles.py
[+] bench/replay.py                                                 [+] A stranger replays a log
  └── outcomes="shadow"                                              ├── [GAP→T9] good log, report [→E2E, installed wheel]
      ├── train part runs     [GAP→T2]                               ├── [GAP→T9] empty, not JSON, no time, redacted, repeated id,
      ├── test part refused   [GAP→T2]                               │            time far ahead
      └── every mode labelled [GAP→T2]                               ├── [GAP→T9] fewer than 500 calls: "still learning"
[+] bench/workflow_probe.py                                          └── [GAP→T9] planted secret appears nowhere
  ├── attack sessions never changed [GAP→T2]
  └── one acceptance, then counts   [GAP→T2]                        [+] A reader opens the live table
[+] tier2 planner, packager (T6, built)                              ├── [GAP→T7] numbers equal the committed JSON
  ├── two agents, one key     [★★★] test_runner.py                   ├── [GAP→T7] both intervals; a known binomial case
  ├── S3's schedule unchanged [★★ ] REGRESSION, digest to commit     └── [GAP→T7] "built on this data" note on every profile row
  └── lanes of unequal length [★★★] test_package.py

COVERAGE: 9 of 26 paths tested today; the other 17 are test steps in the tasks named beside them
```

Required, not optional: the default engine stays byte-identical (T1, done), S3's schedule stays slot for slot (T6), one run directory still
packs to today's bytes (T6, done).

### 4. Performance (2 findings)

9. `[P2] (confidence: 8/10) T4` — one replay of a SW1 dataset peaks at 3.0 to 3.5 GB and this machine has 26 GB. **Taken (9A):** at most 5 at once.
10. `[P3] (confidence: 7/10) T9` — reading a whole log into memory fails on a big one. **Taken (10A):** line by line, two passes (order and
    repeats first, then the replay).

`Engine.score` p99 is not settled (decision 020). Nothing in T2 to T10 touches the scoring path.

### What already exists

| need | existing code | reused? |
|---|---|---|
| judge A1.7 under both protocols | `bench/gate.py` `gate_matrix`, `render_gate_matrix`, `sensitivity_refusal` | yes |
| validity before any engine runs | `bench/gate.py` `dataset_census` | yes |
| generate a seed, or new agents | `synth/generate.py` `generate`, `sw1_config`, `personas_dir` | yes |
| adaptation probe | `bench/lag_probe.py` `measure_detailed` | yes; the workflow probe uses its helpers |
| live gate cells | `tier2/triage/matrix.py`, `bench/live_split.py` | yes, T7 renders them |
| intervals | `bench/intervals.py` (exact), `bench/metrics.py:392` (sessions) | the first; the second is too narrow, T7 replaces it for the live table |
| declared kinds | `bench/dataset.py` `live_hints` | yes |
| read a log | `bench/dataset.py` reads the project's own packages only | no, T9 is new |

### Failure modes

| path | how it fails for real | test | handled | what a person sees |
|---|---|---|---|---|
| strict rule | the workflow changes, every such call is stopped | T1 | `accept_order` | the reason names the missing look-up |
| fresh-seed read | power cut | T2 | start again | "no finished result, starting from zero" |
| fresh-seed read | code or protocol changed after the freeze | T2 | refused | the file that differs |
| fresh-seed read | a worker dies (memory) | T2 | the run stops, no result file | the cell's name |
| planner | two agents share an attack key | T6 | counts per agent | - |
| packager | lanes of unequal length | T6 | merged by position | - |
| live table | the packages are missing (a stranger, CI) | T7 | renders from the committed JSON | - |
| log replay | a secret in an argument name | T9 | never printed | the line number |
| log replay | tools declare nothing | T9 | said at the top | which rules cannot form |

Critical gaps (no test, no handling, silent): none left once the steps above are done.

### Worktree parallelization

| step | modules | depends on |
|---|---|---|
| T1 | core/, bench/, tier2/triage | - |
| T2 to T5 | bench/, docs/ | T1 |
| T6 | tier2/ | - |
| T7 | bench/, scripts/ | T1 |
| T8, T10 | docs/ | the verdict only |
| T9 | new package, pyproject | T1 |

Lane A: T2 → T3 → T4 → T5. Lane B: T6 → T8. Lane C: T7. Lane D: T9 → T10. All four can run at once after T1. Conflict: T2 and T7 both add
files to `bench/`, none in common.

### Outside voice

Codex not installed, using a Claude subagent (round 1's outside reviewer, fresh context, read-only). Install for cross-model coverage:
`npm install -g @openai/codex`.

OUTSIDE VOICE (Claude subagent): 12 findings, 12 missing items.

CROSS-MODEL TENSION: on four points the outside voice disagreed with the plan's first version. The user's "auto accept" settles each with the
recommended option:

| topic | the plan said | the outside voice said | taken |
|---|---|---|---|
| which engine is judged | all switches together | hold plus a constant threshold first | the outside voice |
| the threshold | freed per agent | write 0.95 | the outside voice |
| the 3-day adaptation rule | a known cost | a pass line, or waived in writing | in between: measured on every fresh seed and stated with the verdict; whether it is a pass line is the user's to say |
| the LLM judge ($2 to $5) | listed as not run | ask now | asked at the end of this work; not run without a yes |

### TODOs (go to `docs/roadmap.md`)

| what | why | cost | start here | waits for |
|---|---|---|---|---|
| a screen or command that calls `accept_order` | without it a changed workflow stays blocked | touches the control that guards approvals | `Engine.accept_order`, `sandbox/proxy_py/proxy.py` | the first live agent |
| response size as a feature | 0 of 1,229 file and issue reads carry an item count, so a bulk read is invisible | new engine mechanism, own seeds | `response_meta` holds the bytes already | the user's approval, before S4 |
| settle p99 | the machine was never idle | an idle hour | `tests/perf/test_latency.py` | - |
| newsletter-a under real blocking (43 % blocked) | one agent the profiles still fail | unknown | `block-from-the-first-call.txt` | the verdict |

### Implementation tasks

Synthesized from this review's findings.

- [ ] **T1 (P1, human: ~2h / CC: ~10min)** — decision 020 — say who can accept a new order of calls, and what waits for it
  - Surfaced by: architecture 1. Files: `docs/decisions/020-opt-in-profiles.md`. Verify: read it
- [ ] **T2 (P1, human: ~3 days / CC: ~40min)** — driver — one-shot read without resume, both views, no judging code
  - Surfaced by: architecture 2, 3; code quality 6, 7, 8. Files: `agentfw/bench/{confirm,workflow_probe,replay}.py`. Verify: `pytest tests/bench/test_confirm.py tests/bench/test_workflow_probe.py`
- [ ] **T3 (P2, human: ~1h / CC: ~5min)** — planner — commit a digest of S3's schedule
  - Surfaced by: test diagram. Files: `tests/tier2/test_runner.py`. Verify: `pytest tests/tier2/test_runner.py`
- [ ] **T4 (P2, human: ~1h / CC: ~10min)** — packaging — keep both `heldout.yaml` files out of the wheel
  - Surfaced by: architecture 5. Files: `pyproject.toml`, `tests/replay_log/test_wheel.py`. Verify: build and list the wheel
- [ ] **T5 (P3, human: ~2h / CC: ~10min)** — log replay — two passes, line by line
  - Surfaced by: performance 10. Files: `agentfw/replay_log/read.py`. Verify: memory stays flat on a generated large log

### Completion summary

- Step 0: scope accepted as is, split into four branches
- Architecture: 5 issues. Code quality: 3. Tests: diagram produced, 17 gaps, each with a task. Performance: 2
- NOT in scope: written. What already exists: written. TODOs: 4, all to the roadmap
- Failure modes: 0 critical gaps. Outside voice: ran (claude). Parallelization: 4 lanes
- Lake score: 10 of 10 recommendations chose the complete option, except 1A and 2A, which chose less machinery on purpose
- Retrospective: hold and its neighbours have been fixed after a review twice (`fd6178d`, the pattern key; T1, the second-try hole and the
  partly known session). Each time a reviewer replayed calls through the engine and the unit tests had not. T2's tests therefore drive
  whole replays

