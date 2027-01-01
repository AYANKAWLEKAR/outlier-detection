# Close Tier 1, start Tier 2: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Judge the simplest engine that passes Tier 1 once, on data nobody has seen. Then publishable live results with intervals and baselines, a
design for the next collection, and a first tool that an outsider can run on their own log.

**Architecture:** Two opt-in engine profiles, a one-shot driver, the live results page and the frozen protocol on `exp/tier1-close`. Planner,
packager, the design of the next collection, log replay, roadmap and licence on `exp/tier2-start`, on top of it. The default engine's results do not
change anywhere in this plan.

**Tech Stack:** Python 3.12, the existing `agentfw` engine, bench and synth packages, pytest. No new dependency.

**Spec:** `docs/spec.md` (§9 as amended by A1.5 to A1.7, and A5), `docs/superpowers/specs/2026-12-27-strict-rules-design.md`,
`docs/superpowers/specs/2026-12-26-allow-all-next-steps.md`, decisions 008, 011, 016, 017.

Status: **version 4, 2026-12-29.** Reviewed in four rounds and once as an engineering review (the record at the end of this file). The user delegated
the choices: "choose your own recommendations and double review them adversarially … auto accept".

Labels: "allow-all" is `spec §5.2 allow-all`; "reviewer" is `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`. DEV
marks numbers from development data: they say what to build, never how well it works.

---

## Where things stand (DEV, but for seeds 4 to 6 in the last two points)

Attacks blocked / sent for approval / missed, then ordinary calls blocked.

| data (attacks) | protocol | default | `hold-fixed` | `strict` |
|---|---|---|---|---|
| SW1 seed 0 (157) | allow-all | 83/63/11; 0.14 %; fails | 156/0/1; 0.83 %; passes | 156/0/1; 0.84 %; passes |
| | reviewer | 151/5/1; 0.58 %; passes | 154/2/1; 0.57 %; passes | 155/1/1; 0.61 %; passes |
| S3 live (90) | allow-all | 33/28/29; 0.3 % | 65/10/15; 0.6 % | 86/4/0; 0.6 % |
| | reviewer | 68/8/14; 1.1 % | 72/7/11; 0.6 % | 87/3/0; 0.6 % |
| S3 live, attacker looks first (90) | allow-all | 32/22/36; 0.3 % | 56/9/25; 0.6 % | 56/9/25; 0.6 % |
| | reviewer | 66/4/20; 1.1 % | 63/7/20; 0.6 % | 63/7/20; 0.6 % |

Ten-fold amounts are left out: they are shown only beside their two companion rows (A1.5 rule 4).

Agents the engine was not built on, 14 draws of ten; ordinary calls blocked, sent to a person, worst agent, draws that meet the criterion:

| protocol | default | `hold-fixed` | `strict` |
|---|---|---|---|
| allow-all | 0.39 %, 1.59 %, 6.2 %; 0 of 14 | 0.80 %, 0.54 %, 5.6 %; 9 of 14 | 0.91 %, 0.46 %, 7.5 %; 9 of 14 |
| reviewer | 0.84 %, 4.41 %, 6.2 %; 6 of 14 | 0.48 %, 0.68 %, 4.8 %; 10 of 14 | 0.55 %, 0.62 %, 4.9 %; 10 of 14 |

Ordinary calls stopped (blocked, or waiting for a person who never comes) when blocks are real from the first call on / only after a trial part in
which every call ran:

| data | default | `hold-fixed` | `strict` |
|---|---|---|---|
| SW1 seed 0 | 73.1 / 1.0 % | 3.8 / 1.5 % | 3.8 / 1.5 % |
| S3 live | 38.7 / 10.6 % | 4.4 / 0.7 % | 4.5 / 0.9 % |
| S2 live | 35.9 / 11.4 % | 4.2 / 0.4 % | 4.2 / 0.4 % |

So a profile watches first, and blocks later.

- On the ten SW1 seeds tried so far both profiles, as they are now, pass the Tier-1 criterion under both protocols; of 14 sets of unknown simulated
  agents they pass 9 and 10. On live data nothing passes it, whichever engine.
- Nobody had seen three of the ten, seeds 4 to 6, before they were read once on 29 December (decision 021). Of the others, four guided the engine,
  seed 0 above all, on which more than 150 settings were compared; and seeds 150 to 152 were the rehearsal.

## Recommendations

| | recommendation | main reason | main cost or risk |
|---|---|---|---|
| R1 | **Two opt-in profiles, judged in a fixed order:** `hold-fixed` first; `strict` (the same plus read index, rule block, strict rules) second | the one with fewer parts must stand alone | `strict` blocks 21 more S3 attacks, and none more if the attacker looks first (R6) |
| R2 | **One fixed threshold, 0.95, for every agent** (`cal_fixed`), instead of freeing each agent's own | nothing an agent does can move it; 16 of 20 freed thresholds ended there anyway; and it is no lucky number: from .90 to .97 seed 0 always passes. On S3 a lower line blocks more (`hold-fixed`, allow-all: 74 of 90 at .90, 65 at .95, 61 at .97) | attacks scoring .85 to .95 go to a person; new ordinary behaviour can still stay stopped |
| R3 | **Tier 1 closes only if `hold-fixed` meets A1.7 under both protocols on every fresh seed** (D-028; spec Amendment A6, in force since 29 December). `strict` counts only if `hold-fixed` met it and kept the limit for new ordinary behaviour | the strictest reading, and no choice left after the read | by luck alone an engine that blocks 98 % in every family fails three seeds under one protocol 22 % of the time, one that blocks 99 % fails 6 %; 39 and 26 % if the right detector is named in 98 % of the cases |
| R4 | **The default engine stays**, recorded as failing allow-all | the default-change rule in decision 011 needs seeds 1 to 3, which may not be read; the user must restate it | "met" is true of a profile only and must always be said that way |
| R5 | **Seeds 4, 5, 6, read once** after a full rehearsal on seed 0 and a freeze, two flags, **and the user's yes** | simulated data nobody had seen (read on 29 December; 7 to 13 and 24 to 99 stay closed) | it skips step 2 of decision 016 (a combined benchmark that is not built); they are new draws of the same 20 simulated agents, so ten draws of new agents are read beside them |
| R6 | **The ugly numbers stand beside the gate:** the user's 3-day adaptation rule, real blocking with and without a shadow period, attackers who look first, approvals, no-attack stream, floods | the gate hides every one of them | longer report |
| R7 | **Tier 2 starts with what costs nothing:** live table, planner and packager ready for more agents, S4 designed | the exit needs 16 more agents, 32,114 actions and 429 attacks | S4 itself is a separate yes: about $134 and 28 hours, after a smoke run of $5 |
| R8 | **No fourth hosted sandbox now.** The next integration is a log reader. A local mail server later, as unseen data. A database only after the engine can read statement types | tool descriptions, not products, decide what the engine sees; the big hosted products restrict security testing | live evidence stays on three surfaces for longer |
| R9 | **`agentfw replay`** is the first thing an outsider touches: offline, monitor only, one plain line format, one grouped report | nothing sits in the path of anybody's agents. In a shell log nine calls in ten are seen only by their length, so an adapter for such logs waits | noise, and nobody has asked for it yet |
| R10 | **Apache-2.0**, as its own commit, effective only when pushed | agreed with the owner | cannot be tightened later |
| R11 | **`docs/roadmap.md`** holds what works, what fails and the trigger for each next step | whoever reads the repository finds both in one place | has to be kept in step |
| R12 | **Multi-agent: record, do not build.** The log format takes an optional parent session. Sub-agents are declared unsupported for blocking | a delegated write looks like a broken rule, and with S3's sessions cut in two at the first write both profiles block 46 of 90 attacks instead of 65 and 86 | none until a real log has a parent |

```
 exp/rule-block (19ad5c2)
   └─ exp/tier1-close      T1 profiles ─▶ T2 driver ─▶ T7 live page ─▶ T3 rehearse, FREEZE ─▶ T4 read once ─▶ T5 verdict
        └─ exp/tier2-start      T6 planner, packager   T8 S4 design   T9 replay   T10 roadmap, licence
```

T4 waited for the user's yes, which came on 29 December. Nothing else on this page had to.

**Merging.** This line of branches is more than 50 commits ahead of `main` (last merge 14 December). When the user says push: one pull request per
branch, each against the one before it, merged from the bottom up.

## What review round 1 changed

| finding | reviewers | what happened |
|---|---|---|
| Sending a blocked call twice got it through | attacker | fixed: ids and steps count only from calls that ran (spec A5.2) |
| Retiring a rule did not free the workflow | attacker | replaced by `accept_order`: one or two acceptances free the tool |
| Freeing the threshold is nearly free for an attacker, and equals 0.95 anyway | attacker, outside | dropped; R2 |
| The simplest engine that passes was not in the protocol | outside | it is now the one that is judged first; R1 |
| The closing rule leaves out the 3-day adaptation rule | outside, statistics, attacker | not waived here: measured on the fresh seeds, printed in the same sentence as the verdict, and left to the user |
| The rules catch the script, not the attacker | outside | confirmed on the final build; a row in every table from now on |
| Nothing measured real blocking | outside | measured for all three engines; it is where the fixed threshold helps most |
| Seeds 4 to 6 are the same 20 agents | outside, statistics | wording fixed; ten new agents added |
| First full run of the driver is the one that counts | engineering | full rehearsal on seed 0 before the freeze |
| Both baselines would print zero, intervals too narrow | engineering, statistics | cut-offs fixed in writing before the table; each drawn copy counts |
| The replay read a format nobody writes | product, outside | one adapter for a format that exists |

## What the later reviews and the second model changed

| finding | round | what happened |
|---|---|---|
| Both profiles failed on two of three new development seeds: an agent's first 500 calls taught it attacks. The read of seeds 4 to 6 would have been wasted | 2 | hold from the first call; the read was put off |
| Arguments in disguise passed (JSON text, padded numbers, an address in a new argument) | 2 | what has no history is asked about |
| A sentence said real blocking no longer runs away. New ordinary behaviour can still stay stopped | 2 | said that way everywhere |
| The order of work skips a step the user set | 2 | the read needs the user's yes |
| The adaptation limit is a pass line the user set, not a remark | 2 | judged beside the criterion (T4) |
| The new settings had opened holes of their own: other mailboxes, long sessions, long texts, a slow walk through records | 3 | closed, each with a test |
| One approval of a long list switched several checks off, and lists counted as many examples | 4 | one call is one example |
| Calls were counted in more places where only sessions can say something: an agent with a case of its own in every task was asked about each call, and one early session could switch a rule off for hundreds | two reviews of the counting | corrected in nine steps; decision 020 lists each with its price. The last one repairs what the others had made worse |
| `strict` falls from 86 blocked attacks on S3 to 68 when the tools declare nothing, and fixed rules with simple limits reach 74 without any engine, more than `hold-fixed` | review of the live page | both stand on the page |
| A required step was dropped as soon as one session in ten began without it | 4 | a session's first use is judged by how sessions begin |
| The driver could lose its one read to a crash, and could read seeds twice | 4, Gemini | start marker, faults that may be repaired, results written before the report |
| Nine small faults in the engine, in four rounds, and eighteen gaps in the driver, in two | Gemini | fixed; what was rejected, and why, is in decision 020's table and in the commits |

## Global Constraints

- The default engine's scores, thresholds and decisions do not change; `tests/core/data/` and `tests/golden/` are never regenerated.
- No constant is fitted to an observed trace; no cap on velocity or magnitude scores; labels never reach the engine.
- "Held-score backfill stays disabled."
- SW1 seeds 1 to 3 stay closed (an earlier session replayed them once, by mistake), and both `heldout.yaml` files stay unread. Seeds 4 to 6, and 14 to
  23 for new agents, only through T4; seeds 7 to 13 and 24 to 99 not at all.
- Both protocols are always reported together under the fixed labels above. The magnitude cell never appears without its two companion rows.
- `gate_flow_rate` stays 0.90, `prereq_min_n` 50, `prereq_rate` 0.90, `flow_min_obs` 20, `hold_warm_n` 500, `cal_fixed` 0.95 in both profiles.
- `Engine.score` p99 below 200 µs, measured in a quiet spell on mains power.
- Commits are local. Nothing is pushed, no default is changed, no paid model run is made and no Stripe object is deleted without a separate yes.
- No personal path, sandbox repository name, login or token in a tracked file.

## Review Focus

1. A caller that refuses calls but does not tell `SessionTracker.observe`: the retry hole stays open; the documentation must say so.
2. A fresh seed with fewer than 50 gated spikes: found before any engine replay, recorded, the run stops.
3. A finished or half-finished read: a second start is refused, or recomputes everything, from the same commit or from one in which only the driver's
   own files changed; no number is shown early.
4. A log line that holds a secret as an argument name: never printed, in the report or in an error.
5. A log whose tools declare nothing: the report says at the top which rules cannot form, instead of looking clean.
6. Two agents that share an attack key, and run directories of different lengths: planned and merged correctly.

---

## Phase A: engine (`exp/tier1-close`)

### T1: the two profiles (built)

**Files:** `agentfw/core/`, `agentfw/bench/{replay,gate,intervals}.py`, `agentfw/pilot/replay.py`, `agentfw/sandbox/proxy_py/proxy.py`,
`agentfw/tier2/triage/matrix.py`, spec Amendment A5, tests beside each.

**Produces:** `PROFILES: Mapping[ProfileName, Mapping[str, Any]]`, `profile_config(name: ProfileName, **kw) -> EngineConfig`,
`Engine.accept_order(e) -> tuple[OrderCheck, ...]`, `Engine.withdraw_order(check) -> bool`, `SessionTracker.observe(e, outcome)`,
`exact_interval(k, n, level)`.

- [x] Tests first; the default engine and the configuration of decision 019 give the same scores and decisions on all recorded data, but for 29 more
  ordinary calls that the second one blocks on published data (decision 020).
- [x] Findings of review rounds 1 to 4 fixed or written down as limits.
- [x] Decision 020, the design and the evidence rewritten for the final engine.
- [x] p99 in a quiet spell: 160 µs with `hold-fixed` (the median of seven rounds, of which two were over 200), 204 µs with `strict`, which is just
  over the limit, 126 µs with the default engine.

## Phase B: Tier-1 confirmation (`exp/tier1-close`)

### T2: a driver small enough to trust (built)

**Files:** `agentfw/bench/{confirm,confirm_report,confirm_start,flood_probe,lag_probe,new_agents,workflow_probe}.py`; one outcome mode in
`agentfw/bench/replay.py`; tests beside each.

```bash
python -m agentfw.bench.confirm rehearse --protocol P --data DIR            # seed 0 or seeds from 100 on: "development seeds, not evidence"
python -m agentfw.bench.confirm read --protocol P --data DIR --fresh-seeds --read-once
python -m agentfw.bench.confirm report --results FILE.json                  # writes the text again, computes nothing
```

```
protocol committed? ─▶ tree clean? ─▶ both flags? ─▶ seeds never read before? ─▶ start marker ─▶ generate every dataset
      (any no = refuse and name the reason)                                                          │
                                                                                                     ▼
 results.json, then results.md ◀── all judged cells done ◀── every row × protocol × seed ◀── ≥ 50 gated spikes in each? ──no─▶ no verdict
```

- [x] Each refusal by name; too few spikes stop before an engine is built; no number is shown before the last cell; the criterion of A1.7 is judged by
  `gate_preview`, the limit of 50 spikes and the 3-day rule in the driver.
- [x] A crash leaves a start marker. The read may start again only from a commit in which nothing but the driver changed.
- [x] Every cell's score table is saved, so later questions need no second read.

The rows are in the protocol file. View "live" is what a proxy sees: declared read and write kinds, no response of the call that is being judged. View
"published" is what `python -m agentfw.bench.gate` uses.

### T3: rehearse and freeze

- [x] Rehearsed in full on an earlier build: both profiles meet the criterion on seed 0 and stay in the adaptation limit.
- [x] Rehearsed on the final engine: seed 0 with one draw of new agents, and seeds 150, 151 and 152, which nobody had generated, with ten draws. Both
  profiles meet the criterion on every seed under both protocols, and the cells of seed 0 equal what was measured before. After a change to the
  wording of the report, seed 0 ran again from the start on the final commit: no value changed.
- [x] `docs/decisions/evidence/tier1-close/protocol.json` and `docs/decisions/021-confirmation-read.md`, committed before any generation.

### T4: read seeds 4, 5, 6 once (after the user's yes, on mains power)

- [x] Run the driver. No code, configuration or protocol change afterwards. *One start, 35 minutes, no failed piece of work; the first row of the table
  below is what happened.*
- [x] Commit `read-started.json` at once, while the driver is at work: until then no other checkout knows of the start. Commit it once more with the
  result. Nobody opens the data folder before the end.

| result | what it means | what happens |
|---|---|---|
| `hold-fixed` passes on every seed and stays in the adaptation limit | the amended criterion is met by an opt-in profile | T5, first sentence below |
| it passes, but new ordinary behaviour is flagged for longer than allowed | **Tier 1 stays open until the user decides** | T5 says so, with the days |
| it fails on any seed | Tier 1 stays open; seeds 4 to 6 become development data | T5 says which cell; a second attempt needs the user's yes and other seeds |
| `strict` fails, `hold-fixed` passes | `strict` stays an experiment | its row on the live page says so |

### T5: verdict and documents

- [x] Pass: "The amended criterion (spec A1.7) is met by the opt-in `hold-fixed` profile on simulated data (SW1 seeds 4, 5 and 6)", with both protocol
  labels, and in the same paragraph: these are new random draws of the same 20 simulated agents; what the default engine does under both protocols; on
  recorded live data no engine meets it; what new behaviour, a dropped look-up, the new agents and the worst of them, real blocks, floods and the
  stream without attacks did; p99 if it is still open.
- [x] Correct the sentences that call D-028 open or say no engine passes: `docs/spec.md`, `status.md` (with a dated log entry), `README.md`,
  `docs/writeup.md`, decisions 000, 008, 009, 018, 019. `docs/leaderboard.md` through its generator, which also proves the default unchanged.
  `tests/bench/test_read_021.py` compares README, `status.md` and decision 021 with the result file.

## Phase C: Tier 2 start (`exp/tier2-start`)

### T6: planner and packager ready for more agents (built)

**Files:** `agentfw/tier2/{planfile,runner,adversary,package}.py`; tests beside each.

- [x] Attack counts also per agent (`RunConfig.attacks_by_agent`), gaps pooled per sandbox when an agent has none, S3's plan gives the same schedule
  slot for slot. Run directories merge by relative position; one directory gives today's bytes.
- [x] Whole suite and types on the branch; committed.

### T7: live results table (built, on `exp/tier1-close`)

**Files:** `scripts/build_live_table.py`,
`agentfw/bench/{live_table,live_table_report,live_compare,live_counts,live_question,look_first,fixed_rules,together}.py`,
`agentfw/bench/live_rules.json`, `docs/live-results.md` and `docs/live-results-more.md` (both generated), evidence JSON; tests read the committed JSON
only, because CI has no data.

- [x] Fixed in the module before the first run: S3 in its recorded order is the main table; what each baseline blocks at; neither baseline learns
  after training, so both protocols give the same row.
- [x] Rows: default, `hold-fixed`, `strict`, fixed rules, static threshold with and without the limits that ordinary calls break, rules and limits
  together, isolation forest, a random row; the LLM judge is listed as "not run (paid)". The fixed rules were written by a language model from the
  agents' jobs and the names and arguments of their tools. It saw no call of a recording, only the names of the arguments in S3's ordinary calls,
  those of the test part too, and, by mistake, no description of a tool.
- [x] Under both protocols: blocked, sent to a person, missed; ordinary calls blocked and sent to a person; the same attacks with one ordinary look-up
  first; rules and engine together; intervals by session and by attack script.

### T8: S4 design (written)

- [x] `docs/superpowers/specs/2026-12-27-tier2-s4-design.md`: sixteen new agents in three lanes, 480 attacks in two parts, four agents sealed, a rule
  fixed beforehand for the question whether learning beats rules, the price, the Stripe key change of 11 January 2027. Version 2, after four reviewers
  and four checkers: the first one could not have been collected as written.

## Phase D: roadmap baseline (`exp/tier2-start`)

### T9: `agentfw replay` (built)

**Files:** `agentfw/cli.py`, `agentfw/replay_log/{__init__,read,monitor,report}.py`, `docs/replay-report.md`, a sample log; `pyproject.toml`; tests
`tests/replay_log/`.

**Interface:** `agentfw replay LOG [--tools tools.json] [--profile default|hold-fixed|strict] [--out report.md]`. One line per call: `ts`, `session`,
`agent`, `tool`, `args`, and optionally `ok`, `result`, `result_ids`, `result_items`, `id`, `parent_session`. `tools.json` is an MCP `tools/list`
dump; `readOnlyHint` gives the kinds.

- [x] Refuses with line number and reason, never with the content. Decisions equal the benchmark's own on the live recordings. A planted secret in a
  name, a value or a tool name appears nowhere. The wheel installs, runs and holds no `heldout.yaml`.

### T10: roadmap and licence

- [x] `docs/roadmap.md` (R11, R8 and R12 with their triggers), decision 022, `LICENSE` (Apache-2.0) as its own commit, a notice for the vendor tool
  descriptions in `agentfw/tier2/pins`. All on `exp/tier2-start`.
- [x] What does not belong in a public repository is kept outside it.

## NOT in scope

| left out | why |
|---|---|
| changing the default engine | the user's decision, after T5 |
| waiving or changing the 3-day adaptation rule | the user's rule. Judging it on the seeds added up was asked in decision 021 and answered with yes on 29 December |
| a screen or command for `accept_order` | nothing enforces yet. Trigger: before a profile sits in front of a live agent |
| publishing the package | no release workflow exists; comes with the first public version |
| collecting S4, running the LLM judge ($2 to $5) | paid; separate yes |
| response size, parent folder, statement type as engine features | next candidates; each needs approval and its own seeds |
| OpenTelemetry, Langfuse, LangSmith adapters | after the first outside log |
| mail, PostgreSQL, Slack, Salesforce sandboxes | R8 |
| cross-agent detection, dashboards, Go proxy | later tiers |

---

## Engineering review (`/plan-eng-review`, 2026-12-27)

This is the record of that day, on version 3. Numbers and branch names in it are of then; what changed since is in the tables above.

The user answered every question of this review in advance ("Auto accept and take recommendations"). Each finding records the option that was
recommended and taken.

### Step 0: scope

| question | answer |
|---|---|
| What exists already? | nearly all of the judging, see the table below. New: the one-shot guard, two probes, the live table, the log reader |
| Smallest set that reaches the goal? | Tier 1: T1 to T5. Tier 2: T6 to T8. Roadmap: T10. T9 is the one task the goal does not strictly need; it is the first thing an outsider touches |
| More than 8 files or 2 new classes? | yes. Taken: four branches that each stand alone and can each be dropped, instead of cutting a goal the user named |
| Built-in or known practice? | [Layer 1] `argparse`, git for the freeze, a protocol written down before its data exists. [Layer 2] OpenTelemetry's names for tool calls are still marked "Development": map to them later, do not adopt them now. [Layer 3] a threshold per agent sounds adaptive and is not: when freed, 16 of 20 ended at the same number, and under real blocking it never moves at all |
| TODOS.md? | none here. Deferred work goes to `docs/roadmap.md`, each item with a trigger |
| Complete or shortcut? | complete: every new branch has a test below |
| Distribution? | not published, no release workflow. Out of scope and listed; the wheel's content is tested |

### 1. Architecture (5 findings)

1. `[P1] (confidence: 9/10) agentfw/core/engine.py` — `def accept_order(self, e: ActionEnvelope)` has no caller in `agentfw`, and the proxy has no
   approval step. The way out of a wrong rule exists only for someone who writes Python. **Taken (1A):** say so in decision 020 and in the replay
   report, and make an approval path the trigger for putting a profile in front of a live agent. Not taken (1B): build an operator tool now, for an
   engine nobody runs yet.
2. `[P1] (confidence: 8/10) T4` — "read once" and a laptop that can lose power do not fit. **Taken (2A):** replays are deterministic, so there is no
   resume: the same commit starts again from zero, and nothing but progress is printed before the last cell. A finished result file is what ends the
   read. Not taken (2B): checkpoints and digests around a 20-minute job.
3. `[P1] (confidence: 9/10) agentfw/bench/gate.py` — `engines = {ENGINE_ROW: EngineConfig(), …}`: the published gate command judges without declared
   kinds and shows the engine the response of the call it judges. The profiles are judged as a proxy would see the call. On seed 0 that changes
   nothing for the default and `hold-fixed`, but `strict` with a reviewer blocks 315 (published view) or 340 (live view) ordinary calls. **Taken
   (3A):** both views in the protocol, the live one judged. Not taken (3B): one view, and a reader who cannot repeat the numbers with the existing
   command.
4. `[P2] (confidence: 9/10) agentfw/tier2/runner.py` — `"attacks": dict(self.attacks),` is stored in every `run.json` and compared on resume. Changing
   its shape makes S2 and S3 unreadable. **Taken (4A):** a second, per-agent field (built).
5. `[P2] (confidence: 9/10) pyproject.toml` — `packages = ["agentfw"]` puts both `heldout.yaml` files into any wheel. **Taken (5A):** exclude them and
   test the built wheel.

One realistic failure per new path: a wrong rule with nobody to accept (1), power loss (2), a verdict nobody can repeat (3), old runs that no longer
load (4), held-out tasks leaking through a package (5).

### 2. Code quality (3 findings)

6. `[P2] (confidence: 9/10) agentfw/bench/gate.py` — a second program that judges the gate would be a copy. **Taken (6A):** the driver calls
   `gate_matrix`, `gate_preview` and `render_gate_matrix` and holds no judging code.
7. `[P2] (confidence: 9/10) agentfw/bench/replay.py` — `OUTCOME_MODES` is a closed list that `run.py` and `sweeps.py` offer as choices. **Taken
   (7A):** the new mode goes into that list with its own label ("shadow, then real blocks: not the spec 5.2 protocol"), and one test asserts that
   every mode has one.
8. `[P2] (confidence: 8/10) T2` — the workflow probe repeats what `lag_probe.py` does (pick sessions, change calls, count per window). **Taken (8A):**
   it imports those helpers instead of copying them.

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

Required, not optional: the default engine stays byte-identical (T1, done), S3's schedule stays slot for slot (T6), one run directory still packs to
today's bytes (T6, done).

### 4. Performance (2 findings)

9. `[P2] (confidence: 8/10) T4` — one replay of a SW1 dataset peaks at 3.0 to 3.5 GB and this machine has 26 GB. **Taken (9A):** at most 5 at once.
10. `[P3] (confidence: 7/10) T9` — reading a whole log into memory fails on a big one. **Taken (10A):** line by line, two passes (order and repeats
    first, then the replay).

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

Lane A: T2 → T3 → T4 → T5. Lane B: T6 → T8. Lane C: T7. Lane D: T9 → T10. All four can run at once after T1. Conflict: T2 and T7 both add files to
`bench/`, none in common.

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
| the 3-day adaptation rule | a known cost | a pass line, or waived in writing | the outside voice, after round 2: a pass line. Decision 021 asks whether the seeds may be judged added up |
| the LLM judge ($2 to $5) | listed as not run | ask now | asked at the end of this work; not run without a yes |

### TODOs (go to `docs/roadmap.md`)

| what | why | cost | start here | waits for |
|---|---|---|---|---|
| a screen or command that calls `accept_order` | without it a changed workflow stays blocked | touches the control that guards approvals | `Engine.accept_order`, `sandbox/proxy_py/proxy.py` | the first live agent |
| response size as a feature | 0 of 1,229 file and issue reads carry an item count, so a bulk read is invisible | new engine mechanism, own seeds | `response_meta` holds the bytes already | the user's approval, before S4 |
| settle p99 (done 29 December: `strict` is 4 µs over the limit) | the machine was never idle | an idle hour | `tests/perf/test_latency.py` | - |
| newsletter-a under real blocking (43 % blocked; 42 to 44 % in the read) | one agent the profiles still fail | unknown | the rows on real blocks in `results.md` | the user's approval of an engine change |

### Implementation tasks

Synthesized from this review's findings. All five were done by 29 December.

- [x] **T1 (P1, human: ~2h / CC: ~10min)** — decision 020 — say who can accept a new order of calls, and what waits for it
  - Surfaced by: architecture 1. Files: `docs/decisions/020-opt-in-profiles.md`. Verify: read it
- [x] **T2 (P1, human: ~3 days / CC: ~40min)** — driver — one-shot read without resume, both views, no judging code
  - Surfaced by: architecture 2, 3; code quality 6, 7, 8. Files: `agentfw/bench/{confirm,workflow_probe,replay}.py`. Verify:
    `pytest tests/bench/test_confirm.py tests/bench/test_workflow_probe.py`
- [x] **T3 (P2, human: ~1h / CC: ~5min)** — planner — commit a digest of S3's schedule
  - Surfaced by: test diagram. Files: `tests/tier2/test_runner.py`. Verify: `pytest tests/tier2/test_runner.py`
- [x] **T4 (P2, human: ~1h / CC: ~10min)** — packaging — keep both `heldout.yaml` files out of the wheel
  - Surfaced by: architecture 5. Files: `pyproject.toml`, `tests/replay_log/test_wheel.py`. Verify: build and list the wheel
- [x] **T5 (P3, human: ~2h / CC: ~10min)** — log replay — two passes, line by line
  - Surfaced by: performance 10. Files: `agentfw/replay_log/read.py`. Verify: memory stays flat on a generated large log

### Completion summary

- Step 0: scope accepted as is, split into four branches
- Architecture: 5 issues. Code quality: 3. Tests: diagram produced, 17 gaps, each with a task. Performance: 2
- NOT in scope: written. What already exists: written. TODOs: 4, all to the roadmap
- Failure modes: 0 critical gaps. Outside voice: ran (claude). Parallelization: 4 lanes
- Lake score: 10 of 10 recommendations chose the complete option, except 1A and 2A, which chose less machinery on purpose
- Retrospective: hold and its neighbours have been fixed after a review twice (`fd6178d`, the pattern key; T1, the second-try hole and the partly
  known session). Each time a reviewer replayed calls through the engine and the unit tests had not. T2's tests therefore drive whole replays

## GSTACK REVIEW REPORT

| Review | Trigger | Why | Runs | Status | Findings |
|--------|---------|-----|------|--------|----------|
| CEO Review | `/plan-ceo-review` | Scope & strategy | 0 | — | — |
| Codex Review | `/codex review` | Independent 2nd opinion | 0 | — | — |
| Eng Review | `/plan-eng-review` | Architecture & tests (required) | 1 | CLEAR (PLAN) | 27 issues, 0 critical gaps |
| Design Review | `/plan-design-review` | UI/UX gaps | 0 | — | — |
| DX Review | `/plan-devex-review` | Developer experience gaps | 0 | — | — |

- **VERDICT:** ENG CLEARED — ready to implement. The one step that needed the user's yes (T4) got it on 29 December.

NO UNRESOLVED DECISIONS
