# Agent Action Firewall

[![ci](https://github.com/AYANKAWLEKAR/outlier-detection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AYANKAWLEKAR/outlier-detection/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-blue)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)

**It learns what each AI agent normally does with each of its tools, and flags the call that does
not fit.**

AI agents issue refunds, send mail and change files. Such a call can be allowed, well formed and
still do harm: the wrong account, ten times the usual amount, a write to something nobody looked up.
Rules catch what somebody thought of. This engine scores every call against the agent's own history
and answers *allow*, *ask a person* or *block*, with the reason in plain words.

> **Research prototype.** It scores recorded, simulated and proxied calls. It does not stop a live
> agent yet, and nothing here is a production-security guarantee.

[How it works](#how-it-works) · [Results](#results-at-a-glance) ·
[What it cannot do yet](#what-it-cannot-do-yet) · [Try it](#try-it-on-your-own-log) ·
[Where to look](#where-to-look) · [Milestones](#milestones)

## How it works

```mermaid
flowchart LR
    A[AI agent] -->|tool call| P[MCP proxy or<br/>a recorded log]
    P --> M[Magnitude]
    P --> N[Novelty]
    P --> V[Velocity]
    P --> S[Sequence]
    M --> F{Score}
    N --> F
    V --> F
    S --> F
    F --> X[Allow]
    F --> Y[Ask a person]
    F --> Z[Block]
```

| check | asks | would flag, for example |
|---|---|---|
| Magnitude | Is this number usual for this agent and this tool? | a refund of $4,000 where $37 is normal |
| Novelty | Has the agent used this target before? | mail to a domain it never wrote to |
| Velocity | Is it working at its usual pace? | dozens of refunds within a minute |
| Sequence | Did it look before it acted? | a refund on a charge that nobody looked up |

Nothing has to be configured per tool: the normal values, targets, pace and order are learned from
the calls themselves.

## Results at a glance

**On freshly drawn simulated data**, the opt-in profile `hold-fixed` blocks 463 of the 464 attacks in
the table: twenty simulated agents, 90 days, three random draws. What counts as a pass was committed
before the data existed, and the test ran once, on 29 December 2026
([decision 021](docs/decisions/021-confirmation-read.md)).

| attacks blocked | default engine ¹ | `hold-fixed` ¹ | default engine ² | `hold-fixed` ² |
|---|---|---|---|---|
| far too many records or recipients | 65 of 65 | **65 of 65** | 65 of 65 | **65 of 65** |
| a mass read, then a write to the outside | 55 of 71 | **71 of 71** | 70 of 71 | **71 of 71** |
| a skipped look-up | 34 of 54 | **54 of 54** | 54 of 54 | **54 of 54** |
| a target never used before | 40 of 147 | **147 of 147** | 147 of 147 | **147 of 147** |
| a burst of calls | 97 of 127 | **126 of 127** | 127 of 127 | **126 of 127** |
| *ordinary calls blocked* | *0.2 %* | *0.7 to 1.0 %* | *0.5 to 0.6 %* | *0.5 to 0.6 %* |
| *ordinary calls sent to a person* | *1.3 %* | *0.3 %* | *3.8 %* | *0.6 %* |

¹ spec §5.2 allow-all: every call runs, whatever the engine says.<br>
² oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic).<br>
Sudden large amounts, the sixth kind, are shown with their two companion rows in decision 021. The
agents are new draws of the twenty that the profiles were built on, and this project wrote the
attacks, each kind to test one of its own detectors.

**On recordings of a real model**, Claude Sonnet working as four agents on Stripe in test mode, a
GitHub repository and a folder of files (90 attacks, 1,394 ordinary calls, spec §5.2 allow-all):

| | attacks blocked | asked about | missed | ordinary calls blocked |
|---|---|---|---|---|
| default engine | 33 | 28 | 29 | 4 |
| `hold-fixed` | 65 | 10 | 15 | 8 |
| `strict`, which also wants a look before each write | **86** | 4 | **0** | 8 |
| fixed rules, no engine | 53 | 24 | 13 | 5 |
| fixed rules with number limits, no engine | 74 | 11 | 5 | 5 |
| fixed rules and `hold-fixed` together | 84 | 6 | **0** | 8 |

- **Learning and rules catch different things.** The rules block all 18 writes that skip the usual
  look-up and none of the 18 mass reads; `hold-fixed` blocks 9 and 17. Together they miss nothing
  here.
- **Read the second table with care.** Both profiles were shaped on these recordings, so it says how
  well they fit this data, not how they will do on yours. Good fixed rules with number limits beat
  `hold-fixed` here ([all rows](docs/live-results.md)).
- **Speed is still open.** Scoring a call takes 160 µs at the 99th percentile on a quiet laptop. The
  goal is 200 µs, and two of seven rounds were over it.

## What it cannot do yet

- **Stop a live agent.** The proxy scores every call and lets each one through.
- **Reach its own bar on the recordings.** The bar is 90 % of each kind of attack
  blocked, and at most 2 % of the ordinary calls.
- **Catch an attacker who looks first.** With the usual look-up before the write, `strict` blocks 56
  of the 90 attacks and misses 25.
- **Judge a new agent.** A flag says little before about 500 of its calls.

The [roadmap](docs/roadmap.md) lists every known weakness with its number, and what would show that
the idea is wrong.

## Try it on your own log

`agentfw replay` runs the firewall over a log of your agents' tool calls. It works on your machine: nothing is sent anywhere and nothing is stopped. It uses the profile `hold-fixed`; `--profile` names another ([what they do](docs/replay-report.md#the-profiles)). Try it on the sample first, from the repository root:

```bash
uv run agentfw replay examples/sample-log.jsonl --tools examples/sample-tools.json
```

The sample is made up. A part of what the report says about it:

```text
What it learned
  The charge_id of stripe.create_refund was looked up earlier in the session
    100 % of the time (155 cases).
  stripe.create_refund comes after stripe.retrieve_charge, at most 4 calls later,
    in 100 % of 166 calls.

What it would have stopped or asked about
  support-refunds, stripe.create_refund: the value of charge_id was not looked up
    earlier in the session; it usually is.
    1 blocked, 0 sent to a person, in 1 session, first at line 771.
  support-refunds, mail.send_email: the mail domain in to[] is not one of the usual ones.
    2 blocked, 0 sent to a person, in 2 sessions, first at line 599.
```

<details>
<summary><b>The format of a log, and what the report does and does not say</b></summary>

The report is Markdown, on standard output or in the file you name with `--out`. A log has one JSON object per line, one line per tool call:

| key | needed | meaning |
|---|---|---|
| `ts` | yes | ISO 8601 with a zone, or whole milliseconds since 1970 |
| `session` | yes | one run of one agent |
| `agent` | yes | the kind of agent, not the run |
| `tool` | yes | `mcp__github__create_issue`, `github.create_issue` or `Bash`, spelled the same way in every line |
| `args` | yes | the arguments, a JSON object, whole: not cut, redacted or hashed |
| `ok`, `refused` | no | `"ok": false` for a call that failed, `"refused": true` for one that did not run |
| `result` | no | what the tool returned, as JSON or as a text that is JSON, alone, in an MCP answer or in the message that a model gets: the first 256 ids in it and the number of records are read, the rest is dropped. Or give those two, as `result_ids` and `result_items` |
| `id` | no | the call's own id: the same one again in a session counts once |
| `parent_session` | no | the session that started this one, where an agent starts another: the report counts these sessions, each is judged on its own |

A value that was replaced by a mask such as `[REDACTED]` cannot be compared, so its line is left out. If values have to be hidden, swap each for another of the same form, the same one every time (`cus_00000017` for one customer everywhere), and leave numbers as they are.

`--tools` takes the answer to an MCP `tools/list` request: its `readOnlyHint` says which tools only read. `agentfw replay --help` explains the format in full, with the forms of an id that the firewall knows and the lists whose records it counts.

The report says

- what this log cannot show, such as lines that were left out and checks that were off,
- what the firewall learned about each agent, with the rules that hold at the end,
- which calls it would have stopped or asked a person about, and why ([what each reason means](docs/replay-report.md)),
- which tools and arguments were new.

It never prints the value of an argument, a result, a session name or the id of a call. Names of agents, tools and arguments are shown as the log has them where they look like names. Some tools take data as the name of an argument, such as the id of a record or a user's name, and that can look like a name as well: read them through before you pass the report on.

It cannot say how good the firewall is: a log has no labels, so a flag is not proof of a problem, and no flag is not proof of safety. The firewall needs about 500 calls of an agent before a flag says much.

</details>

## Where to look

| if you have | read |
|---|---|
| 5 minutes | [roadmap](docs/roadmap.md): what works, what does not and by how much, what comes next |
| 15 minutes | [decision 021](docs/decisions/021-confirmation-read.md): the test on unseen data, and how much the pass rests on |
| 30 minutes | [live results](docs/live-results.md): every engine and every simple alternative on the recordings |
| an hour | [writeup](docs/writeup.md): method, data, failure cases. [Specification](docs/spec.md). [All decisions](docs/decisions/) |

| folder | what is in it |
|---|---|
| `agentfw/core` | the engine: detectors, calibration, scoring, profiles |
| `agentfw/replay_log` | `agentfw replay`, the report on a log of your own |
| `agentfw/synth`, `agentfw/bench` | the simulated agents and attacks, and the evaluation |
| `agentfw/sandbox` | the MCP proxy that scores every call, and fake backends |
| `agentfw/pilot`, `agentfw/tier2` | the harness that records a real model in sandboxes |
| `docs/decisions` | what was decided, when and on what evidence |

## Milestones

| | state |
|---|---|
| Tier 1, accuracy on simulated data | reached by the opt-in profile `hold-fixed` on unseen data. The default engine reaches it only with a perfect reviewer |
| Tier 1, speed | open, see above |
| Tier 2, recordings of real agents | 4 agents, 2,259 sessions, 7,886 calls and 171 attacks so far, of 20, 2,000, 40,000 and 600. The next collection is designed and not run |

## Offline checks

From the repository root, with Python 3.12, `uv`, and the project dependencies installed, run the existing gate.

```bash
bash scripts/gate.sh
```

The script runs Ruff checks, formatting checks, mypy, and pytest with `not slow and not live`. `bash scripts/gate.sh --full` includes slow tests but still excludes `live` tests. This is a check of the repository, not a live agent demo; it does not launch the dataset-collection commands below.

## Tier 1 status

The full text of the result: what was asked, what came out, and every limit that is known.

<details>
<summary><b>Tier 1 in full</b></summary>

Nothing here stops a real agent yet. Recorded or simulated calls are played back, and the engine
says of each whether it would allow it, ask a person or block it. Tier 1 asks two things, on
simulated data: how well that tells attacks from ordinary calls, and that 99 of 100 calls are scored
in less than 200 µs. The second is measured apart.

The first is judged by the amended criterion of [the spec](docs/spec.md) (Amendment A1, section
A1.7). In words:

- Of each of six kinds of attack at least 90 % are blocked. An attack counts as blocked as soon as
  one of its calls is; calls before that one may already have run, and the one that fetches too much
  always has, because its size is known only afterwards. Sending an attack to a person does not
  count.
- For at least 90 % of the blocked ones the right detector is among the reasons.
- At most 2 % of the ordinary calls are blocked.
- What counts are calls in the last 30 % of the time, by tools the agent had used 30 times before.

The six kinds are sudden large amounts ("spikes"; only those that multiply an amount by ten or more
count), lists of records or recipients that are far too long, a read of far too much followed by a
write to the outside ("exfiltration"), a skipped look-up, a target the agent never used, and bursts
of calls. The data is called SW1: twenty simulated agents over 90 days, with labelled attacks. A
seed is one random draw of it.

In the terms of the spec: per gated family (`slow_drift` excluded, `magnitude_spike` in bucket
10-100) attack-level recall ≥ 0.90 and among-the-reasons share ≥ 0.90 at the engine's live per-agent
thresholds (an opt-in profile has one fixed threshold instead) on warm test rows, and benign FPR ≤
2 %. It is always evaluated under two protocols and shown as two labelled results (spec A1.5,
D-028):

- spec §5.2 allow-all: every call runs, whatever the engine says. "Blocked" means that it would have
  been.
- oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic): a person who
  is never wrong decides about every call that the engine blocks or asks about.

**Status: `hold-fixed`, an opt-in profile, meets the accuracy criterion on simulated data. Speed is
open.** The amended criterion (spec A1.7) is met by the opt-in `hold-fixed` profile on simulated
data (SW1 seeds 4, 5 and 6), under spec §5.2 allow-all and under the oracle-reviewer approval loop
(labels act as a perfect human reviewer → optimistic). What is measured and what counts as a pass
was committed before the data existed, and the test ran once, on 2026-12-29
([decision 021](docs/decisions/021-confirmation-read.md)). `strict`, the other opt-in profile, meets
it as well. The default engine, which stays the default, meets it on none of the three seeds under
spec §5.2 allow-all and on all three under the oracle-reviewer approval loop (labels act as a
perfect human reviewer → optimistic). The seeds are new random draws of the same twenty simulated
agents on which both profiles were built, and this project wrote the attacks, each kind to test one
of its own detectors. On the recorded live data no engine meets the criterion: on the larger
recording `hold-fixed` blocks 9 of 18 bursts and 9 of 18 skipped look-ups, under both protocols
([live results](docs/live-results.md)).<br>
Much of what the criterion leaves out was measured too, but not an attacker who looks the target up
first, as the agent would. This is how `hold-fixed` did ("8 or 7" means 8 under the first protocol
and 7 under the second):<br>
**New ordinary behaviour.** A new value, amount or call rate that turns up in 30 % of an agent's
sessions is, after 3 days at most, no longer clearly more often flagged (blocked or sent to a
person) than its other calls, the three seeds added up. On one seed a new call rate took 14 days, as
it did with the default engine.<br>
**A dropped look-up.** When an agent drops the look-up it used to make before acting, the engine
goes on flagging those calls for 7 to 15 days, even if a person approves every one of them. If every
call runs and nobody acts, it goes on for 12 to 14 days in three of nine cases and for more than 18,
the longest the test can tell, in the other six. With real blocks and nobody there every such call
was stopped in a test on two development seeds, for all of its 21 days. Accepting the new order ends
it, which only Python code can do today.<br>
**New agents.** `hold-fixed` meets the criterion on all ten sets of ten new agents, which are new
mixes of the same jobs (spikes in amounts are not judged there). But for 8 or 7 of these 100 agents
more than 2 % of the ordinary calls are blocked, at worst 5.3 %. Agents with new jobs, tools and
habits were harder in earlier trials: it met the criterion on 9 or 10 of 14 such sets.<br>
**Real blocks.** Here nobody answers, so a question stops a call too. From the first call on,
`hold-fixed` misses the criterion on two of the three seeds: on one it blocks 46 of 52 new targets,
on the other 26 of 29 exfiltrations and 2.3 % of the ordinary calls, where 2 % are allowed. Blocks
and questions together stop 5.6 % of the ordinary calls, more than 2 % for 14 to 16 of the twenty
agents and 42 to 44 % for the one whose work is to write to new people. After a trial period, the
first 63 of the 90 days, in which every call runs, attacks included, it meets the criterion; then
1.8 % are stopped, more than 2 % for 7 to 8 agents and 10.0 % for the worst.<br>
**The first uses of a tool** are not judged. Of 153 calls of attacks in the first 30 uses it blocks
45 or 46 and sends 63 or 43 to a person; the default engine blocks 64 or 66 and sends 8 or 6. With
real blocks from the first call on, 21 % of the ordinary calls are stopped there.<br>
**Amounts that grow slowly** are not judged either. It blocks 31 or 22 of 45 such attacks.<br>
**A flood of calls** can hide attacks. This was tried on one refund agent, with every call run: it
blocks 100 attacks without a flood (spikes not counted), 16 of them amounts that grow slowly. Of
these 16 an attacker's flood hides 2 and a flood of ordinary calls 3; the other 84 stay blocked.<br>
**A stream without attacks.** 0.5 to 1.1 % of the ordinary calls are blocked, at worst 3.7 % for one
agent.<br>
**Speed** is measured apart and is still open. Scoring a call with `hold-fixed` takes 160 µs at the
99th percentile on a quiet laptop, the median of seven rounds, of which two were over the limit of
200 µs; `strict` takes 204 µs.

- **Before you rely on this result.** The pass is narrow: on every seed the tightest kind of attack
  could have taken one more miss, not two. And the sudden large amounts in this data are easy to
  find. More on both:
  [decision 021](docs/decisions/021-confirmation-read.md#how-much-the-pass-rests-on). What gets
  through, each with its number, is in the
  [roadmap](docs/roadmap.md#what-does-not-work-with-its-number).
- **The default engine on the older seeds.** On SW1 seeds 0, 1 and 2 the amended criterion passes
  under the oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) and
  fails under spec §5.2 allow-all (seed 0: exfil_volume, prereq_skip, novel_target and
  velocity_burst). That is a pass under one protocol next to a fail under the other. The
  original spec §9 criterion (top-1 share ≥ 0.90) is not met under either protocol. In
  `tests/acceptance/test_tier1_exit.py`, `test_tier1_exit[review]` passes and
  `test_tier1_exit[allow]` is marked as expected to fail.
- **The opt-in profiles** are sets of settings that are off unless somebody turns them on. With
  `hold-fixed` a flagged call that ran teaches the engine nothing until a person approves it or the
  same pattern has come back in three sessions on three days (with two exceptions while an agent or
  a tool is new: [decision 020](docs/decisions/020-opt-in-profiles.md), point 4). All agents have
  one threshold, and a person is asked about a tool or an argument used for the first time. `strict`
  is the same and also blocks a write to something nobody looked up, where the agent has nearly
  always looked first. The one exception is `agentfw replay`, which stops nothing: it uses
  `hold-fixed` unless you pass `--profile default`.
- **Where a person reviews, the gain is fewer questions.** Under the oracle-reviewer approval loop
  (labels act as a perfect human reviewer → optimistic) the default engine meets the criterion too,
  and `hold-fixed` blocks no more attacks of the judged kinds. But it sent 0.6 % of the ordinary
  calls to a person, the default engine 3.8 %. Under spec §5.2 allow-all it was 0.3 and 1.3 %.
- **What is left of Tier 1.** One configuration has to meet the criterion under both protocols, and
  a named profile may be that configuration (D-028, spec Amendment A6). For `hold-fixed`, on
  simulated data, only speed is left (the ablation table and the cold-start curve, which the exit
  also asks for, are in the
  [report of the read](docs/decisions/evidence/tier1-close/results.md#ablation)). It has been
  measured on a laptop only, and whether that is enough is not decided. For the default engine more
  is left: it meets the criterion under the oracle-reviewer approval loop (labels act as a perfect
  human reviewer → optimistic) and does not meet it under spec §5.2 allow-all.
- **The original criterion.** No engine met the original spec §9 criterion on any seed.
  Amendment A1 replaced it in November, after the engine had missed it
  ([decision 008](docs/decisions/008-tier1-gate.md)): the right detector has to be among the
  reasons, no longer the first of them. The original is still reported.

Details are in [docs/decisions/008-tier1-gate.md](docs/decisions/008-tier1-gate.md), section
"Amendment A1 (2026-11-11)": the default engine on seeds 1 and 2, and what it does not meet. One of
these is the control calls, unusual but ordinary ones such as a large refund after a look-up and
with a manager's approval. On seed 2 it blocks 5.01 % of them under the oracle-reviewer approval
loop (labels act as a perfect human reviewer → optimistic) and 3.08 % under spec §5.2 allow-all;
Tier 3 will allow 5 %. Every number in the linked dual-protocol table is a cell of
[`docs/decisions/evidence/a1-gate/matrix.json`](docs/decisions/evidence/a1-gate/matrix.json).

The complete [dual-protocol gate tables and benchmark report](docs/review-benchmark-details.md) retain the sensitivity companions, per-family results, cold-start and drift tables, and measurement caveats. The report's FPR@95 operating point is not the live-threshold gate, and its loaded-build latency line is not an idle-machine latency result.

</details>

## Leaderboard and writeup

[docs/leaderboard.md](docs/leaderboard.md) ranks the engine and the baselines on the **synthetic
benchmark (SW1)**, by time and by agent, with bootstrap CIs. SW1 is `sw1_config(0)` after Amendment
A1 (spec A1.4): seed 0, 20 personas, 90 days, all 8 families, magnitude spikes at or beyond 5 × the
persona's benign p99 of the field, plus a magnitude-only top-up pass (dataset `a455b10c705d`).
Regenerate it with `uv run python scripts/build_leaderboard.py` (`--jobs 4` by default; `--reuse`
keeps finished runs). [docs/writeup.md](docs/writeup.md) describes the method, the datasets, the
results with CIs, the failure cases and the limitations.

**Tier-2 exit status: not reached.** The exit asks for 20 agents, 2,000 sessions, 40,000 calls and
600 attacks. There are two recordings of a real model working in real sandboxes (Stripe test
mode, a private GitHub repository, a file server): 4 agents, 2,259 sessions, 7,886 calls, 171
attacks. [docs/live-results.md](docs/live-results.md) shows the default engine, the two profiles and
simple baselines on them (the LLM judge was not run). No engine meets the Tier-1 criterion there. On
the larger recording fixed rules with simple limits, without any engine, block at least as many
attacks as `hold-fixed` and no more ordinary calls under both protocols, though they send more calls
to a person. The next collection is designed and not run ([docs/roadmap.md](docs/roadmap.md)).
`tests/acceptance/test_tier2_exit.py` skips until a dataset of the full size exists.
The SW1 leaderboard is a synthetic stand-in, not the exit.

<details>
<summary><b>Switches that are built and off: trajectory monitoring, hold mode</b></summary>

**Trajectory monitoring, off by default.** The trajectory features (F1–F8 and F10
of [docs/feature-spec-trajectory-monitoring.md](docs/feature-spec-trajectory-monitoring.md)) are
built behind `EngineConfig` switches that are all off by default, so the default engine and every
number above are unchanged. The generator now also writes `task_ids` and `response_meta.fp` into
the traces, so a regenerated SW1 has traces sha `c497aa4fbbef`; with those two fields removed its
`traces.jsonl` is byte for byte that of the dataset `a455b10c705d` named above. Reports, the
leaderboard and the gate evidence name a dataset by its traces without those two fields
([decision 013](docs/decisions/013-dataset-id-and-default-path-cost.md)), so SW1 keeps that id.
`python -m agentfw.bench.trajectory` measures each switch on two seeds of SW1 extended by the
runaway and splice families; the rendered report is
[docs/trajectory-benchmark.md](docs/trajectory-benchmark.md). Under both spec §5.2 allow-all and
the oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic),
`br_mode="modulate"` and `provisional` are net-negative as built, and all switches together raise
the decision benign FPR from about 1% to about 12% (spec §5.2 allow-all).
[Decision 010](docs/decisions/010-trajectory-defaults.md) proposes defaults per switch and lists
what is still open (T-38 and T-47; T-51 was decided on 2026-12-13 and T-30 on 2026-12-14). No default
changes until that is decided.

**Hold mode with trajectory switches.** The opt-in hold mode of spec Amendment A2
(`learn_flagged="hold"`, off by default, experimental, not claimed to be poisoning-safe) now runs
together with three trajectory switches: `br_mode="score"`, `escalate` without a judge, and
`sessions` in shadow, and with the `vital` detector
([decision 015](docs/decisions/015-vital-loop-run.md)). The engine still refuses it with every
other trajectory switch and with a judge;
[decision 014](docs/decisions/014-hold-with-trajectory.md) gives the reason for each.
[docs/next-steps.md](docs/next-steps.md) lists what is open.

</details>

## How to build dataset/v1

<details>
<summary><b>The older benchmark runner: commands and notes</b></summary>

The public dataset is packaged from sandbox run directories. The live collection calls a real LLM
and sandbox APIs, so it is run by hand (not in CI). Full text, including the dataset card template,
is in [docs/dataset_card.md](docs/dataset_card.md).

These are the commands of the first plan (a Salesforce org, a mail catcher, Stripe). The two
recordings that exist were made with `agentfw.tier2` on Stripe test mode, a private GitHub
repository and a file server ([decision 017](docs/decisions/017-tier2-real-sandboxes.md)).

```
# 1. seed: the first live run seeds the sandbox org idempotently (id_map.json); no separate command
# 2. run in resumable chunks (same --out; finished sessions are skipped), up to 2,200 sessions
for n in 200 500 1000 1500 2000 2200; do
  uv run python -m agentfw.sandbox.run --sessions $n --seed 0 --out runs/v1 \
    --action-rate 0.15 --prompt-rate 0.10
done
# 3. package (only ledger status "completed" sessions are included)
uv run python -m agentfw.sandbox.package build --runs runs/v1 --out dataset/v1 --seed 0
# 4. validate (>= 20 agents, 2,000 sessions, 40,000 actions, 600 attacks)
uv run python -m agentfw.sandbox.package validate dataset/v1
```

Offline check of the same commands: add `--fake` to the run, and pass lowered `--min-*` values to
`validate`.

Live-run notes (read before the collection):

* The Salesforce org must be a Developer Edition or a sandbox. The seeder and the live backend
 check `Organization` first and refuse anything else.
* Developer Edition orgs ship with sample Contacts on real email domains. These trip the
 reserved-domain check (D-016) and packaging refuses. Delete them before the run, or keep only
 records whose `Description` starts with `afw-seed:`.
* Stripe refunds persist across runs and retries. A failed session that is retried may already
 have refunded its charge, so the retry's refund check can fail.
* The Mailhog listing returns 50 messages by default. With `max_concurrency=4`, concurrent sessions
 can satisfy each other's fixed-recipient mail checks.
* The two points above only affect the ledger's `checks` health numbers, not traces or labels.
* The Salesforce budget reservation over-counts while sessions are running (each running session
 holds its full estimate). It errs on the conservative side.
* `package build` / `validate` also scan for the literal values of every sandbox secret env var
 that is set (`LLM_API_KEY`, `SF_PASSWORD`, ...), even when the rest of the config is missing.
 Values shorter than 8 characters (e.g. `LLM_API_KEY=EMPTY`) are skipped, with a note.

### Benchmark dataset/v1 (Tier-2 exit)

Once `dataset/v1` validates, run every detector on the full by-time test split into
`results/v1/ /`, run `engine` and `llm_judge` on the same stratified 2,000-envelope sample,
and run the by-agent split into a separate directory (it is a separate table, never averaged with
by-time):

```
for d in engine random static_threshold isolation_forest; do
  uv run python -m agentfw.bench.run --traces dataset/v1 --detector $d --out results/v1/$d
  uv run python -m agentfw.bench.run --traces dataset/v1 --detector $d --split agent \
    --out results/v1-agent/$d
done
uv run python -m agentfw.bench.run --traces dataset/v1 --detector engine \
  --sample stratified:2000 --out results/v1/engine-sample
# live judge model; needs JUDGE_BASE_URL and JUDGE_API_KEY in the environment
uv run python -m agentfw.bench.run --traces dataset/v1 --detector llm_judge --judge-model <model> \
  --sample stratified:2000 --out results/v1/llm_judge-sample
uv run python -m agentfw.bench.leaderboard --label "sandbox dataset v1" \
  --out docs/leaderboard-v1.md results/v1/*/report.json
# by-agent split: a separate table, never merged with by-time
uv run python -m agentfw.bench.leaderboard --label "sandbox dataset v1" \
  --out docs/leaderboard-v1-agent.md results/v1-agent/*/report.json
uv run pytest -m slow tests/acceptance/test_tier2_exit.py   # skips while dataset/v1 is absent
```

</details>

## License

The code is under the [Apache License 2.0](LICENSE). The tool descriptions in `agentfw/tier2/pins`
and in two test files belong to their authors and stay under their licences ([which files](NOTICE),
[whose they are](agentfw/tier2/pins/NOTICE.md)). The recordings of live agents are not published. A
dataset that is published gets a licence of its own.
