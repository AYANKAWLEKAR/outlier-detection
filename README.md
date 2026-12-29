# agentfw: Agent Action Firewall

An experimental runtime anomaly detector for AI agent tool calls. It scores actions against learned behavioral baselines and examines the trade-off between detecting malicious actions and adapting to legitimate workflow changes.

Packages include `core` (detectors), `synth` (synthetic traces), `bench` (evaluation), and `sandbox` (live MCP proxy and fake backends). The results below come from the synthetic benchmark SW1 and from two recordings of a model working in sandboxes. None of it is a production-security guarantee.

## Start here

- [Offline checks](#offline-checks)
- [Tier 1 status and limitations](#tier-1-status)
- [Full benchmark tables and report](docs/review-benchmark-details.md)
- [Leaderboard and method](#leaderboard-and-writeup)
- [Live dataset collection](#how-to-build-datasetv1)

## Offline checks

From the repository root, with Python 3.12, `uv`, and the project dependencies installed, run the existing gate.

```bash
bash scripts/gate.sh
```

The script runs Ruff checks, formatting checks, mypy, and pytest with `not slow and not live`. `bash scripts/gate.sh --full` includes slow tests but still excludes `live` tests. This is a check of the repository, not a live agent demo; it does not launch the dataset-collection commands below.

## Tier 1 status

Nothing here stops a real agent yet. Recorded or simulated calls are played back, and the engine says of
each whether it would allow it, ask a person or block it. Tier 1 asks how well that tells attacks
from ordinary calls, on simulated data.

It is evaluated with the amended criterion of spec Amendment A1 (A1.7). In words: of each of six
kinds of attack at least 90 % are blocked (sending one to a person does not count), for at least
90 % of those the right detector is among the reasons, and at most 2 % of the ordinary calls are
blocked. What counts are calls in the last 30 % of the time, by tools the agent had used 30 times
before. In the terms of the spec: per gated family (`slow_drift` excluded, `magnitude_spike` in
bucket 10-100) attack-level recall ≥ 0.90 and among-the-reasons share ≥ 0.90 at the engine's live
per-agent thresholds (an opt-in profile has one fixed threshold instead) on warm test rows, and
benign FPR ≤ 2 %. It is always evaluated under two protocols and shown as two labelled results (spec
A1.5, D-028):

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
agents, and on the recorded live data no engine meets the criterion
([live results](docs/live-results.md)).<br>
What the criterion leaves out was measured too. This is how `hold-fixed` did there ("8 or 7" means 8
under the first protocol and 7 under the second):<br>
**New ordinary behaviour.** A new value, amount or call rate that turns up in 30 % of an agent's
sessions is not clearly more often flagged than its other calls after 3 days at most, the three
seeds added up. On one seed a new call rate took 14 days, as it did with the default engine.<br>
**A dropped look-up.** When an agent drops the look-up it used to make before acting, those calls
stay stopped for 7 to 15 days even if a person approves each of them, and for 12 to more than 18
days if every call runs and nobody acts. Accepting the new order ends it, which only Python code can
do today.<br>
**New agents.** `hold-fixed` meets the criterion on all ten sets of ten new agents, which are new
mixes of the same jobs (spikes in amounts are not judged there). But for 8 or 7 of these 100 agents
more than 2 % of the ordinary calls are blocked, at worst 5.3 %. Agents with new jobs, tools and
habits were harder in earlier trials: it met the criterion on 9 or 10 of 14 such sets.<br>
**Real blocks.** From the first call on, with nobody there to answer, `hold-fixed` misses the
criterion. 5.6 % of the ordinary calls are stopped, 42 to 44 % for one agent, and on two of the
three seeds fewer than 90 % of one kind of attack are blocked. After a trial period it meets the
criterion; then 1.8 % are stopped, at worst 10.0 % for one agent.<br>
**The first uses of a tool** are not judged. Of 153 calls of attacks in the first 30 uses it blocks
45 or 46 and sends 63 or 43 to a person; the default engine blocks 64 or 66.<br>
**Amounts that grow slowly** are not judged either. It blocks 31 or 22 of 45 such attacks. In a
flood of calls by one agent, 2 (an attacker's flood) or 3 (an ordinary one) of the 100 attacks that
are blocked without it are blocked no longer (spikes not counted), all of them among the 16 that
grow slowly.<br>
**A stream without attacks.** 0.5 to 1.1 % of the ordinary calls are blocked, at worst 3.7 % for one
agent.<br>
**Speed** is measured apart and is still open. Scoring a call with `hold-fixed` takes 160 µs at the
99th percentile on a quiet laptop, the median of seven rounds, of which two were over the limit of
200 µs; `strict` takes 204 µs.

- **The default engine on the older seeds.** On SW1 seeds 0, 1 and 2 the amended criterion passes
  under the oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) and
  fails under spec §5.2 allow-all (seed 0: exfil_volume, prereq_skip, novel_target and
  velocity_burst). That is a pass under one protocol next to a fail under the other. The
  original spec §9 criterion (top-1 share ≥ 0.90) is not met under either protocol. In
  `tests/acceptance/test_tier1_exit.py`, `test_tier1_exit[review]` passes and
  `test_tier1_exit[allow]` is a strict xfail.
- **The opt-in profiles** are sets of settings that are off unless somebody turns them on. With
  `hold-fixed` a flagged call teaches the engine nothing until the same pattern keeps coming back,
  all agents have one threshold, and a person is asked about a tool or an argument used for the
  first time. `strict` is the same and also blocks a write to something nobody looked up, where the
  agent has nearly always looked first ([decision 020](docs/decisions/020-opt-in-profiles.md)). To
  close Tier 1 one configuration has to meet the criterion under both protocols, and a named profile
  may be that configuration (D-028, spec Amendment A6). For `hold-fixed`, on simulated data, only
  speed is left of the Tier-1 exit. For the default engine more is left: it meets the criterion
  under the oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic) and
  does not meet it under spec §5.2 allow-all. In the test no engine met the
  original spec §9 criterion on any seed. It is reported and not required since Amendment A1.

Details, seeds 1 and 2, and what is still not met (including a seed-2 control FPR of 5.01 % under
the oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic), above the
5 % Tier-3 bound; 3.08 % under spec §5.2 allow-all) are in
[docs/decisions/008-tier1-gate.md](docs/decisions/008-tier1-gate.md), section "Amendment A1
(2026-11-11)". Every number in the linked dual-protocol table is a cell of
[`docs/decisions/evidence/a1-gate/matrix.json`](docs/decisions/evidence/a1-gate/matrix.json).

The complete [dual-protocol gate tables and benchmark report](docs/review-benchmark-details.md) retain the sensitivity companions, per-family results, cold-start and drift tables, and measurement caveats. The report's FPR@95 operating point is not the live-threshold gate, and its loaded-build latency line is not an idle-machine latency result.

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
to a person. `tests/acceptance/test_tier2_exit.py` skips until a dataset of the full size exists.
The SW1 leaderboard is a synthetic stand-in, not the exit.

**Trajectory monitoring status (waiting on the user).** The trajectory features (F1–F8 and F10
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
the open user decisions (T-38 and T-47; T-51 was decided on 2026-12-13 and T-30 on 2026-12-14). No
default changes until the user decides.

**Hold mode with trajectory switches.** The opt-in hold mode of spec Amendment A2
(`learn_flagged="hold"`, off by default, experimental, not claimed to be poisoning-safe) now runs
together with three trajectory switches: `br_mode="score"`, `escalate` without a judge, and
`sessions` in shadow, and with the `vital` detector
([decision 015](docs/decisions/015-vital-loop-run.md)). The engine still refuses it with every
other trajectory switch and with a judge;
[decision 014](docs/decisions/014-hold-with-trajectory.md) gives the reason for each.
[docs/next-steps.md](docs/next-steps.md) lists what is open.

## How to build dataset/v1

The public dataset is packaged from sandbox run directories. The live collection calls a real LLM
and sandbox APIs, so it is run by hand (not in CI). Full text, including the dataset card template,
is in [docs/dataset_card.md](docs/dataset_card.md).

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

## License

This branch holds no license file, so no license is granted yet. The code gets the Apache License 2.0
with branch `exp/tier2-start`. A dataset that is published gets a license of its own.
