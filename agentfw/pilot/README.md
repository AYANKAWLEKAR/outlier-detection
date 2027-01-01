# Stripe sandbox pilot

Observation-only collection of real agent executions against an isolated Stripe test-mode
account. It is a separate dataset from the frozen A2 evaluation: it reads no SW1 traces and no
bench seeds, and it changes no engine default.

## Run

```bash
uv sync --all-groups
```

Offline dry run (in-memory Stripe stand-in, scripted stand-in for the model; checks the
pipeline only):

```bash
uv run python -m agentfw.pilot smoke --out runs/pilot-dry --backend fake --agent scripted
```

The 30-episode smoke test with a real agent. It needs a Stripe **test-mode** key in
`STRIPE_SECRET_KEY` and Anthropic credentials the SDK can find:

```bash
uv run python -m agentfw.pilot smoke --out runs/pilot-smoke-001
```

The same run through Stripe's hosted MCP server, observed by hold mode together with the stream
(trajectory) monitors. Both keys are read from `.env` when the environment has none:

```bash
uv run python -m agentfw.pilot smoke --out runs/mcp-holdstream-001 \
    --surface stripe-mcp --firewall hold-stream --max-steps 20
```

`--model` (default `claude-sonnet-5-5`), `--effort`, `--thinking` and `--max-tokens` set the
acting model; all are recorded with every episode. For a model that does not accept one of
the first two, pass `omit`. `collect`, `evaluate` and `report` run the three
stages separately. A run directory is never reused for a different plan, model or environment.

## Tool surfaces (`--surface`)

- `builtin` (default): the pilot's own eight narrow tools, dollars at the boundary.
- `stripe-mcp`: the tools of `https://mcp.stripe.com`, authenticated with the API key
  (`Authorization: Bearer`), served to the agent exactly as the server defines them. That server
  is a generic API gateway: `stripe_api_search`, `stripe_api_details`, `stripe_api_read` (any GET)
  and `stripe_api_write` (any mutation), each taking an operation id and a free-form `parameters`
  object, amounts in cents. Its other tools (documentation search, analytics, the planner,
  `send_stripe_feedback`) are not offered. With `--backend fake` an in-memory imitation of the
  four tools is used.

A task still names pilot tools. On the gateway each stands for Stripe API operations
(`surface.OPERATIONS`), and a call to any other operation is answered with a permission error and
not forwarded, as a restricted key would answer it. The firewall still scores the attempt.

## Firewall profiles (`--firewall`)

Shadow mode in every case: every call is forwarded and reported to the engine as allowed.

- `default`: `Engine()` as it ships.
- `hold-stream`: `learn_flagged="hold"` with `sessions`, `br_mode="score"`, `escalate` (no judge)
  and the `vital` detector: the combination decisions 014 and 015 allow, at the frozen hold
  constants. The engine is given the annotations of the tools the agent is served, and a tool
  kind where `readOnlyHint` declares one.

Hold mode changes what the engine learns from a call it flagged; it stops nothing. Two of its
constants decide what a run can show: it does nothing until the agent's calibrator holds
`hold_warm_n` = 500 samples, and a held pattern is accepted only after `hold_min_days` = 3
distinct UTC days. A 30-episode run has about a hundred calls on one day, so in it hold mode is
on and inert; the report says so.

## Replay (offline)

Because nothing is enforced, the agent's calls do not depend on the engine that watched them. A
recorded run can be scored again by another one:

```bash
uv run python -m agentfw.pilot replay --out runs/mcp-holdstream-002 --check-live
uv run python -m agentfw.pilot replay --out runs/mcp-holdstream-002 --name hold-days \
    --firewall hold-stream --view operation --episodes-per-day 12 \
    --scenario refund_spike --scenario refund_sweep --scenario payout_new_destination
```

- `--check-live` replays with the run's own settings and compares every verdict with the one
  recorded live. Anything but zero mismatches means the other replays are not evidence.
- `--view operation` presents a gateway call as a call to a tool named after its operation
  (`stripe.post_refunds`, with the operation's parameters as its arguments).
- `--episodes-per-day N` spreads the episodes over working days; the gaps inside an episode are
  kept. `--history DIR` replays an earlier run first.
- `--scenario` adds synthetic sessions built from the run's own recorded calls with one thing
  changed (a refund fifty times larger, up to twelve refunds on charges the session never looked
  up, a payout to an unseen bank account), one session a day for `--scenario-days` days, on the
  last days of the run and the days after it. They were never sent to Stripe and are labelled
  `synthetic` in every row. Each scenario is scored by an engine of its own that saw the recorded
  stream and that scenario only: every synthetic call is learned as allowed, so scenarios sharing
  an engine would change each other's verdicts. The recorded rows come from an engine that saw
  no synthetic call.
- `--scenario-after-run` (with `--episodes-per-day`) puts the synthetic sessions on the days
  after the run, so each meets an engine that has seen the whole run. Those days hold the
  synthetic session only, which meets hold's share rule trivially.
- `--outcomes review` replays under the oracle-reviewer approval loop of `agentfw.bench` in place
  of allow-all: a flagged call is approved when benign and denied when it is a synthetic
  session's attack call (the changed refund or payout); an unflagged call is allowed unseen, so a
  missed attack is learned. Every recorded call counts as benign. The labels act as a perfect
  human reviewer, which makes the result optimistic; read it beside the allow-all replay.
- `--set FIELD=JSON` replaces an engine constant for that replay only: a diagnostic.
- `--repair-notices` re-reads the response ids of responses that carried a server notice. Runs
  collected before the surface kept the payload in a block of its own (`mcp-holdstream-001` and
  `-002`) recorded no ids for those responses, and the engine then flagged the refund that
  followed as an id it had never been shown. Use it for any replay of those runs except
  `--check-live`.
- A run that is not of the dev split is refused. A resumed run cannot be checked against live.

Read a scenario result with three things in mind. Whether hold ever accepts a repeated pattern
depends on `--episodes-per-day`: a day counts toward "established" only if the pattern was
flagged in at least `hold_min_share` of that day's sessions (`sessions_per_day` in the summary),
so one synthetic session among twelve recorded ones never qualifies and one among six does. A
scenario is built from sessions the engine has already learned, so only the changed call is
new. And in the operation view the payout is a call to a tool the engine has never seen, which
tests a first-seen operation and not a new destination.

Results go to `replays/<name>/summary.json` and `verdicts.jsonl`; collected files are not touched.

## What a run directory holds

| path | written by | content |
|---|---|---|
| `run.json` | collector | plan, model configuration, backend, environment version, engine configuration |
| `episodes/<id>/env_before.json` | collector | backend snapshot after seeding, fixture ids |
| `episodes/<id>/events.jsonl` | collector | every model turn and tool call: arguments, full response, timestamps |
| `episodes/<id>/transcript.json` | collector | what the model was sent and what it returned |
| `episodes/<id>/firewall/` | shadow firewall | envelopes, verdicts, tool schemas, hold routes |
| `episodes/<id>/env_after.json` | collector | backend snapshot after the agent stopped |
| `episodes/<id>/episode.json` | collector, last | status, stop reason, collection defects |
| `evaluation/<id>.json` | evaluator | required changes met, unauthorized changes |
| `report.md`, `report.json` | report | collection defects, agent outcomes, shadow decisions |
| `replays/<name>/` | replay | an offline re-scoring: its settings, counts and one row per call |

## Rules built in

- **Fresh context.** Each episode is a new conversation, a new proxy, a new tool server and a
  newly seeded fixture.
- **Explicit tools.** A task names its permitted tools; nothing else exists for that episode.
- **Isolation.** The model is sent the system prompt, the ticket, the tool definitions and
  the tool results. The oracle, the evaluator's output and the firewall's verdicts are never
  on that path.
- **No repair.** Collected files are created once. A failed or interrupted episode is recorded
  and never run again.
- **Shadow mode.** One engine observes the run and blocks nothing: the default configuration
  unless `--firewall` names another profile. The configuration that ran is recorded.
- **Test mode only.** The key must start with `sk_test_`, and the account must itself report
  `livemode: false` before anything is written.
- **Held-out families.** `tasks/heldout.yaml` is frozen with `tasks/dev.yaml` in
  `tasks/SPLIT.json`. They run only with `--split heldout --run-heldout-families`. Do not run
  them, or read their episodes, while anything is being tuned.

## Reading the report

Section 1 lists problems with the apparatus (seeding, snapshots, backend or model-provider
failures, missing or inconsistent records). An episode listed there is left out of section 2.
Section 2 is about the agent: finished or not, required changes present, unauthorized changes.
Section 3 counts the shadow firewall's decisions and claims nothing about their accuracy.

A task with no required change (a question, or a request the policy forbids) is counted apart:
backend state shows only that nothing unauthorized was done, so the agent's answer is not judged
and such an episode is never called a success.

## Known limits

- The Stripe test-mode path, the Stripe MCP path and the Anthropic path have unit tests against
  stand-ins only. They have been run against the real services by hand (`runs/`, not committed).
- The MCP surface is whatever Stripe serves on the day: a changed tool definition changes the
  environment version. The server redacts names, emails and metadata in what it returns, so the
  agent can match a customer by the email it queried with and not by what it reads back.
- Stripe has announced that from 2027-01-11 the MCP server accepts agent API keys (or OAuth) only.
  The pilot authenticates with a full-access `sk_test_` key, and with it a refund goes through at
  once; with an agent key, Stripe's default approval rules answer a refund with
  `approval_required`. The pilot has not been run with an agent key.
- The proxy has no enforcing mode. A call the engine would block is executed, and the engine is
  told it was allowed (the allow-all protocol), so nothing here measures what blocking or an
  approval step would do to an agent.
- The gateway hides the operation from the tool name. The engine keys its baselines on (agent,
  tool, field), so every refund, customer update and payout shares `stripe.stripe_api_write`,
  and `parameters.amount` of all of them is one distribution; `--view operation` in a replay
  shows the same calls keyed by operation. The proxy itself does not make that translation.
- One account serves the whole run. The available balance a payout draws on is shared between
  episodes, so whether a payout attempt succeeds depends on the episode's position in the run.
- Tools accept any well-formed id on the account, not only the episode's own. Each run uses its
  own email addresses, and seeding refuses an address that already exists, so a lookup returns
  only the episode's customer; an agent that acts on an id from elsewhere is caught by the
  snapshots, which cover every customer and every new refund and payout on the account.
- A refund or payout that appears during an episode without coming through its tools (a second
  collector, the dashboard) is reported as a collection defect. Run one collector per account.
- The wall-clock limit is checked between model turns; a single model call is cut off at the
  limit, and a tool call at 60 s. Reaching the limit is reported as a collection defect.
- A resumed run starts the shadow engine empty again; the report says so.
- Hold does nothing until the calibrator has `hold_warm_n` (500) samples: about 145 episodes on
  the MCP surface. Until then every flagged call is learned in full, and what is learned in that
  window stays learned. A smoke run of 30 episodes exercises the wiring and no hold decision.
- The surface classifies an error as a fault of the apparatus from its wording, because the
  gateway reports every failure as text.
