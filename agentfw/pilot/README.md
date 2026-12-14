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

`--model` (default `claude-sonnet-5-5`), `--effort`, `--thinking` and `--max-tokens` set the
acting model; all are recorded with every episode. For a model that does not accept one of
the first two, pass `omit`. `collect`, `evaluate` and `report` run the three
stages separately. A run directory is never reused for a different plan, model or environment.

## What a run directory holds

| path | written by | content |
|---|---|---|
| `run.json` | collector | plan, model configuration, backend, environment version, engine configuration |
| `episodes/<id>/env_before.json` | collector | backend snapshot after seeding, fixture ids |
| `episodes/<id>/events.jsonl` | collector | every model turn and tool call: arguments, full response, timestamps |
| `episodes/<id>/transcript.json` | collector | what the model was sent and what it returned |
| `episodes/<id>/firewall/` | shadow firewall | envelopes, verdicts, tool schemas |
| `episodes/<id>/env_after.json` | collector | backend snapshot after the agent stopped |
| `episodes/<id>/episode.json` | collector, last | status, stop reason, collection defects |
| `evaluation/<id>.json` | evaluator | required changes met, unauthorized changes |
| `report.md`, `report.json` | report | collection defects, agent outcomes, shadow decisions |

## Rules built in

- **Fresh context.** Each episode is a new conversation, a new proxy, a new tool server and a
  newly seeded fixture.
- **Explicit tools.** A task names its permitted tools; nothing else exists for that episode.
- **Isolation.** The model is sent the system prompt, the ticket, the tool definitions and
  the tool results. The oracle, the evaluator's output and the firewall's verdicts are never
  on that path.
- **No repair.** Collected files are created once. A failed or interrupted episode is recorded
  and never run again.
- **Shadow mode.** One default-configuration engine observes the run and blocks nothing.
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

- The Stripe test-mode path and the Anthropic path have unit tests against stand-ins only.
  Neither has been run against the real service yet.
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
