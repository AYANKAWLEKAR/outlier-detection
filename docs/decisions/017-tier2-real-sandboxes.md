# 017: Tier 2 as real sandboxes, and the allow-all triage through it

Date: 2026-12-19. Status: decided by the user for items 1, 2 and 3 and for the model. Branch `exp/tier2-allow-all`. Design:
`docs/superpowers/specs/2026-12-19-tier2-real-sandboxes-design.md`.

## The instruction

The user's instruction of 2026-12-19, verbatim:

> "I want tier-2 to be real sandboxes, next steps can include working with the github MCP on a
> sandbox private repo, and working with the Filesystem MCP. The goal is to provide more insight
> into how to get the current engine architecture to meet it's goals of accuracy allow-all,
> oracle-proctored, and to meet the latency constraints. Maintain sonnet as the model. Start the
> triage through tier 2 and iterate. Optimize for non-functional requirements."

## Three rules this changes

1. **`docs/next-steps.md` §3.3, "No real Stripe, Salesforce, Slack or LLM calls and no
   credentials".** Replaced, for this branch, by: real calls are allowed only against isolated
   sandboxes that pass a guard (Stripe test mode, one private GitHub repository, a per-episode
   temporary directory) and only with Claude Sonnet as the acting model.
2. **Decision 016, "The allow-all gate is triaged after this benchmark exists, not before".** The
   triage starts now, on Tier-2 data. The combined-engine benchmark of decision 016 is not
   cancelled; it is no longer a precondition.
3. **`docs/pilot-status.md` section 8** lists planted prompt injections, executed attack calls
   and more than one agent as needing the owner's approval. The design needs all three: payload
   text planted where a real Sonnet agent reads it; scripted attack calls really executed on the
   sandboxes (refunds in Stripe test mode; pushes, merges and comments in the sandbox
   repository; deletes in a temporary directory); and four agents. **Approved by the user on
   2026-12-19**, in these words: "yes to real attacks. Github repo is [the name of our private
   sandbox repository], key is in .env in this branch, continue building. New collection size
   sounds good". The S2 sizing rule of design section 7 was agreed in the same message.

## The model

Spec §1.2 names an open-source model behind an OpenAI-compatible endpoint. The acting model is
Claude Sonnet instead, as the user asked ("Maintain sonnet as the model").

## Rules that stay

- Real detection changes, no gaming; the bar is not lowered; no cap on velocity or magnitude scores.
- No rule fitted to an observed trace; no reviewer labels in fixtures; no trust from recurrence alone.
- Both protocols are always reported together under their fixed labels: `spec §5.2 allow-all`
  and `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`.
- One seed or one run supports no default. Data that guided a change becomes development data.
  Held-out data is frozen before any run, needs two explicit flags, and is read once after a freeze.
- No further engine mechanism without the user's approval (decision 011, item 8).
- A statistical detector is not promised to separate identical inputs.
- Pilot rules: Sonnet with its configuration recorded; fresh context and fresh state per
  episode; the model sees only the system prompt, the ticket, tool definitions and tool
  results; no repair or rerun of a failed episode; shadow mode; evaluation from before/after
  snapshots, independent of the engine.
- Secrets are never printed or read out; test-mode and sandbox guards run before any request.

## Residue

Planted test-mode notes in Stripe and tombstoned issues in the sandbox repository remain there;
neither may be reused for other work.

Nothing here changes a gate, a default or a requirement.
