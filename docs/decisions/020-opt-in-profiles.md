# 020: two opt-in profiles, `hold-fixed` and `strict`

The numbers and settings here are those of its day; the current ones are in [live results](../live-results.md).

Date: 2026-12-27. Status: chosen by recommendation after the user delegated the choice ("choose your own recommendations and double
review them adversarially … auto accept"); built on branch `exp/strict-rules`; **both off by default**. The gate is still not met and
no default changes.

Design, results and costs in full: `docs/superpowers/specs/2026-12-27-strict-rules-design.md`. Raw tables:
`docs/decisions/evidence/tier2-triage/opt-in-profiles/`.

## Decision

1. **Two named combinations** are measured and documented from now on, in `agentfw.core.config.PROFILES`:

   | profile | settings |
   |---|---|
   | `hold-fixed` | `learn_flagged="hold"`, `cal_fixed=0.95` |
   | `strict` | the same, and `seq_read_index`, `rule_block`, `strict_rules` |

2. **`hold-fixed` is judged first for Tier 1**, because it has the fewest parts that pass on development data. `strict` counts only if
   `hold-fixed` passed (decision 021).
3. **One fixed threshold, 0.95, for every agent from the first call**, in place of a threshold per agent. Nothing an agent does can move it.
4. **In `strict`, an allowed call that breaks a proven rule teaches nothing**, however often it recurs. Only an approval does.
5. **In `strict`, a target counts as known only if someone looked it up, and a refused call leaves no trace in the session.** Before
   this, sending a refused call a second time could get it through.
6. **A person can end an order check** with `Engine.accept_order`, and turn it on again with `withdraw_order`.

These are three engine mechanisms (3, 4 with 5, and 6). Decision 011, item 8, asks for the user's approval of each; the delegation above
is that approval, for opt-in use only.

## Why

- Under allow-all an attacker who repeats an attack for three days became normal: 193 attack calls on S3 were learned this way, and each
  one wore down the rule it broke.
- A threshold per agent is either pushed to 1 in the first 500 calls or, with hold, stuck where it started. When it was freed, 16 of
  20 agents ended between .949 and .955. A number that everybody ends at can be written down.

## Results on development data

- Simulated data: both profiles pass the gate preview under both protocols. The default fails under allow-all.
- Live data: nothing passes. Blocked on S3 under allow-all: default 33 of 90, `hold-fixed` 62, `strict` 83; with a reviewer 68, 69, 87.
- **If the attacker first looks the target up, the rules add nothing:** both profiles block 58 under allow-all (default 31) and 71 with a
  reviewer (default 70).
- **Real blocking no longer runs away.** With every block real from the first call and nobody to approve, the default engine stops 44.4 % of
  ordinary calls on simulated data and 16.3 % on S3; `hold-fixed` 3.3 % and 0.9 %, `strict` 3.4 % and 1.2 %.
- The default engine and the configuration of decision 019 give the same scores, thresholds and decisions as before.
- p99 of `Engine.score`: not settled. On a machine that was never idle, four rounds gave 142 to 338 µs for the unchanged default engine, 184 to 237 for
  `hold-fixed` and 172 to 240 for `strict`; the budget is 200. The median rises from 119 µs to 123 and 136.

## Costs and limits

- **The user's rule of 16 November is not met:** new benign behaviour must stop being flagged within 3 days. An agent that stops looking
  charges up first is stopped for good by `strict` and for 12 to more than 21 days by `hold-fixed`, unless a person accepts it. A
  lasting change in call rate is still flagged after 21 days. This decision does not waive the rule.
- **Only Python code can accept a new order of calls.** There is no screen or command. Without one, neither profile belongs in front of a
  live agent.
- A caller that refuses calls must tell `SessionTracker.observe`, or the second-try hole stays open.
- Attacks that score .85 to .95 go to a person instead of being blocked: 3 of 90 on S3 with a reviewer.
- Blocking for real from the first call, with nobody to approve, still stops 43 % of one agent's ordinary calls (the newsletter agent).
- Everything here was shaped on this data, and more than 150 settings were compared on `sw1-a1-seed0`.

## Alternatives

The design lists seven. The main one was freeing each agent's threshold after three days of recurring held calls. It was built,
measured and removed: for 3 more S3 attacks blocked it blocked six times as many ordinary calls on S2.

## Reviews

Round 1, five independent reviewers of the design, the code and the plan (52 findings): the second-try hole, a retire command that did not
free the workflow, and a threshold that is nearly free to push were found by the attacker's reviewer and are fixed or gone. The simplest
engine first, the look-first rows and the rule of 16 November came from the outside reviewer.
