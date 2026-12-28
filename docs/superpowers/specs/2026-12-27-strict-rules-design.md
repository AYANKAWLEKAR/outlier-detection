# Design: strict rules, a fixed threshold, and two named profiles

Date: 2026-12-27. Status: **built; reviewed once by five independent reviewers and revised; second review pending.** The user
delegated the choice ("choose your own recommendations and double review them adversarially … auto accept"). Everything here is
opt-in and off by default. It is step 2 of `2026-12-26-allow-all-next-steps.md`.

Labels: "allow-all" is `spec §5.2 allow-all`; "reviewer" is
`oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`.

## Two problems

**1. An attack that repeats teaches the engine to let it pass.** Under allow-all every call runs, attacks included. Hold mode
keeps a flagged call out of the baselines until its pattern has recurred in 3 sessions on 3 days. An attacker who repeats the
attack gets there: on S3, 193 attack calls were learned this way. Each one also lowers the rate of the very rule it broke.
Below 0.90 the rule is gone and the next attack is not even flagged.

**2. The threshold is either saturated or locked.** An agent's threshold is the 99.5 % point of its own scores. A few high scores
in the first 500 calls push it to 1, where nothing is blocked; that is why the warm-up ceiling exists. After the warm-up, hold
gives it the threshold in place of a held call's score, so it hardly moves again: one agent went from .427 to .528 in six days of
30 held calls a day. An agent that starts low stays low, and its ordinary calls keep being stopped.

## What is built

| Profile | Settings | For |
|---|---|---|
| `hold-fixed` | `learn_flagged="hold"`, `cal_fixed=0.95` | every agent. Judged first for Tier 1 |
| `strict` | the same, and `seq_read_index`, `rule_block`, `strict_rules` | agents whose tools declare what reads and what writes, with a person who can approve. Judged second |

They live in `agentfw.core.config.PROFILES`; the benchmark, the triage matrix and the documents read them there.

### A fixed threshold (`cal_fixed`)

Every agent has the same threshold, 0.95, from the first call. The approval band is 0.85 to 0.95. The baselines still learn per
agent; only the line does not move. So nothing an agent or an attacker does can raise it, there is no warm-up to saturate, and the
warm-up ceiling is not needed.

0.95 was the user's choice for the ceiling ("Use 0.95 plus hold"), made before any of this was measured. It was not picked from the
sweep below.

### Strict rules (`strict_rules`)

When `update` gets `ALLOWED` for a call that breaks a proven rule (`broken_rule`, the test `rule_block` uses: an unread target, or a
missing id whose rate is at least `gate_flow_rate`):

```
update(e, outcome)
  │  session book, daily session count          (as today, every outcome)
  ▼
 ALLOWED and breaks a proven rule? ──no──▶ today's path (hold table, or learn)
  │ yes
  ▼
 detectors, priors, types, novelty's counts: nothing moves
 velocity:   counted as a refused attempt (as for a held call)
 hold table: its pattern is counted, like any flagged call's
 calibrator: warming up → its score; after that → the threshold, once per (session, pattern)
```

- `APPROVED` calls are learned as today: a person said the call is fine.
- It applies from the first proven break, also while the agent warms up and when the call was never scored.
- An accepted pattern never helps a call that breaks a rule.

The first review found a way around it, now closed. **Sending a refused call again got it through**, because the first try had made
its own target "known". So with `strict_rules` on:

- **An id is known only if someone looked it up:** a successful call returned it without having been given it, or a successful call of
  another tool, not a declared write, was given it.
- **A refused call leaves no trace in the session.** It is no "previous step", and the size of the last response is not used up by it.
  A call that ran and failed is still a step. The caller must tell `SessionTracker.observe` the outcome, as it tells
  `Engine.update`. **A caller that refuses calls and does not say so keeps the hole open.**

In a session whose read index is only partly known (more values than it holds, or a restart from an older dump), nobody can say that a
target was not looked up. The call is then sent to a person with the same score, and neither blocked nor held for the rule. This
also corrects `rule_block` on its own.

### The way out (`Engine.accept_order`)

A person can say of a stopped call: this is how the agent works now. Each check on the order of calls that would stop it alone
(previous tool, required tool, looked-up id, read target) is then off for that agent, tool and name. `withdraw_order` turns it on
again. Nothing learned moves. The engine returns what it switched off, for an audit log.

- One acceptance is enough: of the first 29, 9 and 31 calls in the new way, 1, 1 and 1 were stopped.
- **Only Python code can call it today.** There is no screen or command for it.
- Whoever can call it can open the same door for an attacker. It belongs behind the control that guards approvals.

## Results on development data

Attacks blocked / sent for approval / missed; then the share of ordinary calls blocked. All of this data shaped the design, so it
shows no more than that nothing broke. `candidate` is the configuration of decision 019 (hold, warm-up ceiling, read index, rule
block).

| data (attacks) | protocol | default | candidate | `hold-fixed` | `strict` |
|---|---|---|---|---|---|
| `sw1-a1-seed0` (241) | allow-all | 160/70/11; 0.14 % | 239/1/1; 1.56 % | 239/1/1; 1.20 % | 239/1/1; 1.21 % |
|  | reviewer | 235/5/1; 0.58 % | 239/1/1; 0.79 % | 237/3/1; 0.55 % | 238/2/1; 0.67 % |
| `sw1-seed0`, older data (176) | allow-all | 97/62/17; 0.14 % | 165/4/7; 1.97 % | 166/3/7; 1.20 % | 166/3/7; 1.21 % |
|  | reviewer | 162/6/8; 0.60 % | 162/6/8; 0.62 % | 164/4/8; 0.55 % | 164/4/8; 0.59 % |
| S3 (90) | allow-all | 33/28/29; 0.29 % | 76/8/6; 0.79 % | 62/10/18; 0.93 % | 83/4/3; 0.93 % |
|  | reviewer | 68/8/14; 1.08 % | 90/0/0; 1.08 % | 69/7/14; 0.93 % | 87/3/0; 0.93 % |
| S3, attacks early (61) | allow-all | 24/17/20; 0.14 % | 44/8/9; 0.50 % | 35/9/17; 0.57 % | 45/7/9; 0.57 % |
|  | reviewer | 42/8/11; 0.71 % | 60/1/0; 0.71 % | 39/11/11; 0.57 % | 57/4/0; 0.57 % |
| S2 (30) | allow-all | 12/8/10; 2.20 % | 19/1/10; 2.59 % | 19/1/10; 0.40 % | 21/1/8; 0.40 % |
|  | reviewer | 20/0/10; 2.59 % | 22/0/8; 2.59 % | 19/1/10; 0.40 % | 21/1/8; 0.40 % |

**The threshold is not a lucky number.** With `hold-fixed` on `sw1-a1-seed0`, every value from 0.90 to 0.99 passes the gate preview
under both protocols (ordinary calls blocked, allow-all: 1.75 % at 0.90, 1.20 % at 0.95, 0.56 % at 0.99). On S3 with `strict`, 0.93
to 0.97 behave alike; 0.90 blocks 9 % of ordinary calls.

**Real blocking no longer runs away.** When every block is real from the first call and nobody approves, the default engine stops 44.4 %
of ordinary calls on `sw1-a1-seed0` and 16.3 % on S3: a blocked call teaches nothing, so the agent's threshold and baselines stay where
they were and the next call is blocked too. The fixed threshold ends that: 3.3 % and 0.9 % with `hold-fixed`.

**No live dataset passes the gate preview, with any configuration.**

## What it costs

- **A real change of workflow stays blocked until a person acts (`strict`).** This conflicts with the user's rule that new benign
  behaviour must stop being flagged within 3 days (16 November). When an ordinary agent stopped looking charges up before refunding,
  `strict` stopped it for good, `hold-fixed` for 12 to more than 21 days, and the default engine for 0 to 9 days. No hold engine
  meets the 3 days when nobody acts. The rule is the user's to keep, change or waive; no document may say it is met.
- **A lasting change in call rate** is still flagged after 21 days under allow-all with either profile, and for 15 to 18 days with a
  reviewer (limit 12). New identifiers take 3 days (limit 3).
- **The rules catch the skipped look-up, not the harm.** An attacker who looks the target up first, as the agent always does,
  is judged like the agent. With one ordinary look-up added before 36 of the 90 S3 attacks, both profiles block 58 under allow-all
  (default 31) and 71 with a reviewer (default 70). So against that attacker the rules add nothing, and with a reviewer neither
  does the rest of either profile.
- **Quiet agents lose a little.** Their own threshold was about .67; attacks that score .85 to .95 now go to a person instead of being
  blocked (3 of 90 on S3 with a reviewer), and attacks below .85 pass.
- **A habit kept 85 % of the time** can become a proven rule for good. One acceptance ends it.
- **After an acceptance**, that check protects nobody on that tool.
- **Real blocking from the first call still hurts single agents.** With nobody to approve, `hold-fixed` and `strict` stop 3.3 % and 3.4 %
  of ordinary calls on `sw1-a1-seed0` (one agent, the newsletter one, 43 %), 0.9 % and 1.2 % on S3, 7.8 % and 8.6 % on S2. A shadow
  period first brings that to 1.2 %, 0.9 % and 2.8 % with `hold-fixed`.
- **Ten-fold refunds are the weakest spot.** 16 of 31 are blocked. After a flood of refunds it is 17 to 23 with `hold-fixed` and 13 to
  17 with `strict`. `hold-fixed` also loses two dataset attacks (one drift, one burst) to a flood of refunds without a look-up.
- **Approval requests are not in the gate.** On S3 `strict` and `hold-fixed` still send 113 of 1,394 ordinary calls to a person under
  allow-all, 8.1 %, on top of the 13 they block.

## Alternatives

| Alternative | Why not |
|---|---|
| The agent's own threshold, freed after three days of recurring held calls (built, then removed) | 16 of 20 agents ended at .9493 to .9551 anyway. It blocked 77 more ordinary calls on `sw1-a1-seed0` under allow-all and 6 times as many on S2, for 3 more S3 attacks blocked with a reviewer |
| Freed once per session | the same, and nearly free for an attacker to push |
| A separate hold pattern for rule breaks | 338 more approval requests, 21 more blocked calls, protected nothing |
| Dropping the rule's record instead of switching the check off | did not free the workflow: two other checks stopped the same call |
| One vote per session towards a rule | invents false rules, because only misses are counted once |
| Never accept a new value without a person | 7.97 % of ordinary calls stopped |
| Raising a broken rule's score to 1 | over 2 % of ordinary calls blocked on `sw1-seed0` (decision 019) |

## Checks

| | check | result |
|---|---|---|
| B1 | everything off: scores, thresholds, decisions unchanged; `candidate` still gives decision 019's numbers | holds: 5 datasets, both protocols, identical scores, thresholds and decisions to `19ad5c2`, for the default engine and for `candidate` |
| B2 | the retry probe: every stopped attack call is stopped again on tries 2 and 3 | holds for `strict`: 383 of 383 on S2, 312 of 312 on S3, 5,900 of 5,900 on `sw1-a1-seed0`. `hold-fixed`, which does not have the fix: 360 of 363, 235 of 237, 5,815 of 5,901 |
| B3 | p99 of `Engine.score` below 200 µs in a quiet spell | open. The machine was never idle, and the unchanged default engine itself ranged from 142 to 338 µs; `hold-fixed` 184 to 237, `strict` 172 to 240, four rounds. At the median: 119, 123 and 136 µs. An earlier state of this build measured 163.5 µs for `strict`, the same evening |
| B4 | the tests in `tests/core/test_{strict_rules,strict_targets,strict_context,accept_order,fixed_threshold,profiles}.py` | pass, with the whole suite |

The evidence that decides anything is Tier 1's fresh seeds (decision 021) and the next live collection. Raw tables:
`docs/decisions/evidence/tier2-triage/opt-in-profiles/`.
