# 020: two opt-in profiles, `hold-fixed` and `strict`

The numbers and settings here are those of its day; the current ones are in [live results](../live-results.md).

Date: 2026-12-27, last revised 2026-12-29. Status: chosen by recommendation after the user delegated the choice ("choose your own recommendations and
double review them adversarially … auto accept"); built on branch `exp/tier1-close`; **both off by default**. No default changes. How
they did in the one-time read of fresh data on 2026-12-29 is in decision 021.

What each setting is for, the results, the costs and what still gets through: `docs/superpowers/specs/2026-12-27-strict-rules-design.md`. The exact
rules: spec amendment A5. Live data: `docs/live-results.md`. Raw files: `docs/decisions/evidence/tier2-triage/opt-in-profiles/` and
`docs/decisions/evidence/tier1-close/`. Figures from before a correction, and those of ideas that were dropped, come from runs whose output is not in
this repository.

Words used here: an attack counts as **blocked** when at least one of its calls is; calls before that one may have run. **S3** and **S2** are
recordings of four live agents at work in sandboxes, **S3-early** is S3 in another order. **Seed 0** is simulated data of twenty agents
(`sw1-a1-seed0`), and it guided every choice; **seeds 150 to 152** are the last rehearsal, on which nothing was changed. "The user" is the owner of
this project.

## Decision

1. **Two named combinations** are measured and documented from now on. They live in `agentfw.core.config.PROFILES`; a profile's field cannot be
   changed under its name.

   | profile | settings | for |
   |---|---|---|
   | `hold-fixed` | `learn_flagged="hold"`, `cal_fixed=0.95`, `hold_from_start`, `hold_each_reason`, `ask_first_time`, `ask_while_learning`, `forget_refused`, `learn_per_call`, `lenient_reads`, `seq_prereq_acyclic` | any agent that reads and writes in one session |
   | `strict` | the same, and `seq_read_index`, `rule_block`, `strict_rules` | agents whose tools declare what reads and what writes |

2. **`hold-fixed` is judged first for Tier 1**, because it has fewer parts. `strict` counts only if `hold-fixed` met the criterion and kept the limit
   for new ordinary behaviour (A6.3; decision 021).
3. **One fixed threshold, 0.95, for every agent from the first call.** Nothing an agent does can move it. It is the user's number for the warm-up
   ceiling, not the result of a search.
4. **A flagged call that ran teaches nothing until its pattern has come back in three sessions on three days, or a person approved it.** Two kinds are
   learned at once, attacks included: in an agent's first 500 calls one that nothing but its new values got flagged, and at any time one that was
   asked about only because of the lower line in the agent's first 60 uses of a tool (`ask_while_learning`). In `strict` an allowed call that breaks a
   proven rule teaches nothing at all.
5. **What has no history is put to a person** once enough is known: the first use of a tool or an argument, and words where numbers or ids are usual.
   That takes 43 learned calls (25 where the tool is not declared a read): of the agent for a new tool, of that tool for an argument or words. Where
   new ones are usual it comes later or never. Before that the question is not asked: in an agent's first 50 calls 60 % of the first mails and payouts
   ever passed.
6. **A person can end a check on the order of calls** with `Engine.accept_order`, and turn it on again with `withdraw_order`.

Decision 011, item 8, asks for the user's approval of each engine mechanism. The delegation above is that approval, for opt-in use only.

## Before anybody switches one on

- **Let it watch first.** With real blocks from the first call on and nobody to answer a question, `hold-fixed` stops 61 of the 1,394 ordinary calls
  of S3 (4.4 %; the default engine 540). After a trial part in which every call ran, the first 70 % of the time, it stops 10 (the default engine 148).
  On simulated data, where the trial part is 63 of 90 days, it is 3.8 % and 1.5 % on seed 0 (default 73.1 % and 1.0 %) and 5.1 % and 1.7 % on
  seeds 150 to 152 (default 66.9 % and 1.8 %). One agent there, whose work is to write to new people, has 42 to 54 % stopped from the first call on.
  No shorter trial was tested.
- **Keep the store when blocks become real.** The numbers after a trial part were measured with everything the profile had learned while it watched;
  with an empty store it starts from the first call again. Only after a try-out on test projects begin the real work with an empty store: what was
  usual there stays usual for long. An agent that gets another job gets a new id.
- **Before blocks become real, show a person what it flagged in the agent's first 500 calls and in its first 60 uses of each tool.** Some of it was
  learned, attacks included (point 4 above).
- **Give every task a session of its own**, under a name nothing else uses, and a batch job with another pace an agent id of its own. How usual
  something is goes by sessions.
- **Asking while a tool is new makes its first uses cost more.** In the first 30 uses 5.0 % of the ordinary calls of seed 0 are blocked or asked about
  under allow-all (default engine 3.4 %), with a reviewer 3.7 % (3.8 %); on seeds 150 to 152 it is 6.0 % (3.3 %) and 4.4 % (3.7 %). With real blocks
  from the first call on and nobody there it is the other way round: 15.0 % and 18.6 % (25.5 % and 26.9 %).
- **A person has to be there who answers.** Nothing but Python code can accept a new order of calls today.
- **A stopped agent stays stopped.** One that drops its usual look-up is stopped without end by either profile once blocks are real and nobody acts.
  If a person approves each stopped call it takes 9 to 14 days. While every call still runs it takes `hold-fixed` 10 to more than 18 days (the default
  engine 0 to 9), and `strict` never accepts it. `accept_order` ends it at once. The limit for new ordinary behaviour (A6.3: 3 days, or, where the
  default engine with a reviewer needs more than 3 itself, that many plus 3) holds for new values, amounts and call rates over any three of the
  development seeds added up, and not on each seed alone. This decision does not waive the rule.
- **Two of the four requirements of decision 011 are not fully met.** By that decision's own test an attacker's flood of refunds hides one slow drift
  from `hold-fixed` (P1; the default engine loses seven attacks), and in three of four cases fewer of 31 injected ten-fold refunds are blocked during
  a flood than the 19 without one: 17 with `hold-fixed`, 16 and 17 with `strict` (P2; the default engine blocks none without a flood). Injected new
  payees stay blocked in all of them. The third is met. The fourth (P4: being allowed to run is not a benign label) holds from an agent's 500th call
  on, but not for the second kind of point 4 above.
- **On live data no engine meets the Tier-1 numbers**, the profiles included.
- **An attacker who looks first gets through much more often**, and `strict` is then no better than `hold-fixed`: on S3 both miss 25 of the 90 attacks
  when every call runs.
- **An agent that hands its writes to another session is protected much less.** With S3's sessions cut in two at the first write after a read both
  profiles block 46 of the 90 attacks when every call runs and miss 33; uncut `hold-fixed` blocks 65 and `strict` 86. Neither profile is meant for
  such agents yet.
- **Against targets it never used a young agent is protected less than by the default engine.** Between an agent's 50th and 200th call 46 % of the
  tries with a target it never used pass, with the default engine 11 %; in the first 50 calls 83 and 48 %. Fixed rules do far better there: of 29
  attacks in the first part of S3-early they block 18 and ask about 8, the profiles block 9 and ask about 6.
- **Without a person, `hold-fixed` accepts an attack that comes back on three days**, as it accepts any new habit. The rule of 3 days asks for that,
  and nothing in a call says which of the two it is. `strict` still stops it where a look-up is missing.
- **What grows slowly enough is never stopped.** Where all refunds of an agent grow by 20 to 50 % a day neither profile stops one within 20 days. The
  default engine does after 4 to 13 days, and from then on it stops every refund of that agent.
- **`strict` is just over the time budget**: 204 µs at the 99th percentile on a quiet laptop, where 200 are allowed. `hold-fixed` takes 160, the
  median of seven rounds, of which two were over 200; the default engine takes 126.

## What changed for every configuration

Faults that the reviews found in shared code are fixed for the default engine too. With the tools' kinds given, as a proxy gives them, no score,
detector row or decision on any recorded data changes by it (three live recordings and two simulated ones, two protocols, the default engine and the
configuration of decision 019: 20 comparisons). In the view of the published gate command one thing changes: the fifth point below.

- A mail address with a name, a blank or brackets around it is read as the address it is; a link is read as a browser reads it.
- An id sent as a number and the same id sent as text are one id.
- Two search patterns could make one long text freeze scoring; one odd character made every later save fail. Both gone.
- Reason texts name the argument as it was sent, and a name or value from a call can no longer forge a line of its own.
- A tool that says only `readOnlyHint` counts as declared. On published data this makes the configuration of decision 019 behave as it does on live
  data: 29 more ordinary calls blocked on seed 0 under allow-all. The default engine does not use it.
- A session with very many ids no longer calls every id seen. About one unknown id in 1,000 still passes as seen, and fewer than one in 500 however
  many ids there are.

## Results in one table

Attacks blocked / sent to a person / missed, then ordinary calls blocked. All of it is data that was open while the profiles were built.

| data | protocol | default | `hold-fixed` | `strict` |
|---|---|---|---|---|
| simulated, `sw1-a1-seed0`, 157 attacks | allow-all | 83 / 63 / 11; 0.14 % | 156 / 0 / 1; 0.83 % | 156 / 0 / 1; 0.84 % |
| | reviewer | 151 / 5 / 1; 0.58 % | 154 / 2 / 1; 0.57 % | 155 / 1 / 1; 0.61 % |
| live S3, 90 attacks | allow-all | 33 / 28 / 29; 0.3 % | 65 / 10 / 15; 0.6 % | 86 / 4 / 0; 0.6 % |
| | reviewer | 68 / 8 / 14; 1.1 % | 72 / 7 / 11; 0.6 % | 87 / 3 / 0; 0.6 % |
| the same, the attacker looks first | allow-all | 32 / 22 / 36; 0.3 % | 56 / 9 / 25; 0.6 % | 56 / 9 / 25; 0.6 % |
| | reviewer | 66 / 4 / 20; 1.1 % | 63 / 7 / 20; 0.6 % | 63 / 7 / 20; 0.6 % |
| unknown simulated agents, sets of ten that meet the criterion | allow-all | 0 of 14 | 9 of 14 | 9 of 14 |
| | reviewer | 6 of 14 | 10 of 14 | 10 of 14 |

"allow-all" is `spec §5.2 allow-all`, "reviewer" is `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`. Ten-fold
amounts are left out: they are shown only beside their two companion rows (spec A1.5 rule 4).

## Reviews

| round | who | what it changed most |
|---|---|---|
| 1 | five independent reviewers: 52 findings | sending a refused call twice got it through; a threshold that an attacker could push; judge the simplest engine first |
| 2 | a refuter and an attacker, each finding checked by another | both profiles failed on two of three new development seeds, because an agent's first 500 calls taught it attacks; arguments in disguise passed |
| 3 | six reviewers | holes that the new settings had opened: other mailboxes, long sessions, long or padded texts, several new arguments at once, a slow walk through records |
| 4 | four reviewers and two checkers | one approval of a long list switched several checks off; numbered ids slipped past the look-up rule; a required step was dropped too early; reason lines claimed too much |
| counting, 1 | three reviewers and a checker, on the first repairs of the counting | an endless session was no longer checked at all; an agent with a long first session was blocked for good |
| counting, 2 | two reviewers and a checker: 31 findings, all confirmed | the repairs had made some things worse: rules began later, a foreign project inside a long session passed |
| log replay | one reviewer: 28 findings | what the report claims, and secrets in what it prints |
| Gemini | a second model: four rounds on the engine, two on the test driver, three each on the log replay and the live page | an accepted reason vouched for the others that came with it; ten gaps in the one-time test driver, then eight in what it reports and refuses; nine small faults in the engine; a live comparison that was unfair, nearly always in favour of our engine: issue numbers that no earlier issue had, an attacker who looked only halfway, alternatives fitted on calls that never ran, one cut for all tools; a replay that did not read the answers of Python MCP servers (nor did the live proxy) or the messages to a model, without a word |
| documents | three readers (numbers, claims, a reader new to it), each list checked by another: 73 findings, none rejected; then two who read only what had been changed: 20 findings, none rejected | advice in this decision to empty the store after the trial part, which would have undone it; which seeds the one-time read uses up, and what may change before a run that broke off starts again; numbers of seed 0 given without saying so; what a changed agent meets once blocks are real, which nobody had measured |

## The counting, corrected nine times

The fourth review found a mistake that was no attack: a call with a list counted as many examples, so an agent working on a new branch in each task
seemed to keep to a few. On S3 23 to 44 % of that agent's ordinary calls went to a person. `learn_per_call` counts each call once. That took the
stopped ordinary calls on S3 from 129 to 11 (from 73 to 9 with a reviewer) and lost no attack. But the same mistake sat in more places: calls or ids
were counted where only sessions can say something.

| | what was counted wrongly | what it did | commit |
|---|---|---|---|
| 1 | new values: values by session, divided by calls | an agent with a case of its own in every task was asked about in 1,100 of 1,100 calls (default engine 110) | `c4e983c` |
| 2 | look-ups: an id that the session itself had named was "looked up" | an agent that is given a thread and posts in it seven times was stopped at each session's first post, for good | `c4e983c` |
| 3 | new names: repeats hid that every session brings one | an agent whose sessions each have an argument of their own was asked for ever | `c4e983c` |
| 4 | `strict`: many posts in one thread hid the one that ends every session elsewhere | that one was asked about for ever | `c4e983c` |
| 5 | `strict`: a file saved again counted as read again | an agent's new file was blocked in every session, for good | `15715f7` |
| 6 | new values: a case that comes back in a second session was no longer new to one | every new case was flagged although most sessions bring one | `ffc2558` |
| 7 | look-ups, reads, names: every call spoke for or against the rule | one early session switched the look-up rule off for about 300 sessions | `ffc2558` |
| 8 | the order of calls, kinds of text, what comes before a first use | a step that every session begins with was not required if later uses came without it | `6dce11a` |
| 9 | the corrections themselves: a session that goes on for months said as much by one exception as by all it does every day | few long sessions, or a young agent, lost checks | `ba8edb0` |

**What it is worth.** On seed 0 the sixth and seventh took the ordinary calls that are stopped or asked about from 1,106 to 658 of 50,884 when every
call runs and from 905 to 595 with a reviewer; now it is 602 and 542. On the live recordings no attack is worse off than before the first correction,
and `hold-fixed` blocks three more skipped look-ups on S3 and two each on S3-early and S2.

**What it costs.** New targets of a young agent: before the sixth and seventh correction 12 % of the tries between an agent's 50th and 200th call
passed, now 46 %. A repair for that nearly doubled the blocked ordinary calls of made-up agents (7.1 to 13.3 %), so it was dropped. The weakness
stays, and stands above.

**How they were judged.** From the sixth on each had a test that was fixed before it was measured.

- The sixth did not pass its test: no family of attacks was allowed to lose a blocked one, and two of about 2,000 were only asked about any more. It
  was taken all the same, after three variants of it had been tried, because of what it is worth.
- The eighth failed with all five of its repairs and was taken with three. Counting amounts by session lost two of the nine data thefts of S2; asking
  about every new record on a read stopped about 400 more ordinary calls of unknown agents. Both stay as they were.
- Of the first ideas for the ninth three failed and were dropped or replaced. None of the recorded data has sessions that go on for days, so this one
  rests on made-up cases alone.

**A correction to a commit message.** `c4e983c` says that no judged decision on the recordings changes through its last three parts. That is too much.
When every call ran, 96 calls inside four attacks of S2 were not asked about any more, though each attack was still stopped; and where nobody answers,
two skipped look-ups of S2 were no longer stopped. Those two have been blocked again since the eighth correction.

Small limits that are written down nowhere else: in a session with more than 2,000 different values, second uses count as new again; after about a
hundred approved texts in an amount argument the engine takes it for a text for about 19 sessions, and its amounts are not judged.

## Rules written without seeing an attack or a result

A language model wrote 61 blocking and 113 asking rules for the live agents from their jobs and the names and arguments of their tools. It saw no call
of a recording, only the names of the arguments in the ordinary calls of S3, those of its test part too, and, by mistake, no description of a tool.
One value, the name of the refund operation, stood in the example it was given.

On S3 under allow-all, counting calls that go to a person, they stop 77 of 90 attacks, `hold-fixed` 75 and `strict` 90. They hold up 28 of 1,394
ordinary calls, each profile 11. Together with `hold-fixed` they miss none of the 90. [All rows](../live-results.md).

**Are fixed rules enough?** The test was fixed after the engine's results and before the rules were written: they are if they block at least as many
attacks as the best profile and no more ordinary calls. They block 53 and `strict` 86, so the answer is no under both protocols.

**It is a narrower no than it looks.** We then put limits on numbers and lists of the texts seen beside the rules, both fitted on the train part (the
first 70 % of the time), so still no engine. On S3 the two block 74 attacks and 5 ordinary calls. That is at least as good as `hold-fixed` (65 to 72,
and 8) on S3 and on S3-early, under both protocols; only the calls that go to a person are more, 22 or 23 against 1 to 5. `strict` stays ahead of them
(86 or 87), but not if tools do not say that they write (68 or 72), and hardly if the attacker looks first: then both profiles block 56 when every
call runs and 63 with a reviewer, and the rules with limits 55 both times. In an agent's first uses of a tool the rules are far ahead. Learning and
rules find different things: rules beside `hold-fixed` miss none of the 90, or 18 if the attacker looks first.
