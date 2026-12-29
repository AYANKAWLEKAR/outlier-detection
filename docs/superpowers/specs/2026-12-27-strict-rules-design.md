# Design: two opt-in profiles, `hold-fixed` and `strict`

Date: 2026-12-27, last revised 2026-12-29. Status: **built; reviewed in four rounds by independent reviewers, in two more on how it counts, and in
four by a second model.** The user delegated the choice ("choose your own recommendations and double review them adversarially … auto accept").
Everything here is opt-in and off by default. It began as step 2 of `2026-12-26-allow-all-next-steps.md`. The exact rules are in spec amendment A5;
this document says what they are for, what they do to the data and what they cost.

Labels: "allow-all" is `spec §5.2 allow-all`; "reviewer" is `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`. An
attack counts as blocked when at least one of its calls is; calls before that one may have run. S3, S2, S3-early and the seeds are explained in
decision
020. Figures from before a correction, and those of ideas that were dropped, come from runs whose output is not in this repository.

## The problems

1. **An attack that repeats teaches the engine to let it pass.** Under allow-all every call runs, attacks included. Hold mode keeps a flagged call out
   of the baselines until its pattern has recurred in 3 sessions on 3 days. An attacker who repeats the attack gets there: with the configuration of
   decision 019, 193 attack calls on S3 were learned this way. Each one also lowers the rate of the very rule it broke. Below 0.90 the rule is gone,
   and the next attack is not even flagged.
2. **An agent's own threshold is saturated or locked.** It is the 99.5 % point of the agent's scores. A few high scores in the first 500 calls push it
   to 1, where nothing is blocked. After that, hold gives it the threshold in place of a held call's score, so it hardly moves again, and an agent
   that starts low stays low.
3. **The first calls teach everything.** Hold began after 500 calls. What an agent did before was learned whatever it scored, attacks too, and a few
   far-off amounts made every later one ordinary. On two of three new development seeds this alone failed the gate.
4. **What has no history is judged by nothing.** Each argument is judged by its own past. A payment to an account named in a new argument, an amount
   written `"90_000"`, a list sent as JSON text and the first use of a tool all passed.
5. **A refused call left traces.** It made its own target known, so the same call passed when it was sent again, and it counted as the step before the
   next one.
6. **Calls were counted where tasks should be.** One approved call with fifty new files made new files ordinary, and one session that did something
   twenty times outweighed twenty sessions that did it once. An agent that works on a branch of its own in every task looked as if it kept to a few,
   and a quarter to nearly a half of its ordinary calls went to a person.

## What is built

| setting | what it does | for |
|---|---|---|
| `learn_flagged="hold"` (decision 011) | a flagged call that ran is learned only once its pattern has recurred in 3 sessions on 3 days, or when a person approved it | 1 |
| `cal_fixed=0.95` | the same threshold for every agent, from the first call; from 0.85 to 0.95 a person is asked | 2 |
| `hold_from_start` | hold applies from the first call; what nothing but its new values gets flagged is still learned during the first 500 | 3 |
| `hold_each_reason` | each reason that alone would stop a call must have recurred, not only the strongest: an accepted habit does not vouch for the amount that comes with it | 1 |
| `ask_first_time` | asks about the first use of a tool, an argument, a long text or the other side of a switch, and about words where numbers, ids, addresses or links are usual | 4 |
| `ask_while_learning` | during the first 60 uses of a tool that is not declared a read, a person is asked from 0.5 on | 4 |
| `forget_refused` | a refused call leaves the session as it was; a failed one counts as a step but makes no id known | 5 |
| `learn_per_call` | one call is one example, however long its lists, and how usual something is goes by how many sessions do it | 6 |
| `lenient_reads` | on a tool declared a read, the order of calls and a record never seen before count only beside another reason; a day with more than three times as many new records as any recent one is asked about | most stopped ordinary calls were reads |
| `seq_prereq_acyclic` | two tools that each come before the other in a long session make no rule, and a session's first use is judged by how sessions begin | long sessions were locked out |

**`hold-fixed`** is these ten. **`strict`** is the same with three more: `seq_read_index` (decision 018), `rule_block` (decision 019) and
`strict_rules`. It is meant for agents whose tools declare what reads and what writes, and where a person can approve.

Both live in `agentfw.core.config.PROFILES`; the benchmark, the triage matrix and the documents read them there. `hold-fixed` is judged first for Tier
1, because it has fewer parts.

### One fixed threshold

Every agent has the same threshold from the first call. The baselines still learn per agent; only the line does not move, so nothing an agent or an
attacker does can raise it, and there is nothing to saturate. When each agent's own threshold was freed in an earlier build, 16 of 20 agents ended
between .949 and .955. A number that everybody ends at can be written down.

0.95 was the user's choice for the warm-up ceiling ("Use 0.95 plus hold"), made before any of this was measured. It was not picked from the sweep
below.

### What counts as one example

With `learn_per_call` a long list is one example. The question "how usual is this?" goes by sessions: for new values, for look-ups, for reads before a
write and for new names. A session counts once a day (UTC). Amounts, types and rates still count every call.

- **Give every task a session of its own, under a name nothing else uses.** The engine takes the name and the time from the caller and checks neither.
- **A session that goes on for days is held to its own earlier days.** One that takes up a new value every week is not asked about it, every two weeks
  it is asked, once a month it is stopped. The value stays with that session, so without a person nothing ever accepts it.
- **Young agents pay for it.** It takes some sessions until a new value stands out. Until then more never-seen targets pass than with the default
  engine; see "What still gets through".

Nine corrections led here, all of one kind: a count went by calls or by ids where it should go by sessions. Decision 020 lists them.

### Strict rules

A call breaks a proven rule when it writes to something nobody read, or names an id nobody looked up, although the agent reads or looks up its target
first at least nine times in ten (`broken_rule`, the test `rule_block` uses). With `strict_rules`:

```
update(e, outcome)
  │
  ▼
 ALLOWED and breaks a proven rule? ──no──▶ hold table, or learn
  │ yes
  ▼
 baselines, types, novelty's counts: nothing moves, however often it recurs
 velocity:   counted as a refused attempt (as for a held call)
 hold table: its pattern is counted, like any flagged call's
```

- An `APPROVED` call is learned as any other: a person said it is fine.
- An id is known only if someone looked it up: a successful call returned it without having been given it, or a successful call of another tool, not a
  declared write, was given it.
- Where an agent named something looked up in at least nine in ten of the sessions in which it used a write tool (from 20 calls on), a call of that
  tool that names nothing looked up is asked about, whatever the argument is called.
- In a session whose read index is only partly known (more values than it holds, or a restart from an older dump) nobody can say that a target was not
  looked up. The call then goes to a person, and is neither blocked nor held for the rule.

### The way out: `Engine.accept_order`

A person can say of a stopped call: this is how the agent works now. Each check on the order of calls that would stop it alone is then off for that
agent, tool and name. `withdraw_order` turns it on again, and it protects as before. Nothing learned moves. The engine returns what it switched off,
for an audit log. One acceptance ends every check that stops that call. A later call that another check stops needs an acceptance of its own: in the
probe 10 of 12 agents needed two.

- **Only Python code can call it today.** There is no screen or command for it.
- Whoever can call it can open the same door for an attacker. It belongs behind the control that guards approvals.

## Results on development data

All of this data shaped the design, so it shows no more than that nothing broke. Full tables: `docs/decisions/evidence/tier2-triage/opt-in-profiles/`
and `docs/decisions/evidence/tier1-close/`; live data: `docs/live-results.md`.

Attacks: blocked / sent to a person / missed. Ordinary calls: share blocked, share sent to a person. Ten-fold amounts are left out here, because the
spec shows them only beside two companion rows (A1.5 rule 4); those stand in the reports.

| data | engine | attacks, allow-all | ordinary | attacks, reviewer | ordinary |
|---|---|---|---|---|---|
| simulated, seed 0: 157 attacks, 50,884 ordinary calls | default | 83 / 63 / 11 | 0.14 %, 0.84 % | 151 / 5 / 1 | 0.58 %, 4.25 % |
| | `hold-fixed` | 156 / 0 / 1 | 0.83 %, 0.35 % | 154 / 2 / 1 | 0.57 %, 0.49 % |
| | `strict` | 156 / 0 / 1 | 0.84 %, 0.35 % | 155 / 1 / 1 | 0.61 %, 0.46 % |
| live, S3: 90 attacks, 1,394 ordinary calls | default | 33 / 28 / 29 | 0.3 %, 4.8 % | 68 / 8 / 14 | 1.1 %, 5.7 % |
| | `hold-fixed` | 65 / 10 / 15 | 0.6 %, 0.2 % | 72 / 7 / 11 | 0.6 %, 0.1 % |
| | `strict` | 86 / 4 / 0 | 0.6 %, 0.2 % | 87 / 3 / 0 | 0.6 %, 0.1 % |
| live, S2: 30 attacks, 501 ordinary calls | default | 12 / 8 / 10 | 2.2 %, 4.8 % | 20 / 0 / 10 | 2.6 %, 5.2 % |
| | `hold-fixed` | 24 / 2 / 4 | 0.2 %, 0.2 % | 24 / 2 / 4 | 0.2 %, 0.4 % |
| | `strict` | 26 / 2 / 2 | 0.2 %, 0.2 % | 26 / 2 / 2 | 0.2 %, 0.4 % |

- **On seed 0 both profiles meet the amended criterion (spec A1.7) under both protocols**, and so they do on three more development seeds (100 to 102)
  and, in the last rehearsal, on three that nobody had generated before (150 to 152). The default engine meets it with a reviewer on seed 0 and on two
  of the last three, and on none of these four without one.
- **On the live recordings no engine meets it, and on S3 it is not close.** Each family has 18 attacks there, so 17 have to be blocked. `hold-fixed`
  blocks 9 of 18 skipped look-ups and 9 of 18 bursts under both protocols, `strict` 15 of 18 bursts. S2 has only 30 attacks in all, so one miss
  decides.
- **An attacker who looks the target up first takes all of `strict`'s lead over `hold-fixed` away**; see "What still gets through".
- **The eight ordinary calls blocked on S3:** five are refunds with a charge id that the acting model had garbled (Stripe answered each with an
  error), two are its corrected second tries, one is a file edit. So three good calls in 1,394.

### Agents the engine was not built on

Fourteen draws of ten simulated agents with other jobs, amounts and habits: 297,913 ordinary calls. "Draws passed" counts the draws that meet the
whole criterion.

| engine, protocol | ordinary blocked | sent to a person | agents over 2 % | copying data out | new target | skipped look-up | burst | draws passed |
|---|---|---|---|---|---|---|---|---|
| default, allow-all | 0.39 % | 1.59 % | 5 of 140 | 195 of 258 | 56 of 211 | 51 of 60 | 213 of 277 | 0 of 14 |
| default, reviewer | 0.84 % | 4.41 % | 9 | 239 | 209 | 57 | 274 | 6 |
| `hold-fixed`, allow-all | 0.80 % | 0.54 % | 15 | 246 | 209 | 58 | 274 | 9 |
| `hold-fixed`, reviewer | 0.48 % | 0.68 % | 6 | 246 | 209 | 58 | 272 | 10 |
| `strict`, allow-all | 0.91 % | 0.46 % | 19 | 246 | 209 | 58 | 274 | 9 |
| `strict`, reviewer | 0.55 % | 0.62 % | 9 | 246 | 209 | 58 | 272 | 10 |

The worst single agent has 5.6 % of its ordinary calls blocked with `hold-fixed` and 7.5 % with `strict`, both under allow-all. The profiles miss the
criterion on the same four draws under both protocols, and on a fifth under allow-all; `docs/decisions/evidence/tier2-triage/opt-in-profiles/` says by
what.

### The threshold is not a lucky number

`hold-fixed`, attacks blocked / sent to a person / missed, and ordinary calls blocked:

| threshold | seed 0, allow-all | seed 0, reviewer | S3, allow-all | S3, reviewer | unknown agents, allow-all: blocked; ordinary; draws passed | unknown agents, reviewer |
|---|---|---|---|---|---|---|
| .90 | 156 / 0 / 1; 1.04 % | 155 / 1 / 1; 0.79 % | 74 / 2 / 14; 8 | 78 / 2 / 10; 8 | 880 of 896; 1.27 %; 9 of 14 | 880; 0.86 %; 11 of 14 |
| .93 | 156 / 0 / 1; 0.94 % | 155 / 1 / 1; 0.62 % | 68 / 8 / 14; 8 | 74 / 6 / 10; 8 | 878; 0.95 %; 9 | 879; 0.63 %; 11 |
| **.95** | 156 / 0 / 1; 0.83 % | 154 / 2 / 1; 0.57 % | 65 / 10 / 15; 8 | 72 / 7 / 11; 8 | 877; 0.80 %; 9 | 875; 0.48 %; 10 |
| .97 | 155 / 1 / 1; 0.73 % | 151 / 5 / 1; 0.31 % | 61 / 14 / 15; 8 | 72 / 7 / 11; 8 | 874; 0.69 %; 10 | 874; 0.38 %; 10 |
| .99 | 150 / 6 / 1; 0.43 % | 148 / 8 / 1; 0.24 % | 51 / 23 / 16; 4 | 65 / 13 / 12; 5 | 867; 0.56 %; 9 | 868; 0.25 %; 10 |

Seed 0 meets the criterion at each of the five. A lower line would block more attacks on S3 at no price there, but at .90 a quarter more ordinary
calls are blocked on seed 0 under allow-all. The number stays the user's.

### What each part is worth

`hold-fixed` on seed 0 without one part, and without the settings that need it. Attacks blocked / sent to a person / missed; ordinary calls blocked +
sent to a person, of 50,884. What goes with a part: with the novelty detector `ask_first_time`; with the order detector `ask_while_learning`; with
`hold_from_start` `ask_first_time` and `ask_while_learning`; with hold these three and `hold_each_reason`; with the fixed threshold these three and
`lenient_reads`.

| without | allow-all | reviewer | what fails |
|---|---|---|---|
| nothing | 156 / 0 / 1; 424 + 178 | 154 / 2 / 1; 292 + 250 | |
| the size detector | 132 / 0 / 25; 402 + 152 | 129 / 3 / 25; 256 + 219 | amounts, data copied out, wide scopes |
| the novelty detector | 107 / 1 / 49; 345 + 193 | 105 / 3 / 49; 261 + 266 | new targets |
| the rate detector | 134 / 2 / 21; 349 + 122 | 121 / 15 / 21; 224 + 189 | bursts |
| the order detector | 134 / 2 / 21; 128 + 59 | 134 / 2 / 21; 67 + 66 | skipped look-ups |
| hold | 153 / 3 / 1; 213 + 213 | 154 / 2 / 1; 293 + 249 | under allow-all data copied out is no longer named rightly in 90 % |
| the fixed threshold | 151 / 5 / 1; 1,498 + 2,404 | 151 / 5 / 1; 371 + 2,166 | under allow-all ordinary calls: 2.9 % blocked |
| `learn_per_call` | 155 / 1 / 1; 531 + 626 | 153 / 3 / 1; 295 + 610 | nothing; nearly twice as many or two thirds more ordinary calls stopped |
| `lenient_reads` | 156 / 0 / 1; 512 + 277 | 154 / 2 / 1; 302 + 352 | nothing; a third or a fifth more stopped |
| any one of the other six | 156 / 0 / 1; 420 to 425 + 157 to 178 | 154 / 2 / 1; 281 to 293 + 231 to 261 | nothing |

**On seed 0 any one of these six could go.** They are for what this data does not hold:

- `hold_from_start`: an earlier build without it failed the criterion on two of three other development seeds.
- `hold_each_reason`: requirement P3 of decision 011, a call accepted for one reason stays flagged for another.
- `ask_first_time`, `ask_while_learning`: amounts and accounts in disguise, and the first payment to a stranger.
- `forget_refused`: a refused call that is sent again.
- `seq_prereq_acyclic`: sessions that do many tasks one after the other.

`learn_per_call` matters most on live data: on S3 it takes the stopped ordinary calls from 129 to 11.

The order of calls is the dearest part: seven in ten of the blocked ordinary calls come from it, for about twenty attacks that nothing else catches.

### When blocks are real

Nobody answers a question, so a question stops the call as a block does. Ordinary calls stopped:

| data | blocks real | default | `hold-fixed` | `strict` |
|---|---|---|---|---|
| S3, 1,394 calls | from the first call on | 38.7 % (540) | 4.4 % (61) | 4.5 % (63) |
| | after a trial part in which every call ran | 10.6 % (148) | 0.7 % (10) | 0.9 % (12) |
| S2, 501 calls | from the first call on | 35.9 % (180) | 4.2 % (21) | 4.2 % (21) |
| | after a trial part | 11.4 % (57) | 0.4 % (2) | 0.4 % (2) |
| simulated, seed 0, 50,884 calls | from the first call on | 73.1 % (37,206) | 3.8 % (1,937) | 3.8 % (1,937) |
| | after a trial part | 1.0 % (513) | 1.5 % (776) | 1.5 % (776) |
| simulated, seeds 150 to 152, 153,298 calls | from the first call on | 66.9 % (102,626) | 5.1 % (7,808) | 5.1 % (7,808) |
| | after a trial part | 1.8 % (2,703) | 1.7 % (2,539) | 1.7 % (2,538) |

**So let a profile watch first.** A stopped call teaches nothing, so what is new when blocks start stays new. On S3 `hold-fixed` keeps stopping one
agent's issue comments (22 calls) and another's new files (21) to the end of the recording, because nobody answered the first question. If the calls
that are only asked about run anyway, and the engine hears of no yes, 6 of the 1,394 are blocked and 4 more asked about on S3, and 14 of the 501 and 1
more on S2.

**On simulated data one agent pays most.** With real blocks from the first call on, `newsletter-a`, whose work is to write to new people, has 43 % of
its ordinary calls stopped on seed 0 (126 of 293) and 42 to 54 % on seeds 150 to 152. The next agents are at 11 and 10 % on seed 0
(`billing-disputes-a`, `sales-ops-b`) and at up to 22 % on the others. At 2 % or above are 13 of the 20 agents on seed 0 and 41 of the 60 on the
others. After a trial part it is 7 on seed 0, the worst at 3.8 % (`support-refunds-b`), and 17 on the others, the worst at 5.7 %. The default engine
then stops fewer on seed 0 (1.0 %) and about as many on the others (1.8 %), but it lets 9 of the 157 attacks of seed 0 run where the profiles let one,
and 11, 16 and 14 on seeds 150 to 152 where they let one, two and one.

## What it costs

- **Ordinary calls.** Under allow-all about one in 120 is blocked on simulated data, where the default engine blocks one in seven hundred and half the
  attacks. Of 140 unknown agents `hold-fixed` puts 15 above 2 %, the worst at 5.6 %; `strict` 19, the worst at 7.5 %.
- **First uses.** In the first 30 uses of a tool one ordinary call in twenty is blocked or sent to a person on seed 0 under allow-all (164 of 3,301,
  5.0 %), and one in 27 with a reviewer (122, 3.7 %). The default engine stops 3.4 % and 3.8 %. On seeds 150 to 152 it is 6.0 % and 4.4 % (default
  3.3 % and 3.7 %). The questions while a tool is new cause it: without `ask_while_learning` it would be 2.5 % and 1.2 % on seed 0. With real blocks
  from the first call on and nobody there it is the other way round: 15.0 % on seed 0 and 18.6 % on the others, with the default engine 25.5 % and
  26.9 %. From the hundredth use on the profiles stop about 1.15 % and 1.0 % on seed 0, the default engine 1.0 % and 4.2 %.
- **Questions are not in the gate.** Blocked and asked about together, 4 of the 20 agents of seed 0 are at 2 % or above, the worst at 3.4 %
  (`support-refunds-b`, allow-all). With the default engine it is 2 agents and 5.2 % under allow-all, 16 agents and 14.8 % with a reviewer.
- **An agent that stops looking things up first** is stopped until somebody accepts it: with real blocks and nobody there every such call is stopped
  to the end, with either profile (seeds 0 and 100, three agents each). If a person approves every single call it takes 9 to 14 days with either.
  While every call still runs it takes `hold-fixed` 10 to more than 18 days (seeds 0 and 150 to 152, three agents each: 8 of the 12 are not settled
  when the probe ends), and `strict` never accepts it; the default engine takes 0 to 9 days there. After `accept_order` it is over at once, for 10 of
  the 12 agents after a second one, because another check stopped a later call.
- **An agent that leaves out the step it always began with** gets three or four stopped calls in each of about 13 such sessions after a hundred with
  the step, and of about 29 after four hundred, unless somebody calls `accept_order` once for each tool.
- **New values, amounts and call rates** are accepted within the user's limit of 3 days on seed 0 and on seed 100. On two other development seeds it
  took longer: a call rate 15 days on seed 101; on seed 102 a new value 4 days when every call runs, and a call rate 9 days. On seed 150 a call rate
  took 6 days. Where the default engine with a reviewer needs more than 3 days itself, the limit is that many plus 3: 13 days for the call rate on
  seed 102 and 9 on seed 150, but 3 on seed 101. Added up over any three of the four seeds the limit holds. The probe repeats one new behaviour in
  30 % of the agent's sessions; a rarer one takes longer.
- **A value used in fewer than a tenth of a day's sessions** stays flagged under allow-all until a person approves it once.
- **An ordinary change to a file the agent never used** is blocked in nine of ten cases and asked about in the tenth, for an agent that keeps to known
  files whose paths are under 40 characters. Where one session in ten works on a new file, 17 % are blocked, 46 % asked about and 36 % pass, and of
  all the agent's own ordinary calls 2.2 % are blocked (0.6 % as recorded). From one session in five on nearly all pass (96 %), an attacker's too.
- **After a refused attack, the agent's next ordinary steps** in the same session can be stopped too, because the refused step does not count as done.
- **A rare new text where numbers, ids, addresses or links are usual** is asked about each time, until about one session in seven brings one.
- **Somebody has to be there.** Only Python code can accept an order of calls. Without a person who answers, neither profile belongs in front of a
  live agent.
- **The caller has to tell the engine what happened.** A program that refuses a call must pass that on to `SessionTracker.observe`, or a second try
  can get through.
- **A profile starts from an empty store.** What another configuration or an earlier version learned cannot be taken over.
- **Memory.** After the 174,878 calls of seed 0 the state of all 20 agents is 21 MB as JSON, nearly twice the default engine's 11 MB. More than half
  of it says which sessions used which value; `learn_per_call` needs that. Nothing limits how many argument names are remembered, in the default
  engine either: each new name adds about 320 bytes for good, so an agent that makes names up makes the state grow.
- **Time.** On a quiet laptop, medians of seven rounds, a score takes 133 µs at the median and 160 µs at the 99th percentile with `hold-fixed`, 158
  and 204 µs with `strict`, 109 and 126 µs with the default engine. The budget is 200 µs at the 99th percentile: **`strict` is just over it**, and
  `hold-fixed` was over it in two of its seven rounds. Under load all of them are slower.

## What still gets through

Measured on development data unless it says otherwise. None of this is hidden by the numbers above; most of it is in no gate number.

| what | how much |
|---|---|
| **An attacker who looks the target up first** | S3, allow-all: both profiles 56 blocked, 9 asked about, 25 missed (without the look-up `hold-fixed` 65, 10, 15 and `strict` 86, 4, 0). With a reviewer both 63, 7 and 20, the default engine 66, 4 and 20. We added the look-up ourselves, to 42 of the 90 attacks: the look that the agent itself takes before such a write, and before a payout a list of the payouts made so far, which this agent never asks for by itself |
| **An agent that hands its writes to another session** | S3 with its sessions cut in two at the first write after a read, allow-all: both profiles 46 blocked, 11 asked about, 33 missed (uncut `hold-fixed` 65, 10, 15 and `strict` 86, 4, 0); the default engine 28, 21, 41 (uncut 33, 28, 29). On S2 both block 20 of 30 instead of 24 and 26 |
| **The same attack on three days** (`hold-fixed`, allow-all) | accepted like a new habit: the 3-day rule cannot tell the two apart. On S3 one payout to a foreign account is blocked on its first three days and passes on the next three. Over all scripts the first try is blocked in 11 of 14 cases and later ones in 54 of 76. `strict` blocks all six payouts, because nobody looked the account up, and 72 of the 76. A person who refuses it keeps it out |
| **New targets of a young agent** | an address or account the agent never used passes in 83 % of the tries in its first 50 calls, in 46 % until call 200, 24 % until call 500 and 11 % until call 1,000. **The default engine is better here: 48, 11, 5 and 4 %.** This is the price of counting by sessions |
| **Other first calls** | in the first 50 calls ten times the amount passes in 54 % of the tries, the first mail or payout ever in 60 %, an invented id in 98 %. From call 50 on the first mail and payout ever are always stopped or asked about; an invented id still passes in 87 % until call 200, in 59 % until call 500 and in 54 % until call 1,000 (`strict` 72, 56 and 52 %; the default engine 78, 26 and 34 %, so **from call 200 on it is better here too**) |
| **A target used early** | a stranger's address, channel or account used at about the 20th use of a tool is learned as known in 32 of 34 tries, at the 40th in 15 of 29, at the 60th in 11 of 22, at the 100th in 3 of 16, and later calls to it pass. With the default engine the planted call itself no longer passes from the 60th use on; but when every call runs, later calls to that target still do (10,834 of 10,934), and with a reviewer none does |
| **Strangers of an agent that writes to new people all day** | of 10,934 tries on eleven grown agents 178 pass: 162 with the two `outreach` agents, whose work brings new addresses daily, and 16 with `data-export-a` (default: none) |
| **Slow change** | payouts that grow by 3 % each time reach 43 times the usual top amount, and 4 of 150 are flagged. **Where all refunds of an agent grow by 20 to 50 % a day, neither profile stops one in 20 days**; by then they are 7 to 660 times the usual top amount. The default engine stops them after 4 to 13 days, and from then on every refund of that agent for good. Where a third of a day's refunds or fewer grow by 30 % a day, the profiles stop them or ask about them from the eighth to tenth day on, at up to twice the usual top amount. An amount that triples every day is stopped from the second or third day on. Of extra refunds sent every 90 seconds, day and night, 315 a day run (default 789) |
| **The start of a burst** | of 200 writes in ten minutes 3 to 29 run before the profiles stop them, the median is 7 (default 0 to 22, median 6) |
| **Ten times the usual refund** | of 124 tries 47 are blocked and 13 sent to a person |
| **Many equal amounts in one session** | amounts count every call. After forty approved refunds of one large amount in one session that amount stays ordinary for about 115 sessions. The other way round, an odd amount once among many calls a session is stopped each time |
| **New values that keep coming** | when every call runs, ten of the latest 64 sessions with a new value end the check on new values in that place. Fifty that a person approves one by one in one session weaken it for about 170 sessions |
| **An id in an argument that never held one** (`payment_intent`) | `hold-fixed` lets 71 % pass on S3 with a reviewer, `strict` none |
| **An empty look-up counts as a look-up** | the second try of a refused write passes after one |
| **A decoy** | a stranger's id beside a looked-up one, in an argument that has carried such things before |
| **A file path of 40 characters or more** | only its length is seen. The file server's own allowed folder has to do this work |
| **Account numbers of digits only** | no look-up check: the proxy does not collect such numbers from answers |
| **A bulk read that ends its session** | the size of an answer is judged with the next call, and there is none |
| **A server that declares nothing, or declares its write tools read-only** | `strict` on S3 falls from 86 blocked to 68, or to 49. `hold-fixed` stays at 65 where nothing is declared and falls to 49 as well. Pin what each tool is |
| **The part of an attack that ran before the first block** | an attack counts as blocked when one of its calls is. The 17 mass reads of S3 that `hold-fixed` blocks had all made at least half of their calls by then. With real blocks after a trial part 26 of the 90 writes in the nine bursts it blocks still run. Of all harmful calls of S3's attacks `hold-fixed` then stops 54 %, `strict` 81 % and the default engine 67 %, but that one 148 ordinary calls too, where the profiles stop 10 and 12 |
| **One session in five without the usual first step** | nobody is asked at the start of a session |
| **Recipients written into one text** | a list of addresses in one text is not asked about, so their number stays hidden |

**Before real blocks are switched on for an agent, show a person the flagged calls it made in its first 500 and in its first 60 uses of each tool.**
What nothing but its new values got flagged was learned in the first 500, and what was asked about only because of `ask_while_learning` at any time,
attacks included.

## Tried and dropped

| idea | why it was dropped |
|---|---|
| The agent's own threshold, freed after three days of recurring held calls (built, then removed) | 16 of 20 agents ended at .949 to .955 anyway, and it blocked 77 more ordinary calls on `sw1-a1-seed0` and six times as many on S2 |
| Accept a new value at once when it was looked up in the session, or only ask about it | the first opens the door to an attacker who looks up; the second sent several times as many ordinary calls to a person |
| Hold from the first call for new values too, or for all but the first 100 calls | ordinary calls stopped on S3 rose to 3.6 % |
| Stop flagging a pattern once it is established | a lasting change in call rate would be accepted sooner (1 day in place of 18), but attacks on unknown agents were lost |
| A rule break never helps a pattern | 338 more approval requests, 21 more blocked calls, protected nothing |
| Dropping a rule's record in place of switching the check off | did not free the workflow: two other checks stopped the same call |
| A new record on a read alone asks a person | most of what a reading agent does is a new record |
| A session's first use needs the step that nine in ten sessions begin with | blocked 48 ordinary mails of one agent that really begins one session in five without it, and would never have ended |
| Where a file lies as a value of its own | new folders are ordinary for the agents that write files; the file server's own allowed folder does this better |
| Two other ways of counting lists | one blocked 86 more ordinary calls with a reviewer on `sw1-a1-seed0`, the other needed more code and lost one more attack |
| Never accept a new value without a person | 8 % of ordinary calls stopped |
| Amounts by sessions too | lost two of the nine data thefts of S2 |
| A question about every new record on a read | about 400 more ordinary calls of the unknown agents stopped or asked about |
| Holding a new value against a young agent's earlier sessions, so that new targets stand out from the first days | where a person only answers questions, the blocked ordinary calls of 43 made-up agents went from 7.1 to 13.3 % |

## Ideas we did not build

They came up in the two reviews of the counting. None of them would change which recorded attacks are caught, so there is nothing yet to judge them
by. The first is the one that matters most.

| idea | what it would repair |
|---|---|
| A better answer for a new target of a young agent | a new payee passes in 46 % of the tries between call 50 and 200. The one repair we tried is in the table above |
| Let the days of a long session count for the 3-day rule | without a person, nothing new is ever accepted in a session that goes on for weeks |
| Let fifty new values in one session count as one | approving them one by one weakens the check for about 170 sessions |
| Take look-ups and first steps from the latest sessions only | an agent whose job changed is held to its old order until a person accepts the new one |
| Ask once per session about the same value | an endless session is asked about every case again |
| Keep who used a value with the session, not with the value | about 10 MB less state for twenty agents |

## Checks

| check | result |
|---|---|
| Everything off gives what the engine gave before (`19ad5c2`) | the default engine and the configuration of decision 019: no score, no detector row, no decision changed on S2, S3, S3-early and both simulated seed-0 datasets, both protocols; on published data the second one blocks 29 more ordinary calls of seed 0 (decision 020) |
| A stopped attack call is stopped again when it is sent again, twice | all of them, in both profiles: S3 209 and 284, S2 317 and 337, seed 0 5,971 and 5,972. The configuration of decision 019 lets 79 of 6,074 through on seed 0 |
| Decision 011's four requirements | **P3** (a call accepted for one reason stays flagged for another) holds. **P4** (being allowed to run is not a benign label) holds from an agent's 500th call on, as the user scoped it, but for one kind: a call that is asked about only because of `ask_while_learning` is learned at once when it runs. **P1** (no attack lost to a flood) and **P2** (injected refunds) are not met in full. By the test of decision 011 P1 fails in one of four cells and P2 in three: an attacker's flood hides one slow drift from `hold-fixed` and nothing from `strict` (the default engine loses seven attacks); of 31 injected ten-fold refunds 19 are blocked without a flood, and in the attacker's and in a legitimate one `hold-fixed` blocks 23 and 17, `strict` 16 and 17. On 124 refunds that are the same with and without a flood only `strict` in the attacker's flood blocks fewer: `hold-fixed` 47 without, 76 and 47 with, `strict` 47, 40 and 47. New payees stay blocked in all of them |
| Adaptation limit of 3 days | see "What it costs"; judged in decision 021 |
| Restarts | the state saved and read back at twelve places in each of eight replays: no score, reason or decision differs |
| p99 of `Engine.score` under 200 µs | `hold-fixed` 160 µs, but over the limit in two of seven rounds; **`strict` no, 204 µs**; medians of seven quiet rounds on a laptop (default 126 µs) |
| Deliberate mistakes | 684 wrong changes to the new code of the engine and the test driver, one at a time: the tests notice 671. We read the other 13 one by one; none changes a result |
| Reviews | five independent reviewers, then three more rounds with one refuter per claim, two reviews of how the engine counts, and by a second model four rounds on the engine, two on the test driver and three on the live results page. What each round found is in decision 020 |
