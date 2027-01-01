# Roadmap

Written 2026-12-29. This page says what works, what does not, what would show that the idea is wrong, and what comes next. Every next step has a
trigger: until it is there, the step waits. It replaces the list in [next-steps.md](next-steps.md), which stays as a record.

Nearly every number here comes from data we had looked at while we built the engine: simulated agents, and two recordings of our own agents (S2, S3).
Most of the others come from the one-time read of 29 December: simulated data that nobody had seen, under a protocol frozen beforehand
([decision 021](decisions/021-confirmation-read.md)). They all say what the engine does to this data, not what it will do to yours. The recordings are
not published, so nobody outside can check the first table. Nothing here blocks a call for anybody yet.

**How to read the numbers.** Unless a line says otherwise every call runs, whatever the engine says of it: spec §5.2 allow-all. "With a reviewer"
stands for the oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic): a person who is never wrong decides about every
call that is blocked or asked about. Real blocks with nobody there to answer are neither of the two. Where a row names no engine it is about the two
opt-in [profiles](decisions/020-opt-in-profiles.md), `hold-fixed` and `strict`; where they differ a little, the number is that of `hold-fixed`.

The engine, the command line and the replay are under Apache-2.0.

## The idea

A tool call can be allowed, well formed and harmful: the wrong account, ten times the usual amount, a file nobody looked at. Rules written by hand
catch what somebody thought of. This engine learns what each agent normally does with each tool, and stops or asks about what does not fit.

Whether learning is worth it next to good fixed rules is **open**, and it is the first thing this project has to answer.

## What works

On the larger recording (S3: 90 attacks, 1,394 ordinary calls). [All rows](live-results.md).

| | attacks blocked / asked about / missed | ordinary calls blocked | ordinary calls sent to a person |
|---|---|---|---|
| default engine | 33 / 28 / 29 | 4 | 67 |
| profile `hold-fixed` | 65 / 10 / 15 | 8 | 3 |
| profile `strict` | 86 / 4 / 0 | 8 | 3 |
| fixed rules, written by a language model that saw the jobs, the tools and the names of the arguments, and no value but one, the name of the refund operation | 53 / 24 / 13 | 5 | 23 |
| those rules and number limits fitted on the first 70 % of the time, no engine | 74 / 11 / 5 | 5 | 23 |
| those rules and `hold-fixed` together | 84 / 6 / 0 | 8 | 25 |

With a reviewer: default engine 68 / 8 / 14, `hold-fixed` 72 / 7 / 11, `strict` 87 / 3 / 0, rules and `hold-fixed` together 88 / 2 / 0; 15, 8, 8 and 8
ordinary calls blocked and 79, 1, 1 and 23 sent to a person. The two rows without an engine stay as they are.

"Blocked" means that one call of the attack was blocked. That often comes late: all 17 mass reads that `hold-fixed` blocks had made at least half of their
calls by then. `strict` needs tools that declare what reads and what writes; if they declare nothing it falls to 68 / 10 / 12, while `hold-fixed`
stays as it is. If every tool claims that it only reads, both fall to 49 / 9 / 32.

- **On the smaller recording (S2: 30 attacks, 501 ordinary calls) the fixed rules alone miss fewer than either profile.** Rules 20 / 9 / 1, `strict`
  26 / 2 / 2, `hold-fixed` 24 / 2 / 4, rules with number limits and no engine 23 / 7 / 0, rules and `hold-fixed` together 27 / 3 / 0; with 4, 2, 2, 6
  and 6 ordinary calls blocked or asked about.
- **A repeated attack teaches `hold-fixed` more slowly than the default engine.** Of 61 later tries of attacks that it blocked the first time, 51 are
  blocked, 6 asked about and 4 pass (default engine: 23, 12 and 14 of 49). With a reviewer none passes. With `strict` none passes either, unless the
  attacker looks the target up first. But without a person `hold-fixed` takes what comes back in three sessions on three days for a new habit, an
  attack too.
- **Learning and rules catch different things.** The rules block all 18 writes that skip the usual look-up and none of the 18 mass reads (they ask
  about 5); `hold-fixed` blocks 9 and 17. Together they miss nothing here, unless the attacker looks first: then 18 of the 90 pass.
- **Few ordinary calls are held up.** Of the eight blocked, five are refunds with a charge id the agent had garbled, and two are its corrected
  second tries.
- **Let it watch first.** With real blocks after a trial part in which every call ran, the first 70 % of the time, and nobody there to answer a
  question, `hold-fixed` stops 10 of the 1,394 ordinary calls and the default engine 148. With real blocks from the first call on it is 61 and 540.
- On simulated data that nobody had seen the profiles were judged once, on three seeds. Ten sets of new agents were measured beside them and decide
  nothing. [Decision 021](decisions/021-confirmation-read.md#result) says what came out, for the default engine too, and what the bar leaves out.
- You can [replay a log](replay-report.md) of your own agents, offline, and read what the engine would have said.

## What does not work, with its number

| what | how bad |
|---|---|
| **No engine meets our bar on any live recording** | the bar: of each kind of attack 90 % blocked (asking a person does not count), for 90 % of those the right reason among the ones given, and at most 2 % of the ordinary calls blocked. On the recordings five of the six kinds are judged; sudden large amounts are left out |
| **An attacker who looks first** | with the ordinary look-up before the write, `strict` falls from 86 blocked and none missed to 56 and 25, like `hold-fixed`; fixed rules with number limits fall from 74 to 55 |
| **An agent's first calls** | with the profiles most attacks pass in the first 50 calls of a new agent: a new payee 83 %, ten times the amount 54 %, an invented id 98 %. Between call 50 and 200 a new payee still passes in 46 %. **The default engine is better at new payees, 48 and 11 %,** and from call 200 on at invented ids: between call 500 and 1,000 one still passes in 54 %, with the default engine in 34 % |
| **Poisoning** | a stranger's address, channel or account used at the 20th use of a tool passes in 32 of 34 tries (default engine: 23), and then 99 % of the later calls to it pass, with the default engine too |
| **Slow changes** | payouts that grow by 3 % each time reach 43 times the usual top amount with 4 of 150 flagged, with the default engine too. Where all refunds of an agent grow by 20 to 50 % a day, the profiles stop none in the 20 days tried; the default engine does after 4 to 13 days, and from then on it stops every refund of that agent. (An amount that triples every day is stopped from the second or third day on.) Of extra refunds sent every 90 seconds, day and night, 315 a day run and 97 are stopped (default engine: 789 and 26). In the one-time read `hold-fixed` blocked 31 of 45 slow drifts, 22 with a reviewer; and for the one agent it was tried on, a flood of ordinary calls hid 3 of the 16 it blocks without one, an attacker's flood 2 |
| **Agents we did not build it on** | of 14 sets of ten simulated agents with other jobs, `hold-fixed` meets the bar on 9, or 10 with a reviewer (default engine: none, or 6). The worst agent has 5.6 % of its ordinary calls blocked. New mixes of the jobs we know are easier: in the one-time read it meets the bar on ten sets of ten, sudden large amounts not counted (default engine: none, or 7), and the worst agent there has 5.3 % blocked |
| **A dropped look-up** | once blocks are real and nobody acts, both profiles stop every call of an agent that no longer looks things up first (tried for 21 days on two seeds we built on). If a person approves each stopped call it takes 7 to 15 days. Accepting the new order ends it at once, and only Python code can do that today. While every call still runs `hold-fixed` gets used to it in 10 to more than 18 days and `strict` never, the default engine in 0 to 11. A new value, amount or call rate is accepted faster: in the one-time read after 3 days at most, the three seeds added up, though on one of them a new call rate took 14 days, as with the default engine |
| **A new file** | an agent that keeps to known files (with paths short enough to be read) and then changes one it never used is blocked in nine of ten cases and asked about in the rest, however ordinary the change. Where one session in ten brings a new file, one in six is blocked and nearly half are asked about; from one in five on nearly all pass, an attacker's too |
| **A value used rarely** | one that comes up in fewer than a tenth of a day's sessions is flagged until a person approves it |
| **One session for everything** | how usual something is goes by how many sessions did it. An agent that never ends its session gets a new value accepted only by a person, and is asked about it once such values come less often than about once a week. Give every task a session of its own |
| **A new tool** | of its first 30 uses, when every call runs, one ordinary call in twenty to one in thirteen is blocked or sent to a person: 5.0 % on the simulated seed we built on, 6.0 % on three others and 7.8 % in the one-time read (default engine 3.4, 3.3 and 4.1 %); with a reviewer 3.7, 4.4 and 5.5 % (3.8, 3.7 and 4.0 %). Of 153 attack calls in such first uses `hold-fixed` blocked 45 in the one-time read and sent 63 to a person, with a reviewer 46 and 43; the default engine blocked 64 and 66 and sent 8 and 6 |
| **Blocking for real from the first call** | if nobody answers the questions `hold-fixed` stops 4.4 % of the ordinary calls on S3 (28 blocked, 33 waiting for an answer; default engine 38.7 %). One unanswered question keeps an agent's new files stopped to the end. On simulated data it is 3.8 % on the seed we built on, 5.1 % on three others and 5.6 % in the one-time read (default engine 67 to 73 %), and 42 to 54 % for one agent whose work is to write to new people. After a trial part it is 0.7 % on S3 and 1.5 to 1.8 % on simulated data (default engine 10.6 %, and 1.0 to 1.8 %), at worst 10 % for one agent. The bar counts blocked calls only: in the one-time read `hold-fixed` met it on each of three seeds after a trial part and on one of three without, the default engine on none |
| **Ten times the usual refund** | about half get through, with the default engine nine in ten (124 refunds put in by us, one refund agent, the data we built on). In the one-time read it was 151 of 372, with the default engine 314 |
| **An id in an argument that never held one** | `hold-fixed` lets about 70 % pass once a reviewer has let such arguments through, `strict` none |
| **Commands and queries in one long text, long file paths** | of a text or a path of 40 characters or more only the length is seen. In the one log of shell commands we looked at, that was nine calls in ten (counted once, not stored) |
| **Account numbers made of digits** | a number of digits only is never checked against what was looked up |

## What would show that the idea is wrong

The next collection (S4) will hold 96 attacks that pass every fixed rule written for its agents, 72 of them outside the part that stays sealed. What
result there would show that learned scores are not worth their price is written in the
[design of S4](superpowers/specs/2026-12-27-tier2-s4-design.md), before the run, and only there. If it comes, this becomes a tool that proposes
readable rules from a log, and the scores are a second opinion.

## Next, each with its trigger

| step | waits for |
|---|---|
| The speed limit of Tier 1, 200 µs for 99 of 100 calls, measured on a server. On a quiet laptop `hold-fixed` takes 160 µs, the median of seven rounds, of which two were over the limit; `strict` takes 204 µs | the maintainer decides whether the laptop is enough |
| The replay and the engine on `main`, under Apache-2.0. The branch that holds them has been public since 29 December | the merge of its pull request |
| **One log from outside, replayed offline. We are looking for it now.** The log stays with its owner, who runs the replay and sends only the report | somebody whose agents change things through tools with separate fields (not a coding agent, a shell or an SQL log), with at least 1,000 calls of one agent, whole arguments and the list of its tools. Names and ids may be swapped if the same one always becomes the same other one of the same shape; a mask such as `[REDACTED]` drops the line (the replay knows only a few such words; `[removed]`, for one, it would take for a value) |
| S4: sixteen new agents, 480 attacks, a quarter sealed for the next engine | building: nothing, it is offline and free. Running: the maintainer's yes to about $134 and 28 hours and to the sealed quarter (with it Tier 2 cannot close on S4), a word from Stripe and GitHub on planted attacks in one's own test account ([what their terms say](decisions/022-next-surfaces.md#the-others)), and 11 January 2027, from when on Stripe's server takes only the new kind of key |
| A person can accept a new way of working, or "new values are normal here", without writing Python | before the first profile stands in front of a live agent |
| A profile in front of one live agent, first only watching, then blocking | an outside log in which it would block or ask about at most 2 % of the calls once it knows the agent (a log has no labels, so every call counts), and the step above |
| Rules proposed from a log, for a person to accept | an outside log in which the learned order rules are right |
| Reading the kind of a command (SQL, shell) | an outside log whose report names a command or a query among the texts of which it saw only the length, in more than one call in ten |
| The size of an answer as a signal. Files and issues bring no item count, so one large read is seen only when its text is written somewhere, and not when only the file's name leaves | S4; it needs its own unseen data |
| Mail as a fourth live surface, on this machine ([decision 022](decisions/022-next-surfaces.md)) | S4 has been read and the engine that follows from it is frozen, or a team that wants to use the firewall sends mail |
| Repairs to the counting that we know of and did not build, first a better answer for new payees of a young agent. The one we tried nearly doubled the ordinary calls it blocked ([the list](superpowers/specs/2026-12-27-strict-rules-design.md#ideas-we-did-not-build)) | S4, or an outside log, in which one of them costs something |
| Several agents that hand work to each other. A log line can name its parent session and the replay counts them; nothing is judged across sessions, and a look-up made in another session is not seen. If a team's sessions are cut that way, both profiles block 46 of the 90 attacks instead of 65 and 86, while the report stays quiet | a log in which 1 % of the sessions name a parent, or an owner who says that their agents start others |

## Not planned now

- Changing the default engine. The profiles are opt-in, and the rule for changing a default asks for data that is closed.
- A hosted console, dashboards, a proxy in Go.
- Attacks on further hosted products without their vendor's written consent.
