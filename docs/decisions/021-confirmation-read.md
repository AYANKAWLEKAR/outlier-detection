# 021: one read of fresh simulated data for the opt-in profiles

Date: 2026-12-29. Status: **protocol frozen, not run.** The read waits for the user's yes to the five points under "What needs a yes"; it departs from
decision 016 (the order of work) and from decision 011 (the 3-day rule). It costs under an hour of machine time and the data itself: seeds 4 to 6, and
14 to 23 for new agents, can never be read as fresh again. No default changes, whatever it finds.

Protocol: `docs/decisions/evidence/tier1-close/protocol.json`. Driver: `agentfw/bench/confirm.py`. Rehearsals:
`docs/decisions/evidence/tier1-close/README.md`. The profiles: `docs/decisions/020-opt-in-profiles.md`.

Words used here:

- **SW1** is this project's simulated data: twenty agents, 90 days a seed, with labelled attacks.
- Under `spec §5.2 allow-all` every call runs, whatever the engine says. In the
  `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)`, "with the reviewer" for short, a person who is never wrong
  decides about every call that the engine blocks or asks about: ordinary ones run, those of an attack do not. Both are always reported together.
- An attack counts as **blocked** when at least one of its calls is. One that is only sent to a person does not count, and calls before the blocked
  one may have run.
- **S3** is the larger of two recordings of four live agents at work in sandboxes (`docs/live-results.md`).

## The question

Does `hold-fixed` meet the amended Tier-1 criterion (spec A1.7) under both protocols on data nobody has seen? If so, does `strict`?

The data: SW1 seeds 4, 5 and 6, and ten sets of ten new agents (draws 14 to 23), generated after this commit and read once:

```bash
python -m agentfw.bench.confirm read --protocol docs/decisions/evidence/tier1-close/protocol.json --data <folder outside git> --fresh-seeds --read-once
```

## What decides

In this order. Nothing else decides anything.

1. **Is the data valid?** Each seed holds at least 50 of the spikes that count: amounts ten to a hundred times the usual (A1.4). If one does not,
   there is no verdict. The seeds are then spent, and no other seed takes their place without the user's yes.
2. **`hold-fixed`:** every one of its six cells (three seeds, both protocols) passes A1.7: in each of the six judged families (spikes, wide scopes,
   exfiltration, skipped steps, new targets, bursts) at least 90 % of the attacks are blocked, at least 90 % of those with the right detector among
   the reasons; and at most 2 % of the ordinary calls are blocked.
3. **`strict`:** the same, and only if `hold-fixed` passed 2 and kept 4.
4. **New ordinary behaviour (A6.3):** 3 days after an agent starts to use a new value, a new amount or a new call rate, those calls are not clearly
   more often flagged than its others (not significantly more than 5 percentage points above them). Where the default engine with the reviewer needs
   more than 3 days itself, the limit is that many days plus 3, at most 18; for the call rate that was 12 and 13 days in the rehearsals. Judged under
   both protocols, on the three seeds added up. In the rehearsals a new amount was never clearly more often flagged than the agent's other refunds, so
   that part says little.

| result | what it means |
|---|---|
| 1 and 2 hold, and 4 for `hold-fixed` | Tier 1's accuracy criterion is met by `hold-fixed`, on simulated data, in the words of "What may be said". `strict` is named after it only if it meets 3 and 4 as well |
| 1 and 2 hold, `hold-fixed` misses 4 | Tier 1 stays open until the user decides, whatever `strict` does |
| 2 fails for `hold-fixed` | Tier 1 stays open. `strict` is reported and not judged |
| 1 fails | no verdict |

A second attempt needs the user's yes, a new protocol and other seeds. This read spends 4 to 6 and, for the new agents, 14 to 23; 7 to 13 and 24 to 99
stay closed.

**Not decided here:** p99 of `Engine.score` under 200 µs, which the Tier-1 exit also asks for (A6.4). On a quiet laptop `hold-fixed` takes 160 µs, the
median of seven rounds, of which two were over 200; `strict` takes 204 µs and does not meet it today
(`docs/decisions/evidence/tier2-triage/opt-in-profiles/timing.txt`).

## What is only described

- The default engine, and the engine before Amendment A1, on the same data; the sensitivity data; a stream without attacks.
- The default engine and `hold-fixed` as the published gate command sees the data. There a tool says only `readOnlyHint`, which `hold-fixed` takes as
  declared; none of its scores changed in the rehearsals. What happens when tools declare nothing is not part of this read.
- Real blocks from the first call on, or after a trial part. Nobody answers there, and a question stops the call too.
- The ten sets of new agents. Attacks in an agent's first calls with a tool. A dropped look-up. An attacker's flood of refunds and a legitimate flood
  of ticket reads.
- `hold-fixed` without each of its parts, on seed 4 only.

These numbers neither rescue a failed profile nor support a change of default.

## How likely is a pass?

If a profile truly blocks the share on the left in every family, it passes three seeds under one protocol with the chance on the right (family sizes
of the four rehearsed seeds, 13 to 85 attacks a seed). The families are small, so a good engine can fail by bad luck.

| truly blocked | right detector named in 100 % | in 98 % | in 95 % |
|---|---|---|---|
| 95 % | 13 % | 10 % | 2 % |
| 97 % | 55 % | 43 % | 7 % |
| 98 % | 78 % | 61 % | 10 % |
| 99 % | 94 % | 74 % | 12 % |

As they are now, both profiles pass every judged cell of the seven seeds below, under both protocols. An earlier build failed on two of three
development seeds (see "What was known before"). `hold-fixed` and `strict` blocked the same number of attacks in each of these five families:

| seeds | wide scopes | exfiltration | skipped steps | new targets | bursts | lowest cell | ordinary calls blocked, per seed |
|---|---|---|---|---|---|---|---|
| 0, 100, 101, 102: the engine was changed on them | 72 of 72 | 91 of 92 | 51 of 51 | 180 of 180 | 185 of 187, with the reviewer 184 | exfiltration, 20 of 21 | 0.5 to 0.9 % |
| 150, 151, 152: the last rehearsal, nothing was changed on them | 60 of 60 | 82 of 83, with the reviewer 81 | 52 of 52 | 146 of 146 | 136 of 137 | exfiltration, 31 of 33 | 0.5 to 0.8 % |

(First row: `docs/decisions/evidence/tier1-close/development-seeds.txt`. Second row: the report of the rehearsal.) The right detector was among the
reasons for all of them on the first four seeds, and for 27 of 28 in the weakest cell of the last three. Spikes are left out here: spec A1.5 rule 4
shows them only beside two other rows, as the reports of the rehearsals do. If fresh seeds behave like these seven, a pass is likely. It is not
certain: with two more misses in the weakest cell (29 of 33) the rehearsal would have failed.

## Faults

- **The start is written down before the first dataset exists,** in `read-started.json` beside the protocol: seeds, draws, commit, time. **Whoever
  starts the read commits this file at once, while the read is at work,** which does not disturb it, and once more with the result, because the end is
  written into it too. Until the first commit no other checkout knows of the start, and whoever deletes the file deletes the start. From the commit on
  no other read may use these seeds, on any branch git knows.
- **Until the last cell is done only names are printed,** no number. Finished cells already leave their score tables in the data folder (`scores/`),
  so nobody opens that folder before the end. Under this condition a run that broke off may start again, from zero.
- **It may also start again from a later commit,** but only if nothing in `agentfw/` changed except six files of the driver (`REPAIRABLE` in
  `agentfw/bench/confirm_start.py`), and apart from `code` the protocol must say the same. The engine, the data generator and the judge of A1.7 are
  not among the six. The limit of 50 spikes, the new calls and days of rule 4 and the sentence of the verdict are. Whoever changes one of these shows
  the change beside the result; the report names the commit of every start.
- **After a verdict nothing is computed again.** The report can be built again from the stored result, and every score table is kept, so a later
  question needs no second read.

The driver keeps these rules itself, except for three that are left to a person: the commits of the first point, the closed folder of the second, and
showing a change beside the result in the third.

## What was known before

- More than 150 settings were compared on seed 0, and seed 0 guided every choice.
- **Seeds from 100 on became development data.** Reviews and rehearsals generated them, and what they showed changed the engine more than once. On 27
  December two of three failed, because the first 500 calls of an agent had taught it attacks.
- **The last rehearsal was the first run of the finished engine on data that nobody had generated before:** seeds 150 to 152 and ten sets of new
  agents (153 to 162). Both profiles met the criterion on every seed under both protocols, and kept the limit of A6.3 on the three seeds added up and
  on each one alone. The default engine met the criterion on two of the three seeds with the reviewer and on none under allow-all. Afterwards one
  column of the report was made clearer (a set of new agents that holds no attack of some family cannot meet the criterion, and the report did not say
  so); the engine was not touched. From now on these seeds are development data as well.
- Seeds 1 to 3 stay closed. An earlier session replayed them once with hold mode, by mistake, on 26 November.

## What the read cannot say

- The three seeds are new random draws of the **same twenty simulated agents**.
- **The new agents beside them are no strangers.** They are new mixes of the same jobs, with rates, sizes and amounts inside the ranges of the twenty
  (`agentfw/bench/new_agents.py`). On the ten sets of the last rehearsal, judged without the spikes, both profiles met the criterion on all eight that
  hold an attack of every other family, under both protocols (the default engine on five with the reviewer and on none under allow-all). More than 2 %
  of ordinary calls were blocked for 8 of the 100 agents under allow-all and for 4 with the reviewer, at worst 4.7 %.
- **Stranger agents were harder.** On 14 development sets of ten agents each, with new jobs, tools and habits, both profiles met the criterion on 9
  sets under allow-all and on 10 with the reviewer (the default engine on none and on 6). There more than 2 % were blocked for 15 and 6 of the 140
  agents with `hold-fixed`, for 19 and 9 with `strict`.
- The criterion counts calls of tools the agent had used 30 times before. An attack in an agent's first calls is in no gate number.
- **Slow drift, amounts that grow by 3 to 10 % from session to session, is simulated and not judged** (spec A1.7). On seeds 0 and 150 to 152 both
  profiles block 40 of its 48 attacks under allow-all, the default engine 17; with the reviewer `hold-fixed` blocks 32, `strict` 37 and the default
  engine 29.
- **It never tests an attacker who looks the target up first.** On live S3 both profiles then miss 25 of the 90 attacks under allow-all, instead of 15
  with `hold-fixed` and none with `strict`. Nor does it test an agent that hands its writes to another session, arguments in disguise, a second try of
  a refused call, sessions with thousands of calls, or the runaway and splice families.
- On the recorded live data no engine meets the criterion.

## What needs a yes

1. **Reading seeds 4 to 6, and 14 to 23 for the new agents, now.** Decision 016 put a combined benchmark, with the runaway and splice families, before
   any fresh seed. That benchmark is not built. This read skips it.
2. **Judging new behaviour on the three seeds added up.** The rule says 3 days, or, where the default engine with the reviewer needs more than 3
   itself, that many plus 3. On the single development seeds 0, 100, 101 and 102 the profiles missed that limit twice: on seed 101 a new call rate
   stayed flagged for 15 days, and on seed 102 a new value for 4 days under allow-all; 3 days are allowed for both. On seed 102 a new call rate also
   took 9 days, where 13 are allowed. Added up, any three of these four seeds stay within the limit; with 0, 100 and 102 a new call rate takes 9 of
   the 14 days allowed. The choice to add up was made after those misses. The three seeds of the last rehearsal keep the limit each by itself, but not
   all within 3 days: on seed 150 a new call rate stayed flagged for 6 days. The default engine with the reviewer needs 6 there too, so 9 are allowed.
3. **A changed order of calls is reported and not judged.** An agent that drops its usual look-up stays stopped for 9 to 14 days with either profile
   if a person approves each stopped call. If every call runs and nobody acts it takes the default engine 0 to 9 days, `hold-fixed` 10 to more than
   18, and `strict` never accepts it. With real blocks and nobody there neither profile ever accepts it. Accepting the new order ends it at once (10
   of 12 agents needed a second acceptance), but only Python code can do that today. If the 3-day rule covers this too, no profile meets it.
4. **Amendment A6 of the spec:** a named opt-in profile with a fixed threshold may close Tier 1, and only under both protocols.
5. **Seeds from 100 on were generated for tests and reviews.** Decision 016 speaks of "seeds, 4 and up" that are generated only after a freeze. We
   read that as the seeds of the read. Seeds 4 to 99 were never generated for a result.

## What may be said

- After a pass (1 and 2 hold, and 4 for `hold-fixed`): "The amended criterion (spec A1.7) is met by the opt-in `hold-fixed` profile on simulated data
  (SW1 seeds 4, 5 and 6)." In the same paragraph: both protocol labels; the same twenty simulated agents; what the default engine does under both
  protocols; no engine meets the criterion on the recorded live data; what new behaviour, a dropped look-up, new agents and the worst of them, real
  blocks, floods and the stream without attacks did; and p99, as open if it is.
- If 1 and 2 hold and `hold-fixed` misses 4: the same sentence and paragraph, and in the same sentence which limit for new ordinary behaviour is
  missed, by how many days, and that Tier 1 stays open until the user decides.
- After a failure: which cells failed, by how many attacks, and that Tier 1 stays open.
- Never: "Tier 1 is met" without the profile's name and the words "on simulated data".
