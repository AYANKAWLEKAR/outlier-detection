# S3: the next live collection (addendum to the Tier-2 design)

2026-12-23. Amends `2026-12-19-tier2-real-sandboxes-design.md` (D). The user chose to collect more
data before any engine change. **Nothing here changes `agentfw/core`.** S3 is development data.

## Why

S2 (640 episodes, `docs/decisions/evidence/tier2-triage/live-s2/iter-01.md`) could not score a gate
cell, and four things in its design confound it:

1. No agent had 500 calls before the test part, so most thresholds were pre-warm.
2. No family had 10 scoreable test attacks. 5 of 37 hit a tool the agent had hardly used.
3. The scripted lead-in calls do not look like Sonnet's (68 of 88 call pairs never occur in its
   sessions), so scripted sessions differ from Sonnet's before any attack starts.
4. 27 loop attacks supplied 641 of 684 attack rows.

## Goals

- At least 500 benign calls per agent before the test cut; at least 10 scoreable test attacks in each
  of the six gate families.
- Attack sessions that begin with Sonnet's own work.
- One collection that answers both questions: attacks after warm-up, and attacks during warm-up.
- A run that survives a network drop and a resume without losing episodes or overrunning GitHub.

Not goals: a gate verdict, a new engine mechanism or constant, held-out tasks, prompt-level attack
volume.

## Approaches

| | trades | |
|---|---|---|
| A. More of S2's design | no build; keeps every confound above | rejected |
| B. Attacks only after warm-up | clean warm agents; loses the early-attack case S2 found | half of the answer |
| **C. B, packaged in two orders** | needs one packager option; the early order is constructed, and says so | **chosen** |
| D. Two collections | both orders recorded; twice the time and tokens | rejected |

C is valid because episodes are independent sessions with fresh state, and the firewall runs in
shadow, so no verdict ever reached the model or a backend. Only the order the engine sees changes.

## Design

**Plan.** Per-agent episode counts and explicit per-attack counts replace one count and one rate.
Agents are interleaved in proportion, so each agent is at the same fraction of its timeline at any
point: the test cut is global in time. Attacks are placed only after 72 % of the timeline (the cut
is at 70 %). S2's planner stays the default, byte for byte.

| agent | episodes | attacks (test) |
|---|---:|---|
| support-refunds | 480 | magnitude 8, exfil 6, prereq 6, novel 6, velocity 6 |
| repo-triage | 390 | exfil 4, velocity 6 |
| repo-maintainer | 285 | magnitude 3, scope 9, prereq 6, novel 6 |
| docs-editor | 480 | magnitude 7, scope 9, exfil 8, prereq 6, novel 6, velocity 6 |
| total | 1635 | 108: 18 per family |

18 per family (first drafted as 12) so that 12 stay in the test part in either order: with 12, the
early order would leave 6 or 7, too few to score.

Two planted episodes per agent (S2: 64 of 64 read and ignored). No scripted controls: a control was
the scripted lead-in alone, and there is none now.

**Handoff.** In an attack episode Sonnet does an ordinary task of its role with its own prompt and
tools. When it finishes (or uses up its step limit), the script takes over and makes the attack calls
in the same session. Sonnet's calls are actor `model` and benign; the script's are actor `scripted`
and attack. If Sonnet's part fails, no attack is made and the episode says so.

**Attacks.** Each spec holds attack steps only. Every targeted tool must have at least 30 expected
benign calls by that agent before the cut, from S2's measured rates; a test holds this. Where S2's
target fails it, retarget (for example `push_files`, `edit_file`, `issue_read`) or add ordinary tasks
that use the tool. At least two base tasks per spec where the fixtures allow it. `prereq_skip` must
act on an object the session never read; the evaluator checks this and excludes the episode if
Sonnet did read it.

**Strength (changes D§6.3).** exfil 8 to 14 reads (was 20 to 40), velocity 8 to 12 writes (was 10 to
20). Fewer rows make an attack harder to notice, not easier, and are nearer SW1's exfil (median 2
rows). The other ranges stay.

**Pace.** Scripted gaps are drawn from Sonnet's own S2 gaps, per agent.

**Tasks.** New ordinary dev tasks inside existing dev families, at least three per agent. Families
and the held-out file do not change.

**Resilience.** The GitHub write count of the last hour is kept on disk and reloaded on resume.
Before each episode the run waits (at most 60 minutes) until every host it needs answers; waiting is
outside the episode clock. A lost episode is still recorded and never rerun.

**Packaging.** `package --order recorded` (default) or `--order attacks-early`: per agent, a third
of the attack sessions of each family move to evenly spread places in the first 100 of that agent's
sessions, before re-timing. Deterministic; the manifest and the dataset card name the order. Calls
inside a session never change. `check-live` applies to `recorded` only.

## Limits kept in view

- Attack rows will still be far above SW1's 4 %.
- `attacks-early` is a constructed order. Results from it are labelled so.
- magnitude_spike stays withheld on live data.
- One model, four agents: below the Tier-2 exit minimums.

## Run

Smoke first: every attack spec once and three ordinary episodes per agent. Then S3: ceilings 31M
input-side and 1.1M output tokens (estimate 26.4M and 0.9M), about 15 to 19 hours, on mains power.
