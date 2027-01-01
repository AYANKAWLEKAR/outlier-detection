# 019: a clear rule break blocks on its own evidence (opt-in)

Date: 2026-12-27. Status: approach and design approved by the user; built on branch `exp/rule-block`; **off by default**. The gate
was not met when this was written, and no default changes (for the opt-in profiles see decision 021, 2026-12-29).

Design: `docs/superpowers/specs/2026-12-26-rule-block-design.md`. Numbers: `docs/decisions/evidence/tier2-triage/rule-block/README.md`.

## Decision

With `EngineConfig.rule_block` on, a call that would be sent for approval is blocked if it breaks a well-established rule:

- **read:** the target was not read earlier in the session (needs `seq_read_index`);
- **lookup:** an ID was not seen earlier in the session, and at least 0.90 of the time it was (`gate_flow_rate`).

An allowed call is never blocked by this. No score, threshold or number is new or changed. It runs only with hold. The verdict
says which rule and which argument.

## Why

The two rules score how often the agent follows them, which tops out near 0.98. The agent's threshold can sit just above
that, so a clear break went for approval instead of being blocked.

## Alternatives

Also blocking on a missing required step, or scoring all three breaks 1.0, caught at most 3 more S3 attacks but took benign blocks over
2 % on `sw1-seed0`. The design has the full table.

## Results

Attacks blocked / sent for approval / missed, switch off → on. Hold, 0.95 warm-up ceiling, read index on.

| | `spec §5.2 allow-all` | `oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)` |
|---|---|---|
| S3 recorded, 90 | 66/18/6 → 76/8/6 | 86/4/0 → 90/0/0 |
| S3 early, 61 | 41/11/9 → 44/8/9 | 55/6/0 → 60/1/0 |
| S2, 30 | 19/1/10, unchanged | 22/0/8, unchanged |
| benign blocked, S3 recorded, of 1394 | 11, unchanged | 15, unchanged |
| benign blocked, S3 early, of 1406 | 7, unchanged | 10, unchanged |
| benign blocked, S2, of 501 | 13, unchanged | 13, unchanged |
| benign blocked, `sw1-a1-seed0`, of 50,884 | 772 → 795 | 297 → 404 |
| benign blocked, `sw1-seed0`, of 50,949 | 1006, unchanged | 307 → 315 |

This is development data: S3 shaped the design. The predictions for the next collection (Q1 to Q3) are in the design.

**The gate on S3, recorded order, switch on:**

- Reviewer: recall is 1.00 in every family and benign FPR is 1.08 %. It still fails, on the among-the-reasons share of exfil_volume
  (0.61) and novel_target (0.67); the bar is 0.90.
- Allow-all: it fails on recall for exfil_volume (12/18), prereq_skip (16/18), novel_target (15/18) and velocity_burst (15/18), and on the
  share of exfil_volume (0.50) and novel_target (0.40, down from 0.50: the new catches are not made by novelty).

## Costs and limits

- Normal calls that used to be questioned can now be stopped: under the reviewer 107 more in the test rows of `sw1-a1-seed0`, and 314
  more over its whole replay. A deployment needs a way for a person to approve a blocked call.
- What was missed is still missed, and every limit in decision 018 applies.
- With the default `fusion_bonus`, a second detector above 0.5 already lifts such a call to a threshold block. That block does not name a
  missing ID, and `rule_block` stays empty.
- The observation count in the rendered text belongs to the sequence part with the top score, which need not be the broken rule.
- Under `outcomes="enforce"` a blocked call teaches nothing, so there learning differs from the switch off.
- `prereq_rate`, `prereq_min_n` and `flow_min_obs` are not range-checked at start-up. Setting them very low now makes blocks, not only approvals.

- **Changed on 2026-12-27 (decision 020):** in a session whose read index is only partly known (more values than it holds, or a
  restart from an older dump) a broken `read` rule no longer blocks. Nobody can say there that a target was not read, so the call goes to a
  person with the same score. No number above changes.

## Reviews

- **A fresh reviewer** found no fault in the decision, reason, learning, refusals or saved bytes. Fixed: the miss classifier ignored
  a rule block on the clean history; the triage command refused the block row only after a long run; several tests were too weak.
- **Gemini, two rounds**, found no serious fault; its test gaps were closed. Not changed: a range check on `prereq_rate`, and guards for a true/false rate
  or a rule block without a threshold, which the engine never makes.
