# Rule block implementation plan

**Goal:** an opt-in switch that turns an approval into a block when a read or lookup rule is clearly broken.

**Spec:** `docs/superpowers/specs/2026-12-26-rule-block-design.md` (approved by the user on 2026-12-26). Branch `exp/rule-block`, from
`exp/read-index`. Built inline, because the tasks share one small interface; then a fresh reviewer and Gemini.

**Constraints:** off by default; no score, threshold or number changes; test first; never regenerate `tests/golden/` or
`tests/core/data/`; nothing pushed.

## Task 1: the rule and its reason (core)

- Create `agentfw/core/trajectory/rule_block.py`: `broken_rule(per, cfg) -> RuleBlock | None` and
  `rule_reason(per, rule) -> Reason`; `RuleBlock = Literal["read", "lookup"]` in `envelope.py`.
- `EngineConfig.rule_block`; `TrajectoryInfo.rule_block`; `Reason.missing_id_path`; `decide(..., rule=None)`; `render.py`; start-up checks.
- Tests: `tests/core/test_rule_block.py`.

## Task 2: saved records and counting

- `sinks.row_default` leaves both new fields out while `None`; `ScoreRow.rule_block` (last column), `replay`, `metrics._flag`,
  `decompose.classify`, matrix row `hold-ceiling-95-read-block`.
- Tests beside the existing ones for each module.

## Task 3: checks and records

- B1 to B3 with `scripts/read_index_check.py` against the digests from before the change; B4 in a quiet spell.
- Full gate, fresh reviewer, Gemini, then spec A4, decision 019, evidence, commit, email.
