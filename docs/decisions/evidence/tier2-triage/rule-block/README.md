# Rule block: checks B1 to B4

2026-12-27. Design: `docs/superpowers/specs/2026-12-26-rule-block-design.md`. Switch: `EngineConfig.rule_block`, off by default.
Matrix row: `hold-ceiling-95-read-block`. Both protocols are always reported together: `spec §5.2 allow-all` ("allow") and
`oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)` ("review").

All data here is development data that shaped the design. Matching the expected numbers is a regression check, not
evidence that the rule works on new data.

| check | result |
|---|---|
| B1, switch off equals `de1d707`: every score, threshold, detector output, decision, flag and hold counter, default engine too | holds, 5 datasets, both protocols |
| B2, on against off: same scores, thresholds and detector outputs, only approval → block | holds, same runs |
| B3, the design's column A: attack and benign counts | holds, every number |
| B4, p99 of `Engine.score` under 200 µs in a quiet spell | holds: 153.9 and 153.0 µs in two passes (switch off 152.5 and 153.5) |

- `checks.txt`: attacks blocked / approval / missed, switch off → on; benign blocks in the test rows and over the whole replay;
  and how many calls each rule blocked. `-` is every other call.
- `gate.txt`: the gate preview of the read row and the block row, per family.
- `timing.txt`: raw timing lines, one local machine. In the B4 stream no timed call was blocked by a rule, so B4 times the check
  that runs on every call. A call that a rule does block takes about 7 µs more (last lines).

The replays compared this tree with a copy of `de1d707`. After them only docstrings, `__all__`, tests and the triage
classifier's wording changed. The comparison script is not committed; `scripts/read_index_check.py replay` gives the same
counts and a digest for any `--config`.
