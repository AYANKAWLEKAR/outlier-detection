# Frozen point replayed after the two code changes of 2026-11-30

On 2026-11-30, at the user's instruction, two changes were made to the opt-in hold code after the
freeze and the final review (decision 011, "Departures"; `../EXPERIMENT-LOG.md` D22):

- `agentfw/core/hold.py`: a touch dated before the agent's current day counts toward the current
  day and opens no tally for a past day.
- `agentfw/core/engine.py`: `hold_stats()` has a new counter, `learned_unscored`.

`hold-theta-w500-s3-d3-m10-nid.json` is the frozen point replayed once with the changed code, on
SW1 seed 0, by the same script and arguments as its grid:

    uv run python docs/decisions/evidence/a2-gate/grid.py point hold-theta-w500-s3-d3-m10-nid \
        OUT.json --traces traces/sw1-seed0 --revision 2

Every field equals the point's entry in `../grid-r2.json` (score hash, cells, false-positive rates,
per-agent thresholds, lag detail), except that `hold_stats` now carries `learned_unscored`, which
reads 0. `tests/bench/test_decision_011.py::test_frozen_point_replayed_with_the_changed_code_is_its_grid_r2_entry`
checks this file against the grid.

This is one point on the selection seed. No other grid point was run again, and no held-out seed
was read or replayed.
