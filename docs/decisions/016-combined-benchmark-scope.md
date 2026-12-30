# 016: scope of the combined-engine benchmark

Date: 2026-12-14. Status: decided by the user. Nothing is built yet.

These answer the four design questions of `docs/next-steps.md`, section 3.4.

1. **Combined engine, existing protocols.** The benchmark measures the combined engine (hold mode
   with the trajectory switches) under the two existing protocols: spec §5.2 allow-all and the
   oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic). No third
   protocol is added.
2. **Order of work** (numbering of `docs/next-steps.md`, section 3.2):
   1. declared tool kinds in the dataset (point 1);
   2. one benchmark for the combined engine, with SW1's eight families and the runaway and
      splice families, and one calibration and one test partition (point 2);
   3. fresh seeds, 4 and up, generated only after a candidate and its evaluation protocol are
      frozen, and read once (point 3).

   Benign realism, attack realism, an in-between protocol and real traffic (points 4 to 7) are
   not scheduled.

   **Departed from on 2026-12-29:** seeds 4 to 6 were read for the opt-in profiles before points 1
   and 2, with the user's yes (decision 021).
3. **SW1 stays as it is.** The SW1 generator and its defaults are maintained and stay
   reproducible byte for byte. The new benchmark is a separate configuration beside it.
4. **T-30 is decided** (decision 015), so `vital` can be part of the combined engine.

## Consequences

- Every number measured without declared kinds is measured again with them and reported beside
  the old one (section 3.2, point 1).
- The rules of section 3.3 apply to the new benchmark unchanged.
- The allow-all gate is triaged after this benchmark exists, not before.
