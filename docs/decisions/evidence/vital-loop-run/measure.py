"""T-30, option (a): the vital rows of the trajectory bench with the contiguous-run loop rule.

Usage: ``uv run python docs/decisions/evidence/vital-loop-run/measure.py TRACES_DIR OUT.json``
(seeds 0 and 1 of ``trajectory.bench_config``, both protocols, 4 workers).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from agentfw.bench.trajectory import Job, ensure_dataset, run_jobs

ROWS = ("vital", "sessions", "sessions+vital", "engine-traj-shadow")
SEEDS = (0, 1)


def main() -> None:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    jobs = [
        Job("row", str(ensure_dataset(root, seed)), seed, mode, name)
        for seed in SEEDS
        for mode in ("allow", "review")
        for name in ROWS
    ]
    res = {}
    for r in run_jobs(jobs, 4, progress=True):
        s = r.summary["sessions"]
        halt = s["halt"]
        res[f"seed{r.job.seed}/{r.job.outcomes}/{r.job.name}"] = {
            "vital_false_flag_rate": s["vital_false_flag_rate"],
            "n_sessions": s["n_sessions"],
            "session_auroc_runaway": s["session_auroc_runaway"],
            "halt_density_policy": None if halt is None else halt["density_policy"],
            "wall_s": r.wall_s,
        }
    out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
