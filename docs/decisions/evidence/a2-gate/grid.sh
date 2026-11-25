#!/usr/bin/env bash
# Amendment A2 (Task 6): the seed-0 grid, 16 hold points plus the a1 baseline.
#
#   docs/decisions/evidence/a2-gate/grid.sh [--force]
#
# Runs every point of grid.py on traces/sw1-seed0 four at a time (xargs -P 4; each point is two
# replays), writing results/a2-gate/grid/<name>.json (git-ignored), then merges into grid.json /
# grid.md next to this script. Safe to rerun: a point whose output exists is skipped unless --force.
set -euo pipefail
cd "$(dirname "$0")/../../../.."

G=docs/decisions/evidence/a2-gate/grid.py
CELLS=results/a2-gate/grid
FORCE=0
[[ "${1:-}" == "--force" ]] && FORCE=1
mkdir -p "$CELLS"

uv run python "$G" names | while read -r n; do
    if [[ "$FORCE" == 1 || ! -f "$CELLS/$n.json" ]]; then echo "$n"; fi
done | xargs -P 4 -I{} sh -c 'uv run python '"$G"' point "$1" '"$CELLS"'/"$1".json --traces traces/sw1-seed0' _ {}

uv run python "$G" merge "$CELLS"
