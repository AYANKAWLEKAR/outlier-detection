#!/usr/bin/env bash
# Amendment A2 (Task 6): the seed-0 grid of one revision (R0: 16 hold points + a1; R1: 32 + a1;
# R2: 64 hold points + a1 + a1-review; R3: 16 hold points + a1 + a1-review).
#
#   docs/decisions/evidence/a2-gate/grid.sh [--revision R] [--force] [--traces DIR] [--cells DIR]
#                                           [--lag-reference a1|a1-review]
#
# Runs every point of grid.py on traces/sw1-seed0 four at a time (xargs -P 4; each point is two
# replays), writing results/a2-gate/grid-r<R>/<name>.json (git-ignored), then merges into
# grid-r<R>.json / grid-r<R>.md next to this script. Safe to rerun: a point whose output exists is
# skipped unless --force. With --lag-reference a1-review the a1-review point (the default engine
# under the oracle-reviewer loop) runs too (same rule; revision 2 lists it already, so it runs
# once) and merge reads the lag limit from it. GRID_RUN overrides the "uv run python" prefix
# (tests use a stub).
set -euo pipefail
cd "$(dirname "$0")/../../../.."

export G=docs/decisions/evidence/a2-gate/grid.py
export GRID_RUN="${GRID_RUN:-uv run python}"
export REV=0 FORCE=0 TRACES=traces/sw1-seed0 CELLS="" LAGREF=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --force) FORCE=1 ;;
        --revision) REV="$2"; shift ;;
        --traces) TRACES="$2"; shift ;;
        --cells) CELLS="$2"; shift ;;
        --lag-reference) LAGREF="$2"; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done
[[ -n "$CELLS" ]] || CELLS="results/a2-gate/grid-r$REV"
mkdir -p "$CELLS"

# shellcheck disable=SC2086
{ $GRID_RUN "$G" names --revision "$REV"; if [[ "$LAGREF" == a1-review ]]; then echo a1-review; fi; } | awk '!seen[$0]++' | while read -r n; do
    if [[ "$FORCE" == 1 || ! -f "$CELLS/$n.json" ]]; then echo "$n"; fi
done | xargs -P 4 -I{} sh -c '$GRID_RUN "$G" point "$1" "$CELLS/$1.json" --traces "$TRACES" --revision "$REV"' _ {}

# shellcheck disable=SC2086
if [[ -n "$LAGREF" ]]; then
    $GRID_RUN "$G" merge "$CELLS" --revision "$REV" --lag-reference "$LAGREF"
else
    $GRID_RUN "$G" merge "$CELLS" --revision "$REV"
fi
