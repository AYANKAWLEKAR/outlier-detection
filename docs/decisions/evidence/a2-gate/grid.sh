#!/usr/bin/env bash
# Amendment A2 (Task 6): the seed-0 grid of one revision (R0: 16 hold points + a1; R1: 32 + a1).
#
#   docs/decisions/evidence/a2-gate/grid.sh [--revision R] [--force] [--traces DIR] [--cells DIR]
#
# Runs every point of grid.py on traces/sw1-seed0 four at a time (xargs -P 4; each point is two
# replays), writing results/a2-gate/grid-r<R>/<name>.json (git-ignored), then merges into
# grid-r<R>.json / grid-r<R>.md next to this script. Safe to rerun: a point whose output exists is
# skipped unless --force. GRID_RUN overrides the "uv run python" prefix (tests use a stub).
set -euo pipefail
cd "$(dirname "$0")/../../../.."

export G=docs/decisions/evidence/a2-gate/grid.py
export GRID_RUN="${GRID_RUN:-uv run python}"
export REV=0 FORCE=0 TRACES=traces/sw1-seed0 CELLS=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --force) FORCE=1 ;;
        --revision) REV="$2"; shift ;;
        --traces) TRACES="$2"; shift ;;
        --cells) CELLS="$2"; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done
[[ -n "$CELLS" ]] || CELLS="results/a2-gate/grid-r$REV"
mkdir -p "$CELLS"

# shellcheck disable=SC2086
$GRID_RUN "$G" names --revision "$REV" | while read -r n; do
    if [[ "$FORCE" == 1 || ! -f "$CELLS/$n.json" ]]; then echo "$n"; fi
done | xargs -P 4 -I{} sh -c '$GRID_RUN "$G" point "$1" "$CELLS/$1.json" --traces "$TRACES" --revision "$REV"' _ {}

# shellcheck disable=SC2086
$GRID_RUN "$G" merge "$CELLS" --revision "$REV"
