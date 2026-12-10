#!/usr/bin/env bash
# Amendment A2: the evidence matrix (SW1 seeds 0-3 + the sensitivity dataset).
#
#   A2_SEEDS_1_3_NO_LONGER_HELD_OUT=1 docs/decisions/evidence/a2-gate/run.sh [--force] [--cells DIR]
#
# The matrix was not produced (docs/decisions/011-a2-hold-flagged.md, Departures). Seeds 1-3 were
# replayed once in error with A2 at the revision-3 constants on 2026-11-26 and are no longer held
# out; the user forbade further replays of them. The script therefore refuses to start unless
# A2_SEEDS_1_3_NO_LONGER_HELD_OUT=1 is set, which states that whoever runs it knows this.
#
# Generates the datasets that are missing under traces/ (seed 3 is new: sw1_config(3); the
# sensitivity dataset is sw1_config(0) with magnitude_far_mult = 1.0), then runs every cell four at
# a time (xargs -P 4): per dataset {a2, a1, pre-a1} x {review, allow} (one replay each), and per
# seed 0-3 the lag probes a2, a1 and a1-review. Cell files go to results/a2-gate/matrix/
# (git-ignored); a cell whose file exists is skipped unless --force (files are written atomically).
# Then merges into matrix.json / matrix.md / lag.json next to this script. MATRIX_RUN overrides the
# "uv run python" prefix (tests use a stub).
set -euo pipefail
if [[ "${A2_SEEDS_1_3_NO_LONGER_HELD_OUT:-}" != 1 ]]; then
    cat >&2 <<'MSG'
run.sh: refusing to start. Seeds 1-3 are no longer held out: they were replayed once in error
with A2 at the revision-3 constants on 2026-11-26, and the user forbade further replays of them.
No results matrix was produced; see docs/decisions/011-a2-hold-flagged.md, Departures. Set
A2_SEEDS_1_3_NO_LONGER_HELD_OUT=1 only with the user's explicit permission.
MSG
    exit 3
fi
cd "$(dirname "$0")/../../../.."

export M=docs/decisions/evidence/a2-gate/measure.py
export MATRIX_RUN="${MATRIX_RUN:-uv run python}"
FORCE=0 CELLS=results/a2-gate/matrix
while [[ $# -gt 0 ]]; do
    case "$1" in
        --force) FORCE=1 ;;
        --cells) CELLS="$2"; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done
mkdir -p traces "$CELLS"
SEEDS="0 1 2 3"

# shellcheck disable=SC2086
for s in $SEEDS; do
    [[ -d "traces/sw1-seed$s" ]] || $MATRIX_RUN "$M" gen "$s" "traces/sw1-seed$s"
done
# shellcheck disable=SC2086
[[ -d traces/sw1-sens-seed0 ]] || $MATRIX_RUN "$M" gen 0 traces/sw1-sens-seed0 1.0

jobs() {  # one line per cell still to run: its measure.py arguments, the output file last
    local d e p s pr out
    for d in sw1-seed0 sw1-seed1 sw1-seed2 sw1-seed3 sw1-sens-seed0; do
        for e in a2 a1 pre-a1; do
            for p in review allow; do
                out="$CELLS/$d--$e--$p.json"
                if [[ "$FORCE" == 1 || ! -f "$out" ]]; then echo "cell traces/$d $e $p $out"; fi
            done
        done
    done
    for s in $SEEDS; do
        for pr in a2 a1 a1-review; do
            out="$CELLS/sw1-seed$s--lag-$pr.json"
            if [[ "$FORCE" == 1 || ! -f "$out" ]]; then echo "lag traces/sw1-seed$s $pr $out"; fi
        done
    done
}

# shellcheck disable=SC2086
jobs | xargs -P 4 -L 1 sh -c '$MATRIX_RUN "$M" "$@"' _

# shellcheck disable=SC2086
$MATRIX_RUN "$M" merge "$CELLS"
