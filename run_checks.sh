#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
backend=${BACKEND:-polus}
bin_dir=${BIN_DIR:-.}
results_dir=${RESULTS_DIR:-results/$backend}
case "$backend" in
    polus)
        if [[ -z ${LSB_JOBID:-} ]]; then
            printf '%s\n' 'Run these checks inside an LSF job.' >&2
            exit 2
        fi
        run_id=${RUN_ID:-$LSB_JOBID}
        ;;
    local) run_id=${RUN_ID:-local_$(date -u '+%Y%m%dT%H%M%SZ')_$$} ;;
    *) printf '%s\n' 'BACKEND must be polus or local.' >&2; exit 2 ;;
esac
if [[ ! $run_id =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf '%s\n' 'RUN_ID must contain only letters, digits, dots, hyphens or underscores.' >&2
    exit 2
fi
bin_dir=$(cd "$bin_dir" && pwd)
if [[ ! -x $bin_dir/serial || ! -x $bin_dir/openmp ]]; then
    printf '%s\n' 'BIN_DIR must contain executable serial and openmp.' >&2
    exit 2
fi
export LC_ALL=C
export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=${OMP_PROC_BIND:-spread}
export OMP_PLACES=${OMP_PLACES:-cores}
"${PYTHON:-python3}" ./check_solutions.py --bin-dir "$bin_dir" \
    --out-dir "$results_dir/checks/$run_id" --backend "$backend" --run-id "$run_id"
