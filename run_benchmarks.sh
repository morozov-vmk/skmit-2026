#!/usr/bin/env bash
set -eEuo pipefail
cd "$(dirname "$0")"
group=${1:-all}
backend=${BACKEND:-polus}
delta=${DELTA:-1e-8}
repeats=${REPEATS:-3}
results_dir=${RESULTS_DIR:-results/$backend}
bin_dir=${BIN_DIR:-.}
build_info=${BUILD_INFO:-build-info.txt}
case "$group" in
    small|medium|large|all) ;;
    *) printf '%s\n' 'Usage: ./run_benchmarks.sh [small|medium|large|all]' >&2; exit 2 ;;
esac
case "$backend" in
    polus)
        if [[ -z ${LSB_JOBID:-} ]]; then
            printf '%s\n' 'Use submit.sh to run Polus benchmarks through LSF.' >&2
            exit 2
        fi
        run_id=$LSB_JOBID
        ;;
    local) run_id=${RUN_ID:-local_$(date -u '+%Y%m%dT%H%M%SZ')_$$} ;;
    *) printf '%s\n' 'BACKEND must be polus or local.' >&2; exit 2 ;;
esac
if [[ ! $run_id =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf '%s\n' 'Invalid run ID.' >&2
    exit 2
fi
if [[ ! $delta =~ ^[+]?[0-9]*[.]?[0-9]+([eE][-+]?[0-9]+)?$ || ! $repeats =~ ^[1-9][0-9]*$ ]]; then
    printf '%s\n' 'DELTA must be positive and REPEATS a positive integer.' >&2
    exit 2
fi
if ! awk -v x="$delta" 'BEGIN {exit !(x > 0)}'; then
    printf '%s\n' 'DELTA must be positive.' >&2
    exit 2
fi
if [[ ! -x $bin_dir/serial || ! -x $bin_dir/openmp ]]; then
    printf '%s\n' 'Compile serial and openmp before running benchmarks.' >&2
    exit 2
fi
mkdir -p "$results_dir/raw" "$results_dir/metadata" "$results_dir/solutions"
if [[ -e $results_dir/metadata/$run_id.txt ]]; then
    printf 'Run already exists: %s\n' "$run_id" >&2
    exit 2
fi
if [[ $backend == local ]]; then
    printf '%s\n' "$run_id" > .local-last-run
fi
export RUN_ID=$run_id
export LC_ALL=C
export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=spread
export OMP_PLACES=cores
{
    date -u '+%Y-%m-%dT%H:%M:%SZ'
    hostname
    uname -a
    printf 'backend=%s\ngroup=%s\ndelta=%s\nrepeats=%s\n' "$backend" "$group" "$delta" "$repeats"
    printf 'LSB_JOBID=%s\n' "${LSB_JOBID:-}"
    printf 'LSB_HOSTS=%s\n' "${LSB_HOSTS:-}"
    printf 'LSB_DJOB_NUMPROC=%s\n' "${LSB_DJOB_NUMPROC:-}"
    printf 'OMP_DYNAMIC=%s\nOMP_PROC_BIND=%s\nOMP_PLACES=%s\n' "$OMP_DYNAMIC" "$OMP_PROC_BIND" "$OMP_PLACES"
    printf 'OMP_WAIT_POLICY=%s\n' "${OMP_WAIT_POLICY:-DEFAULT}"
    if command -v lscpu >/dev/null 2>&1; then
        lscpu
    elif command -v sysctl >/dev/null 2>&1; then
        sysctl -n machdep.cpu.brand_string hw.physicalcpu hw.logicalcpu 2>/dev/null || true
    fi
    if [[ -f $build_info ]]; then cat "$build_info"; fi
} > "$results_dir/metadata/$run_id.txt"
trap 'printf "status=failed\n" >> "$results_dir/metadata/$run_id.txt"' ERR
header='mode,M,N,threads,delta,iterations,solve_seconds,setup_seconds,step_norm,residual_norm,relative_residual,converged,zero_recursive_residual,energy,functional_increases,restarts,residual_checks,scaled_residual_norm,ellipse_area'
run_case() {
    local mode=$1 M=$2 N=$3 threads=$4 repeat raw_file solution_file
    export OMP_NUM_THREADS="$threads"
    for ((repeat=1; repeat<=repeats; repeat++)); do
        raw_file="$results_dir/raw/${run_id}_${mode}_${M}x${N}_p${threads}_r${repeat}.csv"
        local command=("$bin_dir/$mode" "$M" "$N" "$delta")
        if [[ $repeat -eq 1 && ( $M -le 80 || ( $M -eq 800 && ( $mode == serial || $threads -eq 32 ) ) ) ]]; then
            solution_file="$results_dir/solutions/${run_id}_${mode}_${M}x${N}_p${threads}.csv"
            command+=("$solution_file")
        fi
        printf '%s %sx%s threads=%s repeat=%s\n' "$mode" "$M" "$N" "$threads" "$repeat"
        "${command[@]}" > "$raw_file"
        if [[ $(head -n 1 "$raw_file") != "$header" || $(wc -l < "$raw_file") -ne 2 ]]; then
            printf 'Unexpected output format: %s\n' "$raw_file" >&2
            exit 1
        fi
        cat "$raw_file"
    done
}
if [[ $group == small || $group == all ]]; then
    for size in 20 40 80; do run_case serial "$size" "$size" 1; done
    for threads in 1 4 16; do run_case openmp 80 80 "$threads"; done
fi
if [[ $group == medium || $group == all ]]; then
    run_case serial 400 600 1
    for threads in 1 2 4 8 16; do run_case openmp 400 600 "$threads"; done
fi
if [[ $group == large || $group == all ]]; then
    run_case serial 800 1200 1
    for threads in 1 4 8 16 32; do run_case openmp 800 1200 "$threads"; done
fi
if [[ $group == all || $group == small ]]; then
    BACKEND="$backend" BIN_DIR="$bin_dir" RESULTS_DIR="$results_dir" bash ./run_checks.sh
fi
printf 'Completed run: %s\n' "$run_id"
printf 'status=completed\n' >> "$results_dir/metadata/$run_id.txt"
