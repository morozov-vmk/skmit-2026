#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
group=${1:-all}
dry_run=${2:-}
export BACKEND=polus
export DELTA=${DELTA:-1e-8}
export REPEATS=${REPEATS:-3}
export RESULTS_DIR=results/polus
case "$group" in
    small|medium|large|all) ;;
    *) printf '%s\n' 'Usage: ./submit.sh [small|medium|large|all] [--dry-run]' >&2; exit 2 ;;
esac
if [[ $# -gt 2 || ( -n $dry_run && $dry_run != --dry-run ) ]]; then
    printf '%s\n' 'Usage: ./submit.sh [small|medium|large|all] [--dry-run]' >&2
    exit 2
fi
queue=normal
walltime=02:55
if [[ $group == small ]]; then queue=short; walltime=00:25; fi
command=(bsub -J "sk_${group}" -q "$queue" -n 20 -W "$walltime" -R 'span[hosts=1]'
    -o "results/polus/logs/${group}.%J.out" -e "results/polus/logs/${group}.%J.err"
    ./run_benchmarks.sh "$group")
if [[ $dry_run == --dry-run ]]; then
    printf 'DELTA=%s REPEATS=%s ' "$DELTA" "$REPEATS"
    printf '%q ' "${command[@]}"
    printf '\n'
else
    if [[ ! -x serial || ! -x openmp || ! -f build-info.txt ]]; then
        printf '%s\n' 'Run ./build_polus.sh before submitting jobs.' >&2
        exit 2
    fi
    mkdir -p results/polus/logs
    "${command[@]}" | tee -a results/polus/submissions.txt
fi
