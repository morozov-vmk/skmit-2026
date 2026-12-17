#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
group=${1:-all}
if [[ $# -gt 1 ]]; then
    printf '%s\n' 'Usage: ./run_local.sh [small|medium|large|all]' >&2
    exit 2
fi
case "$group" in
    small|medium|large|all) ;;
    *) printf '%s\n' 'Usage: ./run_local.sh [small|medium|large|all]' >&2; exit 2 ;;
esac
export BACKEND=local
export BIN_DIR=bin/local
export BUILD_INFO=build-info-local.txt
export RESULTS_DIR=results/local
export REPEATS=${REPEATS:-3}
export DELTA=${DELTA:-1e-8}
if [[ $(uname -s) == Darwin ]]; then
    export OMP_WAIT_POLICY=${OMP_WAIT_POLICY:-PASSIVE}
fi
mkdir -p "$RESULTS_DIR/logs"
log_file="$RESULTS_DIR/logs/${group}_$(date -u '+%Y%m%dT%H%M%SZ')_$$.log"
{
    printf 'Local benchmark group: %s\n' "$group"
    printf 'OMP_WAIT_POLICY=%s\n' "${OMP_WAIT_POLICY:-DEFAULT}"
    bash ./build_local.sh
    bash ./run_benchmarks.sh "$group"
} 2>&1 | tee "$log_file"
printf 'Log: %s\n' "$log_file"
