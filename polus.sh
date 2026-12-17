#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export LC_ALL=C
stage=$1
case "$stage" in stage3|cuda) ;; *) exit 2 ;; esac
out=results
load_mpi() {
    source /polusfs/setenv/setup.SMPI
}
build() {
    local -a options
    local wrapper
    wrapper=$(mpicxx --showme)
    read -r -a options <<< "$wrapper"
    date -u
    hostname
    g++ --version
    mpiexec --version
    printf '%s\n' "$wrapper"
    g++ -O3 -std=c++11 -fno-fast-math -ffp-contract=off profile.cpp -o serial
    local flags=(-O3 -std=c++11 -fno-fast-math -ffp-contract=off -DOMPI_SKIP_MPICXX=1)
    g++ "${flags[@]}" hybrid.cpp "${options[@]:1}" -o mpi
    g++ "${flags[@]}" -fopenmp hybrid.cpp "${options[@]:1}" -o hybrid
    if [[ $stage == cuda ]]; then
        g++ -O3 -std=c++11 -fno-fast-math -ffp-contract=off -fopenmp profile.cpp -o openmp
        nvcc --version
        OMPI_CC=gcc mpicc --showme
        make ARCH=sm_60 HOST_COMP=mpicc
        sha256sum Makefile cuda_solver.cu cuda_solver openmp
    fi
    sha256sum profile.cpp hybrid.cpp serial mpi hybrid polus.sh "$stage.sh" check.py
}
submit() {
    mkdir -p "$out"
    exec 9>.submit-lock
    flock -x 9
    if [[ -s $out/job-id ]]; then
        printf 'Recorded job: %s\n' "$(cat "$out/job-id")"
        return
    fi
    local name=${PWD##*/} job
    local -a resources=(-q normal -J "$name" -n 20 -R 'span[hosts=1]' -W 02:55)
    if [[ $stage == cuda ]]; then
        resources+=(-gpu 'num=2:mode=exclusive_process')
    fi
    if [[ ! -e .submitting ]]; then
        load_mpi
        hostname > "$out/login-host"
        build 2>&1 | tee "$out/build.txt"
        command -v bsub >/dev/null
        touch .submitting
        if ! bsub "${resources[@]}" -o "$out/scheduler.%J.out" -e "$out/scheduler.%J.err" \
            bash polus.sh "$stage" run > "$out/submission.txt" 2>&1; then
            cat "$out/submission.txt" >&2
        fi
    fi
    job=$(sed -n 's/.*Job <\([0-9][0-9]*\)> is submitted.*/\1/p' "$out/submission.txt" 2>/dev/null || true)
    if [[ ! $job =~ ^[0-9]+$ ]]; then
        job=$(bjobs -a -J "$name" 2>/dev/null | awk '$1~/^[0-9]+$/{print $1}' || true)
    fi
    [[ $job =~ ^[0-9]+$ ]] || { echo 'No unique job ID. Check results/submission.txt and bjobs.' >&2; exit 1; }
    printf '%s\n' "$job" > "$out/job-id.tmp"
    mv "$out/job-id.tmp" "$out/job-id"
    cat "$out/submission.txt"
    printf 'Recorded job: %s\n' "$job"
}
status() {
    local job state marker label
    job=$(cat "$out/job-id")
    [[ $job =~ ^[0-9]+$ ]] || exit 2
    state=$(bjobs -a "$job" 2>/dev/null | awk -v id="$job" '$1==id{print $3}' || true)
    marker=$(cat "$out/benchmark.status" 2>/dev/null || true)
    if [[ -z $state ]]; then
        case "$marker" in
            completed) state=DONE ;;
            failed) state=EXIT ;;
            *) state=UNKNOWN
               if grep -Eq 'Exited with exit code|Exited by signal|TERM_RUNLIMIT' "$out/scheduler.$job.out" 2>/dev/null; then state=EXIT; fi ;;
        esac
    fi
    if [[ $state == DONE && $marker != completed ]]; then state=EXIT; fi
    if [[ $state == DONE || $state == EXIT ]]; then
        bjobs -l "$job" > "$out/bjobs.txt" 2>&1 || true
        bhist -l "$job" > "$out/bhist.txt" 2>&1 || true
    fi
    label=$(cat "$out/current" 2>/dev/null || echo waiting)
    shopt -s nullglob
    local raw=("$out"/raw/*.csv)
    printf 'POLUS_STATUS %s %s %s %s\n' "$job" "$state" "${#raw[@]}" "$label"
}
measure() {
    local label=$1 mode=$2 m=$3 n=$4 p=$5 t=$6 steps=$7 save=$8
    local row="$out/raw/$label.csv" log="$out/logs/$label.log"
    local args=("$m" "$n" 1e-8) command=("./$mode")
    if [[ $save == yes ]]; then args+=("$out/fields/$label.csv"); fi
    export PCG_STEPS=$steps OMP_NUM_THREADS=$t OMP_DYNAMIC=false OMP_PROC_BIND=false
    unset GOMP_CPU_AFFINITY OMP_PLACES
    export PCG_PIN=0
    case "$mode" in
        mpi|hybrid)
            if [[ $label == default_* ]]; then
                command=(mpiexec -np "$p" "./$mode")
            else
                export PCG_PIN=1
                command=(mpiexec --bind-to none -np "$p" "./$mode")
            fi ;;
        openmp)
            unset OMP_PROC_BIND
            GOMP_CPU_AFFINITY=$(head -n "$t" "$out/affinity.txt" | xargs)
            export GOMP_CPU_AFFINITY ;;
        cuda)
            command=(mpiexec --bind-to none -np "$p" ./cuda_solver)
            if ((steps>0)); then
                stdbuf -oL nvidia-smi --query-gpu=timestamp,index,pci.bus_id,utilization.gpu,memory.used,memory.total \
                    --format=csv,noheader,nounits -lms 100 > "$out/logs/$label.gpu" 2> "$out/logs/$label.smi.err" &
                monitor_pid=$!
            fi ;;
    esac
    echo "$label" > "$out/current"
    printf '%s ' "$(date -u +%T)" "$label" "${command[@]}" "${args[@]}"
    printf 't=%s steps=%s\n' "$t" "$steps"
    if ! "${command[@]}" "${args[@]}" > "$row.tmp" 2> "$log"; then
        tail -30 "$log" >&2
        cat "$row.tmp" >&2
        return 1
    fi
    if [[ -n ${monitor_pid:-} ]]; then
        kill "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
        monitor_pid=''
    fi
    python3 check.py row "$row.tmp" "$mode" "$m" "$n" "$p" "$t" "$steps"
    mv "$row.tmp" "$row"
}
run() {
    [[ ${LSB_JOBID:-} =~ ^[0-9]+$ ]] || { echo 'An LSF allocation is required.' >&2; exit 2; }
    mkdir -p "$out"/{fields,logs,raw}
    trap 'rc=$?; if [[ -n ${monitor_pid:-} ]]; then kill "$monitor_pid" 2>/dev/null || true; fi; if ((rc!=0)); then echo failed > results/benchmark.status; fi' EXIT
    echo running > "$out/benchmark.status"
    load_mpi
    local worker
    worker=$(hostname)
    [[ ${worker%%.*} != polus && ${worker%%.*} != polus-ib && $worker != "$(cat "$out/login-host")" ]] || exit 2
    printf 'stage=%s\njob=%s\nqueue=%s\nworker=%s\nhosts=%s\nallocation=%s\n' \
        "$stage" "$LSB_JOBID" "$LSB_QUEUE" "$worker" "$LSB_HOSTS" "$LSB_MCPU_HOSTS" > "$out/metadata.txt"
    lscpu > "$out/lscpu.txt"
    lscpu -p=CPU,CORE,SOCKET,NODE > "$out/cpus.txt" || true
    mpiexec --bind-to none -np 20 hostname > "$out/hosts.txt"
    python3 check.py hosts
    source "./$stage.sh"
    python3 check.py "$stage"
    echo finished > "$out/current"
    echo completed > "$out/benchmark.status"
}
case "$2" in submit) submit ;; status) status ;; run) run ;; *) exit 2 ;; esac
