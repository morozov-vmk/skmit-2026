#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export LC_ALL=C
part=$1
queue=short
extra=()
case "$part" in
    cpu) slots=20 ;;
    gpu)
        slots=2
        extra=(-gpu 'num=2:mode=exclusive_process')
        queue=normal ;;
    *) echo "Usage: bash cuda.sh cpu|gpu submit" >&2; exit 2 ;;
esac
out=results/$part
source /polusfs/setenv/setup.SMPI

if [[ $2 == submit ]]; then
    mkdir -p results
    mkdir "$out"
    hostname > "$out/login-host"
    python3 check_cuda.py plan "$part" > "$out/plan.txt"
    if [[ $part == gpu ]]; then
        cp Makefile cuda_solver.cu "$out/"
        make -C "$out" ARCH=sm_60 HOST_COMP=mpicc
    else
        flags=(-O3 -std=c++11 -fno-fast-math -ffp-contract=off)
        read -r -a opts <<< "$(mpicxx --showme)"
        g++ "${flags[@]}" profile.cpp -o "$out/serial"
        g++ "${flags[@]}" -fopenmp profile.cpp -o "$out/openmp"
        g++ "${flags[@]}" -DOMPI_SKIP_MPICXX=1 hybrid.cpp "${opts[@]:1}" -o "$out/mpi"
        g++ "${flags[@]}" -DOMPI_SKIP_MPICXX=1 -fopenmp hybrid.cpp "${opts[@]:1}" -o "$out/hybrid"
    fi
    bsub -q "$queue" -n "$slots" -R 'span[hosts=1]' -W 00:30 -J "$part" "${extra[@]}" \
        -o "$out/scheduler.%J.out" -e "$out/scheduler.%J.err" bash cuda.sh "$part" run
    exit
fi

[[ $2 == run && ${LSB_JOBID:-} =~ ^[0-9]+$ && $LSB_QUEUE == "$queue" ]] || exit 2
worker=$(hostname)
[[ $worker != "$(cat "$out/login-host")" && ${worker%%.*} != polus && ${worker%%.*} != polus-ib ]] || exit 2
mkdir "$out"/{fields,logs,raw}
printf 'job=%s\nqueue=%s\nworker=%s\nallocation=%s\n' \
    "$LSB_JOBID" "$LSB_QUEUE" "$worker" "$LSB_MCPU_HOSTS" > "$out/metadata.txt"
lscpu > "$out/lscpu.txt"
mpiexec --bind-to none -np "$slots" hostname > "$out/hosts.txt"
awk -v n="$slots" 'NR == 1 {h=$1} $1 != h {bad=1} END {exit (bad || NR != n)}' "$out/hosts.txt"
if [[ $part == cpu ]]; then
    python3 check_cuda.py cpus > "$out/affinity.txt"
    available=$(wc -l < "$out/affinity.txt")
else
    nvidia-smi > "$out/gpus.txt"
    mpiexec --bind-to none -np 2 "$out/cuda_solver" --capacity > "$out/capacity.txt"
fi

monitor=
stop_monitor() {
    if [[ -n $monitor ]]; then
        kill "$monitor" 2>/dev/null || true
        wait "$monitor" 2>/dev/null || true
        monitor=
    fi
}
trap stop_monitor EXIT
while read -r name mode m n p t steps <&7; do
    echo "$name"
    args=("$m" "$n" 1e-8)
    if ((steps == 0)); then args+=("$out/fields/$name.csv"); fi
    export PCG_STEPS=$steps PCG_PIN=0 OMP_NUM_THREADS=$t OMP_DYNAMIC=false OMP_PROC_BIND=false
    unset GOMP_CPU_AFFINITY OMP_PLACES OMP_WAIT_POLICY GOMP_SPINCOUNT
    if ((p*t > ${available:-160})); then export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0; fi
    cmd=("$out/$mode")
    case "$mode" in
        mpi|hybrid)
            export PCG_PIN=1
            cmd=(mpiexec --bind-to none -np "$p" "$out/$mode") ;;
        openmp)
            unset OMP_PROC_BIND
            export GOMP_CPU_AFFINITY=$(awk -v t="$t" '{a[NR-1]=$1} END {for(i=0;i<t;i++) printf "%s ",a[i%NR]}' "$out/affinity.txt") ;;
        cuda)
            cmd=(mpiexec --bind-to none -np "$p" "$out/cuda_solver")
            if ((steps > 0)); then
                stdbuf -oL nvidia-smi --query-gpu=timestamp,index,pci.bus_id,utilization.gpu,memory.used,memory.total \
                    --format=csv,noheader,nounits -lms 100 > "$out/logs/$name.gpu" &
                monitor=$!
            fi ;;
    esac
    "${cmd[@]}" "${args[@]}" > "$out/raw/$name.csv" 2> "$out/logs/$name.log"
    stop_monitor
done 7< "$out/plan.txt"
