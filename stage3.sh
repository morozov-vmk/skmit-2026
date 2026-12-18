#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export LC_ALL=C
out=results/stage3

load_mpi() {
    source /polusfs/setenv/setup.SMPI
}

if [[ $1 == submit ]]; then
    load_mpi
    mkdir -p results
    mkdir "$out"
    hostname > "$out/login-host"
    flags=(-O3 -std=c++11 -fno-fast-math -ffp-contract=off)
    wrapper=$(mpicxx --showme)
    read -r -a options <<< "$wrapper"
    g++ "${flags[@]}" profile.cpp -o "$out/serial"
    g++ "${flags[@]}" -DOMPI_SKIP_MPICXX=1 hybrid.cpp "${options[@]:1}" -o "$out/mpi"
    g++ "${flags[@]}" -DOMPI_SKIP_MPICXX=1 -fopenmp hybrid.cpp "${options[@]:1}" -o "$out/hybrid"
    export LSB_DEFAULTQUEUE=normal LSB_DEFAULT_RESREQ='span[hosts=1]'
    mpisubmit.pl -p 4 -t 8 -w 01:45 --stdout "$out/scheduler.%J.out" --stderr "$out/scheduler.%J.err" \
        /bin/hostname -- '> results/stage3/hosts.txt && bash stage3.sh run'
    exit
fi

if [[ $1 != run || ! ${LSB_JOBID:-} =~ ^[0-9]+$ ]]; then
    echo "Usage: bash stage3.sh submit" >&2
    exit 2
fi
load_mpi
mkdir "$out"/{fields,logs,raw}
printf 'job=%s\nqueue=%s\nworker=%s\nhosts=%s\nallocation=%s\n' \
    "$LSB_JOBID" "$LSB_QUEUE" "$(hostname)" "$LSB_HOSTS" "$LSB_MCPU_HOSTS" > "$out/metadata.txt"
lscpu > "$out/lscpu.txt"
cpulist=$(python3 check_stage3.py cpus)
echo "$cpulist" > "$out/affinity.txt"
available=$(awk -F, '{print NF}' "$out/affinity.txt")

measure() {
    local label=$1 mode=$2 m=$3 n=$4 p=$5 t=$6
    local row="$out/raw/$label.csv" log="$out/logs/$label.log"
    local args=("$m" "$n" 1e-8) command
    if [[ $label == *_r1 ]] && ((m==80 || (m==800 && t==8))); then
        args+=("$out/fields/$label.csv")
    fi
    export PCG_STEPS=0 PCG_PIN=0 OMP_NUM_THREADS=$t OMP_DYNAMIC=false OMP_PROC_BIND=false
    unset GOMP_CPU_AFFINITY OMP_PLACES OMP_WAIT_POLICY GOMP_SPINCOUNT
    if ((p*t > available)); then
        export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
    fi
    if [[ $mode == serial ]]; then
        command=(taskset -c "${cpulist%%,*}" "$out/serial")
    elif [[ $label == default_* ]]; then
        command=(mpiexec -np "$p" "$out/mpi")
    else
        export PCG_PIN=1
        command=(mpiexec --bind-to none -np "$p" taskset -c "$cpulist" "$out/$mode")
    fi
    echo "$label" "${command[@]}" "${args[@]}"
    "${command[@]}" "${args[@]}" > "$row" 2> "$log"
    python3 check_stage3.py row "$row" "$mode" "$m" "$n" "$p" "$t"
}

for rep in 1 2 3; do
    measure "serial_80_r$rep" serial 80 80 1 1
    for p in 1 2; do
        measure "hybrid_80_p${p}_t4_r$rep" hybrid 80 80 "$p" 4
    done
    order=(2 4)
    if ((rep==2)); then order=(4 2); fi
    for p in "${order[@]}"; do
        for binding in default pinned; do
            measure "${binding}_400_p${p}_r$rep" mpi 400 600 "$p" 1
        done
    done
    for m in 400 800; do
        n=$((3*m/2))
        p=$((m/200))
        measure "serial_${m}_r$rep" serial "$m" "$n" 1 1
        for t in 1 2 4 8; do
            measure "hybrid_${m}_p${p}_t${t}_r$rep" hybrid "$m" "$n" "$p" "$t"
        done
    done
done
python3 check_stage3.py verify
