#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export LC_ALL=C
out=results
id_file=$out/job-id
load_mpi() {
    source /polusfs/setenv/setup.SMPI
}
build_mpi() {
    local wrapper_info
    local -a mpi_options command
    wrapper_info=$(mpicxx --showme)
    read -r -a mpi_options <<< "$wrapper_info"
    command=(g++ -O3 -std=c++11 -fno-fast-math -ffp-contract=off -DOMPI_SKIP_MPICXX=1
        mpi_solver.cpp "${mpi_options[@]:1}" -o mpi_solver)
    "${command[@]}"
    printf '%q ' "${command[@]}"
    printf '\nmpicxx --showme: %s\n' "$wrapper_info"
}
submit() {
    mkdir -p "$out"
    exec 9>.submit-lock
    flock -x 9
    if [[ -s $id_file ]]; then printf 'Recorded job: %s\n' "$(cat "$id_file")"; return; fi
    if [[ ! -e .submission-started ]]; then
        load_mpi
        g++ -O3 -std=c++11 solver.cpp -o serial
        hostname > .submit-host
        {
            date -u
            hostname
            printf '%s\n' 'g++ -O3 -std=c++11 solver.cpp -o serial'
            build_mpi
            g++ --version
            mpiexec --version
            sha256sum solver.cpp mpi_solver.cpp serial mpi_solver
        } > "$out/build-info.txt"
        command -v bsub >/dev/null
        touch .submission-started
        bsub -q normal -J "${PWD##*/}" -n 32 -R 'span[ptile=16]' -W 02:55 \
            -o "$out/scheduler.%J.out" -e "$out/scheduler.%J.err" bash mpi_polus_job.sh run > "$out/submission.txt" 2>&1 || cat "$out/submission.txt" >&2
    fi
    local id
    id=$(sed -n 's/.*Job <\([0-9][0-9]*\)> is submitted.*/\1/p' "$out/submission.txt" 2>/dev/null || true)
    if [[ ! $id =~ ^[0-9]+$ ]]; then
        id=$(bjobs -a -J "${PWD##*/}" 2>/dev/null | awk '$1 ~ /^[0-9]+$/ {print $1}' || true)
    fi
    [[ $id =~ ^[0-9]+$ ]] || { printf 'No unique job ID. Check %s/submission.txt and bjobs before retrying.\n' "$out" >&2; return 1; }
    printf '%s\n' "$id" > "$id_file.tmp"
    mv "$id_file.tmp" "$id_file"
    printf 'Recorded job: %s\n' "$id"
}
status() {
    local id state progress marker
    id=$(cat "$id_file")
    [[ $id =~ ^[0-9]+$ ]] || return 1
    state=$(bjobs -a "$id" 2>/dev/null | awk -v job="$id" '$1 == job {print $3}' || true)
    marker=$(cat "$out/benchmark.status" 2>/dev/null || true)
    if [[ -z $state ]]; then
        case "$marker" in completed) state=DONE ;; failed) state=EXIT ;;
            *) if [[ -f $out/scheduler.$id.out ]] && grep -Eq 'Exited with exit code|Exited by signal|TERM_RUNLIMIT' "$out/scheduler.$id.out"; then state=EXIT; else state=UNKNOWN; fi ;;
        esac
    fi
    if [[ $state == DONE && $marker != completed ]]; then state=EXIT; fi
    if [[ $state == DONE || $state == EXIT ]]; then
        bjobs -l "$id" > "$out/bjobs.txt" 2>&1 || true
        bhist -l "$id" > "$out/bhist.txt" 2>&1 || true
    fi
    shopt -s nullglob
    local files=("$out"/raw/*.csv)
    printf 'MPI_STATUS %s %s %s\n' "$id" "$state" "${#files[@]}"
}
bench() {
    local mode=$1 m=$2 n=$3 p=$4 name rep raw
    local command args
    name=${mode}_${m}x${n}_p${p}
    if [[ $mode == mpi ]]; then command=(mpiexec -np "$p" ./mpi_solver); else command=(./serial); fi
    for rep in 1 2 3; do
        raw="$out/raw/${name}_r${rep}.csv"
        args=("$m" "$n" 1e-8)
        if [[ $rep == 1 && ( $m == 80 || ( $m == 800 && $p == 32 ) ) ]]; then args+=("$out/fields/$name.csv"); fi
        printf '%s repeat %s\n' "$name" "$rep"
        "${command[@]}" "${args[@]}" > "$raw.tmp"
        awk -F, -v mode="$mode" -v m="$m" -v n="$n" -v p="$p" '
            NR==1 {for(i=1;i<=NF;i++) col[$i]=i}
            NR==2 {ok=($1==mode && $(col["M"])==m && $(col["N"])==n && $(col["converged"])==1 && $(col[(mode=="mpi"?"processes":"threads")])==p)}
            END {exit !(NR==2 && ok)}' "$raw.tmp"
        mv "$raw.tmp" "$raw"
    done
}
run() {
    [[ ${LSB_JOBID:-} =~ ^[0-9]+$ ]] || { printf '%s\n' 'Submit this job through LSF.' >&2; return 2; }
    trap 'rc=$?; if ((rc!=0)); then echo failed > results/benchmark.status; fi' EXIT
    printf 'running\n' > "$out/benchmark.status"
    load_mpi
    mkdir -p "$out/raw" "$out/fields"
    {
        date -u
        hostname
        printf 'backend=polus\nLSB_JOBID=%s\nLSB_QUEUE=%s\nLSB_HOSTS=%s\nLSB_MCPU_HOSTS=%s\ndelta=1e-8\nrepeats=3\n' "$LSB_JOBID" "$LSB_QUEUE" "$LSB_HOSTS" "$LSB_MCPU_HOSTS"
        printf 'solver_sha256=%s\nmpi_solver_sha256=%s\n' "$(sha256sum solver.cpp | cut -d' ' -f1)" "$(sha256sum mpi_solver.cpp | cut -d' ' -f1)"
    } > "$out/metadata.txt"
    if [[ -n ${LSB_MCPU_HOSTS:-} ]]; then
        echo "$LSB_MCPU_HOSTS" | awk '{for(i=1;i<NF;i+=2) for(j=0;j<$(i+1);j++) print $i}' > "$out/allocated.txt"
    else
        printf '%s\n' $LSB_HOSTS > "$out/allocated.txt"
    fi
    hostname > "$out/worker.txt"
    local p m n hostfile
    for p in 0 1 2 4 8 16 32; do
        hostfile="$out/worker.txt"
        if [[ $p != 0 ]]; then hostfile="$out/hosts_p$p.txt"; mpiexec -np "$p" hostname > "$hostfile"; fi
        awk -v login="$(cat .submit-host)" -v expected="$((p==0?1:p))" '
            function short(h) {sub(/\..*/,"",h); sub(/-ib$/,"",h); return h}
            NR==FNR {slots[short($1)]++; total++; next}
            {h=short($1); count++; if(h==short(login) || ++used[h]>slots[h]) bad=1}
            END {exit !(total==32 && count==expected && !bad)}' "$out/allocated.txt" "$hostfile" || { printf 'Unexpected allocation for %s processes.\n' "$p" >&2; return 1; }
    done
    for m in 80 400 800; do
        case "$m" in 80) n=80; ranks=(1 2 4);; 400) n=600; ranks=(2 4 8 16);; 800) n=1200; ranks=(4 8 16 32);; esac
        bench serial "$m" "$n" 1
        for p in "${ranks[@]}"; do bench mpi "$m" "$n" "$p"; done
    done
    python3 - <<'PY'
import csv, math
from pathlib import Path
fields = Path('results/fields')
def read(name):
    with (fields / name).open() as stream:
        return list(csv.DictReader(stream))
ref = read('serial_80x80_p1.csv')
with open('results/verification.csv', 'w') as stream:
    writer = csv.writer(stream)
    writer.writerow(['processes', 'max_difference'])
    for p in (1, 2, 4):
        actual = read('mpi_80x80_p%d.csv' % p)
        if len(actual) != 81 * 81 or len(actual) != len(ref): raise ValueError('Incomplete field')
        err = 0.0
        for a, b in zip(actual, ref):
            delta = abs(float(a['u']) - float(b['u']))
            if not math.isfinite(delta) or a['inside'] != b['inside'] or any(abs(float(a[k])-float(b[k])) > 1e-13 for k in ('x','y')): raise ValueError('Grid mismatch or non-finite field')
            err = max(err, delta)
        if err > 1e-6: raise ValueError('MPI and serial fields differ')
        writer.writerow([p, err])
PY
    printf 'completed\n' > "$out/benchmark.status"
}
case "${1:-}" in build-mpi) load_mpi; build_mpi ;; submit) submit ;; status) status ;; run) run ;; *) exit 2 ;; esac
