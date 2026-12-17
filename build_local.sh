#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -ne 0 ]]; then
    printf '%s\n' 'Usage: ./build_local.sh' >&2
    exit 2
fi
system=$(uname -s)
if [[ -n ${CXX:-} ]]; then
    compiler=$CXX
elif [[ $system == Darwin ]]; then
    compiler=clang++
else
    compiler=g++
fi
if ! command -v "$compiler" >/dev/null 2>&1; then
    printf 'Compiler not found: %s\n' "$compiler" >&2
    exit 2
fi
compiler_version=$("$compiler" --version)
flags=(-O3 -std=c++11)
omp_flags=(-fopenmp)
omp_link=()
omp_prefix=${OMP_PREFIX:-}
if [[ $system == Darwin && $compiler_version == *clang* ]]; then
    if [[ -z $omp_prefix ]] && command -v brew >/dev/null 2>&1; then
        omp_prefix=$(brew --prefix libomp 2>/dev/null || true)
    fi
    if [[ -z $omp_prefix || ! -f $omp_prefix/include/omp.h || ! -f $omp_prefix/lib/libomp.dylib ]]; then
        if [[ -n ${OMP_PREFIX:-} ]]; then
            printf 'libomp not found in OMP_PREFIX: %s\n' "$OMP_PREFIX" >&2
            exit 2
        fi
        omp_prefix=../tmp/toolchain/libomp/23.1.4
    fi
    if [[ ! -f $omp_prefix/include/omp.h || ! -f $omp_prefix/lib/libomp.dylib ]]; then
        printf '%s\n' 'libomp not found. Set OMP_PREFIX to a directory containing include/omp.h and lib/libomp.dylib.' >&2
        exit 2
    fi
    omp_prefix=$(cd "$omp_prefix" && pwd -P)
    omp_flags=(-Xpreprocessor -fopenmp -I"$omp_prefix/include")
    omp_link=(-L"$omp_prefix/lib" "-Wl,-rpath,$omp_prefix/lib" -lomp)
fi
mkdir -p bin/local
serial_command=("$compiler" "${flags[@]}" solver.cpp -o bin/local/serial)
openmp_command=("$compiler" "${flags[@]}" "${omp_flags[@]}" solver.cpp -o bin/local/openmp)
if [[ $system == Darwin && $compiler_version == *clang* ]]; then
    openmp_command+=("${omp_link[@]}")
fi
"${serial_command[@]}"
"${openmp_command[@]}"
{
    date -u '+%Y-%m-%dT%H:%M:%SZ'
    hostname
    uname -a
    printf '%s\n' "$compiler_version"
    printf 'serial: '
    printf '%q ' "${serial_command[@]}"
    printf '\nopenmp: '
    printf '%q ' "${openmp_command[@]}"
    printf '\n'
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum solver.cpp bin/local/serial bin/local/openmp
    else
        shasum -a 256 solver.cpp bin/local/serial bin/local/openmp
    fi
} > build-info-local.txt
printf '%s\n' 'Built bin/local/serial and bin/local/openmp.'
