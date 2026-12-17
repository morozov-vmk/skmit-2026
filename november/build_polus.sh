#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
compiler=${CXX:-g++}
"$compiler" -O3 -std=c++11 solver.cpp -o serial
"$compiler" -O3 -std=c++11 -fopenmp solver.cpp -o openmp
{
    date -u '+%Y-%m-%dT%H:%M:%SZ'
    hostname
    uname -a
    "$compiler" --version
    printf '%s\n' '-O3 -std=c++11' '-O3 -std=c++11 -fopenmp'
    sha256sum solver.cpp serial openmp
} > build-info.txt
