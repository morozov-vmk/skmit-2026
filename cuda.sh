nvidia-smi > "$out/gpus.txt"
mpiexec --bind-to none -np 2 ./cuda_solver --capacity > "$out/capacity.txt" 2> "$out/capacity.log"
python3 check.py sizes > "$out/sizes.txt"
cat "$out/sizes.txt"
python3 check.py cpus > "$out/affinity.txt"
for m in 80 400; do
    n=80
    if ((m==400)); then n=600; fi
    measure "serial_$m" serial "$m" "$n" 1 1 0 yes
    for p in 1 2; do
        measure "cuda_${m}_p$p" cuda "$m" "$n" "$p" 1 0 yes
    done
done
while read -r g m n steps <&7; do
    measure "cuda_g${g}_p$g" cuda "$m" "$n" "$g" 1 "$steps" no
    if ((g==1)); then measure cuda_g1_p2 cuda "$m" "$n" 2 1 "$steps" no; fi
    measure "mpi_g$g" mpi "$m" "$n" 20 1 "$steps" no
    measure "hybrid_g$g" hybrid "$m" "$n" 20 8 "$steps" no
    measure "openmp_g${g}_t20" openmp "$m" "$n" 1 20 "$steps" no
    measure "openmp_g${g}_t160" openmp "$m" "$n" 1 160 "$steps" no
    measure "serial_g$g" serial "$m" "$n" 1 1 "$steps" no
done 7< "$out/sizes.txt"
