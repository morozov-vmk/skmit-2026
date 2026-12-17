for rep in 1 2 3; do
    save=no
    if ((rep==1)); then save=yes; fi
    measure "serial_80_r$rep" serial 80 80 1 1 0 "$save"
    for p in 1 2; do
        measure "hybrid_80_p${p}_t4_r$rep" hybrid 80 80 "$p" 4 0 "$save"
    done
    order=(2 4)
    if ((rep==2)); then order=(4 2); fi
    for p in "${order[@]}"; do
        for binding in default pinned; do
            measure "${binding}_400_p${p}_r$rep" mpi 400 600 "$p" 1 0 no
        done
    done
    for m in 400 800; do
        n=$((3*m/2))
        p=$((m/200))
        measure "serial_${m}_r$rep" serial "$m" "$n" 1 1 0 no
        for t in 1 2 4 8; do
            save=no
            if ((rep==1 && t==8 && m==800)); then save=yes; fi
            measure "hybrid_${m}_p${p}_t${t}_r$rep" hybrid "$m" "$n" "$p" "$t" 0 "$save"
        done
    done
done
