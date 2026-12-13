#!/usr/bin/env bash
set -euo pipefail
cd /home/moems305/AdjointDiffusion
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
stamp=$(date +%Y%m%d_%H%M%S)
for spec in '12x16 128x192' '12x24 128x256' '12x12 128'; do
    read -r size grid <<< "$spec"
    candidates=(logs/sim-guided/wdm_tfln_xcut_bei_300_150_wdm_top${size}_${grid}_1310_1550_*/*best_structure_bin.npz)
    [[ ${#candidates[@]} -eq 1 && -f "${candidates[0]}" ]]
    report="reports/bei_top${size}_diff100_3d_sidewall_v2_${stamp}"
    mkdir -p "$report"
    /home/moems305/miniconda3/bin/conda run --no-capture-output -n meep \
        mpiexec -n 16 python -u scripts/wdm/audit_wdm_power.py \
        --npz "${candidates[0]}" \
        --platform "tfln_xcut_300_150_wdm_top${size}_${grid}_1310_1550_63_3d" \
        --wavelengths 1.31 1.55 --polarization TE --resolution 20 \
        --max-bands 1 --source-width-fraction 0.8 --maximum-run-time 120 \
        --output "$report/result.json" > "$report/run.log" 2>&1 &
    echo "$size pid=$! report=$report"
done
wait
