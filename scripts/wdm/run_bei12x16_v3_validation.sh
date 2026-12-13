#!/usr/bin/env bash
set -euo pipefail
cd /home/moems305/AdjointDiffusion
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source_dir=logs/sim-guided/wdm_tfln_xcut_bei_300_150_wdm_top12x16_128x192_1310_1550_img=128x192_tsr=100_class=0_eta=0.5_wdm_top12x16_img128x192_bei_sharedmap_v3_seed20261101_100step_20260909_205351
rg -q '^sampling complete$' "$source_dir/log.txt"
report="reports/bei_top12x16_sharedmap_v3_best_binary_3d_mpi32_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$report"
echo "3D validation output: $report"
exec /home/moems305/miniconda3/bin/conda run --no-capture-output -n meep \
    mpiexec -n 32 python -u scripts/wdm/audit_wdm_power.py \
    --npz "$source_dir/best_structure_bin.npz" \
    --platform tfln_xcut_300_150_wdm_top12x16_128x192_1310_1550_63_3d \
    --wavelengths 1.31 1.55 --polarization TE --resolution 20 \
    --max-bands 1 --source-width-fraction 0.8 --maximum-run-time 120 \
    --output "$report/result.json" > "$report/run.log" 2>&1
