#!/usr/bin/env bash
# Hybrid 3D Inverse-Designed + Cascaded 1->2->4 AMZI 4-channel X-cut TFLN WDM
# (LOCKED 300 nm film / 150 nm etch / 150 nm slab, 70-deg sidewall, 0.80 um WG,
#  exact 4-band Zelmon dispersion, 0.2 dB/cm loss, min_line>=220nm, min_gap>=300nm).
#
#   Stage 1: Optimize & exact-4-band res=20 verify broadband 1x2 50:50 splitter (12x5 um2)
#   Stage 2: Optimize & exact-4-band res=20 verify broadband 2x2 3-dB coupler (22x6 um2)
#   Stage 3: 3D FDTD calibrate 3 smooth 4-arc delay arms (res=12), compute Tier A
#            cascade S-matrix, run Tier B monolithic 3D FDTD block verification (res=10),
#            save full binary mask & 4 publication-quality plots.
#
# Usage:
#   GPU_ID=3 R_BEND=35 bash launchers/bei_wdm/run_tfln_xcut_3d_300_150_hybrid_amzi_wdm4.sh
#   RESUME=1 PIPELINE_DIR=logs/pipelines/... GPU_ID=3 R_BEND=35 bash launchers/bei_wdm/run_tfln_xcut_3d_300_150_hybrid_amzi_wdm4.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MEEP_ENV="${MEEP_ENV:-/home/zhangqiling/miniconda3/envs/adjdiff}"
PY_BIN="${MEEP_ENV}/bin/python"
GPU_ID="${GPU_ID:-3}"
R_BEND="${R_BEND:-35}"
RESUME="${RESUME:-0}"
PIPELINE_STAMP="${PIPELINE_STAMP:-$(date +%Y%m%d_%H%M%S)}"

PIPELINE_DIR="${PIPELINE_DIR:-${REPO_ROOT}/logs/pipelines/wdm4_300_150_hybrid_amzi_3d_${PIPELINE_STAMP}}"
mkdir -p "${PIPELINE_DIR}" "${REPO_ROOT}/logs/pipelines"
ln -sfn "${PIPELINE_DIR}" "${REPO_ROOT}/logs/pipelines/latest_wdm4_300_150_hybrid_amzi_3d"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export MEEP_BACKEND=cuda
export MEEP_ALLOW_CPU_FALLBACK=0
export MEEP_PRECISION="${MEEP_PRECISION:-single}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}"
export PYTHONPATH="${REPO_ROOT}"
export LD_LIBRARY_PATH="${MEEP_ENV}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

cd "${REPO_ROOT}"

C1_DIR="${PIPELINE_DIR}/stage1_coupler_1x2_res20"
C2_DIR="${PIPELINE_DIR}/stage2_coupler_2x2_res20"
AMZI_DIR="${PIPELINE_DIR}/stage3_hybrid_amzi_verify"
mkdir -p "${C1_DIR}" "${C2_DIR}" "${AMZI_DIR}"

{
    echo "=== Hybrid 3D Inverse + Cascaded AMZI WDM4 (300/150 nm, R_bend=${R_BEND} um) ($(date -Iseconds)) ==="
    echo "PIPELINE_DIR=${PIPELINE_DIR} GPU_ID=${GPU_ID} RESUME=${RESUME}"
    nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=gpu_bus_id,pid,process_name,used_memory --format=csv
} 2>&1 | tee -a "${PIPELINE_DIR}/pipeline.log"

RESUME_ARGS=()
if [[ "${RESUME}" == "1" ]]; then
    RESUME_ARGS+=(--resume)
fi

if [[ "${RESUME}" == "1" && -f "${C1_DIR}/status.txt" && "$(cat "${C1_DIR}/status.txt")" == "completed" ]]; then
    echo "=== [Stage 1] 1x2 coupler already completed, skipping ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
else
    echo "=== [Stage 1] Broadband 1x2 50:50 splitter (12x5 um2, res=20, 70deg, 220/300 DRC) ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
    printf 'running-stage1-1x2\n' > "${PIPELINE_DIR}/status.txt"
    "${PY_BIN}" -u scripts/wdm/optimize_hybrid_coupler_3d_gpu.py \
        --kind 1x2 \
        --out-dir "${C1_DIR}" \
        --physical-gpu "${GPU_ID}" \
        --resolution 20 \
        --max-run-time 90 \
        --decay-by 1e-6 \
        --filter-radius-um 0.30 \
        --beta-schedule "4:10,16:12,64:12,128:12" \
        --constraint-c 1.0 \
        --eta-e 0.70 \
        --eta-d 0.22 \
        --drc-grad-ratio 0.15 \
        --drc-w-max 2000.0 \
        --clean-max-speck-px 4 \
        --clean-fom-tol 0.005 \
        --check-gradient \
        --gradient-check-step 2e-3 \
        --gradient-check-max-rel-err 0.10 \
        --verify-after \
        "${RESUME_ARGS[@]}" \
        2>&1 | tee -a "${PIPELINE_DIR}/stage1_1x2.log"
fi
if [[ -f "${C1_DIR}/status.txt" && "$(cat "${C1_DIR}/status.txt")" == "completed" ]]; then
    rm -f "${C1_DIR}/refine_state.npz"
fi

if [[ "${RESUME}" == "1" && -f "${C2_DIR}/status.txt" && "$(cat "${C2_DIR}/status.txt")" == "completed" ]]; then
    echo "=== [Stage 2] 2x2 coupler already completed, skipping ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
else
    echo "=== [Stage 2] Broadband 2x2 3-dB coupler (22x6 um2, res=20, 70deg, 220/300 DRC) ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
    printf 'running-stage2-2x2\n' > "${PIPELINE_DIR}/status.txt"
    "${PY_BIN}" -u scripts/wdm/optimize_hybrid_coupler_3d_gpu.py \
        --kind 2x2 \
        --out-dir "${C2_DIR}" \
        --physical-gpu "${GPU_ID}" \
        --resolution 20 \
        --max-run-time 110 \
        --decay-by 1e-6 \
        --filter-radius-um 0.30 \
        --beta-schedule "4:12,16:14,64:14,128:14" \
        --constraint-c 1.0 \
        --eta-e 0.70 \
        --eta-d 0.22 \
        --drc-grad-ratio 0.15 \
        --drc-w-max 2000.0 \
        --clean-max-speck-px 4 \
        --clean-fom-tol 0.005 \
        --check-gradient \
        --gradient-check-step 2e-3 \
        --gradient-check-max-rel-err 0.10 \
        --verify-after \
        "${RESUME_ARGS[@]}" \
        2>&1 | tee -a "${PIPELINE_DIR}/stage2_2x2.log"
fi

echo "=== [Stage 3] 3D AMZI calibration (R_bend=${R_BEND} um, res=12) + Tier A/B verification ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
printf 'running-stage3-amzi-verify\n' > "${PIPELINE_DIR}/status.txt"
"${PY_BIN}" -u scripts/wdm/assemble_verify_hybrid_amzi_3d_gpu.py \
    --coupler-1x2-dir "${C1_DIR}" \
    --coupler-2x2-dir "${C2_DIR}" \
    --out-dir "${AMZI_DIR}" \
    --physical-gpu "${GPU_ID}" \
    --r-bend "${R_BEND}" \
    --res-cal 12 \
    --res-mono 10 \
    2>&1 | tee -a "${PIPELINE_DIR}/stage3_amzi.log"

printf 'completed\n' > "${PIPELINE_DIR}/status.txt"
echo "=== COMPLETED: ${PIPELINE_DIR} ($(date -Iseconds)) ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
