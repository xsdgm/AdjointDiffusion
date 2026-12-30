#!/usr/bin/env bash
# Hybrid 3-stage direct 3D gpmeep inverse-design + exact 4-band 3D verification & 6-face power audit
# for the 48x48 um2 4-channel X-cut TFLN WDM (400/200 nm, 70-deg sidewall, TE0).
#
#   Stage 1 (85 evals, ~8.6 h):  n_freqs=4 (1590/1570/1550/1530 nm), beta=1:20,4:20,8:15,16:15,32:15
#   Stage 2 (15 evals, ~3.3 h):  n_freqs=12 (+/-2 nm flat-top), beta=64:15 + DRC + binary gate
#   Stage 3 (~0.2 h):            Exact 4-band Zelmon dispersion 3D verify (+/-15 nm) + 6-face audit + plots
#
# Usage:
#   GPU_ID=1 bash launchers/bei_wdm/run_tfln_xcut_3d_400_200_wdm4_48x48_gpmeep.sh
#   RESUME=1 PIPELINE_DIR=logs/pipelines/... GPU_ID=1 bash launchers/bei_wdm/run_tfln_xcut_3d_400_200_wdm4_48x48_gpmeep.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MEEP_ENV="${MEEP_ENV:-/home/zhangqiling/miniconda3/envs/adjdiff}"
PY_BIN="${MEEP_ENV}/bin/python"
GPU_ID="${GPU_ID:-1}"
RESUME="${RESUME:-0}"
PIPELINE_STAMP="${PIPELINE_STAMP:-$(date +%Y%m%d_%H%M%S)}"
INIT_SRC="${INIT_SRC:-${REPO_ROOT}/logs/pipelines/wdm4_400_200_48x48_l2_20261228_022553/init_wdm4_48x48.npz}"
PLATFORM_3D="tfln_xcut_400_200_wdm4_48x48_3d"

PIPELINE_DIR="${PIPELINE_DIR:-${REPO_ROOT}/logs/pipelines/wdm4_400_200_48x48_3d_gpmeep_${PIPELINE_STAMP}}"
mkdir -p "${PIPELINE_DIR}" "${REPO_ROOT}/logs/pipelines"
ln -sfn "${PIPELINE_DIR}" "${REPO_ROOT}/logs/pipelines/latest_wdm4_400_200_48x48_3d_gpmeep"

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

INIT_NPZ="${PIPELINE_DIR}/init_wdm4_48x48.npz"
if [[ ! -f "${INIT_NPZ}" ]]; then
    cp "${INIT_SRC}" "${INIT_NPZ}"
fi

{
    echo "=== Direct 3D gpmeep WDM4 48x48 HYBRID pipeline ($(date -Iseconds)) ==="
    echo "PIPELINE_DIR=${PIPELINE_DIR}"
    echo "GPU_ID=${GPU_ID} RESUME=${RESUME} MEEP_ENV=${MEEP_ENV} MEEP_PRECISION=${MEEP_PRECISION}"
    echo "INIT_NPZ=${INIT_NPZ}"
    nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=gpu_bus_id,pid,process_name,used_memory --format=csv
} 2>&1 | tee -a "${PIPELINE_DIR}/pipeline.log"

STAGE1_DIR="${PIPELINE_DIR}/stage1_3d_res10_4freq"
STAGE2_DIR="${PIPELINE_DIR}/stage2_3d_res10_12freq_drc"
VERIFY_DIR="${PIPELINE_DIR}/verify"
mkdir -p "${STAGE1_DIR}" "${STAGE2_DIR}" "${VERIFY_DIR}"

RESUME_ARGS=()
if [[ "${RESUME}" == "1" ]]; then
    RESUME_ARGS+=(--resume)
fi

if [[ "${RESUME}" == "1" && -f "${STAGE1_DIR}/status.txt" && "$(cat "${STAGE1_DIR}/status.txt")" == "completed" ]]; then
    echo "=== [Stage 1] already completed, skipping ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
else
    echo "=== [Stage 1] 3D gpmeep res=10 4-freq L-BFGS-B (1:20,4:20,8:15,16:15,32:15, R=0.25) ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
    printf 'running-stage1-3d-4freq\n' > "${PIPELINE_DIR}/status.txt"
    "${PY_BIN}" -u scripts/wdm/optimize_wdm4_48x48_3d_gpu.py \
        --init-npz "${INIT_NPZ}" \
        --out-dir "${STAGE1_DIR}" \
        --platform "${PLATFORM_3D}" \
        --physical-gpu "${GPU_ID}" \
        --resolution 10 \
        --max-run-time 240 \
        --decay-by 1e-6 \
        --band-half-nm 0.0 \
        --cross-weight 4.0 \
        --filter-radius-um 0.25 \
        --beta-schedule "1:20,4:20,8:15,16:15,32:15" \
        --lbfgs-maxcor 10 \
        --lbfgs-maxls 6 \
        --min-selection-beta 16.0 \
        --trust-radius 1.0 \
        --check-gradient \
        --gradient-check-step 2e-3 \
        --gradient-check-max-rel-err 0.10 \
        "${RESUME_ARGS[@]}" \
        2>&1 | tee -a "${PIPELINE_DIR}/stage1.log"
fi

if [[ "${RESUME}" == "1" && -f "${STAGE2_DIR}/status.txt" && "$(cat "${STAGE2_DIR}/status.txt")" == "completed" ]]; then
    echo "=== [Stage 2] already completed, skipping ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
else
    echo "=== [Stage 2] 3D gpmeep res=10 12-freq (+/-2nm) DRC polish (64:15) + binary gate ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
    printf 'running-stage2-3d-12freq-drc\n' > "${PIPELINE_DIR}/status.txt"
    "${PY_BIN}" -u scripts/wdm/optimize_wdm4_48x48_3d_gpu.py \
        --init-npz "${INIT_NPZ}" \
        --init-from-latent-state "${STAGE1_DIR}/refine_state.npz" \
        --out-dir "${STAGE2_DIR}" \
        --platform "${PLATFORM_3D}" \
        --physical-gpu "${GPU_ID}" \
        --resolution 10 \
        --max-run-time 240 \
        --decay-by 1e-6 \
        --band-half-nm 2.0 \
        --cross-weight 4.0 \
        --filter-radius-um 0.25 \
        --beta-schedule "64:15" \
        --lbfgs-maxcor 10 \
        --lbfgs-maxls 6 \
        --min-selection-beta 64.0 \
        --trust-radius 1.0 \
        --drc-on-last-stage \
        --drc-target-ratio 0.20 \
        --run-binary-gate \
        "${RESUME_ARGS[@]}" \
        2>&1 | tee -a "${PIPELINE_DIR}/stage2.log"
fi
if [[ -f "${STAGE2_DIR}/status.txt" && "$(cat "${STAGE2_DIR}/status.txt")" == "completed" ]]; then
    rm -f "${STAGE1_DIR}/refine_state.npz" "${STAGE1_DIR}/best_structure.npz"
fi

echo "=== [Stage 3] Exact 4-band 3D gpmeep verification (res=10, +/-15nm) + 6-face power audit + plots ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
printf 'running-verify-3d-gpmeep\n' > "${PIPELINE_DIR}/status.txt"
"${PY_BIN}" -u scripts/wdm/verify_wdm4_48x48_3d_gpu.py \
    --binary-npz "${STAGE2_DIR}/best_binary_verified.npz" \
    --out-dir "${VERIFY_DIR}" \
    --platform-3d "${PLATFORM_3D}" \
    --resolution-3d 10 \
    --max-run-time-3d 280 \
    --history-csv "${STAGE1_DIR}/history.csv" \
    --stage2-history-csv "${STAGE2_DIR}/history.csv" \
    --binary-meta "${STAGE2_DIR}/best_binary_verified_meta.json" \
    --physical-gpu "${GPU_ID}" \
    2>&1 | tee -a "${PIPELINE_DIR}/verify.log"

printf 'completed\n' > "${PIPELINE_DIR}/status.txt"
echo "=== COMPLETED: ${PIPELINE_DIR} ($(date -Iseconds)) ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
