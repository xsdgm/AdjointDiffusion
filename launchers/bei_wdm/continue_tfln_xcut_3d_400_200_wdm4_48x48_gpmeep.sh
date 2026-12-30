#!/usr/bin/env bash
# Continuation 70-eval direct 3D gpmeep pipeline for 48x48 um2 4-ch X-cut TFLN WDM.
#
# Warm-starts from completed Stage 2 refine_state.npz (beta=64, FOM=-0.4108,
# T=[43.2, 32.9, 33.7, 43.0]%, 67.2% latent still in [0.45, 0.55]):
#   Stage 3a (60 evals, ~5.0 h): n_freqs=4, cross_weight=6.0, beta=64:35,128:25
#   Stage 3b (10 evals, ~1.8 h): n_freqs=12 (+/-2 nm), cross_weight=6.0, beta=128:10 + DRC
#                                + strict binary gate + 3D-verified <=4px speck cleanup
#   Stage 4  (~0.2 h):           Exact 4-band Zelmon dispersion 3D verify (+/-15 nm)
#                                + 6-face closed-box power audit + 5 plots (stitched Stages 1-3b)
#
# Usage:
#   GPU_ID=2 bash launchers/bei_wdm/continue_tfln_xcut_3d_400_200_wdm4_48x48_gpmeep.sh
#   RESUME=1 PIPELINE_DIR=logs/pipelines/... GPU_ID=2 bash launchers/bei_wdm/continue_tfln_xcut_3d_400_200_wdm4_48x48_gpmeep.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MEEP_ENV="${MEEP_ENV:-/home/zhangqiling/miniconda3/envs/adjdiff}"
PY_BIN="${MEEP_ENV}/bin/python"
GPU_ID="${GPU_ID:-2}"
RESUME="${RESUME:-0}"
PIPELINE_STAMP="${PIPELINE_STAMP:-$(date +%Y%m%d_%H%M%S)}"
PREV_PIPELINE="${PREV_PIPELINE:-${REPO_ROOT}/logs/pipelines/wdm4_400_200_48x48_3d_gpmeep_20261228_215736}"
PREV_STATE="${PREV_PIPELINE}/stage2_3d_res10_12freq_drc/refine_state.npz"
INIT_SRC="${PREV_PIPELINE}/init_wdm4_48x48.npz"
PLATFORM_3D="tfln_xcut_400_200_wdm4_48x48_3d"

PIPELINE_DIR="${PIPELINE_DIR:-${REPO_ROOT}/logs/pipelines/wdm4_400_200_48x48_3d_gpmeep_cont_${PIPELINE_STAMP}}"
mkdir -p "${PIPELINE_DIR}" "${REPO_ROOT}/logs/pipelines"
ln -sfn "${PIPELINE_DIR}" "${REPO_ROOT}/logs/pipelines/latest_wdm4_400_200_48x48_3d_gpmeep_cont"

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
    echo "=== Direct 3D gpmeep WDM4 48x48 CONTINUATION pipeline ($(date -Iseconds)) ==="
    echo "PIPELINE_DIR=${PIPELINE_DIR}"
    echo "PREV_PIPELINE=${PREV_PIPELINE}"
    echo "PREV_STATE=${PREV_STATE}"
    echo "GPU_ID=${GPU_ID} RESUME=${RESUME} MEEP_ENV=${MEEP_ENV} MEEP_PRECISION=${MEEP_PRECISION}"
    echo "INIT_NPZ=${INIT_NPZ}"
    nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=gpu_bus_id,pid,process_name,used_memory --format=csv
} 2>&1 | tee -a "${PIPELINE_DIR}/pipeline.log"

STAGE3A_DIR="${PIPELINE_DIR}/stage3a_3d_res10_4freq_b64_128"
STAGE3B_DIR="${PIPELINE_DIR}/stage3b_3d_res10_12freq_b128_drc"
VERIFY_DIR="${PIPELINE_DIR}/verify"
mkdir -p "${STAGE3A_DIR}" "${STAGE3B_DIR}" "${VERIFY_DIR}"

RESUME_ARGS=()
if [[ "${RESUME}" == "1" ]]; then
    RESUME_ARGS+=(--resume)
fi

if [[ "${RESUME}" == "1" && -f "${STAGE3A_DIR}/status.txt" && "$(cat "${STAGE3A_DIR}/status.txt")" == "completed" ]]; then
    echo "=== [Stage 3a] already completed, skipping ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
else
    echo "=== [Stage 3a] 3D gpmeep res=10 4-freq L-BFGS-B (64:35,128:25, cross_weight=6.0, R=0.25) ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
    printf 'running-stage3a-3d-4freq\n' > "${PIPELINE_DIR}/status.txt"
    "${PY_BIN}" -u scripts/wdm/optimize_wdm4_48x48_3d_gpu.py \
        --init-npz "${INIT_NPZ}" \
        --init-from-latent-state "${PREV_STATE}" \
        --out-dir "${STAGE3A_DIR}" \
        --platform "${PLATFORM_3D}" \
        --physical-gpu "${GPU_ID}" \
        --resolution 10 \
        --max-run-time 240 \
        --decay-by 1e-6 \
        --band-half-nm 0.0 \
        --cross-weight 6.0 \
        --filter-radius-um 0.25 \
        --beta-schedule "64:35,128:25" \
        --lbfgs-maxcor 12 \
        --lbfgs-maxls 6 \
        --min-selection-beta 64.0 \
        --trust-radius 1.0 \
        "${RESUME_ARGS[@]}" \
        2>&1 | tee -a "${PIPELINE_DIR}/stage3a.log"
fi

if [[ "${RESUME}" == "1" && -f "${STAGE3B_DIR}/status.txt" && "$(cat "${STAGE3B_DIR}/status.txt")" == "completed" ]]; then
    echo "=== [Stage 3b] already completed, skipping ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
else
    echo "=== [Stage 3b] 3D gpmeep res=10 12-freq (+/-2nm) DRC polish (128:10, cross_weight=6.0) + binary gate + <=4px cleanup ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
    printf 'running-stage3b-3d-12freq-drc\n' > "${PIPELINE_DIR}/status.txt"
    "${PY_BIN}" -u scripts/wdm/optimize_wdm4_48x48_3d_gpu.py \
        --init-npz "${INIT_NPZ}" \
        --init-from-latent-state "${STAGE3A_DIR}/refine_state.npz" \
        --out-dir "${STAGE3B_DIR}" \
        --platform "${PLATFORM_3D}" \
        --physical-gpu "${GPU_ID}" \
        --resolution 10 \
        --max-run-time 240 \
        --decay-by 1e-6 \
        --band-half-nm 2.0 \
        --cross-weight 6.0 \
        --filter-radius-um 0.25 \
        --beta-schedule "128:10" \
        --lbfgs-maxcor 10 \
        --lbfgs-maxls 6 \
        --min-selection-beta 128.0 \
        --trust-radius 1.0 \
        --drc-on-last-stage \
        --drc-target-ratio 0.20 \
        --run-binary-gate \
        --clean-max-speck-px 4 \
        --clean-fom-tol 0.005 \
        "${RESUME_ARGS[@]}" \
        2>&1 | tee -a "${PIPELINE_DIR}/stage3b.log"
fi
if [[ -f "${STAGE3B_DIR}/status.txt" && "$(cat "${STAGE3B_DIR}/status.txt")" == "completed" ]]; then
    rm -f "${STAGE3A_DIR}/refine_state.npz" "${STAGE3A_DIR}/best_structure.npz"
fi

echo "=== [Stage 4] Exact 4-band 3D gpmeep verification (res=10, +/-15nm) + 6-face power audit + plots ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
printf 'running-verify-3d-gpmeep\n' > "${PIPELINE_DIR}/status.txt"
"${PY_BIN}" -u scripts/wdm/verify_wdm4_48x48_3d_gpu.py \
    --binary-npz "${STAGE3B_DIR}/best_binary_verified.npz" \
    --out-dir "${VERIFY_DIR}" \
    --platform-3d "${PLATFORM_3D}" \
    --resolution-3d 10 \
    --max-run-time-3d 280 \
    --history-csv "${PREV_PIPELINE}/stage1_3d_res10_4freq/history.csv" \
    --stage2-history-csv "${PREV_PIPELINE}/stage2_3d_res10_12freq_drc/history.csv" \
    --extra-history-csvs "${STAGE3A_DIR}/history.csv,${STAGE3B_DIR}/history.csv" \
    --binary-meta "${STAGE3B_DIR}/best_binary_verified_meta.json" \
    --physical-gpu "${GPU_ID}" \
    2>&1 | tee -a "${PIPELINE_DIR}/verify.log"

printf 'completed\n' > "${PIPELINE_DIR}/status.txt"
echo "=== COMPLETED: ${PIPELINE_DIR} ($(date -Iseconds)) ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
