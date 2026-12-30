#!/usr/bin/env bash
# Direct 3D gpmeep 100-eval topology + immediate 220/300 nm DRC refinement pipeline
# for the SAME-AREA 64x36 um2 4-channel X-cut TFLN WDM (300/150/150 nm,
# 70-deg sidewall, TE0, 1530 / 1550 / 1570 / 1590 nm).
#
#   Stage 1 (80 evals):  n_freqs=4, R=0.30 um, beta=1:12,4:14,8:16,16:18,32:20, rt=300
#   Stage 2 (20 evals):  n_freqs=4, R=0.30 um, beta=64:20, rt=300  --> 100-eval main run
#   Stage 3 (20 evals):  n_freqs=4, R=0.30 um, DRC (min_line>=220 nm, min_gap>=300 nm)
#                        beta=64:10,128:10, eta_e=0.70, eta_d=0.22, drc_target_ratio=0.40
#   Stage 4 (10 evals):  n_freqs=12 (+/-2 nm), R=0.30 um, beta=128:10, drc_target_ratio=0.60
#                        + strict binary gate + <=4px cleanup + hard 220/300 nm DRC repair gate
#   Stage 5:             Exact 4-band Zelmon dispersion 3D verify (+/-15 nm, rt=340)
#                        + 6-face closed-box audit + 220/300 nm & 70/63 deg EDT + 5 plots
#
# Usage:
#   GPU_ID=2 bash launchers/bei_wdm/run_tfln_xcut_3d_300_150_wdm4_64x36_gpmeep.sh
#   RESUME=1 PIPELINE_DIR=logs/pipelines/... GPU_ID=2 bash launchers/bei_wdm/run_tfln_xcut_3d_300_150_wdm4_64x36_gpmeep.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MEEP_ENV="${MEEP_ENV:-/home/zhangqiling/miniconda3/envs/adjdiff}"
PY_BIN="${MEEP_ENV}/bin/python"
GPU_ID="${GPU_ID:-2}"
RESUME="${RESUME:-0}"
PIPELINE_STAMP="${PIPELINE_STAMP:-$(date +%Y%m%d_%H%M%S)}"
INIT_SRC="${INIT_SRC:-${REPO_ROOT}/logs/pipelines/wdm4_400_200_48x48_l2_20261228_022553/init_wdm4_48x48.npz}"
PLATFORM_3D="tfln_xcut_300_150_wdm4_64x36_3d"

PIPELINE_DIR="${PIPELINE_DIR:-${REPO_ROOT}/logs/pipelines/wdm4_300_150_64x36_3d_drc220_300_${PIPELINE_STAMP}}"
mkdir -p "${PIPELINE_DIR}" "${REPO_ROOT}/logs/pipelines"
ln -sfn "${PIPELINE_DIR}" "${REPO_ROOT}/logs/pipelines/latest_wdm4_300_150_64x36_3d_gpmeep"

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

INIT_NPZ="${PIPELINE_DIR}/init_wdm4_64x36.npz"
if [[ ! -f "${INIT_NPZ}" ]]; then
    "${PY_BIN}" -c "
import numpy as np
from skimage.transform import resize
import sys
sys.path.insert(0, '${REPO_ROOT}')
from guided_diffusion.pbs_platform import get_pbs_platform_config
from guided_diffusion.pbs_builder import apply_fixed_port_mask

cfg = get_pbs_platform_config('${PLATFORM_3D}')
with np.load('${INIT_SRC}') as z:
    k = 'arr_0' if 'arr_0' in z.files else z.files[0]
    raw = np.squeeze(np.asarray(z[k], dtype=np.float64))
if np.nanmax(raw) > 1.0:
    raw = raw / 255.0
# Strip fixed ports before resizing to rectangular 640x360 so only pure 0.50 +/- 0.03 prior is scaled.
interior = raw[10:-10, 10:-10]
scaled = resize(interior, (cfg.grid_nx, cfg.grid_ny), order=1, mode='reflect', anti_aliasing=True)
scaled = np.clip(scaled, 0.0, 1.0)
scaled = apply_fixed_port_mask(scaled, cfg)
payload = np.rint(scaled * 255.0).astype(np.uint8)[None, :, :, None]
np.savez_compressed('${INIT_NPZ}', arr_0=payload)
print(f'[init-64x36] saved ${INIT_NPZ} shape={payload.shape} min={scaled.min():.4f} max={scaled.max():.4f} mean={scaled.mean():.4f}')
"
fi

{
    echo "=== Direct 3D gpmeep WDM4 64x36 (300/150 nm, DRC line>=220nm gap>=300nm) ($(date -Iseconds)) ==="
    echo "PIPELINE_DIR=${PIPELINE_DIR}"
    echo "PLATFORM_3D=${PLATFORM_3D} GPU_ID=${GPU_ID} RESUME=${RESUME}"
    echo "INIT_NPZ=${INIT_NPZ}"
    nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=gpu_bus_id,pid,process_name,used_memory --format=csv
} 2>&1 | tee -a "${PIPELINE_DIR}/pipeline.log"

STAGE1_DIR="${PIPELINE_DIR}/stage1_3d_res10_4freq_b1_32"
STAGE2_DIR="${PIPELINE_DIR}/stage2_3d_res10_4freq_b64"
STAGE3_DIR="${PIPELINE_DIR}/stage3_3d_res10_drc220_300_4freq"
STAGE4_DIR="${PIPELINE_DIR}/stage4_3d_res10_drc220_300_12freq"
VERIFY_DIR="${PIPELINE_DIR}/verify"
mkdir -p "${STAGE1_DIR}" "${STAGE2_DIR}" "${STAGE3_DIR}" "${STAGE4_DIR}" "${VERIFY_DIR}"

RESUME_ARGS=()
if [[ "${RESUME}" == "1" ]]; then
    RESUME_ARGS+=(--resume)
fi

if [[ "${RESUME}" == "1" && -f "${STAGE1_DIR}/status.txt" && "$(cat "${STAGE1_DIR}/status.txt")" == "completed" ]]; then
    echo "=== [Stage 1] already completed, skipping ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
else
    echo "=== [Stage 1] 64x36 300/150 3D res=10 4-freq (1:12,4:14,8:16,16:18,32:20, R=0.30, rt=300) ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
    printf 'running-stage1-64x36-b1-32\n' > "${PIPELINE_DIR}/status.txt"
    "${PY_BIN}" -u scripts/wdm/optimize_wdm4_48x48_3d_gpu.py \
        --init-npz "${INIT_NPZ}" \
        --out-dir "${STAGE1_DIR}" \
        --platform "${PLATFORM_3D}" \
        --physical-gpu "${GPU_ID}" \
        --resolution 10 \
        --max-run-time 300 \
        --decay-by 1e-6 \
        --band-half-nm 0.0 \
        --cross-weight 5.0 \
        --filter-radius-um 0.30 \
        --beta-schedule "1:12,4:14,8:16,16:18,32:20" \
        --lbfgs-maxcor 12 \
        --lbfgs-maxls 6 \
        --min-selection-beta 16.0 \
        --trust-radius 1.0 \
        --check-gradient \
        --gradient-check-step 2e-3 \
        --gradient-check-dir aligned \
        --gradient-check-max-rel-err 0.10 \
        "${RESUME_ARGS[@]}" \
        2>&1 | tee -a "${PIPELINE_DIR}/stage1.log"
fi

if [[ "${RESUME}" == "1" && -f "${STAGE2_DIR}/status.txt" && "$(cat "${STAGE2_DIR}/status.txt")" == "completed" ]]; then
    echo "=== [Stage 2] already completed, skipping ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
else
    echo "=== [Stage 2] 64x36 300/150 3D res=10 4-freq (64:20, R=0.30, rt=300) — finishes 100-eval main run ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
    printf 'running-stage2-64x36-b64\n' > "${PIPELINE_DIR}/status.txt"
    "${PY_BIN}" -u scripts/wdm/optimize_wdm4_48x48_3d_gpu.py \
        --init-npz "${INIT_NPZ}" \
        --init-from-latent-state "${STAGE1_DIR}/refine_state.npz" \
        --out-dir "${STAGE2_DIR}" \
        --platform "${PLATFORM_3D}" \
        --physical-gpu "${GPU_ID}" \
        --resolution 10 \
        --max-run-time 300 \
        --decay-by 1e-6 \
        --band-half-nm 0.0 \
        --cross-weight 5.0 \
        --filter-radius-um 0.30 \
        --beta-schedule "64:20" \
        --lbfgs-maxcor 12 \
        --lbfgs-maxls 6 \
        --min-selection-beta 64.0 \
        --trust-radius 1.0 \
        "${RESUME_ARGS[@]}" \
        2>&1 | tee -a "${PIPELINE_DIR}/stage2.log"
fi
if [[ -f "${STAGE2_DIR}/status.txt" && "$(cat "${STAGE2_DIR}/status.txt")" == "completed" ]]; then
    rm -f "${STAGE1_DIR}/refine_state.npz" "${STAGE1_DIR}/best_structure.npz"
fi

if [[ "${RESUME}" == "1" && -f "${STAGE3_DIR}/status.txt" && "$(cat "${STAGE3_DIR}/status.txt")" == "completed" ]]; then
    echo "=== [Stage 3] already completed, skipping ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
else
    echo "=== [Stage 3] 64x36 DRC refinement (min_line>=220nm, min_gap>=300nm): 64:10,128:10, eta_e=0.70, eta_d=0.22 ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
    printf 'running-stage3-64x36-drc-4freq\n' > "${PIPELINE_DIR}/status.txt"
    "${PY_BIN}" -u scripts/wdm/optimize_wdm4_48x48_3d_gpu.py \
        --init-npz "${INIT_NPZ}" \
        --init-from-latent-state "${STAGE2_DIR}/refine_state.npz" \
        --out-dir "${STAGE3_DIR}" \
        --platform "${PLATFORM_3D}" \
        --physical-gpu "${GPU_ID}" \
        --resolution 10 \
        --max-run-time 300 \
        --decay-by 1e-6 \
        --band-half-nm 0.0 \
        --cross-weight 5.0 \
        --filter-radius-um 0.30 \
        --beta-schedule "64:10,128:10" \
        --lbfgs-maxcor 12 \
        --lbfgs-maxls 6 \
        --min-selection-beta 64.0 \
        --trust-radius 1.0 \
        --drc-all-stages \
        --drc-target-ratio 0.40 \
        --eta-e 0.70 \
        --eta-d 0.22 \
        "${RESUME_ARGS[@]}" \
        2>&1 | tee -a "${PIPELINE_DIR}/stage3.log"
fi
if [[ -f "${STAGE3_DIR}/status.txt" && "$(cat "${STAGE3_DIR}/status.txt")" == "completed" ]]; then
    rm -f "${STAGE2_DIR}/refine_state.npz" "${STAGE2_DIR}/best_structure.npz"
fi

if [[ "${RESUME}" == "1" && -f "${STAGE4_DIR}/status.txt" && "$(cat "${STAGE4_DIR}/status.txt")" == "completed" ]]; then
    echo "=== [Stage 4] already completed, skipping ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
else
    echo "=== [Stage 4] 64x36 Broadband (+/-2nm) DRC polish (128:10, ratio=0.60) + hard 220/300nm binary gate ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
    printf 'running-stage4-64x36-drc-12freq\n' > "${PIPELINE_DIR}/status.txt"
    "${PY_BIN}" -u scripts/wdm/optimize_wdm4_48x48_3d_gpu.py \
        --init-npz "${INIT_NPZ}" \
        --init-from-latent-state "${STAGE3_DIR}/refine_state.npz" \
        --out-dir "${STAGE4_DIR}" \
        --platform "${PLATFORM_3D}" \
        --physical-gpu "${GPU_ID}" \
        --resolution 10 \
        --max-run-time 300 \
        --decay-by 1e-6 \
        --band-half-nm 2.0 \
        --cross-weight 5.0 \
        --filter-radius-um 0.30 \
        --beta-schedule "128:10" \
        --lbfgs-maxcor 10 \
        --lbfgs-maxls 6 \
        --min-selection-beta 128.0 \
        --trust-radius 1.0 \
        --drc-all-stages \
        --drc-target-ratio 0.60 \
        --eta-e 0.70 \
        --eta-d 0.22 \
        --run-binary-gate \
        --clean-max-speck-px 4 \
        --clean-fom-tol 0.005 \
        --drc-min-line-nm 220 \
        --drc-min-gap-nm 300 \
        --prefer-hard-drc \
        "${RESUME_ARGS[@]}" \
        2>&1 | tee -a "${PIPELINE_DIR}/stage4.log"
fi
if [[ -f "${STAGE4_DIR}/status.txt" && "$(cat "${STAGE4_DIR}/status.txt")" == "completed" ]]; then
    rm -f "${STAGE3_DIR}/refine_state.npz" "${STAGE3_DIR}/best_structure.npz"
fi

echo "=== [Stage 5] Exact 4-band 3D gpmeep verification (res=10, +/-15nm, rt=340) + 6-face audit + 220/300nm EDT + plots ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
printf 'running-verify-3d-64x36\n' > "${PIPELINE_DIR}/status.txt"
"${PY_BIN}" -u scripts/wdm/verify_wdm4_48x48_3d_gpu.py \
    --binary-npz "${STAGE4_DIR}/best_binary_verified.npz" \
    --out-dir "${VERIFY_DIR}" \
    --platform-3d "${PLATFORM_3D}" \
    --resolution-3d 10 \
    --max-run-time-3d 340 \
    --history-csv "${STAGE1_DIR}/history.csv" \
    --stage2-history-csv "${STAGE2_DIR}/history.csv" \
    --extra-history-csvs "${STAGE3_DIR}/history.csv,${STAGE4_DIR}/history.csv" \
    --binary-meta "${STAGE4_DIR}/best_binary_verified_meta.json" \
    --physical-gpu "${GPU_ID}" \
    2>&1 | tee -a "${PIPELINE_DIR}/verify.log"

printf 'completed\n' > "${PIPELINE_DIR}/status.txt"
echo "=== COMPLETED: ${PIPELINE_DIR} ($(date -Iseconds)) ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
