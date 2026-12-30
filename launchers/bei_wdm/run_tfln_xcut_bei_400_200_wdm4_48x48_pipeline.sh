#!/usr/bin/env bash
# End-to-end 48x48 um2 4-channel X-cut TFLN WDM pipeline (400/200 nm, 70-deg sidewall, TE0).
#   Init:    Full-aperture uniform 0.50 + AdjointDiffusion 256x256 texture (+/-0.03) on GPU 2
#   Stage 1: 4x1 non-MPI parallel BEI L-BFGS-B + smooth quadratic L2 at res=10,
#            beta_schedule="1:25,4:25,8:20,16:20" (90 evals), R=0.18 um, rt=260
#   Stage 2: Warm-started 4x1 BEI L-BFGS-B + quadratic L2 at res=15,
#            beta_schedule="16:15,32:15,64:15" (45 evals), DRC@last, R=0.18 um, rt=300, binary gate
#   Stage 3: High-res (res=20) 2D BEI 41-pt broadband spectrum + |Ey|^2 field maps + geometry audit
#            + z-aligned full-vector 3D FDTD forward verification (res=10)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONDA_ENV="${CONDA_ENV:-adjdiff}"
PIPELINE_STAMP="${PIPELINE_STAMP:-$(date +%Y%m%d_%H%M%S)}"
DIFFUSION_GPU="${DIFFUSION_GPU:-2}"
MPI_PER_CH="${MPI_PER_CH:-1}"
MPI_VERIFY="${MPI_VERIFY:-8}"

ENV_PREFIX="/home/zhangqiling/miniconda3/envs/${CONDA_ENV}"
PY_BIN="${ENV_PREFIX}/bin/python"
MPI_BIN="${ENV_PREFIX}/bin/mpiexec"
ENV_LD="${ENV_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

PLATFORM_2D="tfln_xcut_bei_400_200_wdm4_48x48"
PLATFORM_3D="tfln_xcut_400_200_wdm4_48x48_3d"

PIPELINE_DIR="${REPO_ROOT}/logs/pipelines/wdm4_400_200_48x48_l2_${PIPELINE_STAMP}"
mkdir -p "${PIPELINE_DIR}" "${REPO_ROOT}/logs/pipelines"
ln -sfn "${PIPELINE_DIR}" "${REPO_ROOT}/logs/pipelines/latest_wdm4_400_200_48x48"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="${REPO_ROOT}"

cd "${REPO_ROOT}"

INIT_NPZ="${PIPELINE_DIR}/init_wdm4_48x48.npz"
echo "=== [Init] Generating full-aperture uniform 0.50 + diffusion prior (+/-0.03) on GPU ${DIFFUSION_GPU} ===" | tee "${PIPELINE_DIR}/pipeline.log"
printf 'running-init\n' > "${PIPE_DIR_TMP:-${PIPELINE_DIR}}/status.txt"
CUDA_VISIBLE_DEVICES="${DIFFUSION_GPU}" LD_LIBRARY_PATH="${ENV_LD}" \
    "${PY_BIN}" -u scripts/wdm/make_wdm4_init.py \
    --out-npz "${INIT_NPZ}" \
    --platform "${PLATFORM_2D}" \
    --init-mode uniform \
    --sample-size 256 \
    --ddim-steps 25 \
    --class-id 0 \
    --seed 20261227 \
    --prior-amp 0.03 \
    --device cuda:0 \
    2>&1 | tee "${PIPELINE_DIR}/init.log"

STAGE1_DIR="${PIPELINE_DIR}/stage1_res10_l2"
echo "=== [Stage 1] 4x${MPI_PER_CH} BEI res=10 L-BFGS-B quadratic L2 (beta 1:25,4:25,8:20,16:20, R=0.18, rt=260) ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
printf 'running-stage1-l2\n' > "${PIPELINE_DIR}/status.txt"
CUDA_VISIBLE_DEVICES="" LD_LIBRARY_PATH="${ENV_LD}" \
    "${PY_BIN}" -u scripts/wdm/optimize_wdm4_48x48.py \
    --init-npz "${INIT_NPZ}" \
    --out-dir "${STAGE1_DIR}" \
    --platform "${PLATFORM_2D}" \
    --mpi-per-channel "${MPI_PER_CH}" \
    --resolution 10 \
    --max-run-time 260 \
    --decay-by 1e-5 \
    --band-half-nm 2.0 \
    --optimizer lbfgsb \
    --objective-mode quadratic \
    --channel-combine mean \
    --cross-weight 2.5 \
    --beta-schedule "1:25,4:25,8:20,16:20" \
    --lbfgs-maxcor 10 \
    --lbfgs-maxls 6 \
    --filter-radius-um 0.18 \
    --min-selection-beta 8.0 \
    --trust-radius 1.0 \
    --check-gradient \
    2>&1 | tee "${PIPELINE_DIR}/stage1.log"

STAGE2_DIR="${PIPELINE_DIR}/stage2_res15_l2"
echo "=== [Stage 2] 4x${MPI_PER_CH} BEI res=15 L-BFGS-B quadratic L2 (beta 16:15,32:15,64:15, DRC@last, R=0.18, rt=300) ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
printf 'running-stage2-l2\n' > "${PIPELINE_DIR}/status.txt"
CUDA_VISIBLE_DEVICES="" LD_LIBRARY_PATH="${ENV_LD}" \
    "${PY_BIN}" -u scripts/wdm/optimize_wdm4_48x48.py \
    --init-npz "${STAGE1_DIR}/best_structure.npz" \
    --init-from-latent-state "${STAGE1_DIR}/refine_state.npz" \
    --out-dir "${STAGE2_DIR}" \
    --platform "${PLATFORM_2D}" \
    --mpi-per-channel "${MPI_PER_CH}" \
    --resolution 15 \
    --max-run-time 300 \
    --decay-by 1e-6 \
    --band-half-nm 2.0 \
    --optimizer lbfgsb \
    --objective-mode quadratic \
    --channel-combine mean \
    --cross-weight 6.0 \
    --beta-schedule "16:15,32:15,64:15" \
    --lbfgs-maxcor 10 \
    --lbfgs-maxls 6 \
    --drc-on-last-stage \
    --drc-target-ratio 0.20 \
    --filter-radius-um 0.18 \
    --min-selection-beta 32.0 \
    --trust-radius 0.65 \
    --run-binary-gate \
    2>&1 | tee "${PIPELINE_DIR}/stage2.log"

VERIFY_DIR="${PIPELINE_DIR}/verify"
echo "=== [Stage 3] High-res 2D BEI (res=20) spectrum + fields + geometry + 3D FDTD (res=10) ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
printf 'running-verify\n' > "${PIPELINE_DIR}/status.txt"
CUDA_VISIBLE_DEVICES="" LD_LIBRARY_PATH="${ENV_LD}" \
    "${MPI_BIN}" -n "${MPI_VERIFY}" "${PY_BIN}" -u scripts/wdm/verify_wdm4_48x48.py \
    --binary-npz "${STAGE2_DIR}/best_binary_verified.npz" \
    --out-dir "${VERIFY_DIR}" \
    --platform-2d "${PLATFORM_2D}" \
    --platform-3d "${PLATFORM_3D}" \
    --resolution-2d 20 \
    --max-run-time-2d 420 \
    --run-3d \
    --resolution-3d 10 \
    --max-run-time-3d 260 \
    --stage1-csv "${STAGE1_DIR}/history.csv" \
    --stage2-csv "${STAGE2_DIR}/history.csv" \
    2>&1 | tee "${PIPELINE_DIR}/verify.log"

printf 'completed\n' > "${PIPELINE_DIR}/status.txt"
echo "=== COMPLETED: ${PIPELINE_DIR} ===" | tee -a "${PIPELINE_DIR}/pipeline.log"
