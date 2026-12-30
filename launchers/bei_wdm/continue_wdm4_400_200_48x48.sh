#!/usr/bin/env bash
# Continuation pipeline inside existing PIPE_DIR using bound-constrained L-BFGS-B:
#   Stage 1b: warm-started from stage1_res10/refine_state.npz (iter 34, ~98% total T),
#             res=10, beta_schedule="4:25,8:25,16:20" (70 evals), L-BFGS-B
#   Stage 2:  warm-started from stage1_lbfgs_res10/refine_state.npz,
#             res=15, beta_schedule="16:15,32:15,64:15" (45 evals), DRC on last stage, binary gate
#   Stage 3:  merged convergence history + high-res 2D BEI (res=20) 41-pt scan +
#             |Ey|^2 field maps + 70/63-deg geometry audit + 3D FDTD (res=10)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PIPE_DIR="${PIPE_DIR:-${REPO_ROOT}/logs/pipelines/wdm4_400_200_48x48_20261227_233323}"
CONDA_ENV="${CONDA_ENV:-adjdiff}"
MPI_PER_CH="${MPI_PER_CH:-1}"
MPI_VERIFY="${MPI_VERIFY:-8}"

ENV_PREFIX="/home/zhangqiling/miniconda3/envs/${CONDA_ENV}"
PY_BIN="${ENV_PREFIX}/bin/python"
MPI_BIN="${ENV_PREFIX}/bin/mpiexec"
ENV_LD="${ENV_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

PLATFORM_2D="tfln_xcut_bei_400_200_wdm4_48x48"
PLATFORM_3D="tfln_xcut_400_200_wdm4_48x48_3d"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="${REPO_ROOT}"

cd "${REPO_ROOT}"

STAGE1_DIR="${PIPE_DIR}/stage1_res10"
STAGE1B_DIR="${PIPE_DIR}/stage1_lbfgs_res10"
STAGE2_DIR="${PIPE_DIR}/stage2_lbfgs_res15"
VERIFY_DIR="${PIPE_DIR}/verify"

echo "=== [Stage 1b] 4x${MPI_PER_CH} BEI res=10 L-BFGS-B (beta 4:25,8:25,16:20) ===" | tee -a "${PIPE_DIR}/pipeline.log"
printf 'running-stage1-lbfgs\n' > "${PIPE_DIR}/status.txt"
CUDA_VISIBLE_DEVICES="" LD_LIBRARY_PATH="${ENV_LD}" \
    "${PY_BIN}" -u scripts/wdm/optimize_wdm4_48x48.py \
    --init-npz "${STAGE1_DIR}/best_structure.npz" \
    --init-from-latent-state "${STAGE1_DIR}/refine_state.npz" \
    --out-dir "${STAGE1B_DIR}" \
    --platform "${PLATFORM_2D}" \
    --mpi-per-channel "${MPI_PER_CH}" \
    --resolution 10 \
    --max-run-time 200 \
    --decay-by 1e-5 \
    --band-half-nm 3.0 \
    --optimizer lbfgsb \
    --beta-schedule "4:25,8:25,16:20" \
    --lbfgs-maxcor 10 \
    --lbfgs-maxls 6 \
    --filter-radius-um 0.24 \
    --min-selection-beta 8.0 \
    --trust-radius 1.0 \
    --target-error-scale 0.40 \
    --crosstalk-scale 0.16 \
    --sum-weight 0.50 \
    --cross-weight 0.85 \
    2>&1 | tee -a "${PIPE_DIR}/stage1_lbfgs.log"

echo "=== [Stage 2] 4x${MPI_PER_CH} BEI res=15 L-BFGS-B (beta 16:15,32:15,64:15, DRC@last, binary gate) ===" | tee -a "${PIPE_DIR}/pipeline.log"
printf 'running-stage2-lbfgs\n' > "${PIPE_DIR}/status.txt"
CUDA_VISIBLE_DEVICES="" LD_LIBRARY_PATH="${ENV_LD}" \
    "${PY_BIN}" -u scripts/wdm/optimize_wdm4_48x48.py \
    --init-npz "${STAGE1B_DIR}/best_structure.npz" \
    --init-from-latent-state "${STAGE1B_DIR}/refine_state.npz" \
    --out-dir "${STAGE2_DIR}" \
    --platform "${PLATFORM_2D}" \
    --mpi-per-channel "${MPI_PER_CH}" \
    --resolution 15 \
    --max-run-time 260 \
    --decay-by 1e-6 \
    --band-half-nm 3.0 \
    --optimizer lbfgsb \
    --beta-schedule "16:15,32:15,64:15" \
    --lbfgs-maxcor 10 \
    --lbfgs-maxls 6 \
    --drc-on-last-stage \
    --drc-target-ratio 0.25 \
    --filter-radius-um 0.24 \
    --min-selection-beta 32.0 \
    --trust-radius 0.65 \
    --target-error-scale 0.45 \
    --crosstalk-scale 0.08 \
    --sum-weight 0.35 \
    --cross-weight 1.2 \
    --run-binary-gate \
    2>&1 | tee -a "${PIPE_DIR}/stage2_lbfgs.log"

echo "=== [Merge] Creating stage1_merged_history.csv ===" | tee -a "${PIPE_DIR}/pipeline.log"
"${PY_BIN}" -c "
import csv
from pathlib import Path
pipe = Path('${PIPE_DIR}')
rows = []
fieldnames = None
idx = 0
for p in (pipe / 'stage1_res10' / 'history.csv', pipe / 'stage1_lbfgs_res10' / 'history.csv'):
    if p.is_file():
        with p.open('r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            for r in reader:
                idx += 1
                r['iteration'] = str(idx)
                rows.append(r)
out = pipe / 'stage1_merged_history.csv'
with out.open('w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(rows)
print(f'Merged {len(rows)} rows into {out}')
"

echo "=== [Stage 3] High-res 2D BEI (res=20) spectrum + fields + geometry + 3D FDTD (res=10) ===" | tee -a "${PIPE_DIR}/pipeline.log"
printf 'running-verify\n' > "${PIPE_DIR}/status.txt"
CUDA_VISIBLE_DEVICES="" LD_LIBRARY_PATH="${ENV_LD}" \
    "${MPI_BIN}" -n "${MPI_VERIFY}" "${PY_BIN}" -u scripts/wdm/verify_wdm4_48x48.py \
    --binary-npz "${STAGE2_DIR}/best_binary_verified.npz" \
    --out-dir "${VERIFY_DIR}" \
    --platform-2d "${PLATFORM_2D}" \
    --platform-3d "${PLATFORM_3D}" \
    --resolution-2d 20 \
    --max-run-time-2d 400 \
    --run-3d \
    --resolution-3d 10 \
    --max-run-time-3d 240 \
    --stage1-csv "${PIPE_DIR}/stage1_merged_history.csv" \
    --stage2-csv "${STAGE2_DIR}/history.csv" \
    2>&1 | tee -a "${PIPE_DIR}/verify.log"

printf 'completed\n' > "${PIPE_DIR}/status.txt"
echo "=== COMPLETED: ${PIPE_DIR} ===" | tee -a "${PIPE_DIR}/pipeline.log"
