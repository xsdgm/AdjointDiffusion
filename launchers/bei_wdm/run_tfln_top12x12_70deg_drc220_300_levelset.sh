#!/usr/bin/env bash
# End-to-end 3-D top-surface level-set refinement + GDS export for the
# 12x12 um 1310/1550 nm X-cut TFLN WDM (300/150/150 nm, 70-deg sidewall)
# starting from the pre-trimmed 220/300 nm continuous level-set ``phi0``.
#
# Defaults to single-GPU CUDA Meep (adjdiff env) so CPU-loaded hosts do not
# stall on MPI; set BACKEND=mpi to run with MPI CPU Meep instead.
#
# Usage:
#   BACKEND=cuda GPU_ID=0 bash launchers/bei_wdm/run_tfln_top12x12_70deg_drc220_300_levelset.sh
#   BACKEND=mpi MPI_PROCS=32 bash launchers/bei_wdm/run_tfln_top12x12_70deg_drc220_300_levelset.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BACKEND="${BACKEND:-cuda}"
GPU_ID="${GPU_ID:-0}"
MPI_PROCS="${MPI_PROCS:-32}"
MEEP_ENV="${MEEP_ENV:-/home/zhangqiling/miniconda3/envs/adjdiff}"
GDS_PY_BIN="${GDS_PY_BIN:-/home/zhangqiling/miniconda3/envs/robotics-agent-asic/bin/python}"
RESOLUTION="${RESOLUTION:-20}"
RUN_TIME="${RUN_TIME:-120}"
PILOT_STEPS="${PILOT_STEPS:-0}"
STEPS="${STEPS:-20}"
INITIAL_STEP_NM="${INITIAL_STEP_NM:-25}"
MAX_STEP_NM="${MAX_STEP_NM:-40}"
MAX_DISPLACEMENT_NM="${MAX_DISPLACEMENT_NM:-150}"
MIN_LINE_NM="${MIN_LINE_NM:-220}"
MIN_GAP_NM="${MIN_GAP_NM:-300}"
DRC_MARGIN_NM="${DRC_MARGIN_NM:-15}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
PLATFORM="tfln_xcut_300_150_wdm_top12x12_128_1310_1550_70_3d"
INIT_PHI="${INIT_PHI:-${REPO_ROOT}/results/wdm_12x12_top70_drc220_300/top70_drc220_300_init_phi.npz}"
PILOT_DIR="${PILOT_DIR:-${REPO_ROOT}/reports/top12x12_70deg_drc220_300_pilot_${STAMP}}"
ADAPTIVE_DIR="${ADAPTIVE_DIR:-${REPO_ROOT}/reports/top12x12_70deg_drc220_300_adaptive_${STAMP}}"
OUT_GDS="${OUT_GDS:-${ADAPTIVE_DIR}/top70_drc220_300_optimized.gds}"
OUT_GDS_PREVIEW="${OUT_GDS_PREVIEW:-${ADAPTIVE_DIR}/top70_drc220_300_optimized_gds_preview.png}"
RESULTS_DIR="${RESULTS_DIR:-${REPO_ROOT}/results/wdm_12x12_top70_drc220_300/meep3d_levelset_opt}"

if [[ ! -f "${INIT_PHI}" ]]; then
    echo "ERROR: initial phi not found: ${INIT_PHI}" >&2
    echo "Run scripts/wdm/prepare_top_levelset_drc.py first." >&2
    exit 1
fi

mkdir -p "${REPO_ROOT}/reports" "${RESULTS_DIR}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}"
export PYTHONPATH="${REPO_ROOT}"

if [[ "${BACKEND}" == "cuda" ]]; then
    export CUDA_VISIBLE_DEVICES="${GPU_ID}"
    export MEEP_BACKEND=cuda
    export MEEP_ALLOW_CPU_FALLBACK=0
    export MEEP_PRECISION="${MEEP_PRECISION:-single}"
    export PBS_SUBPIXEL_TOL="${PBS_SUBPIXEL_TOL:-0.01}"
    export PBS_SUBPIXEL_MAXEVAL="${PBS_SUBPIXEL_MAXEVAL:-1000}"
    export LD_LIBRARY_PATH="${MEEP_ENV}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    PY_RUNNER=("${MEEP_ENV}/bin/python" -u)
elif [[ "${BACKEND}" == "mpi" ]]; then
    PY_RUNNER=(mpirun -np "${MPI_PROCS}" "${MEEP_ENV}/bin/python" -u)
else
    echo "ERROR: unsupported BACKEND=${BACKEND} (expected cuda or mpi)" >&2
    exit 1
fi

cd "${REPO_ROOT}"
echo "=== [config] BACKEND=${BACKEND} GPU_ID=${GPU_ID} RES=${RESOLUTION} RT=${RUN_TIME} PILOT_STEPS=${PILOT_STEPS} STEPS=${STEPS} MAX_DISP_NM=${MAX_DISPLACEMENT_NM} DRC=${MIN_LINE_NM}/${MIN_GAP_NM}nm ==="
echo "=== [paths] PILOT_DIR=${PILOT_DIR} ADAPTIVE_DIR=${ADAPTIVE_DIR} RESULTS_DIR=${RESULTS_DIR} ==="

if [[ "${BACKEND}" == "cuda" ]]; then
    nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv || true
fi

echo "=== [1/3] 3D adjoint gradient-check pilot (70 deg, top-referenced) ==="
"${PY_RUNNER[@]}" scripts/wdm/refine_wdm_3d_levelset.py \
    --npz "${INIT_PHI}" \
    --out "${PILOT_DIR}" \
    --platform "${PLATFORM}" \
    --resolution "${RESOLUTION}" \
    --run-time "${RUN_TIME}" \
    --steps "${PILOT_STEPS}"

echo "=== [2/3] Adaptive 3D level-set refinement (asymmetric ${MIN_LINE_NM}/${MIN_GAP_NM} nm DRC guard + velocity projection) ==="
"${PY_RUNNER[@]}" scripts/wdm/refine_wdm_3d_adaptive.py \
    --pilot "${PILOT_DIR}" \
    --npz "${INIT_PHI}" \
    --out "${ADAPTIVE_DIR}" \
    --platform "${PLATFORM}" \
    --resolution "${RESOLUTION}" \
    --run-time "${RUN_TIME}" \
    --steps "${STEPS}" \
    --initial-step-nm "${INITIAL_STEP_NM}" \
    --max-step-nm "${MAX_STEP_NM}" \
    --max-displacement-nm "${MAX_DISPLACEMENT_NM}" \
    --min-line-nm "${MIN_LINE_NM}" \
    --min-gap-nm "${MIN_GAP_NM}" \
    --drc-project-velocity \
    --drc-margin-nm "${DRC_MARGIN_NM}"

echo "=== [3/3] Export optimized phi=0 top-face contour to GDSII ==="
"${GDS_PY_BIN}" -u scripts/wdm/export_levelset_gds.py \
    --npz "${ADAPTIVE_DIR}/best.npz" \
    --out "${OUT_GDS}" \
    --preview "${OUT_GDS_PREVIEW}" \
    --cell-name "WDM_1310_1550_TOP70" \
    | tee "${ADAPTIVE_DIR}/gds_export_summary.json"

for f in best.npz best.json history.json status.json gds_export_summary.json; do
    if [[ -f "${ADAPTIVE_DIR}/${f}" ]]; then
        cp -f "${ADAPTIVE_DIR}/${f}" "${RESULTS_DIR}/${f}"
    fi
done
for f in gradient_check.json baseline.json config.json; do
    if [[ -f "${PILOT_DIR}/${f}" ]]; then
        cp -f "${PILOT_DIR}/${f}" "${RESULTS_DIR}/pilot_${f}"
    fi
done
cp -f "${OUT_GDS}" "${RESULTS_DIR}/top70_drc220_300_optimized.gds"
cp -f "${OUT_GDS_PREVIEW}" "${RESULTS_DIR}/top70_drc220_300_optimized_gds_preview.png"
echo "=== COMPLETED: ${RESULTS_DIR} ($(date -Iseconds)) ==="
