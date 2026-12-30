#!/usr/bin/env bash
# End-to-end 3-D top-surface level-set refinement + GDS export for the
# 12x12 um 1310/1550 nm X-cut TFLN WDM (300/150/150 nm, 70-deg sidewall)
# starting from the pre-trimmed 220/300 nm continuous level-set ``phi0``.
#
# Run on a Linux host with MPI Meep installed:
#   MPI_PROCS=32 bash launchers/bei_wdm/run_tfln_top12x12_70deg_drc220_300_levelset.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MPI_PROCS="${MPI_PROCS:-32}"
RESOLUTION="${RESOLUTION:-20}"
RUN_TIME="${RUN_TIME:-120}"
STEPS="${STEPS:-20}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
PLATFORM="tfln_xcut_300_150_wdm_top12x12_128_1310_1550_70_3d"
INIT_PHI="${INIT_PHI:-${REPO_ROOT}/results/wdm_12x12_top70_drc220_300/top70_drc220_300_init_phi.npz}"
PILOT_DIR="${PILOT_DIR:-${REPO_ROOT}/reports/top12x12_70deg_drc220_300_pilot_${STAMP}}"
ADAPTIVE_DIR="${ADAPTIVE_DIR:-${REPO_ROOT}/reports/top12x12_70deg_drc220_300_adaptive_${STAMP}}"
OUT_GDS="${OUT_GDS:-${ADAPTIVE_DIR}/top70_drc220_300_optimized.gds}"
OUT_GDS_PREVIEW="${OUT_GDS_PREVIEW:-${ADAPTIVE_DIR}/top70_drc220_300_optimized_gds_preview.png}"

if [[ ! -f "${INIT_PHI}" ]]; then
    echo "ERROR: initial phi not found: ${INIT_PHI}" >&2
    echo "Run scripts/wdm/prepare_top_levelset_drc.py first." >&2
    exit 1
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

cd "${REPO_ROOT}"

echo "=== [1/3] 3D adjoint gradient-check pilot (70 deg, top-referenced) ==="
mpirun -np "${MPI_PROCS}" python -u scripts/wdm/refine_wdm_3d_levelset.py \
    --npz "${INIT_PHI}" \
    --out "${PILOT_DIR}" \
    --platform "${PLATFORM}" \
    --resolution "${RESOLUTION}" \
    --run-time "${RUN_TIME}" \
    --steps 3

echo "=== [2/3] Adaptive 3D level-set refinement (asymmetric 220/300 nm DRC guard) ==="
mpirun -np "${MPI_PROCS}" python -u scripts/wdm/refine_wdm_3d_adaptive.py \
    --pilot "${PILOT_DIR}" \
    --npz "${INIT_PHI}" \
    --out "${ADAPTIVE_DIR}" \
    --platform "${PLATFORM}" \
    --resolution "${RESOLUTION}" \
    --run-time "${RUN_TIME}" \
    --steps "${STEPS}" \
    --min-line-nm 220 \
    --min-gap-nm 300

echo "=== [3/3] Export optimized phi=0 top-face contour to GDSII ==="
python -u scripts/wdm/export_levelset_gds.py \
    --npz "${ADAPTIVE_DIR}/best.npz" \
    --out "${OUT_GDS}" \
    --preview "${OUT_GDS_PREVIEW}" \
    --cell-name "WDM_1310_1550_TOP70"
