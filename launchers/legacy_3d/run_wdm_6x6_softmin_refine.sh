#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE="${WORKSPACE:-${REPO_ROOT}}"
CONDA_ENV="${CONDA_ENV:-adjoint_diffusion_mpi}"
MPI_PROCS="${MPI_PROCS:-8}"
PLATFORM="${PLATFORM:-tfln_70_xcut_zprop}"
ITERS="${ITERS:-30}"
LR="${LR:-0.01}"
MAX_DELTA="${MAX_DELTA:-0.01}"
TRUST_RADIUS="${TRUST_RADIUS:-0.15}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
SOURCE_RUN="${SOURCE_RUN:-${WORKSPACE}/logs/sim-guided/wdm_tfln_70_xcut_zprop_img=64_tsr=100_class=0_eta=0.5_wdm_splitter_env_6x6_xcut_zprop_70deg_res21_official_class0_fixed_fom_mpi8_pilot1_20260812_220521}"
INIT_NPZ="${INIT_NPZ:-${SOURCE_RUN}/best_structure.npz}"
OUT_DIR="${OUT_DIR:-${WORKSPACE}/logs/wdm-refine/softmin_6x6_from_step51_tau0p02_sum0p1_lr0p01_trust0p15_mpi${MPI_PROCS}_${RUN_STAMP}}"

if [[ ! -f "${INIT_NPZ}" ]]; then
    echo "ERROR: initial structure not found: ${INIT_NPZ}" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}" "${WORKSPACE}/logs/sim-guided"
LOCK_PATH="${WORKSPACE}/logs/sim-guided/.wdm_3d_meep.lock"
exec 9>"${LOCK_PATH}"
if ! flock -n 9; then
    echo "ERROR: another 3D WDM job holds ${LOCK_PATH}" >&2
    exit 1
fi

export RESOLUTION="${RESOLUTION:-21}"
export PBS_MAX_RUN_TIME="${PBS_MAX_RUN_TIME:-60}"
export WDM_OBJECTIVE=softmin
export WDM_SOFTMIN_TAU="${WDM_SOFTMIN_TAU:-0.02}"
export WDM_SOFTMIN_SUM_WEIGHT="${WDM_SOFTMIN_SUM_WEIGHT:-0.1}"
export WDM_DESIRED_WEIGHT="${WDM_DESIRED_WEIGHT:-1.0}"
export WDM_CROSS_WEIGHT="${WDM_CROSS_WEIGHT:-1.5}"
export WDM_REFLECT_WEIGHT="${WDM_REFLECT_WEIGHT:-0.2}"
export WDM_HIGHER_MODE_WEIGHT="${WDM_HIGHER_MODE_WEIGHT:-0.25}"
export WDM_HIGHER_MODE_COUNT="${WDM_HIGHER_MODE_COUNT:-4}"
export WDM_HIGHER_MODE_SPAN_Y_UM="${WDM_HIGHER_MODE_SPAN_Y_UM:-3.0}"
export WDM_REFLECTION_MODE_COUNT="${WDM_REFLECTION_MODE_COUNT:-4}"
export WDM_REFLECTION_MODE_SPAN_Y_UM="${WDM_REFLECTION_MODE_SPAN_Y_UM:-3.0}"
export WDM_THROUGHPUT_WEIGHT="${WDM_THROUGHPUT_WEIGHT:-0.0}"
export WDM_SHORT_WEIGHT="${WDM_SHORT_WEIGHT:-1.0}"
export WDM_LONG_WEIGHT="${WDM_LONG_WEIGHT:-1.0}"
export WDM_CURRICULUM=False
export WDM_TOTAL_STEPS="${WDM_TOTAL_STEPS:-${ITERS}}"
export WDM_GRADIENT_BALANCE=sum
export WDM_SELECTION_METRIC=wdm_worst_margin_multimode_fixed_fom_v5
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

if command -v conda >/dev/null 2>&1; then
    ENV_PREFIX="$(conda info --base)/envs/${CONDA_ENV}"
else
    ENV_PREFIX="${CONDA_PREFIX:-}"
fi
LD_PARTS=()
[[ -d "/usr/lib/wsl/lib" ]] && LD_PARTS+=("/usr/lib/wsl/lib")
[[ -n "${ENV_PREFIX}" && -d "${ENV_PREFIX}/lib" ]] && LD_PARTS+=("${ENV_PREFIX}/lib")
[[ -n "${LD_LIBRARY_PATH:-}" ]] && LD_PARTS+=("${LD_LIBRARY_PATH}")
TASK_LD_LIBRARY_PATH="$(IFS=:; echo "${LD_PARTS[*]}")"
LAUNCHER_OUT="${OUT_DIR}/launcher.out"

echo "Output      : ${OUT_DIR}"
echo "Initial     : ${INIT_NPZ}"
echo "Platform    : ${PLATFORM}"
echo "Objective   : softmin tau=${WDM_SOFTMIN_TAU} sum_weight=${WDM_SOFTMIN_SUM_WEIGHT}"
echo "Optimizer   : Adam lr=${LR} max_delta=${MAX_DELTA} trust_radius=${TRUST_RADIUS}"
echo "Iterations  : ${ITERS}"
echo "MPI ranks   : ${MPI_PROCS}"

cd "${WORKSPACE}"
CMD=(mpiexec -n "${MPI_PROCS}" stdbuf -oL -eL python -u scripts/wdm/refine_wdm_softmin.py
    --init-npz "${INIT_NPZ}"
    --out-dir "${OUT_DIR}"
    --platform "${PLATFORM}"
    --iters "${ITERS}"
    --lr "${LR}"
    --max-delta "${MAX_DELTA}"
    --trust-radius "${TRUST_RADIUS}")

if command -v conda >/dev/null 2>&1 && [[ -n "${CONDA_ENV}" ]]; then
    conda run --no-capture-output -n "${CONDA_ENV}" env \
        PYTHONUNBUFFERED=1 LD_LIBRARY_PATH="${TASK_LD_LIBRARY_PATH}" \
        MPLCONFIGDIR="${MPLCONFIGDIR}" \
        OMP_NUM_THREADS="${OMP_NUM_THREADS}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS}" \
        MKL_NUM_THREADS="${MKL_NUM_THREADS}" \
        "${CMD[@]}" 2>&1 | tee -a "${LAUNCHER_OUT}"
else
    env PYTHONUNBUFFERED=1 LD_LIBRARY_PATH="${TASK_LD_LIBRARY_PATH}" \
        MPLCONFIGDIR="${MPLCONFIGDIR}" \
        OMP_NUM_THREADS="${OMP_NUM_THREADS}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS}" \
        MKL_NUM_THREADS="${MKL_NUM_THREADS}" \
        "${CMD[@]}" 2>&1 | tee -a "${LAUNCHER_OUT}"
fi
