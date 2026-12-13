#!/usr/bin/env bash
# Unified paper two-stage BEI WDM adjoint refinement launcher.
# Supports REFINE_PRESET=12x12 (default) or REFINE_PRESET=top12x16_3px
# (replaces run_bei12x16_v4_adjoint600.sh).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE="${WORKSPACE:-${REPO_ROOT}}"
REFINE_PRESET="${REFINE_PRESET:-12x12}"
CONDA_ENV="${CONDA_ENV:-adjoint_diffusion_mpi}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
ITERS="${ITERS:-600}"
CONSTRAINT_START="${CONSTRAINT_START:-500}"

PRESET_EXTRA_ARGS=()
if [[ "${REFINE_PRESET}" == "top12x16_3px" ]]; then
    MPI_PROCS="${MPI_PROCS:-32}"
    SOURCE_RUN="${SOURCE_RUN:-${WORKSPACE}/logs/sim-guided/wdm_tfln_xcut_bei_300_150_wdm_top12x16_128x192_1310_1550_img=128x192_tsr=100_class=0_eta=0.5_wdm_top12x16_img128x192_bei_continuation_v4_seed20261101_100step_20260910_003107}"
    PLATFORM="${PLATFORM:-tfln_xcut_bei_300_150_wdm_top12x16_128x192_1310_1550}"
    PARAMETER_REFERENCE_PLANE="${PARAMETER_REFERENCE_PLANE:-top}"
    INIT_NPZ="${INIT_NPZ:-${SOURCE_RUN}/best_binary_verified.npz}"
    OUT_DIR="${OUT_DIR:-${WORKSPACE}/logs/refine/bei12x16_v4_adjoint600_last100_3px_${RUN_STAMP}}"
    PRESET_EXTRA_ARGS=(--minimum-top-nm 281.25 --minimum-linewidth-pixels 3 --lr 0.005 --max-delta 0.005 --trust-radius 1.0 --projection-beta-max 32)
else
    MPI_PROCS="${MPI_PROCS:-1}"
    SOURCE_RUN="${SOURCE_RUN:-${WORKSPACE}/logs/sim-guided/wdm_tfln_xcut_bei_300_150_wdm_12x12_128_1310_1550_img=128_tsr=100_class=0_eta=0.5_wdm_12x12_128_bei_1310_1550_paper_minimax5_rt120_seed20260902_100step_20260902_194300}"
    PLATFORM="${PLATFORM:-tfln_xcut_bei_300_150_wdm_12x12_128_1310_1550}"
    PARAMETER_REFERENCE_PLANE="${PARAMETER_REFERENCE_PLANE:-midplane}"
    INIT_NPZ="${INIT_NPZ:-${SOURCE_RUN}/best_structure.npz}"
    OUT_DIR="${OUT_DIR:-${WORKSPACE}/logs/refine/wdm_12x12_1310_1550_bei_paper_500plus100_from_diffusion_best_${RUN_STAMP}}"
    PRESET_EXTRA_ARGS=(--minimum-top-nm 150)
fi

if [[ ! -f "${INIT_NPZ}" ]]; then
    echo "ERROR: initial structure not found: ${INIT_NPZ}" >&2
    exit 1
fi
mkdir -p "${OUT_DIR}" "${WORKSPACE}/logs/refine"
exec 9>"${WORKSPACE}/logs/refine/.wdm_meep_2d_refine.lock"
if ! flock -n 9; then
    echo "ERROR: another Meep BEI refinement holds the lock" >&2
    exit 1
fi

export RESOLUTION="${RESOLUTION:-20}"
export PBS_MAX_RUN_TIME="${PBS_MAX_RUN_TIME:-120}"
export WDM_OBJECTIVE=paper_minimax
export WDM_POL=TE
export WDM_SHORT_WAVELENGTH_UM=1.31
export WDM_LONG_WAVELENGTH_UM=1.55
export WDM_SHORT_OUTPUT_PORT=bottom
export WDM_SHORT_WEIGHT=1.0
export WDM_LONG_WEIGHT=1.0
export WDM_PAPER_BAND_SAMPLES=5
export WDM_SHORT_BAND_MIN_UM=1.268
export WDM_SHORT_BAND_MAX_UM=1.352
export WDM_LONG_BAND_MIN_UM=1.500
export WDM_LONG_BAND_MAX_UM=1.600
export WDM_PAPER_TARGET_ERROR_SCALE=0.5
export WDM_PAPER_CROSSTALK_SCALE=0.1
export WDM_PAPER_SMOOTHMAX_TAU=0.1
export WDM_DESIRED_WEIGHT=1.0
export WDM_CROSS_WEIGHT=1.0
export WDM_REFLECT_WEIGHT=0.0
export WDM_THROUGHPUT_WEIGHT=0.0
export WDM_HIGHER_MODE_WEIGHT=0.0
export WDM_CURRICULUM=False
export WDM_TOTAL_STEPS="${ITERS}"
export WDM_GRADIENT_BALANCE=sum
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

echo "${OUT_DIR}" > "${WORKSPACE}/logs/refine/latest_paper_two_stage_run.txt"

cd "${WORKSPACE}"
CMD=(mpiexec -n "${MPI_PROCS}" stdbuf -oL -eL python -u scripts/wdm/refine_wdm_paper_two_stage.py
    --init-npz "${INIT_NPZ}"
    --out-dir "${OUT_DIR}"
    --platform "${PLATFORM}"
    --iters "${ITERS}" --constraint-start "${CONSTRAINT_START}"
    --etch-depth-nm 150 --sidewall-angle-deg 63
    --parameter-reference-plane "${PARAMETER_REFERENCE_PLANE}"
    "${PRESET_EXTRA_ARGS[@]}"
    "$@")

if command -v conda >/dev/null 2>&1 && [[ -n "${CONDA_ENV}" ]]; then
    conda run --no-capture-output -n "${CONDA_ENV}" env \
        PYTHONUNBUFFERED=1 LD_LIBRARY_PATH="${TASK_LD_LIBRARY_PATH}" \
        MPLCONFIGDIR="${MPLCONFIGDIR}" \
        OMP_NUM_THREADS="${OMP_NUM_THREADS}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS}" \
        MKL_NUM_THREADS="${MKL_NUM_THREADS}" \
        "${CMD[@]}" 2>&1 | tee -a "${OUT_DIR}/launcher.out"
else
    env PYTHONUNBUFFERED=1 LD_LIBRARY_PATH="${TASK_LD_LIBRARY_PATH}" \
        MPLCONFIGDIR="${MPLCONFIGDIR}" \
        OMP_NUM_THREADS="${OMP_NUM_THREADS}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS}" \
        MKL_NUM_THREADS="${MKL_NUM_THREADS}" \
        "${CMD[@]}" 2>&1 | tee -a "${OUT_DIR}/launcher.out"
fi
