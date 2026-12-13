#!/usr/bin/env bash
set -euo pipefail

WORKSPACE=${WORKSPACE:-/home/kylin/AdjointDiffusion}
CONDA_ENV=${CONDA_ENV:-adjoint_diffusion_mpi}
MPI_PROCS=${MPI_PROCS:-1}
SOURCE_RUN=${SOURCE_RUN:-${WORKSPACE}/logs/sim-guided/wdm_tfln_xcut_bei_300_150_wdm_12x12_128_1310_1550_img=128_tsr=100_class=0_eta=0.5_wdm_12x12_128_bei_1310_1550_paper_minimax5_rt120_seed20260902_100step_20260902_194300}
PLATFORM=${PLATFORM:-tfln_xcut_bei_300_150_wdm_12x12_128_1310_1550}
PARAMETER_REFERENCE_PLANE=${PARAMETER_REFERENCE_PLANE:-midplane}
# This is the best diffusion candidate (step 79), not the final step-100 sample.
INIT_NPZ=${INIT_NPZ:-${SOURCE_RUN}/best_structure.npz}
RUN_STAMP=${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}
OUT_DIR=${OUT_DIR:-${WORKSPACE}/logs/refine/wdm_12x12_1310_1550_bei_paper_500plus100_from_diffusion_best_${RUN_STAMP}}
ITERS=${ITERS:-600}
CONSTRAINT_START=${CONSTRAINT_START:-500}

if [[ ! -f "${INIT_NPZ}" ]]; then
    echo "ERROR: initial structure not found: ${INIT_NPZ}" >&2
    exit 1
fi
mkdir -p "${OUT_DIR}"
exec 9>"${WORKSPACE}/logs/refine/.wdm_meep_2d_refine.lock"
if ! flock -n 9; then
    echo "ERROR: another Meep BEI refinement holds the lock" >&2
    exit 1
fi

export RESOLUTION=${RESOLUTION:-20}
export PBS_MAX_RUN_TIME=${PBS_MAX_RUN_TIME:-120}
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
export WDM_TOTAL_STEPS=${ITERS}
export WDM_GRADIENT_BALANCE=sum
export WANDB_MODE=disabled
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/matplotlib-codex}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

ENV_PREFIX="$(conda info --base)/envs/${CONDA_ENV}"
TASK_LD_LIBRARY_PATH="/usr/lib/wsl/lib:${ENV_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
echo "${OUT_DIR}" > "${WORKSPACE}/logs/refine/latest_paper_two_stage_run.txt"

cd "${WORKSPACE}"
conda run --no-capture-output -n "${CONDA_ENV}" env \
    PYTHONUNBUFFERED=1 LD_LIBRARY_PATH="${TASK_LD_LIBRARY_PATH}" \
    WANDB_MODE="${WANDB_MODE}" MPLCONFIGDIR="${MPLCONFIGDIR}" \
    OMP_NUM_THREADS="${OMP_NUM_THREADS}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS}" \
    MKL_NUM_THREADS="${MKL_NUM_THREADS}" \
    mpiexec -n "${MPI_PROCS}" stdbuf -oL -eL python -u \
    scripts/wdm/refine_wdm_paper_two_stage.py \
    --init-npz "${INIT_NPZ}" \
    --out-dir "${OUT_DIR}" \
    --platform "${PLATFORM}" \
    --iters "${ITERS}" --constraint-start "${CONSTRAINT_START}" \
    --minimum-top-nm 150 --etch-depth-nm 150 --sidewall-angle-deg 63 \
    --parameter-reference-plane "${PARAMETER_REFERENCE_PLANE}" \
    "$@" 2>&1 | tee -a "${OUT_DIR}/launcher.out"
