#!/usr/bin/env bash
# Unified 100-step 12x12-um (128x128) BEI WDM launcher.
# Consolidates:
#   - run_tfln_xcut_bei_wdm_top12x12_128_1310_1550_paper_minimax_100step.sh (REFERENCE_PLANE=top, OBJECTIVE_PRESET=paper_minimax)
#   - run_tfln_xcut_bei_wdm_12x12_128_1310_1550_paper_minimax_100step.sh    (REFERENCE_PLANE=midplane, OBJECTIVE_PRESET=paper_minimax)
#   - run_tfln_xcut_bei_wdm_12x12_128_1310_1550_100step.sh                  (REFERENCE_PLANE=midplane, OBJECTIVE_PRESET=softmin)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REFERENCE_PLANE="${REFERENCE_PLANE:-top}"
OBJECTIVE_PRESET="${OBJECTIVE_PRESET:-paper_minimax}"

export LOG_PATH="${LOG_PATH:-${REPO_ROOT}/logs}"
export CONDA_ENV="${CONDA_ENV:-adjoint_diffusion_cpu}"
export MPI_PROCS="${MPI_PROCS:-1}"
export TRAIN_LOG_SUBDIR=official_adjointdiffusion_64
export MODEL_PATH="${MODEL_PATH:-${LOG_PATH}/train/official_adjointdiffusion_64/ema_0.9999_025000.pt}"
if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "ERROR: diffusion checkpoint not found: ${MODEL_PATH}" >&2
    exit 1
fi

case "${REFERENCE_PLANE}" in
    top)
        export PBS_PLATFORM=tfln_xcut_bei_300_150_wdm_top12x12_128_1310_1550
        PLANE_TAG="top12x12"
        DEFAULT_SEED=20260906
        ;;
    midplane)
        export PBS_PLATFORM=tfln_xcut_bei_300_150_wdm_12x12_128_1310_1550
        PLANE_TAG="12x12"
        DEFAULT_SEED=20260902
        ;;
    *)
        echo "ERROR: REFERENCE_PLANE must be top or midplane, got '${REFERENCE_PLANE}'" >&2
        exit 2
        ;;
esac

export SIM_TYPE=wdm
export PROP_DIR=wdm
export TSR_LIST=100
export SAMPLING_MAX_NEW_STEPS="${SAMPLING_MAX_NEW_STEPS:-100}"
export SAMPLE_SEED="${SAMPLE_SEED:-${DEFAULT_SEED}}"
export IMAGE_SIZE=128
export IMAGE_HEIGHT=128
export IMAGE_WIDTH=128
export MODEL_NUM_CHANNELS=128
export MODEL_NUM_RES_BLOCKS=2
export MODEL_CHANNEL_MULT=1,2,3,4
export MODEL_ATTENTION_RESOLUTIONS=32,16
export CLASS_COND=True
export ETA_LIST="${ETA_LIST:-0.5}"
export RESOLUTION="${RESOLUTION:-20}"
export GUIDANCE_TYPE=dps
export ENABLE_RESUME_STATE=True
export PBS_MAX_RUN_TIME="${PBS_MAX_RUN_TIME:-120}"
export WDM_POL=TE
export WDM_SHORT_WAVELENGTH_UM=1.31
export WDM_LONG_WAVELENGTH_UM=1.55
export WDM_SHORT_WEIGHT=1.0
export WDM_LONG_WEIGHT=1.0
export WDM_HIGHER_MODE_WEIGHT="${WDM_HIGHER_MODE_WEIGHT:-0.0}"
export WDM_REFLECTION_MODE_COUNT="${WDM_REFLECTION_MODE_COUNT:-1}"
export WDM_TOTAL_STEPS=100
export WDM_CURRICULUM=False
export WDM_GRADIENT_BALANCE=sum

case "${OBJECTIVE_PRESET}" in
    paper_minimax)
        export WDM_OBJECTIVE=paper_minimax
        export WDM_SHORT_OUTPUT_PORT=bottom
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
        export RUN_STAMP="${RUN_STAMP:-wdm_${PLANE_TAG}_128_bei_1310_1550_paper_minimax5_rt120_seed${SAMPLE_SEED}_100step_$(date +%Y%m%d_%H%M%S)}"
        ;;
    softmin)
        export WDM_OBJECTIVE=softmin
        export WDM_SHORT_OUTPUT_PORT=top
        export WDM_DESIRED_WEIGHT="${WDM_DESIRED_WEIGHT:-1.0}"
        export WDM_CROSS_WEIGHT="${WDM_CROSS_WEIGHT:-1.5}"
        export WDM_REFLECT_WEIGHT="${WDM_REFLECT_WEIGHT:-0.2}"
        export WDM_SOFTMIN_TAU="${WDM_SOFTMIN_TAU:-0.02}"
        export WDM_SOFTMIN_SUM_WEIGHT="${WDM_SOFTMIN_SUM_WEIGHT:-0.0}"
        export WDM_THROUGHPUT_WEIGHT="${WDM_THROUGHPUT_WEIGHT:-0.4}"
        export RUN_STAMP="${RUN_STAMP:-wdm_${PLANE_TAG}_128_bei_1310_1550_seed${SAMPLE_SEED}_100step_$(date +%Y%m%d_%H%M%S)}"
        ;;
    *)
        echo "ERROR: OBJECTIVE_PRESET must be paper_minimax or softmin, got '${OBJECTIVE_PRESET}'" >&2
        exit 2
        ;;
esac

export INIT_NPZ_PATH="${INIT_NPZ_PATH:-}"
export INIT_TIMESTEP="${INIT_TIMESTEP:-}"
export INIT_SOURCE_TAG="${INIT_SOURCE_TAG:-}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}"
export DISABLE_TORCH_DISTRIBUTED=1
export OPENAI_LOGGER_APPEND=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

cd "${REPO_ROOT}" && bash ./01-sample.sh
