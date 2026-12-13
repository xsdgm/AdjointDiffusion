#!/usr/bin/env bash
# Unified 100-step 6x6-um BEI WDM launcher.
# Consolidates run_tfln_xcut_bei_wdm_6x6_100step.sh (775/1550 nm) and
# run_tfln_xcut_bei_wdm_6x6_1310_1550_100step.sh (1310/1550 nm).
#
# Usage:
#   bash launchers/bei_wdm/run_tfln_xcut_bei_wdm_6x6_100step.sh [1310_1550|775_1550]
set -euo pipefail

BAND_PRESET="${1:-${BAND_PRESET:-1310_1550}}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export LOG_PATH="${LOG_PATH:-${REPO_ROOT}/logs}"
export CONDA_ENV="${CONDA_ENV:-adjoint_diffusion_cpu}"
export TRAIN_LOG_SUBDIR=official_adjointdiffusion_64
export MODEL_PATH="${MODEL_PATH:-${LOG_PATH}/train/official_adjointdiffusion_64/ema_0.9999_025000.pt}"
if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "ERROR: diffusion checkpoint not found: ${MODEL_PATH}" >&2
    exit 1
fi

export SIM_TYPE=wdm
export PROP_DIR=wdm
export TSR_LIST=100
export SAMPLING_MAX_NEW_STEPS="${SAMPLING_MAX_NEW_STEPS:-100}"
export SAMPLE_SEED="${SAMPLE_SEED:-20260902}"
export IMAGE_SIZE=64
export IMAGE_HEIGHT=64
export IMAGE_WIDTH=64
export MODEL_NUM_CHANNELS=128
export MODEL_NUM_RES_BLOCKS=2
export MODEL_CHANNEL_MULT=1,2,3,4
export MODEL_ATTENTION_RESOLUTIONS=16,8
export CLASS_COND=True
export ETA_LIST="${ETA_LIST:-0.5}"
export RESOLUTION="${RESOLUTION:-20}"
export GUIDANCE_TYPE=dps
export ENABLE_RESUME_STATE=True
export PBS_MAX_RUN_TIME="${PBS_MAX_RUN_TIME:-60}"

case "${BAND_PRESET}" in
    1310_1550)
        export PBS_PLATFORM=tfln_xcut_bei_300_150_wdm_6x6_1310_1550
        export WDM_SHORT_WAVELENGTH_UM=1.31
        export WDM_LONG_WAVELENGTH_UM=1.55
        export WDM_SHORT_OUTPUT_PORT=top
        export RUN_STAMP="${RUN_STAMP:-wdm_6x6_bei_1310_1550_seed${SAMPLE_SEED}_100step_$(date +%Y%m%d_%H%M%S)}"
        ;;
    775_1550)
        export PBS_PLATFORM=tfln_xcut_bei_300_150_wdm_6x6
        export WDM_SHORT_WAVELENGTH_UM=0.775
        export WDM_LONG_WAVELENGTH_UM=1.55
        export WDM_SHORT_OUTPUT_PORT=bottom
        export RUN_STAMP="${RUN_STAMP:-wdm_6x6_bei_775_1550_seed${SAMPLE_SEED}_100step_$(date +%Y%m%d_%H%M%S)}"
        ;;
    *)
        echo "Usage: $0 [1310_1550|775_1550]" >&2
        exit 2
        ;;
esac

export WDM_OBJECTIVE=softmin
export WDM_POL=TE
export WDM_DESIRED_WEIGHT="${WDM_DESIRED_WEIGHT:-1.0}"
export WDM_CROSS_WEIGHT="${WDM_CROSS_WEIGHT:-1.5}"
export WDM_REFLECT_WEIGHT="${WDM_REFLECT_WEIGHT:-0.2}"
export WDM_SHORT_WEIGHT=1.0
export WDM_LONG_WEIGHT=1.0
export WDM_SOFTMIN_TAU="${WDM_SOFTMIN_TAU:-0.02}"
export WDM_SOFTMIN_SUM_WEIGHT="${WDM_SOFTMIN_SUM_WEIGHT:-0.0}"
export WDM_THROUGHPUT_WEIGHT="${WDM_THROUGHPUT_WEIGHT:-0.4}"
export WDM_HIGHER_MODE_WEIGHT="${WDM_HIGHER_MODE_WEIGHT:-0.0}"
export WDM_REFLECTION_MODE_COUNT="${WDM_REFLECTION_MODE_COUNT:-1}"
export WDM_TOTAL_STEPS=100
export WDM_CURRICULUM=False
export WDM_GRADIENT_BALANCE=sum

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
