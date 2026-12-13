#!/usr/bin/env bash
# Unified rectangular (128x192 or 128x256) BEI / 3D-FDTD short-edge WDM launcher.
# Consolidates:
#   - run_tfln_xcut_bei_wdm_rect_shortedge_100step.sh
#   - run_bei12x16_continuation_100step.sh       (CONTINUATION=1)
#   - run_bei12x16_shared_mapping_100step.sh     (CONTINUATION=0)
#   - run_tfln_xcut_bei_wdm_12x16_128x192_1310_1550_paper_minimax_100step.sh (PRIOR_MODE=cpu25k)
#
# Usage:
#   bash launchers/bei_wdm/run_tfln_xcut_bei_wdm_rect_shortedge_100step.sh [192|256] [GPU_ID]
set -euo pipefail

WIDTH="${1:-192}"
PHYSICAL_GPU_ID="${2:-0}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SOLVER_KIND="${SOLVER_KIND:-bei}"
PRIOR_MODE="${PRIOR_MODE:-gpu50k}"
CONTINUATION="${CONTINUATION:-${WDM_DIFFUSION_CONTINUATION:-0}}"

export LOG_PATH="${LOG_PATH:-${REPO_ROOT}/logs}"
export CONDA_ENV="${CONDA_ENV:-adjdiff}"
export MPI_PROCS="${MPI_PROCS:-1}"

case "${WIDTH}" in
    192)
        if [[ "${PRIOR_MODE}" == "cpu25k" ]]; then
            export MODEL_PATH="${MODEL_PATH:-${LOG_PATH}/train/train_logs_128x192_cpu/ema_0.9999_025000.pt}"
            BEI_PLATFORM=tfln_xcut_bei_300_150_wdm_12x16_128x192_1310_1550
        else
            export MODEL_PATH="${MODEL_PATH:-${LOG_PATH}/train/train_logs_128x192_gpu0_continue50k/ema_0.9999_050000.pt}"
            BEI_PLATFORM=tfln_xcut_bei_300_150_wdm_top12x16_128x192_1310_1550
        fi
        FDTD3D_PLATFORM=tfln_xcut_300_150_wdm_top12x16_128x192_1310_1550_63_3d
        PHYSICAL_SIZE=12x16
        ;;
    256)
        export MODEL_PATH="${MODEL_PATH:-${LOG_PATH}/train/train_logs_128x256_gpu1_25k/ema_0.9999_025000.pt}"
        BEI_PLATFORM=tfln_xcut_bei_300_150_wdm_top12x24_128x256_1310_1550
        FDTD3D_PLATFORM=tfln_xcut_300_150_wdm_top12x24_128x256_1310_1550_63_3d
        PHYSICAL_SIZE=12x24
        ;;
    *)
        echo "WIDTH must be 192 or 256" >&2
        exit 2
        ;;
esac

case "${SOLVER_KIND}" in
    bei) export PBS_PLATFORM="${BEI_PLATFORM}" ;;
    fdtd3d) export PBS_PLATFORM="${FDTD3D_PLATFORM}" ;;
    *) echo "SOLVER_KIND must be bei or fdtd3d" >&2; exit 2 ;;
esac

[[ -s "${MODEL_PATH}" ]] || { echo "ERROR: missing ${MODEL_PATH}" >&2; exit 1; }

if [[ "${PHYSICAL_GPU_ID}" != "cpu" && -n "${PHYSICAL_GPU_ID}" ]]; then
    export CUDA_VISIBLE_DEVICES="${PHYSICAL_GPU_ID}"
    export GPU_ID=0
else
    export CUDA_VISIBLE_DEVICES=""
    export GPU_ID=""
fi

if [[ "${CONTINUATION}" == "1" ]]; then
    export WDM_DIFFUSION_CONTINUATION=1
    MODE_TAG="continuation_v4"
else
    MODE_TAG="shortedge"
fi

export SIM_TYPE=wdm
export PROP_DIR=wdm
export TSR_LIST=100
export SAMPLING_MAX_NEW_STEPS="${SAMPLING_MAX_NEW_STEPS:-100}"
export SAMPLE_SEED="${SAMPLE_SEED:-$((20260909 + WIDTH))}"
export IMAGE_SIZE=128
export IMAGE_HEIGHT=128
export IMAGE_WIDTH="${WIDTH}"
export MODEL_NUM_CHANNELS=64
export MODEL_NUM_RES_BLOCKS=2
export MODEL_CHANNEL_MULT=1,2,3,4
export MODEL_ATTENTION_RESOLUTIONS=32,16
export CLASS_COND=False
export ETA_LIST="${ETA_LIST:-0.5}"
export RESOLUTION="${RESOLUTION:-20}"
export RUN_STAMP="${RUN_STAMP:-wdm_top${PHYSICAL_SIZE}_img128x${WIDTH}_${SOLVER_KIND}_${MODE_TAG}_seed${SAMPLE_SEED}_100step_$(date +%Y%m%d_%H%M%S)}"
export GUIDANCE_TYPE=dps
export ENABLE_RESUME_STATE=True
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
export WDM_REFLECTION_MODE_COUNT=1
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

cd "${REPO_ROOT}"
exec bash "${REPO_ROOT}/01-sample.sh"
