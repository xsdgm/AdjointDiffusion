#!/usr/bin/env bash
set -euo pipefail

# 12x16-um, native 128x192 BEI WDM optimization using the matching rectangular
# unconditional diffusion prior trained on CPU.
export LOG_PATH=${LOG_PATH:-/home/kylin/AdjointDiffusion/logs}
export CONDA_ENV=${CONDA_ENV:-adjoint_diffusion_cpu}
export MPI_PROCS=${MPI_PROCS:-1}
export TRAIN_LOG_SUBDIR=train_logs_128x192_cpu
export MODEL_PATH=${MODEL_PATH:-${LOG_PATH}/train/train_logs_128x192_cpu/ema_0.9999_025000.pt}
if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "ERROR: diffusion checkpoint not found: ${MODEL_PATH}" >&2
    exit 1
fi

export PBS_PLATFORM=tfln_xcut_bei_300_150_wdm_12x16_128x192_1310_1550
export SIM_TYPE=wdm
export PROP_DIR=wdm
export TSR_LIST=100
export SAMPLING_MAX_NEW_STEPS=${SAMPLING_MAX_NEW_STEPS:-100}
export SAMPLE_SEED=${SAMPLE_SEED:-20260903}
export IMAGE_SIZE=128
export IMAGE_HEIGHT=128
export IMAGE_WIDTH=192
export MODEL_NUM_CHANNELS=64
export MODEL_NUM_RES_BLOCKS=2
export MODEL_CHANNEL_MULT=1,2,3,4
export MODEL_ATTENTION_RESOLUTIONS=32,16
export CLASS_COND=False
export ETA_LIST=${ETA_LIST:-0.5}
export RESOLUTION=${RESOLUTION:-20}
export RUN_STAMP=${RUN_STAMP:-wdm_12x16_128x192_bei_1310_1550_paper_minimax5_rt120_seed${SAMPLE_SEED}_100step_$(date +%Y%m%d_%H%M%S)}
export GUIDANCE_TYPE=dps
export ENABLE_RESUME_STATE=True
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
export WDM_REFLECTION_MODE_COUNT=1
export WDM_TOTAL_STEPS=100
export WDM_CURRICULUM=False
export WDM_GRADIENT_BALANCE=sum

export INIT_NPZ_PATH=
export INIT_TIMESTEP=
export INIT_SOURCE_TAG=
export WANDB_MODE=${WANDB_MODE:-disabled}
export WANDB_DIR=${WANDB_DIR:-${LOG_PATH}/../wandb}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/matplotlib-codex}
export DISABLE_TORCH_DISTRIBUTED=1
export OPENAI_LOGGER_APPEND=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

cd "$(cd "$(dirname "$0")/../.." && pwd)" && bash ./01-sample.sh
