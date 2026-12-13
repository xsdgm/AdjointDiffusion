#!/usr/bin/env bash
set -euo pipefail

# Paper-style 2-D birefringent effective-index WDM:
#   300 nm X-cut LN film, 150 nm etch, 150 nm residual slab
#   30 x 10 um mid-plane design region
#   775 nm -> bottom port, 1550 nm -> top port
export LOG_PATH=${LOG_PATH:-/home/kylin/AdjointDiffusion/logs}
export CONDA_ENV=${CONDA_ENV:-adjoint_diffusion_cpu}
export TRAIN_LOG_SUBDIR=${TRAIN_LOG_SUBDIR:-train_logs}
export MODEL_PATH=${MODEL_PATH:-/home/kylin/AdjointDiffusion/logs/train/train_logs/ema_0.9999_000000.pt}

export PBS_PLATFORM=tfln_xcut_bei_300_150_wdm_30x10
export SIM_TYPE=wdm
export PROP_DIR=wdm
export TSR_LIST=${TSR_LIST:-50}
export IMAGE_SIZE=${IMAGE_SIZE:-64}
export RUN_STAMP=${RUN_STAMP:-tfln_xcut_bei_300_150_wdm_30x10_$(date +%Y%m%d_%H%M)}
export GUIDANCE_TYPE=${GUIDANCE_TYPE:-dps}
export ENABLE_RESUME_STATE=${ENABLE_RESUME_STATE:-True}
export PBS_MAX_RUN_TIME=${PBS_MAX_RUN_TIME:-200}

export WDM_OBJECTIVE=${WDM_OBJECTIVE:-fixed}
export WDM_CURRICULUM=False
export WDM_GRADIENT_BALANCE=sum
export WDM_POL=TE
export WDM_SHORT_WAVELENGTH_UM=0.775
export WDM_LONG_WAVELENGTH_UM=1.55
export WDM_SHORT_OUTPUT_PORT=bottom
export WDM_CROSS_WEIGHT=${WDM_CROSS_WEIGHT:-1.0}
export WDM_DESIRED_WEIGHT=${WDM_DESIRED_WEIGHT:-1.0}
export WDM_REFLECT_WEIGHT=${WDM_REFLECT_WEIGHT:-0.0}
export WDM_SHORT_WEIGHT=${WDM_SHORT_WEIGHT:-1.0}
export WDM_LONG_WEIGHT=${WDM_LONG_WEIGHT:-1.0}
export WDM_THROUGHPUT_WEIGHT=0.0
export WDM_HIGHER_MODE_WEIGHT=0.0

export INIT_NPZ_PATH=${INIT_NPZ_PATH:-}
export INIT_TIMESTEP=${INIT_TIMESTEP:-}
export INIT_SOURCE_TAG=${INIT_SOURCE_TAG:-}
export SAMPLING_MAX_NEW_STEPS=${SAMPLING_MAX_NEW_STEPS:-50}
export WANDB_MODE=${WANDB_MODE:-disabled}
export WANDB_DIR=${WANDB_DIR:-/home/kylin/AdjointDiffusion/wandb}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/matplotlib-codex}
export DISABLE_TORCH_DISTRIBUTED=1
export OPENAI_LOGGER_APPEND=1
export CLASS_COND=${CLASS_COND:-False}

cd "$(cd "$(dirname "$0")/../.." && pwd)" && bash ./01-sample.sh
