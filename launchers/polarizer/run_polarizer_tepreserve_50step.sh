#!/usr/bin/env bash
set -euo pipefail

export LOG_PATH=/home/kylin/AdjointDiffusion/logs
export CONDA_ENV=adjoint_diffusion_cpu
export TRAIN_LOG_SUBDIR=train_logs
export MODEL_PATH=/home/kylin/AdjointDiffusion/logs/train/train_logs/ema_0.9999_000000.pt
export PBS_PLATFORM=tfln_70_polarizer
export TSR_LIST=50
export IMAGE_SIZE=64
export RUN_STAMP=${RUN_STAMP:-xcut_yprop_tepass_out1p0_1x1_scatterpml_rej0p5_ref0_50step_$(date +%Y%m%d_%H%M)}
export GUIDANCE_TYPE=dps
export ENABLE_RESUME_STATE=True
export PBS_MAX_RUN_TIME=60

# Preserve TE throughput first, then progressively increase the TM rejection
# pressure. The previous rej=3/ref=0.5 run mainly learned to darken both
# polarizations; reflection is not penalized here, so rejected TM may leave
# through reflection/scatter instead of forcing extra TE loss.
export POLARIZER_REJECT_WEIGHT=0.5
export POLARIZER_REFLECT_WEIGHT=0.0
export POLARIZER_TOTAL_STEPS=50
export POLARIZER_REJECT_SCHEDULE=${POLARIZER_REJECT_SCHEDULE:-0:0.5,16:1.0,32:1.5}
export POLARIZER_REFLECT_SCHEDULE=${POLARIZER_REFLECT_SCHEDULE:-0:0.0}

export WANDB_MODE=disabled
export WANDB_DIR=/home/kylin/AdjointDiffusion/wandb
export MPLCONFIGDIR=/tmp/matplotlib-codex
export DISABLE_TORCH_DISTRIBUTED=1
export OPENAI_LOGGER_APPEND=1
export SIM_TYPE=polarizer
export PROP_DIR=te
export CLASS_COND=False

cd "$(cd "$(dirname "$0")/../.." && pwd)" && bash ./01-sample.sh
