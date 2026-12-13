#!/usr/bin/env bash
set -euo pipefail

export LOG_PATH=/home/kylin/AdjointDiffusion/logs
export CONDA_ENV=adjoint_diffusion_cpu
export TRAIN_LOG_SUBDIR=train_logs
export MODEL_PATH=/home/kylin/AdjointDiffusion/logs/train/train_logs/ema_0.9999_000000.pt
export PBS_PLATFORM=tfln_70_polarizer_dump
export TSR_LIST=50
export IMAGE_SIZE=64
export RUN_STAMP=${RUN_STAMP:-xcut_yprop_out1p5_gap2_softmin_tau0p1_sum0p2_50step_pilot10_$(date +%Y%m%d_%H%M)}
export GUIDANCE_TYPE=dps
export ENABLE_RESUME_STATE=True
export PBS_MAX_RUN_TIME=60

# Branch-balanced dump-port polarizer objective:
#   S_TE = TE_upper - 0.5*TE_lower
#   S_TM = TM_lower - TM_upper
#   softmin(S_TE, S_TM; tau=0.1) + 0.2*(S_TE+S_TM)
export POLARIZER_USE_DUMP_PORT=True
export POLARIZER_OBJECTIVE=${POLARIZER_OBJECTIVE:-softmin}
export POLARIZER_SOFTMIN_TE_CROSS_WEIGHT=${POLARIZER_SOFTMIN_TE_CROSS_WEIGHT:-0.5}
export POLARIZER_SOFTMIN_TM_CROSS_WEIGHT=${POLARIZER_SOFTMIN_TM_CROSS_WEIGHT:-1.0}
export POLARIZER_SOFTMIN_TAU=${POLARIZER_SOFTMIN_TAU:-0.1}
export POLARIZER_SOFTMIN_SUM_WEIGHT=${POLARIZER_SOFTMIN_SUM_WEIGHT:-0.2}
# Run ten positions from the normal 50-step schedule, save a compatible resume
# checkpoint, then exit for inspection. Unset this variable to continue 40 steps.
export SAMPLING_MAX_NEW_STEPS=${SAMPLING_MAX_NEW_STEPS:-10}
# The following legacy weights/schedule are retained for
# POLARIZER_OBJECTIVE=polarizer and ignored in PBS mode.
export POLARIZER_TE_DUMP_WEIGHT=${POLARIZER_TE_DUMP_WEIGHT:-0.2}
export POLARIZER_TM_DUMP_WEIGHT=${POLARIZER_TM_DUMP_WEIGHT:-0.3}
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
