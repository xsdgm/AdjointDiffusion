#!/usr/bin/env bash
set -euo pipefail

export LOG_PATH=/home/kylin/AdjointDiffusion/logs
export CONDA_ENV=adjoint_diffusion_cpu
export TRAIN_LOG_SUBDIR=train_logs
export MODEL_PATH=/home/kylin/AdjointDiffusion/logs/train/train_logs/ema_0.9999_000000.pt

export PBS_PLATFORM=tfln_70_wdm_6x6_taper_if1p25_1p45_out1p0
export SIM_TYPE=wdm
export PROP_DIR=wdm
export TSR_LIST=50
export IMAGE_SIZE=64
export ETA_LIST=0.5
export RESOLUTION=${RESOLUTION:-20}
export RUN_STAMP=${RUN_STAMP:-wdm_6x6_taper_if1p25_1p45_to1p0_L2_straight1_2target_cross1_ref0p2_softmin_tau0p01_sum0p02_eta0p5_res20_50step_$(date +%Y%m%d_%H%M)}
export GUIDANCE_TYPE=dps
export ENABLE_RESUME_STATE=True
export PBS_MAX_RUN_TIME=${PBS_MAX_RUN_TIME:-60}

# Routing-margin branches.  A branch becomes negative whenever its cross-port
# TE0 power exceeds its desired-port TE0 power (apart from the small R term).
export WDM_OBJECTIVE=softmin
export WDM_POL=TE
export WDM_SHORT_WAVELENGTH_UM=1.31
export WDM_LONG_WAVELENGTH_UM=1.55
export WDM_DESIRED_WEIGHT=2.0
export WDM_CROSS_WEIGHT=1.0
export WDM_REFLECT_WEIGHT=0.2
export WDM_SHORT_WEIGHT=1.0
export WDM_LONG_WEIGHT=1.0
export WDM_SOFTMIN_TAU=0.01
export WDM_SOFTMIN_SUM_WEIGHT=0.02

export INIT_NPZ_PATH=
export INIT_TIMESTEP=
export INIT_SOURCE_TAG=
export SAMPLING_MAX_NEW_STEPS=${SAMPLING_MAX_NEW_STEPS:-50}

export WANDB_MODE=disabled
export WANDB_DIR=/home/kylin/AdjointDiffusion/wandb
export MPLCONFIGDIR=/tmp/matplotlib-codex
export DISABLE_TORCH_DISTRIBUTED=1
export OPENAI_LOGGER_APPEND=1
export CLASS_COND=False

cd "$(cd "$(dirname "$0")/../.." && pwd)" && bash ./01-sample.sh
