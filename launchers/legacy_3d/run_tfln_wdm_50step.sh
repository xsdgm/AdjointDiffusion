#!/usr/bin/env bash
set -euo pipefail

export LOG_PATH=/home/kylin/AdjointDiffusion/logs
export CONDA_ENV=adjoint_diffusion_cpu
export TRAIN_LOG_SUBDIR=train_logs
export MODEL_PATH=/home/kylin/AdjointDiffusion/logs/train/train_logs/ema_0.9999_000000.pt

# Reuse the original 6x6 um x-cut/Y-propagating TFLN PBS platform, changing
# only the two output widths to 1.0 um and matching monitor spans to 1.4 um.
export PBS_PLATFORM=tfln_70_wdm_out1p0
export SIM_TYPE=wdm
export PROP_DIR=wdm
export TSR_LIST=50
export IMAGE_SIZE=64
export RUN_STAMP=${RUN_STAMP:-pbs_geometry_out1p0_portlead0p5_wdm_2target_cross1_ref0p2_50step_full_$(date +%Y%m%d_%H%M)}
export GUIDANCE_TYPE=dps
export ENABLE_RESUME_STATE=True
export PBS_MAX_RUN_TIME=${PBS_MAX_RUN_TIME:-60}

# Only the objective changes from PBS polarization routing to wavelength routing:
#   FOM = 2*T(1310 nm, upper) + 2*T(1550 nm, lower)
#       - T(1310 nm, lower) - T(1550 nm, upper)
#       - alpha*(R(1310 nm) + R(1550 nm)), alpha=0.2 by default.
export WDM_OBJECTIVE=${WDM_OBJECTIVE:-linear}
export WDM_POL=${WDM_POL:-TE}
export WDM_SHORT_WAVELENGTH_UM=${WDM_SHORT_WAVELENGTH_UM:-1.31}
export WDM_LONG_WAVELENGTH_UM=${WDM_LONG_WAVELENGTH_UM:-1.55}
export WDM_CROSS_WEIGHT=${WDM_CROSS_WEIGHT:-1.0}
export WDM_DESIRED_WEIGHT=${WDM_DESIRED_WEIGHT:-2.0}
export WDM_REFLECT_WEIGHT=${WDM_REFLECT_WEIGHT:-0.2}
export WDM_SHORT_WEIGHT=${WDM_SHORT_WEIGHT:-1.0}
export WDM_LONG_WEIGHT=${WDM_LONG_WEIGHT:-1.0}

# Start from the same diffusion prior as the PBS design, with no fixed MMI seed.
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
