#!/usr/bin/env bash
set -euo pipefail

export LOG_PATH=/home/kylin/AdjointDiffusion/logs
export CONDA_ENV=adjoint_diffusion_cpu
export TRAIN_LOG_SUBDIR=train_logs
export MODEL_PATH=/home/kylin/AdjointDiffusion/logs/train/train_logs/ema_0.9999_000000.pt

export PBS_PLATFORM=tfln_70_wdm_6x6_taper_if1p25_1p45_out1p0
export SIM_TYPE=wdm
export PROP_DIR=wdm
export TSR_LIST=${TSR_LIST:-100}
export IMAGE_SIZE=64
export ETA_LIST=${ETA_LIST:-0.5}
export RESOLUTION=${RESOLUTION:-20}
export RUN_STAMP=${RUN_STAMP:-wdm_6x6_taper_if1p25_1p45_to1p0_xtalk1p5_ref0p2_hom0p25_softmin_tau0p02_throughput0p4_eta0p5_res20_100step_$(date +%Y%m%d_%H%M)}
export GUIDANCE_TYPE=dps
export ENABLE_RESUME_STATE=True
export PBS_MAX_RUN_TIME=${PBS_MAX_RUN_TIME:-60}

# Strict routing margins determine the soft-min branch weights. The desired
# transmission reward is added only after the soft-min, so it cannot make a
# wrong-port branch look correctly routed.
export WDM_OBJECTIVE=${WDM_OBJECTIVE:-softmin}
export WDM_POL=${WDM_POL:-TE}
export WDM_SHORT_WAVELENGTH_UM=${WDM_SHORT_WAVELENGTH_UM:-1.31}
export WDM_LONG_WAVELENGTH_UM=${WDM_LONG_WAVELENGTH_UM:-1.55}
export WDM_DESIRED_WEIGHT=${WDM_DESIRED_WEIGHT:-1.0}
export WDM_CROSS_WEIGHT=${WDM_CROSS_WEIGHT:-1.5}
export WDM_REFLECT_WEIGHT=${WDM_REFLECT_WEIGHT:-0.2}
export WDM_SHORT_WEIGHT=${WDM_SHORT_WEIGHT:-1.0}
export WDM_LONG_WEIGHT=${WDM_LONG_WEIGHT:-1.0}
export WDM_SOFTMIN_TAU=${WDM_SOFTMIN_TAU:-0.02}
export WDM_SOFTMIN_SUM_WEIGHT=${WDM_SOFTMIN_SUM_WEIGHT:-0.0}
export WDM_THROUGHPUT_WEIGHT=${WDM_THROUGHPUT_WEIGHT:-0.4}
export WDM_SELECTION_METRIC=${WDM_SELECTION_METRIC:-wdm_worst_margin_xtalk1p5_v3}
# Penalize output power converted out of the selected TE0.  Bands 2-4 are
# measured on a wider aperture so slab-like and higher-order content cannot
# improve the routing margin by escaping the production TE0 monitors.
export WDM_HIGHER_MODE_WEIGHT=${WDM_HIGHER_MODE_WEIGHT:-0.25}
export WDM_HIGHER_MODE_COUNT=${WDM_HIGHER_MODE_COUNT:-4}
export WDM_HIGHER_MODE_SPAN_Y_UM=${WDM_HIGHER_MODE_SPAN_Y_UM:-2.2}

export INIT_NPZ_PATH=
export INIT_TIMESTEP=
export INIT_SOURCE_TAG=
export SAMPLING_MAX_NEW_STEPS=${SAMPLING_MAX_NEW_STEPS:-100}

export WANDB_MODE=disabled
export WANDB_DIR=/home/kylin/AdjointDiffusion/wandb
export MPLCONFIGDIR=/tmp/matplotlib-codex
export DISABLE_TORCH_DISTRIBUTED=1
export OPENAI_LOGGER_APPEND=1
export CLASS_COND=False

cd "$(cd "$(dirname "$0")/../.." && pwd)" && bash ./01-sample.sh
