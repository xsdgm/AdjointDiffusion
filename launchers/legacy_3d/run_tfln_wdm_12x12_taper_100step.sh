#!/usr/bin/env bash
set -euo pipefail

export LOG_PATH=/home/kylin/AdjointDiffusion/logs
export CONDA_ENV=adjoint_diffusion_mpi
export MPI_PROCS=${MPI_PROCS:-8}
export SAMPLE_SEED=${SAMPLE_SEED:-20260806}
# Prevent each MPI rank from starting its own BLAS/OpenMP thread pool.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export TRAIN_LOG_SUBDIR=official_adjointdiffusion_64
OFFICIAL_64_MODEL=/home/kylin/AdjointDiffusion/logs/train/official_adjointdiffusion_64/ema_0.9999_025000.pt
export MODEL_PATH=${MODEL_PATH:-${OFFICIAL_64_MODEL}}
if [ ! -f "${MODEL_PATH}" ]; then
    echo "ERROR: Korean official 64x64 EMA checkpoint not found: ${MODEL_PATH}" >&2
    exit 1
fi

# Only one memory-heavy 3D Meep diffusion job may run at a time. The lock is
# inherited by the child process and released automatically when the run exits.
mkdir -p "${LOG_PATH}/sim-guided"
WDM_RUN_LOCK="${LOG_PATH}/sim-guided/.wdm_3d_meep.lock"
exec 9>"${WDM_RUN_LOCK}"
if ! flock -n 9; then
    echo "ERROR: another 3D WDM diffusion run holds ${WDM_RUN_LOCK}" >&2
    exit 1
fi

# --- Original-style 64x64 AdjointDiffusion WDM platform -------------------
# The optimisable footprint is 12x12 um on the original 64x64 diffusion grid.
# Its 187.5-nm optimisation pixels are distinct from the 40-nm Meep Yee cells.
# Input and both outputs are uniform 1.0 um wide, with no fixed output taper.
# First-stage sidewalls are physical 90 degrees (0 degrees from vertical in the
# platform), preserving the exact differentiable vertical extrusion.
# Allow controlled A/B runs to reuse the exact production model/FOM settings
# while changing only the physical platform.  The default remains the 12x12
# production platform.
export PBS_PLATFORM=${PBS_PLATFORM:-tfln_70_wdm_12x12_out1p0_vertical90_64_xcut_zprop}
export SIM_TYPE=wdm
export PROP_DIR=wdm
export TSR_LIST=${TSR_LIST:-100}
# Match the Korean AdjointDiffusion 64x64 U-Net exactly: four resolution
# levels, attention at 16x16 and 8x8 in encoder/decoder, plus bottleneck
# attention.  Keep these explicit so a future default change cannot silently
# alter checkpoint compatibility.
export IMAGE_SIZE=64
export IMAGE_HEIGHT=64
export IMAGE_WIDTH=64
export MODEL_NUM_CHANNELS=128
export MODEL_NUM_RES_BLOCKS=2
export MODEL_CHANNEL_MULT=1,2,3,4
export MODEL_ATTENTION_RESOLUTIONS=16,8
export ETA_LIST=${ETA_LIST:-0.5}
# Meep resolution is cells/um, so 25 cells/um gives a 40-nm isotropic Yee grid.
# This is intentionally finer than the restored 187.5-nm optimisation pixels.
export RESOLUTION=${RESOLUTION:-25}
export RUN_STAMP=${RUN_STAMP:-wdm_12x12_xcut_zprop_korean_official_ema25k_class0_attention_vertical90_uniform1p0_mpi${MPI_PROCS}_fixed_fom_v5_res25_100step_$(date +%Y%m%d_%H%M%S)}
export GUIDANCE_TYPE=dps
export ENABLE_RESUME_STATE=True
export PBS_MAX_RUN_TIME=${PBS_MAX_RUN_TIME:-60}

# Fixed modal-overlap FOM, following the published inverse-designed WDM target:
#   J = [T31(lambda_short) - 1.5*T21(lambda_short) - 0.2*R - 0.25*H]
#     + [T21(lambda_long)  - 1.5*T31(lambda_long)  - 0.2*R - 0.25*H]
# T is normalized TE00 modal power, R is reflected modal power, and H is summed
# higher-order output power. The paper gives the port-overlap target but not
# numerical penalty weights; the constant guardrail weights here are ours.
export WDM_OBJECTIVE=${WDM_OBJECTIVE:-fixed}
export WDM_POL=${WDM_POL:-TE}
export WDM_SHORT_WAVELENGTH_UM=${WDM_SHORT_WAVELENGTH_UM:-1.31}
export WDM_LONG_WAVELENGTH_UM=${WDM_LONG_WAVELENGTH_UM:-1.55}
export WDM_DESIRED_WEIGHT=${WDM_DESIRED_WEIGHT:-1.0}
export WDM_CROSS_WEIGHT=${WDM_CROSS_WEIGHT:-1.5}
export WDM_REFLECT_WEIGHT=${WDM_REFLECT_WEIGHT:-0.2}
export WDM_SHORT_WEIGHT=${WDM_SHORT_WEIGHT:-1.0}
export WDM_LONG_WEIGHT=${WDM_LONG_WEIGHT:-1.0}
export WDM_THROUGHPUT_WEIGHT=${WDM_THROUGHPUT_WEIGHT:-0.0}
export WDM_SELECTION_METRIC=${WDM_SELECTION_METRIC:-wdm_worst_margin_multimode_fixed_fom_v5}
# Penalize output power converted out of the selected TE0.  Bands 2-4 are
# measured on a wider aperture so slab-like and higher-order content cannot
# improve the routing margin by escaping the production TE0 monitors.
# A 3.0-um aperture still captures radiation and higher-order content around
# each 1.0-um production waveguide without changing the physical port width.
export WDM_HIGHER_MODE_WEIGHT=${WDM_HIGHER_MODE_WEIGHT:-0.25}
export WDM_HIGHER_MODE_COUNT=${WDM_HIGHER_MODE_COUNT:-4}
export WDM_HIGHER_MODE_SPAN_Y_UM=${WDM_HIGHER_MODE_SPAN_Y_UM:-3.0}
# Approximate total backward scattering with four no-parity input modes instead
# of counting only reflected TE0.
export WDM_REFLECTION_MODE_COUNT=${WDM_REFLECTION_MODE_COUNT:-4}
export WDM_REFLECTION_MODE_SPAN_Y_UM=${WDM_REFLECTION_MODE_SPAN_Y_UM:-3.0}

# Fixed objective: no step-dependent curriculum or changing penalty weights.
export WDM_TOTAL_STEPS=100
export WDM_CURRICULUM=False

# Exact derivative of the fixed scalar FOM. Per-channel normalization and
# PCGrad are disabled because they are not the derivative of this scalar.
export WDM_GRADIENT_BALANCE=sum

export INIT_NPZ_PATH=${INIT_NPZ_PATH:-}
export INIT_TIMESTEP=${INIT_TIMESTEP:-}
export INIT_SOURCE_TAG=${INIT_SOURCE_TAG:-}
export SAMPLING_MAX_NEW_STEPS=${SAMPLING_MAX_NEW_STEPS:-100}

export WANDB_MODE=disabled
export WANDB_DIR=/home/kylin/AdjointDiffusion/wandb
export MPLCONFIGDIR=/tmp/matplotlib-codex
export DISABLE_TORCH_DISTRIBUTED=1
export OPENAI_LOGGER_APPEND=1
# The Korean official checkpoint was trained jointly on the three structural
# feature-size classes and contains label_emb weights.  01-sample.sh selects
# class 0, the first (sigma=2) structural prior used by the original project.
export CLASS_COND=True

cd "$(cd "$(dirname "$0")/../.." && pwd)" && bash ./01-sample.sh
