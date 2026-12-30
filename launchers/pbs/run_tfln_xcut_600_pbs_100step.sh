#!/usr/bin/env bash
# Unified 600-nm X-cut Z-propagating TFLN PBS diffusion sampling launcher.
# Supports fast 2-D TE0/TM0 effective-index search (SOLVER_KIND=2d, default)
# and matching 3-D full-vector FDTD (SOLVER_KIND=3d), on 12x12 um (128x128,
# default) or compact 6x6 um (64x64) footprints.
#
# Examples:
#   bash launchers/pbs/run_tfln_xcut_600_pbs_100step.sh
#   SOLVER_KIND=3d FOOTPRINT=12x12 MPI_PROCS=12 CUDA_VISIBLE_DEVICES="" GPU_ID="" \
#     bash launchers/pbs/run_tfln_xcut_600_pbs_100step.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SOLVER_KIND="${SOLVER_KIND:-2d}"
FOOTPRINT="${FOOTPRINT:-12x12}"

export LOG_PATH="${LOG_PATH:-${REPO_ROOT}/logs}"
export CONDA_ENV="${CONDA_ENV:-adjdiff}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-2}"
export GPU_ID="${GPU_ID-0}"
export MPI_PROCS="${MPI_PROCS:-4}"
export TRAIN_LOG_SUBDIR="${TRAIN_LOG_SUBDIR:-official_adjointdiffusion_64}"
export MODEL_PATH="${MODEL_PATH:-${LOG_PATH}/train/${TRAIN_LOG_SUBDIR}/ema_0.9999_025000.pt}"
if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "ERROR: diffusion checkpoint not found: ${MODEL_PATH}" >&2
    exit 1
fi

case "${FOOTPRINT}:${SOLVER_KIND}" in
    12x12:2d)
        DEFAULT_PLATFORM=tfln_xcut_zprop_600_pbs_2d_12x12_128
        DEFAULT_IMG=128
        DEFAULT_ATTN=32,16
        DEFAULT_RT=100
        ;;
    12x12:3d)
        DEFAULT_PLATFORM=tfln_xcut_zprop_600_pbs_3d_12x12_128
        DEFAULT_IMG=128
        DEFAULT_ATTN=32,16
        DEFAULT_RT=100
        ;;
    6x6:2d)
        DEFAULT_PLATFORM=tfln_xcut_zprop_600_pbs_2d_6x6
        DEFAULT_IMG=64
        DEFAULT_ATTN=16,8
        DEFAULT_RT=80
        ;;
    6x6:3d)
        DEFAULT_PLATFORM=tfln_xcut_zprop_600_pbs_3d_6x6
        DEFAULT_IMG=64
        DEFAULT_ATTN=16,8
        DEFAULT_RT=80
        ;;
    *)
        echo "ERROR: unsupported FOOTPRINT=${FOOTPRINT} SOLVER_KIND=${SOLVER_KIND} (use 12x12|6x6 and 2d|3d)" >&2
        exit 2
        ;;
esac

export PBS_PLATFORM="${PBS_PLATFORM:-${DEFAULT_PLATFORM}}"
export SIM_TYPE=pbs
export PROP_DIR=pbs
export TSR_LIST="${TSR_LIST:-100}"
export SAMPLING_MAX_NEW_STEPS="${SAMPLING_MAX_NEW_STEPS:-100}"
export SAMPLE_SEED="${SAMPLE_SEED:-20260902}"
export IMAGE_SIZE="${IMAGE_SIZE:-${DEFAULT_IMG}}"
export IMAGE_HEIGHT="${IMAGE_HEIGHT:-${IMAGE_SIZE}}"
export IMAGE_WIDTH="${IMAGE_WIDTH:-${IMAGE_SIZE}}"
export MODEL_NUM_CHANNELS="${MODEL_NUM_CHANNELS:-128}"
export MODEL_NUM_RES_BLOCKS="${MODEL_NUM_RES_BLOCKS:-2}"
export MODEL_CHANNEL_MULT="${MODEL_CHANNEL_MULT:-1,2,3,4}"
export MODEL_ATTENTION_RESOLUTIONS="${MODEL_ATTENTION_RESOLUTIONS:-${DEFAULT_ATTN}}"
export CLASS_COND="${CLASS_COND:-True}"
export MANUAL_CLASS_LIST="${MANUAL_CLASS_LIST:-2}"
export ETA_LIST="${ETA_LIST:-1.0}"
export RESOLUTION="${RESOLUTION:-20}"
export GUIDANCE_TYPE="${GUIDANCE_TYPE:-dps}"
export ENABLE_RESUME_STATE="${ENABLE_RESUME_STATE:-True}"
export PBS_MAX_RUN_TIME="${PBS_MAX_RUN_TIME:-${DEFAULT_RT}}"
export PBS_FORWARD_MAX_RUN_TIME="${PBS_FORWARD_MAX_RUN_TIME:-}"
export PBS_DECAY_BY="${PBS_DECAY_BY:-1e-11}"
export PBS_SOURCE_WIDTH="${PBS_SOURCE_WIDTH:-}"
export PBS_SUBPIXEL_TOL="${PBS_SUBPIXEL_TOL:-}"
export PBS_SUBPIXEL_MAXEVAL="${PBS_SUBPIXEL_MAXEVAL:-}"

# Anti-collapse PBS objective (paper_minimax by default prevents dead-port/single-port collapse).
export PBS_OBJECTIVE="${PBS_OBJECTIVE:-paper_minimax}"
export PBS_CROSS_WEIGHT="${PBS_CROSS_WEIGHT:-1.2}"
export PBS_PAPER_TARGET_ERROR_SCALE="${PBS_PAPER_TARGET_ERROR_SCALE:-0.5}"
export PBS_PAPER_CROSSTALK_SCALE="${PBS_PAPER_CROSSTALK_SCALE:-0.15}"
export PBS_PAPER_SMOOTHMAX_TAU="${PBS_PAPER_SMOOTHMAX_TAU:-0.10}"
export PBS_PAPER_SUM_WEIGHT="${PBS_PAPER_SUM_WEIGHT:-0.25}"
export PBS_SOFTMIN_TAU="${PBS_SOFTMIN_TAU:-0.05}"
export PBS_SOFTMIN_SUM_WEIGHT="${PBS_SOFTMIN_SUM_WEIGHT:-0.1}"
export PBS_TE_WEIGHT="${PBS_TE_WEIGHT:-1.0}"
if [[ "${SOLVER_KIND}" == "2d" ]]; then
    export PBS_BAND_WAVELENGTHS_UM="${PBS_BAND_WAVELENGTHS_UM-1.51,1.55,1.59}"
    export PBS_GRAD_BLUR_SIGMA_PX="${PBS_GRAD_BLUR_SIGMA_PX-1.2}"
else
    export PBS_BAND_WAVELENGTHS_UM="${PBS_BAND_WAVELENGTHS_UM-}"
    export PBS_GRAD_BLUR_SIGMA_PX="${PBS_GRAD_BLUR_SIGMA_PX-0}"
fi

export RUN_STAMP="${RUN_STAMP:-pbs_zprop600_${FOOTPRINT}_${SOLVER_KIND}_softmin_seed${SAMPLE_SEED}_${TSR_LIST}step_$(date +%Y%m%d_%H%M%S)}"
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
