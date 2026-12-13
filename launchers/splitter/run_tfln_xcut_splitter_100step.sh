#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export LOG_PATH="${LOG_PATH:-${REPO_ROOT}/logs}"
export CONDA_ENV="${CONDA_ENV:-adjdiff}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export GPU_ID="${GPU_ID:-0}"
export MPI_PROCS="${MPI_PROCS:-1}"
export TRAIN_LOG_SUBDIR="${TRAIN_LOG_SUBDIR:-official_adjointdiffusion_64}"
export MODEL_PATH="${MODEL_PATH:-${LOG_PATH}/train/${TRAIN_LOG_SUBDIR}/ema_0.9999_025000.pt}"
if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "ERROR: diffusion checkpoint not found: ${MODEL_PATH}" >&2
    exit 1
fi

# Default to fast 2-D BEI X-cut splitter; override PBS_PLATFORM=tfln_xcut_300_150_splitter_6x6_3d for 3-D FDTD.
export PBS_PLATFORM="${PBS_PLATFORM:-tfln_xcut_bei_300_150_splitter_6x6_1550}"
export SIM_TYPE=splitter
export PROP_DIR=split
export SPLITTER_POL="${SPLITTER_POL:-TE}"
export TSR_LIST="${TSR_LIST:-100}"
export SAMPLING_MAX_NEW_STEPS="${SAMPLING_MAX_NEW_STEPS:-100}"
export SAMPLE_SEED="${SAMPLE_SEED:-20260902}"
export IMAGE_SIZE=64
export IMAGE_HEIGHT=64
export IMAGE_WIDTH=64
export MODEL_NUM_CHANNELS=128
export MODEL_NUM_RES_BLOCKS=2
export MODEL_CHANNEL_MULT=1,2,3,4
export MODEL_ATTENTION_RESOLUTIONS=16,8
export CLASS_COND=True
export ETA_LIST="${ETA_LIST:-0.5}"
export RESOLUTION="${RESOLUTION:-20}"
export RUN_STAMP="${RUN_STAMP:-splitter_xcut_1550_seed${SAMPLE_SEED}_${TSR_LIST}step_$(date +%Y%m%d_%H%M%S)}"
export GUIDANCE_TYPE=dps
export ENABLE_RESUME_STATE=True
export PBS_MAX_RUN_TIME="${PBS_MAX_RUN_TIME:-60}"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}"
export DISABLE_TORCH_DISTRIBUTED=1
export OPENAI_LOGGER_APPEND=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

cd "${REPO_ROOT}" && bash ./01-sample.sh
