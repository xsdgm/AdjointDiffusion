#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE="${WORKSPACE:-${REPO_ROOT}}"
PIPELINE_STAMP=${PIPELINE_STAMP:-wdm_12x12_img64_original_attention_vertical90_train25k_then_sample100_$(date +%Y%m%d_%H%M%S)}
TRAIN_CPU_THREADS=${TRAIN_CPU_THREADS:-20}
MPI_PROCS=${MPI_PROCS:-8}
MODEL_PATH=${WORKSPACE}/logs/train/train_logs_wdm_64_original/ema_0.9999_025000.pt

cd "${WORKSPACE}"

echo "[pipeline] stage=train64 target_step=25000 cpu_threads=${TRAIN_CPU_THREADS}"
OMP_NUM_THREADS="${TRAIN_CPU_THREADS}" \
OPENBLAS_NUM_THREADS="${TRAIN_CPU_THREADS}" \
MKL_NUM_THREADS="${TRAIN_CPU_THREADS}" \
TRAIN_STEPS=25000 \
bash "${WORKSPACE}/launchers/train/run_train_tfln_wdm_64_original.sh"

if [ ! -s "${MODEL_PATH}" ]; then
    echo "ERROR: expected trained EMA checkpoint is missing: ${MODEL_PATH}" >&2
    exit 1
fi

echo "[pipeline] stage=sample100 stamp=${PIPELINE_STAMP} mpi_procs=${MPI_PROCS}"
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
MODEL_PATH="${MODEL_PATH}" \
RUN_STAMP="${PIPELINE_STAMP}" \
MPI_PROCS="${MPI_PROCS}" \
SAMPLING_MAX_NEW_STEPS=100 \
bash "${WORKSPACE}/launchers/legacy_3d/run_tfln_wdm_12x12_taper_100step.sh"

echo "[pipeline] completed train64_to_25k_and_sample100"
