#!/usr/bin/env bash
# Unified 50-step TFLN polarizer sampling launcher.
# Consolidates run_polarizer_dump_50step.sh, run_polarizer_scatterpml_50step.sh,
# and run_polarizer_tepreserve_50step.sh.
#
# Usage:
#   bash launchers/polarizer/run_polarizer_50step.sh [dump|scatterpml|tepreserve]
set -euo pipefail

PRESET="${1:-${POLARIZER_PRESET:-dump}}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

export LOG_PATH="${LOG_PATH:-${REPO_ROOT}/logs}"
export CONDA_ENV="${CONDA_ENV:-adjoint_diffusion_cpu}"
export TRAIN_LOG_SUBDIR="${TRAIN_LOG_SUBDIR:-train_logs}"
export MODEL_PATH="${MODEL_PATH:-${LOG_PATH}/train/${TRAIN_LOG_SUBDIR}/ema_0.9999_000000.pt}"
export TSR_LIST="${TSR_LIST:-50}"
export IMAGE_SIZE="${IMAGE_SIZE:-64}"
export GUIDANCE_TYPE="${GUIDANCE_TYPE:-dps}"
export ENABLE_RESUME_STATE="${ENABLE_RESUME_STATE:-True}"
export PBS_MAX_RUN_TIME="${PBS_MAX_RUN_TIME:-60}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}"
export DISABLE_TORCH_DISTRIBUTED=1
export OPENAI_LOGGER_APPEND=1
export SIM_TYPE=polarizer
export PROP_DIR=te
export CLASS_COND=False

case "${PRESET}" in
    dump)
        export PBS_PLATFORM=tfln_70_polarizer_dump
        export RUN_STAMP="${RUN_STAMP:-xcut_yprop_out1p5_gap2_softmin_tau0p1_sum0p2_50step_pilot10_$(date +%Y%m%d_%H%M)}"
        export POLARIZER_USE_DUMP_PORT=True
        export POLARIZER_OBJECTIVE="${POLARIZER_OBJECTIVE:-softmin}"
        export POLARIZER_SOFTMIN_TE_CROSS_WEIGHT="${POLARIZER_SOFTMIN_TE_CROSS_WEIGHT:-0.5}"
        export POLARIZER_SOFTMIN_TM_CROSS_WEIGHT="${POLARIZER_SOFTMIN_TM_CROSS_WEIGHT:-1.0}"
        export POLARIZER_SOFTMIN_TAU="${POLARIZER_SOFTMIN_TAU:-0.1}"
        export POLARIZER_SOFTMIN_SUM_WEIGHT="${POLARIZER_SOFTMIN_SUM_WEIGHT:-0.2}"
        export SAMPLING_MAX_NEW_STEPS="${SAMPLING_MAX_NEW_STEPS:-10}"
        export POLARIZER_TE_DUMP_WEIGHT="${POLARIZER_TE_DUMP_WEIGHT:-0.2}"
        export POLARIZER_TM_DUMP_WEIGHT="${POLARIZER_TM_DUMP_WEIGHT:-0.3}"
        export POLARIZER_REJECT_WEIGHT=0.5
        export POLARIZER_REFLECT_WEIGHT=0.0
        export POLARIZER_TOTAL_STEPS=50
        export POLARIZER_REJECT_SCHEDULE="${POLARIZER_REJECT_SCHEDULE:-0:0.5,16:1.0,32:1.5}"
        export POLARIZER_REFLECT_SCHEDULE="${POLARIZER_REFLECT_SCHEDULE:-0:0.0}"
        ;;
    scatterpml)
        export PBS_PLATFORM=tfln_70_polarizer
        export RUN_STAMP="${RUN_STAMP:-xcut_yprop_tepass_out1p0_1x1_scatterpml_rej3_ref0p5_50step_$(date +%Y%m%d_%H%M)}"
        export POLARIZER_REJECT_WEIGHT="${POLARIZER_REJECT_WEIGHT:-3.0}"
        export POLARIZER_REFLECT_WEIGHT="${POLARIZER_REFLECT_WEIGHT:-0.5}"
        ;;
    tepreserve)
        export PBS_PLATFORM=tfln_70_polarizer
        export RUN_STAMP="${RUN_STAMP:-xcut_yprop_tepass_out1p0_1x1_scatterpml_rej0p5_ref0_50step_$(date +%Y%m%d_%H%M)}"
        export POLARIZER_REJECT_WEIGHT="${POLARIZER_REJECT_WEIGHT:-0.5}"
        export POLARIZER_REFLECT_WEIGHT="${POLARIZER_REFLECT_WEIGHT:-0.0}"
        export POLARIZER_TOTAL_STEPS=50
        export POLARIZER_REJECT_SCHEDULE="${POLARIZER_REJECT_SCHEDULE:-0:0.5,16:1.0,32:1.5}"
        export POLARIZER_REFLECT_SCHEDULE="${POLARIZER_REFLECT_SCHEDULE:-0:0.0}"
        ;;
    *)
        echo "Usage: $0 [dump|scatterpml|tepreserve]" >&2
        exit 2
        ;;
esac

cd "${REPO_ROOT}" && bash ./01-sample.sh
