#!/usr/bin/env bash
# Auto-restart wrapper for 70° TFLN 50-step diffusion sampling.
# - Restores previous 70° sidewall config (tfln_70 platform)
# - 150nm slab, 150nm half-etch, input/output waveguide widths unchanged
# - 50-step diffusion (tsr=50)
# - Checkpoint/resume: resume_state.pt is written after every step
# - Auto-restart: if the process crashes or is killed, it restarts and
#   resumes from the last checkpoint until final.npy is produced.
set -o pipefail

# --- Fixed run stamp so all restarts share the same log directory ---
RUN_STAMP="${RUN_STAMP:-70deg_50step_$(date +%Y%m%d_%H%M%S)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# --- Environment for the X-cut 600nm TFLN PBS run ---
export LOG_PATH="${LOG_PATH:-${SCRIPT_DIR}/logs}"
export CONDA_ENV="${CONDA_ENV:-adjdiff}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export GPU_ID="${GPU_ID:-0}"
export MPI_PROCS="${MPI_PROCS:-4}"
export TRAIN_LOG_SUBDIR="${TRAIN_LOG_SUBDIR:-official_adjointdiffusion_64}"
export MODEL_PATH="${MODEL_PATH:-${LOG_PATH}/train/${TRAIN_LOG_SUBDIR}/ema_0.9999_025000.pt}"
export PBS_PLATFORM="${PBS_PLATFORM:-tfln_xcut_600_pbs}"
export TSR_LIST="${TSR_LIST:-100}"
export IMAGE_SIZE="${IMAGE_SIZE:-64}"
export MODEL_NUM_CHANNELS="${MODEL_NUM_CHANNELS:-128}"
export MODEL_NUM_RES_BLOCKS="${MODEL_NUM_RES_BLOCKS:-2}"
export MODEL_CHANNEL_MULT="${MODEL_CHANNEL_MULT:-1,2,3,4}"
export MODEL_ATTENTION_RESOLUTIONS="${MODEL_ATTENTION_RESOLUTIONS:-16,8}"
export RESOLUTION="${RESOLUTION:-20}"
export GUIDANCE_TYPE="${GUIDANCE_TYPE:-dps}"
export ENABLE_RESUME_STATE="${ENABLE_RESUME_STATE:-True}"
export PBS_MAX_RUN_TIME="${PBS_MAX_RUN_TIME:-80}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}"
export DISABLE_TORCH_DISTRIBUTED="${DISABLE_TORCH_DISTRIBUTED:-1}"
export OPENAI_LOGGER_APPEND="${OPENAI_LOGGER_APPEND:-1}"
export SIM_TYPE="${SIM_TYPE:-pbs}"
export CLASS_COND="${CLASS_COND:-True}"
export RUN_STAMP="${RUN_STAMP}"

SAMPLE_LOG_DIR="${LOG_PATH}/sim-guided/pbs_${PBS_PLATFORM}_img=${IMAGE_SIZE}_tsr=${TSR_LIST}_class=0_eta=1_${RUN_STAMP}"
FINAL_NPY="${SAMPLE_LOG_DIR}/final.npy"
RESUME_STATE="${SAMPLE_LOG_DIR}/resume_state.pt"
WRAPPER_LOG="${SAMPLE_LOG_DIR}/wrapper.out"

mkdir -p "${SAMPLE_LOG_DIR}"

echo "============================================================" | tee -a "${WRAPPER_LOG}"
echo "  70° TFLN 50-step diffusion (auto-restart wrapper)"        | tee -a "${WRAPPER_LOG}"
echo "============================================================" | tee -a "${WRAPPER_LOG}"
echo "Log directory : ${SAMPLE_LOG_DIR}"                          | tee -a "${WRAPPER_LOG}"
echo "Resume state  : ${RESUME_STATE}"                            | tee -a "${WRAPPER_LOG}"
echo "Final output  : ${FINAL_NPY}"                               | tee -a "${WRAPPER_LOG}"
echo "Model         : ${MODEL_PATH}"                              | tee -a "${WRAPPER_LOG}"
echo "Platform      : ${PBS_PLATFORM} (sidewall=70°, slab=150nm, etch=150nm)" | tee -a "${WRAPPER_LOG}"
echo "Conda env     : ${CONDA_ENV}"                               | tee -a "${WRAPPER_LOG}"
echo "Started at    : $(date)"                                    | tee -a "${WRAPPER_LOG}"
echo "============================================================" | tee -a "${WRAPPER_LOG}"

# --- Auto-restart loop ---
attempt=0
max_attempts=200   # safety cap; each attempt runs 1+ diffusion steps
while [ "${attempt}" -lt "${max_attempts}" ]; do
    attempt=$((attempt + 1))
    echo "" | tee -a "${WRAPPER_LOG}"
    echo "[wrapper] attempt ${attempt}/${max_attempts} starting at $(date)" | tee -a "${WRAPPER_LOG}"

    if [ -f "${RESUME_STATE}" ]; then
        echo "[wrapper] checkpoint found at ${RESUME_STATE}; run will resume from it" | tee -a "${WRAPPER_LOG}"
    fi

    # Run the sampling script; 01-sample.sh reads the env vars exported above.
    bash "${SCRIPT_DIR}/01-sample.sh" 2>&1 | tee -a "${WRAPPER_LOG}"
    run_status=${PIPESTATUS[0]}

    echo "[wrapper] attempt ${attempt} exited with status ${run_status} at $(date)" | tee -a "${WRAPPER_LOG}"

    # Success criterion: final.npy exists => all 50 steps completed.
    if [ -f "${FINAL_NPY}" ]; then
        echo "[wrapper] final.npy detected at ${FINAL_NPY}" | tee -a "${WRAPPER_LOG}"
        echo "[wrapper] diffusion completed successfully after ${attempt} attempt(s)" | tee -a "${WRAPPER_LOG}"
        break
    fi

    # Not finished yet -> restart. The next run will load resume_state.pt
    # and continue from the last completed step.
    echo "[wrapper] final.npy not found; restarting in 10s to resume from checkpoint..." | tee -a "${WRAPPER_LOG}"
    sleep 10
done

if [ ! -f "${FINAL_NPY}" ]; then
    echo "[wrapper] ERROR: reached max_attempts (${max_attempts}) without producing final.npy" | tee -a "${WRAPPER_LOG}"
    exit 1
fi

echo "[wrapper] done at $(date)" | tee -a "${WRAPPER_LOG}"
