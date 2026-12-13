#!/usr/bin/env bash
# Unified rectangular (128x192 or 128x256) diffusion model training launcher.
# Consolidates run_train_diffusion_128x192_cpu.sh and run_train_diffusion_rect_gpu.sh.
#
# Usage:
#   bash launchers/train/run_train_diffusion_rect.sh [192|256] [gpu|0|1|cpu]
set -euo pipefail

WIDTH="${1:-192}"
DEVICE="${2:-gpu}"
if [[ "${WIDTH}" != "192" && "${WIDTH}" != "256" ]]; then
    echo "Usage: $0 [192|256] [gpu|0|1|cpu]" >&2
    exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE="${WORKSPACE:-${REPO_ROOT}}"
CONDA_ENV="${CONDA_ENV:-adjdiff}"
HEIGHT=128
DATASET_SIZE="${DATASET_SIZE:-30000}"
DATA_DIR="${DATA_DIR:-${WORKSPACE}/datasets/${HEIGHT}x${WIDTH}/sigma2/struct}"
SAVE_INTERVAL="${SAVE_INTERVAL:-1000}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MICROBATCH="${MICROBATCH:-1}"
NUM_CHANNELS="${NUM_CHANNELS:-64}"

run_py() {
    if [[ -n "${PYTHON:-}" ]]; then
        "${PYTHON}" "$@"
    elif command -v conda >/dev/null 2>&1 && [[ -n "${CONDA_ENV}" ]]; then
        conda run --no-capture-output -n "${CONDA_ENV}" python "$@"
    else
        python3 "$@"
    fi
}

RESET_OPT_FLAGS=()
EXTRA_FLAGS=()
if [[ "${DEVICE}" == "cpu" ]]; then
    TRAIN_STEPS="${TRAIN_STEPS:-25000}"
    LOG_DIR="${LOG_DIR:-${WORKSPACE}/logs/train/train_logs_${HEIGHT}x${WIDTH}_cpu}"
    FALLBACK_CHECKPOINT=""
    export CUDA_VISIBLE_DEVICES=""
    OMP_THREADS="${OMP_THREADS:-16}"
    export OMP_NUM_THREADS="${OMP_THREADS}" OPENBLAS_NUM_THREADS="${OMP_THREADS}" MKL_NUM_THREADS="${OMP_THREADS}"
    EXTRA_FLAGS=(--gpu_id '' --log_interval 1)
else
    PHYSICAL_GPU_ID="0"
    if [[ "${DEVICE}" =~ ^[0-9]+$ ]]; then
        PHYSICAL_GPU_ID="${DEVICE}"
    fi
    export CUDA_VISIBLE_DEVICES="${PHYSICAL_GPU_ID}"
    export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
    if [[ "${WIDTH}" == "192" ]]; then
        TRAIN_STEPS="${TRAIN_STEPS:-50000}"
        LOG_DIR="${LOG_DIR:-${WORKSPACE}/logs/train/train_logs_128x192_gpu0_continue50k}"
        FALLBACK_CHECKPOINT="${WORKSPACE}/logs/train/train_logs_128x192_cpu/model025000.pt"
    else
        TRAIN_STEPS="${TRAIN_STEPS:-25000}"
        LOG_DIR="${LOG_DIR:-${WORKSPACE}/logs/train/train_logs_128x256_gpu1_25k}"
        FALLBACK_CHECKPOINT=""
    fi
    EXTRA_FLAGS=(--gpu_id 0 --use_checkpoint True --use_fp16 True --log_interval 10)
fi

mkdir -p "${DATA_DIR}" "${LOG_DIR}"
existing_images="$(find "${DATA_DIR}" -maxdepth 1 -type f -name '*.png' | wc -l)"
if [[ "${existing_images}" -lt "${DATASET_SIZE}" ]]; then
    echo "Generating ${DATASET_SIZE} Gaussian-smoothed binary ${HEIGHT}x${WIDTH} structures (currently ${existing_images})."
    run_py "${WORKSPACE}/dataset_generation.py" \
        --image_size 128 --image_height "${HEIGHT}" --image_width "${WIDTH}" \
        --sigma 2 --datasize "${DATASET_SIZE}" --base_dir "${WORKSPACE}/datasets" \
        --seed "$((20260908 + WIDTH))"
fi

resume_checkpoint="$(find "${LOG_DIR}" -maxdepth 1 -type f -size +10000000c \
    -name 'model[0-9][0-9][0-9][0-9][0-9][0-9].pt' -printf '%p\n' 2>/dev/null \
    | sort -r | sed -n '1p' || true)"
if [[ -z "${resume_checkpoint}" && -n "${FALLBACK_CHECKPOINT}" && -f "${FALLBACK_CHECKPOINT}" ]]; then
    resume_checkpoint="${FALLBACK_CHECKPOINT}"
    RESET_OPT_FLAGS=(--reset_optimizer True)
fi
resume_flags=()
if [[ -n "${resume_checkpoint}" ]]; then
    resume_flags=(--resume_checkpoint "${resume_checkpoint}")
fi

echo "Training HxW=${HEIGHT}x${WIDTH} on device=${DEVICE}; checkpoint=${resume_checkpoint:-<scratch>}"
echo "Log directory=${LOG_DIR}; terminal step=${TRAIN_STEPS}"

run_py -u "${WORKSPACE}/image_train.py" \
    --data_dir "${DATA_DIR}" --log_dir "${LOG_DIR}" \
    --image_size 128 --image_height "${HEIGHT}" --image_width "${WIDTH}" \
    --gray_imgs True --class_cond False --learn_sigma True \
    --diffusion_steps 1000 --noise_schedule cosine --dropout 0.1 \
    --num_channels "${NUM_CHANNELS}" --num_res_blocks 2 \
    --channel_mult 1,2,3,4 --attention_resolutions 32,16 \
    --use_scale_shift_norm True \
    --lr 1e-4 --batch_size "${BATCH_SIZE}" --microbatch "${MICROBATCH}" \
    --save_interval "${SAVE_INTERVAL}" --lr_anneal_steps "${TRAIN_STEPS}" \
    --print_fom False \
    "${EXTRA_FLAGS[@]}" \
    "${RESET_OPT_FLAGS[@]}" \
    "${resume_flags[@]}"
