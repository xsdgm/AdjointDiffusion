#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE="${WORKSPACE:-${REPO_ROOT}}"
CONDA_ENV=${CONDA_ENV:-adjoint_diffusion_cpu}
DATA_DIR=${DATA_DIR:-${WORKSPACE}/datasets/64/sigma2/struct}
LOG_DIR=${LOG_DIR:-${WORKSPACE}/logs/train/train_logs_wdm_64_original}
DATASET_SIZE=${DATASET_SIZE:-30000}
TRAIN_STEPS=${TRAIN_STEPS:-25000}
SAVE_INTERVAL=${SAVE_INTERVAL:-1000}
BATCH_SIZE=${BATCH_SIZE:-1}
MICROBATCH=${MICROBATCH:-1}
GPU_ID=${GPU_ID:-}
# The available legacy checkpoint has the original 64x64 architecture and can
# seed a longer, dedicated training run.  On restart, prefer the newest model
# already written to the dedicated log directory.  Set RESUME_CHECKPOINT empty
# explicitly to train from scratch.
RESUME_WAS_SET=${RESUME_CHECKPOINT+x}

mkdir -p "${DATA_DIR}" "${LOG_DIR}"

if [ -z "${RESUME_WAS_SET}" ]; then
    RESUME_CHECKPOINT=$(find "${LOG_DIR}" -maxdepth 1 -type f -name 'model[0-9][0-9][0-9][0-9][0-9][0-9].pt' -printf '%f\n' \
        | sort -r | head -n 1)
    if [ -n "${RESUME_CHECKPOINT}" ]; then
        RESUME_CHECKPOINT="${LOG_DIR}/${RESUME_CHECKPOINT}"
    else
        RESUME_CHECKPOINT="${WORKSPACE}/logs/train/train_logs/model001000.pt"
    fi
fi

existing_images=$(find "${DATA_DIR}" -maxdepth 1 -type f -name '*.png' | wc -l)
if [ "${existing_images}" -lt "${DATASET_SIZE}" ]; then
    echo "Generating ${DATASET_SIZE} original-style 64x64 sigma-2 structures in ${DATA_DIR} (currently ${existing_images})"
    conda run --no-capture-output -n "${CONDA_ENV}" python "${WORKSPACE}/dataset_generation.py" \
        --image_size 64 \
        --image_height 64 \
        --image_width 64 \
        --sigma 2 \
        --datasize "${DATASET_SIZE}" \
        --base_dir "${WORKSPACE}/datasets" \
        --seed 20260808
fi

GPU_FLAGS=()
if [ -n "${GPU_ID}" ]; then
    GPU_FLAGS=(--gpu_id "${GPU_ID}")
fi
RESUME_FLAGS=()
if [ -n "${RESUME_CHECKPOINT}" ]; then
    if [ ! -f "${RESUME_CHECKPOINT}" ]; then
        echo "ERROR: resume checkpoint not found: ${RESUME_CHECKPOINT}" >&2
        exit 1
    fi
    RESUME_FLAGS=(--resume_checkpoint "${RESUME_CHECKPOINT}")
fi

echo "Training the original-style 64x64 multi-scale-attention diffusion model."
echo "Training resume checkpoint: ${RESUME_CHECKPOINT:-<scratch>}"
exec conda run --no-capture-output -n "${CONDA_ENV}" python -u "${WORKSPACE}/image_train.py" \
    --data_dir "${DATA_DIR}" \
    --log_dir "${LOG_DIR}" \
    --image_size 64 \
    --image_height 64 \
    --image_width 64 \
    --gray_imgs True \
    --class_cond False \
    --learn_sigma True \
    --diffusion_steps 1000 \
    --noise_schedule cosine \
    --dropout 0.1 \
    --num_channels 128 \
    --num_res_blocks 2 \
    --channel_mult 1,2,3,4 \
    --attention_resolutions 16,8 \
    --use_scale_shift_norm True \
    --lr 1e-4 \
    --batch_size "${BATCH_SIZE}" \
    --microbatch "${MICROBATCH}" \
    --log_interval 1 \
    --save_interval "${SAVE_INTERVAL}" \
    --lr_anneal_steps "${TRAIN_STEPS}" \
    --print_fom False \
    "${GPU_FLAGS[@]}" \
    "${RESUME_FLAGS[@]}"
