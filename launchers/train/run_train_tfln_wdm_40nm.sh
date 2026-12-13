#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE="${WORKSPACE:-${REPO_ROOT}}"
CONDA_ENV=${CONDA_ENV:-adjoint_diffusion_cpu}
DATA_DIR=${DATA_DIR:-${WORKSPACE}/datasets/400x300/sigma2/struct}
LOG_DIR=${LOG_DIR:-${WORKSPACE}/logs/train/train_logs_wdm_40nm}
DATASET_SIZE=${DATASET_SIZE:-30000}
TRAIN_STEPS=${TRAIN_STEPS:-20000}
SAVE_INTERVAL=${SAVE_INTERVAL:-1000}
GPU_ID=${GPU_ID:-}

# 16 um / 400 = 12 um / 300 = 0.04 um per native diffusion/design pixel.
IMAGE_SIZE=400
IMAGE_HEIGHT=400
IMAGE_WIDTH=300

# A compact two-downsample U-Net keeps both rectangular dimensions integral
# (400x300 -> 200x150 -> 100x75) and is practical at native 40-nm resolution.
NUM_CHANNELS=${NUM_CHANNELS:-32}
NUM_RES_BLOCKS=${NUM_RES_BLOCKS:-2}
CHANNEL_MULT=${CHANNEL_MULT:-1,2,4}
ATTENTION_RESOLUTIONS=${ATTENTION_RESOLUTIONS:-16,8}
BATCH_SIZE=${BATCH_SIZE:-1}
MICROBATCH=${MICROBATCH:-1}

mkdir -p "${DATA_DIR}" "${LOG_DIR}"

existing_images=$(find "${DATA_DIR}" -maxdepth 1 -type f -name '*.png' | wc -l)
if [ "${existing_images}" -lt "${DATASET_SIZE}" ]; then
    echo "Generating ${DATASET_SIZE} native 400x300 training structures in ${DATA_DIR} (currently ${existing_images})"
    conda run --no-capture-output -n "${CONDA_ENV}" python "${WORKSPACE}/dataset_generation.py" \
        --image_size "${IMAGE_SIZE}" \
        --image_height "${IMAGE_HEIGHT}" \
        --image_width "${IMAGE_WIDTH}" \
        --sigma 2 \
        --datasize "${DATASET_SIZE}" \
        --base_dir "${WORKSPACE}/datasets" \
        --seed 20260805
fi

GPU_FLAGS=()
if [ -n "${GPU_ID}" ]; then
    GPU_FLAGS=(--gpu_id "${GPU_ID}")
fi

echo "Training a new 400x300 diffusion model; 64x64 checkpoints are incompatible."
exec conda run --no-capture-output -n "${CONDA_ENV}" python -u "${WORKSPACE}/image_train.py" \
    --data_dir "${DATA_DIR}" \
    --log_dir "${LOG_DIR}" \
    --image_size "${IMAGE_SIZE}" \
    --image_height "${IMAGE_HEIGHT}" \
    --image_width "${IMAGE_WIDTH}" \
    --gray_imgs True \
    --class_cond False \
    --learn_sigma True \
    --diffusion_steps 1000 \
    --noise_schedule cosine \
    --dropout 0.1 \
    --num_channels "${NUM_CHANNELS}" \
    --num_res_blocks "${NUM_RES_BLOCKS}" \
    --channel_mult "${CHANNEL_MULT}" \
    --attention_resolutions "${ATTENTION_RESOLUTIONS}" \
    --use_checkpoint True \
    --lr 1e-4 \
    --batch_size "${BATCH_SIZE}" \
    --microbatch "${MICROBATCH}" \
    --log_interval 1 \
    --save_interval "${SAVE_INTERVAL}" \
    --lr_anneal_steps "${TRAIN_STEPS}" \
    --print_fom False \
    "${GPU_FLAGS[@]}"
