#!/usr/bin/env bash
set -euo pipefail

WORKSPACE=${WORKSPACE:-/home/kylin/AdjointDiffusion}
CONDA_ENV=${CONDA_ENV:-adjoint_diffusion_cpu}
DATA_DIR=${DATA_DIR:-${WORKSPACE}/datasets/128x192/sigma2/struct}
LOG_DIR=${LOG_DIR:-${WORKSPACE}/logs/train/train_logs_128x192_cpu}
DATASET_SIZE=${DATASET_SIZE:-30000}
TRAIN_STEPS=${TRAIN_STEPS:-25000}
SAVE_INTERVAL=${SAVE_INTERVAL:-1000}
BATCH_SIZE=${BATCH_SIZE:-1}
MICROBATCH=${MICROBATCH:-1}
NUM_CHANNELS=${NUM_CHANNELS:-64}
OMP_THREADS=${OMP_THREADS:-16}

# Native rectangular diffusion canvas. Both dimensions remain integral after
# the three 2x downsampling stages in channel_mult=1,2,3,4.
IMAGE_SIZE=128
IMAGE_HEIGHT=128
IMAGE_WIDTH=192

mkdir -p "${DATA_DIR}" "${LOG_DIR}"

existing_images=$(find "${DATA_DIR}" -maxdepth 1 -type f -name '*.png' | wc -l)
if [ "${existing_images}" -lt "${DATASET_SIZE}" ]; then
    echo "Generating ${DATASET_SIZE} Gaussian-smoothed binary 128x192 structures (currently ${existing_images})."
    conda run --no-capture-output -n "${CONDA_ENV}" python "${WORKSPACE}/dataset_generation.py" \
        --image_size "${IMAGE_SIZE}" \
        --image_height "${IMAGE_HEIGHT}" \
        --image_width "${IMAGE_WIDTH}" \
        --sigma 2 \
        --datasize "${DATASET_SIZE}" \
        --base_dir "${WORKSPACE}/datasets" \
        --seed 20260902
fi

# Resume only from a checkpoint produced by this exact rectangular model.
resume_checkpoint=$(find "${LOG_DIR}" -maxdepth 1 -type f -name 'model[0-9][0-9][0-9][0-9][0-9][0-9].pt' -printf '%f\n' \
    | sort -r | head -n 1)
resume_flags=()
if [ -n "${resume_checkpoint}" ]; then
    resume_checkpoint="${LOG_DIR}/${resume_checkpoint}"
    resume_flags=(--resume_checkpoint "${resume_checkpoint}")
fi

echo "Training unconditional grayscale diffusion model at HxW=${IMAGE_HEIGHT}x${IMAGE_WIDTH} on CPU."
echo "Checkpoint: ${resume_checkpoint:-<scratch>}"
echo "Log directory: ${LOG_DIR}"

export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS="${OMP_THREADS}"
export OPENBLAS_NUM_THREADS="${OMP_THREADS}"
export MKL_NUM_THREADS="${OMP_THREADS}"

exec conda run --no-capture-output -n "${CONDA_ENV}" python -u "${WORKSPACE}/image_train.py" \
    --data_dir "${DATA_DIR}" \
    --log_dir "${LOG_DIR}" \
    --gpu_id '' \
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
    --num_res_blocks 2 \
    --channel_mult 1,2,3,4 \
    --attention_resolutions 32,16 \
    --use_scale_shift_norm True \
    --lr 1e-4 \
    --batch_size "${BATCH_SIZE}" \
    --microbatch "${MICROBATCH}" \
    --log_interval 1 \
    --save_interval "${SAVE_INTERVAL}" \
    --lr_anneal_steps "${TRAIN_STEPS}" \
    --print_fom False \
    "${resume_flags[@]}"
