#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "usage: $0 WIDTH PHYSICAL_GPU_ID (WIDTH must be 192 or 256)" >&2
    exit 2
fi

WIDTH=$1
PHYSICAL_GPU_ID=$2
if [ "${WIDTH}" != 192 ] && [ "${WIDTH}" != 256 ]; then
    echo "WIDTH must be 192 or 256" >&2
    exit 2
fi
if [ "${PHYSICAL_GPU_ID}" != 0 ] && [ "${PHYSICAL_GPU_ID}" != 1 ]; then
    echo "PHYSICAL_GPU_ID must be 0 or 1" >&2
    exit 2
fi

WORKSPACE=${WORKSPACE:-/home/moems305/AdjointDiffusion}
PYTHON=${PYTHON:-/home/moems305/miniconda3/envs/meep/bin/python}
HEIGHT=128
DATASET_SIZE=${DATASET_SIZE:-30000}
DATA_DIR=${DATA_DIR:-${WORKSPACE}/datasets/${HEIGHT}x${WIDTH}/sigma2/struct}
SAVE_INTERVAL=${SAVE_INTERVAL:-1000}
BATCH_SIZE=${BATCH_SIZE:-1}
MICROBATCH=${MICROBATCH:-1}
NUM_CHANNELS=${NUM_CHANNELS:-64}

if [ "${WIDTH}" = 192 ]; then
    TRAIN_STEPS=${TRAIN_STEPS:-50000}
    LOG_DIR=${LOG_DIR:-${WORKSPACE}/logs/train/train_logs_128x192_gpu0_continue50k}
    FALLBACK_CHECKPOINT=${WORKSPACE}/logs/train/train_logs_128x192_cpu/model025000.pt
else
    TRAIN_STEPS=${TRAIN_STEPS:-25000}
    LOG_DIR=${LOG_DIR:-${WORKSPACE}/logs/train/train_logs_128x256_gpu1_25k}
    FALLBACK_CHECKPOINT=
fi
RESET_OPT_FLAGS=()

mkdir -p "${DATA_DIR}" "${LOG_DIR}"
existing_images=$(find "${DATA_DIR}" -maxdepth 1 -type f -name '*.png' | wc -l)
if [ "${existing_images}" -lt 1000 ]; then
    echo "Generating ${DATASET_SIZE} Gaussian-smoothed binary ${HEIGHT}x${WIDTH} images."
    "${PYTHON}" "${WORKSPACE}/dataset_generation.py" \
        --image_size 128 --image_height "${HEIGHT}" --image_width "${WIDTH}" \
        --sigma 2 --datasize "${DATASET_SIZE}" --base_dir "${WORKSPACE}/datasets" \
        --seed "$((20260908 + WIDTH))"
fi

sample_file=$(find "${DATA_DIR}" -maxdepth 1 -type f -name '*.png' -print -quit)
"${PYTHON}" -c "from PIL import Image; p=r'''${sample_file}'''; im=Image.open(p); assert im.size==(${WIDTH},${HEIGHT}), (p,im.size); print('verified dataset image',p,im.size)"

resume_checkpoint=$(find "${LOG_DIR}" -maxdepth 1 -type f -size +10000000c \
    -name 'model[0-9][0-9][0-9][0-9][0-9][0-9].pt' -printf '%p\n' \
    | sort -r | sed -n '1p')
if [ -z "${resume_checkpoint}" ] && [ -n "${FALLBACK_CHECKPOINT}" ] && [ -f "${FALLBACK_CHECKPOINT}" ]; then
    resume_checkpoint=${FALLBACK_CHECKPOINT}
    RESET_OPT_FLAGS=(--reset_optimizer True)
fi
resume_flags=()
if [ -n "${resume_checkpoint}" ]; then
    resume_flags=(--resume_checkpoint "${resume_checkpoint}")
fi

echo "Training HxW=${HEIGHT}x${WIDTH}; horizontal propagation convention, ports on left/right short edges."
echo "Physical GPU=${PHYSICAL_GPU_ID}; visible CUDA device=cuda:0; checkpoint=${resume_checkpoint:-<scratch>}"
echo "Log directory=${LOG_DIR}; terminal step=${TRAIN_STEPS}"

export CUDA_VISIBLE_DEVICES="${PHYSICAL_GPU_ID}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

exec "${PYTHON}" -u "${WORKSPACE}/image_train.py" \
    --data_dir "${DATA_DIR}" --log_dir "${LOG_DIR}" --gpu_id 0 \
    --image_size 128 --image_height "${HEIGHT}" --image_width "${WIDTH}" \
    --gray_imgs True --class_cond False --learn_sigma True \
    --diffusion_steps 1000 --noise_schedule cosine --dropout 0.1 \
    --num_channels "${NUM_CHANNELS}" --num_res_blocks 2 \
    --channel_mult 1,2,3,4 --attention_resolutions 32,16 \
    --use_scale_shift_norm True --use_checkpoint True --use_fp16 True \
    --lr 1e-4 --batch_size "${BATCH_SIZE}" --microbatch "${MICROBATCH}" \
    --log_interval 10 --save_interval "${SAVE_INTERVAL}" \
    --lr_anneal_steps "${TRAIN_STEPS}" --print_fom False \
    "${RESET_OPT_FLAGS[@]}" \
    "${resume_flags[@]}"
