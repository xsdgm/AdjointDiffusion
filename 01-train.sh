#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_ENV="${CONDA_ENV:-adjoint_diffusion}"
if [[ -n "${ENV_BASE:-}" ]]; then
    ENV_PREFIX="${ENV_BASE}/${CONDA_ENV}"
elif command -v conda >/dev/null 2>&1; then
    ENV_PREFIX="$(conda info --base)/envs/${CONDA_ENV}"
else
    ENV_PREFIX="${CONDA_PREFIX:-}"
fi

LD_PARTS=()
[[ -d "/usr/lib/wsl/lib" ]] && LD_PARTS+=("/usr/lib/wsl/lib")
[[ -n "${ENV_PREFIX}" && -d "${ENV_PREFIX}/lib" ]] && LD_PARTS+=("${ENV_PREFIX}/lib")
[[ -n "${LD_LIBRARY_PATH:-}" ]] && LD_PARTS+=("${LD_LIBRARY_PATH}")
export LD_LIBRARY_PATH="$(IFS=:; echo "${LD_PARTS[*]}")"

DATA_DIR="${DATA_DIR:-${REPO_ROOT}/datasets/21/sigma2/struct}"
LOG_DIR_BASE="${LOG_DIR_BASE:-${REPO_ROOT}/logs}"
LOG_SUBDIR="${LOG_SUBDIR:-train_logs_21}"
LOG_DIR="${LOG_DIR_BASE}/${LOG_SUBDIR}"
GPU_ID="${GPU_ID:-0}"
IMAGE_SIZE="${IMAGE_SIZE:-21}"
LR_ANNEAL_STEPS="${LR_ANNEAL_STEPS:-20000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-1000}"

mkdir -p "${LOG_DIR}"

MODEL_FLAGS="--dropout 0.1 --class_cond False --gray_imgs True"
DIFF_FLAGS="--learn_sigma True --diffusion_steps 1000 --noise_schedule cosine"
DIR_FLAGS="--data_dir ${DATA_DIR} --log_dir ${LOG_DIR}"
SIZE_FLAGS="--image_size ${IMAGE_SIZE}"
TRAIN_FLAGS="--lr 1e-4 --batch_size 128 --microbatch 64 --gpu_id ${GPU_ID} --log_interval 1 --save_interval ${SAVE_INTERVAL} --lr_anneal_steps ${LR_ANNEAL_STEPS} --print_fom True"

PYTHON_BIN="${PYTHON_BIN:-$(if [[ -n "${ENV_PREFIX}" && -x "${ENV_PREFIX}/bin/python" ]]; then echo "${ENV_PREFIX}/bin/python"; else command -v python3 || command -v python; fi)}"

cd "${REPO_ROOT}"
if command -v mpirun >/dev/null 2>&1; then
    mpirun -x LD_LIBRARY_PATH -n 1 "${PYTHON_BIN}" -u image_train.py $MODEL_FLAGS $DIFF_FLAGS $DIR_FLAGS $SIZE_FLAGS $TRAIN_FLAGS
else
    "${PYTHON_BIN}" -u image_train.py $MODEL_FLAGS $DIFF_FLAGS $DIR_FLAGS $SIZE_FLAGS $TRAIN_FLAGS
fi
