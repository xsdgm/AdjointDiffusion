#!/usr/bin/env bash
set -o pipefail

gpu_id="${GPU_ID:-}"
SIM_TYPE=${SIM_TYPE:-pbs}
if [ -n "${PROP_DIR:-}" ]; then
    prop="${PROP_DIR}"
elif [ "${SIM_TYPE}" = "splitter" ]; then
    prop="split"
else
    prop="pbs"
fi
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_ENV=${CONDA_ENV:-adjoint_diffusion}
LOG_PATH=${LOG_PATH:-${REPO_ROOT}/logs}
TRAIN_LOG_SUBDIR=${TRAIN_LOG_SUBDIR:-train_logs}
MODEL_PATH=${MODEL_PATH:-${LOG_PATH}/train/${TRAIN_LOG_SUBDIR}/ema_0.9999_000000.pt}
RUN_STAMP=${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}
if command -v conda >/dev/null 2>&1; then
    ENV_PREFIX="$(conda info --base)/envs/${CONDA_ENV}"
else
    ENV_PREFIX="${CONDA_PREFIX:-}"
fi
LD_PARTS=()
[ -d "/usr/lib/wsl/lib" ] && LD_PARTS+=("/usr/lib/wsl/lib")
[ -n "${ENV_PREFIX}" ] && [ -d "${ENV_PREFIX}/lib" ] && LD_PARTS+=("${ENV_PREFIX}/lib")
[ -n "${LD_LIBRARY_PATH:-}" ] && LD_PARTS+=("${LD_LIBRARY_PATH}")
LD_LIBRARY_PATH="$(IFS=:; echo "${LD_PARTS[*]}")"
MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/matplotlib-codex}
DISABLE_TORCH_DISTRIBUTED=${DISABLE_TORCH_DISTRIBUTED:-}
MPI_PROCS=${MPI_PROCS:-1}
SAMPLE_SEED=${SAMPLE_SEED:-20260806}
OPENAI_LOGGER_APPEND=${OPENAI_LOGGER_APPEND:-1}
ENABLE_RESUME_STATE=${ENABLE_RESUME_STATE:-True}
RESUME_STATE_PATH=${RESUME_STATE_PATH:-}
PBS_PLATFORM=${PBS_PLATFORM:-tfln2d}
PBS_ALT_PLATFORM=${PBS_ALT_PLATFORM:-}
PBS_ALT_REPEAT=${PBS_ALT_REPEAT:-3}
SPLITTER_POL=${SPLITTER_POL:-TE}
IMAGE_SIZE=${IMAGE_SIZE:-64}
IMAGE_HEIGHT=${IMAGE_HEIGHT:-${IMAGE_SIZE}}
IMAGE_WIDTH=${IMAGE_WIDTH:-${IMAGE_SIZE}}
CLASS_COND=${CLASS_COND:-False}
MANUAL_CLASS_LIST=${MANUAL_CLASS_LIST:-0}
GUIDANCE_TYPE=${GUIDANCE_TYPE:-dps}
TSR_LIST=${TSR_LIST:-100}
ETA_LIST=${ETA_LIST:-1}
INIT_SAMPLE_INDEX=${INIT_SAMPLE_INDEX:-0}
INIT_TIMESTEP=${INIT_TIMESTEP:-}
INIT_SOURCE_TAG=${INIT_SOURCE_TAG:-}
if ! [[ "${MPI_PROCS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: MPI_PROCS must be a positive integer, got '${MPI_PROCS}'." >&2
    exit 1
fi
MPI_LAUNCH=""
if [ "${MPI_PROCS}" -gt 1 ]; then
    MPI_LAUNCH="mpiexec -n ${MPI_PROCS}"
fi
if [ "${PBS_PLATFORM}" = "sin" ]; then
    INIT_FROM_SIN2D_BEST=${INIT_FROM_SIN2D_BEST:-True}
    INIT_FROM_TFLN2D_BEST=${INIT_FROM_TFLN2D_BEST:-False}
    PBS_MAX_RUN_TIME=${PBS_MAX_RUN_TIME:-20}
elif [ "${PBS_PLATFORM}" = "tfln" ]; then
    INIT_FROM_SIN2D_BEST=${INIT_FROM_SIN2D_BEST:-False}
    INIT_FROM_TFLN2D_BEST=${INIT_FROM_TFLN2D_BEST:-True}
    PBS_MAX_RUN_TIME=${PBS_MAX_RUN_TIME:-}
else
    INIT_FROM_SIN2D_BEST=${INIT_FROM_SIN2D_BEST:-False}
    INIT_FROM_TFLN2D_BEST=${INIT_FROM_TFLN2D_BEST:-False}
    PBS_MAX_RUN_TIME=${PBS_MAX_RUN_TIME:-}
fi

INIT_NPZ_PATH=${INIT_NPZ_PATH:-}
if [ -z "${INIT_NPZ_PATH}" ] && [ "${INIT_FROM_SIN2D_BEST}" = "True" ]; then
    INIT_NPZ_PATH=$(find "${LOG_PATH}/sim-guided" \
        -path "*/pbs_sin2d_*" \
        -name "best_structure_bin.npz" \
        -type f \
        -printf "%T@ %p\n" 2>/dev/null \
        | sort -nr \
        | awk 'NR == 1 {sub(/^[^ ]+ /, ""); print}')

    if [ -z "${INIT_NPZ_PATH}" ]; then
        echo "ERROR: INIT_FROM_SIN2D_BEST=True, but no pbs_sin2d best_structure_bin.npz was found under ${LOG_PATH}/sim-guided." >&2
        echo "Run a 2D SiN sampling first, or set INIT_NPZ_PATH=/path/to/best_structure_bin.npz explicitly." >&2
        exit 1
    fi
fi
if [ -z "${INIT_NPZ_PATH}" ] && [ "${INIT_FROM_TFLN2D_BEST}" = "True" ]; then
    INIT_NPZ_PATH=$(find "${LOG_PATH}/sim-guided" \
        -path "*/pbs_tfln2d_*" \
        -name "best_structure_bin.npz" \
        -type f \
        -printf "%T@ %p\n" 2>/dev/null \
        | sort -nr \
        | awk 'NR == 1 {sub(/^[^ ]+ /, ""); print}')

    if [ -z "${INIT_NPZ_PATH}" ]; then
        echo "ERROR: INIT_FROM_TFLN2D_BEST=True, but no pbs_tfln2d best_structure_bin.npz was found under ${LOG_PATH}/sim-guided." >&2
        echo "Run a 2D TFLN sampling first, or set INIT_NPZ_PATH=/path/to/best_structure_bin.npz explicitly." >&2
        exit 1
    fi
fi

INIT_TAG=""
INIT_FLAGS=""
if [ -n "${INIT_NPZ_PATH}" ]; then
    if [ -z "${INIT_SOURCE_TAG}" ]; then
        if [ "${INIT_FROM_SIN2D_BEST}" = "True" ]; then
            INIT_SOURCE_TAG="sin2d"
        elif [ "${INIT_FROM_TFLN2D_BEST}" = "True" ]; then
            INIT_SOURCE_TAG="tfln2d"
        else
            INIT_SOURCE_TAG="init"
        fi
    fi
    INIT_TAG="_refine_from_${INIT_SOURCE_TAG}"
    INIT_FLAGS="--init_npz_path ${INIT_NPZ_PATH} --init_sample_index ${INIT_SAMPLE_INDEX}"
    if [ -n "${INIT_TIMESTEP}" ]; then
        INIT_FLAGS="${INIT_FLAGS} --init_timestep ${INIT_TIMESTEP}"
    fi
fi

for manual_class_id in ${MANUAL_CLASS_LIST}
do
    for tsr in ${TSR_LIST}
    do
        read -r -a eta_list <<< "${ETA_LIST}"
        for eta in "${eta_list[@]}"
        do
            ALT_TAG=""
            if [ -n "${PBS_ALT_PLATFORM}" ]; then
                ALT_TAG="_alt_${PBS_ALT_PLATFORM}"
            fi
            if [ "${IMAGE_HEIGHT}" = "${IMAGE_SIZE}" ] && [ "${IMAGE_WIDTH}" = "${IMAGE_SIZE}" ]; then
                IMAGE_TAG="${IMAGE_SIZE}"
            else
                IMAGE_TAG="${IMAGE_HEIGHT}x${IMAGE_WIDTH}"
            fi
            SAMPLE_LOG_DIR="${LOG_PATH}/sim-guided/${SIM_TYPE}_${PBS_PLATFORM}${ALT_TAG}${INIT_TAG}_img=${IMAGE_TAG}_tsr=${tsr}_class=${manual_class_id}_eta=${eta}_${RUN_STAMP}"
            mkdir -p "${SAMPLE_LOG_DIR}"
            MODEL_FLAGS="--dropout 0.1 --class_cond ${CLASS_COND} --gray_imgs True"
            if [ -n "${MODEL_NUM_CHANNELS:-}" ]; then
                MODEL_FLAGS="${MODEL_FLAGS} --num_channels ${MODEL_NUM_CHANNELS}"
            fi
            if [ -n "${MODEL_NUM_RES_BLOCKS:-}" ]; then
                MODEL_FLAGS="${MODEL_FLAGS} --num_res_blocks ${MODEL_NUM_RES_BLOCKS}"
            fi
            if [ -n "${MODEL_CHANNEL_MULT:-}" ]; then
                MODEL_FLAGS="${MODEL_FLAGS} --channel_mult ${MODEL_CHANNEL_MULT}"
            fi
            if [ -n "${MODEL_ATTENTION_RESOLUTIONS:-}" ]; then
                MODEL_FLAGS="${MODEL_FLAGS} --attention_resolutions ${MODEL_ATTENTION_RESOLUTIONS}"
            fi
            DIFF_FLAGS="--learn_sigma True --diffusion_steps 1000 --noise_schedule cosine"
            DIR_FLAGS="--model_path ${MODEL_PATH} \
                        --log_dir ${SAMPLE_LOG_DIR}"
            SIZE_FLAGS="--image_size ${IMAGE_SIZE} --image_height ${IMAGE_HEIGHT} --image_width ${IMAGE_WIDTH}"
            SAMPLE_FLAGS="--batch_size 1 --num_samples 1 --timestep_respacing ${tsr} --tsr ${tsr} --save_img False --sample_seed ${SAMPLE_SEED}"
            if [ -n "${gpu_id}" ]; then
                SAMPLE_FLAGS="${SAMPLE_FLAGS} --gpu_id ${gpu_id}"
            fi
            if [ "${CLASS_COND}" = "True" ]; then
                SAMPLE_FLAGS="${SAMPLE_FLAGS} --num_classes 3 --manual_class_id ${manual_class_id}"
            fi
            SIM_FLAGS="--sim_guided True --sim_type ${SIM_TYPE} --pbs_platform ${PBS_PLATFORM} --use_normed_grad True --use_adjgrad_norm False --eta ${eta} --prop_dir ${prop} --save_inter True --interval 1 --guidance_type ${GUIDANCE_TYPE}"
            if [ "${SIM_TYPE}" = "splitter" ]; then
                SIM_FLAGS="${SIM_FLAGS} --splitter_pol ${SPLITTER_POL}"
            fi
            if [ -n "${PBS_ALT_PLATFORM}" ]; then
                SIM_FLAGS="${SIM_FLAGS} --pbs_alt_platform ${PBS_ALT_PLATFORM} --pbs_alt_repeat ${PBS_ALT_REPEAT}"
            fi
            RESUME_FLAGS=""
            if [ "${ENABLE_RESUME_STATE}" = "True" ]; then
                SAMPLE_RESUME_STATE_PATH="${RESUME_STATE_PATH:-${SAMPLE_LOG_DIR}/resume_state.pt}"
                RESUME_FLAGS="--resume_state_path ${SAMPLE_RESUME_STATE_PATH}"
            fi
            echo -e "\n\n\n\n############################ Sampling with eta = ${eta} ##############################\n"
            echo "Saving outputs to: ${SAMPLE_LOG_DIR}"
            echo "Using sim_type=${SIM_TYPE} prop_dir=${prop}"
            if [ "${SIM_TYPE}" = "splitter" ]; then
                echo "Using splitter_pol=${SPLITTER_POL}"
            fi
            echo "Using guidance_type=${GUIDANCE_TYPE}"
            echo "Using Meep MPI processes=${MPI_PROCS}, sample_seed=${SAMPLE_SEED}"
            if [ -n "${RESUME_FLAGS}" ]; then
                echo "Using resume state: ${SAMPLE_RESUME_STATE_PATH}"
            fi
            if [ -n "${PBS_ALT_PLATFORM}" ]; then
                echo "Alternating PBS platforms: ${PBS_ALT_PLATFORM} x ${PBS_ALT_REPEAT}, ${PBS_PLATFORM}"
            fi
            if [ -n "${PBS_MAX_RUN_TIME}" ]; then
                echo "Using PBS_MAX_RUN_TIME=${PBS_MAX_RUN_TIME}"
            fi
            if [ -n "${INIT_NPZ_PATH}" ]; then
                echo "Initializing from: ${INIT_NPZ_PATH} (sample_index=${INIT_SAMPLE_INDEX})"
            fi
            if [ -n "${INIT_TIMESTEP}" ]; then
                echo "Initializing noise at timestep=${INIT_TIMESTEP}"
            fi
            LAUNCHER_OUT="${SAMPLE_LOG_DIR}/launcher.out"
            if [ "${OPENAI_LOGGER_APPEND}" != "1" ]; then
                : > "${LAUNCHER_OUT}"
            fi
            if command -v conda >/dev/null 2>&1 && [ -n "${CONDA_ENV}" ]; then
                conda run --no-capture-output -n "${CONDA_ENV}" env PYTHONUNBUFFERED=1 PYTHONHASHSEED="${SAMPLE_SEED}" OPENAI_LOGGER_APPEND="${OPENAI_LOGGER_APPEND}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH}" MPLCONFIGDIR="${MPLCONFIGDIR}" DISABLE_TORCH_DISTRIBUTED="${DISABLE_TORCH_DISTRIBUTED}" PBS_MAX_RUN_TIME="${PBS_MAX_RUN_TIME}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" ${MPI_LAUNCH} stdbuf -oL -eL python -u image_sample.py $MODEL_FLAGS $DIFF_FLAGS $DIR_FLAGS $SIZE_FLAGS $SAMPLE_FLAGS $SIM_FLAGS $INIT_FLAGS $RESUME_FLAGS 2>&1 | tee -a "${LAUNCHER_OUT}"
            else
                env PYTHONUNBUFFERED=1 PYTHONHASHSEED="${SAMPLE_SEED}" OPENAI_LOGGER_APPEND="${OPENAI_LOGGER_APPEND}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH}" MPLCONFIGDIR="${MPLCONFIGDIR}" DISABLE_TORCH_DISTRIBUTED="${DISABLE_TORCH_DISTRIBUTED}" PBS_MAX_RUN_TIME="${PBS_MAX_RUN_TIME}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" ${MPI_LAUNCH} stdbuf -oL -eL python -u image_sample.py $MODEL_FLAGS $DIFF_FLAGS $DIR_FLAGS $SIZE_FLAGS $SAMPLE_FLAGS $SIM_FLAGS $INIT_FLAGS $RESUME_FLAGS 2>&1 | tee -a "${LAUNCHER_OUT}"
            fi
            run_status=${PIPESTATUS[0]}
            if [ "${run_status}" -ne 0 ]; then
                exit "${run_status}"
            fi
        done
    done
done
