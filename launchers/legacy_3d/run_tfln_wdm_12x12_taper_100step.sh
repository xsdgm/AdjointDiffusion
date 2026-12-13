#!/usr/bin/env bash
# Unified 3D TFLN WDM diffusion sampling launcher (legacy_3d).
# Consolidates the 12 3D WDM wrappers via --preset <name> (or WDM_3D_PRESET):
#   12x12_original (default)  | 6x6_full_etch        | 6x6_full_etch_softmin
#   6x6_full_etch_step18      | 6x6_full_etch_connected | 6x6_partial_3seed
#   6x6_taper_margin          | 6x6_taper_strict     | 8x6_softmin
#   6x6_out1p0_50step         | mpi_10_then_90
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PRESET="${WDM_3D_PRESET:-12x12_original}"
if [[ "${1:-}" == "--preset" && -n "${2:-}" ]]; then
    PRESET="$2"
    shift 2
fi

export LOG_PATH="${LOG_PATH:-${REPO_ROOT}/logs}"
export CONDA_ENV="${CONDA_ENV:-adjoint_diffusion_mpi}"
export MPI_PROCS="${MPI_PROCS:-8}"
export SAMPLE_SEED="${SAMPLE_SEED:-20260806}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export TRAIN_LOG_SUBDIR="${TRAIN_LOG_SUBDIR:-official_adjointdiffusion_64}"
OFFICIAL_64_MODEL="${LOG_PATH}/train/official_adjointdiffusion_64/ema_0.9999_025000.pt"
LEGACY_64_MODEL="${LOG_PATH}/train/train_logs/ema_0.9999_000000.pt"

# Multi-seed or two-phase supervisor presets re-invoke this launcher cleanly.
if [[ "${PRESET}" == "6x6_partial_3seed" ]]; then
    campaign_stamp="${CAMPAIGN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
    if [[ -n "${CAMPAIGN_SEEDS:-}" ]]; then
        read -r -a seeds <<< "${CAMPAIGN_SEEDS}"
    else
        seeds=(20260806 20260807 20260808)
    fi
    for seed in "${seeds[@]}"; do
        run_stamp="wdm_6x6_partial_etch_softmin_tau0p02_res21_mpi${MPI_PROCS}_seed${seed}_100step_${campaign_stamp}"
        printf '[campaign] starting seed=%s run_stamp=%s\n' "${seed}" "${run_stamp}"
        PBS_PLATFORM=tfln_70_xcut_zprop RESOLUTION=21 SAMPLE_SEED="${seed}" \
        TSR_LIST=100 ETA_LIST=0.5 SAMPLING_MAX_NEW_STEPS=100 \
        INIT_NPZ_PATH= INIT_TIMESTEP= INIT_SOURCE_TAG= \
        WDM_OBJECTIVE=softmin WDM_SOFTMIN_TAU=0.02 WDM_SOFTMIN_SUM_WEIGHT=0.0 \
        WDM_THROUGHPUT_WEIGHT=0.0 RUN_STAMP="${run_stamp}" \
            bash "$0" --preset 12x12_original
        printf '[campaign] completed seed=%s\n' "${seed}"
    done
    exit 0
fi

if [[ "${PRESET}" == "mpi_10_then_90" ]]; then
    export RUN_STAMP="${RUN_STAMP:-wdm_12x12_xcut_zprop_korean_official_ema25k_class0_fixed_fom_mpi${MPI_PROCS}_10plus90_$(date +%Y%m%d_%H%M%S)}"
    echo "[supervisor] stage=pilot10 stamp=${RUN_STAMP} mpi_procs=${MPI_PROCS}"
    SAMPLING_MAX_NEW_STEPS=10 bash "$0" --preset 12x12_original
    run_dir="$(find "${LOG_PATH}/sim-guided" -maxdepth 1 -type d -name "*_${RUN_STAMP}" -print -quit)"
    [[ -n "${run_dir}" ]] || { echo "ERROR: cannot find run directory for ${RUN_STAMP}" >&2; exit 1; }
    echo "[supervisor] stage=remaining90 stamp=${RUN_STAMP} mpi_procs=${MPI_PROCS}"
    SAMPLING_MAX_NEW_STEPS=90 bash "$0" --preset 12x12_original
    exit 0
fi

# Default production scalar-FOM 12x12 64x64 configuration (tested by tests/test_wdm_mode_mismatch.py).
export MODEL_PATH="${MODEL_PATH:-${OFFICIAL_64_MODEL}}"
export PBS_PLATFORM="${PBS_PLATFORM:-tfln_70_wdm_12x12_out1p0_vertical90_64_xcut_zprop}"
export SIM_TYPE=wdm
export PROP_DIR=wdm
export TSR_LIST="${TSR_LIST:-100}"
export IMAGE_SIZE=64
export IMAGE_HEIGHT=64
export IMAGE_WIDTH=64
export MODEL_NUM_CHANNELS=128
export MODEL_NUM_RES_BLOCKS=2
export MODEL_CHANNEL_MULT=1,2,3,4
export MODEL_ATTENTION_RESOLUTIONS=16,8
export ETA_LIST="${ETA_LIST:-0.5}"
export RESOLUTION="${RESOLUTION:-25}"
export GUIDANCE_TYPE=dps
export ENABLE_RESUME_STATE=True
export PBS_MAX_RUN_TIME="${PBS_MAX_RUN_TIME:-60}"
export WDM_OBJECTIVE=${WDM_OBJECTIVE:-fixed}
export WDM_POL="${WDM_POL:-TE}"
export WDM_SHORT_WAVELENGTH_UM="${WDM_SHORT_WAVELENGTH_UM:-1.31}"
export WDM_LONG_WAVELENGTH_UM="${WDM_LONG_WAVELENGTH_UM:-1.55}"
export WDM_DESIRED_WEIGHT="${WDM_DESIRED_WEIGHT:-1.0}"
export WDM_CROSS_WEIGHT="${WDM_CROSS_WEIGHT:-1.5}"
export WDM_REFLECT_WEIGHT="${WDM_REFLECT_WEIGHT:-0.2}"
export WDM_SHORT_WEIGHT="${WDM_SHORT_WEIGHT:-1.0}"
export WDM_LONG_WEIGHT="${WDM_LONG_WEIGHT:-1.0}"
export WDM_THROUGHPUT_WEIGHT=${WDM_THROUGHPUT_WEIGHT:-0.0}
export WDM_SELECTION_METRIC="${WDM_SELECTION_METRIC:-wdm_worst_margin_multimode_fixed_fom_v5}"
export WDM_HIGHER_MODE_WEIGHT="${WDM_HIGHER_MODE_WEIGHT:-0.25}"
export WDM_HIGHER_MODE_COUNT="${WDM_HIGHER_MODE_COUNT:-4}"
export WDM_HIGHER_MODE_SPAN_Y_UM="${WDM_HIGHER_MODE_SPAN_Y_UM:-3.0}"
export WDM_REFLECTION_MODE_COUNT="${WDM_REFLECTION_MODE_COUNT:-4}"
export WDM_REFLECTION_MODE_SPAN_Y_UM="${WDM_REFLECTION_MODE_SPAN_Y_UM:-3.0}"
export WDM_TOTAL_STEPS=100
export WDM_CURRICULUM=False
export WDM_GRADIENT_BALANCE=sum
export INIT_NPZ_PATH="${INIT_NPZ_PATH:-}"
export INIT_TIMESTEP="${INIT_TIMESTEP:-}"
export INIT_SOURCE_TAG="${INIT_SOURCE_TAG:-}"
export SAMPLING_MAX_NEW_STEPS="${SAMPLING_MAX_NEW_STEPS:-100}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}"
export DISABLE_TORCH_DISTRIBUTED=1
export OPENAI_LOGGER_APPEND=1
export CLASS_COND=True

case "${PRESET}" in
    12x12_original)
        export RUN_STAMP="${RUN_STAMP:-wdm_12x12_xcut_zprop_korean_official_ema25k_class0_attention_vertical90_uniform1p0_mpi${MPI_PROCS}_fixed_fom_v5_res${RESOLUTION}_100step_$(date +%Y%m%d_%H%M%S)}"
        ;;
    6x6_full_etch)
        export PBS_PLATFORM=tfln_70_xcut_zprop_full_etch
        export RESOLUTION="${RESOLUTION:-21}"
        export RUN_STAMP="${RUN_STAMP:-wdm_6x6_xcut_zprop_full_etch300_70deg_res${RESOLUTION}_official_class0_fixed_fom_mpi${MPI_PROCS}_100step_$(date +%Y%m%d_%H%M%S)}"
        ;;
    6x6_full_etch_softmin)
        export PBS_PLATFORM=tfln_70_xcut_zprop_full_etch
        export RESOLUTION="${RESOLUTION:-20}"
        export WDM_OBJECTIVE=softmin
        export WDM_SOFTMIN_TAU="${WDM_SOFTMIN_TAU:-0.02}"
        export WDM_SOFTMIN_SUM_WEIGHT=0.0
        export INIT_NPZ_PATH= INIT_TIMESTEP= INIT_SOURCE_TAG=
        export RUN_STAMP="${RUN_STAMP:-wdm_6x6_full_etch_portlead0p5_softmin_tau0p02_res${RESOLUTION}_mpi${MPI_PROCS}_100step_$(date +%Y%m%d_%H%M%S)}"
        ;;
    6x6_full_etch_step18)
        SOURCE_RUN="${SOURCE_RUN:-${LOG_PATH}/sim-guided/wdm_tfln_70_xcut_zprop_full_etch_img=64_tsr=100_class=0_eta=0.5_wdm_6x6_xcut_zprop_full_etch300_70deg_res21_official_class0_fixed_fom_mpi8_100step_20260817_183926}"
        export PBS_PLATFORM=tfln_70_xcut_zprop_full_etch
        export RESOLUTION="${RESOLUTION:-21}"
        export INIT_NPZ_PATH="${INIT_NPZ_PATH:-${SOURCE_RUN}/best_structure.npz}"
        export INIT_TIMESTEP="${INIT_TIMESTEP:-82}"
        export INIT_SOURCE_TAG="${INIT_SOURCE_TAG:-full_etch_step18_best_softmin}"
        export SAMPLING_MAX_NEW_STEPS="${SAMPLING_MAX_NEW_STEPS:-83}"
        export WDM_OBJECTIVE=softmin
        export WDM_SOFTMIN_TAU="${WDM_SOFTMIN_TAU:-0.02}"
        export WDM_SOFTMIN_SUM_WEIGHT=0.0
        export RUN_STAMP="${RUN_STAMP:-wdm_6x6_full_etch_from_step18_softmin_tau0p02_sum0_mpi${MPI_PROCS}_$(date +%Y%m%d_%H%M%S)}"
        ;;
    6x6_full_etch_connected)
        : "${CONNECTED_STRUCTURE:?Set CONNECTED_STRUCTURE to the selected connected NPZ}"
        : "${CONNECTED_MASK:?Set CONNECTED_MASK to its fixed-material mask NPZ}"
        export PBS_PLATFORM=tfln_70_xcut_zprop_full_etch
        export PBS_FIXED_MATERIAL_MASK_NPZ="${CONNECTED_MASK}"
        export RESOLUTION="${RESOLUTION:-20}"
        export INIT_NPZ_PATH="${CONNECTED_STRUCTURE}"
        export INIT_TIMESTEP="${INIT_TIMESTEP:-20}"
        export INIT_SOURCE_TAG="${INIT_SOURCE_TAG:-connected_best_low_noise}"
        export SAMPLING_MAX_NEW_STEPS=$((INIT_TIMESTEP + 1))
        export WDM_OBJECTIVE=softmin
        export WDM_SOFTMIN_TAU="${WDM_SOFTMIN_TAU:-0.02}"
        export WDM_SOFTMIN_SUM_WEIGHT=0.0
        candidate_tag="$(basename "${CONNECTED_STRUCTURE}" .npz)"
        export RUN_STAMP="${RUN_STAMP:-wdm_6x6_full_etch_${candidate_tag}_fixedmask_t${INIT_TIMESTEP}_softmin_res${RESOLUTION}_mpi${MPI_PROCS}_$(date +%Y%m%d_%H%M%S)}"
        ;;
    6x6_out1p0_50step)
        export CONDA_ENV="${CONDA_ENV:-adjoint_diffusion_cpu}"
        export MODEL_PATH="${LEGACY_64_MODEL}"
        export PBS_PLATFORM=tfln_70_wdm_out1p0
        export TSR_LIST=50 SAMPLING_MAX_NEW_STEPS=50 CLASS_COND=False
        export WDM_OBJECTIVE=linear WDM_DESIRED_WEIGHT=2.0 WDM_CROSS_WEIGHT=1.0
        export RUN_STAMP="${RUN_STAMP:-pbs_geometry_out1p0_portlead0p5_wdm_2target_cross1_ref0p2_50step_full_$(date +%Y%m%d_%H%M)}"
        ;;
    8x6_softmin)
        export CONDA_ENV="${CONDA_ENV:-adjoint_diffusion_cpu}"
        export MODEL_PATH="${LEGACY_64_MODEL}"
        export PBS_PLATFORM=tfln_70_wdm_8x6_out1p0
        export TSR_LIST=50 SAMPLING_MAX_NEW_STEPS=50 CLASS_COND=False
        export WDM_OBJECTIVE=softmin WDM_DESIRED_WEIGHT=2.0 WDM_CROSS_WEIGHT=1.0
        export WDM_SOFTMIN_TAU=0.1 WDM_SOFTMIN_SUM_WEIGHT=0.2
        export RUN_STAMP="${RUN_STAMP:-wdm_8x6_out1p0_portlead1p0_softmin_tau0p1_sum0p2_50step_$(date +%Y%m%d_%H%M)}"
        ;;
    6x6_taper_margin)
        export CONDA_ENV="${CONDA_ENV:-adjoint_diffusion_cpu}"
        export MODEL_PATH="${LEGACY_64_MODEL}"
        export PBS_PLATFORM=tfln_70_wdm_6x6_taper_if1p25_1p45_out1p0
        export TSR_LIST=50 SAMPLING_MAX_NEW_STEPS=50 RESOLUTION=20 CLASS_COND=False
        export WDM_OBJECTIVE=softmin WDM_DESIRED_WEIGHT=2.0 WDM_CROSS_WEIGHT=1.0
        export WDM_SOFTMIN_TAU=0.01 WDM_SOFTMIN_SUM_WEIGHT=0.02
        export RUN_STAMP="${RUN_STAMP:-wdm_6x6_taper_margin_50step_$(date +%Y%m%d_%H%M)}"
        ;;
    6x6_taper_strict)
        export CONDA_ENV="${CONDA_ENV:-adjoint_diffusion_cpu}"
        export MODEL_PATH="${LEGACY_64_MODEL}"
        export PBS_PLATFORM=tfln_70_wdm_6x6_taper_if1p25_1p45_out1p0
        export RESOLUTION=20 CLASS_COND=False
        export WDM_OBJECTIVE=softmin WDM_SOFTMIN_TAU=0.02 WDM_SOFTMIN_SUM_WEIGHT=0.0
        export WDM_THROUGHPUT_WEIGHT=0.4 WDM_HIGHER_MODE_SPAN_Y_UM=2.2
        export WDM_SELECTION_METRIC=wdm_worst_margin_xtalk1p5_v3
        export RUN_STAMP="${RUN_STAMP:-wdm_6x6_taper_strict_margin_100step_$(date +%Y%m%d_%H%M)}"
        ;;
    *)
        echo "ERROR: unknown preset '${PRESET}'" >&2
        exit 2
        ;;
esac

if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "ERROR: diffusion checkpoint not found: ${MODEL_PATH}" >&2
    exit 1
fi

mkdir -p "${LOG_PATH}/sim-guided"
WDM_RUN_LOCK="${LOG_PATH}/sim-guided/.wdm_3d_meep.lock"
exec 9>"${WDM_RUN_LOCK}"
if ! flock -n 9; then
    echo "ERROR: another 3D WDM diffusion run holds ${WDM_RUN_LOCK}" >&2
    exit 1
fi

cd "${REPO_ROOT}" && bash ./01-sample.sh
