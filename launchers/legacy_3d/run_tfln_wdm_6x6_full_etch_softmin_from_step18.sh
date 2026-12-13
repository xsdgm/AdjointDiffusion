#!/usr/bin/env bash
set -euo pipefail

WORKSPACE=${WORKSPACE:-/home/kylin/AdjointDiffusion}
SOURCE_RUN=${SOURCE_RUN:-${WORKSPACE}/logs/sim-guided/wdm_tfln_70_xcut_zprop_full_etch_img=64_tsr=100_class=0_eta=0.5_wdm_6x6_xcut_zprop_full_etch300_70deg_res21_official_class0_fixed_fom_mpi8_100step_20260817_183926}
INIT_NPZ_PATH=${INIT_NPZ_PATH:-${SOURCE_RUN}/best_structure.npz}

if [ ! -f "${INIT_NPZ_PATH}" ]; then
    echo "ERROR: full-etch step-18 best structure not found: ${INIT_NPZ_PATH}" >&2
    exit 1
fi

# Continue the conceptual 100-position schedule from the saved step-18
# predicted structure: q-sample it at t=82, then denoise through t=82..0.
export PBS_PLATFORM=tfln_70_xcut_zprop_full_etch
export RESOLUTION=${RESOLUTION:-21}
export MPI_PROCS=${MPI_PROCS:-8}
export SAMPLE_SEED=${SAMPLE_SEED:-20260806}
export TSR_LIST=100
export ETA_LIST=${ETA_LIST:-0.5}
export INIT_NPZ_PATH
export INIT_TIMESTEP=82
export INIT_SOURCE_TAG=full_etch_step18_best_softmin
export SAMPLING_MAX_NEW_STEPS=83

# Pure branch-balanced smooth minimum.  Tau=0.02 closely follows the strict
# minimum while retaining a differentiable transition when the branches meet.
export WDM_OBJECTIVE=softmin
export WDM_SOFTMIN_TAU=${WDM_SOFTMIN_TAU:-0.02}
export WDM_SOFTMIN_SUM_WEIGHT=${WDM_SOFTMIN_SUM_WEIGHT:-0.0}
export WDM_THROUGHPUT_WEIGHT=${WDM_THROUGHPUT_WEIGHT:-0.0}
export RUN_STAMP=${RUN_STAMP:-wdm_6x6_full_etch_from_step18_softmin_tau0p02_sum0_mpi${MPI_PROCS}_$(date +%Y%m%d_%H%M%S)}

exec bash "${WORKSPACE}/launchers/legacy_3d/run_tfln_wdm_12x12_taper_100step.sh"
