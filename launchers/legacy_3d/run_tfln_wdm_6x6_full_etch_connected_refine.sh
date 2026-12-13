#!/usr/bin/env bash
set -euo pipefail

WORKSPACE=${WORKSPACE:-/home/kylin/AdjointDiffusion}
: "${CONNECTED_STRUCTURE:?Set CONNECTED_STRUCTURE to the selected connected NPZ}"
: "${CONNECTED_MASK:?Set CONNECTED_MASK to its fixed-material mask NPZ}"

if [ ! -f "${CONNECTED_STRUCTURE}" ]; then
    echo "ERROR: connected structure not found: ${CONNECTED_STRUCTURE}" >&2
    exit 1
fi
if [ ! -f "${CONNECTED_MASK}" ]; then
    echo "ERROR: connected material mask not found: ${CONNECTED_MASK}" >&2
    exit 1
fi

export PBS_PLATFORM=tfln_70_xcut_zprop_full_etch
export PBS_FIXED_MATERIAL_MASK_NPZ=${CONNECTED_MASK}
export RESOLUTION=${RESOLUTION:-20}
export MPI_PROCS=${MPI_PROCS:-8}
export SAMPLE_SEED=${SAMPLE_SEED:-20260806}
export TSR_LIST=100
export ETA_LIST=${ETA_LIST:-0.5}

# Low-noise refinement preserves the manually repaired topology.  The explicit
# schedule runs t=20..0 instead of re-noising the candidate at the old t=53.
export INIT_NPZ_PATH=${CONNECTED_STRUCTURE}
export INIT_TIMESTEP=${INIT_TIMESTEP:-20}
export INIT_SOURCE_TAG=${INIT_SOURCE_TAG:-connected_best_low_noise}
export SAMPLING_MAX_NEW_STEPS=$((INIT_TIMESTEP + 1))

export WDM_OBJECTIVE=softmin
export WDM_SOFTMIN_TAU=${WDM_SOFTMIN_TAU:-0.02}
export WDM_SOFTMIN_SUM_WEIGHT=0.0
export WDM_THROUGHPUT_WEIGHT=${WDM_THROUGHPUT_WEIGHT:-0.0}

candidate_tag=$(basename "${CONNECTED_STRUCTURE}" .npz)
export RUN_STAMP=${RUN_STAMP:-wdm_6x6_full_etch_${candidate_tag}_fixedmask_t${INIT_TIMESTEP}_softmin_res20_mpi${MPI_PROCS}_$(date +%Y%m%d_%H%M%S)}

exec bash "${WORKSPACE}/launchers/legacy_3d/run_tfln_wdm_12x12_taper_100step.sh"
