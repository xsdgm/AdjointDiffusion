#!/usr/bin/env bash
set -euo pipefail

# Strict A/B against the previous 6x6 partial-etch run: use the same official
# 64x64 diffusion checkpoint, seed, WDM objective, MPI width, and 21 cells/um;
# only the physical platform changes to a 300-nm full etch with no slab.
export PBS_PLATFORM=tfln_70_xcut_zprop_full_etch
export RESOLUTION=${RESOLUTION:-21}
export MPI_PROCS=${MPI_PROCS:-8}
export SAMPLE_SEED=${SAMPLE_SEED:-20260806}
export TSR_LIST=100
export ETA_LIST=${ETA_LIST:-0.5}
export SAMPLING_MAX_NEW_STEPS=100
export RUN_STAMP=${RUN_STAMP:-wdm_6x6_xcut_zprop_full_etch300_70deg_res21_official_class0_fixed_fom_mpi${MPI_PROCS}_100step_$(date +%Y%m%d_%H%M%S)}

exec bash "$(dirname "$0")/run_tfln_wdm_12x12_taper_100step.sh"
