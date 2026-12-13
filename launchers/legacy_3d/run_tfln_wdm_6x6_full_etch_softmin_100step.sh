#!/usr/bin/env bash
set -euo pipefail

# Fresh 100-position diffusion run on the corrected 300-nm full-etch platform.
# The smooth minimum is the differentiable equivalent of maximizing the worse
# of the 1310-nm and 1550-nm routing margins.
export PBS_PLATFORM=tfln_70_xcut_zprop_full_etch
export RESOLUTION=${RESOLUTION:-20}
export MPI_PROCS=${MPI_PROCS:-8}
export SAMPLE_SEED=${SAMPLE_SEED:-20260806}
export TSR_LIST=100
export ETA_LIST=${ETA_LIST:-0.5}
export SAMPLING_MAX_NEW_STEPS=100

# Explicitly clear continuation inputs: this run starts from fresh diffusion
# noise and does not inherit the old disconnected full-etch structure.
export INIT_NPZ_PATH=
export INIT_TIMESTEP=
export INIT_SOURCE_TAG=

export WDM_OBJECTIVE=softmin
export WDM_SOFTMIN_TAU=${WDM_SOFTMIN_TAU:-0.02}
export WDM_SOFTMIN_SUM_WEIGHT=0.0
export WDM_THROUGHPUT_WEIGHT=0.0
export RUN_STAMP=${RUN_STAMP:-wdm_6x6_full_etch_portlead0p5_softmin_tau0p02_res20_mpi${MPI_PROCS}_100step_$(date +%Y%m%d_%H%M%S)}

exec bash "$(dirname "$0")/run_tfln_wdm_12x12_taper_100step.sh"
