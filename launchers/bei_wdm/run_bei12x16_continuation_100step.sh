#!/usr/bin/env bash
set -euo pipefail
cd /home/moems305/AdjointDiffusion
export SAMPLE_SEED=20261101 ETA_LIST=0.5 SAMPLING_MAX_NEW_STEPS=100
export SOLVER_KIND=bei MPI_PROCS=1 WDM_DIFFUSION_CONTINUATION=1
export RUN_STAMP="wdm_top12x16_img128x192_bei_continuation_v4_seed${SAMPLE_SEED}_100step_$(date +%Y%m%d_%H%M%S)"
exec bash "$(dirname "$0")/run_tfln_xcut_bei_wdm_rect_shortedge_100step.sh" 192 0
