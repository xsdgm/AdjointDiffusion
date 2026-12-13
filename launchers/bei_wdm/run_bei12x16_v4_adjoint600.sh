#!/usr/bin/env bash
set -euo pipefail
export PATH=/home/moems305/miniconda3/bin:$PATH
export WORKSPACE=/home/moems305/AdjointDiffusion
cd "$WORKSPACE"
export SOURCE_RUN="$WORKSPACE/logs/sim-guided/wdm_tfln_xcut_bei_300_150_wdm_top12x16_128x192_1310_1550_img=128x192_tsr=100_class=0_eta=0.5_wdm_top12x16_img128x192_bei_continuation_v4_seed20261101_100step_20260910_003107"
rg -q '^sampling complete$' "$SOURCE_RUN/log.txt"
export INIT_NPZ="$SOURCE_RUN/best_binary_verified.npz"
export PLATFORM=tfln_xcut_bei_300_150_wdm_top12x16_128x192_1310_1550
export PARAMETER_REFERENCE_PLANE=top CONDA_ENV=meep
export MPI_PROCS=${MPI_PROCS:-32}
export ITERS=600 CONSTRAINT_START=500
export OUT_DIR="${OUT_DIR:-$WORKSPACE/logs/refine/bei12x16_v4_adjoint600_last100_3px_$(date +%Y%m%d_%H%M%S)}"
exec bash "$(dirname "$0")/run_tfln_xcut_bei_wdm_12x12_paper_two_stage_refine.sh" \
    --minimum-top-nm 281.25 --minimum-linewidth-pixels 3 \
    --lr .005 --max-delta .005 --trust-radius 1.0 --projection-beta-max 32 "$@"
