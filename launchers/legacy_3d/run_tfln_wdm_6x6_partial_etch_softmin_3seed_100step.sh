#!/usr/bin/env bash
set -euo pipefail

# Three independent AdjointDiffusion trajectories on the validated 300-nm
# TFLN, 150-nm partial-etch platform. Run them sequentially because each 3D
# Meep trajectory uses the full eight-rank memory budget.
campaign_stamp=${CAMPAIGN_STAMP:-$(date +%Y%m%d_%H%M%S)}
if [[ -n "${CAMPAIGN_SEEDS:-}" ]]; then
    read -r -a seeds <<< "${CAMPAIGN_SEEDS}"
else
    seeds=(20260806 20260807 20260808)
fi

for seed in "${seeds[@]}"; do
    run_stamp="wdm_6x6_partial_etch_softmin_tau0p02_res21_mpi8_seed${seed}_100step_${campaign_stamp}"
    printf '[campaign] starting seed=%s run_stamp=%s\n' "$seed" "$run_stamp"

    PBS_PLATFORM=tfln_70_xcut_zprop \
    RESOLUTION=21 \
    MPI_PROCS=8 \
    SAMPLE_SEED="$seed" \
    TSR_LIST=100 \
    ETA_LIST=0.5 \
    SAMPLING_MAX_NEW_STEPS=100 \
    INIT_NPZ_PATH= \
    INIT_TIMESTEP= \
    INIT_SOURCE_TAG= \
    WDM_OBJECTIVE=softmin \
    WDM_SOFTMIN_TAU=0.02 \
    WDM_SOFTMIN_SUM_WEIGHT=0.0 \
    WDM_THROUGHPUT_WEIGHT=0.0 \
    RUN_STAMP="$run_stamp" \
        bash "$(dirname "$0")/run_tfln_wdm_12x12_taper_100step.sh"

    printf '[campaign] completed seed=%s\n' "$seed"
done

printf '[campaign] all three seeds completed\n'
