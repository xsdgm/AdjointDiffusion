#!/usr/bin/env bash
# Warm-Start Direct-3D High-ER Polish Pipeline for 600-nm X-cut Z-prop TFLN PBS
# (400-nm etch / 200-nm slab, 70-deg sidewall, 12x12 um, 128x128 grid):
#   Warm-starts directly from an existing refine_state.npz checkpoint, tightens
#   PBS_PAPER_CROSSTALK_SCALE (default 0.04), relaxes conic filter radius to the
#   70-deg process floor (default 0.34 um, ~50 nm bottom void clearance), and runs:
#   Stage A: 32 direct full-vector 3-D adjoint iters at z-aligned RESOLUTION=10
#            (beta: 16 -> 32, exact 70-deg VJP + central-FD gradient gate)
#   Stage B: 20 direct full-vector 3-D adjoint iters at z-aligned RESOLUTION=15
#            (beta: 32 -> 64, DRC constraints from iter 11, multi-threshold {0,1} gate)
#   Stage C: Native RESOLUTION=20 3-D binary verification, 2-D BEI consistency check,
#            and 6-face 3-D Poynting power audit
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE="${WORKSPACE:-${REPO_ROOT}}"
CONDA_ENV="${CONDA_ENV:-adjdiff}"
PIPELINE_STAMP="${PIPELINE_STAMP:-$(date +%Y%m%d_%H%M%S)}"
FOOTPRINT="${FOOTPRINT:-12x12}"

WARMSTART_DIR="${WARMSTART_DIR:-${WORKSPACE}/logs/pipelines/pbs_zprop600_12x12_2d_to_3d_20261217_103353/stage3_3d_res15}"
WARMSTART_STATE_NPZ="${WARMSTART_STATE_NPZ:-${WARMSTART_DIR}/refine_state.npz}"
WARMSTART_INIT_NPZ="${WARMSTART_INIT_NPZ:-${WARMSTART_DIR}/best_structure.npz}"

# 14 uncontended physical cores on the 20-core Xeon w7-3445 avoid HT barrier stalls.
MPI_2D="${MPI_2D:-10}"
MPI_3D="${MPI_3D:-14}"

FILTER_RADIUS_UM="${FILTER_RADIUS_UM:-0.34}"
PBS_CROSS_WEIGHT="${PBS_CROSS_WEIGHT:-1.2}"
PBS_PAPER_TARGET_ERROR_SCALE="${PBS_PAPER_TARGET_ERROR_SCALE:-0.5}"
PBS_PAPER_CROSSTALK_SCALE="${PBS_PAPER_CROSSTALK_SCALE:-0.04}"
PBS_PAPER_SMOOTHMAX_TAU="${PBS_PAPER_SMOOTHMAX_TAU:-0.10}"
PBS_PAPER_SUM_WEIGHT="${PBS_PAPER_SUM_WEIGHT:-0.25}"

OPT_SOURCE_WIDTH="${OPT_SOURCE_WIDTH:-0.8}"
OPT_DECAY_BY="${OPT_DECAY_BY:-1e-11}"
OPT_SUBPIXEL_TOL="${OPT_SUBPIXEL_TOL:-0.01}"
OPT_SUBPIXEL_MAXEVAL="${OPT_SUBPIXEL_MAXEVAL:-1000}"

STAGEA_RES="${STAGEA_RES:-10}"
STAGEA_FWD_RT="${STAGEA_FWD_RT:-95}"
STAGEA_MAX_RT="${STAGEA_MAX_RT:-190}"
STAGEA_ITERS="${STAGEA_ITERS:-32}"
STAGEA_CONSTRAINT_START="${STAGEA_CONSTRAINT_START:-32}"

STAGEB_RES="${STAGEB_RES:-15}"
STAGEB_FWD_RT="${STAGEB_FWD_RT:-95}"
STAGEB_MAX_RT="${STAGEB_MAX_RT:-190}"
STAGEB_ITERS="${STAGEB_ITERS:-20}"
STAGEB_CONSTRAINT_START="${STAGEB_CONSTRAINT_START:-10}"

STAGE4_RES="${STAGE4_RES:-20}"
STAGE4_MAX_RT="${STAGE4_MAX_RT:-160}"
STAGE4_AUDIT_RES="${STAGE4_AUDIT_RES:-15}"
STAGE4_AUDIT_RT="${STAGE4_AUDIT_RT:-80}"

if [[ ! -f "${WARMSTART_STATE_NPZ}" ]]; then
    echo "ERROR: warm-start latent state not found: ${WARMSTART_STATE_NPZ}" >&2
    exit 1
fi
if [[ ! -f "${WARMSTART_INIT_NPZ}" ]]; then
    echo "ERROR: warm-start init structure not found: ${WARMSTART_INIT_NPZ}" >&2
    exit 1
fi

if command -v conda >/dev/null 2>&1 && [[ -n "${CONDA_ENV}" ]]; then
    ENV_PREFIX="$(conda info --base)/envs/${CONDA_ENV}"
else
    ENV_PREFIX="${CONDA_PREFIX:-}"
fi
PY_BIN="${ENV_PREFIX:+${ENV_PREFIX}/bin/}python"
MPI_BIN="${ENV_PREFIX:+${ENV_PREFIX}/bin/}mpiexec"
ENV_LD="${ENV_PREFIX:+${ENV_PREFIX}/lib}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

if [[ "${FOOTPRINT}" == "12x12" ]]; then
    PLATFORM_2D=tfln_xcut_zprop_600_pbs_2d_12x12_128
    PLATFORM_3D=tfln_xcut_zprop_600_pbs_3d_12x12_128
else
    PLATFORM_2D=tfln_xcut_zprop_600_pbs_2d_6x6
    PLATFORM_3D=tfln_xcut_zprop_600_pbs_3d_6x6
fi

PIPELINE_DIR="${WORKSPACE}/logs/pipelines/pbs_zprop600_${FOOTPRINT}_3d_warmstart_polish_${PIPELINE_STAMP}"
mkdir -p "${PIPELINE_DIR}" "${WORKSPACE}/logs/pipelines"
ln -sfn "${PIPELINE_DIR}" "${WORKSPACE}/logs/pipelines/latest_pbs_zprop600_${FOOTPRINT}_3d_warmstart_polish"

{
    printf 'warmstart_state_npz=%s\n' "${WARMSTART_STATE_NPZ}"
    printf 'warmstart_init_npz=%s\n' "${WARMSTART_INIT_NPZ}"
    printf 'filter_radius_um=%s\n' "${FILTER_RADIUS_UM}"
    printf 'pbs_paper_target_error_scale=%s\n' "${PBS_PAPER_TARGET_ERROR_SCALE}"
    printf 'pbs_paper_crosstalk_scale=%s\n' "${PBS_PAPER_CROSSTALK_SCALE}"
    printf 'pbs_paper_smoothmax_tau=%s\n' "${PBS_PAPER_SMOOTHMAX_TAU}"
    printf 'pbs_paper_sum_weight=%s\n' "${PBS_PAPER_SUM_WEIGHT}"
} > "${PIPELINE_DIR}/warmstart_source.txt"

cd "${WORKSPACE}"

# --- Stage A: 32 direct-3D iterations at z-aligned RESOLUTION=10 (beta: 16 -> 32) ---
printf 'running-stageA-3d-res10-polish\n' > "${PIPELINE_DIR}/status.txt"
STAGEA_DIR="${PIPELINE_DIR}/stageA_3d_res10"
printf '%s\n' "${STAGEA_DIR}" > "${PIPELINE_DIR}/stageA_3d_dir.txt"

env PYTHONPATH="${WORKSPACE}" \
    LD_LIBRARY_PATH="${ENV_LD}" \
    MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}" \
    CUDA_VISIBLE_DEVICES="" \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    RESOLUTION="${STAGEA_RES}" \
    PBS_SOURCE_WIDTH="${OPT_SOURCE_WIDTH}" \
    PBS_FORWARD_MAX_RUN_TIME="${STAGEA_FWD_RT}" \
    PBS_MAX_RUN_TIME="${STAGEA_MAX_RT}" \
    PBS_DECAY_BY="${OPT_DECAY_BY}" \
    PBS_SUBPIXEL_TOL="${OPT_SUBPIXEL_TOL}" \
    PBS_SUBPIXEL_MAXEVAL="${OPT_SUBPIXEL_MAXEVAL}" \
    PBS_OBJECTIVE=paper_minimax PBS_CROSS_WEIGHT="${PBS_CROSS_WEIGHT}" \
    PBS_PAPER_TARGET_ERROR_SCALE="${PBS_PAPER_TARGET_ERROR_SCALE}" \
    PBS_PAPER_CROSSTALK_SCALE="${PBS_PAPER_CROSSTALK_SCALE}" \
    PBS_PAPER_SMOOTHMAX_TAU="${PBS_PAPER_SMOOTHMAX_TAU}" \
    PBS_PAPER_SUM_WEIGHT="${PBS_PAPER_SUM_WEIGHT}" \
    PBS_BAND_WAVELENGTHS_UM="" \
    PBS_GRAD_BLUR_SIGMA_PX=0 \
    "${MPI_BIN}" -n "${MPI_3D}" "${PY_BIN}" -u \
    "${WORKSPACE}/scripts/pbs/refine_pbs_two_stage.py" \
    --init-npz "${WARMSTART_INIT_NPZ}" \
    --init-from-latent-state "${WARMSTART_STATE_NPZ}" \
    --out-dir "${STAGEA_DIR}" \
    --platform "${PLATFORM_3D}" \
    --iters "${STAGEA_ITERS}" \
    --constraint-start "${STAGEA_CONSTRAINT_START}" \
    --filter-radius-um "${FILTER_RADIUS_UM}" \
    --projection-beta-start 16.0 \
    --projection-period 16 \
    --projection-beta-max 32.0 \
    --min-selection-beta 16.0 \
    --lr 0.018 --max-delta 0.022 --beta1 0.65 --eps 0.05 --backoff-drop-tol 0.15 --trust-radius 0.55 \
    --check-gradient \
    > "${PIPELINE_DIR}/stageA_3d_res10.log" 2>&1

if [[ ! -f "${STAGEA_DIR}/refine_state.npz" ]]; then
    printf 'failed-stageA-no-state\n' > "${PIPELINE_DIR}/status.txt"
    exit 2
fi

# --- Stage B: 20 direct-3D iterations at z-aligned RESOLUTION=15 (beta: 32 -> 64 + DRC) ---
printf 'running-stageB-3d-res15-polish\n' > "${PIPELINE_DIR}/status.txt"
STAGEB_DIR="${PIPELINE_DIR}/stageB_3d_res15"
printf '%s\n' "${STAGEB_DIR}" > "${PIPELINE_DIR}/stageB_3d_dir.txt"

env PYTHONPATH="${WORKSPACE}" \
    LD_LIBRARY_PATH="${ENV_LD}" \
    MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}" \
    CUDA_VISIBLE_DEVICES="" \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    RESOLUTION="${STAGEB_RES}" \
    PBS_SOURCE_WIDTH="${OPT_SOURCE_WIDTH}" \
    PBS_FORWARD_MAX_RUN_TIME="${STAGEB_FWD_RT}" \
    PBS_MAX_RUN_TIME="${STAGEB_MAX_RT}" \
    PBS_DECAY_BY="${OPT_DECAY_BY}" \
    PBS_SUBPIXEL_TOL="${OPT_SUBPIXEL_TOL}" \
    PBS_SUBPIXEL_MAXEVAL="${OPT_SUBPIXEL_MAXEVAL}" \
    PBS_OBJECTIVE=paper_minimax PBS_CROSS_WEIGHT="${PBS_CROSS_WEIGHT}" \
    PBS_PAPER_TARGET_ERROR_SCALE="${PBS_PAPER_TARGET_ERROR_SCALE}" \
    PBS_PAPER_CROSSTALK_SCALE="${PBS_PAPER_CROSSTALK_SCALE}" \
    PBS_PAPER_SMOOTHMAX_TAU="${PBS_PAPER_SMOOTHMAX_TAU}" \
    PBS_PAPER_SUM_WEIGHT="${PBS_PAPER_SUM_WEIGHT}" \
    PBS_BAND_WAVELENGTHS_UM="" \
    PBS_GRAD_BLUR_SIGMA_PX=0 \
    "${MPI_BIN}" -n "${MPI_3D}" "${PY_BIN}" -u \
    "${WORKSPACE}/scripts/pbs/refine_pbs_two_stage.py" \
    --init-npz "${STAGEA_DIR}/best_structure.npz" \
    --init-from-latent-state "${STAGEA_DIR}/refine_state.npz" \
    --out-dir "${STAGEB_DIR}" \
    --platform "${PLATFORM_3D}" \
    --iters "${STAGEB_ITERS}" \
    --constraint-start "${STAGEB_CONSTRAINT_START}" \
    --filter-radius-um "${FILTER_RADIUS_UM}" \
    --projection-beta-start 32.0 \
    --projection-period 10 \
    --projection-beta-max 64.0 \
    --min-selection-beta 32.0 \
    --lr 0.010 --max-delta 0.014 --beta1 0.50 --eps 0.05 --backoff-drop-tol 0.08 --trust-radius 0.35 --constraint-weight 0.18 \
    > "${PIPELINE_DIR}/stageB_3d_res15.log" 2>&1

if [[ ! -f "${STAGEB_DIR}/best_structure_bin.npz" ]]; then
    printf 'failed-stageB-no-best\n' > "${PIPELINE_DIR}/status.txt"
    exit 3
fi

# --- Stage C: Final native RESOLUTION=20 3-D verification + 2-D check + 6-face power audit ---
printf 'running-stageC-final-res20-audit\n' > "${PIPELINE_DIR}/status.txt"
FINAL_BIN_NPZ="${STAGEB_DIR}/best_structure_bin.npz"

env PYTHONPATH="${WORKSPACE}" \
    LD_LIBRARY_PATH="${ENV_LD}" \
    MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}" \
    CUDA_VISIBLE_DEVICES="" \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PBS_SOURCE_WIDTH=0.2 \
    "${MPI_BIN}" -n "${MPI_3D}" "${PY_BIN}" -u \
    "${WORKSPACE}/scripts/diagnostics/diag_pbs.py" \
    forward --platform "${PLATFORM_3D}" --npz "${FINAL_BIN_NPZ}" \
    --resolution "${STAGE4_RES}" --max-run-time "${STAGE4_MAX_RT}" \
    > "${PIPELINE_DIR}/stageC_final_3d_res20_forward.log" 2>&1

env PYTHONPATH="${WORKSPACE}" \
    LD_LIBRARY_PATH="${ENV_LD}" \
    MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}" \
    CUDA_VISIBLE_DEVICES="" \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PBS_MAX_RUN_TIME="${STAGE4_MAX_RT}" \
    PBS_OBJECTIVE=paper_minimax PBS_CROSS_WEIGHT="${PBS_CROSS_WEIGHT}" \
    PBS_PAPER_TARGET_ERROR_SCALE="${PBS_PAPER_TARGET_ERROR_SCALE}" \
    PBS_PAPER_CROSSTALK_SCALE="${PBS_PAPER_CROSSTALK_SCALE}" \
    PBS_PAPER_SMOOTHMAX_TAU="${PBS_PAPER_SMOOTHMAX_TAU}" \
    PBS_PAPER_SUM_WEIGHT="${PBS_PAPER_SUM_WEIGHT}" \
    PBS_BAND_WAVELENGTHS_UM="" PBS_GRAD_BLUR_SIGMA_PX=0 \
    "${MPI_BIN}" -n "${MPI_2D}" "${PY_BIN}" -u -c "
import json, numpy as np
from guided_diffusion.simulation import LAST_PBS_METRICS, pbs_sim
arr = np.load('${FINAL_BIN_NPZ}')['arr_0'].squeeze().astype(float) / 255.0
fom, _ = pbs_sim(arr, 0, 'final_2d_check', prop_dir='pbs', platform='${PLATFORM_2D}', grad_blur_sigma_px=0.0, need_gradient=False)
import meep as mp
if mp.am_master():
    m = dict(LAST_PBS_METRICS)
    te_d, te_c = m['te_desired'], m['te_cross']
    tm_d, tm_c = m['tm_desired'], m['tm_cross']
    print(f'2D BEI check on final 3D binary: TE={te_d*100:.2f}%/{te_c*100:.2f}% (ER={10*np.log10(max(te_d,1e-12)/max(te_c,1e-12)):.2f} dB) | TM={tm_d*100:.2f}%/{tm_c*100:.2f}% (ER={10*np.log10(max(tm_d,1e-12)/max(tm_c,1e-12)):.2f} dB) | sel={m[\"selection_fom\"]:.5f}')
    print(json.dumps(m, indent=2))
" > "${PIPELINE_DIR}/stageC_final_2d_forward.log" 2>&1

for POL in TE TM; do
    env PYTHONPATH="${WORKSPACE}" \
        LD_LIBRARY_PATH="${ENV_LD}" \
        MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}" \
        CUDA_VISIBLE_DEVICES="" \
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        "${MPI_BIN}" -n "${MPI_3D}" "${PY_BIN}" -u \
        "${WORKSPACE}/scripts/wdm/audit_wdm_power.py" \
        --npz "${FINAL_BIN_NPZ}" \
        --platform "${PLATFORM_3D}" \
        --wavelengths 1.55 \
        --polarization "${POL}" \
        --resolution "${STAGE4_AUDIT_RES}" \
        --max-bands 4 \
        --source-width-fraction 0.8 \
        --maximum-run-time "${STAGE4_AUDIT_RT}" \
        --output "${PIPELINE_DIR}/stageC_power_audit_${POL}.json" \
        > "${PIPELINE_DIR}/stageC_power_audit_${POL}.log" 2>&1
done

printf 'completed\n' > "${PIPELINE_DIR}/status.txt"
