#!/usr/bin/env bash
# Fresh End-to-End 2D AdjointDiffusion + 2D BEI paper_minimax Refinement -> Z-Aligned Multi-Grid Direct-3D Pipeline
# for 600-nm X-cut Z-prop TFLN PBS (400-nm etch / 200-nm slab, 70-deg sidewall, 12x12 um, 128x128 grid):
#   Stage 1a: Fresh 2-D broadband paper_minimax AdjointDiffusion sampling (class=2) +
#             protected-taper wide adiabatic MMI coupler initialization
#   Stage 1b: Fast 2-D BEI paper_minimax conic-filtered refinement (90 iters, beta: 2->4->8)
#             organizing birefringent modal routing while staying single-component & unsaturated
#   Stage 2:  Direct full-vector 3-D paper_minimax adjoint optimization at z-aligned
#             RESOLUTION=10 (exact 2/4/6 Yee cells in 200/400/600 nm), 30 iters across beta: 8->16->32,
#             warm-started from Stage 1b latent state, with exact 70-deg VJP & central-FD gradient gate
#   Stage 3:  Direct full-vector 3-D fine-grid & DRC polish at z-aligned RESOLUTION=15
#             (exact 3/6/9 Yee cells), 8 iters (beta=32 unconstrained -> beta=64 DRC constrained),
#             warm-started from Stage 2 latent state, ending with multi-threshold {0,1} binary gate
#   Stage 4:  Native RESOLUTION=20 (exact 4/8/12 Yee cells) 3-D binary verification,
#             2-D BEI consistency check, and 6-face 3-D Poynting power audit
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE="${WORKSPACE:-${REPO_ROOT}}"
CONDA_ENV="${CONDA_ENV:-adjdiff}"
PIPELINE_STAMP="${PIPELINE_STAMP:-$(date +%Y%m%d_%H%M%S)}"
FOOTPRINT="${FOOTPRINT:-12x12}"

# 14 uncontended physical cores on the 20-core Xeon w7-3445 avoid HT barrier stalls.
MPI_DIFFUSION="${MPI_DIFFUSION:-4}"
MPI_2D="${MPI_2D:-10}"
MPI_3D="${MPI_3D:-14}"
STAGE1_GPU="${STAGE1_GPU:-2}"
SAMPLE_SEED="${SAMPLE_SEED:-20261217}"
REUSE_EXISTING_DIFFUSION="${REUSE_EXISTING_DIFFUSION:-0}"

STAGE1A_TSR="${STAGE1A_TSR:-100}"
STAGE1A_RES="${STAGE1A_RES:-10}"

STAGE1B_RES="${STAGE1B_RES:-10}"
STAGE1B_ITERS="${STAGE1B_ITERS:-90}"

STAGE2_RES="${STAGE2_RES:-10}"
STAGE2_FWD_RT="${STAGE2_FWD_RT:-95}"
STAGE2_MAX_RT="${STAGE2_MAX_RT:-190}"
STAGE2_ITERS="${STAGE2_ITERS:-30}"
STAGE2_CONSTRAINT_START="${STAGE2_CONSTRAINT_START:-30}"

STAGE3_RES="${STAGE3_RES:-15}"
STAGE3_FWD_RT="${STAGE3_FWD_RT:-95}"
STAGE3_MAX_RT="${STAGE3_MAX_RT:-190}"
STAGE3_ITERS="${STAGE3_ITERS:-8}"
STAGE3_CONSTRAINT_START="${STAGE3_CONSTRAINT_START:-4}"

STAGE4_RES="${STAGE4_RES:-20}"
STAGE4_MAX_RT="${STAGE4_MAX_RT:-160}"
STAGE4_AUDIT_RES="${STAGE4_AUDIT_RES:-15}"
STAGE4_AUDIT_RT="${STAGE4_AUDIT_RT:-80}"

FILTER_RADIUS_UM="${FILTER_RADIUS_UM:-0.40}"
PBS_CROSS_WEIGHT="${PBS_CROSS_WEIGHT:-1.2}"
OPT_SOURCE_WIDTH="${OPT_SOURCE_WIDTH:-0.8}"
OPT_DECAY_BY="${OPT_DECAY_BY:-1e-11}"
OPT_SUBPIXEL_TOL="${OPT_SUBPIXEL_TOL:-0.01}"
OPT_SUBPIXEL_MAXEVAL="${OPT_SUBPIXEL_MAXEVAL:-1000}"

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
    IMG_SIZE=128
else
    PLATFORM_2D=tfln_xcut_zprop_600_pbs_2d_6x6
    PLATFORM_3D=tfln_xcut_zprop_600_pbs_3d_6x6
    IMG_SIZE=64
fi

PIPELINE_DIR="${WORKSPACE}/logs/pipelines/pbs_zprop600_${FOOTPRINT}_2d_to_3d_${PIPELINE_STAMP}"
mkdir -p "${PIPELINE_DIR}" "${WORKSPACE}/logs/pipelines"
ln -sfn "${PIPELINE_DIR}" "${WORKSPACE}/logs/pipelines/latest_pbs_zprop600_${FOOTPRINT}_2d_to_3d"

cd "${WORKSPACE}"

# --- Stage 1a: Fresh 2D AdjointDiffusion seed + protected-taper wide MMI initializer ---
printf 'running-stage1a-diffusion-and-init\n' > "${PIPELINE_DIR}/status.txt"
DIFFUSION_SEED_NPZ="${DIFFUSION_SEED_NPZ:-}"
if [[ -z "${DIFFUSION_SEED_NPZ}" && "${REUSE_EXISTING_DIFFUSION}" == "1" ]]; then
    DIFFUSION_SEED_NPZ=$(find "${WORKSPACE}/logs/sim-guided" \
        -path "*/pbs_${PLATFORM_2D}_*class=2*" \
        -name "best_structure.npz" \
        -type f \
        -printf "%T@ %p\n" 2>/dev/null \
        | sort -nr \
        | awk 'NR == 1 {sub(/^[^ ]+ /, ""); print}')
fi
if [[ -z "${DIFFUSION_SEED_NPZ}" ]]; then
    s1_stamp="pbs_zprop600_${FOOTPRINT}_2d_stage1_c2_seed${SAMPLE_SEED}_${PIPELINE_STAMP}"
    s1_dir="${WORKSPACE}/logs/sim-guided/pbs_${PLATFORM_2D}_img=${IMG_SIZE}_tsr=${STAGE1A_TSR}_class=2_eta=1.0_${s1_stamp}"
    SOLVER_KIND=2d FOOTPRINT="${FOOTPRINT}" \
    MANUAL_CLASS_LIST=2 TSR_LIST="${STAGE1A_TSR}" SAMPLING_MAX_NEW_STEPS="${STAGE1A_TSR}" \
    RESOLUTION="${STAGE1A_RES}" \
    CUDA_VISIBLE_DEVICES="${STAGE1_GPU}" GPU_ID=0 MPI_PROCS="${MPI_DIFFUSION}" \
    SAMPLE_SEED="${SAMPLE_SEED}" RUN_STAMP="${s1_stamp}" \
    PBS_SOURCE_WIDTH="${OPT_SOURCE_WIDTH}" \
    PBS_FORWARD_MAX_RUN_TIME="${STAGE2_FWD_RT}" \
    PBS_MAX_RUN_TIME="${STAGE2_MAX_RT}" \
    PBS_DECAY_BY="${OPT_DECAY_BY}" \
    PBS_SUBPIXEL_TOL="${OPT_SUBPIXEL_TOL}" \
    PBS_SUBPIXEL_MAXEVAL="${OPT_SUBPIXEL_MAXEVAL}" \
    PBS_OBJECTIVE=paper_minimax PBS_CROSS_WEIGHT="${PBS_CROSS_WEIGHT}" \
    PBS_PAPER_TARGET_ERROR_SCALE=0.5 PBS_PAPER_CROSSTALK_SCALE=0.15 \
    PBS_PAPER_SMOOTHMAX_TAU=0.10 PBS_PAPER_SUM_WEIGHT=0.25 \
    PBS_BAND_WAVELENGTHS_UM="1.51,1.55,1.59" PBS_GRAD_BLUR_SIGMA_PX="1.2" \
        bash "${WORKSPACE}/launchers/pbs/run_tfln_xcut_600_pbs_100step.sh" \
        > "${PIPELINE_DIR}/stage1_diffusion_seed.log" 2>&1
    DIFFUSION_SEED_NPZ="${s1_dir}/best_structure.npz"
fi
if [[ ! -f "${DIFFUSION_SEED_NPZ}" ]]; then
    printf 'failed-stage1a-no-diffusion-seed\n' > "${PIPELINE_DIR}/status.txt"
    exit 1
fi
printf '%s\n' "${DIFFUSION_SEED_NPZ}" > "${PIPELINE_DIR}/stage1_diffusion_seed_npz.txt"

INIT_NPZ="${PIPELINE_DIR}/connected_3d_init.npz"
env PYTHONPATH="${WORKSPACE}" LD_LIBRARY_PATH="${ENV_LD}" \
    "${PY_BIN}" -u "${WORKSPACE}/scripts/pbs/make_connected_pbs_init.py" \
    --out-npz "${INIT_NPZ}" \
    --platform "${PLATFORM_3D}" \
    --diffusion-npz "${DIFFUSION_SEED_NPZ}" \
    > "${PIPELINE_DIR}/stage1a_connected_init.log" 2>&1

# --- Stage 1b: Fast 2D BEI paper_minimax refinement (90 iters, beta: 2 -> 4 -> 8) ---
printf 'running-stage1b-2d-warmup\n' > "${PIPELINE_DIR}/status.txt"
STAGE1B_DIR="${PIPELINE_DIR}/stage1b_2d_warmup"
printf '%s\n' "${STAGE1B_DIR}" > "${PIPELINE_DIR}/stage1b_2d_dir.txt"

env PYTHONPATH="${WORKSPACE}" \
    LD_LIBRARY_PATH="${ENV_LD}" \
    MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}" \
    CUDA_VISIBLE_DEVICES="" \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    RESOLUTION="${STAGE1B_RES}" \
    PBS_SOURCE_WIDTH="${OPT_SOURCE_WIDTH}" \
    PBS_FORWARD_MAX_RUN_TIME="${STAGE2_FWD_RT}" \
    PBS_MAX_RUN_TIME="${STAGE2_MAX_RT}" \
    PBS_DECAY_BY="${OPT_DECAY_BY}" \
    PBS_SUBPIXEL_TOL="${OPT_SUBPIXEL_TOL}" \
    PBS_SUBPIXEL_MAXEVAL="${OPT_SUBPIXEL_MAXEVAL}" \
    PBS_OBJECTIVE=paper_minimax PBS_CROSS_WEIGHT="${PBS_CROSS_WEIGHT}" \
    PBS_PAPER_TARGET_ERROR_SCALE=0.5 PBS_PAPER_CROSSTALK_SCALE=0.14 \
    PBS_PAPER_SMOOTHMAX_TAU=0.10 PBS_PAPER_SUM_WEIGHT=0.25 \
    PBS_BAND_WAVELENGTHS_UM="" \
    PBS_GRAD_BLUR_SIGMA_PX=0 \
    "${MPI_BIN}" -n "${MPI_2D}" "${PY_BIN}" -u \
    "${WORKSPACE}/scripts/pbs/refine_pbs_two_stage.py" \
    --init-npz "${INIT_NPZ}" \
    --out-dir "${STAGE1B_DIR}" \
    --platform "${PLATFORM_2D}" \
    --iters "${STAGE1B_ITERS}" \
    --constraint-start "${STAGE1B_ITERS}" \
    --filter-radius-um "${FILTER_RADIUS_UM}" \
    --projection-beta-start 2.0 \
    --projection-period 30 \
    --projection-beta-max 8.0 \
    --min-selection-beta 8.0 \
    --lr 0.025 --max-delta 0.030 --beta1 0.65 --eps 0.05 --backoff-drop-tol 0.08 --trust-radius 1.0 \
    > "${PIPELINE_DIR}/stage1b_2d_warmup.log" 2>&1

if [[ ! -f "${STAGE1B_DIR}/refine_state.npz" ]]; then
    printf 'failed-stage1b-no-state\n' > "${PIPELINE_DIR}/status.txt"
    exit 1
fi

# --- Stage 2: Direct full-vector 3D paper_minimax optimization at z-aligned RESOLUTION=10 ---
printf 'running-stage2-3d-res10-opt\n' > "${PIPELINE_DIR}/status.txt"
STAGE2_DIR="${PIPELINE_DIR}/stage2_3d_res10"
printf '%s\n' "${STAGE2_DIR}" > "${PIPELINE_DIR}/stage2_3d_dir.txt"

env PYTHONPATH="${WORKSPACE}" \
    LD_LIBRARY_PATH="${ENV_LD}" \
    MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}" \
    CUDA_VISIBLE_DEVICES="" \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    RESOLUTION="${STAGE2_RES}" \
    PBS_SOURCE_WIDTH="${OPT_SOURCE_WIDTH}" \
    PBS_FORWARD_MAX_RUN_TIME="${STAGE2_FWD_RT}" \
    PBS_MAX_RUN_TIME="${STAGE2_MAX_RT}" \
    PBS_DECAY_BY="${OPT_DECAY_BY}" \
    PBS_SUBPIXEL_TOL="${OPT_SUBPIXEL_TOL}" \
    PBS_SUBPIXEL_MAXEVAL="${OPT_SUBPIXEL_MAXEVAL}" \
    PBS_OBJECTIVE=paper_minimax PBS_CROSS_WEIGHT="${PBS_CROSS_WEIGHT}" \
    PBS_PAPER_TARGET_ERROR_SCALE=0.5 PBS_PAPER_CROSSTALK_SCALE=0.11 \
    PBS_PAPER_SMOOTHMAX_TAU=0.10 PBS_PAPER_SUM_WEIGHT=0.25 \
    PBS_BAND_WAVELENGTHS_UM="" \
    PBS_GRAD_BLUR_SIGMA_PX=0 \
    "${MPI_BIN}" -n "${MPI_3D}" "${PY_BIN}" -u \
    "${WORKSPACE}/scripts/pbs/refine_pbs_two_stage.py" \
    --init-npz "${STAGE1B_DIR}/best_structure.npz" \
    --init-from-latent-state "${STAGE1B_DIR}/refine_state.npz" \
    --out-dir "${STAGE2_DIR}" \
    --platform "${PLATFORM_3D}" \
    --iters "${STAGE2_ITERS}" \
    --constraint-start "${STAGE2_CONSTRAINT_START}" \
    --filter-radius-um "${FILTER_RADIUS_UM}" \
    --projection-beta-start 8.0 \
    --projection-period 10 \
    --projection-beta-max 32.0 \
    --min-selection-beta 16.0 \
    --lr 0.020 --max-delta 0.025 --beta1 0.65 --eps 0.05 --backoff-drop-tol 0.08 --trust-radius 0.65 \
    --check-gradient \
    > "${PIPELINE_DIR}/stage2_3d_res10.log" 2>&1

if [[ ! -f "${STAGE2_DIR}/refine_state.npz" ]]; then
    printf 'failed-stage2-no-state\n' > "${PIPELINE_DIR}/status.txt"
    exit 2
fi

# --- Stage 3: Direct full-vector 3D fine-grid polish & DRC sharpening at z-aligned RESOLUTION=15 ---
printf 'running-stage3-3d-res15-polish\n' > "${PIPELINE_DIR}/status.txt"
STAGE3_DIR="${PIPELINE_DIR}/stage3_3d_res15"
printf '%s\n' "${STAGE3_DIR}" > "${PIPELINE_DIR}/stage3_3d_dir.txt"

env PYTHONPATH="${WORKSPACE}" \
    LD_LIBRARY_PATH="${ENV_LD}" \
    MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}" \
    CUDA_VISIBLE_DEVICES="" \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    RESOLUTION="${STAGE3_RES}" \
    PBS_SOURCE_WIDTH="${OPT_SOURCE_WIDTH}" \
    PBS_FORWARD_MAX_RUN_TIME="${STAGE3_FWD_RT}" \
    PBS_MAX_RUN_TIME="${STAGE3_MAX_RT}" \
    PBS_DECAY_BY="${OPT_DECAY_BY}" \
    PBS_SUBPIXEL_TOL="${OPT_SUBPIXEL_TOL}" \
    PBS_SUBPIXEL_MAXEVAL="${OPT_SUBPIXEL_MAXEVAL}" \
    PBS_OBJECTIVE=paper_minimax PBS_CROSS_WEIGHT="${PBS_CROSS_WEIGHT}" \
    PBS_PAPER_TARGET_ERROR_SCALE=0.5 PBS_PAPER_CROSSTALK_SCALE=0.10 \
    PBS_PAPER_SMOOTHMAX_TAU=0.10 PBS_PAPER_SUM_WEIGHT=0.25 \
    PBS_BAND_WAVELENGTHS_UM="" \
    PBS_GRAD_BLUR_SIGMA_PX=0 \
    "${MPI_BIN}" -n "${MPI_3D}" "${PY_BIN}" -u \
    "${WORKSPACE}/scripts/pbs/refine_pbs_two_stage.py" \
    --init-npz "${STAGE2_DIR}/best_structure.npz" \
    --init-from-latent-state "${STAGE2_DIR}/refine_state.npz" \
    --out-dir "${STAGE3_DIR}" \
    --platform "${PLATFORM_3D}" \
    --iters "${STAGE3_ITERS}" \
    --constraint-start "${STAGE3_CONSTRAINT_START}" \
    --filter-radius-um "${FILTER_RADIUS_UM}" \
    --projection-beta-start 32.0 \
    --projection-period 4 \
    --projection-beta-max 64.0 \
    --min-selection-beta 32.0 \
    --lr 0.010 --max-delta 0.014 --beta1 0.50 --eps 0.05 --backoff-drop-tol 0.03 --trust-radius 0.30 --constraint-weight 0.20 \
    > "${PIPELINE_DIR}/stage3_3d_res15.log" 2>&1

if [[ ! -f "${STAGE3_DIR}/best_structure_bin.npz" ]]; then
    printf 'failed-stage3-no-best\n' > "${PIPELINE_DIR}/status.txt"
    exit 3
fi

# --- Stage 4: Final native RESOLUTION=20 3D verification + 2D check + 6-face power audit ---
printf 'running-stage4-final-res20-audit\n' > "${PIPELINE_DIR}/status.txt"
FINAL_BIN_NPZ="${STAGE3_DIR}/best_structure_bin.npz"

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
    > "${PIPELINE_DIR}/stage4_final_3d_res20_forward.log" 2>&1

env PYTHONPATH="${WORKSPACE}" \
    LD_LIBRARY_PATH="${ENV_LD}" \
    MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}" \
    CUDA_VISIBLE_DEVICES="" \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PBS_MAX_RUN_TIME="${STAGE4_MAX_RT}" \
    PBS_OBJECTIVE=paper_minimax PBS_CROSS_WEIGHT="${PBS_CROSS_WEIGHT}" \
    PBS_PAPER_TARGET_ERROR_SCALE=0.5 PBS_PAPER_CROSSTALK_SCALE=0.10 \
    PBS_PAPER_SMOOTHMAX_TAU=0.10 PBS_PAPER_SUM_WEIGHT=0.25 \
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
" > "${PIPELINE_DIR}/stage4_final_2d_forward.log" 2>&1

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
        --output "${PIPELINE_DIR}/stage4_power_audit_${POL}.json" \
        > "${PIPELINE_DIR}/stage4_power_audit_${POL}.log" 2>&1
done

printf 'completed\n' > "${PIPELINE_DIR}/status.txt"
