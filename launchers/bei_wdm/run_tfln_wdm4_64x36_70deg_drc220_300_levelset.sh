#!/usr/bin/env bash
# End-to-end 3D top-face level-set edge optimization + broadband polish + GDSII
# export for the 64x36 um 4-channel X-cut TFLN WDM (300/150/150 nm, 70-deg
# sidewall, 1530 / 1550 / 1570 / 1590 nm, DRC line>=220 nm gap>=300 nm).
#
# Usage:
#   GPU_ID=2 bash launchers/bei_wdm/run_tfln_wdm4_64x36_70deg_drc220_300_levelset.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MEEP_ENV="${MEEP_ENV:-/home/zhangqiling/miniconda3/envs/adjdiff}"
PY_BIN="${MEEP_ENV}/bin/python"
GDS_PY_BIN="${GDS_PY_BIN:-/home/zhangqiling/miniconda3/envs/robotics-agent-asic/bin/python}"
GPU_ID="${GPU_ID:-2}"
RESOLUTION="${RESOLUTION:-10}"
MAX_RUN_TIME="${MAX_RUN_TIME:-300}"
CROSS_WEIGHT="${CROSS_WEIGHT:-5.0}"
STAGE1_STEPS="${STAGE1_STEPS:-25}"
STAGE2_STEPS="${STAGE2_STEPS:-6}"
INITIAL_STEP_NM="${INITIAL_STEP_NM:-25}"
MAX_STEP_NM="${MAX_STEP_NM:-40}"
MAX_DISPLACEMENT_NM="${MAX_DISPLACEMENT_NM:-150}"
MIN_LINE_NM="${MIN_LINE_NM:-220}"
MIN_GAP_NM="${MIN_GAP_NM:-300}"
DRC_MARGIN_NM="${DRC_MARGIN_NM:-35}"
DRC_RETENTION_FLOOR_PCT="${DRC_RETENTION_FLOOR_PCT:-99.50}"
DRC_RETENTION_DROP_TOL_PCT="${DRC_RETENTION_DROP_TOL_PCT:-0.15}"
SKIP_GRAD_CHECK="${SKIP_GRAD_CHECK:-0}"
REUSE_GRAD_CHECK_JSON="${REUSE_GRAD_CHECK_JSON:-}"
RESUME="${RESUME:-0}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
INIT_NPZ="${INIT_NPZ:-${REPO_ROOT}/results/wdm4_64x36_top70_drc220_300/wdm4_64x36_top70_drc220_300_trimmed.npz}"
RUN_DIR="${RUN_DIR:-${REPO_ROOT}/reports/wdm4_64x36_70deg_drc220_300_levelset_${STAMP}}"
STAGE1_DIR="${RUN_DIR}/stage1_4freq"
STAGE2_DIR="${RUN_DIR}/stage2_12freq_polish"
GDS_DIR="${RUN_DIR}/gds_export"
RESULTS_DIR="${RESULTS_DIR:-${REPO_ROOT}/results/wdm4_64x36_top70_drc220_300/meep3d_levelset_opt}"

if [[ ! -f "${INIT_NPZ}" ]]; then
    echo "ERROR: initial trimmed SDF not found: ${INIT_NPZ}" >&2
    exit 1
fi

mkdir -p "${STAGE1_DIR}" "${STAGE2_DIR}" "${GDS_DIR}" "${RESULTS_DIR}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export MEEP_BACKEND=cuda
export MEEP_ALLOW_CPU_FALLBACK=0
export MEEP_PRECISION="${MEEP_PRECISION:-single}"
export PBS_SUBPIXEL_TOL="${PBS_SUBPIXEL_TOL:-0.01}"
export PBS_SUBPIXEL_MAXEVAL="${PBS_SUBPIXEL_MAXEVAL:-1000}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-codex}"
export PYTHONPATH="${REPO_ROOT}"
export LD_LIBRARY_PATH="${MEEP_ENV}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

cd "${REPO_ROOT}"
echo "=== [config] GPU_ID=${GPU_ID} RES=${RESOLUTION} RT=${MAX_RUN_TIME} S1=${STAGE1_STEPS} S2=${STAGE2_STEPS} MAX_DISP_NM=${MAX_DISPLACEMENT_NM} DRC=${MIN_LINE_NM}/${MIN_GAP_NM}nm ==="
echo "=== [paths] RUN_DIR=${RUN_DIR} RESULTS_DIR=${RESULTS_DIR} ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv || true

STAGE1_DONE=0
if [[ "${RESUME}" == "1" && -f "${STAGE1_DIR}/status.json" ]]; then
    S1_STATUS="$("${PY_BIN}" -c "import json; print(json.load(open('${STAGE1_DIR}/status.json')).get('status', ''))" 2>/dev/null || echo "")"
    if [[ "${S1_STATUS}" == "completed" || "${S1_STATUS}" == "stopped_no_safe_improvement" ]]; then
        STAGE1_DONE=1
    fi
fi

STAGE1_EXTRA_ARGS=()
if [[ -n "${REUSE_GRAD_CHECK_JSON}" && -f "${REUSE_GRAD_CHECK_JSON}" ]]; then
    cp -f "${REUSE_GRAD_CHECK_JSON}" "${STAGE1_DIR}/gradient_check.json"
    STAGE1_EXTRA_ARGS+=(--skip-grad-check)
elif [[ "${SKIP_GRAD_CHECK}" == "1" ]]; then
    STAGE1_EXTRA_ARGS+=(--skip-grad-check)
fi
if [[ "${RESUME}" == "1" ]]; then
    STAGE1_EXTRA_ARGS+=(--resume)
fi

if [[ "${STAGE1_DONE}" == "1" ]]; then
    echo "=== [Stage 1] already finished (status=${S1_STATUS}), skipping ==="
else
    echo "=== [Stage 1] 64x36 4-ch 3D level-set edge opt (4-freq, 70deg, ${MIN_LINE_NM}/${MIN_GAP_NM} DRC guard, margin=${DRC_MARGIN_NM}nm, RESUME=${RESUME}) ==="
    "${PY_BIN}" -u scripts/wdm/refine_wdm4_3d_levelset.py \
        --npz "${INIT_NPZ}" \
        --out-dir "${STAGE1_DIR}" \
        --physical-gpu "${GPU_ID}" \
        --resolution "${RESOLUTION}" \
        --max-run-time "${MAX_RUN_TIME}" \
        --band-half-nm 0.0 \
        --cross-weight "${CROSS_WEIGHT}" \
        --steps "${STAGE1_STEPS}" \
        --initial-step-nm "${INITIAL_STEP_NM}" \
        --max-step-nm "${MAX_STEP_NM}" \
        --max-displacement-nm "${MAX_DISPLACEMENT_NM}" \
        --min-line-nm "${MIN_LINE_NM}" \
        --min-gap-nm "${MIN_GAP_NM}" \
        --drc-margin-nm "${DRC_MARGIN_NM}" \
        --drc-retention-floor-pct "${DRC_RETENTION_FLOOR_PCT}" \
        --drc-retention-drop-tol-pct "${DRC_RETENTION_DROP_TOL_PCT}" \
        "${STAGE1_EXTRA_ARGS[@]}"
fi

if [[ ! -f "${STAGE1_DIR}/best.npz" ]]; then
    echo "ERROR: Stage 1 produced no best.npz; aborting." >&2
    exit 1
fi
S1_ACCEPTED="$("${PY_BIN}" -c "import json; print(int(json.load(open('${STAGE1_DIR}/status.json')).get('accepted_steps', 0)))")"
if [[ "${S1_ACCEPTED}" -le 0 ]]; then
    echo "ERROR: Stage 1 accepted 0 steps; aborting before Stage 2 polish." >&2
    exit 3
fi

STAGE2_EXTRA_ARGS=()
if [[ "${RESUME}" == "1" ]]; then
    STAGE2_EXTRA_ARGS+=(--resume)
fi

echo "=== [Stage 2] Broadband (+/-2 nm, 12-freq) polish + 37-wl sweep ==="
WINNER_DIR="${STAGE1_DIR}"
if [[ "${STAGE2_STEPS}" -gt 0 ]]; then
    "${PY_BIN}" -u scripts/wdm/refine_wdm4_3d_levelset.py \
        --npz "${INIT_NPZ}" \
        --init-delta-npz "${STAGE1_DIR}/best.npz" \
        --out-dir "${STAGE2_DIR}" \
        --physical-gpu "${GPU_ID}" \
        --resolution "${RESOLUTION}" \
        --max-run-time "${MAX_RUN_TIME}" \
        --band-half-nm 2.0 \
        --cross-weight "${CROSS_WEIGHT}" \
        --steps "${STAGE2_STEPS}" \
        --initial-step-nm 15 \
        --max-step-nm 25 \
        --max-displacement-nm "${MAX_DISPLACEMENT_NM}" \
        --min-line-nm "${MIN_LINE_NM}" \
        --min-gap-nm "${MIN_GAP_NM}" \
        --drc-margin-nm "${DRC_MARGIN_NM}" \
        --drc-retention-floor-pct "${DRC_RETENTION_FLOOR_PCT}" \
        --drc-retention-drop-tol-pct "${DRC_RETENTION_DROP_TOL_PCT}" \
        --skip-grad-check \
        --final-sweep \
        "${STAGE2_EXTRA_ARGS[@]}"
    if [[ -f "${STAGE2_DIR}/best.npz" && -f "${STAGE2_DIR}/broadband_eval.json" ]]; then
        WINNER_DIR="${STAGE2_DIR}"
    fi
else
    "${PY_BIN}" -u scripts/wdm/refine_wdm4_3d_levelset.py \
        --npz "${INIT_NPZ}" \
        --init-delta-npz "${STAGE1_DIR}/best.npz" \
        --out-dir "${STAGE2_DIR}" \
        --physical-gpu "${GPU_ID}" \
        --resolution "${RESOLUTION}" \
        --max-run-time "${MAX_RUN_TIME}" \
        --eval-sweep-only
fi

echo "=== [Stage 3] Export hole-free GDSII + 25 nm 220/300 nm DRC report ==="
"${GDS_PY_BIN}" -u scripts/wdm/export_wdm4_levelset_gds.py \
    --npz "${WINNER_DIR}/best.npz" \
    --out-dir "${GDS_DIR}" \
    --min-line-nm "${MIN_LINE_NM}" \
    --min-gap-nm "${MIN_GAP_NM}" \
    | tee "${GDS_DIR}/gds_export_summary.json"

for f in best.npz best.json baseline.json gradient_check.json history.json status.json config.json; do
    if [[ -f "${STAGE1_DIR}/${f}" ]]; then
        cp -f "${STAGE1_DIR}/${f}" "${RESULTS_DIR}/stage1_${f}"
    fi
done
for f in best.npz best.json history.json status.json broadband_eval.json broadband_spectrum_data.npz wdm4_spectrum_meep.png; do
    if [[ -f "${STAGE2_DIR}/${f}" ]]; then
        cp -f "${STAGE2_DIR}/${f}" "${RESULTS_DIR}/${f}"
    fi
done
for f in wdm4_64x36_top70_drc220_300_optimized.gds drc_report.json gds_preview.png gds_export_summary.json; do
    if [[ -f "${GDS_DIR}/${f}" ]]; then
        cp -f "${GDS_DIR}/${f}" "${RESULTS_DIR}/${f}"
    fi
done
echo "=== COMPLETED: ${RESULTS_DIR} ($(date -Iseconds)) ==="
