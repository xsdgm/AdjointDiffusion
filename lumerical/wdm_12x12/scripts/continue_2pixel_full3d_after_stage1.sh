#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WDM_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORK_DIR="${WORK_DIR:-${WDM_ROOT}/two_pixel_full3d_adjoint}"
STATUS_FILE="${WORK_DIR}/status.txt"
NEXT_PARAMS="${WORK_DIR}/next_candidate_params.npz"
MASK_PATH="${MASK_PATH:-${WDM_ROOT}/data/best_structure_bin_2pixel_cleaned.npz}"

if [[ -n "${LUMERICAL_PYTHON:-}" ]]; then
    PY_BIN="${LUMERICAL_PYTHON}"
elif [[ -n "${LUMERICAL_ROOT:-}" && -x "${LUMERICAL_ROOT}/python-3.9.9-embed-amd64/python.exe" ]]; then
    PY_BIN="${LUMERICAL_ROOT}/python-3.9.9-embed-amd64/python.exe"
else
    PY_BIN="${PYTHON:-python3}"
fi

while true; do
    state="$(tr -d '\r\n' < "${STATUS_FILE}" 2>/dev/null || true)"
    if [[ "${state}" == "completed" && -f "${NEXT_PARAMS}" ]]; then
        break
    fi
    if [[ "${state}" == "failed" ]]; then
        echo "stage 1 failed; continuation not started" >&2
        exit 1
    fi
    sleep 30
done

exec "${PY_BIN}" "${SCRIPT_DIR}/full3d_adjoint_edge_opt.py" \
    --max-iter "${MAX_ITER:-25}" \
    --initial-params "${NEXT_PARAMS}" \
    --mask "${MASK_PATH}" \
    --output-dir "${WORK_DIR}" \
    --growth-only \
    --skip-gradient-check "$@"
