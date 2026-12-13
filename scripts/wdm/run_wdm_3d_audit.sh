#!/usr/bin/env bash
# Unified 3D WDM power audit launcher (consolidates run_bei12x16_v3_validation.sh
# and run_corrected_sidewall_audits.sh).
#
# Usage:
#   bash scripts/wdm/run_wdm_3d_audit.sh                         # batch audit top12x16, top12x24, top12x12
#   bash scripts/wdm/run_wdm_3d_audit.sh --single <run_dir> [platform] [report_prefix]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

CONDA_ENV="${CONDA_ENV:-adjdiff}"
RESOLUTION="${RESOLUTION:-20}"
MAX_RUN_TIME="${MAX_RUN_TIME:-120}"

run_audit_cmd() {
    local mpi_procs="$1"
    shift
    if command -v conda >/dev/null 2>&1 && [[ -n "${CONDA_ENV}" ]]; then
        conda run --no-capture-output -n "${CONDA_ENV}" mpiexec -n "${mpi_procs}" python -u scripts/wdm/audit_wdm_power.py "$@"
    else
        mpiexec -n "${mpi_procs}" python -u scripts/wdm/audit_wdm_power.py "$@"
    fi
}

stamp="$(date +%Y%m%d_%H%M%S)"

if [[ "${1:-}" == "--single" ]]; then
    source_dir="${2:?Usage: $0 --single <source_run_dir> [platform] [report_prefix]}"
    platform="${3:-tfln_xcut_300_150_wdm_top12x16_128x192_1310_1550_63_3d}"
    prefix="${4:-bei_3d_audit}"
    mpi_procs="${MPI_PROCS:-32}"
    if [[ -f "${source_dir}/log.txt" ]]; then
        grep -q '^sampling complete$' "${source_dir}/log.txt"
    fi
    report="reports/${prefix}_mpi${mpi_procs}_${stamp}"
    mkdir -p "${report}"
    echo "3D validation output: ${report}"
    run_audit_cmd "${mpi_procs}" \
        --npz "${source_dir}/best_structure_bin.npz" \
        --platform "${platform}" \
        --wavelengths 1.31 1.55 --polarization TE --resolution "${RESOLUTION}" \
        --max-bands 1 --source-width-fraction 0.8 --maximum-run-time "${MAX_RUN_TIME}" \
        --output "${report}/result.json" > "${report}/run.log" 2>&1
else
    mpi_procs="${MPI_PROCS:-16}"
    for spec in '12x16 128x192' '12x24 128x256' '12x12 128'; do
        read -r size grid <<< "${spec}"
        candidates=(logs/sim-guided/wdm_tfln_xcut_bei_300_150_wdm_top${size}_${grid}_1310_1550_*/*best_structure_bin.npz)
        if [[ ${#candidates[@]} -lt 1 || ! -f "${candidates[0]}" ]]; then
            echo "SKIP ${size}: no matching best_structure_bin.npz found" >&2
            continue
        fi
        report="reports/bei_top${size}_diff100_3d_sidewall_v2_${stamp}"
        mkdir -p "${report}"
        run_audit_cmd "${mpi_procs}" \
            --npz "${candidates[0]}" \
            --platform "tfln_xcut_300_150_wdm_top${size}_${grid}_1310_1550_63_3d" \
            --wavelengths 1.31 1.55 --polarization TE --resolution "${RESOLUTION}" \
            --max-bands 1 --source-width-fraction 0.8 --maximum-run-time "${MAX_RUN_TIME}" \
            --output "${report}/result.json" > "${report}/run.log" 2>&1 &
        echo "${size} pid=$! report=${report}"
    done
    wait
fi
