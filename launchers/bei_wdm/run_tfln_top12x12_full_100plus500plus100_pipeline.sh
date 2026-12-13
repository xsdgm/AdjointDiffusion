#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE="${WORKSPACE:-${REPO_ROOT}}"
PIPELINE_STAMP="${PIPELINE_STAMP:-$(date +%Y%m%d_%H%M%S)}"
DIFFUSION_STAMP="top12x12_bei_1310_1550_diff100_seed20260906_${PIPELINE_STAMP}"
PLATFORM=tfln_xcut_bei_300_150_wdm_top12x12_128_1310_1550
DIFFUSION_DIR="${WORKSPACE}/logs/sim-guided/wdm_${PLATFORM}_img=128_tsr=100_class=0_eta=0.5_${DIFFUSION_STAMP}"
REFINE_DIR="${WORKSPACE}/logs/refine/wdm_top12x12_1310_1550_bei_paper_500plus100_from_diffusion_best_${PIPELINE_STAMP}"
PIPELINE_DIR="${WORKSPACE}/logs/pipelines/top12x12_100plus500plus100_${PIPELINE_STAMP}"
mkdir -p "${PIPELINE_DIR}" "${WORKSPACE}/logs/pipelines"
ln -sfn "${PIPELINE_DIR}" "${WORKSPACE}/logs/pipelines/latest_top12x12_100plus500plus100"

printf '%s\n' "${DIFFUSION_DIR}" > "${PIPELINE_DIR}/diffusion_dir.txt"
printf '%s\n' "${REFINE_DIR}" > "${PIPELINE_DIR}/refine_dir.txt"
printf 'running-diffusion\n' > "${PIPELINE_DIR}/status.txt"

cd "${WORKSPACE}"
REFERENCE_PLANE=top OBJECTIVE_PRESET=paper_minimax \
RUN_STAMP="${DIFFUSION_STAMP}" SAMPLE_SEED=20260906 \
    bash "${WORKSPACE}/launchers/bei_wdm/run_tfln_xcut_bei_wdm_12x12_100step.sh" \
    > "${PIPELINE_DIR}/diffusion_launcher.out" 2>&1

if [[ ! -f "${DIFFUSION_DIR}/best_structure.npz" ]]; then
    printf 'failed-no-diffusion-best\n' > "${PIPELINE_DIR}/status.txt"
    exit 2
fi

printf 'running-adjoint-unconstrained\n' > "${PIPELINE_DIR}/status.txt"
SOURCE_RUN="${DIFFUSION_DIR}" INIT_NPZ="${DIFFUSION_DIR}/best_structure.npz" \
PLATFORM="${PLATFORM}" PARAMETER_REFERENCE_PLANE=top \
OUT_DIR="${REFINE_DIR}" RUN_STAMP="${PIPELINE_STAMP}" \
ITERS=600 CONSTRAINT_START=500 MPI_PROCS=1 \
    bash "${WORKSPACE}/launchers/bei_wdm/run_tfln_xcut_bei_wdm_12x12_paper_two_stage_refine.sh" \
    > "${PIPELINE_DIR}/refine_launcher.out" 2>&1

printf 'completed\n' > "${PIPELINE_DIR}/status.txt"
