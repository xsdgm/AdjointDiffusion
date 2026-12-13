#!/usr/bin/env bash
set -euo pipefail

WORKSPACE=${WORKSPACE:-/home/kylin/AdjointDiffusion}
RUN_STAMP=${RUN_STAMP:-wdm_12x12_xcut_zprop_korean_official_ema25k_class0_fixed_fom_mpi8_10plus90_$(date +%Y%m%d_%H%M%S)}
MPI_PROCS=${MPI_PROCS:-8}
export WORKSPACE RUN_STAMP MPI_PROCS

cd "${WORKSPACE}"

echo "[supervisor] stage=pilot10 stamp=${RUN_STAMP} mpi_procs=${MPI_PROCS}"
SAMPLING_MAX_NEW_STEPS=10 bash "${WORKSPACE}/launchers/legacy_3d/run_tfln_wdm_12x12_64_original_100step.sh"

run_dir=$(find "${WORKSPACE}/logs/sim-guided" -maxdepth 1 -type d \
    -name "*_${RUN_STAMP}" -print -quit)
if [ -z "${run_dir}" ]; then
    echo "ERROR: cannot find run directory for ${RUN_STAMP}" >&2
    exit 1
fi

# Continue only after the first ten steps produced a finite trajectory, finite
# physics diagnostics, and an atomic resume checkpoint at position 9.
conda run --no-capture-output -n adjoint_diffusion_mpi python - "${run_dir}" <<'PY'
import csv
import math
from pathlib import Path
import sys

import torch

run_dir = Path(sys.argv[1])
checkpoint = torch.load(run_dir / "resume_state.pt", map_location="cpu")
if int(checkpoint.get("pos", -1)) != 9:
    raise RuntimeError(f"pilot checkpoint position is not 9: {checkpoint.get('pos')!r}")
if not torch.isfinite(checkpoint["img"]).all():
    raise RuntimeError("pilot checkpoint contains NaN or Inf")

diagnostics_path = run_dir / "intermediate_steps.csv"
with diagnostics_path.open(newline="") as handle:
    rows = list(csv.DictReader(handle))
if len(rows) < 10:
    raise RuntimeError(f"pilot produced only {len(rows)} diagnostic rows")
for row in rows[-10:]:
    for key in ("fom", "adjgrad_norm", "xtgrad_norm", "selection_fom"):
        value = float(row[key])
        if not math.isfinite(value):
            raise RuntimeError(f"non-finite {key} in pilot diagnostics: {value!r}")
print(f"[supervisor] pilot validation passed: {run_dir}")
PY

echo "[supervisor] stage=remaining90 stamp=${RUN_STAMP} mpi_procs=${MPI_PROCS}"
SAMPLING_MAX_NEW_STEPS=90 bash "${WORKSPACE}/launchers/legacy_3d/run_tfln_wdm_12x12_64_original_100step.sh"

conda run --no-capture-output -n adjoint_diffusion_mpi python - "${run_dir}" <<'PY'
from pathlib import Path
import sys
import torch

run_dir = Path(sys.argv[1])
checkpoint = torch.load(run_dir / "resume_state.pt", map_location="cpu")
if int(checkpoint.get("pos", -1)) != 99:
    raise RuntimeError(f"final checkpoint position is not 99: {checkpoint.get('pos')!r}")
if not torch.isfinite(checkpoint["img"]).all():
    raise RuntimeError("final checkpoint contains NaN or Inf")
print(f"[supervisor] completed 100 diffusion positions: {run_dir}")
PY
