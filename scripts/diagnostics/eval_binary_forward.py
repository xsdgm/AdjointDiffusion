#!/usr/bin/env python3
"""Forward-only Meep eval of the BINARIZED best_structure mask on the tfln platform.

Purpose: the Lumerical port evaluates the >127-binarized structure (0.7697
input-normalized splitter FOM); the original Meep score (0.840) was on the
continuous grayscale weights. This run scores the binarized mask in Meep with
the exact splitter_sim objective so the grayscale-vs-binary contribution can be
separated from solver differences.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import meep as mp
import meep.adjoint as mpa
import autograd.numpy as npa

from guided_diffusion.pbs_builder import build_pbs_ports, build_pbs_simulation
from guided_diffusion.pbs_platform import get_pbs_platform_config

RUN_DIR = Path(
    "logs/sim-guided/splitter_tfln_img=64_tsr=100_class=0_eta=1_splitter100_20260602_120555"
)
EPS = 1e-12


def log(msg):
    print(f"[eval_binary_forward] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def main():
    mp.verbosity(0)
    with np.load(RUN_DIR / "best_structure.npz") as data:
        arr = np.squeeze(data[data.files[0]]).astype(float)
    binary = (arr > 127).astype(float)
    log(f"mask loaded: solid fraction {binary.mean():.4f}")

    fcen = 1 / 1.55
    t0 = time.time()
    sim_data = build_pbs_simulation(mp, mpa, binary, "TE", platform="tfln", fcen=fcen)
    log(f"sim built in {time.time() - t0:.1f}s")

    cfg = get_pbs_platform_config("tfln")
    port_source, port_top, port_bottom = build_pbs_ports(
        mp, mpa, sim_data["sim"], cfg, sim_data["parity"], sim_data["pol"], sim_data["fcen"]
    )

    def J_top(source_coef, top_coef, bottom_coef):
        return npa.abs(top_coef / (source_coef + EPS)) ** 2

    def J_bottom(source_coef, top_coef, bottom_coef):
        return npa.abs(bottom_coef / (source_coef + EPS)) ** 2

    opt = mpa.OptimizationProblem(
        simulation=sim_data["sim"],
        objective_functions=[J_top, J_bottom],
        objective_arguments=[port_source, port_top, port_bottom],
        design_regions=[sim_data["design_region"]],
        fcen=fcen,
        df=0,
        nf=1,
        decay_by=1e-3,
        maximum_run_time=60,
    )
    opt.update_design([sim_data["flattened_weights"]])

    log("forward run starting")
    t0 = time.time()
    fom, _ = opt([sim_data["flattened_weights"]], need_gradient=False)
    elapsed = time.time() - t0
    top = float(np.asarray(fom[0]).item())
    bottom = float(np.asarray(fom[1]).item())
    total = top + bottom
    splitter = 4.0 * top * bottom / max(total, EPS)
    result = {
        "mask": "best_structure.npz binarized at >127",
        "top": top,
        "bottom": bottom,
        "total": total,
        "splitter_fom": splitter,
        "grayscale_reference_fom": 0.840102015741,
        "lumerical_binary_fom": 0.7697052470718279,
        "forward_seconds": elapsed,
    }
    log("RESULT " + json.dumps(result))
    (RUN_DIR / "eval_binary_forward_result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
