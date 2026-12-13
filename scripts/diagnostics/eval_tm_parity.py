#!/usr/bin/env python3
"""Decisive test: does Meep's TM->bottom routing depend on the EVEN_Z parity?

Runs the SAME grayscale best_structure forward in Meep for TM, toggling only the
eigenmode parity used by the source AND the port monitors:
  * Meep default : EVEN_Y + EVEN_Z   (what pbs_sim uses)
  * EVEN_Y only  : drop the z-mirror constraint
  * NO_PARITY    : fully physical mode (what Lumerical uses)

If TM stays on bottom -> routing is physical (problem would be Lumerical).
If TM flips to top    -> the bottom routing is a parity artifact (problem is Meep).
"""

import sys
from pathlib import Path
import numpy as np
import meep as mp
import meep.adjoint as mpa
import autograd.numpy as npa

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from guided_diffusion import pbs_builder
from guided_diffusion.pbs_builder import build_pbs_simulation, build_pbs_ports
from guided_diffusion.pbs_platform import get_pbs_platform_config

RUN = Path("logs/sim-guided/pbs_tfln_topo_img=64_tsr=50_class=0_eta=1_20260616_111053")
EPS = 1e-12
mp.verbosity(0)

with np.load(RUN / "best_structure.npz") as d:
    gray = np.squeeze(d[d.files[0]]).astype(float)
if gray.max() > 1.0:
    gray = gray / 255.0
gray = np.clip(gray, 0.0, 1.0)

cfg = get_pbs_platform_config("tfln_topo")
fcen = 1.0 / 1.55


def J(source_coef, top_coef, bottom_coef):
    return npa.abs(top_coef / (source_coef + EPS)) ** 2


def run_tm(parity_value, label):
    pbs_builder.get_pbs_mode_parity = lambda _mp, _cfg, _pol: parity_value
    try:
        mp.reset_meep()
    except Exception:
        pass
    sim_data = build_pbs_simulation(mp, mpa, gray, "TM", platform="tfln_topo", fcen=fcen)
    sim = sim_data["sim"]
    parity = sim_data["parity"]
    weights = sim_data["flattened_weights"]
    port_source, port_top, port_bottom = build_pbs_ports(
        mp, mpa, sim, cfg, parity, sim_data["pol"], sim_data["fcen"]
    )
    opt = mpa.OptimizationProblem(
        simulation=sim,
        objective_functions=[J],
        objective_arguments=[port_source, port_top, port_bottom],
        design_regions=[sim_data["design_region"]],
        fcen=fcen, df=0, nf=1, maximum_run_time=200,
    )
    opt.update_design([weights])
    opt([weights], need_gradient=False)
    s, t, b = (float(np.abs(np.asarray(c).flatten()[0]))
               for c in opt.get_objective_arguments())
    top = (t / (s + EPS)) ** 2
    bot = (b / (s + EPS)) ** 2
    print(f"[{label}] TM: top={top:.4f}  bottom={bot:.4f}  "
          f"-> {'BOTTOM' if bot > top else 'TOP'}", flush=True)
    return top, bot


print(f"structure solid_frac(gray>0.5)={float((gray>0.5).mean()):.3f}", flush=True)
even_y = getattr(mp, "EVEN_Y", 0)
run_tm(even_y + mp.EVEN_Z, "Meep default EVEN_Y+EVEN_Z")
run_tm(even_y, "EVEN_Y only")
run_tm(mp.NO_PARITY, "NO_PARITY (physical, =Lumerical)")
print("done", flush=True)
