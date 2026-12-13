#!/usr/bin/env python3
"""Confirm the lever: run Meep TE with subpixel averaging OFF (hard edges, like
Lumerical's importbinary2). If TE now routes DOWN, the discrepancy is the
subpixel edge smoothing."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import meep as mp
import meep.adjoint as mpa
from guided_diffusion.pbs_builder import build_pbs_simulation, build_pbs_ports, get_ridge_center_z
from guided_diffusion.pbs_platform import get_pbs_platform_config
import autograd.numpy as npa

RUN_DIR = Path("logs/sim-guided/pbs_tfln_topo_img=64_tsr=50_class=0_eta=1_fixed_20260620_174424")
EPS=1e-12

def main(pol="TE"):
    mp.verbosity(0)
    arr=np.squeeze(np.load(RUN_DIR/"best_structure_bin.npz")["arr_0"]).astype(float)
    binary=(arr>127).astype(float)
    cfg=get_pbs_platform_config("tfln_topo"); fcen=1/1.55
    sd=build_pbs_simulation(mp,mpa,binary,pol,platform="tfln_topo",fcen=fcen)
    sim=sd["sim"]
    sim.eps_averaging=False          # <-- HARD edges (no subpixel smoothing)
    sim.force_complex_fields=False
    # measure top/bottom via eigenmode coefficients (same as ground truth)
    ps,pt,pb=build_pbs_ports(mp,mpa,sim,cfg,sd["parity"],sd["pol"],fcen)
    def J_top(s,t,b): return npa.abs(t/(s+EPS))**2
    def J_bot(s,t,b): return npa.abs(b/(s+EPS))**2
    opt=mpa.OptimizationProblem(simulation=sim,objective_functions=[J_top,J_bot],
        objective_arguments=[ps,pt,pb],design_regions=[sd["design_region"]],
        fcen=fcen,df=0,nf=1,decay_by=1e-3,maximum_run_time=200)
    opt.update_design([sd["flattened_weights"]])
    fom,_=opt([sd["flattened_weights"]],need_gradient=False)
    top=float(np.asarray(fom[0]).item()); bot=float(np.asarray(fom[1]).item())
    print(f"[Meep NO-AVG {pol}] top(+y)={top:.4f} bottom(-y)={bot:.4f}", flush=True)

if __name__=="__main__":
    main("TE")
