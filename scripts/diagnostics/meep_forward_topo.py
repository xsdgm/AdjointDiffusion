#!/usr/bin/env python3
"""Ground-truth Meep forward eval of OUR binarized PBS design on tfln_topo.
Reports |top/src|^2 and |bottom/src|^2 for TE and TM so we can compare the
port routing against the Lumerical rebuild (orientation / solver check)."""
import json, time, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import meep as mp
import meep.adjoint as mpa
import autograd.numpy as npa
from guided_diffusion.pbs_builder import build_pbs_ports, build_pbs_simulation
from guided_diffusion.pbs_platform import get_pbs_platform_config

RUN_DIR = Path("logs/sim-guided/pbs_tfln_topo_img=64_tsr=50_class=0_eta=1_fixed_20260620_174424")
EPS = 1e-12

def run_pol(binary, pol):
    fcen = 1/1.55
    sim_data = build_pbs_simulation(mp, mpa, binary, pol, platform="tfln_topo", fcen=fcen)
    cfg = get_pbs_platform_config("tfln_topo")
    ps, pt, pb = build_pbs_ports(mp, mpa, sim_data["sim"], cfg,
                                 sim_data["parity"], sim_data["pol"], sim_data["fcen"])
    def J_top(s,t,b): return npa.abs(t/(s+EPS))**2
    def J_bot(s,t,b): return npa.abs(b/(s+EPS))**2
    opt = mpa.OptimizationProblem(
        simulation=sim_data["sim"], objective_functions=[J_top, J_bot],
        objective_arguments=[ps, pt, pb], design_regions=[sim_data["design_region"]],
        fcen=fcen, df=0, nf=1, decay_by=1e-3, maximum_run_time=200)
    opt.update_design([sim_data["flattened_weights"]])
    t0=time.time()
    fom,_ = opt([sim_data["flattened_weights"]], need_gradient=False)
    top=float(np.asarray(fom[0]).item()); bot=float(np.asarray(fom[1]).item())
    print(f"[{pol}] top(+y)={top:.4f}  bottom(-y)={bot:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    return {"top": top, "bottom": bot}

def main():
    mp.verbosity(0)
    arr = np.squeeze(np.load(RUN_DIR/"best_structure_bin.npz")["arr_0"]).astype(float)
    binary = (arr>127).astype(float)
    print(f"design fill {binary.mean():.4f}, shape {binary.shape}", flush=True)
    out={}
    for pol in ["TE","TM"]:
        out[pol]=run_pol(binary, pol)
        (RUN_DIR/"meep_forward_topo_result.json").write_text(json.dumps(out, indent=2))
    print("SUMMARY", json.dumps(out))

if __name__=="__main__":
    main()
