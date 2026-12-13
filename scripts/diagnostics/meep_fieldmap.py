#!/usr/bin/env python3
"""Dump Meep's |E|^2 xy field map (ridge plane) for TE input, to compare directly
against the Lumerical field map (same device)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import meep as mp
import meep.adjoint as mpa
from guided_diffusion.pbs_builder import build_pbs_simulation, get_ridge_center_z
from guided_diffusion.pbs_platform import get_pbs_platform_config

RUN_DIR = Path("logs/sim-guided/pbs_tfln_topo_img=64_tsr=50_class=0_eta=1_fixed_20260620_174424")

def main(pol="TE"):
    mp.verbosity(0)
    arr = np.squeeze(np.load(RUN_DIR/"best_structure_bin.npz")["arr_0"]).astype(float)
    binary = (arr>127).astype(float)
    cfg = get_pbs_platform_config("tfln_topo")
    fcen = 1/1.55
    sim_data = build_pbs_simulation(mp, mpa, binary, pol, platform="tfln_topo", fcen=fcen)
    sim = sim_data["sim"]
    zc = get_ridge_center_z(cfg)
    # DFT field monitor over the xy plane at ridge center
    mon = sim.add_dft_fields([mp.Ex, mp.Ey, mp.Ez], fcen, 0, 1,
                             center=mp.Vector3(0,0,zc),
                             size=mp.Vector3(cfg.cell_size_x, cfg.cell_size_y, 0))
    sim.run(until_after_sources=mp.stop_when_dft_decayed)
    Ex = sim.get_dft_array(mon, mp.Ex, 0)
    Ey = sim.get_dft_array(mon, mp.Ey, 0)
    Ez = sim.get_dft_array(mon, mp.Ez, 0)
    E2 = np.abs(Ex)**2 + np.abs(Ey)**2 + np.abs(Ez)**2
    (x,y,z,w) = sim.get_array_metadata(center=mp.Vector3(0,0,zc),
                                       size=mp.Vector3(cfg.cell_size_x, cfg.cell_size_y,0))
    np.savez(RUN_DIR/f"meep_fieldmap_{pol}.npz", E2=np.real(E2),
             x=np.array(x), y=np.array(y))
    # integrate at output plane x=+4
    xa=np.array(x); ya=np.array(y)
    ix=np.argmin(np.abs(xa-4.0)); col=E2[ix,:]
    top=np.real(col[ya>0.3]).sum(); bot=np.real(col[ya<-0.3]).sum()
    print(f"[Meep {pol}] x=+4: |E|^2 top={top:.3e} bot={bot:.3e} top/bot={top/(bot+1e-30):.2f}", flush=True)
    print("saved", f"meep_fieldmap_{pol}.npz")

if __name__=="__main__":
    main("TE")
