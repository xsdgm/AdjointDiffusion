#!/usr/bin/env python3
"""Build the tfln_topo PBS sim (no run) and dump the actual permittivity in the
ridge plane, so we can see exactly how Meep places the 64x64 design in (x,y)
relative to the input (y=0, x<-3) and output (y=+/-1.75, x>+3) ports."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import meep as mp
import meep.adjoint as mpa
from guided_diffusion.pbs_builder import build_pbs_simulation, get_ridge_center_z
from guided_diffusion.pbs_platform import get_pbs_platform_config

RUN_DIR = Path("logs/sim-guided/pbs_tfln_topo_img=64_tsr=50_class=0_eta=1_fixed_20260620_174424")

def main():
    mp.verbosity(0)
    arr = np.squeeze(np.load(RUN_DIR/"best_structure_bin.npz")["arr_0"]).astype(float)
    binary = (arr>127).astype(float)
    cfg = get_pbs_platform_config("tfln_topo")
    sim_data = build_pbs_simulation(mp, mpa, binary, "TE", platform="tfln_topo", fcen=1/1.55)
    sim = sim_data["sim"]
    sim.init_sim()
    zc = get_ridge_center_z(cfg)
    # epsilon over the whole xy cell at ridge center z
    eps = sim.get_array(center=mp.Vector3(0,0,zc),
                        size=mp.Vector3(cfg.cell_size_x, cfg.cell_size_y, 0),
                        component=mp.Dielectric)
    eps = np.real(eps)
    print("eps array shape", eps.shape, "min", eps.min().round(3), "max", eps.max().round(3))
    # Meep get_array returns [x, y] indexing. Save with axis info.
    np.save(RUN_DIR/"meep_eps_ridge_xy.npy", eps)
    # also save design-region-only crop for direct compare to binary
    np.save(RUN_DIR/"meep_design_binary.npy", binary)
    # quick: where is high-eps near the input edge (x just > -3) vs output edge
    nx, ny = eps.shape
    x = np.linspace(-cfg.cell_size_x/2, cfg.cell_size_x/2, nx)
    y = np.linspace(-cfg.cell_size_y/2, cfg.cell_size_y/2, ny)
    def col_at_x(xt):
        i = np.argmin(np.abs(x-xt)); return i
    # input waveguide should show ridge at y~0 for x<-3
    ii = col_at_x(-4.0)
    prof = eps[ii,:]
    yon = y[prof > 2.0]   # LN eps ~ 4.5+, clad ~2.08
    print(f"x=-4.0 (input WG): LN present at y in [{yon.min():.2f},{yon.max():.2f}]" if yon.size else "x=-4 none")
    io = col_at_x(4.0)
    prof2 = eps[io,:]
    yon2 = y[prof2 > 2.0]
    print(f"x=+4.0 (outputs): LN present at y in [{yon2.min():.2f},{yon2.max():.2f}], npts={yon2.size}")
    print("saved meep_eps_ridge_xy.npy", eps.shape)

if __name__=="__main__":
    main()
