"""
验证修改后的 output_wg_width=1.2µm 下，TM 在输出口是否导模。
"""
import sys, os
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import wandb
wandb.init(mode="disabled")

import meep as mp
import meep.adjoint as mpa

PLATFORM = "tfln_topo"   # resolution=21; now output_wg_width=1.2, output_offset_y=1.5
from guided_diffusion.pbs_platform import get_pbs_platform_config
from guided_diffusion.pbs_builder import (
    build_pbs_simulation, get_transverse_port_layout
)

cfg = get_pbs_platform_config(PLATFORM)
fcen = 1.0 / cfg.wavelength_um
layout = get_transverse_port_layout(cfg)

struct = np.full((64, 64), 0.5)

print(f"Platform: {PLATFORM}  output_wg_width={cfg.output_wg_width}  output_offset_y={cfg.output_offset_y}")
print(f"n_clad={cfg.cladding_index}  fcen={fcen:.6f}")
print()
sys.stdout.flush()

try:
    mp.reset_meep()
except Exception:
    pass

print("Building simulation...")
sys.stdout.flush()
sim_data = build_pbs_simulation(mp, mpa, struct, "TM", platform=PLATFORM, fcen=fcen)
sim = sim_data["sim"]
sim.init_sim()
print("Simulation initialized.\n")
sys.stdout.flush()

monitor_cases = [
    ("SOURCE  input  1.0µm y=0",
     mp.Vector3(cfg.source_x, 0, 0),
     mp.Vector3(0, cfg.source_span_y, cfg.source_span_z or 0)),
    (f"OUTPUT  top    {cfg.output_wg_width}µm y=+{layout['output_center_y']:.3f}",
     mp.Vector3(cfg.monitor_x_out, layout["output_center_y"], 0),
     mp.Vector3(0, layout["output_monitor_span_y"], cfg.monitor_span_z)),
]

parity_cases = [
    ("TE  ODD_Z+EVEN_Y  (current TE)",  mp.ODD_Z  + mp.EVEN_Y),
    ("TM  EVEN_Z+EVEN_Y (current TM)",  mp.EVEN_Z + mp.EVEN_Y),
]

for mon_label, mon_center, mon_size in monitor_cases:
    print(f"=== {mon_label} ===")
    eig_vol = mp.Volume(center=mon_center, size=mon_size)
    for par_label, parity in parity_cases:
        mode = sim.get_eigenmode(
            frequency=fcen,
            direction=mp.X,
            where=eig_vol,
            band_num=1,
            kpoint=mp.Vector3(1, 0, 0),
            parity=parity,
        )
        if mode is not None:
            kx = mode.k.x
            n_eff = kx / fcen
            status = "GUIDED" if n_eff > cfg.cladding_index else "RADIATION"
            print(f"  {par_label:35s} n_eff={n_eff:.4f}  {status}")
        else:
            print(f"  {par_label:35s} MPB failed")
        sys.stdout.flush()
    print()
