#!/usr/bin/env python3
"""Geometry + forward sanity check for the 12x12 WDM platform.

Dumps the FDTD epsilon cross-sections and the modal power balance for an
all-ones design region, so a platform/geometry mistake can be separated from
an optimisation failure.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import meep as mp
import meep.adjoint as mpa
import autograd.numpy as npa

from guided_diffusion.pbs_builder import (
    build_pbs_ports,
    build_pbs_simulation,
    get_design_extents_um,
    get_design_size_xy_um,
    get_transverse_port_layout,
    select_pol_band,
    get_monitor_volume,
    get_pbs_mode_parity,
)
from guided_diffusion.pbs_platform import get_pbs_platform_config


def log(msg):
    print(f"[diag] {msg}", flush=True)


def dump_eps(sim, cfg, tag):
    res = int(sim.resolution)
    cell = sim.cell_size
    # xy slice at the ridge centre
    zc = cfg.waveguide_thickness_um * 0.5  # relative to ridge bottom (z=0)
    z_ridge_center = (-0.5 * cfg.film_thickness_um + cfg.slab_thickness_um
                      + 0.5 * cfg.design_region_thickness_um)
    vol = mp.Volume(center=mp.Vector3(0, 0, z_ridge_center),
                    size=mp.Vector3(cell.x, cell.y, 0))
    eps_xy = sim.get_array(mp.Dielectric, vol)
    log(f"{tag}: eps xy shape={eps_xy.shape} "
        f"unique~{np.unique(np.round(eps_xy, 2))[:8]}")

    vol = mp.Volume(center=mp.Vector3(0, 0, 0),
                    size=mp.Vector3(cell.x, 0, cell.z))
    eps_xz = sim.get_array(mp.Dielectric, vol)
    log(f"{tag}: eps xz shape={eps_xz.shape}")

    # Count core cells per x column in the ridge layer (proxy for the layout)
    core = eps_xy > (0.5 * (2.1 ** 2) + 0.5 * (1.44 ** 2))
    return eps_xy, eps_xz, core


def describe(cfg):
    size_x, size_y = get_design_size_xy_um(cfg)
    ext_x, ext_y = get_design_extents_um(cfg)
    layout = get_transverse_port_layout(cfg)
    log(f"platform            : {cfg.name}")
    log(f"design size x,y     : {size_x}, {size_y} um")
    log(f"padded extent x,y   : {ext_x:.6f}, {ext_y:.6f} um")
    log(f"grid                : {cfg.grid_nx} x {cfg.grid_ny} x {cfg.grid_nz}")
    log(f"resolution (env)    : {cfg.resolution} cells/um")
    log(f"cell x,y,z          : {cfg.cell_size_x}, {cfg.cell_size_y}, {cfg.cell_size_z}")
    log(f"pml x,y,z           : {cfg.pml_x}, {cfg.pml_y}, {cfg.pml_z}")
    log(f"film/slab/ridge/thk : {cfg.film_thickness_um}, "
        f"{cfg.slab_thickness_um}, {cfg.design_region_thickness_um}, "
        f"{cfg.waveguide_thickness_um}")
    log(f"slab conf width     : {cfg.slab_confinement_width_um}")
    log(f"sidewall angle deg  : {cfg.sidewall_angle_deg}")
    log(f"source_x            : {cfg.source_x}  (span y={cfg.source_span_y}, z={cfg.source_span_z})")
    log(f"monitor_x_in        : {cfg.monitor_x_in}")
    log(f"monitor_x_out       : {cfg.monitor_x_out}")
    log(f"output_offset_y     : {layout['output_center_y']}")
    log(f"input wg width      : {layout['input_width_y']}")
    log(f"output wg width     : {layout['output_top_width_y']} / {layout['output_bottom_width_y']}")
    log(f"output iface width  : {layout['output_top_interface_width_y']} / {layout['output_bottom_interface_width_y']}")
    log(f"monitor span y in   : {layout['input_monitor_span_y']}")
    log(f"monitor span y out  : {layout['output_monitor_span_y']}")
    log(f"fixed port ext      : {cfg.fixed_port_extension_um}")
    log(f"taper length        : {cfg.output_taper_length_um}")
    log(f"crystal cut / axis  : {cfg.crystal_cut} / {cfg.optic_axis}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform",
                    default="tfln_70_wdm_12x12_out1p0_vertical90_64_xcut_zprop")
    ap.add_argument("--wavelength", type=float, default=1.55)
    ap.add_argument("--run", action="store_true", help="run the FDTD forward")
    ap.add_argument("--maximum-run-time", type=float, default=60.0)
    ap.add_argument("--resolution", type=int, default=0,
                    help="override RESOLUTION env (0 = platform default)")
    ap.add_argument("--eps-only", action="store_true")
    args = ap.parse_args()

    if args.resolution:
        import os
        os.environ["RESOLUTION"] = str(args.resolution)

    mp.verbosity(0)
    cfg = get_pbs_platform_config(args.platform)
    describe(cfg)

    fcen = 1.0 / args.wavelength
    struct = np.ones((cfg.grid_nx, cfg.grid_ny), dtype=float)
    sim_data = build_pbs_simulation(mp, mpa, struct, "TE",
                                    platform=cfg.name, fcen=fcen)
    sim = sim_data["sim"]
    sim.init_sim()
    log(f"meep resolution     : {sim.resolution}")
    dump_eps(sim, cfg, "all-ones")

    parity = get_pbs_mode_parity(mp, cfg, "TE")
    layout = get_transverse_port_layout(cfg)
    for name, x, y, span in (
        ("input", cfg.monitor_x_in, layout["input_center_y"],
         layout["input_monitor_span_y"]),
        ("top", cfg.monitor_x_out, layout["output_center_y"],
         layout["output_monitor_span_y"]),
        ("bottom", cfg.monitor_x_out, -layout["output_center_y"],
         layout["output_monitor_span_y"]),
    ):
        vol = get_monitor_volume(mp, cfg, x, y, span)
        band = select_pol_band(mp, sim, cfg, fcen, vol, "TE", parity)
        try:
            mode = sim.get_eigenmode(fcen, mp.X, vol, band,
                                     mp.Vector3(cfg.kpoint_x, 0, 0),
                                     parity=parity)
            k = mode.k
            neff = float(np.linalg.norm([k.x, k.y, k.z])) / fcen
        except Exception as exc:  # pragma: no cover
            neff = float("nan")
            log(f"  eigenmode failed at {name}: {exc}")
        log(f"  port {name:<7} band={band} n_eff={neff:.4f} "
            f"(clad={1.444:.3f}, core no={cfg.ordinary_index_ref})")

    if args.eps_only:
        return

    port_source, port_top, port_bottom = build_pbs_ports(
        mp, mpa, sim, cfg, sim_data["parity"], "TE", fcen
    )

    def J(source_coef, top_coef, bottom_coef):
        return npa.abs(top_coef / (source_coef + 1e-12)) ** 2

    opt = mpa.OptimizationProblem(
        simulation=sim,
        objective_functions=[J],
        objective_arguments=[port_source, port_top, port_bottom],
        design_regions=[sim_data["design_region"]],
        fcen=fcen,
        df=0,
        nf=1,
        maximum_run_time=args.maximum_run_time,
    )
    opt.update_design([sim_data["flattened_weights"]])
    t0 = time.time()
    opt([sim_data["flattened_weights"]], need_gradient=False)
    vals = [float(np.abs(np.asarray(v).reshape(-1)[0]))
            for v in opt.get_objective_arguments()]
    src, top, bot = vals
    log(f"|source|={src:.6e}  |top|={top:.6e}  |bottom|={bot:.6e}")
    log(f"T_top={(top / max(src, 1e-30)) ** 2:.6f}  "
        f"T_bottom={(bot / max(src, 1e-30)) ** 2:.6f}  "
        f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
