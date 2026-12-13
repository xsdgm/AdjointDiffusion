#!/usr/bin/env python3
"""Forward-only A/B comparison: same best structure on the original WDM platform
vs. the slab-confined variant.

Loads the binarized best_structure.npz, runs a forward Meep eigenmode
evaluation at 1310 nm and 1550 nm on each platform, and prints
desired / cross / reflection / ER for side-by-side comparison.

No gradient, no diffusion -- pure FDTD forward.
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

from guided_diffusion.pbs_builder import (
    build_pbs_ports,
    build_pbs_simulation,
    get_transverse_port_layout,
    get_monitor_volume,
    select_pol_band,
)
from guided_diffusion.pbs_platform import get_pbs_platform_config

RUN_DIR = Path(
    "logs/sim-guided/"
    "wdm_tfln_70_wdm_6x6_taper_if1p25_1p45_out1p0_img=64_tsr=100_class=0_eta=0.5"
    "_wdm_6x6_taper_if1p25_1p45_to1p0_strictmargin_ref0p2_softmin_tau0p01"
    "_throughput0p1_eta0p5_res20_100step_pilot5_20260719_235922"
)

PLATFORMS = [
    "tfln_70_wdm_6x6_taper_if1p25_1p45_out1p0",
    "tfln_70_wdm_6x6_taper_if1p25_1p45_slabconf7",
    "tfln_70_wdm_6x6_taper_if1p25_1p45_slabconf8",
]

SHORT_WL = 1.31  # µm  -> desired port = top
LONG_WL = 1.55   # µm  -> desired port = bottom
POL = "TE"
EPS = 1e-12


def log(msg):
    print(f"[slabconf_ab] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def forward_channel(struct, platform_name, wavelength_um, desired_port):
    """Build sim, run forward, return desired/cross/reflection power fractions."""
    fcen = 1.0 / wavelength_um
    cfg = get_pbs_platform_config(platform_name)

    sim_data = build_pbs_simulation(
        mp, mpa, struct, POL, platform=cfg.name, fcen=fcen
    )
    sim = sim_data["sim"]
    design_region = sim_data["design_region"]
    parity = sim_data["parity"]
    flattened = sim_data["flattened_weights"]

    port_source, port_top, port_bottom = build_pbs_ports(
        mp, mpa, sim, cfg, parity, POL, fcen
    )

    # Reflection port: backward eigenmode at the input monitor.
    layout = get_transverse_port_layout(cfg)
    source_volume = get_monitor_volume(
        mp, cfg, cfg.monitor_x_in,
        layout["input_center_y"], layout["input_monitor_span_y"],
    )
    source_band = select_pol_band(
        mp, sim, cfg, fcen, source_volume, POL, parity
    )
    port_reflect = mpa.EigenmodeCoefficient(
        sim,
        source_volume,
        mode=source_band,
        forward=False,
        eig_parity=parity,
    )

    if desired_port == "top":
        port_desired, port_cross = port_top, port_bottom
    else:
        port_desired, port_cross = port_bottom, port_top

    def J(source_coef, desired_coef, cross_coef, reflect_coef):
        return npa.abs(desired_coef / (source_coef + EPS)) ** 2

    opt = mpa.OptimizationProblem(
        simulation=sim,
        objective_functions=[J],
        objective_arguments=[port_source, port_desired, port_cross, port_reflect],
        design_regions=[design_region],
        fcen=fcen,
        df=0,
        nf=1,
        maximum_run_time=120,
    )
    opt.update_design([flattened])
    opt([flattened], need_gradient=False)

    coeffs = opt.get_objective_arguments()
    source_amp = float(np.abs(np.asarray(coeffs[0]).flatten()[0]))
    denom = source_amp + EPS
    desired_amp = float(np.abs(np.asarray(coeffs[1]).flatten()[0]))
    cross_amp = float(np.abs(np.asarray(coeffs[2]).flatten()[0]))
    reflect_amp = float(np.abs(np.asarray(coeffs[3]).flatten()[0]))

    desired_trans = (desired_amp / denom) ** 2
    cross_trans = (cross_amp / denom) ** 2
    reflection = (reflect_amp / denom) ** 2
    unaccounted = max(0.0, 1.0 - desired_trans - cross_trans - reflection)

    # Release Meep C++ state.
    try:
        sim.reset_meep()
    except Exception:
        pass

    return {
        "desired": desired_trans,
        "cross": cross_trans,
        "reflection": reflection,
        "unaccounted": unaccounted,
        "er_db": 10.0 * np.log10(max(desired_trans, EPS) / max(cross_trans, EPS)),
    }


def main():
    mp.verbosity(0)

    # Load best structure.
    with np.load(RUN_DIR / "best_structure.npz") as data:
        arr = np.squeeze(data[data.files[0]]).astype(float) / 255.0
    struct = np.clip(np.nan_to_num(arr, nan=0.5), 0.0, 1.0)
    log(f"loaded best_structure: shape={struct.shape} solid_frac={struct.mean():.4f}")

    results = {}
    for platform in PLATFORMS:
        cfg = get_pbs_platform_config(platform)
        log(f"=== {platform}  (slab_conf={cfg.slab_confinement_width_um}) ===")

        # Short wavelength (1310 nm) -> desired = top.
        t0 = time.time()
        short = forward_channel(struct, platform, SHORT_WL, "top")
        log(f"  1310nm: desired={short['desired']:.4f} cross={short['cross']:.4f} "
            f"refl={short['reflection']:.4f} unacct={short['unaccounted']:.4f} "
            f"ER={short['er_db']:.2f}dB  ({time.time()-t0:.0f}s)")

        # Long wavelength (1550 nm) -> desired = bottom.
        t0 = time.time()
        long = forward_channel(struct, platform, LONG_WL, "bottom")
        log(f"  1550nm: desired={long['desired']:.4f} cross={long['cross']:.4f} "
            f"refl={long['reflection']:.4f} unacct={long['unaccounted']:.4f} "
            f"ER={long['er_db']:.2f}dB  ({time.time()-t0:.0f}s)")

        results[platform] = {
            "slab_confinement_width_um": cfg.slab_confinement_width_um,
            "short_wavelength_um": SHORT_WL,
            "long_wavelength_um": LONG_WL,
            "short": short,
            "long": long,
        }

    # Summary table.
    log("\n========== SUMMARY ==========")
    print(f"{'Platform':<55} {'1310 des':>8} {'1310 xtlk':>9} {'1310 ER':>7} "
          f"{'1310 unacct':>11} | {'1550 des':>8} {'1550 xtlk':>9} {'1550 ER':>7} "
          f"{'1550 unacct':>11}")
    print("-" * 145)
    for platform in PLATFORMS:
        r = results[platform]
        s, l = r["short"], r["long"]
        print(f"{platform:<55} {s['desired']:8.4f} {s['cross']:9.4f} {s['er_db']:6.2f}dB "
              f"{s['unaccounted']:10.4f} | {l['desired']:8.4f} {l['cross']:9.4f} "
              f"{l['er_db']:6.2f}dB {l['unaccounted']:10.4f}")

    out_path = RUN_DIR / "slabconf_ab_result.json"
    out_path.write_text(json.dumps(results, indent=2))
    log(f"results saved to {out_path}")


if __name__ == "__main__":
    main()
