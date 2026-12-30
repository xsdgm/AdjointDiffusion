#!/usr/bin/env python3
"""Unified Meep diagnostics for 3D PBS platforms (tfln_topo, etc.).

Consolidates:
  - parity   (was scripts/diagnostics/diag_parity.py)
  - forward  (was scripts/diagnostics/eval_tm_resolution.py)
  - eval-3d  (was scripts/diagnostics/eval_2d_in_3d.py)
"""

import argparse
import os
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import autograd.numpy as npa
import meep as mp
import meep.adjoint as mpa

from guided_diffusion.pbs_builder import (
    build_pbs_ports,
    build_pbs_simulation,
    get_transverse_port_layout,
)
from guided_diffusion.pbs_platform import get_pbs_platform_config
from guided_diffusion.simulation import pbs_sim


def _load_structure(npz_path: Path) -> np.ndarray:
    arr = np.load(npz_path)["arr_0"].squeeze().astype(float)
    if arr.max(initial=0.0) > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def cmd_parity(args: argparse.Namespace) -> None:
    if args.resolution:
        os.environ["RESOLUTION"] = str(args.resolution)
    cfg = get_pbs_platform_config(args.platform)
    fcen = 1.0 / cfg.wavelength_um
    layout = get_transverse_port_layout(cfg)
    struct = np.full((cfg.grid_nx, cfg.grid_ny), 0.5)

    print(
        f"Platform: {args.platform}  output_wg_width={cfg.output_wg_width}  "
        f"output_offset_y={cfg.output_offset_y}"
    )
    print(f"n_clad={cfg.cladding_index}  fcen={fcen:.6f}\n", flush=True)

    try:
        mp.reset_meep()
    except Exception:
        pass

    sim_data = build_pbs_simulation(mp, mpa, struct, "TM", platform=args.platform, fcen=fcen)
    sim = sim_data["sim"]
    sim.init_sim()

    monitor_cases = [
        (
            f"SOURCE input {cfg.input_wg_width}um y=0",
            mp.Vector3(cfg.source_x, 0, 0),
            mp.Vector3(0, cfg.source_span_y, cfg.source_span_z or 0),
        ),
        (
            f"OUTPUT top {cfg.output_wg_width}um y=+{layout['output_center_y']:.3f}",
            mp.Vector3(cfg.monitor_x_out, layout["output_center_y"], 0),
            mp.Vector3(0, layout["output_monitor_span_y"], cfg.monitor_span_z),
        ),
    ]
    parity_cases = [
        ("TE  ODD_Z+EVEN_Y  (current TE)", mp.ODD_Z + mp.EVEN_Y),
        ("TM  EVEN_Z+EVEN_Y (current TM)", mp.EVEN_Z + mp.EVEN_Y),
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
                n_eff = mode.k.x / fcen
                status = "GUIDED" if n_eff > cfg.cladding_index else "RADIATION"
                print(f"  {par_label:35s} n_eff={n_eff:.4f}  {status}", flush=True)
            else:
                print(f"  {par_label:35s} MPB failed", flush=True)
        print()


def cmd_forward(args: argparse.Namespace) -> None:
    if args.resolution:
        os.environ["RESOLUTION"] = str(args.resolution)
    struct = _load_structure(Path(args.npz))
    cfg = get_pbs_platform_config(args.platform)
    fcen = 1.0 / cfg.wavelength_um
    env_max_rt = os.environ.get("PBS_MAX_RUN_TIME", "").strip()
    if args.max_run_time and args.max_run_time > 0:
        max_run_time = float(args.max_run_time)
    elif env_max_rt:
        max_run_time = float(env_max_rt)
    else:
        max_run_time = float(getattr(cfg, "default_max_run_time", 100.0))

    if mp.am_master():
        print(
            f"Structure shape={struct.shape} fill={struct.mean():.3f} "
            f"platform={args.platform} max_run_time={max_run_time:g}",
            flush=True,
        )

    results = {}
    for pol in ("TE", "TM"):
        try:
            mp.reset_meep()
        except Exception:
            pass
        sim_data = build_pbs_simulation(mp, mpa, struct, pol, platform=args.platform, fcen=fcen)
        sim = sim_data["sim"]
        ps, pt, pb = build_pbs_ports(
            mp, mpa, sim, cfg, sim_data["parity"], sim_data["pol"], sim_data["fcen"]
        )

        def j_top(s, t, b):
            return npa.abs(t / (s + 1e-12)) ** 2

        def j_bot(s, t, b):
            return npa.abs(b / (s + 1e-12)) ** 2

        opt = mpa.OptimizationProblem(
            simulation=sim,
            objective_functions=[j_top, j_bot],
            objective_arguments=[ps, pt, pb],
            design_regions=[sim_data["design_region"]],
            fcen=fcen,
            df=0,
            nf=1,
            decay_by=1e-3,
            maximum_run_time=max_run_time,
        )
        opt.update_design([sim_data["flattened_weights"]])
        opt.forward_run()
        top_fom = float(np.asarray(opt.f0[0]).item())
        bot_fom = float(np.asarray(opt.f0[1]).item())
        results[pol] = {"top": top_fom, "bottom": bot_fom}
        if mp.am_master():
            print(f"[{pol}] top_port={top_fom:.4f}  bottom_port={bot_fom:.4f}", flush=True)

    te_top, te_bot = results["TE"]["top"], results["TE"]["bottom"]
    tm_top, tm_bot = results["TM"]["top"], results["TM"]["bottom"]
    if mp.am_master():
        te_il_db = -10.0 * np.log10(max(te_top, 1e-12))
        tm_il_db = -10.0 * np.log10(max(tm_bot, 1e-12))
        te_er_db = 10.0 * np.log10(max(te_top, 1e-12) / max(te_bot, 1e-12))
        tm_er_db = 10.0 * np.log10(max(tm_bot, 1e-12) / max(tm_top, 1e-12))
        print(
            f"\nTE desired(top)={te_top * 100:.3f}%  cross(bottom)={te_bot * 100:.3f}%  "
            f"IL={te_il_db:.2f} dB  ER={te_er_db:.2f} dB"
        )
        print(
            f"TM desired(bot)={tm_bot * 100:.3f}%  cross(top)={tm_top * 100:.3f}%  "
            f"IL={tm_il_db:.2f} dB  ER={tm_er_db:.2f} dB"
        )
        print(f"TE total={(te_top + te_bot) * 100:.3f}%  TM total={(tm_top + tm_bot) * 100:.3f}%", flush=True)


def cmd_eval_3d(args: argparse.Namespace) -> None:
    if args.resolution:
        os.environ["RESOLUTION"] = str(args.resolution)
    npz_path = Path(args.npz)
    struct = _load_structure(npz_path)
    print(f"Evaluating {npz_path} on platform={args.platform} shape={struct.shape}", flush=True)
    fom, _ = pbs_sim(struct, t=0, exp_name=args.tag, platform=args.platform, prop_dir="pbs")
    print(f"[Result] {args.tag} ({args.platform}): Total FOM = {float(fom):.4f}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_par = sub.add_parser("parity", help="Check TE/TM eigenmode n_eff on input/output ports.")
    p_par.add_argument("--platform", default="tfln_topo")
    p_par.add_argument("--resolution", type=int, default=0)
    p_par.set_defaults(func=cmd_parity)

    p_fwd = sub.add_parser("forward", help="Forward-only TE/TM transmission check.")
    p_fwd.add_argument("--platform", default="tfln_topo")
    p_fwd.add_argument(
        "--npz",
        default=(
            "logs/sim-guided/"
            "pbs_tfln_topo90_scratch_img=64_tsr=50_class=0_eta=1_20260613_135559/"
            "best_structure_bin.npz"
        ),
    )
    p_fwd.add_argument("--resolution", type=int, default=0)
    p_fwd.add_argument("--max-run-time", type=float, default=0.0)
    p_fwd.set_defaults(func=cmd_forward)

    p_3d = sub.add_parser("eval-3d", help="Evaluate a 2D PBS structure on a 3D platform via pbs_sim.")
    p_3d.add_argument("--platform", default="tfln_topo")
    p_3d.add_argument(
        "--npz",
        default="logs/sim-guided/pbs_tfln2d_img=64_tsr=200_class=0_eta=1_20260506_152317/best_structure_bin.npz",
    )
    p_3d.add_argument("--tag", default="tfln2d_in_3d")
    p_3d.add_argument("--resolution", type=int, default=0)
    p_3d.set_defaults(func=cmd_eval_3d)

    return parser


def main() -> None:
    os.chdir(REPO_ROOT)
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
