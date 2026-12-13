#!/usr/bin/env python3
"""Unified Meep-vs-Lumerical solver cross-check diagnostic CLI.

Consolidates the 6 standalone Meep-vs-Lumerical comparison scripts:
  - dump-eps        (was scripts/diagnostics/meep_dump_eps.py)
  - fieldmap        (was scripts/diagnostics/meep_fieldmap.py)
  - forward-topo    (was scripts/diagnostics/meep_forward_topo.py)
  - noavg           (was scripts/diagnostics/meep_noavg.py)
  - tm-parity       (was scripts/diagnostics/eval_tm_parity.py)
  - binary-splitter (was scripts/diagnostics/eval_binary_forward.py)
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import autograd.numpy as npa
import meep as mp
import meep.adjoint as mpa

from guided_diffusion import pbs_builder
from guided_diffusion.pbs_builder import (
    build_pbs_ports,
    build_pbs_simulation,
    get_ridge_center_z,
)
from guided_diffusion.pbs_platform import get_pbs_platform_config

EPS = 1e-12
DEFAULT_TOPO_FIXED_DIR = Path(
    "logs/sim-guided/pbs_tfln_topo_img=64_tsr=50_class=0_eta=1_fixed_20260620_174424"
)
DEFAULT_TOPO_ORIG_DIR = Path(
    "logs/sim-guided/pbs_tfln_topo_img=64_tsr=50_class=0_eta=1_20260616_111053"
)
DEFAULT_SPLITTER_DIR = Path(
    "logs/sim-guided/splitter_tfln_img=64_tsr=100_class=0_eta=1_splitter100_20260602_120555"
)


def _load_mask(npz_path: Path, binarize: bool = True) -> np.ndarray:
    with np.load(npz_path) as data:
        arr = np.squeeze(data[data.files[0]]).astype(float)
    if binarize:
        return (arr > (0.5 if arr.max(initial=0.0) <= 1.0 else 127.0)).astype(float)
    if arr.max(initial=0.0) > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def cmd_dump_eps(args: argparse.Namespace) -> None:
    mp.verbosity(0)
    run_dir = Path(args.run_dir)
    binary = _load_mask(run_dir / "best_structure_bin.npz", binarize=True)
    cfg = get_pbs_platform_config(args.platform)
    sim_data = build_pbs_simulation(mp, mpa, binary, args.pol, platform=args.platform, fcen=1.0 / 1.55)
    sim = sim_data["sim"]
    sim.init_sim()
    zc = get_ridge_center_z(cfg)
    eps = np.real(
        sim.get_array(
            center=mp.Vector3(0, 0, zc),
            size=mp.Vector3(cfg.cell_size_x, cfg.cell_size_y, 0),
            component=mp.Dielectric,
        )
    )
    print("eps array shape", eps.shape, "min", eps.min().round(3), "max", eps.max().round(3))
    np.save(run_dir / "meep_eps_ridge_xy.npy", eps)
    np.save(run_dir / "meep_design_binary.npy", binary)
    nx, ny = eps.shape
    x = np.linspace(-cfg.cell_size_x / 2, cfg.cell_size_x / 2, nx)
    y = np.linspace(-cfg.cell_size_y / 2, cfg.cell_size_y / 2, ny)
    ii = int(np.argmin(np.abs(x + 4.0)))
    yon = y[eps[ii, :] > 2.0]
    print(f"x=-4.0 (input WG): LN present at y in [{yon.min():.2f},{yon.max():.2f}]" if yon.size else "x=-4 none")
    io = int(np.argmin(np.abs(x - 4.0)))
    yon2 = y[eps[io, :] > 2.0]
    print(f"x=+4.0 (outputs): LN present at y in [{yon2.min():.2f},{yon2.max():.2f}], npts={yon2.size}")


def cmd_fieldmap(args: argparse.Namespace) -> None:
    mp.verbosity(0)
    run_dir = Path(args.run_dir)
    binary = _load_mask(run_dir / "best_structure_bin.npz", binarize=True)
    cfg = get_pbs_platform_config(args.platform)
    fcen = 1.0 / 1.55
    sim_data = build_pbs_simulation(mp, mpa, binary, args.pol, platform=args.platform, fcen=fcen)
    sim = sim_data["sim"]
    zc = get_ridge_center_z(cfg)
    mon = sim.add_dft_fields(
        [mp.Ex, mp.Ey, mp.Ez],
        fcen,
        0,
        1,
        center=mp.Vector3(0, 0, zc),
        size=mp.Vector3(cfg.cell_size_x, cfg.cell_size_y, 0),
    )
    sim.run(until_after_sources=mp.stop_when_dft_decayed)
    ex = sim.get_dft_array(mon, mp.Ex, 0)
    ey = sim.get_dft_array(mon, mp.Ey, 0)
    ez = sim.get_dft_array(mon, mp.Ez, 0)
    e2 = np.abs(ex) ** 2 + np.abs(ey) ** 2 + np.abs(ez) ** 2
    x, y, _z, _w = sim.get_array_metadata(
        center=mp.Vector3(0, 0, zc), size=mp.Vector3(cfg.cell_size_x, cfg.cell_size_y, 0)
    )
    out_npz = run_dir / f"meep_fieldmap_{args.pol}.npz"
    np.savez(out_npz, E2=np.real(e2), x=np.array(x), y=np.array(y))
    xa, ya = np.array(x), np.array(y)
    col = e2[int(np.argmin(np.abs(xa - 4.0))), :]
    top = float(np.real(col[ya > 0.3]).sum())
    bot = float(np.real(col[ya < -0.3]).sum())
    print(f"[Meep {args.pol}] x=+4: |E|^2 top={top:.3e} bot={bot:.3e} top/bot={top / (bot + 1e-30):.2f}", flush=True)
    print("saved", out_npz)


def _run_forward_port_pair(
    binary: np.ndarray,
    pol: str,
    platform_name: str,
    eps_averaging: bool = True,
    max_run_time: float = 200.0,
) -> tuple[float, float, float]:
    fcen = 1.0 / 1.55
    sim_data = build_pbs_simulation(mp, mpa, binary, pol, platform=platform_name, fcen=fcen)
    sim = sim_data["sim"]
    if not eps_averaging:
        sim.eps_averaging = False
        sim.force_complex_fields = False
    cfg = get_pbs_platform_config(platform_name)
    ps, pt, pb = build_pbs_ports(
        mp, mpa, sim, cfg, sim_data["parity"], sim_data["pol"], sim_data["fcen"]
    )

    def j_top(s, t, b):
        return npa.abs(t / (s + EPS)) ** 2

    def j_bot(s, t, b):
        return npa.abs(b / (s + EPS)) ** 2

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
    t0 = time.time()
    fom, _ = opt([sim_data["flattened_weights"]], need_gradient=False)
    return (
        float(np.asarray(fom[0]).item()),
        float(np.asarray(fom[1]).item()),
        time.time() - t0,
    )


def cmd_forward_topo(args: argparse.Namespace) -> None:
    mp.verbosity(0)
    run_dir = Path(args.run_dir)
    binary = _load_mask(run_dir / "best_structure_bin.npz", binarize=True)
    print(f"design fill {binary.mean():.4f}, shape {binary.shape}", flush=True)
    out = {}
    for pol in ("TE", "TM"):
        top, bot, elapsed = _run_forward_port_pair(binary, pol, args.platform, eps_averaging=True)
        print(f"[{pol}] top(+y)={top:.4f}  bottom(-y)={bot:.4f}  ({elapsed:.0f}s)", flush=True)
        out[pol] = {"top": top, "bottom": bot}
        (run_dir / "meep_forward_topo_result.json").write_text(
            json.dumps(out, indent=2) + "\n", encoding="utf-8"
        )
    print("SUMMARY", json.dumps(out))


def cmd_noavg(args: argparse.Namespace) -> None:
    mp.verbosity(0)
    run_dir = Path(args.run_dir)
    binary = _load_mask(run_dir / "best_structure_bin.npz", binarize=True)
    top, bot, _elapsed = _run_forward_port_pair(
        binary, args.pol, args.platform, eps_averaging=False
    )
    print(f"[Meep NO-AVG {args.pol}] top(+y)={top:.4f} bottom(-y)={bot:.4f}", flush=True)


def cmd_tm_parity(args: argparse.Namespace) -> None:
    mp.verbosity(0)
    run_dir = Path(args.run_dir)
    gray = _load_mask(run_dir / "best_structure.npz", binarize=False)
    cfg = get_pbs_platform_config(args.platform)
    fcen = 1.0 / 1.55

    def j_obj(source_coef, top_coef, bottom_coef):
        return npa.abs(top_coef / (source_coef + EPS)) ** 2

    orig_fn = pbs_builder.get_pbs_mode_parity
    try:
        print(f"structure solid_frac(gray>0.5)={float((gray > 0.5).mean()):.3f}", flush=True)
        even_y = getattr(mp, "EVEN_Y", 0)
        for parity_value, label in (
            (even_y + mp.EVEN_Z, "Meep default EVEN_Y+EVEN_Z"),
            (even_y, "EVEN_Y only"),
            (mp.NO_PARITY, "NO_PARITY (physical, =Lumerical)"),
        ):
            pbs_builder.get_pbs_mode_parity = lambda _mp, _cfg, _pol, pv=parity_value: pv
            try:
                mp.reset_meep()
            except Exception:
                pass
            sim_data = build_pbs_simulation(mp, mpa, gray, "TM", platform=args.platform, fcen=fcen)
            sim = sim_data["sim"]
            weights = sim_data["flattened_weights"]
            ps, pt, pb = build_pbs_ports(
                mp, mpa, sim, cfg, sim_data["parity"], sim_data["pol"], sim_data["fcen"]
            )
            opt = mpa.OptimizationProblem(
                simulation=sim,
                objective_functions=[j_obj],
                objective_arguments=[ps, pt, pb],
                design_regions=[sim_data["design_region"]],
                fcen=fcen,
                df=0,
                nf=1,
                maximum_run_time=200,
            )
            opt.update_design([weights])
            opt([weights], need_gradient=False)
            s, t, b = (
                float(np.abs(np.asarray(c).flatten()[0])) for c in opt.get_objective_arguments()
            )
            top = (t / (s + EPS)) ** 2
            bot = (b / (s + EPS)) ** 2
            print(
                f"[{label}] TM: top={top:.4f}  bottom={bot:.4f}  -> {'BOTTOM' if bot > top else 'TOP'}",
                flush=True,
            )
    finally:
        pbs_builder.get_pbs_mode_parity = orig_fn


def cmd_binary_splitter(args: argparse.Namespace) -> None:
    mp.verbosity(0)
    run_dir = Path(args.run_dir)
    binary = _load_mask(run_dir / "best_structure.npz", binarize=True)
    print(f"[binary-splitter] mask loaded: solid fraction {binary.mean():.4f}", flush=True)
    top, bottom, elapsed = _run_forward_port_pair(
        binary, "TE", args.platform, eps_averaging=True, max_run_time=60.0
    )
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
    print("RESULT " + json.dumps(result), flush=True)
    (run_dir / "eval_binary_forward_result.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_eps = sub.add_parser("dump-eps", help="Dump Meep ridge-plane permittivity grid.")
    p_eps.add_argument("--run-dir", default=str(DEFAULT_TOPO_FIXED_DIR))
    p_eps.add_argument("--platform", default="tfln_topo")
    p_eps.add_argument("--pol", default="TE")
    p_eps.set_defaults(func=cmd_dump_eps)

    p_fm = sub.add_parser("fieldmap", help="Dump Meep |E|^2 xy field map for Lumerical comparison.")
    p_fm.add_argument("--run-dir", default=str(DEFAULT_TOPO_FIXED_DIR))
    p_fm.add_argument("--platform", default="tfln_topo")
    p_fm.add_argument("--pol", default="TE")
    p_fm.set_defaults(func=cmd_fieldmap)

    p_fwd = sub.add_parser("forward-topo", help="Evaluate binarized PBS TE/TM routing in Meep.")
    p_fwd.add_argument("--run-dir", default=str(DEFAULT_TOPO_FIXED_DIR))
    p_fwd.add_argument("--platform", default="tfln_topo")
    p_fwd.set_defaults(func=cmd_forward_topo)

    p_na = sub.add_parser("noavg", help="Run Meep with subpixel averaging OFF (=hard edges).")
    p_na.add_argument("--run-dir", default=str(DEFAULT_TOPO_FIXED_DIR))
    p_na.add_argument("--platform", default="tfln_topo")
    p_na.add_argument("--pol", default="TE")
    p_na.set_defaults(func=cmd_noavg)

    p_par = sub.add_parser("tm-parity", help="Compare Meep TM parity vs physical NO_PARITY (=Lumerical).")
    p_par.add_argument("--run-dir", default=str(DEFAULT_TOPO_ORIG_DIR))
    p_par.add_argument("--platform", default="tfln_topo")
    p_par.set_defaults(func=cmd_tm_parity)

    p_bin = sub.add_parser("binary-splitter", help="Forward-only Meep eval of binarized splitter vs Lumerical.")
    p_bin.add_argument("--run-dir", default=str(DEFAULT_SPLITTER_DIR))
    p_bin.add_argument("--platform", default="tfln")
    p_bin.set_defaults(func=cmd_binary_splitter)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
