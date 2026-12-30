#!/usr/bin/env python3
"""Persistent MPI worker evaluating one wavelength channel of the 4-ch TFLN WDM.

Each worker owns a single wavelength band (exact nondispersive BEI tensor at
lambda_k, never LorentzianSusceptibility inside MaterialGrid) and communicates
with ``optimize_wdm4_48x48.py`` over newline-delimited JSON on stdin/stdout.
Result lines are prefixed with ``JSON_RESULT:`` so Meep C++ chatter on stdout
cannot corrupt parsing.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import autograd.numpy as npa
from autograd import tensor_jacobian_product
import meep as mp
import meep.adjoint as mpa
from mpi4py import MPI
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guided_diffusion.pbs_builder import (
    apply_fixed_port_mask,
    build_multi_output_ports,
    build_pbs_simulation,
    get_design_pixel_sizes_um,
    get_fixed_port_mask,
    get_monitor_volume,
    get_output_port_specs,
    get_transverse_port_layout,
    project_design_gradient_to_structure,
    select_pol_band,
)
from guided_diffusion.pbs_platform import get_pbs_platform_config
from guided_diffusion.process_mapping import offset_density


RESULT_PREFIX = "JSON_RESULT:"


def _emit(payload: dict) -> None:
    sys.stdout.write(RESULT_PREFIX + json.dumps(payload) + "\n")
    sys.stdout.flush()


def _sum_freq_gradients(grad_arr: np.ndarray, n_freq: int) -> np.ndarray:
    grad_arr = np.asarray(grad_arr, dtype=float)
    if n_freq == 1:
        return np.squeeze(grad_arr)
    if grad_arr.shape[-1] != n_freq:
        raise ValueError(
            f"Expected final gradient axis of size {n_freq}, got shape {grad_arr.shape}."
        )
    return np.sum(grad_arr, axis=-1)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel-idx", type=int, required=True, choices=(0, 1, 2, 3))
    parser.add_argument("--platform", default="tfln_xcut_bei_400_200_wdm4_48x48")
    parser.add_argument("--target-error-scale", type=float, default=0.5)
    parser.add_argument("--crosstalk-scale", type=float, default=0.08)
    parser.add_argument("--smoothmax-tau", type=float, default=0.10)
    parser.add_argument("--sum-weight", type=float, default=0.25)
    parser.add_argument("--cross-weight", type=float, default=1.5)
    parser.add_argument("--objective-mode", choices=("smoothmax", "quadratic"), default="smoothmax")
    parser.add_argument("--pol", default="TE", choices=("TE", "TM"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mp.verbosity(0)
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    cfg = get_pbs_platform_config(args.platform)
    wavelengths_cfg = cfg.objective_wavelengths_um
    if wavelengths_cfg is None or len(wavelengths_cfg) != 4:
        raise ValueError(
            f"Platform '{cfg.name}' must define exactly 4 objective_wavelengths_um."
        )
    ch_idx = int(args.channel_idx)
    wl_center = float(wavelengths_cfg[ch_idx])
    output_specs = get_output_port_specs(cfg)
    n_ports = len(output_specs)
    if n_ports != 4:
        raise ValueError(f"Expected 4 output ports, got {n_ports}.")

    shape = (cfg.grid_nx, cfg.grid_ny)
    dx, dy = get_design_pixel_sizes_um(cfg)
    fixed_mask = get_fixed_port_mask(cfg)
    use_top_to_midplane = (
        cfg.simulation_dim == 2
        and str(getattr(cfg, "bei_design_reference_plane", "midplane")).strip().lower() == "top"
        and float(cfg.etch_depth_um) > 0.0
        and float(cfg.sidewall_angle_deg) > 0.0
    )
    half_run_um = (
        0.5 * float(cfg.etch_depth_um) * float(np.tan(np.deg2rad(float(cfg.sidewall_angle_deg))))
        if use_top_to_midplane
        else 0.0
    )

    def _top_to_midplane(values):
        x = npa.reshape(values, shape)
        return offset_density(x, half_run_um, dx, dy)

    target_error_scale = float(args.target_error_scale)
    crosstalk_scale = float(args.crosstalk_scale)
    smoothmax_tau = float(args.smoothmax_tau)
    sum_weight = float(args.sum_weight)
    cross_weight = float(args.cross_weight)

    if rank == 0:
        _emit({
            "status": "ready",
            "channel_idx": ch_idx,
            "wavelength_um": wl_center,
            "mpi_ranks": comm.Get_size(),
            "half_run_um": half_run_um,
        })

    while True:
        cmd = None
        if rank == 0:
            line = sys.stdin.readline()
            if not line:
                cmd = {"op": "quit"}
            else:
                cmd = json.loads(line)
        cmd = comm.bcast(cmd, root=0)

        op = cmd.get("op", "quit")
        if op == "quit":
            break
        if op != "eval":
            if rank == 0:
                _emit({"status": "error", "error": f"Unknown op: {op}"})
            continue

        t0 = time.time()
        resolution = cmd.get("resolution", cfg.resolution)
        max_run_time = float(cmd.get("max_run_time", cfg.default_max_run_time))
        band_half_nm = float(cmd.get("band_half_nm", 3.0))
        need_gradient = bool(cmd.get("need_gradient", True))
        decay_by = float(cmd.get("decay_by", 1e-8))
        source_width = float(cmd.get("source_width", 0.25))
        subpixel_tol = float(cmd.get("subpixel_tol", 1e-3))
        subpixel_maxeval = int(cmd.get("subpixel_maxeval", 10000))
        struct_path = Path(cmd["struct_path"])
        grad_out_path = Path(cmd["grad_out_path"]) if cmd.get("grad_out_path") else None

        os.environ["RESOLUTION"] = str(resolution)
        os.environ["PBS_SOURCE_WIDTH"] = str(source_width)
        os.environ["PBS_SUBPIXEL_TOL"] = str(subpixel_tol)
        os.environ["PBS_SUBPIXEL_MAXEVAL"] = str(subpixel_maxeval)

        struct_top = np.empty(shape, dtype=np.float64)
        if rank == 0:
            loaded = np.asarray(np.load(struct_path), dtype=np.float64).squeeze()
            if loaded.shape != shape:
                raise ValueError(f"Expected structure shape {shape}, got {loaded.shape}")
            struct_top[:] = np.clip(np.nan_to_num(loaded, nan=0.5), 0.0, 1.0)
        comm.Bcast(struct_top, root=0)
        struct_top = apply_fixed_port_mask(struct_top, cfg).astype(np.float64)

        if use_top_to_midplane:
            struct_mid = np.asarray(_top_to_midplane(struct_top), dtype=np.float64)
        else:
            struct_mid = struct_top

        # Descending wavelengths -> strictly ascending frequencies.
        if band_half_nm > 0.0:
            band_half_um = band_half_nm * 1e-3
            sub_wls = [wl_center + band_half_um, wl_center, wl_center - band_half_um]
        else:
            sub_wls = [wl_center]
        frequencies = [1.0 / w for w in sub_wls]
        n_freq = len(frequencies)
        fcen = 1.0 / wl_center
        fwidth = source_width * fcen

        sim = None
        try:
            sim_data = build_pbs_simulation(
                mp,
                mpa,
                struct_mid,
                args.pol,
                platform=cfg.name,
                fcen=fcen,
                fwidth=fwidth,
            )
            sim = sim_data["sim"]
            design_region = sim_data["design_region"]
            parity = sim_data["parity"]
            flattened_weights = sim_data["flattened_weights"]

            port_source, output_ports = build_multi_output_ports(
                mp, mpa, sim, cfg, parity, args.pol, fcen
            )
            layout = get_transverse_port_layout(cfg)
            source_volume = get_monitor_volume(
                mp,
                cfg,
                cfg.monitor_x_in,
                layout["input_center_y"],
                layout["input_monitor_span_y"],
            )
            source_band = select_pol_band(
                mp, sim, cfg, fcen, source_volume, args.pol, parity
            )
            port_reflect = mpa.EigenmodeCoefficient(
                sim,
                source_volume,
                mode=source_band,
                forward=False,
                eig_parity=parity,
            )

            ob_list = [port_source, *output_ports, port_reflect]

            def J(source_coef, p0, p1, p2, p3, refl_coef):
                denom = source_coef + 1e-12
                t_all = [npa.abs(p / denom) ** 2 for p in (p0, p1, p2, p3)]
                t_des = npa.reshape(t_all[ch_idx], (-1,))
                t_xt_list = [
                    npa.reshape(t_all[j], (-1,)) for j in range(n_ports) if j != ch_idx
                ]
                if args.objective_mode == "quadratic":
                    t_xt_sq_sum = t_xt_list[0] ** 2 + t_xt_list[1] ** 2 + t_xt_list[2] ** 2
                    return -npa.mean((1.0 - t_des) ** 2 + cross_weight * t_xt_sq_sum)
                t_xt = npa.concatenate(t_xt_list)
                errors = npa.concatenate((
                    (1.0 - t_des) / target_error_scale,
                    t_xt / crosstalk_scale,
                ))
                logits = errors / smoothmax_tau
                shift = npa.max(logits)
                smooth_max = smoothmax_tau * (
                    shift
                    + npa.log(npa.sum(npa.exp(logits - shift)))
                    - npa.log(float(errors.size))
                )
                t_xt_sum = t_xt_list[0] + t_xt_list[1] + t_xt_list[2]
                return -smooth_max + sum_weight * npa.mean(
                    t_des - cross_weight * t_xt_sum
                )

            opt = mpa.OptimizationProblem(
                simulation=sim,
                objective_functions=J,
                objective_arguments=ob_list,
                design_regions=[design_region],
                frequencies=frequencies,
                decay_by=decay_by,
                maximum_run_time=max_run_time,
            )

            opt.forward_run()
            j_k = float(np.asarray(opt.f0).reshape(-1)[0])
            if need_gradient:
                _, dJ_du = opt(need_value=False, need_gradient=True)
            else:
                dJ_du = None
            coeffs = opt.get_objective_arguments()
            src_amp = np.abs(np.asarray(coeffs[0]).reshape(-1))
            if np.any(src_amp <= 1e-12):
                raise RuntimeError(
                    f"Channel {ch_idx} ({wl_center} um) source amplitude is near zero: {src_amp}"
                )
            t_ports = [
                (np.abs(np.asarray(coeffs[1 + j]).reshape(-1)) / src_amp) ** 2
                for j in range(n_ports)
            ]
            refl_arr = (np.abs(np.asarray(coeffs[5]).reshape(-1)) / src_amp) ** 2
            center_idx = n_freq // 2
            center_trans = [float(t_ports[j][center_idx]) for j in range(n_ports)]
            band_min_desired = float(np.min(t_ports[ch_idx]))
            band_max_cross = float(
                max(np.max(t_ports[j]) for j in range(n_ports) if j != ch_idx)
            )
            reflection = float(refl_arr[center_idx])

            if need_gradient and grad_out_path is not None:
                g_collapsed = _sum_freq_gradients(dJ_du, n_freq)
                g_mid = project_design_gradient_to_structure(
                    g_collapsed, cfg, struct_mid.shape, struct=struct_mid
                )
                g_mid = np.asarray(g_mid, dtype=np.float64).reshape(shape)
                if use_top_to_midplane:
                    g_top = np.asarray(
                        tensor_jacobian_product(_top_to_midplane, 0)(struct_top, g_mid),
                        dtype=np.float64,
                    ).reshape(shape)
                else:
                    g_top = g_mid
                if fixed_mask.any():
                    g_top = np.array(g_top, copy=True)
                    g_top[fixed_mask] = 0.0
                if rank == 0:
                    _atomic_save_npy(grad_out_path, g_top)
                grad_norm = float(np.linalg.norm(g_top))
            else:
                grad_norm = 0.0

            elapsed = time.time() - t0
            if rank == 0:
                _emit({
                    "status": "ok",
                    "channel_idx": ch_idx,
                    "wavelength_um": wl_center,
                    "j_k": j_k,
                    "center_trans": center_trans,
                    "band_min_desired": band_min_desired,
                    "band_max_cross": band_max_cross,
                    "reflection": reflection,
                    "grad_norm": grad_norm,
                    "sub_wavelengths_um": sub_wls,
                    "band_trans": [[float(v) for v in arr] for arr in t_ports],
                    "elapsed_s": elapsed,
                })
        except Exception as exc:
            if rank == 0:
                _emit({
                    "status": "error",
                    "channel_idx": ch_idx,
                    "error": repr(exc),
                })
            raise
        finally:
            if sim is not None:
                sim.reset_meep()


if __name__ == "__main__":
    main()
