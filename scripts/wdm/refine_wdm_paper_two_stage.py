"""Paper-style two-stage Meep-BEI adjoint refinement for a WDM.

The physical design is a conic-filtered and tanh-projected latent density.
Projection continuation is active throughout the run.  Solid-linewidth and
void-spacing penalties are activated only in the final stage, matching the
500+100 schedule used by the BEI paper.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys

import autograd.numpy as npa
from autograd import grad, tensor_jacobian_product
import meep.adjoint as mpa
import numpy as np
from mpi4py import MPI

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guided_diffusion.pbs_builder import apply_fixed_port_mask, get_fixed_port_mask
from guided_diffusion.pbs_platform import get_pbs_platform_config
from guided_diffusion.simulation import LAST_PBS_METRICS, wdm_sim


def _load_structure(path: Path, sample_index: int) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        array = np.load(path)
    else:
        with np.load(path) as archive:
            if not archive.files:
                raise ValueError(f"no arrays found in {path}")
            array = np.asarray(archive[archive.files[0]])
    if array.ndim == 4:
        array = array[sample_index, :, :, 0]
    array = np.squeeze(array).astype(np.float64)
    if array.ndim != 2:
        raise ValueError(f"expected a 2D structure, got {array.shape}")
    if array.max() > 1.0:
        array /= 255.0
    return np.clip(array, 0.0, 1.0)


def _atomic_npz(path: Path, **arrays) -> None:
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def _save_structure(path: Path, structure: np.ndarray, binary: bool = False) -> None:
    if binary:
        payload = ((structure > 0.5).astype(np.uint8) * 255)[None, :, :, None]
    else:
        payload = np.rint(np.clip(structure, 0.0, 1.0) * 255).astype(np.uint8)[
            None, :, :, None
        ]
    _atomic_npz(path, arr_0=payload)


def _metric(name: str, default=float("nan")) -> float:
    value = LAST_PBS_METRICS.get(name, default)
    return float(value) if value not in (None, "") else float(default)


def _normalize_gradient(value: np.ndarray) -> np.ndarray:
    scale = float(np.max(np.abs(value)))
    return value / max(scale, 1e-15)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--iters", type=int, default=600)
    parser.add_argument("--constraint-start", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--max-delta", type=float, default=0.01)
    parser.add_argument("--trust-radius", type=float, default=0.35)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--projection-beta-start", type=float, default=2.0)
    parser.add_argument("--projection-period", type=int, default=50)
    parser.add_argument("--projection-beta-max", type=float, default=2048.0)
    parser.add_argument("--minimum-top-nm", type=float, default=150.0)
    parser.add_argument("--minimum-linewidth-pixels", type=int, choices=(3,), default=None)
    parser.add_argument(
        "--parameter-reference-plane",
        choices=["midplane", "top"],
        default="midplane",
    )
    parser.add_argument("--etch-depth-nm", type=float, default=150.0)
    parser.add_argument("--sidewall-angle-deg", type=float, default=63.0)
    parser.add_argument("--eta-e", type=float, default=0.75)
    parser.add_argument("--eta-d", type=float, default=0.25)
    parser.add_argument("--constraint-c", type=float, default=1e-7)
    parser.add_argument("--constraint-weight", type=float, default=0.35)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 <= args.constraint_start < args.iters:
        raise ValueError("constraint start must be within the optimization run")
    if args.projection_period < 1:
        raise ValueError("projection period must be positive")

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    cfg = get_pbs_platform_config(args.platform)
    shape = (cfg.grid_nx, cfg.grid_ny)
    size_x = float(cfg.design_region_size_x_um or cfg.design_region_size_um)
    size_y = float(cfg.design_region_size_y_um or cfg.design_region_size_um)
    # Meep's filter mesh includes both physical end points, hence an N-point
    # MaterialGrid spans N-1 intervals.
    design_resolution = ((cfg.grid_nx - 1) / size_x, (cfg.grid_ny - 1) / size_y)
    corrected_mid_nm = args.minimum_top_nm + args.etch_depth_nm / math.tan(
        math.radians(args.sidewall_angle_deg)
    )
    constrained_length_nm = (
        args.minimum_top_nm
        if args.parameter_reference_plane == "top"
        else corrected_mid_nm
    )
    filter_radius_um = constrained_length_nm * 1e-3

    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.out_dir / "refine_state.npz"
    history_path = args.out_dir / "history.csv"
    status_path = args.out_dir / "status.txt"

    initial_array = _load_structure(args.init_npz, args.sample_index)
    transpose_model = bool(getattr(cfg, "model_image_transpose", False))
    if transpose_model:
        if initial_array.shape != (cfg.grid_ny, cfg.grid_nx):
            raise ValueError("Expected model HxW input for rectangular refinement")
        initial_array = initial_array.T
    initial_physical = apply_fixed_port_mask(initial_array, cfg).astype(np.float64)
    if initial_physical.shape != shape:
        raise ValueError(f"initial shape {initial_physical.shape} != {shape}")
    fixed_mask = get_fixed_port_mask(cfg)
    latent = initial_physical.copy()
    initial_latent = latent.copy()
    first_moment = np.zeros_like(latent)
    second_moment = np.zeros_like(latent)
    next_iter = 0
    best_selection = float("-inf")
    best_constrained_selection = float("-inf")

    if args.resume and checkpoint_path.exists():
        with np.load(checkpoint_path) as state:
            latent = np.asarray(state["latent"], dtype=np.float64)
            initial_latent = np.asarray(state["initial_latent"], dtype=np.float64)
            first_moment = np.asarray(state["first_moment"], dtype=np.float64)
            second_moment = np.asarray(state["second_moment"], dtype=np.float64)
            next_iter = int(state["next_iter"])
            best_selection = float(state["best_selection"])
            best_constrained_selection = float(state["best_constrained_selection"])

    def beta_for(iteration: int) -> float:
        exponent = iteration // args.projection_period
        return min(
            args.projection_beta_start * (2.0**exponent),
            args.projection_beta_max,
        )

    def filter_f(x):
        return mpa.conic_filter(
            x, filter_radius_um, size_x, size_y, design_resolution
        )

    active_pixel_constraint = False

    def mapping(x, beta):
        filtered = filter_f(x)
        projected = mpa.tanh_projection(filtered, beta, 0.5).reshape(shape)
        if active_pixel_constraint:
            from guided_diffusion.process_mapping import opening_three_pixels
            projected = opening_three_pixels(projected)
        return projected.flatten()

    config = {
        "engine": "Meep 2D BEI adjoint",
        "init_npz": str(args.init_npz.resolve()),
        "platform": args.platform,
        "shape": list(shape),
        "saved_array_order": "Meep x-by-y",
        "geometry_mapping": "shared_density_morphology_v3",
        "iterations": args.iters,
        "unconstrained_iterations": args.constraint_start,
        "constrained_iterations": args.iters - args.constraint_start,
        "projection": {
            "eta": 0.5,
            "beta_start": args.projection_beta_start,
            "doubling_period": args.projection_period,
            "beta_max": args.projection_beta_max,
        },
        "fabrication_constraint": {
            "minimum_top_nm": args.minimum_top_nm,
            "minimum_linewidth_pixels": args.minimum_linewidth_pixels,
            "pixel_rule": "solid 3x3 square opening in last stage; no void constraint" if args.minimum_linewidth_pixels else None,
            "etch_depth_nm": args.etch_depth_nm,
            "sidewall_angle_deg": args.sidewall_angle_deg,
            "minimum_midplane_nm": corrected_mid_nm,
            "parameter_reference_plane": args.parameter_reference_plane,
            "constrained_parameter_length_nm": constrained_length_nm,
            "filter_radius_um": filter_radius_um,
            "eta_e": args.eta_e,
            "eta_d": args.eta_d,
            "c": args.constraint_c,
            "normalized_gradient_weight": args.constraint_weight,
        },
        "optimizer": {
            "name": "Adam with final-stage geometric feasibility gradients",
            "lr": args.lr,
            "max_delta": args.max_delta,
            "trust_radius": args.trust_radius,
        },
        "objective": os.environ.get("WDM_OBJECTIVE", ""),
        "paper_band_samples": os.environ.get("WDM_PAPER_BAND_SAMPLES", ""),
        "mpi_ranks": comm.Get_size(),
        "resume_from_iteration": next_iter,
    }
    if rank == 0:
        (args.out_dir / "config.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8"
        )
        status_path.write_text("running\n", encoding="utf-8")
        print(json.dumps(config, indent=2), flush=True)

    if args.dry_run:
        physical = np.asarray(mapping(latent.flatten(), beta_for(next_iter))).reshape(shape)
        if rank == 0:
            print(
                f"dry-run passed: beta={beta_for(next_iter):g} "
                f"physical=[{physical.min():.4g},{physical.max():.4g}]",
                flush=True,
            )
            status_path.write_text("dry-run-completed\n", encoding="utf-8")
        return

    fields = [
        "iteration", "stage", "beta", "objective_fom", "selection_fom",
        "short_fom", "long_fom", "short_desired", "short_cross",
        "long_desired", "long_cross", "solid_constraint", "void_constraint",
        "objective_grad_norm", "latent_grad_norm", "applied_max_delta",
        "solid_fraction", "binarization",
    ]

    for iteration in range(next_iter, args.iters):
        beta = beta_for(iteration)
        constrained = iteration >= args.constraint_start
        active_pixel_constraint = constrained and args.minimum_linewidth_pixels == 3
        stage = "constrained" if constrained else "unconstrained"
        physical = np.asarray(mapping(latent.flatten(), beta)).reshape(shape)
        physical = apply_fixed_port_mask(physical, cfg).astype(np.float64)
        if active_pixel_constraint:
            from scipy.ndimage import binary_opening
            mask_binary = physical > .5
            opened = binary_opening(mask_binary, structure=np.ones((3, 3)))
            if not np.array_equal(mask_binary, opened):
                raise RuntimeError('Three-pixel solid-linewidth check failed after port masking')
        objective, physical_gradient = wdm_sim(
            np.ascontiguousarray(physical.T) if transpose_model else physical,
            t=max(0, args.iters - iteration - 1),
            exp_name=args.out_dir.name,
            prop_dir="wdm",
            save_inter=False,
            interval=1,
            flag_last=False,
            platform=args.platform,
        )
        objective = float(np.asarray(objective).reshape(-1)[0])
        physical_gradient = np.asarray(physical_gradient, dtype=np.float64)
        if transpose_model:
            physical_gradient = physical_gradient.T
        physical_gradient = physical_gradient.reshape(shape)
        if fixed_mask.any():
            physical_gradient[fixed_mask] = 0.0
        latent_gradient = np.asarray(
            tensor_jacobian_product(mapping, 0)(
                latent.flatten(), beta, physical_gradient.flatten()
            )
        ).reshape(shape)
        objective_grad_norm = float(np.linalg.norm(physical_gradient))
        g_solid = 0.0
        g_void = 0.0

        if constrained and not active_pixel_constraint:
            threshold_f = lambda x: mpa.tanh_projection(x, beta, 0.5)
            solid_fun = lambda x: mpa.constraint_solid(
                x, args.constraint_c, args.eta_e, filter_f, threshold_f,
                design_resolution,
            )
            void_fun = lambda x: mpa.constraint_void(
                x, args.constraint_c, args.eta_d, filter_f, threshold_f,
                design_resolution,
            )
            flat = latent.flatten()
            g_solid = float(solid_fun(flat))
            g_void = float(void_fun(flat))
            solid_gradient = np.asarray(grad(solid_fun)(flat)).reshape(shape)
            void_gradient = np.asarray(grad(void_fun)(flat)).reshape(shape)
            # Ascend optical performance while descending both nonnegative
            # geometric constraint functions.  Normalization prevents the
            # small numerical magnitude of a mean-square constraint from
            # making its activation ineffective.
            latent_gradient = _normalize_gradient(latent_gradient)
            latent_gradient -= args.constraint_weight * (
                _normalize_gradient(solid_gradient)
                + _normalize_gradient(void_gradient)
            )

        if fixed_mask.any():
            latent_gradient[fixed_mask] = 0.0
        selection = _metric("selection_fom")
        applied_max_delta = 0.0
        binarization = float(np.mean(4.0 * physical * (1.0 - physical)))
        row = {
            "iteration": iteration + 1,
            "stage": stage,
            "beta": beta,
            "objective_fom": objective,
            "selection_fom": selection,
            "short_fom": _metric("wdm_short_selection_fom"),
            "long_fom": _metric("wdm_long_selection_fom"),
            "short_desired": _metric("wdm_short_desired"),
            "short_cross": _metric("wdm_short_cross"),
            "long_desired": _metric("wdm_long_desired"),
            "long_cross": _metric("wdm_long_cross"),
            "solid_constraint": g_solid,
            "void_constraint": g_void,
            "objective_grad_norm": objective_grad_norm,
            "latent_grad_norm": float(np.linalg.norm(latent_gradient)),
            "applied_max_delta": applied_max_delta,
            "solid_fraction": float(np.mean(physical)),
            "binarization": binarization,
        }

        if rank == 0:
            if selection > best_selection:
                best_selection = selection
                _save_structure(args.out_dir / "best_structure.npz", physical)
                _save_structure(args.out_dir / "best_structure_bin.npz", physical, True)
                (args.out_dir / "best_meta.json").write_text(
                    json.dumps(row, indent=2) + "\n", encoding="utf-8"
                )
            if constrained and selection > best_constrained_selection:
                best_constrained_selection = selection
                _save_structure(
                    args.out_dir / "best_constrained_structure.npz", physical
                )
                _save_structure(
                    args.out_dir / "best_constrained_structure_bin.npz",
                    physical, True,
                )
                (args.out_dir / "best_constrained_meta.json").write_text(
                    json.dumps(row, indent=2) + "\n", encoding="utf-8"
                )

            if iteration + 1 < args.iters:
                adam_step = iteration + 1
                first_moment = args.beta1 * first_moment + (1 - args.beta1) * latent_gradient
                second_moment = args.beta2 * second_moment + (1 - args.beta2) * np.square(latent_gradient)
                moment_hat = first_moment / (1 - args.beta1**adam_step)
                variance_hat = second_moment / (1 - args.beta2**adam_step)
                delta = args.lr * moment_hat / (np.sqrt(variance_hat) + args.eps)
                delta = np.clip(delta, -args.max_delta, args.max_delta)
                applied_max_delta = float(np.max(np.abs(delta)))
                lower = np.maximum(0.0, initial_latent - args.trust_radius)
                upper = np.minimum(1.0, initial_latent + args.trust_radius)
                latent = np.clip(latent + delta, lower, upper)
                latent[fixed_mask] = 1.0
                row["applied_max_delta"] = applied_max_delta

            exists = history_path.exists()
            with history_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                if not exists:
                    writer.writeheader()
                writer.writerow(row)
            _atomic_npz(
                checkpoint_path,
                latent=latent,
                initial_latent=initial_latent,
                first_moment=first_moment,
                second_moment=second_moment,
                next_iter=np.asarray(iteration + 1, dtype=np.int64),
                best_selection=np.asarray(best_selection),
                best_constrained_selection=np.asarray(best_constrained_selection),
            )
            progress = {
                "status": "running",
                "latest": row,
                "best_selection_fom": best_selection,
                "best_constrained_selection_fom": best_constrained_selection,
            }
            (args.out_dir / "progress.json").write_text(
                json.dumps(progress, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"[paper-two-stage] iter={iteration + 1}/{args.iters} "
                f"stage={stage} beta={beta:g} selection={selection:.8g} "
                f"Tshort={row['short_desired']:.6g}/{row['short_cross']:.6g} "
                f"Tlong={row['long_desired']:.6g}/{row['long_cross']:.6g} "
                f"g=({g_solid:.3g},{g_void:.3g}) best={best_selection:.8g}",
                flush=True,
            )

        comm.Bcast(latent, root=0)
        comm.Bcast(first_moment, root=0)
        comm.Bcast(second_moment, root=0)
        comm.Barrier()

    if rank == 0:
        status_path.write_text("completed\n", encoding="utf-8")
        progress = {
            "status": "completed",
            "iterations": args.iters,
            "best_selection_fom": best_selection,
            "best_constrained_selection_fom": best_constrained_selection,
        }
        (args.out_dir / "progress.json").write_text(
            json.dumps(progress, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(progress), flush=True)


if __name__ == "__main__":
    main()
