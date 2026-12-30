#!/usr/bin/env python3
"""Two-stage conic-filtered and fabrication-constrained adjoint refinement for PBS.

Works seamlessly for both 2-D effective-index platforms and direct full-vector
3-D platforms (e.g. ``tfln_xcut_zprop_600_pbs_2d_12x12_128`` and
``tfln_xcut_zprop_600_pbs_3d_12x12_128``).

Key features:
  1. Conic density filtering (``mpa.conic_filter``) with sidewall-aware radius
     to prevent sub-wavelength scattering holes and V-groove trench pinch-off.
  2. Smooth ``tanh`` projection continuation (``mpa.tanh_projection``).
  3. Final-stage solid-linewidth & void-spacing penalties
     (``mpa.constraint_solid`` & ``mpa.constraint_void``) with Adam moment reset.
  4. Optional 1-direction central finite-difference gradient gate
     (``--check-gradient``) before starting 3-D updates.
  5. End-of-run true binary ``{0, 1}`` verification gate over deduplicated
     candidates so thresholding can never silently degrade performance.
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
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guided_diffusion.pbs_builder import (
    apply_fixed_port_mask,
    get_design_pixel_sizes_um,
    get_fixed_port_mask,
)
from guided_diffusion.pbs_platform import get_pbs_platform_config
from guided_diffusion.process_mapping import offset_density
from guided_diffusion.simulation import LAST_PBS_METRICS, pbs_sim


def _load_structure(path: Path, sample_index: int) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        array = np.load(path)
    else:
        with np.load(path) as archive:
            if not archive.files:
                raise ValueError(f"No arrays found in {path}")
            key = "arr_0" if "arr_0" in archive.files else archive.files[0]
            array = np.asarray(archive[key])
    if array.ndim == 4:
        array = array[sample_index, :, :, 0]
    elif array.ndim == 3:
        array = array[sample_index]
    array = np.squeeze(array).astype(np.float64)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D structure, got shape {array.shape}")
    if np.nanmax(array) > 1.0:
        array = array / 255.0
    return np.clip(np.nan_to_num(array, nan=0.5), 0.0, 1.0)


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


def compute_default_filter_radius_um(cfg, minimum_bottom_void_nm: float) -> float:
    """Compute sidewall-compensated conic filter radius in um.

    On a top-referenced mask, each sidewall flares inward by
    ``etch_depth * tan(sidewall_angle_from_vertical)`` from top to bottom, so
    two sidewalls reduce a trench's width by ``2 * etch_depth * tan(angle)``.
    On a midplane-referenced mask, the midplane-to-bottom contraction is
    ``1 * etch_depth * tan(angle)`` (Kim et al. Eq. 18).
    """
    ref_plane = str(
        getattr(
            cfg,
            "bei_design_reference_plane"
            if cfg.simulation_dim == 2
            else "sidewall_reference_plane",
            "top",
        )
    ).strip().lower()
    etch_depth_nm = float(cfg.etch_depth_um) * 1000.0
    angle_rad = math.radians(float(cfg.sidewall_angle_deg))
    factor = 2.0 if ref_plane == "top" else 1.0
    width_nm = float(minimum_bottom_void_nm) + factor * etch_depth_nm * math.tan(angle_rad)
    return max(width_nm * 1e-3, 1e-3)


def compute_binary_geometry_diagnostics(binary_mask: np.ndarray, cfg) -> dict:
    """Report connected component counts and bottom-of-etch void survival."""
    solid = np.asarray(binary_mask, dtype=float) > 0.5
    void = ~solid
    _, n_solid = ndimage.label(solid)
    _, n_void = ndimage.label(void)
    dx, dy = get_design_pixel_sizes_um(cfg)
    result = {
        "solid_fraction": float(np.mean(solid)),
        "solid_components": int(n_solid),
        "void_components": int(n_void),
    }
    if float(cfg.etch_depth_um) > 0.0 and float(cfg.sidewall_angle_deg) > 0.0:
        ref_plane = str(
            getattr(
                cfg,
                "bei_design_reference_plane"
                if cfg.simulation_dim == 2
                else "sidewall_reference_plane",
                "top",
            )
        ).strip().lower()
        depth_to_bottom = (
            float(cfg.etch_depth_um)
            if ref_plane == "top"
            else 0.5 * float(cfg.etch_depth_um)
        )
        bias_um = depth_to_bottom * math.tan(math.radians(float(cfg.sidewall_angle_deg)))
        bottom_weights = np.asarray(
            offset_density(solid.astype(float), bias_um, dx, dy), dtype=float
        )
        bottom_void = bottom_weights < 0.5
        _, n_bottom_void = ndimage.label(bottom_void)
        result["bottom_solid_fraction"] = float(np.mean(~bottom_void))
        result["bottom_void_components"] = int(n_bottom_void)
        result["bottom_void_pixel_survival"] = (
            float(np.sum(bottom_void) / max(int(np.sum(void)), 1))
        )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-npz", type=Path, required=True)
    parser.add_argument("--init-from-latent-state", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--constraint-start", type=int, default=75)
    parser.add_argument("--lr", type=float, default=0.015)
    parser.add_argument("--max-delta", type=float, default=0.02)
    parser.add_argument("--trust-radius", type=float, default=0.60)
    parser.add_argument("--beta1", type=float, default=0.8)
    parser.add_argument("--beta2", type=float, default=0.99)
    parser.add_argument("--eps", type=float, default=0.05)
    parser.add_argument("--backoff-drop-tol", type=float, default=0.25)
    parser.add_argument("--projection-beta-start", type=float, default=4.0)
    parser.add_argument("--projection-period", type=int, default=15)
    parser.add_argument("--projection-beta-max", type=float, default=256.0)
    parser.add_argument("--min-selection-beta", type=float, default=16.0)
    parser.add_argument("--filter-radius-um", type=float, default=None)
    parser.add_argument("--minimum-bottom-void-nm", type=float, default=100.0)
    parser.add_argument("--eta-e", type=float, default=0.75)
    parser.add_argument("--eta-d", type=float, default=0.25)
    parser.add_argument("--constraint-c", type=float, default=1e-7)
    parser.add_argument("--constraint-weight", type=float, default=0.30)
    parser.add_argument("--check-gradient", action="store_true")
    parser.add_argument("--gradient-check-step", type=float, default=2e-3)
    parser.add_argument("--gradient-check-max-rel-err", type=float, default=0.35)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _eval_pbs(
    physical: np.ndarray,
    cfg,
    transpose_model: bool,
    t_step: int,
    out_name: str,
    need_gradient: bool = True,
):
    inp = np.ascontiguousarray(physical.T) if transpose_model else physical
    objective, physical_gradient = pbs_sim(
        inp,
        t=t_step,
        exp_name=out_name,
        prop_dir="pbs",
        save_inter=False,
        interval=1,
        flag_last=False,
        platform=cfg.name,
        grad_blur_sigma_px=0.0,
        need_gradient=need_gradient,
    )
    objective = float(np.asarray(objective).reshape(-1)[0])
    grad_arr = np.asarray(physical_gradient, dtype=np.float64)
    if transpose_model:
        grad_arr = grad_arr.T
    grad_arr = grad_arr.reshape((cfg.grid_nx, cfg.grid_ny))
    metrics = dict(LAST_PBS_METRICS)
    return objective, grad_arr, metrics


def main() -> None:
    args = parse_args()
    if args.iters < 1:
        raise ValueError("iters must be positive")
    if not 0 <= args.constraint_start <= args.iters:
        raise ValueError("constraint-start must lie in [0, iters]")
    if args.projection_period < 1:
        raise ValueError("projection-period must be positive")

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    cfg = get_pbs_platform_config(args.platform)
    shape = (cfg.grid_nx, cfg.grid_ny)
    size_x = float(cfg.design_region_size_x_um or cfg.design_region_size_um)
    size_y = float(cfg.design_region_size_y_um or cfg.design_region_size_um)
    design_resolution = ((cfg.grid_nx - 1) / size_x, (cfg.grid_ny - 1) / size_y)
    filter_radius_um = (
        float(args.filter_radius_um)
        if args.filter_radius_um is not None
        else compute_default_filter_radius_um(cfg, args.minimum_bottom_void_nm)
    )

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    comm.Barrier()

    checkpoint_path = args.out_dir / "refine_state.npz"
    history_path = args.out_dir / "history.csv"
    status_path = args.out_dir / "status.txt"

    initial_array = _load_structure(args.init_npz, args.sample_index)
    transpose_model = bool(getattr(cfg, "model_image_transpose", False))
    if transpose_model:
        if initial_array.shape != (cfg.grid_ny, cfg.grid_nx):
            raise ValueError("Expected model HxW input for transposed platform")
        initial_array = initial_array.T
    initial_physical = apply_fixed_port_mask(initial_array, cfg).astype(np.float64)
    if initial_physical.shape != shape:
        raise ValueError(f"Initial shape {initial_physical.shape} != {shape}")
    fixed_mask = get_fixed_port_mask(cfg)

    latent = np.clip(initial_physical, 0.02, 0.98)
    if fixed_mask.any():
        latent[fixed_mask] = 1.0
    initial_latent = latent.copy()
    first_moment = np.zeros_like(latent)
    second_moment = np.zeros_like(latent)
    next_iter = 0
    adam_step = 0
    best_any_selection = float("-inf")
    best_high_beta_selection = float("-inf")
    best_constrained_selection = float("-inf")
    best_any_latent = None
    best_high_beta_latent = None
    best_constrained_latent = None
    best_high_beta_physical = None
    best_constrained_physical = None

    if args.resume and checkpoint_path.exists():
        with np.load(checkpoint_path) as state:
            latent = np.asarray(state["latent"], dtype=np.float64)
            initial_latent = np.asarray(state["initial_latent"], dtype=np.float64)
            first_moment = np.asarray(state["first_moment"], dtype=np.float64)
            second_moment = np.asarray(state["second_moment"], dtype=np.float64)
            next_iter = int(state["next_iter"])
            adam_step = int(state["adam_step"]) if "adam_step" in state.files else next_iter
            best_any_selection = float(state["best_any_selection"])
            best_high_beta_selection = float(state["best_high_beta_selection"])
            best_constrained_selection = float(state["best_constrained_selection"])
            if "best_any_latent" in state.files:
                best_any_latent = np.asarray(state["best_any_latent"], dtype=np.float64)
            if "best_high_beta_latent" in state.files:
                best_high_beta_latent = np.asarray(state["best_high_beta_latent"], dtype=np.float64)
            if "best_constrained_latent" in state.files:
                best_constrained_latent = np.asarray(state["best_constrained_latent"], dtype=np.float64)
            if "best_high_beta_physical" in state.files:
                best_high_beta_physical = np.asarray(state["best_high_beta_physical"], dtype=np.float64)
            if "best_constrained_physical" in state.files:
                best_constrained_physical = np.asarray(state["best_constrained_physical"], dtype=np.float64)

    def beta_for(iteration: int) -> float:
        exponent = iteration // args.projection_period
        return min(
            args.projection_beta_start * (2.0 ** exponent),
            args.projection_beta_max,
        )

    def filter_f(x):
        return mpa.conic_filter(
            x, filter_radius_um, size_x, size_y, design_resolution
        )

    def mapping(x, beta):
        filtered = filter_f(x)
        projected = mpa.tanh_projection(filtered, beta, 0.5).reshape(shape)
        return projected.flatten()

    if args.init_from_latent_state is not None and not (args.resume and checkpoint_path.exists()):
        if not args.init_from_latent_state.is_file():
            raise FileNotFoundError(
                f"Warm-start latent state not found: {args.init_from_latent_state}"
            )
        with np.load(args.init_from_latent_state) as state:
            latent_key = next(
                (
                    k
                    for k in (
                        "best_constrained_latent",
                        "best_high_beta_latent",
                        "best_any_latent",
                        "latent",
                    )
                    if k in state.files
                ),
                None,
            )
            if latent_key is None:
                raise ValueError(
                    f"No 'latent' array found in {args.init_from_latent_state}"
                )
            loaded_latent = np.asarray(state[latent_key], dtype=np.float64).reshape(shape)
        latent = np.clip(loaded_latent, 0.02, 0.98)
        if fixed_mask.any():
            latent[fixed_mask] = 1.0
        initial_latent = latent.copy()
        initial_physical = apply_fixed_port_mask(
            np.asarray(mapping(latent.flatten(), beta_for(0)), dtype=np.float64).reshape(shape),
            cfg,
        ).astype(np.float64)

    config = {
        "engine": f"Meep {cfg.simulation_dim}D PBS conic-filtered adjoint",
        "init_npz": str(args.init_npz.resolve()),
        "init_from_latent_state": (
            str(args.init_from_latent_state.resolve())
            if args.init_from_latent_state is not None
            else None
        ),
        "platform": args.platform,
        "simulation_dim": int(cfg.simulation_dim),
        "shape": list(shape),
        "iterations": args.iters,
        "constraint_start": args.constraint_start,
        "projection": {
            "eta": 0.5,
            "beta_start": args.projection_beta_start,
            "doubling_period": args.projection_period,
            "beta_max": args.projection_beta_max,
            "min_selection_beta": args.min_selection_beta,
        },
        "fabrication_constraint": {
            "filter_radius_um": filter_radius_um,
            "minimum_bottom_void_nm": args.minimum_bottom_void_nm,
            "etch_depth_um": float(cfg.etch_depth_um),
            "sidewall_angle_deg": float(cfg.sidewall_angle_deg),
            "eta_e": args.eta_e,
            "eta_d": args.eta_d,
            "c": args.constraint_c,
            "constraint_weight": args.constraint_weight,
        },
        "optimizer": {
            "name": "Damped normalized-gradient Adam with beta/constraint moment reset and backoff",
            "lr": args.lr,
            "max_delta": args.max_delta,
            "trust_radius": args.trust_radius,
            "beta1": args.beta1,
            "beta2": args.beta2,
            "eps": args.eps,
            "backoff_drop_tol": args.backoff_drop_tol,
        },
        "pbs_objective": os.environ.get("PBS_OBJECTIVE", "softmin"),
        "pbs_cross_weight": os.environ.get("PBS_CROSS_WEIGHT", str(cfg.cross_weight)),
        "pbs_paper_target_error_scale": os.environ.get("PBS_PAPER_TARGET_ERROR_SCALE", "0.5"),
        "pbs_paper_crosstalk_scale": os.environ.get("PBS_PAPER_CROSSTALK_SCALE", "0.15"),
        "pbs_paper_smoothmax_tau": os.environ.get("PBS_PAPER_SMOOTHMAX_TAU", "0.10"),
        "pbs_paper_sum_weight": os.environ.get("PBS_PAPER_SUM_WEIGHT", "0.25"),
        "pbs_band_wavelengths_um": os.environ.get("PBS_BAND_WAVELENGTHS_UM", ""),
        "resolution": os.environ.get("RESOLUTION", str(cfg.resolution)),
        "pbs_forward_max_run_time": os.environ.get("PBS_FORWARD_MAX_RUN_TIME", ""),
        "pbs_max_run_time": os.environ.get("PBS_MAX_RUN_TIME", str(cfg.default_max_run_time)),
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
        beta0 = beta_for(next_iter)
        physical = np.asarray(mapping(latent.flatten(), beta0)).reshape(shape)
        physical = apply_fixed_port_mask(physical, cfg).astype(np.float64)
        geom = compute_binary_geometry_diagnostics(physical > 0.5, cfg)
        if rank == 0:
            print(
                f"dry-run passed: platform={args.platform} filter_radius_um={filter_radius_um:.4f} "
                f"beta={beta0:g} physical=[{physical.min():.4g},{physical.max():.4g}] geom={geom}",
                flush=True,
            )
            status_path.write_text("dry-run-completed\n", encoding="utf-8")
        return

    fields = [
        "iteration", "stage", "beta", "objective_fom", "selection_fom",
        "fom_te", "fom_tm", "te_desired", "te_cross", "tm_desired", "tm_cross",
        "te_center_desired", "te_center_cross", "tm_center_desired", "tm_center_cross",
        "solid_constraint", "void_constraint",
        "objective_grad_norm", "latent_grad_norm", "applied_max_delta",
        "solid_fraction", "binarization",
    ]

    last_physical = initial_physical.copy()
    current_lr = float(args.lr)
    current_max_delta = float(args.max_delta)
    prev_beta = beta_for(next_iter)
    prev_accepted_latent = None
    prev_accepted_grad = None
    prev_accepted_obj = None
    prev_accepted_beta = None
    prev_accepted_stage = None

    for iteration in range(next_iter, args.iters):
        beta = beta_for(iteration)
        constrained = iteration >= args.constraint_start
        stage = "constrained" if constrained else "unconstrained"

        beta_changed = iteration > next_iter and abs(beta - prev_beta) > 1e-12
        if beta_changed or (iteration == args.constraint_start and iteration > 0):
            first_moment = np.zeros_like(latent)
            second_moment = np.zeros_like(latent)
            adam_step = 0
            current_lr = float(args.lr)
            current_max_delta = float(args.max_delta)
        prev_beta = beta

        physical = np.asarray(mapping(latent.flatten(), beta)).reshape(shape)
        physical = apply_fixed_port_mask(physical, cfg).astype(np.float64)
        last_physical = physical.copy()

        objective, physical_gradient, metrics = _eval_pbs(
            physical, cfg, transpose_model, max(0, args.iters - iteration - 1), args.out_dir.name
        )
        if fixed_mask.any():
            physical_gradient[fixed_mask] = 0.0
        raw_latent_gradient = np.asarray(
            tensor_jacobian_product(mapping, 0)(
                latent.flatten(), beta, physical_gradient.flatten()
            ),
            dtype=np.float64,
        ).reshape(shape)
        if fixed_mask.any():
            raw_latent_gradient[fixed_mask] = 0.0

        # Optional 1-direction central finite-difference verification at iteration 0.
        if args.check_gradient and iteration == 0:
            direction = np.zeros(shape, dtype=np.float64)
            if rank == 0:
                rng = np.random.default_rng(20260902)
                raw_dir = ndimage.gaussian_filter(rng.normal(size=shape), sigma=1.5)
                if fixed_mask.any():
                    raw_dir[fixed_mask] = 0.0
                # Stay strictly within [0, 1] along +/- h * direction.
                h = float(args.gradient_check_step)
                room = np.minimum(latent, 1.0 - latent)
                raw_dir = np.where(room > h, raw_dir, 0.0)
                if np.max(np.abs(raw_dir)) <= 1e-12:
                    raw_dir = np.where(~fixed_mask, 0.5 - latent, 0.0)
                scale = float(np.max(np.abs(raw_dir)))
                direction = raw_dir / max(scale, 1e-15)
            comm.Bcast(direction, root=0)
            h = float(args.gradient_check_step)
            lat_plus = np.clip(latent + h * direction, 0.0, 1.0)
            lat_minus = np.clip(latent - h * direction, 0.0, 1.0)
            actual_delta = lat_plus - lat_minus
            phys_plus = apply_fixed_port_mask(
                np.asarray(mapping(lat_plus.flatten(), beta)).reshape(shape), cfg
            ).astype(np.float64)
            phys_minus = apply_fixed_port_mask(
                np.asarray(mapping(lat_minus.flatten(), beta)).reshape(shape), cfg
            ).astype(np.float64)
            obj_plus, _, _ = _eval_pbs(
                phys_plus, cfg, transpose_model, 0, args.out_dir.name, need_gradient=False
            )
            obj_minus, _, _ = _eval_pbs(
                phys_minus, cfg, transpose_model, 0, args.out_dir.name, need_gradient=False
            )
            passed_flag = np.zeros(1, dtype=np.int32)
            if rank == 0:
                ad = float(np.sum(raw_latent_gradient * (0.5 * actual_delta)))
                fd = float(0.5 * (obj_plus - obj_minus))
                rel_err = abs(ad - fd) / max(abs(ad), abs(fd), 1e-12)
                passed = bool(
                    np.isfinite(ad)
                    and np.isfinite(fd)
                    and (ad * fd > 0.0)
                    and (rel_err <= float(args.gradient_check_max_rel_err))
                )
                check_payload = {
                    "iteration": 1,
                    "beta": float(beta),
                    "step": h,
                    "adjoint": ad,
                    "central_difference": fd,
                    "relative_error": rel_err,
                    "max_relative_error": float(args.gradient_check_max_rel_err),
                    "passed": passed,
                }
                (args.out_dir / "gradient_check.json").write_text(
                    json.dumps(check_payload, indent=2) + "\n", encoding="utf-8"
                )
                print(f"[gradient-check] {json.dumps(check_payload)}", flush=True)
                passed_flag[0] = 1 if passed else 0
            comm.Bcast(passed_flag, root=0)
            if passed_flag[0] == 0:
                if rank == 0:
                    status_path.write_text("failed-gradient-check\n", encoding="utf-8")
                raise RuntimeError(
                    f"PBS adjoint gradient check failed; see {args.out_dir / 'gradient_check.json'}"
                )

        objective_grad_norm = float(np.linalg.norm(physical_gradient))
        latent_gradient = _normalize_gradient(raw_latent_gradient)
        g_solid = 0.0
        g_void = 0.0

        if constrained:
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
            solid_gradient = np.asarray(grad(solid_fun)(flat), dtype=np.float64).reshape(shape)
            void_gradient = np.asarray(grad(void_fun)(flat), dtype=np.float64).reshape(shape)
            latent_gradient = latent_gradient - args.constraint_weight * (
                _normalize_gradient(solid_gradient) + _normalize_gradient(void_gradient)
            )

        if fixed_mask.any():
            latent_gradient[fixed_mask] = 0.0

        selection = float(metrics.get("selection_fom", objective))
        applied_max_delta = 0.0
        binarization = float(np.mean(4.0 * physical * (1.0 - physical)))
        row = {
            "iteration": iteration + 1,
            "stage": stage,
            "beta": beta,
            "objective_fom": objective,
            "selection_fom": selection,
            "fom_te": float(metrics.get("fom_te", float("nan"))),
            "fom_tm": float(metrics.get("fom_tm", float("nan"))),
            "te_desired": float(metrics.get("te_desired", float("nan"))),
            "te_cross": float(metrics.get("te_cross", float("nan"))),
            "tm_desired": float(metrics.get("tm_desired", float("nan"))),
            "tm_cross": float(metrics.get("tm_cross", float("nan"))),
            "te_center_desired": float(metrics.get("te_center_desired", float("nan"))),
            "te_center_cross": float(metrics.get("te_center_cross", float("nan"))),
            "tm_center_desired": float(metrics.get("tm_center_desired", float("nan"))),
            "tm_center_cross": float(metrics.get("tm_center_cross", float("nan"))),
            "solid_constraint": g_solid,
            "void_constraint": g_void,
            "objective_grad_norm": objective_grad_norm,
            "latent_grad_norm": float(np.linalg.norm(raw_latent_gradient)),
            "applied_max_delta": applied_max_delta,
            "solid_fraction": float(np.mean(physical)),
            "binarization": binarization,
        }

        if rank == 0:
            if selection > best_any_selection:
                best_any_selection = selection
                best_any_latent = latent.copy()
                _save_structure(args.out_dir / "best_continuous_structure.npz", physical)
            if (beta >= args.min_selection_beta or binarization <= 0.08) and selection > best_high_beta_selection:
                best_high_beta_selection = selection
                best_high_beta_latent = latent.copy()
                best_high_beta_physical = physical.copy()
                _save_structure(args.out_dir / "best_high_beta_structure.npz", physical)
                _save_structure(args.out_dir / "best_high_beta_structure_bin.npz", physical, True)
                (args.out_dir / "best_high_beta_meta.json").write_text(
                    json.dumps(row, indent=2) + "\n", encoding="utf-8"
                )
            if constrained and selection > best_constrained_selection:
                best_constrained_selection = selection
                best_constrained_latent = latent.copy()
                best_constrained_physical = physical.copy()
                _save_structure(args.out_dir / "best_constrained_structure.npz", physical)
                _save_structure(args.out_dir / "best_constrained_structure_bin.npz", physical, True)
                (args.out_dir / "best_constrained_meta.json").write_text(
                    json.dumps(row, indent=2) + "\n", encoding="utf-8"
                )

            backoff_triggered = (
                float(args.backoff_drop_tol) > 0.0
                and prev_accepted_obj is not None
                and stage == "unconstrained"
                and prev_accepted_stage == "unconstrained"
                and prev_accepted_beta is not None
                and abs(beta - prev_accepted_beta) <= 1e-12
                and objective < prev_accepted_obj - float(args.backoff_drop_tol)
            )
            if iteration + 1 < args.iters:
                lower = np.maximum(0.0, initial_latent - args.trust_radius)
                upper = np.minimum(1.0, initial_latent + args.trust_radius)
                if backoff_triggered:
                    current_lr = max(0.25 * float(args.lr), 0.5 * current_lr)
                    current_max_delta = max(0.25 * float(args.max_delta), 0.5 * current_max_delta)
                    print(
                        f"[pbs-two-stage][backoff] iter={iteration + 1} obj dropped "
                        f"{prev_accepted_obj:.5f} -> {objective:.5f}; reverting and "
                        f"halving lr={current_lr:.4f}, max_delta={current_max_delta:.4f}",
                        flush=True,
                    )
                    first_moment = (1.0 - args.beta1) * prev_accepted_grad
                    second_moment = (1.0 - args.beta2) * np.square(prev_accepted_grad)
                    adam_step = 1
                    moment_hat = first_moment / (1.0 - args.beta1)
                    variance_hat = second_moment / (1.0 - args.beta2)
                    delta = current_lr * moment_hat / (np.sqrt(variance_hat) + args.eps)
                    delta = np.clip(delta, -current_max_delta, current_max_delta)
                    applied_max_delta = float(np.max(np.abs(delta)))
                    latent = np.clip(prev_accepted_latent + delta, lower, upper)
                    latent[fixed_mask] = 1.0
                    row["applied_max_delta"] = applied_max_delta
                else:
                    prev_accepted_latent = latent.copy()
                    prev_accepted_grad = latent_gradient.copy()
                    prev_accepted_obj = float(objective)
                    prev_accepted_beta = float(beta)
                    prev_accepted_stage = stage
                    adam_step += 1
                    first_moment = args.beta1 * first_moment + (1.0 - args.beta1) * latent_gradient
                    second_moment = args.beta2 * second_moment + (1.0 - args.beta2) * np.square(latent_gradient)
                    moment_hat = first_moment / (1.0 - args.beta1 ** adam_step)
                    variance_hat = second_moment / (1.0 - args.beta2 ** adam_step)
                    delta = current_lr * moment_hat / (np.sqrt(variance_hat) + args.eps)
                    delta = np.clip(delta, -current_max_delta, current_max_delta)
                    applied_max_delta = float(np.max(np.abs(delta)))
                    latent = np.clip(latent + delta, lower, upper)
                    latent[fixed_mask] = 1.0
                    row["applied_max_delta"] = applied_max_delta

            exists = history_path.exists()
            with history_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                if not exists:
                    writer.writeheader()
                writer.writerow(row)

            ckpt_payload = dict(
                latent=latent,
                initial_latent=initial_latent,
                first_moment=first_moment,
                second_moment=second_moment,
                next_iter=np.asarray(iteration + 1, dtype=np.int64),
                adam_step=np.asarray(adam_step, dtype=np.int64),
                best_any_selection=np.asarray(best_any_selection),
                best_high_beta_selection=np.asarray(best_high_beta_selection),
                best_constrained_selection=np.asarray(best_constrained_selection),
            )
            if best_any_latent is not None:
                ckpt_payload["best_any_latent"] = best_any_latent
            if best_high_beta_latent is not None:
                ckpt_payload["best_high_beta_latent"] = best_high_beta_latent
            if best_constrained_latent is not None:
                ckpt_payload["best_constrained_latent"] = best_constrained_latent
            if best_high_beta_physical is not None:
                ckpt_payload["best_high_beta_physical"] = best_high_beta_physical
            if best_constrained_physical is not None:
                ckpt_payload["best_constrained_physical"] = best_constrained_physical
            _atomic_npz(checkpoint_path, **ckpt_payload)

            progress = {
                "status": "running",
                "latest": row,
                "best_any_selection_fom": best_any_selection,
                "best_high_beta_selection_fom": best_high_beta_selection,
                "best_constrained_selection_fom": best_constrained_selection,
            }
            (args.out_dir / "progress.json").write_text(
                json.dumps(progress, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"[pbs-two-stage] iter={iteration + 1}/{args.iters} "
                f"stage={stage} beta={beta:g} sel={selection:.5f} "
                f"TE={row['te_desired']*100:.2f}%/{row['te_cross']*100:.2f}% "
                f"TM={row['tm_desired']*100:.2f}%/{row['tm_cross']*100:.2f}% "
                f"g=({g_solid:.2e},{g_void:.2e}) bin={binarization:.3f}",
                flush=True,
            )

        comm.Bcast(latent, root=0)
        comm.Bcast(first_moment, root=0)
        comm.Bcast(second_moment, root=0)
        step_arr = np.asarray([adam_step], dtype=np.int64)
        comm.Bcast(step_arr, root=0)
        adam_step = int(step_arr[0])
        comm.Barrier()

    # End-of-run true binary verification gate (evaluated in lockstep across all MPI ranks).
    candidate_names = []
    candidate_bins = []
    candidate_cont = []
    if rank == 0:
        raw_candidates = [("initial_binary", initial_physical, 0.50)]
        if best_high_beta_physical is not None:
            raw_candidates.extend([
                ("best_high_beta_binary", best_high_beta_physical, 0.50),
                ("best_high_beta_thr047", best_high_beta_physical, 0.47),
                ("best_high_beta_thr053", best_high_beta_physical, 0.53),
            ])
        if best_constrained_physical is not None:
            raw_candidates.extend([
                ("best_constrained_binary", best_constrained_physical, 0.50),
                ("best_constrained_thr047", best_constrained_physical, 0.47),
                ("best_constrained_thr053", best_constrained_physical, 0.53),
            ])
        raw_candidates.extend([
            ("final_binary", last_physical, 0.50),
            ("final_thr047", last_physical, 0.47),
            ("final_thr053", last_physical, 0.53),
        ])
        for name, phys, thr in raw_candidates:
            bmask = apply_fixed_port_mask((phys > thr).astype(np.float64), cfg)
            if any(np.array_equal(bmask, prev) for prev in candidate_bins):
                continue
            candidate_names.append(name)
            candidate_bins.append(bmask)
            candidate_cont.append(phys)

    n_cands = np.asarray([len(candidate_names)], dtype=np.int32)
    comm.Bcast(n_cands, root=0)
    num_candidates = int(n_cands[0])

    eval_records = []
    winner_idx = 0
    winner_selection = float("-inf")

    for idx in range(num_candidates):
        bmask = candidate_bins[idx].copy() if rank == 0 else np.zeros(shape, dtype=np.float64)
        comm.Bcast(bmask, root=0)
        obj_bin, _, m_bin = _eval_pbs(
            bmask, cfg, transpose_model, 0, args.out_dir.name, need_gradient=False
        )
        if rank == 0:
            sel_bin = float(m_bin.get("selection_fom", obj_bin))
            geom = compute_binary_geometry_diagnostics(bmask, cfg)
            rec = {
                "candidate": candidate_names[idx],
                "objective_fom": obj_bin,
                "selection_fom": sel_bin,
                "fom_te": float(m_bin.get("fom_te", float("nan"))),
                "fom_tm": float(m_bin.get("fom_tm", float("nan"))),
                "te_desired": float(m_bin.get("te_desired", float("nan"))),
                "te_cross": float(m_bin.get("te_cross", float("nan"))),
                "tm_desired": float(m_bin.get("tm_desired", float("nan"))),
                "tm_cross": float(m_bin.get("tm_cross", float("nan"))),
                "te_center_desired": float(m_bin.get("te_center_desired", float("nan"))),
                "te_center_cross": float(m_bin.get("te_center_cross", float("nan"))),
                "tm_center_desired": float(m_bin.get("tm_center_desired", float("nan"))),
                "tm_center_cross": float(m_bin.get("tm_center_cross", float("nan"))),
                "geometry": geom,
            }
            eval_records.append(rec)
            print(
                f"[pbs-two-stage][binary-gate] {rec['candidate']}: sel={sel_bin:.5f} "
                f"TE={rec['te_desired']*100:.2f}%/{rec['te_cross']*100:.2f}% "
                f"TM={rec['tm_desired']*100:.2f}%/{rec['tm_cross']*100:.2f}% "
                f"holes={geom['void_components']} bot_void_surv={geom.get('bottom_void_pixel_survival', float('nan'))*100:.1f}%",
                flush=True,
            )
            if sel_bin > winner_selection:
                winner_selection = sel_bin
                winner_idx = idx

    if rank == 0:
        winner_bin = candidate_bins[winner_idx]
        winner_cont = candidate_cont[winner_idx]
        winner_rec = eval_records[winner_idx]
        _save_structure(args.out_dir / "best_structure.npz", winner_cont, binary=False)
        _save_structure(args.out_dir / "best_structure_bin.npz", winner_bin, binary=True)
        final_eval = {
            "winner": winner_rec,
            "candidates": eval_records,
        }
        (args.out_dir / "final_binary_eval.json").write_text(
            json.dumps(final_eval, indent=2) + "\n", encoding="utf-8"
        )
        status_path.write_text("completed\n", encoding="utf-8")
        progress = {
            "status": "completed",
            "iterations": args.iters,
            "best_any_selection_fom": best_any_selection,
            "best_high_beta_selection_fom": best_high_beta_selection,
            "best_constrained_selection_fom": best_constrained_selection,
            "binary_winner": winner_rec,
        }
        (args.out_dir / "progress.json").write_text(
            json.dumps(progress, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(progress, indent=2), flush=True)


if __name__ == "__main__":
    main()
