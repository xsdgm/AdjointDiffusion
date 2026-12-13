"""Second-stage continuous WDM refinement with a branch-balanced soft-min.

This program is intentionally MPI-safe: every rank participates in Meep, while
rank zero owns optimizer updates and atomic checkpoints.  The strict worst-
branch margin remains the best-structure selection metric even though the
smooth soft-min is used for optimization.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from mpi4py import MPI

# Keep the script runnable by path without requiring an editable package install.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guided_diffusion.pbs_builder import apply_fixed_port_mask
from guided_diffusion.pbs_platform import get_pbs_platform_config
from guided_diffusion.simulation import LAST_PBS_METRICS, wdm_sim


def _load_structure(path: Path, sample_index: int) -> np.ndarray:
    with np.load(path) as archive:
        if not archive.files:
            raise ValueError(f"no arrays found in {path}")
        array = np.asarray(archive[archive.files[0]])
    if array.ndim == 4:
        array = array[sample_index, :, :, 0]
    array = np.squeeze(array).astype(np.float64)
    if array.ndim != 2:
        raise ValueError(f"expected a 2D structure after squeeze, got {array.shape}")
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
        payload = (np.clip(structure, 0.0, 1.0) * 255).astype(np.uint8)[
            None, :, :, None
        ]
    _atomic_npz(path, arr_0=payload)


def _metric(name: str, default=float("nan")) -> float:
    value = LAST_PBS_METRICS.get(name, default)
    return float(value) if value not in (None, "") else float(default)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Refine a WDM structure with soft-min adjoint ascent."
    )
    parser.add_argument("--init-npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--platform", default="tfln_70_xcut_zprop")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--max-delta", type=float, default=0.01)
    parser.add_argument("--trust-radius", type=float, default=0.15)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.iters < 1:
        raise ValueError("--iters must be positive")
    if args.lr <= 0 or args.max_delta <= 0 or args.trust_radius <= 0:
        raise ValueError("learning-rate and trust-region values must be positive")

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    cfg = get_pbs_platform_config(args.platform)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.out_dir / "refine_state.npz"
    history_path = args.out_dir / "history.csv"

    initial = _load_structure(args.init_npz, args.sample_index)
    expected_shape = (cfg.grid_nx, cfg.grid_ny)
    if initial.shape != expected_shape:
        raise ValueError(
            f"initial structure shape {initial.shape} does not match {expected_shape}"
        )
    initial = apply_fixed_port_mask(initial, cfg).astype(np.float64)
    structure = initial.copy()
    first_moment = np.zeros_like(structure)
    second_moment = np.zeros_like(structure)
    next_iter = 0
    best_selection = float("-inf")
    best_objective = float("-inf")

    if args.resume and checkpoint_path.exists():
        with np.load(checkpoint_path) as state:
            structure = np.asarray(state["structure"], dtype=np.float64)
            initial = np.asarray(state["initial"], dtype=np.float64)
            first_moment = np.asarray(state["first_moment"], dtype=np.float64)
            second_moment = np.asarray(state["second_moment"], dtype=np.float64)
            next_iter = int(state["next_iter"])
            best_selection = float(state["best_selection"])
            best_objective = float(state["best_objective"])

    if rank == 0:
        config = {
            "init_npz": str(args.init_npz.resolve()),
            "platform": args.platform,
            "shape": list(structure.shape),
            "iterations": args.iters,
            "lr": args.lr,
            "max_delta": args.max_delta,
            "trust_radius": args.trust_radius,
            "objective": os.environ.get("WDM_OBJECTIVE", ""),
            "softmin_tau": os.environ.get("WDM_SOFTMIN_TAU", ""),
            "softmin_sum_weight": os.environ.get("WDM_SOFTMIN_SUM_WEIGHT", ""),
            "throughput_weight": os.environ.get("WDM_THROUGHPUT_WEIGHT", ""),
            "mpi_ranks": comm.Get_size(),
            "resume_from_iteration": next_iter,
        }
        (args.out_dir / "config.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8"
        )
        print(json.dumps(config, indent=2), flush=True)

    if args.dry_run:
        if rank == 0:
            print("dry-run validation passed", flush=True)
        return

    comm.Bcast(structure, root=0)
    fieldnames = [
        "iteration",
        "objective_fom",
        "selection_fom",
        "short_fom",
        "long_fom",
        "short_desired",
        "short_cross",
        "long_desired",
        "long_cross",
        "short_reflection",
        "long_reflection",
        "short_higher_mode",
        "long_higher_mode",
        "short_branch_weight",
        "long_branch_weight",
        "grad_norm",
        "grad_max_abs",
        "applied_max_delta",
        "solid_fraction",
    ]

    for iteration in range(next_iter, args.iters):
        objective, gradient = wdm_sim(
            structure,
            t=max(0, args.iters - iteration - 1),
            exp_name=args.out_dir.name,
            prop_dir="wdm",
            save_inter=False,
            interval=1,
            flag_last=False,
            platform=args.platform,
        )
        objective = float(np.asarray(objective).reshape(-1)[0])
        gradient = np.asarray(gradient, dtype=np.float64).reshape(structure.shape)
        selection = _metric("selection_fom")
        grad_norm = float(np.linalg.norm(gradient))
        grad_max_abs = float(np.max(np.abs(gradient)))
        applied_max_delta = 0.0

        if rank == 0:
            row = {
                "iteration": iteration,
                "objective_fom": objective,
                "selection_fom": selection,
                "short_fom": _metric("wdm_short_selection_fom"),
                "long_fom": _metric("wdm_long_selection_fom"),
                "short_desired": _metric("wdm_short_desired"),
                "short_cross": _metric("wdm_short_cross"),
                "long_desired": _metric("wdm_long_desired"),
                "long_cross": _metric("wdm_long_cross"),
                "short_reflection": _metric("wdm_short_reflection"),
                "long_reflection": _metric("wdm_long_reflection"),
                "short_higher_mode": _metric("wdm_short_higher_mode"),
                "long_higher_mode": _metric("wdm_long_higher_mode"),
                "short_branch_weight": _metric("wdm_short_branch_weight"),
                "long_branch_weight": _metric("wdm_long_branch_weight"),
                "grad_norm": grad_norm,
                "grad_max_abs": grad_max_abs,
                "applied_max_delta": applied_max_delta,
                "solid_fraction": float(np.mean(structure)),
            }

            if selection > best_selection:
                best_selection = selection
                best_objective = objective
                _save_structure(args.out_dir / "best_structure.npz", structure)
                _save_structure(
                    args.out_dir / "best_structure_bin.npz", structure, binary=True
                )
                (args.out_dir / "best_meta.json").write_text(
                    json.dumps({**row, "source": "continuous_softmin_refine"}, indent=2),
                    encoding="utf-8",
                )

            if iteration + 1 < args.iters:
                adam_step = iteration + 1
                first_moment = (
                    args.beta1 * first_moment + (1.0 - args.beta1) * gradient
                )
                second_moment = (
                    args.beta2 * second_moment
                    + (1.0 - args.beta2) * np.square(gradient)
                )
                moment_hat = first_moment / (1.0 - args.beta1**adam_step)
                variance_hat = second_moment / (1.0 - args.beta2**adam_step)
                delta = args.lr * moment_hat / (np.sqrt(variance_hat) + args.eps)
                delta = np.clip(delta, -args.max_delta, args.max_delta)
                applied_max_delta = float(np.max(np.abs(delta)))
                lower = np.maximum(0.0, initial - args.trust_radius)
                upper = np.minimum(1.0, initial + args.trust_radius)
                structure = np.clip(structure + delta, lower, upper)
                structure = apply_fixed_port_mask(structure, cfg).astype(np.float64)
                row["applied_max_delta"] = applied_max_delta

            history_exists = history_path.exists()
            with history_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                if not history_exists:
                    writer.writeheader()
                writer.writerow(row)

            _atomic_npz(
                checkpoint_path,
                structure=structure,
                initial=initial,
                first_moment=first_moment,
                second_moment=second_moment,
                next_iter=np.asarray(iteration + 1, dtype=np.int64),
                best_selection=np.asarray(best_selection),
                best_objective=np.asarray(best_objective),
            )
            print(
                f"[refine] iter={iteration + 1}/{args.iters} "
                f"objective={objective:.8g} selection={selection:.8g} "
                f"short={row['short_fom']:.8g} long={row['long_fom']:.8g} "
                f"grad_norm={grad_norm:.6g} delta={applied_max_delta:.6g} "
                f"best={best_selection:.8g}",
                flush=True,
            )

        comm.Bcast(structure, root=0)
        comm.Barrier()

    if rank == 0:
        print(
            f"[refine] complete best_selection={best_selection:.8g} "
            f"best_objective={best_objective:.8g}",
            flush=True,
        )


if __name__ == "__main__":
    main()
