#!/usr/bin/env python3
"""Parallel 4-channel BEI adjoint optimizer for the 48x48 um 400/200 TFLN WDM.

Spawns 4 persistent MPI worker processes (one per wavelength band: 1530, 1550,
1570, 1590 nm), combines their objectives with an exact differentiable 4-way
softmin + mean, applies conic filtering + tanh projection + final-stage DRC
constraints, runs an optional central finite-difference gradient gate, and ends
with a true binary {0, 1} multi-threshold verification gate.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import autograd.numpy as npa
from autograd import grad, tensor_jacobian_product
import meep.adjoint as mpa
import numpy as np
from scipy.optimize import Bounds, minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guided_diffusion.pbs_builder import apply_fixed_port_mask, get_fixed_port_mask
from guided_diffusion.pbs_platform import get_pbs_platform_config


RESULT_PREFIX = "JSON_RESULT:"


def _load_structure(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
    else:
        with np.load(path) as archive:
            key = "arr_0" if "arr_0" in archive.files else archive.files[0]
            arr = np.asarray(archive[key])
    arr = np.squeeze(arr).astype(np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D structure array in {path}, got {arr.shape}")
    if np.nanmax(arr) > 1.0:
        arr = arr / 255.0
    return np.clip(np.nan_to_num(arr, nan=0.5), 0.0, 1.0)


def _atomic_npz(path: Path, **arrays) -> None:
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _atomic_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def _save_structure(path: Path, structure: np.ndarray, binary: bool = False) -> None:
    if binary:
        payload = ((structure > 0.5).astype(np.uint8) * 255)[None, :, :, None]
    else:
        payload = np.rint(np.clip(structure, 0.0, 1.0) * 255.0).astype(np.uint8)[
            None, :, :, None
        ]
    _atomic_npz(path, arr_0=payload)


def _normalize_inf(arr: np.ndarray) -> np.ndarray:
    scale = float(np.max(np.abs(arr)))
    return arr / max(scale, 1e-15)


def _normalize_rms(arr: np.ndarray) -> np.ndarray:
    rms = float(np.sqrt(np.mean(np.square(arr))))
    return arr / max(rms, 1e-15)


def _normalize_grad(arr: np.ndarray, mode: str) -> np.ndarray:
    if mode == "rms":
        return _normalize_rms(arr)
    if mode == "inf":
        return _normalize_inf(arr)
    if mode == "none":
        return arr
    raise ValueError(f"Unsupported grad_norm_mode: {mode!r}")


def _softmin_four(j_vals: np.ndarray, tau: float, sum_weight: float) -> tuple[float, np.ndarray]:
    logits = -j_vals / tau
    shift = float(np.max(logits))
    exp_l = np.exp(logits - shift)
    soft_w = exp_l / float(np.sum(exp_l))
    fom = (
        -tau * (shift + math.log(float(np.sum(exp_l))))
        + tau * math.log(float(len(j_vals)))
        + sum_weight * float(np.mean(j_vals))
    )
    weights = soft_w + sum_weight / float(len(j_vals))
    return float(fom), weights


def _combine_channels(
    j_vals: np.ndarray, combine_mode: str, tau: float, sum_weight: float
) -> tuple[float, np.ndarray]:
    if combine_mode == "mean":
        n = float(len(j_vals))
        return float(np.mean(j_vals)), np.full(len(j_vals), 1.0 / n, dtype=np.float64)
    return _softmin_four(j_vals, tau, sum_weight)


class WorkerPool:
    def __init__(
        self,
        n_channels: int,
        mpi_bin: str,
        py_bin: str,
        mpi_per_channel: int,
        platform: str,
        out_dir: Path,
        target_error_scale: float,
        crosstalk_scale: float,
        smoothmax_tau: float,
        sum_weight: float,
        cross_weight: float,
        objective_mode: str,
        env_ld: str,
    ) -> None:
        self.n_channels = n_channels
        self.out_dir = out_dir
        self.procs: list[subprocess.Popen] = []
        self.stderr_files = []
        worker_script = REPO_ROOT / "scripts/wdm/wdm4_channel_worker.py"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["MPLCONFIGDIR"] = env.get("MPLCONFIGDIR", "/tmp/matplotlib-codex")
        env["PYTHONPATH"] = str(REPO_ROOT)
        if env_ld:
            env["LD_LIBRARY_PATH"] = env_ld

        for ch in range(n_channels):
            err_path = out_dir / f"worker_ch{ch}.stderr.log"
            err_f = err_path.open("a", encoding="utf-8")
            self.stderr_files.append(err_f)
            if mpi_per_channel > 1:
                cmd = [mpi_bin, "-n", str(mpi_per_channel)]
            else:
                cmd = []
            cmd.extend([
                py_bin,
                "-u",
                str(worker_script),
                "--channel-idx",
                str(ch),
                "--platform",
                platform,
                "--target-error-scale",
                str(target_error_scale),
                "--crosstalk-scale",
                str(crosstalk_scale),
                "--smoothmax-tau",
                str(smoothmax_tau),
                "--sum-weight",
                str(sum_weight),
                "--cross-weight",
                str(cross_weight),
                "--objective-mode",
                str(objective_mode),
            ])
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err_f,
                text=True,
                bufsize=1,
                env=env,
            )
            self.procs.append(proc)

        for ch in range(n_channels):
            msg = self._read_result(ch)
            if msg.get("status") != "ready":
                raise RuntimeError(f"Worker ch{ch} failed to start: {msg}")
            print(
                f"[pool] worker ch{ch} ready: wl={msg['wavelength_um']} um "
                f"mpi={msg['mpi_ranks']} half_run={msg['half_run_um']:.5f} um",
                flush=True,
            )

    def _read_result(self, ch: int) -> dict:
        proc = self.procs[ch]
        assert proc.stdout is not None
        while True:
            line = proc.stdout.readline()
            if not line:
                rc = proc.poll()
                raise RuntimeError(
                    f"Worker ch{ch} exited unexpectedly (rc={rc}); check {self.out_dir / f'worker_ch{ch}.stderr.log'}"
                )
            if line.startswith(RESULT_PREFIX):
                return json.loads(line[len(RESULT_PREFIX) :])

    def evaluate(
        self,
        physical: np.ndarray,
        resolution: float,
        max_run_time: float,
        band_half_nm: float,
        need_gradient: bool,
        decay_by: float,
        source_width: float,
        subpixel_tol: float,
        subpixel_maxeval: int,
    ) -> tuple[list[dict], list[np.ndarray]]:
        struct_path = self.out_dir / "_eval_struct.npy"
        _atomic_npy(struct_path, np.asarray(physical, dtype=np.float64))
        grad_paths = [self.out_dir / f"_grad_ch{ch}.npy" for ch in range(self.n_channels)]

        for ch in range(self.n_channels):
            proc = self.procs[ch]
            assert proc.stdin is not None
            payload = {
                "op": "eval",
                "struct_path": str(struct_path),
                "grad_out_path": str(grad_paths[ch]) if need_gradient else "",
                "resolution": resolution,
                "max_run_time": max_run_time,
                "band_half_nm": band_half_nm,
                "need_gradient": need_gradient,
                "decay_by": decay_by,
                "source_width": source_width,
                "subpixel_tol": subpixel_tol,
                "subpixel_maxeval": subpixel_maxeval,
            }
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()

        results = []
        grads = []
        for ch in range(self.n_channels):
            msg = self._read_result(ch)
            if msg.get("status") != "ok":
                raise RuntimeError(f"Worker ch{ch} eval failed: {msg}")
            results.append(msg)
            if need_gradient:
                grads.append(np.asarray(np.load(grad_paths[ch]), dtype=np.float64))
        return results, grads

    def close(self) -> None:
        for ch, proc in enumerate(self.procs):
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
                    proc.stdin.flush()
            except Exception:
                pass
        for proc in self.procs:
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
        for f in self.stderr_files:
            try:
                f.close()
            except Exception:
                pass


def _summarize_metrics(results: list[dict]) -> dict:
    t_mat = np.array([r["center_trans"] for r in results], dtype=np.float64)
    diag = np.diag(t_mat)
    xt_list = []
    er_list = []
    for k in range(4):
        others = [t_mat[k, j] for j in range(4) if j != k]
        max_xt = max(others)
        xt_list.append(max_xt)
        er_list.append(10.0 * math.log10(max(diag[k], 1e-12) / max(max_xt, 1e-12)))
    return {
        "trans_matrix": t_mat.tolist(),
        "desired": diag.tolist(),
        "max_xt_per_ch": xt_list,
        "er_db_per_ch": er_list,
        "min_desired": float(np.min(diag)),
        "mean_desired": float(np.mean(diag)),
        "max_xt": float(np.max(xt_list)),
        "worst_er_db": float(np.min(er_list)),
        "mean_refl": float(np.mean([r["reflection"] for r in results])),
        "band_min_desired": float(min(r["band_min_desired"] for r in results)),
        "band_max_cross": float(max(r["band_max_cross"] for r in results)),
        "j_vals": [float(r["j_k"]) for r in results],
        "max_worker_s": float(max(r["elapsed_s"] for r in results)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-npz", type=Path, required=True)
    parser.add_argument("--init-from-latent-state", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--platform", default="tfln_xcut_bei_400_200_wdm4_48x48")
    parser.add_argument("--mpi-per-channel", type=int, default=3)
    parser.add_argument("--resolution", type=float, default=12)
    parser.add_argument("--max-run-time", type=float, default=260.0)
    parser.add_argument("--band-half-nm", type=float, default=3.0)
    parser.add_argument("--decay-by", type=float, default=1e-8)
    parser.add_argument("--source-width", type=float, default=0.25)
    parser.add_argument("--subpixel-tol", type=float, default=1e-3)
    parser.add_argument("--subpixel-maxeval", type=int, default=10000)
    parser.add_argument("--iters", type=int, default=90)
    parser.add_argument("--constraint-start", type=int, default=90)
    parser.add_argument("--filter-radius-um", type=float, default=0.24)
    parser.add_argument("--projection-beta-start", type=float, default=2.0)
    parser.add_argument("--projection-period", type=int, default=30)
    parser.add_argument("--projection-beta-max", type=float, default=64.0)
    parser.add_argument("--min-selection-beta", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=0.025)
    parser.add_argument("--max-delta", type=float, default=0.030)
    parser.add_argument("--trust-radius", type=float, default=1.0)
    parser.add_argument("--beta1", type=float, default=0.75)
    parser.add_argument("--beta2", type=float, default=0.99)
    parser.add_argument("--eps", type=float, default=0.05)
    parser.add_argument("--backoff-drop-tol", type=float, default=0.12)
    parser.add_argument(
        "--grad-norm-mode",
        choices=("rms", "inf", "none"),
        default="rms",
        help="Gradient normalization mode before Adam / DRC combination.",
    )
    parser.add_argument(
        "--optimizer",
        choices=("adam", "lbfgsb"),
        default="adam",
        help="Optimization algorithm: 'adam' or bound-constrained 'lbfgsb'.",
    )
    parser.add_argument(
        "--beta-schedule",
        default="",
        help="Comma-separated beta:max_evals pairs for --optimizer lbfgsb (e.g. '4:25,8:25,16:20').",
    )
    parser.add_argument("--lbfgs-maxcor", type=int, default=10)
    parser.add_argument("--lbfgs-maxls", type=int, default=6)
    parser.add_argument("--drc-on-last-stage", action="store_true")
    parser.add_argument("--drc-target-ratio", type=float, default=0.25)
    parser.add_argument("--target-error-scale", type=float, default=0.5)
    parser.add_argument("--crosstalk-scale", type=float, default=0.08)
    parser.add_argument("--smoothmax-tau", type=float, default=0.10)
    parser.add_argument("--sum-weight", type=float, default=0.25)
    parser.add_argument("--cross-weight", type=float, default=1.5)
    parser.add_argument(
        "--objective-mode",
        choices=("smoothmax", "quadratic"),
        default="smoothmax",
    )
    parser.add_argument(
        "--channel-combine",
        choices=("auto", "softmin", "mean"),
        default="auto",
    )
    parser.add_argument("--eta-e", type=float, default=0.75)
    parser.add_argument("--eta-d", type=float, default=0.25)
    parser.add_argument("--constraint-c", type=float, default=1e-7)
    parser.add_argument("--constraint-weight", type=float, default=0.30)
    parser.add_argument("--check-gradient", action="store_true")
    parser.add_argument("--gradient-check-step", type=float, default=2e-3)
    parser.add_argument("--gradient-check-max-rel-err", type=float, default=0.15)
    parser.add_argument("--run-binary-gate", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_pbs_platform_config(args.platform)
    shape = (cfg.grid_nx, cfg.grid_ny)
    size_x = float(cfg.design_region_size_x_um or cfg.design_region_size_um)
    size_y = float(cfg.design_region_size_y_um or cfg.design_region_size_um)
    design_resolution = ((cfg.grid_nx - 1) / size_x, (cfg.grid_ny - 1) / size_y)
    fixed_mask = get_fixed_port_mask(cfg)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.out_dir / "refine_state.npz"
    history_path = args.out_dir / "history.csv"
    status_path = args.out_dir / "status.txt"
    progress_path = args.out_dir / "progress.json"

    def beta_for(iteration: int) -> float:
        exponent = iteration // args.projection_period
        return min(args.projection_beta_start * (2.0 ** exponent), args.projection_beta_max)

    def filter_f(x):
        return mpa.conic_filter(x, args.filter_radius_um, size_x, size_y, design_resolution)

    def mapping(x, beta):
        filtered = filter_f(x)
        return mpa.tanh_projection(filtered, beta, 0.5).reshape(shape).flatten()

    if args.init_from_latent_state is not None and not (args.resume and checkpoint_path.exists()):
        with np.load(args.init_from_latent_state) as st:
            key = next(
                k for k in ("best_high_beta_latent", "best_any_latent", "latent")
                if k in st.files
            )
            loaded_latent = np.asarray(st[key], dtype=np.float64).reshape(shape)
        latent = np.clip(loaded_latent, 0.02, 0.98)
    else:
        init_phys = apply_fixed_port_mask(_load_structure(args.init_npz), cfg).astype(np.float64)
        latent = np.clip(init_phys, 0.02, 0.98)
    if fixed_mask.any():
        latent[fixed_mask] = 1.0

    initial_latent = latent.copy()
    first_moment = np.zeros_like(latent)
    second_moment = np.zeros_like(latent)
    next_iter = 0
    adam_step = 0
    best_any_fom = float("-inf")
    best_high_beta_fom = float("-inf")
    best_any_latent = latent.copy()
    best_high_beta_latent = latent.copy()
    best_any_physical = apply_fixed_port_mask(
        np.asarray(mapping(latent.flatten(), beta_for(0))).reshape(shape), cfg
    )
    best_high_beta_physical = best_any_physical.copy()

    if args.resume and checkpoint_path.exists():
        with np.load(checkpoint_path) as st:
            latent = np.asarray(st["latent"], dtype=np.float64)
            initial_latent = np.asarray(st["initial_latent"], dtype=np.float64)
            first_moment = np.asarray(st["first_moment"], dtype=np.float64)
            second_moment = np.asarray(st["second_moment"], dtype=np.float64)
            next_iter = int(st["next_iter"])
            adam_step = int(st["adam_step"])
            best_any_fom = float(st["best_any_fom"])
            best_high_beta_fom = float(st["best_high_beta_fom"])
            best_any_latent = np.asarray(st["best_any_latent"], dtype=np.float64)
            best_high_beta_latent = np.asarray(st["best_high_beta_latent"], dtype=np.float64)
            best_any_physical = np.asarray(st["best_any_physical"], dtype=np.float64)
            best_high_beta_physical = np.asarray(st["best_high_beta_physical"], dtype=np.float64)

    combine_mode = (
        ("mean" if args.objective_mode == "quadratic" else "softmin")
        if args.channel_combine == "auto"
        else args.channel_combine
    )
    config = {
        "platform": args.platform,
        "objective_mode": args.objective_mode,
        "channel_combine": combine_mode,
        "shape": list(shape),
        "mpi_per_channel": args.mpi_per_channel,
        "resolution": args.resolution,
        "max_run_time": args.max_run_time,
        "band_half_nm": args.band_half_nm,
        "iters": args.iters,
        "constraint_start": args.constraint_start,
        "filter_radius_um": args.filter_radius_um,
        "beta_schedule": {
            "start": args.projection_beta_start,
            "period": args.projection_period,
            "max": args.projection_beta_max,
            "min_selection_beta": args.min_selection_beta,
        },
        "optimizer": {
            "name": args.optimizer,
            "grad_norm_mode": args.grad_norm_mode,
            "beta_schedule": args.beta_schedule,
            "lbfgs_maxcor": args.lbfgs_maxcor,
            "lbfgs_maxls": args.lbfgs_maxls,
            "drc_on_last_stage": args.drc_on_last_stage,
            "drc_target_ratio": args.drc_target_ratio,
            "lr": args.lr,
            "max_delta": args.max_delta,
            "trust_radius": args.trust_radius,
            "beta1": args.beta1,
            "beta2": args.beta2,
            "eps": args.eps,
            "backoff_drop_tol": args.backoff_drop_tol,
        },
        "objective": {
            "target_error_scale": args.target_error_scale,
            "crosstalk_scale": args.crosstalk_scale,
            "smoothmax_tau": args.smoothmax_tau,
            "sum_weight": args.sum_weight,
            "cross_weight": args.cross_weight,
        },
        "drc": {
            "eta_e": args.eta_e,
            "eta_d": args.eta_d,
            "c": args.constraint_c,
            "constraint_weight": args.constraint_weight,
        },
    }
    (args.out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    status_path.write_text("running\n", encoding="utf-8")

    py_bin = sys.executable
    mpi_bin = str(Path(py_bin).parent / "mpiexec")
    env_ld = os.environ.get("LD_LIBRARY_PATH", "")

    pool = WorkerPool(
        n_channels=4,
        mpi_bin=mpi_bin,
        py_bin=py_bin,
        mpi_per_channel=args.mpi_per_channel,
        platform=args.platform,
        out_dir=args.out_dir,
        target_error_scale=args.target_error_scale,
        crosstalk_scale=args.crosstalk_scale,
        smoothmax_tau=args.smoothmax_tau,
        sum_weight=args.sum_weight,
        cross_weight=args.cross_weight,
        objective_mode=args.objective_mode,
        env_ld=env_ld,
    )

    fields = [
        "iteration", "stage", "beta", "fom",
        "j0", "j1", "j2", "j3",
        "t0", "t1", "t2", "t3",
        "xt0", "xt1", "xt2", "xt3",
        "er0_db", "er1_db", "er2_db", "er3_db",
        "min_desired", "mean_desired", "max_xt", "worst_er_db",
        "band_min_desired", "band_max_cross", "mean_refl",
        "solid_constraint", "void_constraint",
        "phys_grad_norm", "latent_grad_norm", "lr", "max_delta",
        "solid_fraction", "binarization", "elapsed_s", "max_worker_s",
    ]

    try:
        # Optional pre-flight central finite-difference gradient check.
        if args.check_gradient and next_iter == 0:
            print("[grad-check] running full-chain central FD check...", flush=True)
            beta0 = beta_for(0)
            phys0 = apply_fixed_port_mask(
                np.asarray(mapping(latent.flatten(), beta0)).reshape(shape), cfg
            ).astype(np.float64)
            res0, grads0 = pool.evaluate(
                phys0,
                resolution=args.resolution,
                max_run_time=args.max_run_time,
                band_half_nm=args.band_half_nm,
                need_gradient=True,
                decay_by=args.decay_by,
                source_width=args.source_width,
                subpixel_tol=args.subpixel_tol,
                subpixel_maxeval=args.subpixel_maxeval,
            )
            j0 = np.array([r["j_k"] for r in res0], dtype=np.float64)
            fom0, w0 = _combine_channels(j0, combine_mode, args.smoothmax_tau, args.sum_weight)
            g_phys0 = sum(w0[k] * grads0[k] for k in range(4))
            g_phys0[fixed_mask] = 0.0
            g_lat0 = np.asarray(
                tensor_jacobian_product(mapping, 0)(
                    latent.flatten(), beta0, g_phys0.flatten()
                ),
                dtype=np.float64,
            ).reshape(shape)
            g_lat0[fixed_mask] = 0.0

            h = float(args.gradient_check_step)
            direction = _normalize_inf(g_lat0)
            # Zero out components too close to bounds so +h and -h are symmetric.
            interior = (latent > h + 1e-6) & (latent < 1.0 - h - 1e-6) & (~fixed_mask)
            direction = np.where(interior, direction, 0.0)
            adj_dir = float(np.sum(g_lat0 * direction))

            phys_p = apply_fixed_port_mask(
                np.asarray(mapping((latent + h * direction).flatten(), beta0)).reshape(shape), cfg
            )
            phys_m = apply_fixed_port_mask(
                np.asarray(mapping((latent - h * direction).flatten(), beta0)).reshape(shape), cfg
            )
            res_p, _ = pool.evaluate(
                phys_p, args.resolution, args.max_run_time, args.band_half_nm,
                False, args.decay_by, args.source_width, args.subpixel_tol, args.subpixel_maxeval,
            )
            res_m, _ = pool.evaluate(
                phys_m, args.resolution, args.max_run_time, args.band_half_nm,
                False, args.decay_by, args.source_width, args.subpixel_tol, args.subpixel_maxeval,
            )
            fom_p, _ = _combine_channels(np.array([r["j_k"] for r in res_p]), combine_mode, args.smoothmax_tau, args.sum_weight)
            fom_m, _ = _combine_channels(np.array([r["j_k"] for r in res_m]), combine_mode, args.smoothmax_tau, args.sum_weight)
            fd_dir = (fom_p - fom_m) / (2.0 * h)
            rel_err = abs(adj_dir - fd_dir) / max(abs(adj_dir), abs(fd_dir), 1e-12)
            # Also report per-channel sign & rel err.
            ch_checks = []
            for k in range(4):
                gk_lat = np.asarray(
                    tensor_jacobian_product(mapping, 0)(
                        latent.flatten(), beta0, np.where(fixed_mask, 0.0, grads0[k]).flatten()
                    ),
                    dtype=np.float64,
                ).reshape(shape)
                a_k = float(np.sum(gk_lat * direction))
                fd_k = (res_p[k]["j_k"] - res_m[k]["j_k"]) / (2.0 * h)
                re_k = abs(a_k - fd_k) / max(abs(a_k), abs(fd_k), 1e-12)
                ch_checks.append({"ch": k, "adj": a_k, "fd": fd_k, "rel_err": re_k})
            check_report = {
                "step_h": h,
                "fom0": fom0,
                "fom_plus": fom_p,
                "fom_minus": fom_m,
                "adj_dir": adj_dir,
                "fd_dir": fd_dir,
                "rel_err": rel_err,
                "channels": ch_checks,
            }
            (args.out_dir / "gradient_check.json").write_text(
                json.dumps(check_report, indent=2) + "\n", encoding="utf-8"
            )
            print("[grad-check] " + json.dumps(check_report), flush=True)
            if rel_err > args.gradient_check_max_rel_err or adj_dir * fd_dir <= 0.0:
                status_path.write_text("failed-gradient-check\n", encoding="utf-8")
                raise RuntimeError(
                    f"Gradient check FAILED: rel_err={rel_err:.4f}, adj={adj_dir:.4e}, fd={fd_dir:.4e}"
                )

        if args.optimizer == "lbfgsb":
            if not args.beta_schedule.strip():
                raise ValueError("--optimizer lbfgsb requires --beta-schedule (e.g. '4:25,8:25,16:20')")
            beta_stages = []
            for part in args.beta_schedule.split(","):
                part = part.strip()
                if not part:
                    continue
                b_str, n_str = part.split(":", 1)
                beta_stages.append((float(b_str.strip()), int(n_str.strip())))
            if not beta_stages:
                raise ValueError("Parsed empty --beta-schedule")

            lower_2d = np.maximum(0.0, initial_latent - args.trust_radius)
            upper_2d = np.minimum(1.0, initial_latent + args.trust_radius)
            lower_2d[fixed_mask] = 1.0
            upper_2d[fixed_mask] = 1.0
            bounds = Bounds(lower_2d.ravel(), upper_2d.ravel(), keep_feasible=True)

            global_eval = 0
            total_budget = sum(n for _, n in beta_stages)
            cur_latent = latent.copy()

            for s_idx, (beta_val, stage_budget) in enumerate(beta_stages):
                drc_active = bool(args.drc_on_last_stage and (s_idx == len(beta_stages) - 1))
                stage_name = "constrained" if drc_active else "unconstrained"
                w_drc = None
                stage_evals = 0
                stage_best_loss = float("inf")
                stage_best_latent = cur_latent.copy()
                stage_best_fom = float("-inf")
                print(
                    f"[lbfgsb] stage {s_idx+1}/{len(beta_stages)}: "
                    f"beta={beta_val:g} budget={stage_budget} drc={drc_active}",
                    flush=True,
                )

                threshold_f = lambda x, _b=beta_val: mpa.tanh_projection(x, _b, 0.5)
                solid_fun = lambda x, _tf=threshold_f: mpa.constraint_solid(
                    x, args.constraint_c, args.eta_e, filter_f, _tf, design_resolution
                )
                void_fun = lambda x, _tf=threshold_f: mpa.constraint_void(
                    x, args.constraint_c, args.eta_d, filter_f, _tf, design_resolution
                )

                def fun_and_grad(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
                    nonlocal global_eval, stage_evals, w_drc
                    nonlocal stage_best_loss, stage_best_latent, stage_best_fom
                    nonlocal best_any_fom, best_any_latent, best_any_physical
                    nonlocal best_high_beta_fom, best_high_beta_latent, best_high_beta_physical

                    t_eval = time.time()
                    global_eval += 1
                    stage_evals += 1
                    x_2d = np.clip(x_flat.reshape(shape), lower_2d, upper_2d)
                    if fixed_mask.any():
                        x_2d[fixed_mask] = 1.0

                    physical = apply_fixed_port_mask(
                        np.asarray(mapping(x_2d.ravel(), beta_val)).reshape(shape), cfg
                    ).astype(np.float64)

                    results, grads = pool.evaluate(
                        physical=physical,
                        resolution=args.resolution,
                        max_run_time=args.max_run_time,
                        band_half_nm=args.band_half_nm,
                        need_gradient=True,
                        decay_by=args.decay_by,
                        source_width=args.source_width,
                        subpixel_tol=args.subpixel_tol,
                        subpixel_maxeval=args.subpixel_maxeval,
                    )
                    j_vals = np.array([r["j_k"] for r in results], dtype=np.float64)
                    fom, ch_weights = _combine_channels(j_vals, combine_mode, args.smoothmax_tau, args.sum_weight)
                    metrics = _summarize_metrics(results)

                    g_phys = sum(ch_weights[k] * grads[k] for k in range(4))
                    g_phys[fixed_mask] = 0.0
                    g_lat = np.asarray(
                        tensor_jacobian_product(mapping, 0)(
                            x_2d.ravel(), beta_val, g_phys.ravel()
                        ),
                        dtype=np.float64,
                    ).reshape(shape)
                    g_lat[fixed_mask] = 0.0
                    phys_grad_norm = float(np.linalg.norm(g_phys))

                    g_solid = 0.0
                    g_void = 0.0
                    loss = -fom
                    grad_loss = -g_lat.copy()
                    if drc_active:
                        flat = x_2d.ravel()
                        g_solid = float(solid_fun(flat))
                        g_void = float(void_fun(flat))
                        if w_drc is None:
                            w_drc = float(
                                np.clip(
                                    args.drc_target_ratio
                                    * max(0.5, abs(fom))
                                    / max(g_solid + g_void, 1e-4),
                                    1.0,
                                    200.0,
                                )
                            )
                            print(
                                f"[lbfgsb] DRC activated: g_solid0={g_solid:.4e} "
                                f"g_void0={g_void:.4e} fom0={fom:.4f} -> fixed w_drc={w_drc:.4f}",
                                flush=True,
                            )
                        solid_grad = np.asarray(grad(solid_fun)(flat), dtype=np.float64).reshape(shape)
                        void_grad = np.asarray(grad(void_fun)(flat), dtype=np.float64).reshape(shape)
                        loss = loss + w_drc * (g_solid + g_void)
                        grad_loss = grad_loss + w_drc * (solid_grad + void_grad)
                        grad_loss[fixed_mask] = 0.0

                    latent_grad_norm = float(np.linalg.norm(grad_loss))
                    elapsed_s = time.time() - t_eval
                    binarization = float(np.mean(4.0 * physical * (1.0 - physical)))

                    if loss < stage_best_loss:
                        stage_best_loss = loss
                        stage_best_latent = x_2d.copy()
                        stage_best_fom = fom

                    row = {
                        "iteration": global_eval,
                        "stage": stage_name,
                        "beta": beta_val,
                        "fom": fom,
                        "j0": float(j_vals[0]), "j1": float(j_vals[1]),
                        "j2": float(j_vals[2]), "j3": float(j_vals[3]),
                        "t0": metrics["desired"][0], "t1": metrics["desired"][1],
                        "t2": metrics["desired"][2], "t3": metrics["desired"][3],
                        "xt0": metrics["max_xt_per_ch"][0], "xt1": metrics["max_xt_per_ch"][1],
                        "xt2": metrics["max_xt_per_ch"][2], "xt3": metrics["max_xt_per_ch"][3],
                        "er0_db": metrics["er_db_per_ch"][0], "er1_db": metrics["er_db_per_ch"][1],
                        "er2_db": metrics["er_db_per_ch"][2], "er3_db": metrics["er_db_per_ch"][3],
                        "min_desired": metrics["min_desired"],
                        "mean_desired": metrics["mean_desired"],
                        "max_xt": metrics["max_xt"],
                        "worst_er_db": metrics["worst_er_db"],
                        "band_min_desired": metrics["band_min_desired"],
                        "band_max_cross": metrics["band_max_cross"],
                        "mean_refl": metrics["mean_refl"],
                        "solid_constraint": g_solid,
                        "void_constraint": g_void,
                        "phys_grad_norm": phys_grad_norm,
                        "latent_grad_norm": latent_grad_norm,
                        "lr": 0.0 if w_drc is None else w_drc,
                        "max_delta": float(np.max(np.abs(x_2d - cur_latent))),
                        "solid_fraction": float(np.mean(physical)),
                        "binarization": binarization,
                        "elapsed_s": elapsed_s,
                        "max_worker_s": metrics["max_worker_s"],
                    }

                    if fom > best_any_fom:
                        best_any_fom = fom
                        best_any_latent = x_2d.copy()
                        best_any_physical = physical.copy()
                        _save_structure(args.out_dir / "best_any_structure.npz", physical)
                        _save_structure(args.out_dir / "best_any_structure_bin.npz", physical, True)

                    if beta_val >= args.min_selection_beta and fom > best_high_beta_fom:
                        best_high_beta_fom = fom
                        best_high_beta_latent = x_2d.copy()
                        best_high_beta_physical = physical.copy()
                        _save_structure(args.out_dir / "best_structure.npz", physical)
                        _save_structure(args.out_dir / "best_structure_bin.npz", physical, True)
                        meta = dict(row)
                        meta["trans_matrix"] = metrics["trans_matrix"]
                        (args.out_dir / "best_meta.json").write_text(
                            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
                        )

                    exists = history_path.exists()
                    with history_path.open("a", newline="", encoding="utf-8") as handle:
                        writer = csv.DictWriter(handle, fieldnames=fields)
                        if not exists:
                            writer.writeheader()
                        writer.writerow(row)

                    _atomic_npz(
                        checkpoint_path,
                        latent=stage_best_latent,
                        initial_latent=initial_latent,
                        first_moment=first_moment,
                        second_moment=second_moment,
                        next_iter=np.asarray(global_eval, dtype=np.int64),
                        adam_step=np.asarray(0, dtype=np.int64),
                        best_any_fom=np.asarray(best_any_fom),
                        best_high_beta_fom=np.asarray(best_high_beta_fom),
                        best_any_latent=best_any_latent,
                        best_high_beta_latent=best_high_beta_latent,
                        best_any_physical=best_any_physical,
                        best_high_beta_physical=best_high_beta_physical,
                    )
                    progress = {
                        "status": "running",
                        "latest": row,
                        "best_any_fom": best_any_fom,
                        "best_high_beta_fom": best_high_beta_fom,
                        "stage_best_fom": stage_best_fom,
                        "drc_weight": w_drc,
                    }
                    progress_path.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
                    best_disp = best_high_beta_fom if np.isfinite(best_high_beta_fom) else best_any_fom
                    print(
                        f"[wdm4] eval={global_eval:02d}/{total_budget} {stage_name[:3]} b={beta_val:g} "
                        f"FOM={fom:+.4f} T=[{row['t0']*100:4.1f},{row['t1']*100:4.1f},"
                        f"{row['t2']*100:4.1f},{row['t3']*100:4.1f}]% "
                        f"maxXT={row['max_xt']*100:4.1f}% ER_min={row['worst_er_db']:5.1f}dB "
                        f"bin={binarization:.3f} best={best_disp:+.4f} dt={elapsed_s:.1f}s",
                        flush=True,
                    )
                    return float(loss), np.ascontiguousarray(grad_loss.ravel(), dtype=np.float64)

                restarts = 0
                x_start = cur_latent.ravel().astype(np.float64)
                while stage_evals < stage_budget:
                    rem = stage_budget - stage_evals
                    res = minimize(
                        fun_and_grad,
                        x_start,
                        method="L-BFGS-B",
                        jac=True,
                        bounds=bounds,
                        options={
                            "maxfun": rem,
                            "maxiter": rem,
                            "maxcor": args.lbfgs_maxcor,
                            "maxls": args.lbfgs_maxls,
                            "ftol": 1e-12,
                            "gtol": 1e-9,
                        },
                    )
                    msg_str = str(res.message)
                    print(
                        f"[lbfgsb] sub-run finished beta={beta_val:g} status={res.status} "
                        f"nit={res.nit} nfev={res.nfev} stage_evals={stage_evals}/{stage_budget} "
                        f"stage_best_fom={stage_best_fom:+.4f} msg={msg_str}",
                        flush=True,
                    )
                    if (
                        res.status != 0
                        and "ABNORMAL_TERMINATION_IN_LNSRCH" in msg_str
                        and (stage_budget - stage_evals) >= 4
                        and restarts < 1
                    ):
                        restarts += 1
                        x_start = stage_best_latent.ravel().astype(np.float64)
                        print(
                            f"[lbfgsb] warm-restarting beta={beta_val:g} from stage_best "
                            f"with remaining budget {stage_budget - stage_evals}",
                            flush=True,
                        )
                        continue
                    break

                cur_latent = stage_best_latent.copy()

        else:
            current_lr = float(args.lr)
            current_max_delta = float(args.max_delta)
            prev_beta = beta_for(next_iter)
            prev_stage = "constrained" if next_iter >= args.constraint_start else "unconstrained"
            prev_accepted_latent = None
            prev_accepted_obj = None

            for iteration in range(next_iter, args.iters):
                t_iter = time.time()
                beta = beta_for(iteration)
                constrained = iteration >= args.constraint_start
                stage = "constrained" if constrained else "unconstrained"
                transition = (beta != prev_beta) or (stage != prev_stage)

                physical = apply_fixed_port_mask(
                    np.asarray(mapping(latent.flatten(), beta)).reshape(shape), cfg
                ).astype(np.float64)

                results, grads = pool.evaluate(
                    physical=physical,
                    resolution=args.resolution,
                    max_run_time=args.max_run_time,
                    band_half_nm=args.band_half_nm,
                    need_gradient=True,
                    decay_by=args.decay_by,
                    source_width=args.source_width,
                    subpixel_tol=args.subpixel_tol,
                    subpixel_maxeval=args.subpixel_maxeval,
                )
                j_vals = np.array([r["j_k"] for r in results], dtype=np.float64)
                fom, ch_weights = _combine_channels(j_vals, combine_mode, args.smoothmax_tau, args.sum_weight)
                metrics = _summarize_metrics(results)

                # Backoff if FOM drops sharply within the same beta & stage.
                if (
                    not transition
                    and prev_accepted_obj is not None
                    and prev_accepted_latent is not None
                    and fom < prev_accepted_obj - args.backoff_drop_tol
                    and current_lr > 0.15 * args.lr
                ):
                    current_lr = max(0.5 * current_lr, 0.15 * args.lr)
                    current_max_delta = max(0.5 * current_max_delta, 0.15 * args.max_delta)
                    latent = prev_accepted_latent.copy()
                    first_moment.fill(0.0)
                    second_moment.fill(0.0)
                    adam_step = 0
                    print(
                        f"[backoff] iter={iteration+1} fom={fom:.5f} < prev={prev_accepted_obj:.5f} "
                        f"-> lr={current_lr:.5f}, max_delta={current_max_delta:.5f}",
                        flush=True,
                    )
                    continue

                if transition:
                    first_moment.fill(0.0)
                    second_moment.fill(0.0)
                    adam_step = 0
                    print(
                        f"[transition] iter={iteration+1} beta {prev_beta:g}->{beta:g} "
                        f"stage {prev_stage}->{stage}: Adam moments reset",
                        flush=True,
                    )

                g_phys = sum(ch_weights[k] * grads[k] for k in range(4))
                g_phys[fixed_mask] = 0.0
                g_lat = np.asarray(
                    tensor_jacobian_product(mapping, 0)(
                        latent.flatten(), beta, g_phys.flatten()
                    ),
                    dtype=np.float64,
                ).reshape(shape)
                phys_grad_norm = float(np.linalg.norm(g_phys))

                g_solid = 0.0
                g_void = 0.0
                if constrained:
                    threshold_f = lambda x: mpa.tanh_projection(x, beta, 0.5)
                    solid_fun = lambda x: mpa.constraint_solid(
                        x, args.constraint_c, args.eta_e, filter_f, threshold_f, design_resolution
                    )
                    void_fun = lambda x: mpa.constraint_void(
                        x, args.constraint_c, args.eta_d, filter_f, threshold_f, design_resolution
                    )
                    flat = latent.flatten()
                    g_solid = float(solid_fun(flat))
                    g_void = float(void_fun(flat))
                    solid_grad = np.asarray(grad(solid_fun)(flat), dtype=np.float64).reshape(shape)
                    void_grad = np.asarray(grad(void_fun)(flat), dtype=np.float64).reshape(shape)
                    g_lat = _normalize_grad(g_lat, args.grad_norm_mode) - args.constraint_weight * (
                        _normalize_grad(solid_grad, args.grad_norm_mode)
                        + _normalize_grad(void_grad, args.grad_norm_mode)
                    )
                g_lat[fixed_mask] = 0.0
                latent_grad_norm = float(np.linalg.norm(g_lat))

                elapsed_s = time.time() - t_iter
                binarization = float(np.mean(4.0 * physical * (1.0 - physical)))
                row = {
                    "iteration": iteration + 1,
                    "stage": stage,
                    "beta": beta,
                    "fom": fom,
                    "j0": float(j_vals[0]), "j1": float(j_vals[1]),
                    "j2": float(j_vals[2]), "j3": float(j_vals[3]),
                    "t0": metrics["desired"][0], "t1": metrics["desired"][1],
                    "t2": metrics["desired"][2], "t3": metrics["desired"][3],
                    "xt0": metrics["max_xt_per_ch"][0], "xt1": metrics["max_xt_per_ch"][1],
                    "xt2": metrics["max_xt_per_ch"][2], "xt3": metrics["max_xt_per_ch"][3],
                    "er0_db": metrics["er_db_per_ch"][0], "er1_db": metrics["er_db_per_ch"][1],
                    "er2_db": metrics["er_db_per_ch"][2], "er3_db": metrics["er_db_per_ch"][3],
                    "min_desired": metrics["min_desired"],
                    "mean_desired": metrics["mean_desired"],
                    "max_xt": metrics["max_xt"],
                    "worst_er_db": metrics["worst_er_db"],
                    "band_min_desired": metrics["band_min_desired"],
                    "band_max_cross": metrics["band_max_cross"],
                    "mean_refl": metrics["mean_refl"],
                    "solid_constraint": g_solid,
                    "void_constraint": g_void,
                    "phys_grad_norm": phys_grad_norm,
                    "latent_grad_norm": latent_grad_norm,
                    "lr": current_lr,
                    "max_delta": current_max_delta,
                    "solid_fraction": float(np.mean(physical)),
                    "binarization": binarization,
                    "elapsed_s": elapsed_s,
                    "max_worker_s": metrics["max_worker_s"],
                }

                if fom > best_any_fom:
                    best_any_fom = fom
                    best_any_latent = latent.copy()
                    best_any_physical = physical.copy()
                    _save_structure(args.out_dir / "best_any_structure.npz", physical)
                    _save_structure(args.out_dir / "best_any_structure_bin.npz", physical, True)

                if beta >= args.min_selection_beta and fom > best_high_beta_fom:
                    best_high_beta_fom = fom
                    best_high_beta_latent = latent.copy()
                    best_high_beta_physical = physical.copy()
                    _save_structure(args.out_dir / "best_structure.npz", physical)
                    _save_structure(args.out_dir / "best_structure_bin.npz", physical, True)
                    meta = dict(row)
                    meta["trans_matrix"] = metrics["trans_matrix"]
                    (args.out_dir / "best_meta.json").write_text(
                        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
                    )

                prev_accepted_latent = latent.copy()
                prev_accepted_obj = fom
                prev_beta = beta
                prev_stage = stage

                if iteration + 1 < args.iters:
                    adam_step += 1
                    g_step = _normalize_grad(g_lat, args.grad_norm_mode) if not constrained else g_lat
                    first_moment = args.beta1 * first_moment + (1.0 - args.beta1) * g_step
                    second_moment = args.beta2 * second_moment + (1.0 - args.beta2) * np.square(g_step)
                    m_hat = first_moment / (1.0 - args.beta1 ** adam_step)
                    v_hat = second_moment / (1.0 - args.beta2 ** adam_step)
                    delta = current_lr * m_hat / (np.sqrt(v_hat) + args.eps)
                    delta = np.clip(delta, -current_max_delta, current_max_delta)
                    lower = np.maximum(0.0, initial_latent - args.trust_radius)
                    upper = np.minimum(1.0, initial_latent + args.trust_radius)
                    latent = np.clip(latent + delta, lower, upper)
                    latent[fixed_mask] = 1.0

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
                    adam_step=np.asarray(adam_step, dtype=np.int64),
                    best_any_fom=np.asarray(best_any_fom),
                    best_high_beta_fom=np.asarray(best_high_beta_fom),
                    best_any_latent=best_any_latent,
                    best_high_beta_latent=best_high_beta_latent,
                    best_any_physical=best_any_physical,
                    best_high_beta_physical=best_high_beta_physical,
                )
                progress = {
                    "status": "running",
                    "latest": row,
                    "best_any_fom": best_any_fom,
                    "best_high_beta_fom": best_high_beta_fom,
                }
                progress_path.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
                print(
                    f"[wdm4] iter={iteration+1:02d}/{args.iters} {stage[:3]} b={beta:g} "
                    f"FOM={fom:+.4f} T=[{row['t0']*100:4.1f},{row['t1']*100:4.1f},"
                    f"{row['t2']*100:4.1f},{row['t3']*100:4.1f}]% "
                    f"maxXT={row['max_xt']*100:4.1f}% ER_min={row['worst_er_db']:5.1f}dB "
                    f"bin={binarization:.3f} best={best_high_beta_fom:+.4f} dt={elapsed_s:.1f}s",
                    flush=True,
                )

        if args.run_binary_gate:
            print("[binary-gate] evaluating thresholds {0.45, 0.48, 0.50, 0.52, 0.55}...", flush=True)
            base_phys = (
                best_high_beta_physical
                if np.isfinite(best_high_beta_fom)
                else best_any_physical
            )
            gate_results = []
            best_bin_fom = float("-inf")
            best_bin_mask = None
            best_bin_meta = None
            for thr in (0.45, 0.48, 0.50, 0.52, 0.55):
                bin_mask = apply_fixed_port_mask((base_phys > thr).astype(np.float64), cfg)
                res_b, _ = pool.evaluate(
                    physical=bin_mask,
                    resolution=args.resolution,
                    max_run_time=args.max_run_time,
                    band_half_nm=args.band_half_nm,
                    need_gradient=False,
                    decay_by=args.decay_by,
                    source_width=args.source_width,
                    subpixel_tol=args.subpixel_tol,
                    subpixel_maxeval=args.subpixel_maxeval,
                )
                j_b = np.array([r["j_k"] for r in res_b], dtype=np.float64)
                fom_b, _ = _combine_channels(j_b, combine_mode, args.smoothmax_tau, args.sum_weight)
                m_b = _summarize_metrics(res_b)
                entry = {"threshold": thr, "fom": fom_b, **m_b}
                gate_results.append(entry)
                print(
                    f"[binary-gate] thr={thr:.2f} FOM={fom_b:+.4f} "
                    f"T={[round(v*100,1) for v in m_b['desired']]}% "
                    f"maxXT={m_b['max_xt']*100:.2f}% ER_min={m_b['worst_er_db']:.2f}dB",
                    flush=True,
                )
                if fom_b > best_bin_fom:
                    best_bin_fom = fom_b
                    best_bin_mask = bin_mask.copy()
                    best_bin_meta = entry
            assert best_bin_mask is not None and best_bin_meta is not None
            _save_structure(args.out_dir / "best_binary_verified.npz", best_bin_mask, binary=True)
            best_bin_payload = dict(best_bin_meta)
            best_bin_payload["all_thresholds"] = gate_results
            (args.out_dir / "best_binary_verified_meta.json").write_text(
                json.dumps(best_bin_payload, indent=2) + "\n", encoding="utf-8"
            )

        status_path.write_text("completed\n", encoding="utf-8")
        print(
            json.dumps({
                "status": "completed",
                "best_any_fom": best_any_fom,
                "best_high_beta_fom": best_high_beta_fom,
            }),
            flush=True,
        )
    finally:
        pool.close()


if __name__ == "__main__":
    main()
