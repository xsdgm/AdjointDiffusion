#!/usr/bin/env python3
"""Single-GPU broadband 4-channel 3D gpmeep adjoint optimizer for 48x48 TFLN WDM.

Optimizes the 400 nm film / 200 nm etch / 200 nm slab X-cut TFLN 4-channel WDM
(1530 / 1550 / 1570 / 1590 nm, TE0, 70-deg sidewall) directly in full-vector 3D
FDTD using gpmeep CUDA backend with:
  - Single-pulse broadband 4-channel (3 sub-band freqs/ch at +/-band_half_nm)
  - Conic filter + tanh projection + exact 70-deg 3D sidewall pullback
  - Staged L-BFGS-B (beta=1->4->8->16->32->64) with last-stage DRC constraints
  - Optional pre-flight central finite-difference gradient gate
  - Exact per-evaluation checkpoint/resume and GPU VRAM / fallback telemetry
  - Strict binary {0, 1} multi-threshold forward verification gate
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import autograd.numpy as anp
from autograd import grad, tensor_jacobian_product
import meep as mp
from meep import backend_policy
import meep.adjoint as mpa
import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter
from scipy.optimize import Bounds, minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guided_diffusion.pbs_builder import (
    _slanted_3d_weights_from_core,
    apply_fixed_port_mask,
    build_multi_output_ports,
    build_pbs_geometry,
    build_stack_geometry,
    create_pbs_mediums,
    flatten_design_weights,
    get_cell_size,
    get_design_volume,
    get_fixed_port_mask,
    get_pbs_mode_parity,
    get_source_size,
    get_transverse_port_layout,
    make_design_grid,
    select_pol_band,
)
from guided_diffusion.pbs_platform import get_pbs_platform_config


CHANNEL_WLS_UM = (1.53, 1.55, 1.57, 1.59)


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


def _atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _save_structure(path: Path, structure: np.ndarray, binary: bool = False) -> None:
    if binary:
        payload = ((structure > 0.5).astype(np.uint8) * 255)[None, :, :, None]
    else:
        payload = np.rint(np.clip(structure, 0.0, 1.0) * 255.0).astype(np.uint8)[
            None, :, :, None
        ]
    _atomic_npz(path, arr_0=payload)


def _clean_binary_specks(bin_mask: np.ndarray, max_px: int, cfg) -> tuple[np.ndarray, dict]:
    solid = bin_mask > 0.5
    lbl_s, ns = ndimage.label(solid)
    removed_solid = 0
    cleaned = solid.copy()
    if ns > 0:
        sizes_s = np.bincount(lbl_s.ravel())
        small_s = np.where((sizes_s > 0) & (sizes_s <= max_px))[0]
        small_s = small_s[small_s != 0]
        if len(small_s) > 0:
            cleaned[np.isin(lbl_s, small_s)] = False
            removed_solid = int(len(small_s))

    void = ~cleaned
    lbl_v, nv = ndimage.label(void)
    filled_void = 0
    if nv > 0:
        sizes_v = np.bincount(lbl_v.ravel())
        small_v = np.where((sizes_v > 0) & (sizes_v <= max_px))[0]
        small_v = small_v[small_v != 0]
        if len(small_v) > 0:
            cleaned[np.isin(lbl_v, small_v)] = True
            filled_void = int(len(small_v))

    cleaned_arr = apply_fixed_port_mask(cleaned.astype(np.float64), cfg)
    changed_px = int(np.sum((cleaned_arr > 0.5) != solid))
    return cleaned_arr, {
        "max_px": int(max_px),
        "removed_solid_components": removed_solid,
        "filled_void_components": filled_void,
        "changed_pixels": changed_px,
    }


def _repair_binary_drc_nm(
    bin_mask: np.ndarray,
    min_line_nm: float,
    min_gap_nm: float,
    cfg,
    n_passes: int = 3,
    upsample: int = 4,
) -> tuple[np.ndarray, dict]:
    """Iterative 4x-upsampled Euclidean morphological opening repair for min line/gap."""
    size_x = float(cfg.design_region_size_x_um or cfg.design_region_size_um)
    size_y = float(cfg.design_region_size_y_um or cfg.design_region_size_um)
    dx_um = size_x / float(cfg.grid_nx)
    dy_um = size_y / float(cfg.grid_ny)
    dx_hi = dx_um / upsample
    dy_hi = dy_um / upsample

    def _open_hi(mask_hi: np.ndarray, diam_um: float) -> np.ndarray:
        if diam_um <= 0.0:
            return mask_hi
        r = 0.5 * diam_um
        edt_in = ndimage.distance_transform_edt(mask_hi, sampling=(dx_hi, dy_hi))
        eroded = edt_in >= r
        if not np.any(eroded):
            return np.zeros_like(mask_hi, dtype=bool)
        dist_out = ndimage.distance_transform_edt(~eroded, sampling=(dx_hi, dy_hi))
        return dist_out <= r

    def _retention(mask_hi: np.ndarray, diam_um: float) -> float:
        if diam_um <= 0.0:
            return 1.0
        opened = _open_hi(mask_hi, diam_um)
        return float(np.sum(opened & mask_hi) / max(int(np.sum(mask_hi)), 1))

    solid0 = bin_mask > 0.5
    hi = np.repeat(np.repeat(solid0, upsample, axis=0), upsample, axis=1)
    before_line = _retention(hi, min_line_nm * 1e-3)
    before_gap = _retention(~hi, min_gap_nm * 1e-3)

    cur = solid0.copy()
    for _ in range(n_passes):
        hi_c = np.repeat(np.repeat(cur, upsample, axis=0), upsample, axis=1)
        if min_gap_nm > 0.0:
            # Open void => closes narrow gaps below min_gap_nm.
            hi_void_open = _open_hi(~hi_c, min_gap_nm * 1e-3)
            hi_c = ~hi_void_open
        if min_line_nm > 0.0:
            # Open solid => removes thin ridges/islands below min_line_nm.
            hi_c = _open_hi(hi_c, min_line_nm * 1e-3)
        down = hi_c.reshape(cfg.grid_nx, upsample, cfg.grid_ny, upsample).mean(axis=(1, 3))
        nxt = down >= 0.5
        nxt = apply_fixed_port_mask(nxt.astype(np.float64), cfg) > 0.5
        if np.array_equal(nxt, cur):
            cur = nxt
            break
        cur = nxt

    hi_f = np.repeat(np.repeat(cur, upsample, axis=0), upsample, axis=1)
    after_line = _retention(hi_f, min_line_nm * 1e-3)
    after_gap = _retention(~hi_f, min_gap_nm * 1e-3)
    return cur.astype(np.float64), {
        "min_line_nm": float(min_line_nm),
        "min_gap_nm": float(min_gap_nm),
        "changed_pixels": int(np.sum(cur != solid0)),
        "solid_ge_min_line_before": before_line,
        "void_ge_min_gap_before": before_gap,
        "solid_ge_min_line_after": after_line,
        "void_ge_min_gap_after": after_gap,
        "solid_fraction_before": float(np.mean(solid0)),
        "solid_fraction_after": float(np.mean(cur)),
    }


def _query_gpu_mem_mib(gpu_idx: int) -> tuple[int, int]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu_idx),
                "--query-gpu=memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        used, free = [int(x.strip()) for x in out.split(",")[:2]]
        return used, free
    except Exception:
        return -1, -1


def _query_pid_vram_mib(pid: int) -> int:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        for line in out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                return int(parts[1])
        return 0
    except Exception:
        return -1


def _call_with_guard(fn):
    try:
        return fn()
    except backend_policy.BackendRecommendationMismatch as mismatch:
        print(f"[gpmeep] acknowledging recommendation mismatch: {mismatch}", flush=True)
        mp.gpu.acknowledge_backend_mismatch(
            mismatch.challenge,
            reason="3D broadband WDM4 gpmeep optimization",
            scope="process",
        )
        return fn()


def _extract_gpu_telemetry() -> tuple[dict | None, int]:
    try:
        stats = mp.gpu.statistics()
    except Exception:
        return None, -1
    if not isinstance(stats, dict):
        return None, -1
    cpu_fallback = int(
        stats.get("dispatch", {}).get("cpu_curl_calls", 0)
        + stats.get("field_updates", {}).get("cpu_update_eh_calls", 0)
        + stats.get("sources", {}).get("cpu_source_calls", 0)
        + stats.get("boundaries", {}).get("cpu_boundary_calls", 0)
        + stats.get("dfts", {}).get("cpu_dft_calls", 0)
    )
    return stats, cpu_fallback


def _build_frequency_grid(band_half_nm: float):
    """Return strictly ascending frequency grid matching canonical ch0..ch3."""
    freqs: list[float] = []
    wls_um: list[float] = []
    ch_freq_indices: list[list[int]] = [[] for _ in range(4)]
    ch_center_fi: list[int] = [0] * 4

    # Descending wavelength order (1.59, 1.57, 1.55, 1.53) -> ascending frequency order.
    bh_um = band_half_nm * 1e-3
    for ch in (3, 2, 1, 0):
        wl = CHANNEL_WLS_UM[ch]
        if band_half_nm > 0.0:
            sub_wls = [wl + bh_um, wl, wl - bh_um]
            idx0 = len(freqs)
            for w in sub_wls:
                wls_um.append(w)
                freqs.append(1.0 / w)
            ch_freq_indices[ch] = [idx0, idx0 + 1, idx0 + 2]
            ch_center_fi[ch] = idx0 + 1
        else:
            idx0 = len(freqs)
            wls_um.append(wl)
            freqs.append(1.0 / wl)
            ch_freq_indices[ch] = [idx0]
            ch_center_fi[ch] = idx0

    for i in range(1, len(freqs)):
        if not (freqs[i] > freqs[i - 1]):
            raise ValueError(f"Frequencies are not strictly ascending: {freqs}")
    return freqs, wls_um, ch_freq_indices, ch_center_fi


def _parse_beta_schedule(schedule_str: str) -> list[tuple[float, int]]:
    stages: list[tuple[float, int]] = []
    for part in schedule_str.split(","):
        part = part.strip()
        if not part:
            continue
        b_str, n_str = part.split(":", 1)
        beta_v = float(b_str.strip())
        n_eval = int(n_str.strip())
        if beta_v <= 0.0 or n_eval <= 0:
            raise ValueError(f"Invalid beta_schedule entry: {part!r}")
        stages.append((beta_v, n_eval))
    if not stages:
        raise ValueError("Parsed empty --beta-schedule")
    return stages


def _summarize_from_coeffs(
    coeffs,
    ch_freq_indices: list[list[int]],
    ch_center_fi: list[int],
    cross_weight: float,
) -> dict:
    a_in = np.asarray(coeffs[0]).reshape(-1)
    pin = np.abs(a_in) ** 2 + 1e-30
    outs = [np.asarray(coeffs[1 + p]).reshape(-1) for p in range(4)]

    # Center-wavelength 4x4 matrix: t_mat[ch, port]
    t_mat = np.zeros((4, 4), dtype=np.float64)
    j_vals = np.zeros(4, dtype=np.float64)
    band_min_desired = float("inf")
    band_max_cross = 0.0
    t_band_all: list[list[list[float]]] = []

    for ch in range(4):
        fi_c = ch_center_fi[ch]
        for p in range(4):
            t_mat[ch, p] = float(np.abs(outs[p][fi_c]) ** 2 / pin[fi_c])

        per_f_losses = []
        ch_rows = []
        for fi in ch_freq_indices[ch]:
            tp = [float(np.abs(outs[p][fi]) ** 2 / pin[fi]) for p in range(4)]
            ch_rows.append(tp)
            t_des = tp[ch]
            band_min_desired = min(band_min_desired, t_des)
            xt_others = [tp[p] for p in range(4) if p != ch]
            band_max_cross = max(band_max_cross, max(xt_others))
            xt_sq_sum = sum(v * v for v in xt_others)
            per_f_losses.append((1.0 - t_des) ** 2 + cross_weight * xt_sq_sum)
        j_vals[ch] = -float(np.mean(per_f_losses))
        t_band_all.append(ch_rows)

    diag = np.diag(t_mat)
    xt_list = []
    er_list = []
    for ch in range(4):
        others = [t_mat[ch, j] for j in range(4) if j != ch]
        max_xt = max(others)
        xt_list.append(float(max_xt))
        er_list.append(float(10.0 * math.log10(max(diag[ch], 1e-12) / max(max_xt, 1e-12))))

    return {
        "trans_matrix": t_mat.tolist(),
        "band_trans": t_band_all,
        "desired": diag.tolist(),
        "max_xt_per_ch": xt_list,
        "er_db_per_ch": er_list,
        "min_desired": float(np.min(diag)),
        "mean_desired": float(np.mean(diag)),
        "max_xt": float(np.max(xt_list)),
        "worst_er_db": float(np.min(er_list)),
        "band_min_desired": float(band_min_desired),
        "band_max_cross": float(band_max_cross),
        "j_vals": j_vals.tolist(),
    }


def _build_3d_problem(
    cfg,
    resolution: int,
    max_run_time: float,
    decay_by: float,
    source_width: float,
    subpixel_tol: float,
    subpixel_maxeval: int,
    freqs: list[float],
    ch_freq_indices: list[list[int]],
    cross_weight: float,
):
    os.environ["RESOLUTION"] = str(resolution)
    os.environ["PBS_SOURCE_WIDTH"] = str(source_width)
    os.environ["PBS_SUBPIXEL_TOL"] = str(subpixel_tol)
    os.environ["PBS_SUBPIXEL_MAXEVAL"] = str(subpixel_maxeval)

    fcen = 1.0 / 1.56
    fwidth = source_width * fcen

    core, top_clad, bot_clad = create_pbs_mediums(mp, cfg, fcen)
    parity = get_pbs_mode_parity(mp, cfg, "TE")
    layout = get_transverse_port_layout(cfg)

    design_vars = mp.MaterialGrid(make_design_grid(mp, cfg), top_clad, core, grid_type="U_MEAN")
    design_region = mpa.DesignRegion(design_vars, volume=get_design_volume(mp, cfg))

    pml = [
        mp.PML(cfg.pml_x or cfg.pml_thickness, direction=mp.X),
        mp.PML(cfg.pml_y or cfg.pml_thickness, direction=mp.Y),
        mp.PML(cfg.pml_z or cfg.pml_thickness, direction=mp.Z),
    ]
    src_vol = mp.Volume(
        center=mp.Vector3(cfg.source_x, layout["input_center_y"], 0.0),
        size=get_source_size(mp, cfg),
    )

    def _make_src(band_idx: int):
        return mp.EigenModeSource(
            mp.GaussianSource(frequency=fcen, fwidth=fwidth),
            eig_parity=parity,
            eig_band=band_idx,
            direction=mp.NO_DIRECTION,
            eig_kpoint=mp.Vector3(cfg.kpoint_x, 0.0, 0.0),
            size=get_source_size(mp, cfg),
            center=mp.Vector3(cfg.source_x, layout["input_center_y"], 0.0),
        )

    sim = mp.Simulation(
        cell_size=get_cell_size(mp, cfg),
        boundary_layers=pml,
        geometry=build_stack_geometry(mp, cfg, core, top_clad, bot_clad)
        + build_pbs_geometry(mp, design_vars, cfg, core),
        sources=[],
        eps_averaging=True,
        subpixel_tol=subpixel_tol,
        subpixel_maxeval=subpixel_maxeval,
        resolution=resolution,
        default_material=top_clad,
    )
    src_band = select_pol_band(mp, sim, cfg, fcen, src_vol, "TE", parity)
    sim.change_sources([_make_src(src_band)])
    port_in, ports_out = build_multi_output_ports(mp, mpa, sim, cfg, parity, "TE", fcen)

    def objective(a_in, o0, o1, o2, o3):
        outs = [o0, o1, o2, o3]
        pin = anp.abs(a_in) ** 2 + 1e-30
        ch_js = []
        for ch in range(4):
            per_f = []
            for fi in ch_freq_indices[ch]:
                t_des = anp.abs(outs[ch][fi]) ** 2 / pin[fi]
                xt_sq_sum = sum(
                    (anp.abs(outs[p][fi]) ** 2 / pin[fi]) ** 2
                    for p in range(4)
                    if p != ch
                )
                per_f.append((1.0 - t_des) ** 2 + cross_weight * xt_sq_sum)
            ch_js.append(-anp.mean(anp.stack(per_f)))
        return anp.mean(anp.stack(ch_js))

    opt = mpa.OptimizationProblem(
        simulation=sim,
        objective_functions=objective,
        objective_arguments=[port_in, *ports_out],
        design_regions=[design_region],
        frequencies=freqs,
        decay_by=decay_by,
        maximum_run_time=max_run_time,
    )
    return sim, opt, design_vars, src_band


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-npz", type=Path, required=True)
    parser.add_argument("--init-from-latent-state", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--platform", default="tfln_xcut_400_200_wdm4_48x48_3d")
    parser.add_argument("--physical-gpu", type=int, default=1)
    parser.add_argument("--resolution", type=int, default=10)
    parser.add_argument("--max-run-time", type=float, default=240.0)
    parser.add_argument("--decay-by", type=float, default=1e-6)
    parser.add_argument("--band-half-nm", type=float, default=2.0)
    parser.add_argument("--source-width", type=float, default=0.20)
    parser.add_argument("--subpixel-tol", type=float, default=0.01)
    parser.add_argument("--subpixel-maxeval", type=int, default=1000)
    parser.add_argument("--cross-weight", type=float, default=4.0)
    parser.add_argument("--filter-radius-um", type=float, default=0.25)
    parser.add_argument("--beta-schedule", default="1:20,4:20,8:15,16:15,32:15,64:15")
    parser.add_argument("--lbfgs-maxcor", type=int, default=10)
    parser.add_argument("--lbfgs-maxls", type=int, default=6)
    parser.add_argument("--min-selection-beta", type=float, default=32.0)
    parser.add_argument("--trust-radius", type=float, default=1.0)
    parser.add_argument("--drc-on-last-stage", action="store_true")
    parser.add_argument("--drc-all-stages", action="store_true")
    parser.add_argument("--drc-target-ratio", type=float, default=0.20)
    parser.add_argument("--drc-grad-ratio", type=float, default=0.0)
    parser.add_argument("--drc-w-max", type=float, default=200.0)
    parser.add_argument("--eta-e", type=float, default=0.75)
    parser.add_argument("--eta-d", type=float, default=0.25)
    parser.add_argument("--constraint-c", type=float, default=1e-7)
    parser.add_argument("--check-gradient", action="store_true")
    parser.add_argument("--gradient-check-step", type=float, default=2e-3)
    parser.add_argument("--gradient-check-dir", choices=("random", "aligned"), default="aligned")
    parser.add_argument("--gradient-check-max-rel-err", type=float, default=0.10)
    parser.add_argument("--run-binary-gate", action="store_true")
    parser.add_argument("--clean-max-speck-px", type=int, default=0)
    parser.add_argument("--clean-fom-tol", type=float, default=0.005)
    parser.add_argument("--drc-min-line-nm", type=float, default=0.0)
    parser.add_argument("--drc-min-gap-nm", type=float, default=0.0)
    parser.add_argument("--prefer-hard-drc", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mp.verbosity(0)

    cfg = get_pbs_platform_config(args.platform)
    shape = (cfg.grid_nx, cfg.grid_ny)
    size_x = float(cfg.design_region_size_x_um or cfg.design_region_size_um)
    size_y = float(cfg.design_region_size_y_um or cfg.design_region_size_um)
    design_resolution = ((cfg.grid_nx - 1) / size_x, (cfg.grid_ny - 1) / size_y)
    fixed_mask = get_fixed_port_mask(cfg)

    freqs, wls_um, ch_freq_indices, ch_center_fi = _build_frequency_grid(args.band_half_nm)
    beta_stages = _parse_beta_schedule(args.beta_schedule)
    total_budget = sum(n for _, n in beta_stages)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.out_dir / "refine_state.npz"
    history_path = args.out_dir / "history.csv"
    status_path = args.out_dir / "status.txt"
    progress_path = args.out_dir / "progress.json"

    def filter_f(x):
        return mpa.conic_filter(x, args.filter_radius_um, size_x, size_y, design_resolution)

    def mapping(x_flat, beta_val: float):
        x2d = anp.reshape(x_flat, shape)
        filtered = filter_f(x2d)
        return mpa.tanh_projection(filtered, beta_val, 0.5).reshape(shape).flatten()

    if args.init_from_latent_state is not None and not (args.resume and checkpoint_path.exists()):
        with np.load(args.init_from_latent_state) as st:
            key = next(
                (
                    k
                    for k in ("cur_latent", "stage_best_latent", "best_high_beta_latent", "best_any_latent")
                    if k in st.files
                ),
                None,
            )
            if key is None:
                raise KeyError(
                    f"No latent state array found in {args.init_from_latent_state}; keys={st.files}"
                )
            initial_latent = np.clip(np.asarray(st[key], dtype=np.float64).reshape(shape), 0.0, 1.0)
        print(
            f"[init-latent] loaded key={key!r} from {args.init_from_latent_state} "
            f"range=[{initial_latent.min():.4f},{initial_latent.max():.4f}] mean={initial_latent.mean():.4f}",
            flush=True,
        )
    else:
        init_phys = apply_fixed_port_mask(_load_structure(args.init_npz), cfg).astype(np.float64)
        initial_latent = np.clip(init_phys, 0.0, 1.0)
    if fixed_mask.any():
        initial_latent[fixed_mask] = 1.0

    lower_2d = np.maximum(0.0, initial_latent - args.trust_radius)
    upper_2d = np.minimum(1.0, initial_latent + args.trust_radius)
    lower_2d[fixed_mask] = 1.0
    upper_2d[fixed_mask] = 1.0
    bounds = Bounds(lower_2d.ravel(), upper_2d.ravel(), keep_feasible=True)

    # Dry-run verifies init loading, mediums, filter/projection, 3D slanted pullback, DRC grads, and config.
    if args.dry_run:
        os.environ["RESOLUTION"] = str(args.resolution)
        fcen = 1.0 / 1.56
        core, top_clad, bot_clad = create_pbs_mediums(mp, cfg, fcen)
        nx, ny, nz = (int(round(v)) for v in make_design_grid(mp, cfg))
        beta0 = beta_stages[0][0]
        phys0 = apply_fixed_port_mask(
            np.asarray(mapping(initial_latent.ravel(), beta0), dtype=np.float64).reshape(shape),
            cfg,
        )
        w3d = _slanted_3d_weights_from_core(phys0, cfg)
        rng = np.random.default_rng(0)
        dummy_g3d = rng.standard_normal((nx, ny, nz))
        g_phys = np.asarray(
            tensor_jacobian_product(_slanted_3d_weights_from_core, 0)(phys0, cfg, dummy_g3d),
            dtype=np.float64,
        )
        g_phys[fixed_mask] = 0.0
        g_lat = np.asarray(
            tensor_jacobian_product(mapping, 0)(initial_latent.ravel(), beta0, g_phys.ravel()),
            dtype=np.float64,
        ).reshape(shape)
        g_lat[fixed_mask] = 0.0

        b_last = beta_stages[-1][0]
        tf_last = lambda x, _b=b_last: mpa.tanh_projection(x, _b, 0.5)
        sf = lambda x: mpa.constraint_solid(x, args.constraint_c, args.eta_e, filter_f, tf_last, design_resolution)
        vf = lambda x: mpa.constraint_void(x, args.constraint_c, args.eta_d, filter_f, tf_last, design_resolution)
        gs = float(sf(initial_latent.ravel()))
        gv = float(vf(initial_latent.ravel()))
        g_sf = np.asarray(grad(sf)(initial_latent.ravel()), dtype=np.float64)
        g_vf = np.asarray(grad(vf)(initial_latent.ravel()), dtype=np.float64)

        summary = {
            "mode": "dry-run",
            "platform": args.platform,
            "init_from_latent_state": (
                None if args.init_from_latent_state is None else str(args.init_from_latent_state)
            ),
            "shape": list(shape),
            "sim_design_grid": [nx, ny, nz],
            "n_vars_3d": nx * ny * nz,
            "w3d_shape": list(np.asarray(w3d).shape),
            "g_phys_shape": list(g_phys.shape),
            "g_lat_shape": list(g_lat.shape),
            "g_lat_norm": float(np.linalg.norm(g_lat)),
            "lat0_minmaxmean": [
                float(initial_latent.min()),
                float(initial_latent.max()),
                float(initial_latent.mean()),
            ],
            "phys0_minmaxmean": [float(phys0.min()), float(phys0.max()), float(phys0.mean())],
            "n_freqs": len(freqs),
            "wls_nm": [round(w * 1000.0, 2) for w in wls_um],
            "ch_freq_indices": ch_freq_indices,
            "ch_center_fi": ch_center_fi,
            "beta_stages": beta_stages,
            "total_budget": total_budget,
            "core_eps_diag_1560": [float(core.epsilon_diag.x), float(core.epsilon_diag.y), float(core.epsilon_diag.z)],
            "core_D_cond_1560": [float(core.D_conductivity_diag.x), float(core.D_conductivity_diag.y), float(core.D_conductivity_diag.z)],
            "clad_eps_1560": float(top_clad.epsilon_diag.x),
            "bounds_shape": [int(bounds.lb.size), int(bounds.ub.size)],
            "drc_last_beta": b_last,
            "drc_g_solid": gs,
            "drc_g_void": gv,
            "drc_grad_norms": [float(np.linalg.norm(g_sf)), float(np.linalg.norm(g_vf))],
        }
        print(json.dumps(summary, indent=2), flush=True)
        return

    # Live CUDA execution.
    mp.gpu.set_backend("cuda")

    saved_stage_idx = 0
    saved_stage_evals = 0
    global_eval = 0
    cur_latent = initial_latent.copy()
    resume_stage_best_latent = initial_latent.copy()
    resume_stage_best_loss = float("inf")
    resume_stage_best_fom = float("-inf")
    resume_w_drc: float | None = None

    best_any_fom = float("-inf")
    best_high_beta_fom = float("-inf")
    final_drc_fom = float("-inf")
    best_any_latent = initial_latent.copy()
    best_high_beta_latent = initial_latent.copy()
    final_drc_latent = initial_latent.copy()
    best_any_physical = apply_fixed_port_mask(
        np.asarray(mapping(initial_latent.ravel(), beta_stages[0][0]), dtype=np.float64).reshape(shape),
        cfg,
    )
    best_high_beta_physical = best_any_physical.copy()
    final_drc_physical = best_any_physical.copy()

    if args.resume and checkpoint_path.exists():
        with np.load(checkpoint_path) as st:
            saved_stage_idx = int(st["stage_idx"])
            saved_stage_evals = int(st["stage_evals"])
            global_eval = int(st["global_eval"])
            cur_latent = np.asarray(st["cur_latent"], dtype=np.float64).reshape(shape)
            resume_stage_best_latent = np.asarray(st["stage_best_latent"], dtype=np.float64).reshape(shape)
            resume_stage_best_loss = float(st["stage_best_loss"])
            resume_stage_best_fom = float(st["stage_best_fom"])
            w_drc_raw = float(st["w_drc"])
            resume_w_drc = w_drc_raw if math.isfinite(w_drc_raw) else None
            initial_latent = np.asarray(st["initial_latent"], dtype=np.float64).reshape(shape)
            best_any_fom = float(st["best_any_fom"])
            best_high_beta_fom = float(st["best_high_beta_fom"])
            final_drc_fom = float(st["final_drc_fom"])
            best_any_latent = np.asarray(st["best_any_latent"], dtype=np.float64).reshape(shape)
            best_high_beta_latent = np.asarray(st["best_high_beta_latent"], dtype=np.float64).reshape(shape)
            final_drc_latent = np.asarray(st["final_drc_latent"], dtype=np.float64).reshape(shape)
            best_any_physical = np.asarray(st["best_any_physical"], dtype=np.float64).reshape(shape)
            best_high_beta_physical = np.asarray(st["best_high_beta_physical"], dtype=np.float64).reshape(shape)
            final_drc_physical = np.asarray(st["final_drc_physical"], dtype=np.float64).reshape(shape)

        lower_2d = np.maximum(0.0, initial_latent - args.trust_radius)
        upper_2d = np.minimum(1.0, initial_latent + args.trust_radius)
        lower_2d[fixed_mask] = 1.0
        upper_2d[fixed_mask] = 1.0
        bounds = Bounds(lower_2d.ravel(), upper_2d.ravel(), keep_feasible=True)
        print(
            f"[resume] global_eval={global_eval}/{total_budget} "
            f"stage_idx={saved_stage_idx} stage_evals={saved_stage_evals} "
            f"w_drc={resume_w_drc} best_high_beta={best_high_beta_fom:+.4f}",
            flush=True,
        )

    config = {
        "platform": args.platform,
        "physical_gpu": args.physical_gpu,
        "resolution": args.resolution,
        "max_run_time": args.max_run_time,
        "decay_by": args.decay_by,
        "band_half_nm": args.band_half_nm,
        "source_width": args.source_width,
        "subpixel_tol": args.subpixel_tol,
        "subpixel_maxeval": args.subpixel_maxeval,
        "cross_weight": args.cross_weight,
        "filter_radius_um": args.filter_radius_um,
        "beta_schedule": args.beta_schedule,
        "beta_stages": beta_stages,
        "total_budget": total_budget,
        "lbfgs_maxcor": args.lbfgs_maxcor,
        "lbfgs_maxls": args.lbfgs_maxls,
        "min_selection_beta": args.min_selection_beta,
        "trust_radius": args.trust_radius,
        "drc": {
            "drc_on_last_stage": args.drc_on_last_stage,
            "drc_all_stages": args.drc_all_stages,
            "drc_target_ratio": args.drc_target_ratio,
            "drc_grad_ratio": args.drc_grad_ratio,
            "drc_w_max": args.drc_w_max,
            "eta_e": args.eta_e,
            "eta_d": args.eta_d,
            "c": args.constraint_c,
            "drc_min_line_nm": args.drc_min_line_nm,
            "drc_min_gap_nm": args.drc_min_gap_nm,
            "prefer_hard_drc": args.prefer_hard_drc,
        },
        "frequencies": freqs,
        "wavelengths_nm": [round(w * 1000.0, 2) for w in wls_um],
        "ch_freq_indices": ch_freq_indices,
        "ch_center_fi": ch_center_fi,
        "init_npz": str(args.init_npz),
        "init_from_latent_state": (
            None if args.init_from_latent_state is None else str(args.init_from_latent_state)
        ),
        "lat0_minmaxmean": [
            float(initial_latent.min()),
            float(initial_latent.max()),
            float(initial_latent.mean()),
        ],
    }
    _atomic_json(args.out_dir / "config.json", config)
    status_path.write_text("running\n", encoding="utf-8")

    sim, opt, _design_vars, src_band = _build_3d_problem(
        cfg=cfg,
        resolution=args.resolution,
        max_run_time=args.max_run_time,
        decay_by=args.decay_by,
        source_width=args.source_width,
        subpixel_tol=args.subpixel_tol,
        subpixel_maxeval=args.subpixel_maxeval,
        freqs=freqs,
        ch_freq_indices=ch_freq_indices,
        cross_weight=args.cross_weight,
    )
    nx, ny, nz = (int(round(v)) for v in make_design_grid(mp, cfg))
    n_vars_3d = nx * ny * nz
    print(
        f"[init-3d] platform={args.platform} gpu={args.physical_gpu} res={args.resolution} "
        f"grid=({nx},{ny},{nz}) n_freqs={len(freqs)} wls_nm={[round(w*1000,1) for w in wls_um]} "
        f"src_band={src_band} budget={total_budget} "
        f"lat0=[{initial_latent.min():.4f},{initial_latent.max():.4f}] mean={initial_latent.mean():.4f}",
        flush=True,
    )

    def _pullback_3d_to_latent(grad_raw, physical_2d: np.ndarray, x_flat: np.ndarray, beta_val: float):
        g_arr = np.asarray(grad_raw, dtype=np.float64)
        if g_arr.ndim == 2 and g_arr.shape[0] == n_vars_3d:
            g_flat = g_arr.sum(axis=1)
        elif g_arr.ndim == 2 and g_arr.shape[1] == n_vars_3d:
            g_flat = g_arr.sum(axis=0)
        else:
            g_flat = g_arr.reshape(n_vars_3d)
        grad_3d = g_flat.reshape(nx, ny, nz)
        grad_phys = np.asarray(
            tensor_jacobian_product(_slanted_3d_weights_from_core, 0)(physical_2d, cfg, grad_3d),
            dtype=np.float64,
        )
        grad_phys[fixed_mask] = 0.0
        grad_lat_flat = np.asarray(
            tensor_jacobian_product(mapping, 0)(x_flat, beta_val, grad_phys.ravel()),
            dtype=np.float64,
        )
        grad_lat = grad_lat_flat.reshape(shape)
        grad_lat[fixed_mask] = 0.0
        return grad_phys, grad_lat

    fields = [
        "eval", "stage_idx", "stage", "beta", "fom", "loss",
        "j0", "j1", "j2", "j3",
        "t0", "t1", "t2", "t3",
        "xt0", "xt1", "xt2", "xt3",
        "er0_db", "er1_db", "er2_db", "er3_db",
        "min_desired", "mean_desired", "max_xt", "worst_er_db",
        "band_min_desired", "band_max_cross",
        "solid_constraint", "void_constraint", "w_drc",
        "phys_grad_norm", "latent_grad_norm", "max_delta",
        "solid_fraction", "binarization",
        "fwd_s", "adj_s", "elapsed_s",
        "pid_vram_mib", "gpu_used_mib", "gpu_free_mib", "cpu_fallback_calls",
    ]

    try:
        # Optional pre-flight central finite-difference gradient check (only at global_eval == 0).
        if args.check_gradient and global_eval == 0:
            beta0 = beta_stages[0][0]
            h = float(args.gradient_check_step)
            print(
                f"[grad-check] running 3D broadband central FD check "
                f"(beta={beta0:g}, h={h:.1e}, dir={args.gradient_check_dir})...",
                flush=True,
            )
            interior = (initial_latent > h + 1e-6) & (initial_latent < 1.0 - h - 1e-6) & (~fixed_mask)

            phys0 = apply_fixed_port_mask(
                np.asarray(mapping(initial_latent.ravel(), beta0), dtype=np.float64).reshape(shape),
                cfg,
            )
            opt.update_design([flatten_design_weights(phys0, cfg)])
            t0 = time.perf_counter()
            _call_with_guard(opt.forward_run)
            fom0 = float(np.asarray(opt.f0).reshape(-1)[0])
            t_fwd = time.perf_counter()
            _, grad_raw0 = _call_with_guard(lambda: opt(need_value=False, need_gradient=True))
            t_adj = time.perf_counter()
            _, grad_lat0 = _pullback_3d_to_latent(grad_raw0, phys0, initial_latent.ravel(), beta0)

            if args.gradient_check_dir == "aligned":
                check_dir = np.where(interior, grad_lat0, 0.0)
            else:
                rng = np.random.default_rng(20261228)
                check_dir = np.where(interior, gaussian_filter(rng.standard_normal(shape), sigma=2.0), 0.0)
            max_abs = float(np.max(np.abs(check_dir)))
            if max_abs <= 1e-12:
                raise RuntimeError("Gradient check direction vanished inside bounds")
            check_dir = check_dir / max_abs
            adj_dir = float(np.sum(grad_lat0 * check_dir))

            lat_p = np.clip(initial_latent + h * check_dir, 0.0, 1.0)
            lat_m = np.clip(initial_latent - h * check_dir, 0.0, 1.0)
            lat_p[fixed_mask] = 1.0
            lat_m[fixed_mask] = 1.0
            phys_p = apply_fixed_port_mask(
                np.asarray(mapping(lat_p.ravel(), beta0), dtype=np.float64).reshape(shape), cfg
            )
            phys_m = apply_fixed_port_mask(
                np.asarray(mapping(lat_m.ravel(), beta0), dtype=np.float64).reshape(shape), cfg
            )

            opt.update_design([flatten_design_weights(phys_p, cfg)])
            tp0 = time.perf_counter()
            _call_with_guard(opt.forward_run)
            fom_p = float(np.asarray(opt.f0).reshape(-1)[0])
            tp1 = time.perf_counter()

            opt.update_design([flatten_design_weights(phys_m, cfg)])
            tm0 = time.perf_counter()
            _call_with_guard(opt.forward_run)
            fom_m = float(np.asarray(opt.f0).reshape(-1)[0])
            tm1 = time.perf_counter()

            fd_dir = (fom_p - fom_m) / (2.0 * h)
            rel_err = abs(adj_dir - fd_dir) / max(abs(adj_dir), abs(fd_dir), 1e-12)
            stats_gc, cpu_fb_gc = _extract_gpu_telemetry()
            pid_vram = _query_pid_vram_mib(os.getpid())
            gpu_used, gpu_free = _query_gpu_mem_mib(args.physical_gpu)

            check_report = {
                "beta": beta0,
                "step_h": h,
                "direction_mode": args.gradient_check_dir,
                "n_freqs": len(freqs),
                "fom0": fom0,
                "fom_plus": fom_p,
                "fom_minus": fom_m,
                "adj_dir": adj_dir,
                "fd_dir": fd_dir,
                "rel_err": rel_err,
                "grad_lat_norm": float(np.linalg.norm(grad_lat0)),
                "fwd_s": t_fwd - t0,
                "adj_s": t_adj - t_fwd,
                "fwd_plus_s": tp1 - tp0,
                "fwd_minus_s": tm1 - tm0,
                "pid_vram_mib": pid_vram,
                "gpu_used_mib": gpu_used,
                "gpu_free_mib": gpu_free,
                "cpu_fallback_calls": cpu_fb_gc,
                "gpu_stats": stats_gc,
            }
            _atomic_json(args.out_dir / "gradient_check.json", check_report)
            print(
                f"[grad-check] fom0={fom0:+.6f} adj={adj_dir:+.6e} fd={fd_dir:+.6e} "
                f"rel_err={rel_err*100:.2f}% fwd={t_fwd-t0:.1f}s adj={t_adj-t_fwd:.1f}s "
                f"pid_vram={pid_vram}MiB cpu_fb={cpu_fb_gc}",
                flush=True,
            )
            if rel_err > args.gradient_check_max_rel_err or adj_dir * fd_dir <= 0.0:
                status_path.write_text("failed-gradient-check\n", encoding="utf-8")
                raise RuntimeError(
                    f"Gradient check FAILED: rel_err={rel_err:.4f}, adj={adj_dir:.4e}, fd={fd_dir:.4e}"
                )
            if cpu_fb_gc > 0:
                print(f"[grad-check] WARNING: detected cpu_fallback_calls={cpu_fb_gc}", flush=True)
            gc.collect()

        # Staged L-BFGS-B optimization.
        def _save_ckpt(s_idx: int, s_evals: int, s_best_lat: np.ndarray, s_best_loss: float, s_best_fom: float, w_drc_val: float | None):
            _atomic_npz(
                checkpoint_path,
                stage_idx=np.asarray(s_idx, dtype=np.int64),
                stage_evals=np.asarray(s_evals, dtype=np.int64),
                global_eval=np.asarray(global_eval, dtype=np.int64),
                cur_latent=cur_latent,
                stage_best_latent=s_best_lat,
                stage_best_loss=np.asarray(s_best_loss, dtype=np.float64),
                stage_best_fom=np.asarray(s_best_fom, dtype=np.float64),
                w_drc=np.asarray(np.nan if w_drc_val is None else w_drc_val, dtype=np.float64),
                initial_latent=initial_latent,
                best_any_fom=np.asarray(best_any_fom, dtype=np.float64),
                best_high_beta_fom=np.asarray(best_high_beta_fom, dtype=np.float64),
                final_drc_fom=np.asarray(final_drc_fom, dtype=np.float64),
                best_any_latent=best_any_latent,
                best_high_beta_latent=best_high_beta_latent,
                final_drc_latent=final_drc_latent,
                best_any_physical=best_any_physical,
                best_high_beta_physical=best_high_beta_physical,
                final_drc_physical=final_drc_physical,
            )

        for s_idx, (beta_val, stage_budget) in enumerate(beta_stages):
            if s_idx < saved_stage_idx:
                continue
            drc_active = bool(
                args.drc_all_stages
                or (args.drc_on_last_stage and (s_idx == len(beta_stages) - 1))
            )
            stage_name = "constrained" if drc_active else "unconstrained"

            if s_idx == saved_stage_idx and saved_stage_evals > 0:
                stage_evals = saved_stage_evals
                stage_best_loss = resume_stage_best_loss
                stage_best_latent = resume_stage_best_latent.copy()
                stage_best_fom = resume_stage_best_fom
                w_drc = resume_w_drc
                x_start = stage_best_latent.ravel().astype(np.float64)
            else:
                stage_evals = 0
                stage_best_loss = float("inf")
                stage_best_latent = cur_latent.copy()
                stage_best_fom = float("-inf")
                w_drc = None
                x_start = cur_latent.ravel().astype(np.float64)

            if stage_evals >= stage_budget:
                cur_latent = stage_best_latent.copy()
                _save_ckpt(s_idx + 1, 0, cur_latent, float("inf"), float("-inf"), None)
                continue

            print(
                f"[lbfgsb-3d] stage {s_idx+1}/{len(beta_stages)}: "
                f"beta={beta_val:g} evals={stage_evals}/{stage_budget} drc={drc_active} w_drc={w_drc}",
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
                nonlocal final_drc_fom, final_drc_latent, final_drc_physical

                t_eval = time.perf_counter()
                global_eval += 1
                stage_evals += 1
                x_2d = np.clip(x_flat.reshape(shape), lower_2d, upper_2d)
                if fixed_mask.any():
                    x_2d[fixed_mask] = 1.0

                physical = apply_fixed_port_mask(
                    np.asarray(mapping(x_2d.ravel(), beta_val), dtype=np.float64).reshape(shape),
                    cfg,
                )
                opt.update_design([flatten_design_weights(physical, cfg)])

                t0 = time.perf_counter()
                _call_with_guard(opt.forward_run)
                fom = float(np.asarray(opt.f0).reshape(-1)[0])
                t_fwd = time.perf_counter()
                _, grad_raw = _call_with_guard(lambda: opt(need_value=False, need_gradient=True))
                t_adj = time.perf_counter()

                coeffs = opt.get_objective_arguments()
                metrics = _summarize_from_coeffs(coeffs, ch_freq_indices, ch_center_fi, args.cross_weight)
                g_phys, g_lat = _pullback_3d_to_latent(grad_raw, physical, x_2d.ravel(), beta_val)
                phys_grad_norm = float(np.linalg.norm(g_phys))

                g_solid = 0.0
                g_void = 0.0
                loss = -fom
                grad_loss = -g_lat.copy()
                if drc_active:
                    flat = x_2d.ravel()
                    g_solid = float(solid_fun(flat))
                    g_void = float(void_fun(flat))
                    solid_grad = np.asarray(grad(solid_fun)(flat), dtype=np.float64).reshape(shape)
                    void_grad = np.asarray(grad(void_fun)(flat), dtype=np.float64).reshape(shape)
                    solid_grad[fixed_mask] = 0.0
                    void_grad[fixed_mask] = 0.0
                    if w_drc is None:
                        if args.drc_grad_ratio > 0.0:
                            drc_gnorm = float(np.linalg.norm(solid_grad + void_grad))
                            lat_gnorm = float(np.linalg.norm(g_lat))
                            w_drc = float(
                                np.clip(
                                    args.drc_grad_ratio * max(lat_gnorm, 1e-4) / max(drc_gnorm, 1e-8),
                                    1.0,
                                    args.drc_w_max,
                                )
                            )
                            print(
                                f"[lbfgsb-3d] DRC activated (grad-matched): g_solid0={g_solid:.4e} "
                                f"g_void0={g_void:.4e} |g_lat|={lat_gnorm:.4e} |g_drc|={drc_gnorm:.4e} "
                                f"ratio={args.drc_grad_ratio:.2f} -> fixed w_drc={w_drc:.2f}",
                                flush=True,
                            )
                        else:
                            w_drc = float(
                                np.clip(
                                    args.drc_target_ratio
                                    * max(0.5, abs(fom))
                                    / max(g_solid + g_void, 1e-4),
                                    1.0,
                                    args.drc_w_max,
                                )
                            )
                            print(
                                f"[lbfgsb-3d] DRC activated: g_solid0={g_solid:.4e} "
                                f"g_void0={g_void:.4e} fom0={fom:.4f} -> fixed w_drc={w_drc:.4f}",
                                flush=True,
                            )
                    loss = loss + w_drc * (g_solid + g_void)
                    grad_loss = grad_loss + w_drc * (solid_grad + void_grad)
                    grad_loss[fixed_mask] = 0.0

                latent_grad_norm = float(np.linalg.norm(grad_loss))
                fwd_s = t_fwd - t0
                adj_s = t_adj - t_fwd
                elapsed_s = time.perf_counter() - t_eval
                binarization = float(np.mean(4.0 * physical * (1.0 - physical)))
                pid_vram = _query_pid_vram_mib(os.getpid())
                gpu_used, gpu_free = _query_gpu_mem_mib(args.physical_gpu)
                stats_now, cpu_fb = _extract_gpu_telemetry()

                if loss < stage_best_loss:
                    stage_best_loss = loss
                    stage_best_latent = x_2d.copy()
                    stage_best_fom = fom
                    if drc_active:
                        final_drc_fom = fom
                        final_drc_latent = x_2d.copy()
                        final_drc_physical = physical.copy()
                        _save_structure(args.out_dir / "final_drc_structure.npz", physical)
                        _save_structure(args.out_dir / "final_drc_structure_bin.npz", physical, True)

                j_vals = metrics["j_vals"]
                row = {
                    "eval": global_eval,
                    "stage_idx": s_idx + 1,
                    "stage": stage_name,
                    "beta": beta_val,
                    "fom": fom,
                    "loss": float(loss),
                    "j0": j_vals[0], "j1": j_vals[1], "j2": j_vals[2], "j3": j_vals[3],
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
                    "solid_constraint": g_solid,
                    "void_constraint": g_void,
                    "w_drc": 0.0 if w_drc is None else float(w_drc),
                    "phys_grad_norm": phys_grad_norm,
                    "latent_grad_norm": latent_grad_norm,
                    "max_delta": float(np.max(np.abs(x_2d - cur_latent))),
                    "solid_fraction": float(np.mean(physical)),
                    "binarization": binarization,
                    "fwd_s": fwd_s,
                    "adj_s": adj_s,
                    "elapsed_s": elapsed_s,
                    "pid_vram_mib": pid_vram,
                    "gpu_used_mib": gpu_used,
                    "gpu_free_mib": gpu_free,
                    "cpu_fallback_calls": cpu_fb,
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
                    _atomic_json(args.out_dir / "best_meta.json", meta)

                if stats_now is not None and (global_eval == 1 or global_eval % 10 == 0 or cpu_fb > 0):
                    _atomic_json(args.out_dir / "gpu_stats_latest.json", {"eval": global_eval, "cpu_fallback_calls": cpu_fb, "stats": stats_now})

                exists = history_path.exists()
                with history_path.open("a", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    if not exists:
                        writer.writeheader()
                    writer.writerow(row)

                _save_ckpt(s_idx, stage_evals, stage_best_latent, stage_best_loss, stage_best_fom, w_drc)
                _atomic_json(
                    progress_path,
                    {
                        "status": "running",
                        "latest": row,
                        "best_any_fom": best_any_fom,
                        "best_high_beta_fom": best_high_beta_fom,
                        "final_drc_fom": final_drc_fom,
                        "stage_best_fom": stage_best_fom,
                        "drc_weight": w_drc,
                    },
                )
                best_disp = best_high_beta_fom if np.isfinite(best_high_beta_fom) else best_any_fom
                print(
                    f"[wdm4-3d] eval={global_eval:03d}/{total_budget} {stage_name[:3]} b={beta_val:g} "
                    f"FOM={fom:+.4f} T=[{row['t0']*100:4.1f},{row['t1']*100:4.1f},"
                    f"{row['t2']*100:4.1f},{row['t3']*100:4.1f}]% "
                    f"maxXT={row['max_xt']*100:4.1f}% ER_min={row['worst_er_db']:5.1f}dB "
                    f"bin={binarization:.3f} best={best_disp:+.4f} "
                    f"dt={elapsed_s:.1f}s (fwd={fwd_s:.1f},adj={adj_s:.1f}) "
                    f"vram={pid_vram}MiB free={gpu_free}MiB cpu_fb={cpu_fb}",
                    flush=True,
                )
                gc.collect()
                return float(loss), np.ascontiguousarray(grad_loss.ravel(), dtype=np.float64)

            restarts = 0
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
                    f"[lbfgsb-3d] sub-run finished beta={beta_val:g} status={res.status} "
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
                        f"[lbfgsb-3d] warm-restarting beta={beta_val:g} from stage_best "
                        f"with remaining budget {stage_budget - stage_evals}",
                        flush=True,
                    )
                    continue
                break

            cur_latent = stage_best_latent.copy()
            _save_ckpt(s_idx + 1, 0, cur_latent, float("inf"), float("-inf"), None)

        # Strict binary {0, 1} forward verification gate.
        if args.run_binary_gate:
            print("[binary-gate-3d] evaluating post-DRC thresholds {0.45, 0.48, 0.50, 0.52, 0.55}...", flush=True)
            if np.isfinite(final_drc_fom):
                base_source = "final_drc_physical"
                base_phys = final_drc_physical
            elif np.isfinite(best_high_beta_fom):
                base_source = "best_high_beta_physical"
                base_phys = best_high_beta_physical
            else:
                base_source = "best_any_physical"
                base_phys = best_any_physical

            def _eval_thresholds(phys_arr: np.ndarray, thresholds: tuple[float, ...], tag: str):
                entries = []
                best_f = float("-inf")
                best_m = None
                best_e = None
                for thr in thresholds:
                    bin_mask = apply_fixed_port_mask((phys_arr > thr).astype(np.float64), cfg)
                    opt.update_design([flatten_design_weights(bin_mask, cfg)])
                    tb0 = time.perf_counter()
                    _call_with_guard(opt.forward_run)
                    fom_b = float(np.asarray(opt.f0).reshape(-1)[0])
                    dt_b = time.perf_counter() - tb0
                    m_b = _summarize_from_coeffs(
                        opt.get_objective_arguments(), ch_freq_indices, ch_center_fi, args.cross_weight
                    )
                    entry = {
                        "source": tag,
                        "threshold": thr,
                        "fom": fom_b,
                        "elapsed_s": dt_b,
                        "solid_fraction": float(np.mean(bin_mask)),
                        **m_b,
                    }
                    entries.append(entry)
                    print(
                        f"[binary-gate-3d:{tag}] thr={thr:.2f} FOM={fom_b:+.4f} "
                        f"T={[round(v*100,1) for v in m_b['desired']]}% "
                        f"maxXT={m_b['max_xt']*100:.2f}% ER_min={m_b['worst_er_db']:.2f}dB "
                        f"dt={dt_b:.1f}s",
                        flush=True,
                    )
                    if fom_b > best_f:
                        best_f = fom_b
                        best_m = bin_mask.copy()
                        best_e = entry
                return entries, best_m, best_e

            gate_results, best_bin_mask, best_bin_meta = _eval_thresholds(
                base_phys, (0.45, 0.48, 0.50, 0.52, 0.55), base_source
            )
            extra_results = []
            if (
                np.isfinite(best_high_beta_fom)
                and base_source != "best_high_beta_physical"
                and float(np.mean(np.abs(best_high_beta_physical - base_phys))) > 1e-4
            ):
                print("[binary-gate-3d] also evaluating best_high_beta_physical at {0.48, 0.50, 0.52}...", flush=True)
                extra_results, _, _ = _eval_thresholds(
                    best_high_beta_physical, (0.48, 0.50, 0.52), "best_high_beta_physical"
                )

            assert best_bin_mask is not None and best_bin_meta is not None
            _save_structure(args.out_dir / "best_binary_raw.npz", best_bin_mask, binary=True)
            chosen_mask = best_bin_mask
            best_bin_payload = dict(best_bin_meta)
            best_bin_payload["all_thresholds"] = gate_results
            if extra_results:
                best_bin_payload["best_high_beta_thresholds"] = extra_results

            if args.clean_max_speck_px > 0:
                cleaned_mask, clean_stats = _clean_binary_specks(
                    best_bin_mask, args.clean_max_speck_px, cfg
                )
                cleanup_info = {
                    **clean_stats,
                    "fom_tol": float(args.clean_fom_tol),
                    "raw_fom": float(best_bin_meta["fom"]),
                    "adopted": False,
                }
                if clean_stats["changed_pixels"] > 0:
                    opt.update_design([flatten_design_weights(cleaned_mask, cfg)])
                    tc0 = time.perf_counter()
                    _call_with_guard(opt.forward_run)
                    fom_clean = float(np.asarray(opt.f0).reshape(-1)[0])
                    dt_clean = time.perf_counter() - tc0
                    m_clean = _summarize_from_coeffs(
                        opt.get_objective_arguments(), ch_freq_indices, ch_center_fi, args.cross_weight
                    )
                    _save_structure(args.out_dir / "best_binary_cleaned.npz", cleaned_mask, binary=True)
                    adopted = bool(fom_clean >= float(best_bin_meta["fom"]) - args.clean_fom_tol)
                    cleanup_info.update({
                        "cleaned_fom": fom_clean,
                        "delta_fom": float(fom_clean - float(best_bin_meta["fom"])),
                        "elapsed_s": float(dt_clean),
                        "solid_fraction": float(np.mean(cleaned_mask)),
                        "cleaned_metrics": m_clean,
                        "adopted": adopted,
                    })
                    print(
                        f"[binary-gate-3d:cleaned] max_px={args.clean_max_speck_px} "
                        f"rm_solid={clean_stats['removed_solid_components']} "
                        f"fill_void={clean_stats['filled_void_components']} "
                        f"chg_px={clean_stats['changed_pixels']} "
                        f"FOM={fom_clean:+.4f} (raw={best_bin_meta['fom']:+.4f}, delta={fom_clean-best_bin_meta['fom']:+.4f}) "
                        f"T={[round(v*100,1) for v in m_clean['desired']]}% "
                        f"maxXT={m_clean['max_xt']*100:.2f}% ER_min={m_clean['worst_er_db']:.2f}dB "
                        f"adopted={adopted} dt={dt_clean:.1f}s",
                        flush=True,
                    )
                    if adopted:
                        chosen_mask = cleaned_mask
                        best_bin_payload.update({
                            "source": f"{best_bin_meta['source']}_cleaned_le{args.clean_max_speck_px}px",
                            "fom": fom_clean,
                            "solid_fraction": float(np.mean(cleaned_mask)),
                            **m_clean,
                        })
                else:
                    cleanup_info["adopted"] = True
                    cleanup_info["cleaned_fom"] = float(best_bin_meta["fom"])
                    cleanup_info["delta_fom"] = 0.0
                    print(
                        f"[binary-gate-3d:cleaned] max_px={args.clean_max_speck_px}: 0 pixels changed.",
                        flush=True,
                    )
                best_bin_payload["cleanup"] = cleanup_info

            if args.drc_min_line_nm > 0.0 or args.drc_min_gap_nm > 0.0:
                drc_mask, drc_stats = _repair_binary_drc_nm(
                    chosen_mask,
                    min_line_nm=args.drc_min_line_nm,
                    min_gap_nm=args.drc_min_gap_nm,
                    cfg=cfg,
                )
                opt.update_design([flatten_design_weights(drc_mask, cfg)])
                td0 = time.perf_counter()
                _call_with_guard(opt.forward_run)
                fom_drc = float(np.asarray(opt.f0).reshape(-1)[0])
                dt_drc = time.perf_counter() - td0
                m_drc = _summarize_from_coeffs(
                    opt.get_objective_arguments(), ch_freq_indices, ch_center_fi, args.cross_weight
                )
                _save_structure(args.out_dir / "best_binary_drc_repaired.npz", drc_mask, binary=True)
                hard_drc_info = {
                    **drc_stats,
                    "fom": fom_drc,
                    "elapsed_s": float(dt_drc),
                    "metrics": m_drc,
                    "adopted": bool(args.prefer_hard_drc),
                }
                print(
                    f"[binary-gate-3d:hard-drc] line>={args.drc_min_line_nm:g}nm "
                    f"gap>={args.drc_min_gap_nm:g}nm chg_px={drc_stats['changed_pixels']} "
                    f"ret_line={drc_stats['solid_ge_min_line_before']:.3f}->{drc_stats['solid_ge_min_line_after']:.3f} "
                    f"ret_gap={drc_stats['void_ge_min_gap_before']:.3f}->{drc_stats['void_ge_min_gap_after']:.3f} "
                    f"FOM={fom_drc:+.4f} T={[round(v*100,1) for v in m_drc['desired']]}% "
                    f"maxXT={m_drc['max_xt']*100:.2f}% ER_min={m_drc['worst_er_db']:.2f}dB "
                    f"adopted={bool(args.prefer_hard_drc)} dt={dt_drc:.1f}s",
                    flush=True,
                )
                best_bin_payload["hard_drc_repair"] = hard_drc_info
                if args.prefer_hard_drc:
                    chosen_mask = drc_mask
                    best_bin_payload.update({
                        "source": (
                            f"{best_bin_payload['source']}_hard_drc_"
                            f"{int(round(args.drc_min_line_nm))}_{int(round(args.drc_min_gap_nm))}"
                        ),
                        "fom": fom_drc,
                        "solid_fraction": float(np.mean(drc_mask)),
                        **m_drc,
                    })

            _save_structure(args.out_dir / "best_binary_verified.npz", chosen_mask, binary=True)
            _atomic_json(args.out_dir / "best_binary_verified_meta.json", best_bin_payload)

        status_path.write_text("completed\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": "completed",
                    "global_eval": global_eval,
                    "best_any_fom": best_any_fom,
                    "best_high_beta_fom": best_high_beta_fom,
                    "final_drc_fom": final_drc_fom,
                }
            ),
            flush=True,
        )
    finally:
        try:
            sim.reset_meep()
        except Exception:
            pass


if __name__ == "__main__":
    main()
