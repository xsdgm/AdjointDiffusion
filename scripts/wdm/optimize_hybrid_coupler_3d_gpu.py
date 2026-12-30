#!/usr/bin/env python3
"""Single-GPU 3D Meep 1.37+ CUDA adjoint optimizer & exact-4-band verifier for broadband
1x2 50:50 splitters and 2x2 3-dB couplers on 300/150 nm X-cut TFLN.

Locked foundry stack (matches tfln_xcut_300_150_wdm4_64x36_3d):
  - 300 nm LN film / 150 nm etch / 150 nm residual slab
  - 70-deg sidewall (20 deg from vertical), 0.80 um top-width single-mode ridges
  - Exact 4-band Zelmon dispersion (1530/1550/1570/1590 nm), 0.2 dB/cm loss
  - Min line >= 220 nm, min gap >= 300 nm (Zhou/Sigmund c=1.0, eta_e=0.70, eta_d=0.22)
  - Exact y-mirror symmetry rho(x, -y) = rho(x, +y)
  - Resolution 20 (50 nm voxel) with NO_PARITY eigenmode excitation/projection
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import time

import autograd.numpy as anp
from autograd import grad, tensor_jacobian_product
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import meep as mp
import meep.adjoint as mpa
import numpy as np
from scipy import ndimage
from scipy.optimize import Bounds, minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guided_diffusion.pbs_builder import (
    build_tapered_ridge_blocks,
    create_pbs_mediums,
    get_cell_size,
    get_design_extents_um,
    get_design_flare_margin_px,
    get_design_pixel_sizes_um,
    get_design_volume,
    get_ridge_bottom_z,
    get_ridge_center_z,
    get_sim_design_grid,
    get_slab_center_z,
    make_design_grid,
    select_pol_band,
)
from guided_diffusion.pbs_platform import get_pbs_platform_config
from guided_diffusion.process_mapping import offset_density


BASE_PLATFORM = "tfln_xcut_300_150_wdm4_64x36_3d"
OPT_WLS_NM = (1595.0, 1577.5, 1560.0, 1542.5, 1525.0)  # descending wl => ascending freq
VERIFY_BAND_SPECS = (
    (1.53, [1515.0 + 2.5 * i for i in range(11)], 1530.0),  # 1515..1540
    (1.55, [1542.5 + 2.5 * i for i in range(8)], 1550.0),   # 1542.5..1560
    (1.57, [1562.5 + 2.5 * i for i in range(8)], 1570.0),   # 1562.5..1580
    (1.59, [1582.5 + 2.5 * i for i in range(10)], 1590.0),  # 1582.5..1605
)


def make_coupler_cfg(kind: str, resolution: int = 20):
    base = get_pbs_platform_config(BASE_PLATFORM)
    if kind == "1x2":
        sx, sy = 12.0, 5.0
        nx, ny = int(round(sx * resolution)), int(round(sy * resolution))
        return replace(
            base,
            name="tfln_xcut_300_150_coupler_1x2_3d",
            resolution=resolution,
            cell_size_x=18.0,
            cell_size_y=11.0,
            cell_size_z=4.0,
            pml_x=1.5,
            pml_y=1.5,
            pml_z=1.0,
            grid_nx=nx,
            grid_ny=ny,
            grid_nz=8,
            design_region_size_um=sx,
            design_region_size_x_um=sx,
            design_region_size_y_um=sy,
            source_x=-7.0,
            monitor_x_in=-6.5,
            monitor_x_out=6.5,
            source_span_y=2.0,
            source_span_z=2.0,
            monitor_span_y_in=2.0,
            monitor_span_y_out=2.0,
            monitor_span_z=2.0,
            input_wg_width=0.80,
            output_wg_width=0.80,
            output_offset_y=1.20,
            output_port_ys_um=(1.20, -1.20),
            fixed_port_extension_um=0.60,
            slab_confinement_width_um=7.0,
            snap_padded_design_extent_to_fdtd_grid=True,
            default_max_run_time=90.0,
        )
    if kind == "2x2":
        sx, sy = 22.0, 6.0
        nx, ny = int(round(sx * resolution)), int(round(sy * resolution))
        return replace(
            base,
            name="tfln_xcut_300_150_coupler_2x2_3d",
            resolution=resolution,
            cell_size_x=28.0,
            cell_size_y=12.0,
            cell_size_z=4.0,
            pml_x=1.5,
            pml_y=1.5,
            pml_z=1.0,
            grid_nx=nx,
            grid_ny=ny,
            grid_nz=8,
            design_region_size_um=sx,
            design_region_size_x_um=sx,
            design_region_size_y_um=sy,
            source_x=-12.0,
            monitor_x_in=-11.5,
            monitor_x_out=11.5,
            source_span_y=2.0,
            source_span_z=2.0,
            monitor_span_y_in=2.0,
            monitor_span_y_out=2.0,
            monitor_span_z=2.0,
            input_wg_width=0.80,
            output_wg_width=0.80,
            output_offset_y=1.20,
            output_port_ys_um=(1.20, -1.20),
            fixed_port_extension_um=0.60,
            slab_confinement_width_um=8.0,
            snap_padded_design_extent_to_fdtd_grid=True,
            default_max_run_time=110.0,
        )
    raise ValueError(f"Unsupported coupler kind: {kind!r}")


def get_coupler_port_ys(kind: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if kind == "1x2":
        return (0.0,), (1.20, -1.20)
    return (1.20, -1.20), (1.20, -1.20)


def get_coupler_fixed_mask(cfg, kind: str) -> np.ndarray:
    sx = float(cfg.design_region_size_x_um)
    sy = float(cfg.design_region_size_y_um)
    dx, dy = get_design_pixel_sizes_um(cfg)
    x = -0.5 * sx + (np.arange(cfg.grid_nx) + 0.5) * dx
    y = -0.5 * sy + (np.arange(cfg.grid_ny) + 0.5) * dy
    ext = float(cfg.fixed_port_extension_um)
    hw = 0.5 * float(cfg.input_wg_width)
    in_ys, out_ys = get_coupler_port_ys(kind)

    left = x < (-0.5 * sx + ext + 1e-12)
    right = x > (0.5 * sx - ext - 1e-12)
    in_y_mask = np.zeros_like(y, dtype=bool)
    for yc in in_ys:
        in_y_mask |= np.abs(y - yc) <= (hw + 1e-12)
    out_y_mask = np.zeros_like(y, dtype=bool)
    for yc in out_ys:
        out_y_mask |= np.abs(y - yc) <= (hw + 1e-12)

    mask = np.zeros((cfg.grid_nx, cfg.grid_ny), dtype=bool)
    mask[np.ix_(left, in_y_mask)] = True
    mask[np.ix_(right, out_y_mask)] = True
    return mask


def _bridge_coupler_margin(bridge: np.ndarray, m: int, cfg, kind: str) -> None:
    if m <= 0:
        return
    sy = float(cfg.design_region_size_y_um)
    _, dy = get_design_pixel_sizes_um(cfg)
    y = -0.5 * sy + (np.arange(cfg.grid_ny) + 0.5) * dy
    hw = 0.5 * float(cfg.input_wg_width)
    in_ys, out_ys = get_coupler_port_ys(kind)
    in_y_mask = np.zeros_like(y, dtype=bool)
    for yc in in_ys:
        in_y_mask |= np.abs(y - yc) <= (hw + 1e-12)
    out_y_mask = np.zeros_like(y, dtype=bool)
    for yc in out_ys:
        out_y_mask |= np.abs(y - yc) <= (hw + 1e-12)
    bridge[:m, m:m + cfg.grid_ny][:, in_y_mask] = True
    bridge[m + cfg.grid_nx:, m:m + cfg.grid_ny][:, out_y_mask] = True


def _slanted_3d_weights_coupler(struct_2d, cfg, kind: str):
    """Differentiable 70-deg slanted sidewall extrusion matching pbs_builder."""
    nx, ny, nz = get_sim_design_grid(cfg)
    m = get_design_flare_margin_px(cfg)
    if m > 0:
        z_x = anp.zeros((m, cfg.grid_ny), dtype=float)
        padded_x = anp.concatenate((z_x, struct_2d, z_x), axis=0)
        z_y = anp.zeros((nx, m), dtype=float)
        padded = anp.concatenate((z_y, padded_x, z_y), axis=1)
        bridge = np.zeros((nx, ny), dtype=bool)
        _bridge_coupler_margin(bridge, m, cfg, kind)
        padded = anp.where(bridge, 1.0, padded)
    else:
        padded = struct_2d

    if nz <= 1:
        return padded[:, :, None]
    if cfg.sidewall_angle_deg <= 0.0:
        return anp.stack([padded for _ in range(nz)], axis=2)

    dx, dy = get_design_pixel_sizes_um(cfg)
    tan_angle = float(np.tan(np.deg2rad(cfg.sidewall_angle_deg)))
    slices = []
    for iz in range(nz):
        depth_from_top = cfg.design_region_thickness_um * (1.0 - iz / (nz - 1))
        lateral_bias_um = depth_from_top * tan_angle
        slices.append(offset_density(padded, lateral_bias_um, dx, dy))
    return anp.stack(slices, axis=2)


def build_coupler_geometry(design_material, cfg, kind: str, core, top_clad, bot_clad):
    sx = float(cfg.cell_size_x)
    sy = float(cfg.cell_size_y)
    geom = []
    if cfg.bottom_cladding_thickness_um > 0:
        geom.append(
            mp.Block(
                center=mp.Vector3(z=-0.5 * cfg.cell_size_z + 0.5 * cfg.bottom_cladding_thickness_um),
                size=mp.Vector3(sx, sy, cfg.bottom_cladding_thickness_um),
                material=bot_clad,
            )
        )
    if cfg.top_cladding_thickness_um > 0:
        geom.append(
            mp.Block(
                center=mp.Vector3(z=0.5 * cfg.cell_size_z - 0.5 * cfg.top_cladding_thickness_um),
                size=mp.Vector3(sx, sy, cfg.top_cladding_thickness_um),
                material=top_clad,
            )
        )
    slab_w = float(cfg.slab_confinement_width_um or sy)
    geom.append(
        mp.Block(
            center=mp.Vector3(z=get_slab_center_z(cfg)),
            size=mp.Vector3(sx, slab_w, cfg.slab_thickness_um),
            material=core,
        )
    )
    in_ys, out_ys = get_coupler_port_ys(kind)
    dsx = float(cfg.design_region_size_x_um)
    stub_len = 0.5 * (sx - dsx) + 0.1
    cx_left = -0.5 * dsx - 0.5 * stub_len + 0.1
    cx_right = 0.5 * dsx + 0.5 * stub_len - 0.1
    for yc in in_ys:
        geom.extend(build_tapered_ridge_blocks(mp, cfg, core, cx_left, yc, cfg.input_wg_width, stub_len))
    for yc in out_ys:
        geom.extend(build_tapered_ridge_blocks(mp, cfg, core, cx_right, yc, cfg.output_wg_width, stub_len))
    ex, ey = get_design_extents_um(cfg)
    geom.append(
        mp.Block(
            center=mp.Vector3(z=get_ridge_center_z(cfg)),
            size=mp.Vector3(ex, ey, cfg.design_region_thickness_um),
            material=design_material,
        )
    )
    return geom


def build_mmi_warm_start(cfg, kind: str) -> np.ndarray:
    """Physics MMI warm-start soft-mapped to {0.15, 0.85}, fixed ports=1.0."""
    sx = float(cfg.design_region_size_x_um)
    sy = float(cfg.design_region_size_y_um)
    dx, dy = get_design_pixel_sizes_um(cfg)
    x = -0.5 * sx + (np.arange(cfg.grid_nx) + 0.5) * dx
    y = -0.5 * sy + (np.arange(cfg.grid_ny) + 0.5) * dy
    X, Y = np.meshgrid(x, y, indexing="ij")
    in_ys, out_ys = get_coupler_port_ys(kind)
    mask = np.zeros((cfg.grid_nx, cfg.grid_ny), dtype=bool)
    hw = 0.5 * float(cfg.input_wg_width)

    if kind == "1x2":
        mmi_hx, mmi_hy = 0.5 * 8.5, 0.5 * 3.6
        mask |= (np.abs(X) <= mmi_hx) & (np.abs(Y) <= mmi_hy)
        # Left smooth taper from x=-6.0 (hw=0.40) to x=-4.25 (hw=0.65)
        t_l = (X < -mmi_hx)
        u_l = np.clip((X + 0.5 * sx) / max(0.5 * sx - mmi_hx, 1e-6), 0.0, 1.0)
        mask |= t_l & (np.abs(Y) <= hw + 0.30 * u_l)
        # Right twin tapers connecting mmi_hx..+6.0 to y=+/-1.20
        t_r = (X > mmi_hx)
        u_r = np.clip((0.5 * sx - X) / max(0.5 * sx - mmi_hx, 1e-6), 0.0, 1.0)
        for yc in out_ys:
            mask |= t_r & (np.abs(Y - yc) <= hw + 0.22 * u_r)
    else:
        mmi_hx, mmi_hy = 0.5 * 16.0, 0.5 * 4.2
        mask |= (np.abs(X) <= mmi_hx) & (np.abs(Y) <= mmi_hy)
        t_l = (X < -mmi_hx)
        u_l = np.clip((X + 0.5 * sx) / max(0.5 * sx - mmi_hx, 1e-6), 0.0, 1.0)
        for yc in in_ys:
            mask |= t_l & (np.abs(Y - yc) <= hw + 0.25 * u_l)
        t_r = (X > mmi_hx)
        u_r = np.clip((0.5 * sx - X) / max(0.5 * sx - mmi_hx, 1e-6), 0.0, 1.0)
        for yc in out_ys:
            mask |= t_r & (np.abs(Y - yc) <= hw + 0.25 * u_r)

    mask = mask | mask[:, ::-1]
    soft = np.where(mask, 0.85, 0.15).astype(np.float64)
    fixed_mask = get_coupler_fixed_mask(cfg, kind)
    soft[fixed_mask] = 1.0
    return soft


def _atomic_npz(path: Path, **arrays) -> None:
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _query_gpu_mem(gpu_idx: int) -> tuple[int, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip()
        u, f = [int(x.strip()) for x in out.split(",")[:2]]
        return u, f
    except Exception:
        return -1, -1


def _query_pid_vram(pid: int) -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        )
        for ln in out.splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) == 2 and p[0].isdigit() and int(p[0]) == pid:
                return int(p[1])
        return 0
    except Exception:
        return -1


def _cpu_fallback_calls(sim=None) -> int:
    if sim is None or getattr(sim, "fields", None) is None:
        return -1
    try:
        return int(sim.fields.backend_stats.fallback_steps)
    except Exception:
        return -1


def _clean_binary_specks_sym(bin_mask: np.ndarray, max_px: int, fixed_mask: np.ndarray) -> tuple[np.ndarray, dict]:
    solid = bin_mask > 0.5
    cleaned = solid.copy()
    rm_s = 0
    lbl_s, ns = ndimage.label(cleaned)
    if ns > 0:
        sz = np.bincount(lbl_s.ravel())
        drop = np.where((sz > 0) & (sz <= max_px))[0]
        drop = drop[drop != 0]
        if len(drop):
            cleaned[np.isin(lbl_s, drop)] = False
            rm_s = int(len(drop))
    fill_v = 0
    lbl_v, nv = ndimage.label(~cleaned)
    if nv > 0:
        sz = np.bincount(lbl_v.ravel())
        fill = np.where((sz > 0) & (sz <= max_px))[0]
        fill = fill[fill != 0]
        if len(fill):
            cleaned[np.isin(lbl_v, fill)] = True
            fill_v = int(len(fill))
    # Preserve exact y-mirror symmetry
    cleaned = (0.5 * (cleaned.astype(np.float64) + cleaned[:, ::-1].astype(np.float64))) >= 0.5
    cleaned[fixed_mask] = True
    chg = int(np.sum(cleaned != solid))
    return cleaned.astype(np.float64), {"max_px": int(max_px), "rm_solid": rm_s, "fill_void": fill_v, "changed_pixels": chg}


def _euclidean_opening_retention(mask_hi: np.ndarray, diam_um: float, dx_hi: float, dy_hi: float) -> float:
    if diam_um <= 0.0:
        return 1.0
    r = 0.5 * diam_um
    edt_in = ndimage.distance_transform_edt(mask_hi, sampling=(dx_hi, dy_hi))
    eroded = edt_in >= r
    if not np.any(eroded):
        return 0.0
    dist_out = ndimage.distance_transform_edt(~eroded, sampling=(dx_hi, dy_hi))
    opened = dist_out <= r
    return float(np.sum(opened & mask_hi) / max(int(np.sum(mask_hi)), 1))


def compute_coupler_geometry_audit(bin_mask: np.ndarray, cfg, upsample: int = 2) -> dict:
    """Euclidean EDT DRC audit (50 nm/px upsampled by 2 => 25 nm/px)."""
    dx_um, dy_um = get_design_pixel_sizes_um(cfg)
    dx_hi, dy_hi = dx_um / upsample, dy_um / upsample
    solid = bin_mask > 0.5
    hi = np.repeat(np.repeat(solid, upsample, axis=0), upsample, axis=1)
    _, n_s = ndimage.label(solid)
    _, n_v = ndimage.label(~solid)
    lbl_s, ns = ndimage.label(solid)
    small_s = int(np.sum((np.bincount(lbl_s.ravel())[1:] <= 4))) if ns > 0 else 0
    lbl_v, nv = ndimage.label(~solid)
    small_v = int(np.sum((np.bincount(lbl_v.ravel())[1:] <= 4))) if nv > 0 else 0

    sidewalls = {}
    for angle_from_horiz in (70.0, 63.0):
        bias_um = cfg.design_region_thickness_um * math.tan(math.radians(90.0 - angle_from_horiz))
        edt_in = ndimage.distance_transform_edt(hi, sampling=(dx_hi, dy_hi))
        edt_out = ndimage.distance_transform_edt(~hi, sampling=(dx_hi, dy_hi))
        sdf_hi = np.where(hi, edt_in - 0.5 * min(dx_hi, dy_hi), -(edt_out - 0.5 * min(dx_hi, dy_hi)))
        bot_hi = sdf_hi > -bias_um
        void_hi = ~hi
        void_surv = float(np.sum((~bot_hi) & void_hi) / max(int(np.sum(void_hi)), 1))
        sidewalls[f"{int(round(angle_from_horiz))}deg"] = {
            "lateral_bias_per_side_nm": float(bias_um * 1000.0),
            "euclid_bottom_void_survival": void_surv,
            "euclid_bottom_solid_fraction": float(np.mean(bot_hi)),
        }

    return {
        "shape": list(solid.shape),
        "pixel_size_nm": [dx_um * 1000.0, dy_um * 1000.0],
        "edt_pixel_size_nm": [dx_hi * 1000.0, dy_hi * 1000.0],
        "solid_fraction": float(np.mean(solid)),
        "solid_components": int(n_s),
        "void_components": int(n_v),
        "small_solid_islands_le4px": small_s,
        "small_void_holes_le4px": small_v,
        "solid_ge_200nm_frac": _euclidean_opening_retention(hi, 0.20, dx_hi, dy_hi),
        "void_ge_200nm_frac": _euclidean_opening_retention(~hi, 0.20, dx_hi, dy_hi),
        "solid_ge_220nm_frac": _euclidean_opening_retention(hi, 0.22, dx_hi, dy_hi),
        "void_ge_220nm_frac": _euclidean_opening_retention(~hi, 0.22, dx_hi, dy_hi),
        "solid_ge_300nm_frac": _euclidean_opening_retention(hi, 0.30, dx_hi, dy_hi),
        "void_ge_300nm_frac": _euclidean_opening_retention(~hi, 0.30, dx_hi, dy_hi),
        "sidewalls": sidewalls,
    }


def _parse_beta_schedule(s: str) -> list[tuple[float, int]]:
    out = []
    for part in s.split(","):
        b, n = part.strip().split(":", 1)
        out.append((float(b), int(n)))
    return out


def _build_opt_problem(cfg, kind: str, freqs: list[float], max_run_time: float, decay_by: float, src_width: float):
    os.environ["RESOLUTION"] = str(cfg.resolution)
    fcen = 1.0 / 1.56
    fwidth = src_width * fcen
    core, top_clad, bot_clad = create_pbs_mediums(mp, cfg, fcen)
    no_parity = mp.NO_PARITY
    in_ys, out_ys = get_coupler_port_ys(kind)
    src_y = in_ys[0]  # 0.0 for 1x2, +1.20 (top) for 2x2

    design_vars = mp.MaterialGrid(make_design_grid(mp, cfg), top_clad, core, grid_type="U_MEAN")
    design_region = mpa.DesignRegion(design_vars, volume=get_design_volume(mp, cfg))
    pml = [
        mp.PML(cfg.pml_x, direction=mp.X),
        mp.PML(cfg.pml_y, direction=mp.Y),
        mp.PML(cfg.pml_z, direction=mp.Z),
    ]
    src_vol = mp.Volume(center=mp.Vector3(cfg.source_x, src_y, 0.0), size=mp.Vector3(0.0, cfg.source_span_y, cfg.source_span_z))

    def _make_src(band_idx: int):
        return mp.EigenModeSource(
            mp.GaussianSource(frequency=fcen, fwidth=fwidth),
            eig_parity=no_parity,
            eig_band=band_idx,
            direction=mp.NO_DIRECTION,
            eig_kpoint=mp.Vector3(1.0, 0.0, 0.0),
            size=mp.Vector3(0.0, cfg.source_span_y, cfg.source_span_z),
            center=mp.Vector3(cfg.source_x, src_y, 0.0),
        )

    sim = mp.Simulation(
        cell_size=get_cell_size(mp, cfg),
        boundary_layers=pml,
        geometry=build_coupler_geometry(design_vars, cfg, kind, core, top_clad, bot_clad),
        sources=[],
        eps_averaging=True,
        subpixel_tol=0.01,
        subpixel_maxeval=1000,
        resolution=cfg.resolution,
        default_material=top_clad,
    )
    src_band = select_pol_band(mp, sim, cfg, fcen, src_vol, "TE", no_parity)
    sim.change_sources([_make_src(src_band)])

    mon_in_vol = mp.Volume(center=mp.Vector3(cfg.monitor_x_in, src_y, 0.0), size=mp.Vector3(0.0, cfg.monitor_span_y_in, cfg.monitor_span_z))
    port_in = mpa.EigenmodeCoefficient(sim, mon_in_vol, mode=src_band, forward=True, eig_parity=no_parity)
    port_r_top = mpa.EigenmodeCoefficient(sim, mon_in_vol, mode=src_band, forward=False, eig_parity=no_parity)

    out_top_vol = mp.Volume(center=mp.Vector3(cfg.monitor_x_out, out_ys[0], 0.0), size=mp.Vector3(0.0, cfg.monitor_span_y_out, cfg.monitor_span_z))
    out_bot_vol = mp.Volume(center=mp.Vector3(cfg.monitor_x_out, out_ys[1], 0.0), size=mp.Vector3(0.0, cfg.monitor_span_y_out, cfg.monitor_span_z))
    port_out_top = mpa.EigenmodeCoefficient(sim, out_top_vol, mode=src_band, forward=True, eig_parity=no_parity)
    port_out_bot = mpa.EigenmodeCoefficient(sim, out_bot_vol, mode=src_band, forward=True, eig_parity=no_parity)

    if kind == "1x2":
        obj_args = [port_in, port_out_top, port_out_bot, port_r_top]

        def objective(a_in, a_top, a_bot, a_r):
            pin = anp.abs(a_in) ** 2 + 1e-30
            t_top = anp.abs(a_top) ** 2 / pin
            t_bot = anp.abs(a_bot) ** 2 / pin
            r_in = anp.abs(a_r) ** 2 / pin
            return -anp.mean((0.5 - t_top) ** 2 + (0.5 - t_bot) ** 2 + 0.5 * r_in ** 2)
    else:
        mon_in_bot_vol = mp.Volume(center=mp.Vector3(cfg.monitor_x_in, in_ys[1], 0.0), size=mp.Vector3(0.0, cfg.monitor_span_y_in, cfg.monitor_span_z))
        port_r_bot = mpa.EigenmodeCoefficient(sim, mon_in_bot_vol, mode=src_band, forward=False, eig_parity=no_parity)
        obj_args = [port_in, port_out_top, port_out_bot, port_r_top, port_r_bot]

        def objective(a_in, a_bar, a_cross, a_r1, a_r2):
            pin = anp.abs(a_in) ** 2 + 1e-30
            t = a_bar / (a_in + 1e-30)
            k = a_cross / (a_in + 1e-30)
            t_bar = anp.abs(t) ** 2
            t_cross = anp.abs(k) ** 2
            r1 = anp.abs(a_r1) ** 2 / pin
            r2 = anp.abs(a_r2) ** 2 / pin
            quad_err = (anp.real(anp.conj(t) * k) / (anp.sqrt(t_bar * t_cross) + 1e-8)) ** 2
            return -anp.mean(
                (0.5 - t_bar) ** 2
                + (0.5 - t_cross) ** 2
                + 2.0 * (t_bar - t_cross) ** 2
                + 0.10 * quad_err
                + 0.5 * (r1 ** 2 + r2 ** 2)
            )

    opt = mpa.OptimizationProblem(
        simulation=sim,
        objective_functions=objective,
        objective_arguments=obj_args,
        design_regions=[design_region],
        frequencies=freqs,
        decay_by=decay_by,
        maximum_run_time=max_run_time,
    )
    return sim, opt, src_band


def _summarize_coeffs(coeffs, kind: str) -> dict:
    a_in = np.asarray(coeffs[0]).reshape(-1)
    a_top = np.asarray(coeffs[1]).reshape(-1)
    a_bot = np.asarray(coeffs[2]).reshape(-1)
    a_r1 = np.asarray(coeffs[3]).reshape(-1)
    t = a_top / (a_in + 1e-30)
    k = a_bot / (a_in + 1e-30)
    t_top = np.abs(t) ** 2
    t_bot = np.abs(k) ** 2
    r1 = np.abs(a_r1) ** 2 / (np.abs(a_in) ** 2 + 1e-30)
    if kind == "2x2":
        a_r2 = np.asarray(coeffs[4]).reshape(-1)
        r2 = np.abs(a_r2) ** 2 / (np.abs(a_in) ** 2 + 1e-30)
        max_r = float(np.max(np.maximum(r1, r2)))
    else:
        r2 = np.zeros_like(r1)
        max_r = float(np.max(r1))
    tot = t_top + t_bot
    phase_deg = np.degrees(np.angle(k / (t + 1e-30)))
    imb_db = 10.0 * np.log10(np.maximum(t_top, 1e-12) / np.maximum(t_bot, 1e-12))
    return {
        "mean_total": float(np.mean(tot)),
        "min_total": float(np.min(tot)),
        "il_mean_db": float(-10.0 * math.log10(max(float(np.mean(tot)), 1e-12))),
        "il_max_db": float(-10.0 * math.log10(max(float(np.min(tot)), 1e-12))),
        "max_imb_db": float(np.max(np.abs(imb_db))),
        "mean_phase_deg": float(np.mean(np.abs(phase_deg))),
        "max_refl": max_r,
        "t_top": [float(v) for v in t_top],
        "t_bot": [float(v) for v in t_bot],
        "phase_deg": [float(v) for v in phase_deg],
    }


def _add_single_flux(sim, freq: float, center, size, weight: float = 1.0):
    return sim.add_flux(freq, 0.0, 1, mp.FluxRegion(center=center, size=size, weight=weight))


def verify_coupler_exact_4band(bin_mask: np.ndarray, cfg, kind: str, out_dir: Path, physical_gpu: int) -> dict:
    """Exact 4-band Zelmon res=20 sweep (1515..1605 nm, 37 pts) + 6-face power audit + plot."""
    os.environ["RESOLUTION"] = str(cfg.resolution)
    verify_dir = out_dir / "verify_res20"
    verify_dir.mkdir(parents=True, exist_ok=True)
    geom_audit = compute_coupler_geometry_audit(bin_mask, cfg, upsample=2)
    _atomic_json(verify_dir / "geometry_audit.json", geom_audit)
    print(
        f"[verify-{kind}] geometry_audit solid_ge220={geom_audit['solid_ge_220nm_frac']:.4f} "
        f"void_ge300={geom_audit['void_ge_300nm_frac']:.4f} "
        f"70deg_bot_void={geom_audit['sidewalls']['70deg']['euclid_bottom_void_survival']:.4f} "
        f"le4px=({geom_audit['small_solid_islands_le4px']},{geom_audit['small_void_holes_le4px']})",
        flush=True,
    )

    weights_3d = np.asarray(_slanted_3d_weights_coupler(bin_mask, cfg, kind), dtype=np.float64).ravel()
    in_ys, out_ys = get_coupler_port_ys(kind)
    no_parity = mp.NO_PARITY
    pml = [mp.PML(cfg.pml_x, direction=mp.X), mp.PML(cfg.pml_y, direction=mp.Y), mp.PML(cfg.pml_z, direction=mp.Z)]

    # Closed flux box surrounding the coupler
    bx_in = float(cfg.monitor_x_in)
    bx_out = float(cfg.monitor_x_out)
    bx_cx = 0.5 * (bx_in + bx_out)
    bx_lx = bx_out - bx_in
    by_hy = 0.5 * float(cfg.design_region_size_y_um) + 1.1
    by_ly = 2.0 * by_hy
    bz_hz = 0.90
    bz_lz = 2.0 * bz_hz

    def _run_band(band_wl_um: float, eval_wls_nm: list[float], center_wl_nm: float, src_y: float, do_audit: bool = True):
        fcen = 1.0 / band_wl_um
        f_eval = [1.0 / (w * 1e-3) for w in eval_wls_nm]
        f_min, f_max = min(f_eval), max(f_eval)
        fcen_src = 0.5 * (f_min + f_max)
        fwidth = max(0.20 * fcen_src, 1.5 * (f_max - f_min))
        core, top_clad, bot_clad = create_pbs_mediums(mp, cfg, fcen)
        design_vars = mp.MaterialGrid(make_design_grid(mp, cfg), top_clad, core, weights=weights_3d, grid_type="U_MEAN")
        src_vol = mp.Volume(center=mp.Vector3(cfg.source_x, src_y, 0.0), size=mp.Vector3(0.0, cfg.source_span_y, cfg.source_span_z))
        sim = mp.Simulation(
            cell_size=get_cell_size(mp, cfg),
            boundary_layers=pml,
            geometry=build_coupler_geometry(design_vars, cfg, kind, core, top_clad, bot_clad),
            sources=[],
            eps_averaging=True,
            subpixel_tol=0.01,
            subpixel_maxeval=1000,
            resolution=cfg.resolution,
            default_material=top_clad,
        )
        src_band = select_pol_band(mp, sim, cfg, fcen, src_vol, "TE", no_parity)
        sim.change_sources([
            mp.EigenModeSource(
                mp.GaussianSource(frequency=fcen_src, fwidth=fwidth),
                eig_parity=no_parity,
                eig_band=src_band,
                direction=mp.NO_DIRECTION,
                eig_kpoint=mp.Vector3(1.0, 0.0, 0.0),
                size=mp.Vector3(0.0, cfg.source_span_y, cfg.source_span_z),
                center=mp.Vector3(cfg.source_x, src_y, 0.0),
            )
        ])
        m_in = sim.add_mode_monitor(f_eval, mp.ModeRegion(center=mp.Vector3(bx_in, src_y, 0.0), size=mp.Vector3(0.0, cfg.monitor_span_y_in, cfg.monitor_span_z)))
        m_top = sim.add_mode_monitor(f_eval, mp.ModeRegion(center=mp.Vector3(bx_out, out_ys[0], 0.0), size=mp.Vector3(0.0, cfg.monitor_span_y_out, cfg.monitor_span_z)))
        m_bot = sim.add_mode_monitor(f_eval, mp.ModeRegion(center=mp.Vector3(bx_out, out_ys[1], 0.0), size=mp.Vector3(0.0, cfg.monitor_span_y_out, cfg.monitor_span_z)))
        m_in_other = None
        if kind == "2x2":
            other_y = in_ys[1] if abs(src_y - in_ys[0]) < 1e-6 else in_ys[0]
            m_in_other = sim.add_mode_monitor(f_eval, mp.ModeRegion(center=mp.Vector3(bx_in, other_y, 0.0), size=mp.Vector3(0.0, cfg.monitor_span_y_in, cfg.monitor_span_z)))

        flux_handles = None
        if do_audit:
            fc = 1.0 / (center_wl_nm * 1e-3)
            flux_handles = {
                "x_in": _add_single_flux(sim, fc, mp.Vector3(bx_in, 0.0, 0.0), mp.Vector3(0.0, by_ly, bz_lz), 1.0),
                "x_out": _add_single_flux(sim, fc, mp.Vector3(bx_out, 0.0, 0.0), mp.Vector3(0.0, by_ly, bz_lz), 1.0),
                "y_p": _add_single_flux(sim, fc, mp.Vector3(bx_cx, by_hy, 0.0), mp.Vector3(bx_lx, 0.0, bz_lz), 1.0),
                "y_m": _add_single_flux(sim, fc, mp.Vector3(bx_cx, -by_hy, 0.0), mp.Vector3(bx_lx, 0.0, bz_lz), -1.0),
                "z_p": _add_single_flux(sim, fc, mp.Vector3(bx_cx, 0.0, bz_hz), mp.Vector3(bx_lx, by_ly, 0.0), 1.0),
                "z_m": _add_single_flux(sim, fc, mp.Vector3(bx_cx, 0.0, -bz_hz), mp.Vector3(bx_lx, by_ly, 0.0), -1.0),
            }

        t0 = time.perf_counter()
        sim.run(until_after_sources=mp.stop_when_dft_decayed(tol=1e-6, minimum_run_time=45.0, maximum_run_time=cfg.default_max_run_time + 40.0))
        dt = time.perf_counter() - t0

        a_in = sim.get_eigenmode_coefficients(m_in, [src_band], eig_parity=no_parity).alpha[0, :, 0]
        a_r1 = sim.get_eigenmode_coefficients(m_in, [src_band], eig_parity=no_parity).alpha[0, :, 1]
        a_top = sim.get_eigenmode_coefficients(m_top, [src_band], eig_parity=no_parity).alpha[0, :, 0]
        a_bot = sim.get_eigenmode_coefficients(m_bot, [src_band], eig_parity=no_parity).alpha[0, :, 0]
        if m_in_other is not None:
            a_r2 = sim.get_eigenmode_coefficients(m_in_other, [src_band], eig_parity=no_parity).alpha[0, :, 1]
        else:
            a_r2 = np.zeros_like(a_r1)

        audit = None
        if flux_handles is not None:
            ci = min(range(len(eval_wls_nm)), key=lambda idx: abs(eval_wls_nm[idx] - center_wl_nm))
            p_mode = float(np.abs(a_in[ci]) ** 2) + 1e-30
            p_xin = float(mp.get_fluxes(flux_handles["x_in"])[0])
            p_xout = float(mp.get_fluxes(flux_handles["x_out"])[0])
            p_yp = float(mp.get_fluxes(flux_handles["y_p"])[0])
            p_ym = float(mp.get_fluxes(flux_handles["y_m"])[0])
            p_zp = float(mp.get_fluxes(flux_handles["z_p"])[0])
            p_zm = float(mp.get_fluxes(flux_handles["z_m"])[0])
            p_net_out = p_xout + p_yp + p_ym + p_zp + p_zm
            clos = p_net_out / max(p_xin, 1e-30)
            te_sum = float((np.abs(a_top[ci]) ** 2 + np.abs(a_bot[ci]) ** 2) / p_mode)
            audit = {
                "wl_nm": center_wl_nm,
                "closure": clos,
                "te0_sum": te_sum,
                "out_x_ug": max(0.0, p_xout / p_mode - te_sum),
                "rad_z": (p_zp + p_zm) / p_mode,
                "rad_z_plus": p_zp / p_mode,
                "rad_z_minus": p_zm / p_mode,
                "leak_y": (p_yp + p_ym) / p_mode,
                "refl_te0": float((np.abs(a_r1[ci]) ** 2 + np.abs(a_r2[ci]) ** 2) / p_mode),
            }
        sim.reset_meep()
        gc.collect()
        return a_top / a_in, a_bot / a_in, a_r1 / a_in, a_r2 / a_in, audit, dt

    wls_all, s_top_all, s_bot_all, s_r1_all, s_r2_all, audits = [], [], [], [], [], []
    for band_wl, eval_wls, center_nm in VERIFY_BAND_SPECS:
        st, sb, sr1, sr2, aud, dt = _run_band(band_wl, eval_wls, center_nm, in_ys[0], do_audit=True)
        wls_all.extend(eval_wls)
        s_top_all.append(st)
        s_bot_all.append(sb)
        s_r1_all.append(sr1)
        s_r2_all.append(sr2)
        audits.append(aud)
        ci = min(range(len(eval_wls)), key=lambda idx: abs(eval_wls[idx] - center_nm))
        t1, t2 = abs(st[ci]) ** 2, abs(sb[ci]) ** 2
        ph = math.degrees(np.angle(sb[ci] / (st[ci] + 1e-30)))
        print(
            f"[verify-{kind}] band={center_nm:.0f}nm: T_top={t1*100:.2f}% T_bot={t2*100:.2f}% "
            f"IL={-10*math.log10(max(t1+t2,1e-12)):.3f}dB imb={10*math.log10(max(t1,1e-12)/max(t2,1e-12)):+.2f}dB "
            f"dphi={ph:+.1f}deg clos={aud['closure']*100:.1f}% radZ={aud['rad_z']*100:.1f}% dt={dt:.1f}s",
            flush=True,
        )

    wls_arr = np.asarray(wls_all, dtype=np.float64)
    s_top = np.concatenate(s_top_all)
    s_bot = np.concatenate(s_bot_all)
    s_r1 = np.concatenate(s_r1_all)
    s_r2 = np.concatenate(s_r2_all)

    # Extra 2x2 Port-2 bottom-input excitation check on 1550 nm band
    port2_check = None
    if kind == "2x2":
        st2, sb2, sr1_2, sr2_2, _, dt2 = _run_band(1.55, [1542.5 + 2.5 * i for i in range(8)], 1550.0, in_ys[1], do_audit=False)
        # Note: due to y-symmetry, exciting bottom (y=-1.2) swaps top/bot relative to exciting top.
        ci = 3  # 1550 nm
        port2_check = {
            "wl_nm": 1550.0,
            "s_cross_top": [float(st2[ci].real), float(st2[ci].imag)],
            "s_bar_bot": [float(sb2[ci].real), float(sb2[ci].imag)],
            "t_cross_top": float(abs(st2[ci]) ** 2),
            "t_bar_bot": float(abs(sb2[ci]) ** 2),
            "phase_deg": float(math.degrees(np.angle(st2[ci] / (sb2[ci] + 1e-30)))),
            "dt_s": float(dt2),
        }
        print(
            f"[verify-2x2:port2] 1550nm: T_bar(bot)={port2_check['t_bar_bot']*100:.2f}% "
            f"T_cross(top)={port2_check['t_cross_top']*100:.2f}% dphi={port2_check['phase_deg']:+.1f}deg",
            flush=True,
        )

    t_top = np.abs(s_top) ** 2
    t_bot = np.abs(s_bot) ** 2
    t_tot = t_top + t_bot
    il_db = -10.0 * np.log10(np.maximum(t_tot, 1e-12))
    imb_db = 10.0 * np.log10(np.maximum(t_top, 1e-12) / np.maximum(t_bot, 1e-12))
    phase_deg = np.degrees(np.unwrap(np.angle(s_bot / (s_top + 1e-30))))
    # Wrap to [-180, 180] for readability
    phase_wrap = ((phase_deg + 180.0) % 360.0) - 180.0
    in_band = (wls_arr >= 1530.0) & (wls_arr <= 1590.0)

    np.savez_compressed(
        verify_dir / "coupler_sparams_res20.npz",
        wls_nm=wls_arr,
        s_bar=s_top,
        s_cross=s_bot,
        s_r1=s_r1,
        s_r2=s_r2,
    )
    summary = {
        "kind": kind,
        "resolution": cfg.resolution,
        "design_size_um": [cfg.design_region_size_x_um, cfg.design_region_size_y_um],
        "physical_gpu": physical_gpu,
        "inband_1530_1590": {
            "il_mean_db": float(np.mean(il_db[in_band])),
            "il_min_db": float(np.min(il_db[in_band])),
            "il_max_db": float(np.max(il_db[in_band])),
            "max_abs_imbalance_db": float(np.max(np.abs(imb_db[in_band]))),
            "phase_mean_deg": float(np.mean(phase_wrap[in_band])),
            "phase_min_deg": float(np.min(phase_wrap[in_band])),
            "phase_max_deg": float(np.max(phase_wrap[in_band])),
            "max_refl_db": float(10.0 * math.log10(max(float(np.max(np.abs(s_r1[in_band]) ** 2 + np.abs(s_r2[in_band]) ** 2)), 1e-12))),
        },
        "power_audits": audits,
        "port2_check": port2_check,
        "geometry_audit": geom_audit,
        "wls_nm": wls_arr.tolist(),
        "t_top": t_top.tolist(),
        "t_bot": t_bot.tolist(),
        "il_db": il_db.tolist(),
        "imb_db": imb_db.tolist(),
        "phase_deg": phase_wrap.tolist(),
    }
    _atomic_json(verify_dir / "coupler_verify_res20.json", summary)

    # Crisp 2-panel coupler summary plot
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.0, 1.35]})
    hx, hy = 0.5 * cfg.design_region_size_x_um, 0.5 * cfg.design_region_size_y_um
    ax0.imshow(bin_mask.T, origin="lower", cmap="gray_r", extent=[-hx, hx, -hy, hy], vmin=0, vmax=1, aspect="equal")
    ax0.set_title(
        f"{kind} Coupler Mask (300/150 nm, 70° Top)\n"
        f">=220nm: {geom_audit['solid_ge_220nm_frac']*100:.1f}%, >=300nm gap: {geom_audit['void_ge_300nm_frac']*100:.1f}%",
        fontsize=10, fontweight="bold",
    )
    ax0.set_xlabel("x (um)")
    ax0.set_ylabel("y (um)")

    ax1.plot(wls_arr, t_top * 100.0, color="#2563eb", lw=2.0, label="Top / Bar")
    ax1.plot(wls_arr, t_bot * 100.0, color="#dc2626", lw=2.0, ls="--", label="Bottom / Cross")
    ax1.plot(wls_arr, t_tot * 100.0, color="#059669", lw=2.2, label="Total T")
    ax1.axvspan(1530, 1590, color="#e2e8f0", alpha=0.45, zorder=0)
    ax1.set_ylim(0, 105)
    ax1.set_xlabel("Wavelength (nm)")
    ax1.set_ylabel("Transmission (%)")
    ax1.grid(True, alpha=0.3)
    ib = summary["inband_1530_1590"]
    ax1.set_title(
        f"Exact 4-Band 3D FDTD (res={cfg.resolution}): "
        f"IL={ib['il_mean_db']:.2f} dB (max {ib['il_max_db']:.2f}), |imb|≤{ib['max_abs_imbalance_db']:.2f} dB",
        fontsize=10, fontweight="bold",
    )
    ax1.legend(loc="center right", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(verify_dir / "coupler_summary.png", dpi=200)
    plt.close(fig)
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=("1x2", "2x2"), required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--physical-gpu", type=int, default=3)
    p.add_argument("--resolution", type=int, default=20)
    p.add_argument("--max-run-time", type=float, default=0.0)
    p.add_argument("--decay-by", type=float, default=1e-6)
    p.add_argument("--source-width", type=float, default=0.20)
    p.add_argument("--filter-radius-um", type=float, default=0.30)
    p.add_argument("--beta-schedule", default="")
    p.add_argument("--lbfgs-maxcor", type=int, default=12)
    p.add_argument("--lbfgs-maxls", type=int, default=6)
    p.add_argument("--drc-grad-ratio", type=float, default=0.15)
    p.add_argument("--drc-w-max", type=float, default=2000.0)
    p.add_argument("--eta-e", type=float, default=0.70)
    p.add_argument("--eta-d", type=float, default=0.22)
    p.add_argument("--constraint-c", type=float, default=1.0)
    p.add_argument("--clean-max-speck-px", type=int, default=4)
    p.add_argument("--clean-fom-tol", type=float, default=0.005)
    p.add_argument("--check-gradient", action="store_true")
    p.add_argument("--gradient-check-step", type=float, default=2e-3)
    p.add_argument("--gradient-check-max-rel-err", type=float, default=0.10)
    p.add_argument("--verify-after", action="store_true")
    p.add_argument("--init-npz", type=Path, default=None)
    p.add_argument("--init-soft-lo", type=float, default=0.15)
    p.add_argument("--init-soft-hi", type=float, default=0.85)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    mp.verbosity(0)
    cfg = make_coupler_cfg(args.kind, resolution=args.resolution)
    if args.max_run_time > 0.0:
        cfg = replace(cfg, default_max_run_time=float(args.max_run_time))
    if not args.beta_schedule:
        args.beta_schedule = "4:10,16:12,64:12,128:12" if args.kind == "1x2" else "4:12,16:14,64:14,128:14"

    shape = (cfg.grid_nx, cfg.grid_ny)
    size_x = float(cfg.design_region_size_x_um)
    size_y = float(cfg.design_region_size_y_um)
    design_res = ((cfg.grid_nx - 1) / size_x, (cfg.grid_ny - 1) / size_y)
    fixed_mask = get_coupler_fixed_mask(cfg, args.kind)
    freqs = [1.0 / (w * 1e-3) for w in OPT_WLS_NM]
    beta_stages = _parse_beta_schedule(args.beta_schedule)
    total_budget = sum(n for _, n in beta_stages)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / "refine_state.npz"
    hist_path = args.out_dir / "history.csv"
    status_path = args.out_dir / "status.txt"
    progress_path = args.out_dir / "progress.json"

    def filter_f(x):
        return mpa.conic_filter(x, args.filter_radius_um, size_x, size_y, design_res)

    def mapping(x_flat, beta_val: float):
        x2d = anp.reshape(x_flat, shape)
        x_sym = 0.5 * (x2d + x2d[:, ::-1])
        filt = filter_f(x_sym)
        return mpa.tanh_projection(filt, beta_val, 0.5).reshape(shape).flatten()

    if args.init_npz is not None:
        with np.load(args.init_npz) as z_init:
            arr_init = np.squeeze(np.asarray(z_init["arr_0"], dtype=np.float64))
        if arr_init.ndim != 2:
            raise ValueError(f"--init-npz must contain a 2D mask (got shape {arr_init.shape}) from {args.init_npz}")
        if float(np.max(arr_init)) > 1.5:
            arr_init = arr_init / 255.0
        if arr_init.shape != shape:
            factors = (shape[0] / float(arr_init.shape[0]), shape[1] / float(arr_init.shape[1]))
            arr_init = ndimage.zoom(arr_init, factors, order=1)
        arr_init = np.clip(arr_init, 0.0, 1.0)
        lo = float(args.init_soft_lo)
        hi = float(args.init_soft_hi)
        initial_latent = lo + (hi - lo) * arr_init
        initial_latent = 0.5 * (initial_latent + initial_latent[:, ::-1])
        initial_latent[fixed_mask] = 1.0
        print(f"[init-{args.kind}] loaded --init-npz {args.init_npz} soft=[{lo},{hi}] shape={shape}", flush=True)
    else:
        initial_latent = build_mmi_warm_start(cfg, args.kind)
    lower_2d = np.zeros(shape, dtype=np.float64)
    upper_2d = np.ones(shape, dtype=np.float64)
    lower_2d[fixed_mask] = 1.0
    upper_2d[fixed_mask] = 1.0
    bounds = Bounds(lower_2d.ravel(), upper_2d.ravel(), keep_feasible=True)

    if args.dry_run:
        os.environ["RESOLUTION"] = str(cfg.resolution)
        nx, ny, nz = (int(round(v)) for v in make_design_grid(mp, cfg))
        b0 = beta_stages[0][0]
        p0 = np.asarray(mapping(initial_latent.ravel(), b0), dtype=np.float64).reshape(shape)
        p0[fixed_mask] = 1.0
        w3d = _slanted_3d_weights_coupler(p0, cfg, args.kind)
        rng = np.random.default_rng(0)
        g_phys = np.asarray(
            tensor_jacobian_product(_slanted_3d_weights_coupler, 0)(p0, cfg, args.kind, rng.standard_normal((nx, ny, nz))),
            dtype=np.float64,
        )
        g_phys[fixed_mask] = 0.0
        g_lat = np.asarray(tensor_jacobian_product(mapping, 0)(initial_latent.ravel(), b0, g_phys.ravel()), dtype=np.float64).reshape(shape)
        g_lat[fixed_mask] = 0.0
        sym_err = float(np.max(np.abs(p0 - p0[:, ::-1])))
        tf_l = lambda x: mpa.tanh_projection(x, beta_stages[-1][0], 0.5)
        sf = lambda x: mpa.constraint_solid(x, args.constraint_c, args.eta_e, lambda z: filter_f(0.5 * (anp.reshape(z, shape) + anp.reshape(z, shape)[:, ::-1])), tf_l, design_res)
        vf = lambda x: mpa.constraint_void(x, args.constraint_c, args.eta_d, lambda z: filter_f(0.5 * (anp.reshape(z, shape) + anp.reshape(z, shape)[:, ::-1])), tf_l, design_res)
        gs, gv = float(sf(initial_latent.ravel())), float(vf(initial_latent.ravel()))
        gn_s, gn_v = float(np.linalg.norm(grad(sf)(initial_latent.ravel()))), float(np.linalg.norm(grad(vf)(initial_latent.ravel())))
        print(json.dumps({
            "mode": "dry-run", "kind": args.kind, "shape": list(shape), "sim_grid": [nx, ny, nz],
            "w3d_shape": list(np.asarray(w3d).shape), "sym_err": sym_err,
            "g_lat_norm": float(np.linalg.norm(g_lat)), "drc_g": [gs, gv], "drc_grad_norms": [gn_s, gn_v],
            "freqs_wl_nm": list(OPT_WLS_NM), "beta_stages": beta_stages, "total_budget": total_budget,
        }, indent=2), flush=True)
        return

    os.environ["MEEP_BACKEND"] = "cuda"
    os.environ.setdefault("MEEP_ALLOW_CPU_FALLBACK", "0")
    saved_stage_idx = 0
    saved_stage_evals = 0
    global_eval = 0
    cur_latent = initial_latent.copy()
    resume_sbest_lat = initial_latent.copy()
    resume_sbest_loss = float("inf")
    resume_sbest_fom = float("-inf")
    resume_w_drc: float | None = None
    best_hb_fom = float("-inf")
    best_hb_phys = np.asarray(mapping(initial_latent.ravel(), beta_stages[0][0]), dtype=np.float64).reshape(shape)
    best_hb_phys[fixed_mask] = 1.0
    final_phys = best_hb_phys.copy()

    if args.resume and ckpt_path.exists():
        with np.load(ckpt_path) as st:
            saved_stage_idx = int(st["stage_idx"])
            saved_stage_evals = int(st["stage_evals"])
            global_eval = int(st["global_eval"])
            cur_latent = np.asarray(st["cur_latent"], dtype=np.float64).reshape(shape)
            resume_sbest_lat = np.asarray(st["stage_best_latent"], dtype=np.float64).reshape(shape)
            resume_sbest_loss = float(st["stage_best_loss"])
            resume_sbest_fom = float(st["stage_best_fom"])
            wr = float(st["w_drc"])
            resume_w_drc = wr if math.isfinite(wr) else None
            best_hb_fom = float(st["best_hb_fom"])
            best_hb_phys = np.asarray(st["best_hb_phys"], dtype=np.float64).reshape(shape)
            final_phys = np.asarray(st["final_phys"], dtype=np.float64).reshape(shape)
        print(f"[resume-{args.kind}] global_eval={global_eval}/{total_budget} stage={saved_stage_idx} s_eval={saved_stage_evals}", flush=True)

    status_path.write_text("running\n", encoding="utf-8")
    sim, opt, src_band = _build_opt_problem(cfg, args.kind, freqs, cfg.default_max_run_time, args.decay_by, args.source_width)
    nx, ny, nz = (int(round(v)) for v in make_design_grid(mp, cfg))
    n_vars_3d = nx * ny * nz
    print(f"[init-{args.kind}] res={cfg.resolution} sim_grid=({nx},{ny},{nz}) src_band={src_band} wls={OPT_WLS_NM} budget={total_budget}", flush=True)

    def _pullback(grad_raw, phys_2d: np.ndarray, x_flat: np.ndarray, beta_val: float):
        ga = np.asarray(grad_raw, dtype=np.float64)
        g_flat = ga.sum(axis=1) if (ga.ndim == 2 and ga.shape[0] == n_vars_3d) else (ga.sum(axis=0) if (ga.ndim == 2 and ga.shape[1] == n_vars_3d) else ga.reshape(n_vars_3d))
        g3d = g_flat.reshape(nx, ny, nz)
        g_phys = np.asarray(tensor_jacobian_product(_slanted_3d_weights_coupler, 0)(phys_2d, cfg, args.kind, g3d), dtype=np.float64)
        g_phys[fixed_mask] = 0.0
        g_lat = np.asarray(tensor_jacobian_product(mapping, 0)(x_flat, beta_val, g_phys.ravel()), dtype=np.float64).reshape(shape)
        g_lat[fixed_mask] = 0.0
        return g_phys, g_lat

    def _update_phys(phys_2d: np.ndarray):
        w3d = np.asarray(_slanted_3d_weights_coupler(phys_2d, cfg, args.kind), dtype=np.float64).ravel()
        opt.update_design([w3d])

    def _save_ckpt(s_idx, s_ev, s_lat, s_loss, s_fom, w_drc_v):
        _atomic_npz(
            ckpt_path,
            stage_idx=np.asarray(s_idx, dtype=np.int64),
            stage_evals=np.asarray(s_ev, dtype=np.int64),
            global_eval=np.asarray(global_eval, dtype=np.int64),
            cur_latent=cur_latent,
            stage_best_latent=s_lat,
            stage_best_loss=np.asarray(s_loss, dtype=np.float64),
            stage_best_fom=np.asarray(s_fom, dtype=np.float64),
            w_drc=np.asarray(np.nan if w_drc_v is None else w_drc_v, dtype=np.float64),
            best_hb_fom=np.asarray(best_hb_fom, dtype=np.float64),
            best_hb_phys=best_hb_phys,
            final_phys=final_phys,
        )

    fields = [
        "eval", "stage_idx", "beta", "fom", "loss", "mean_total", "min_total",
        "il_mean_db", "il_max_db", "max_imb_db", "mean_phase_deg", "max_refl",
        "solid_c", "void_c", "w_drc", "binarization", "solid_frac",
        "fwd_s", "adj_s", "elapsed_s", "pid_vram_mib", "gpu_free_mib", "cpu_fb",
    ]
    best_bin_mask = None
    best_bin_meta = None
    try:
        if args.check_gradient and global_eval == 0:
            b0 = beta_stages[0][0]
            h = float(args.gradient_check_step)
            p0 = np.asarray(mapping(initial_latent.ravel(), b0), dtype=np.float64).reshape(shape)
            p0[fixed_mask] = 1.0
            _update_phys(p0)
            t0 = time.perf_counter()
            opt.forward_run()
            fom0 = float(np.asarray(opt.f0).reshape(-1)[0])
            tf = time.perf_counter()
            _, gr = opt(need_value=False, need_gradient=True)
            ta = time.perf_counter()
            _, gl = _pullback(gr, p0, initial_latent.ravel(), b0)
            interior = (initial_latent > h + 1e-6) & (initial_latent < 1.0 - h - 1e-6) & (~fixed_mask)
            d = np.where(interior, gl, 0.0)
            d = 0.5 * (d + d[:, ::-1])
            d = d / max(float(np.max(np.abs(d))), 1e-12)
            adj_dir = float(np.sum(gl * d))
            lp = np.clip(initial_latent + h * d, 0.0, 1.0); lp[fixed_mask] = 1.0
            lm = np.clip(initial_latent - h * d, 0.0, 1.0); lm[fixed_mask] = 1.0
            pp = np.asarray(mapping(lp.ravel(), b0), dtype=np.float64).reshape(shape); pp[fixed_mask] = 1.0
            pm = np.asarray(mapping(lm.ravel(), b0), dtype=np.float64).reshape(shape); pm[fixed_mask] = 1.0
            _update_phys(pp); opt.forward_run(); fp = float(np.asarray(opt.f0).reshape(-1)[0])
            _update_phys(pm); opt.forward_run(); fm = float(np.asarray(opt.f0).reshape(-1)[0])
            fd_dir = (fp - fm) / (2.0 * h)
            rel_err = abs(adj_dir - fd_dir) / max(abs(adj_dir), abs(fd_dir), 1e-12)
            gc_fb = _cpu_fallback_calls(opt.sim)
            print(
                f"[grad-check-{args.kind}] fom0={fom0:+.5f} adj={adj_dir:+.6e} fd={fd_dir:+.6e} "
                f"rel_err={rel_err*100:.2f}% fwd={tf-t0:.1f}s adj={ta-tf:.1f}s cpu_fb={gc_fb}",
                flush=True,
            )
            _atomic_json(args.out_dir / "grad_check.json", {"fom0": fom0, "adj_dir": adj_dir, "fd_dir": fd_dir, "rel_err": rel_err, "cpu_fb": gc_fb})
            if rel_err > args.gradient_check_max_rel_err:
                raise RuntimeError(f"Gradient check failed on {args.kind}: rel_err={rel_err:.4f}")

        if not (args.resume and saved_stage_idx >= len(beta_stages)):
            for s_idx, (beta_val, stage_budget) in enumerate(beta_stages):
                if s_idx < saved_stage_idx:
                    continue
                if s_idx == saved_stage_idx and saved_stage_evals > 0:
                    s_evals = saved_stage_evals
                    s_best_loss = resume_sbest_loss
                    s_best_lat = resume_sbest_lat.copy()
                    s_best_fom = resume_sbest_fom
                    w_drc = resume_w_drc
                    x_start = s_best_lat.ravel().astype(np.float64)
                else:
                    s_evals = 0
                    s_best_loss = float("inf")
                    s_best_lat = cur_latent.copy()
                    s_best_fom = float("-inf")
                    w_drc = None
                    x_start = cur_latent.ravel().astype(np.float64)

                sym_filter = lambda z: filter_f(0.5 * (anp.reshape(z, shape) + anp.reshape(z, shape)[:, ::-1]))
                tf_b = lambda x, _b=beta_val: mpa.tanh_projection(x, _b, 0.5)
                solid_f = lambda x, _tf=tf_b: mpa.constraint_solid(x, args.constraint_c, args.eta_e, sym_filter, _tf, design_res)
                void_f = lambda x, _tf=tf_b: mpa.constraint_void(x, args.constraint_c, args.eta_d, sym_filter, _tf, design_res)

                def fun_and_grad(x_flat):
                    nonlocal global_eval, s_evals, w_drc, s_best_loss, s_best_lat, s_best_fom, best_hb_fom, best_hb_phys, final_phys
                    t_ev = time.perf_counter()
                    global_eval += 1
                    s_evals += 1
                    x2d = np.clip(x_flat.reshape(shape), 0.0, 1.0)
                    x2d = 0.5 * (x2d + x2d[:, ::-1])
                    x2d[fixed_mask] = 1.0
                    phys = np.asarray(mapping(x2d.ravel(), beta_val), dtype=np.float64).reshape(shape)
                    phys[fixed_mask] = 1.0
                    _update_phys(phys)

                    t0 = time.perf_counter()
                    opt.forward_run()
                    fom = float(np.asarray(opt.f0).reshape(-1)[0])
                    tf_t = time.perf_counter()
                    _, g_raw = opt(need_value=False, need_gradient=True)
                    ta_t = time.perf_counter()
                    _, g_lat = _pullback(g_raw, phys, x2d.ravel(), beta_val)

                    flat = x2d.ravel()
                    gs = float(solid_f(flat))
                    gv = float(void_f(flat))
                    g_s = np.asarray(grad(solid_f)(flat), dtype=np.float64).reshape(shape)
                    g_v = np.asarray(grad(void_f)(flat), dtype=np.float64).reshape(shape)
                    g_s[fixed_mask] = 0.0
                    g_v[fixed_mask] = 0.0
                    if w_drc is None:
                        gn_drc = float(np.linalg.norm(g_s + g_v))
                        gn_lat = float(np.linalg.norm(g_lat))
                        w_drc = float(np.clip(args.drc_grad_ratio * max(gn_lat, 1e-4) / max(gn_drc, 1e-8), 1.0, args.drc_w_max))
                        print(f"[drc-{args.kind}] b={beta_val:g} gs0={gs:.3e} gv0={gv:.3e} |g_lat|={gn_lat:.3e} |g_drc|={gn_drc:.3e} -> w_drc={w_drc:.2f}", flush=True)
                    loss = -fom + w_drc * (gs + gv)
                    g_loss = -g_lat + w_drc * (g_s + g_v)
                    g_loss = 0.5 * (g_loss + g_loss[:, ::-1])
                    g_loss[fixed_mask] = 0.0

                    m = _summarize_coeffs(opt.get_objective_arguments(), args.kind)
                    bin_e = float(np.mean(4.0 * phys * (1.0 - phys)))
                    if loss < s_best_loss:
                        s_best_loss = loss
                        s_best_lat = x2d.copy()
                        s_best_fom = fom
                        final_phys = phys.copy()
                        _atomic_npz(args.out_dir / "final_phys.npz", arr_0=np.rint(phys * 255.0).astype(np.uint8)[None, :, :, None])
                    if beta_val >= 64.0 and fom > best_hb_fom:
                        best_hb_fom = fom
                        best_hb_phys = phys.copy()

                    vram = _query_pid_vram(os.getpid())
                    _, free_mib = _query_gpu_mem(args.physical_gpu)
                    fb = _cpu_fallback_calls(opt.sim)
                    row = {
                        "eval": global_eval, "stage_idx": s_idx + 1, "beta": beta_val,
                        "fom": fom, "loss": loss, "mean_total": m["mean_total"], "min_total": m["min_total"],
                        "il_mean_db": m["il_mean_db"], "il_max_db": m["il_max_db"], "max_imb_db": m["max_imb_db"],
                        "mean_phase_deg": m["mean_phase_deg"], "max_refl": m["max_refl"],
                        "solid_c": gs, "void_c": gv, "w_drc": w_drc, "binarization": bin_e, "solid_frac": float(np.mean(phys)),
                        "fwd_s": tf_t - t0, "adj_s": ta_t - tf_t, "elapsed_s": time.perf_counter() - t_ev,
                        "pid_vram_mib": vram, "gpu_free_mib": free_mib, "cpu_fb": fb,
                    }
                    ex = hist_path.exists()
                    with hist_path.open("a", newline="", encoding="utf-8") as f:
                        wr = csv.DictWriter(f, fieldnames=fields)
                        if not ex:
                            wr.writeheader()
                        wr.writerow(row)
                    _save_ckpt(s_idx, s_evals, s_best_lat, s_best_loss, s_best_fom, w_drc)
                    _atomic_json(progress_path, {"status": "running", "kind": args.kind, "latest": row, "best_hb_fom": best_hb_fom})
                    print(
                        f"[{args.kind}] eval={global_eval:02d}/{total_budget} b={beta_val:g} FOM={fom:+.5f} "
                        f"IL={m['il_mean_db']:.2f}dB(max {m['il_max_db']:.2f}) |imb|={m['max_imb_db']:.2f}dB "
                        f"dphi={m['mean_phase_deg']:.1f}deg Rmax={m['max_refl']*100:.2f}% bin={bin_e:.3f} "
                        f"dt={row['elapsed_s']:.1f}s vram={vram}MiB fb={fb}",
                        flush=True,
                    )
                    gc.collect()
                    return float(loss), np.ascontiguousarray(g_loss.ravel(), dtype=np.float64)

                rem = stage_budget - s_evals
                if rem > 0:
                    minimize(
                        fun_and_grad, x_start, method="L-BFGS-B", jac=True, bounds=bounds,
                        options={"maxfun": rem, "maxiter": rem, "maxcor": args.lbfgs_maxcor, "maxls": args.lbfgs_maxls, "ftol": 1e-12, "gtol": 1e-9},
                    )
                cur_latent = s_best_lat.copy()
                _save_ckpt(s_idx + 1, 0, cur_latent, float("inf"), float("-inf"), None)

        # Strict binary {0,1} multi-threshold gate + <=4px speck cleanup (NO destructive hard-DRC override).
        base_phys = final_phys if np.all(np.isfinite(final_phys)) else best_hb_phys
        best_f = float("-inf")
        gate_rows = []
        for thr in (0.45, 0.48, 0.50, 0.52, 0.55):
            bm = (base_phys >= thr).astype(np.float64)
            bm = (0.5 * (bm + bm[:, ::-1])) >= 0.5
            bm = bm.astype(np.float64)
            bm[fixed_mask] = 1.0
            _update_phys(bm)
            opt.forward_run()
            f_b = float(np.asarray(opt.f0).reshape(-1)[0])
            m_b = _summarize_coeffs(opt.get_objective_arguments(), args.kind)
            row = {"thr": thr, "fom": f_b, **m_b}
            gate_rows.append(row)
            print(
                f"[binary-gate-{args.kind}] thr={thr:.2f} FOM={f_b:+.5f} IL={m_b['il_mean_db']:.2f}dB "
                f"|imb|={m_b['max_imb_db']:.2f}dB dphi={m_b['mean_phase_deg']:.1f}deg",
                flush=True,
            )
            if f_b > best_f:
                best_f = f_b
                best_bin_mask = bm.copy()
                best_bin_meta = {"source": f"final_phys_thr_{thr:.2f}", **row}

        chosen = best_bin_mask
        if args.clean_max_speck_px > 0:
            cm, cstats = _clean_binary_specks_sym(best_bin_mask, args.clean_max_speck_px, fixed_mask)
            if cstats["changed_pixels"] > 0:
                _update_phys(cm)
                opt.forward_run()
                fc = float(np.asarray(opt.f0).reshape(-1)[0])
                mc = _summarize_coeffs(opt.get_objective_arguments(), args.kind)
                adopted = bool(fc >= best_f - args.clean_fom_tol)
                print(f"[binary-gate-{args.kind}:cleaned] chg_px={cstats['changed_pixels']} FOM={fc:+.5f} (raw={best_f:+.5f}) adopted={adopted}", flush=True)
                best_bin_meta["cleanup"] = {**cstats, "fom": fc, "adopted": adopted, "metrics": mc}
                if adopted:
                    chosen = cm
                    best_bin_meta["source"] += "_cleaned"
                    best_bin_meta["fom"] = fc
                    best_bin_meta.update(mc)
        best_bin_meta["all_thresholds"] = gate_rows
        _atomic_npz(args.out_dir / "best_binary_verified.npz", arr_0=((chosen > 0.5).astype(np.uint8) * 255)[None, :, :, None])
        (args.out_dir / "final_phys.npz").unlink(missing_ok=True)
        _atomic_json(args.out_dir / "best_binary_verified_meta.json", best_bin_meta)
        best_bin_mask = chosen
    finally:
        try:
            sim.reset_meep()
        except Exception:
            pass
        gc.collect()

    if args.verify_after and best_bin_mask is not None:
        verify_coupler_exact_4band(best_bin_mask, cfg, args.kind, args.out_dir, args.physical_gpu)
    status_path.write_text("completed\n", encoding="utf-8")


if __name__ == "__main__":
    main()
