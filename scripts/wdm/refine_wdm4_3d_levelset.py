#!/usr/bin/env python3
"""3D top-surface continuous level-set edge optimizer for the 64x36 um 4-ch TFLN WDM.

Targets the locked 300 nm film / 150 nm etch / 150 nm slab X-cut TFLN stack with
70-deg sidewall (20 deg from vertical, top-face reference plane) starting from the
continuous Shapely 220/300 nm trimmed ``sdf_50nm_um`` layout.

Runs single-GPU CUDA Meep 1.37+ using one persistent simulation + adjoint problem,
verifies central finite-difference gradients before taking any step, projects the
boundary velocity away from thin ridges (<220 nm) / narrow gaps (<300 nm), and
gates every trial step with ``WDM4GeometryGuard`` (25 nm Euclidean 220/300 nm EDT,
70-deg bottom trench survival, 4-connected topology preservation, port continuity).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    gaussian_filter,
    label,
    map_coordinates,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guided_diffusion import pbs_builder as b
from guided_diffusion.pbs_platform import get_pbs_platform_config

DEFAULT_PLATFORM = "tfln_xcut_300_150_wdm4_64x36_3d"
DEFAULT_NPZ = (
    REPO_ROOT
    / "results"
    / "wdm4_64x36_top70_drc220_300"
    / "wdm4_64x36_top70_drc220_300_trimmed.npz"
)
CHANNEL_WLS_NM = (1530.0, 1550.0, 1570.0, 1590.0)
PORT_COLORS = ("#2563eb", "#059669", "#d97706", "#dc2626")


def _atomic_json(path: Path, payload: dict) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_npz(path: Path, **arrays) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _upsample_center_bilinear(arr: np.ndarray, factor: int) -> np.ndarray:
    """Bilinear upsampling aligned strictly to pixel centers (zero shift when arr==0)."""
    arr = np.asarray(arr, dtype=np.float64)
    nx, ny = arr.shape
    f = int(factor)
    ux = (np.arange(nx * f, dtype=np.float64) + 0.5) / float(f) - 0.5
    uy = (np.arange(ny * f, dtype=np.float64) + 0.5) / float(f) - 0.5
    xx, yy = np.meshgrid(ux, uy, indexing="ij")
    return map_coordinates(arr, [xx, yy], order=1, mode="nearest")


def _open_euclid_padded(mask: np.ndarray, radius_um: float, pitch_um: float) -> np.ndarray:
    if radius_um <= 0.0:
        return np.asarray(mask, dtype=bool).copy()
    pad = int(math.ceil(radius_um / pitch_um)) + 2
    mp_arr = np.pad(np.asarray(mask, dtype=bool), pad, mode="edge")
    d_in = distance_transform_edt(mp_arr) * pitch_um
    eroded = d_in >= (radius_um - 1e-9)
    if not np.any(eroded):
        return np.zeros_like(mask, dtype=bool)
    d_out = distance_transform_edt(~eroded) * pitch_um
    return (d_out <= (radius_um + 1e-9))[pad:-pad, pad:-pad]


def _fast_component_correspondence(old: np.ndarray, new: np.ndarray) -> bool:
    """No 4-connected component birth/death/split/merge (fast int64 pair hash)."""
    lo, no = label(old)
    ln, nn = label(new)
    if no != nn:
        return False
    if no == 0:
        return True
    lo_f = lo.ravel()
    ln_f = ln.ravel()
    keep = (lo_f > 0) & (ln_f > 0)
    if not np.any(keep):
        return False
    keys = (lo_f[keep].astype(np.int64) << 32) | ln_f[keep].astype(np.int64)
    uniq = np.unique(keys)
    if uniq.size != no:
        return False
    u_old = uniq >> 32
    u_new = uniq & 0xFFFFFFFF
    return (np.unique(u_old).size == no) and (np.unique(u_new).size == nn)


class TopLevelSetWDM4:
    """Top-face continuous SDF parameterization matching the 70-deg 3D Meep grid."""

    def __init__(self, sdf_50nm_init_um: np.ndarray, cfg, ramp_um: float | None = None):
        self.cfg = cfg
        if cfg.simulation_dim != 3 or cfg.sidewall_reference_plane != "top":
            raise ValueError(f"Platform '{cfg.name}' must be a top-referenced 3D platform")
        dx, dy = b.get_design_pixel_sizes_um(cfg)
        if not np.isclose(dx, dy):
            raise ValueError(f"Square process pixels required, got ({dx}, {dy})")
        self.dx = float(dx)
        self.ramp_um = float(self.dx if ramp_um is None else ramp_um)
        self.size_x, self.size_y = b.get_design_size_xy_um(cfg)

        expected_50 = (cfg.grid_nx * 2, cfg.grid_ny * 2)
        sdf_50 = np.asarray(sdf_50nm_init_um, dtype=np.float64)
        if sdf_50.shape != expected_50:
            raise ValueError(f"Expected sdf_50nm_um shape {expected_50}, got {sdf_50.shape}")
        if not np.isfinite(sdf_50).all():
            raise ValueError("sdf_50nm_um contains non-finite values")
        self.sdf_50nm_init = sdf_50.copy()

        self.m = b.get_design_flare_margin_px(cfg)
        self.nx, self.ny, self.nz = b.get_sim_design_grid(cfg)
        self.core = (slice(self.m, self.m + cfg.grid_nx), slice(self.m, self.m + cfg.grid_ny))

        # 2x2 cell average matches exact pixel centers of the 100 nm core grid.
        sdf_core_um = sdf_50.reshape(cfg.grid_nx, 2, cfg.grid_ny, 2).mean(axis=(1, 3))
        phi0 = np.full((self.nx, self.ny), -0.5, dtype=np.float64)
        phi0[self.core] = sdf_core_um
        if self.m > 0:
            bridge = np.zeros((self.nx, self.ny), dtype=bool)
            b._bridge_fixed_ports_across_margin(bridge, self.m, cfg)
            phi0 = np.where(bridge, np.maximum(phi0, 0.25), phi0)
        self.phi0_um = phi0

        # Freeze flare margin, fixed lead-in ports, and a 2-px core perimeter.
        self.allowed = np.zeros((self.nx, self.ny), dtype=bool)
        allowed_core = ~b.get_fixed_port_mask(cfg)
        allowed_core[:2, :] = False
        allowed_core[-2:, :] = False
        allowed_core[:, :2] = False
        allowed_core[:, -2:] = False
        self.allowed[self.core] = allowed_core

        self.free = np.zeros((self.nx, self.ny), dtype=bool)
        self.update_band(np.zeros_like(self.phi0_um))

        # iz=0 is the widest ridge bottom on the slab; iz=nz-1 is the top face (bias=0).
        if self.nz > 1:
            depth_from_top = cfg.design_region_thickness_um * (
                1.0 - np.arange(self.nz, dtype=np.float64) / float(self.nz - 1)
            )
        else:
            depth_from_top = np.zeros(1, dtype=np.float64)
        self.bias_um = depth_from_top * math.tan(math.radians(float(cfg.sidewall_angle_deg)))
        assert abs(self.bias_um[-1]) <= 1e-12, "Top-plane bias must be zero at iz=nz-1"
        assert np.all(np.diff(self.bias_um) <= 1e-12), "Sidewall must widen toward iz=0 bottom"

    def update_band(self, delta_um: np.ndarray, band_um: float = 0.30) -> None:
        self.free = self.allowed & (np.abs(self.phi0_um + delta_um) <= float(band_um))

    def weights(self, delta_um: np.ndarray) -> np.ndarray:
        phi = self.phi0_um + delta_um
        q = 0.5 + (phi[:, :, None] + self.bias_um[None, None, :]) / self.ramp_um
        return np.clip(q, 0.0, 1.0)

    def pullback(self, delta_um: np.ndarray, grad_raw) -> np.ndarray:
        n_vars_3d = self.nx * self.ny * self.nz
        g_arr = np.asarray(grad_raw, dtype=np.float64)
        if g_arr.ndim == 2 and g_arr.shape[0] == n_vars_3d:
            g_flat = g_arr.sum(axis=1)
        elif g_arr.ndim == 2 and g_arr.shape[1] == n_vars_3d:
            g_flat = g_arr.sum(axis=0)
        else:
            g_flat = g_arr.reshape(n_vars_3d)
        grad_3d = g_flat.reshape(self.nx, self.ny, self.nz)
        phi = self.phi0_um + delta_um
        q = 0.5 + (phi[:, :, None] + self.bias_um[None, None, :]) / self.ramp_um
        deriv = ((q > 0.0) & (q < 1.0)).astype(np.float64)
        deriv[(q == 0.0) | (q == 1.0)] = 0.5
        deriv /= self.ramp_um
        return np.sum(grad_3d * deriv, axis=2) * self.free

    def sdf_50nm(self, delta_um: np.ndarray) -> np.ndarray:
        d_core = np.asarray(delta_um[self.core], dtype=np.float64)
        if not np.any(d_core):
            return self.sdf_50nm_init.copy()
        return self.sdf_50nm_init + _upsample_center_bilinear(d_core, 2)


class WDM4GeometryGuard:
    """25 nm Euclidean 220/300 nm DRC + 70-deg trench + topology + port guard."""

    def __init__(
        self,
        mapping: TopLevelSetWDM4,
        baseline_delta_um: np.ndarray | None = None,
        min_line_nm: float = 220.0,
        min_gap_nm: float = 300.0,
        strict_zero_drc: bool = False,
        retention_floor_pct: float = 99.50,
        retention_drop_tol_pct: float = 0.15,
    ):
        self.mapping = mapping
        self.min_line_nm = float(min_line_nm)
        self.min_gap_nm = float(min_gap_nm)
        self.strict_zero_drc = bool(strict_zero_drc)
        self.retention_floor_pct = float(retention_floor_pct)
        self.retention_drop_tol_pct = float(retention_drop_tol_pct)
        self.dx_25_um = 0.025
        self.etch_nm = float(mapping.cfg.etch_depth_um) * 1000.0
        self.sidewall_from_vert_deg = float(mapping.cfg.sidewall_angle_deg)
        self.bot_bias_um = float(mapping.cfg.etch_depth_um) * math.tan(
            math.radians(self.sidewall_from_vert_deg)
        )
        self.bottom_min_gap_nm = self.min_gap_nm - 2.0 * self.bot_bias_um * 1000.0

        d0 = np.zeros_like(mapping.phi0_um) if baseline_delta_um is None else baseline_delta_um
        sdf0 = mapping.sdf_50nm(d0)
        self.mask0_25 = _upsample_center_bilinear(sdf0, 2) > 0.0
        self.budget_metrics = self.audit_mask_25nm(self.mask0_25)

    def _check_ports(self, mask_25: np.ndarray) -> bool:
        cfg = self.mapping.cfg
        ny4 = mask_25.shape[1]
        dy = self.mapping.size_y / float(ny4)
        y = -0.5 * self.mapping.size_y + (np.arange(ny4) + 0.5) * dy
        left_col = mask_25[0, :]
        right_col = mask_25[-1, :]
        in_hw = 0.5 * float(cfg.input_wg_width)
        out_hw = 0.5 * float(cfg.output_wg_width)
        if not bool(np.all(left_col[np.abs(y) <= in_hw - 0.05])):
            return False
        for spec in b.get_output_port_specs(cfg):
            py = float(spec["center_y"])
            if not bool(np.all(right_col[np.abs(y - py) <= out_hw - 0.05])):
                return False
        return True

    def audit_mask_25nm(self, mask_25: np.ndarray) -> dict:
        nx4, ny4 = mask_25.shape
        nx1, ny1 = nx4 // 4, ny4 // 4
        r_line_um = 0.5 * self.min_line_nm * 1e-3
        r_gap_um = 0.5 * self.min_gap_nm * 1e-3

        def _cluster_stats(def_mask: np.ndarray) -> tuple[int, int]:
            lbl_d, n_d = label(def_mask)
            if n_d == 0:
                return 0, 0
            sz = np.bincount(lbl_d.ravel())[1:]
            return int(np.sum(sz >= 64)), int(sz.max())

        op_s = _open_euclid_padded(mask_25, r_line_um, self.dx_25_um)
        def_s = mask_25 & (~op_s)
        full_s = int(np.sum(def_s.reshape(nx1, 4, ny1, 4).all(axis=(1, 3))))
        tot_s = max(int(np.sum(mask_25)), 1)
        def_s_px = int(np.sum(def_s))
        c64_s, maxc_s = _cluster_stats(def_s)

        void_25 = ~mask_25
        op_v = _open_euclid_padded(void_25, r_gap_um, self.dx_25_um)
        def_v = void_25 & (~op_v)
        full_v = int(np.sum(def_v.reshape(nx1, 4, ny1, 4).all(axis=(1, 3))))
        tot_v = max(int(np.sum(void_25)), 1)
        def_v_px = int(np.sum(def_v))
        c64_v, maxc_v = _cluster_stats(def_v)

        pad = 24
        mv_p = np.pad(void_25, pad, mode="edge")
        edt_v = distance_transform_edt(mv_p)[pad:-pad, pad:-pad] * self.dx_25_um
        bot_v = edt_v > self.bot_bias_um
        lbl_v, n_v = label(void_25)
        if n_v > 0:
            # Fast check: a component survives iff at least one of its pixels has bot_v==True.
            surv_labels = np.unique(lbl_v[bot_v])
            n_surv = int(np.count_nonzero(surv_labels > 0))
            closed_v = int(n_v - n_surv)
        else:
            closed_v = 0

        return {
            "solid_fraction": float(np.mean(mask_25)),
            "line_retention_pct": float(100.0 * (1.0 - def_s_px / tot_s)),
            "line_defect_25nm_px": def_s_px,
            "line_full_100nm_px_lost": full_s,
            "line_clusters_ge_64subpx": c64_s,
            "line_max_cluster_subpx": maxc_s,
            "gap_retention_pct": float(100.0 * (1.0 - def_v_px / tot_v)),
            "gap_defect_25nm_px": def_v_px,
            "gap_full_100nm_px_lost": full_v,
            "gap_clusters_ge_64subpx": c64_v,
            "gap_max_cluster_subpx": maxc_v,
            "bot_void_survival_pct": float(100.0 * np.sum(bot_v) / tot_v),
            "closed_void_components_at_bottom": closed_v,
            "void_components": int(n_v),
        }

    def check(self, delta_um: np.ndarray, max_displacement_nm: float) -> tuple[bool, dict]:
        max_disp_nm = float(np.max(np.abs(delta_um))) * 1000.0
        disp_ok = max_disp_nm <= float(max_displacement_nm) + 1e-6

        sdf_50 = self.mapping.sdf_50nm(delta_um)
        mask_25 = _upsample_center_bilinear(sdf_50, 2) > 0.0
        ports_ok = self._check_ports(mask_25)
        topo_ok = (
            _fast_component_correspondence(self.mask0_25, mask_25)
            and _fast_component_correspondence(~self.mask0_25, ~mask_25)
        )
        m = self.audit_mask_25nm(mask_25)
        b0 = self.budget_metrics
        if self.strict_zero_drc:
            drc_ok = (
                m["line_defect_25nm_px"] == 0
                and m["gap_defect_25nm_px"] == 0
                and m["closed_void_components_at_bottom"] == 0
            )
        else:
            line_floor = max(self.retention_floor_pct, b0["line_retention_pct"] - self.retention_drop_tol_pct)
            gap_floor = max(self.retention_floor_pct, b0["gap_retention_pct"] - self.retention_drop_tol_pct)
            drc_ok = (
                m["line_retention_pct"] >= line_floor
                and m["gap_retention_pct"] >= gap_floor
                and m["line_full_100nm_px_lost"] <= b0["line_full_100nm_px_lost"]
                and m["gap_full_100nm_px_lost"] <= b0["gap_full_100nm_px_lost"]
                and m["line_clusters_ge_64subpx"] <= b0["line_clusters_ge_64subpx"]
                and m["gap_clusters_ge_64subpx"] <= b0["gap_clusters_ge_64subpx"]
                and m["closed_void_components_at_bottom"] <= b0["closed_void_components_at_bottom"]
                and m["bot_void_survival_pct"] >= b0["bot_void_survival_pct"] - 1.0
            )
        valid = bool(disp_ok and ports_ok and topo_ok and drc_ok)
        info = {
            "valid": valid,
            "disp_ok": bool(disp_ok),
            "ports_ok": bool(ports_ok),
            "topology_ok": bool(topo_ok),
            "drc_ok": bool(drc_ok),
            "max_displacement_nm": max_disp_nm,
            "min_line_nm": self.min_line_nm,
            "min_gap_nm": self.min_gap_nm,
            "bottom_min_gap_nm": self.bottom_min_gap_nm,
            "metrics": m,
            "budget": b0,
        }
        return valid, info


def project_drc_velocity_50nm(
    mapping: TopLevelSetWDM4,
    delta_um: np.ndarray,
    velocity: np.ndarray,
    min_line_nm: float,
    min_gap_nm: float,
    margin_nm: float = 35.0,
) -> np.ndarray:
    """Block erosion of thin ridges and pinching of narrow gaps via 50 nm Euclidean opening."""
    sdf_50 = mapping.sdf_50nm(delta_um)
    solid_50 = sdf_50 > 0.0
    dx_50_um = 0.050
    r_line_um = 0.5 * float(min_line_nm) * 1e-3 + float(margin_nm) * 1e-3
    r_gap_um = 0.5 * float(min_gap_nm) * 1e-3 + float(margin_nm) * 1e-3

    near_thin_solid = solid_50 & ~_open_euclid_padded(solid_50, r_line_um, dx_50_um)
    near_narrow_void = (~solid_50) & ~_open_euclid_padded(~solid_50, r_gap_um, dx_50_um)
    near_thin_solid = binary_dilation(near_thin_solid, iterations=2)
    near_narrow_void = binary_dilation(near_narrow_void, iterations=2)

    nx1, ny1 = mapping.cfg.grid_nx, mapping.cfg.grid_ny
    block_erode = np.zeros((mapping.nx, mapping.ny), dtype=bool)
    block_dilate = np.zeros((mapping.nx, mapping.ny), dtype=bool)
    block_erode[mapping.core] = near_thin_solid.reshape(nx1, 2, ny1, 2).any(axis=(1, 3))
    block_dilate[mapping.core] = near_narrow_void.reshape(nx1, 2, ny1, 2).any(axis=(1, 3))

    proj = np.array(velocity, dtype=np.float64, copy=True) * mapping.free
    proj[(proj < 0.0) & block_erode] = 0.0
    proj[(proj > 0.0) & block_dilate] = 0.0
    return proj


def boundary_velocity_wdm4(
    mapping: TopLevelSetWDM4,
    delta_um: np.ndarray,
    grad: np.ndarray,
    min_line_nm: float,
    min_gap_nm: float,
    margin_nm: float = 20.0,
    smooth_sigma_px: float = 1.5,
) -> np.ndarray:
    """Smooth normal-extended boundary velocity projected to respect 220/300 nm DRC."""
    phi = mapping.phi0_um + delta_um
    q = 0.5 + (phi[:, :, None] + mapping.bias_um[None, None, :]) / mapping.ramp_um
    active = np.any((q >= 0.0) & (q <= 1.0), axis=2) & mapping.free
    if not active.any():
        raise ValueError("No active boundary pixels inside design band")
    idx = distance_transform_edt(~active, return_distances=False, return_indices=True)
    extended = grad[tuple(idx)]
    smoothed = gaussian_filter(extended, float(smooth_sigma_px)) * mapping.free

    proj = project_drc_velocity_50nm(
        mapping, delta_um, smoothed, min_line_nm, min_gap_nm, margin_nm=margin_nm
    )
    if float(np.sum(proj * grad)) <= 0.0:
        proj = project_drc_velocity_50nm(
            mapping, delta_um, grad * mapping.free, min_line_nm, min_gap_nm, margin_nm=margin_nm
        )
    scale = float(np.max(np.abs(proj)))
    if not np.isfinite(scale) or scale < 1e-15:
        raise ValueError("Projected boundary velocity vanished")
    return proj / scale


def _save_checkpoint(
    path: Path,
    delta_um: np.ndarray,
    mapping: TopLevelSetWDM4,
    min_line_nm: float,
    min_gap_nm: float,
    result: dict | None = None,
) -> None:
    sdf_50 = mapping.sdf_50nm(delta_um)
    mask_25 = _upsample_center_bilinear(sdf_50, 2) > 0.0
    mask_100 = mask_25.reshape(mapping.cfg.grid_nx, 4, mapping.cfg.grid_ny, 4).mean(axis=(1, 3)) >= 0.5
    payload = dict(
        sdf_50nm_um=sdf_50.astype(np.float32),
        mask_25nm=mask_25,
        mask_100nm=mask_100.astype(np.uint8),
        phi_um=(mapping.phi0_um + delta_um),
        delta_um=delta_um,
        material_weights=mapping.weights(delta_um),
        design_size_xy_um=np.asarray([mapping.size_x, mapping.size_y], dtype=np.float64),
        drc_targets_nm=np.asarray([min_line_nm, min_gap_nm], dtype=np.float64),
        etch_depth_um=np.asarray(mapping.cfg.etch_depth_um, dtype=np.float64),
        sidewall_from_horiz_deg=np.asarray(90.0 - float(mapping.cfg.sidewall_angle_deg), dtype=np.float64),
    )
    if result is not None and "fom" in result:
        payload["fom"] = np.asarray(float(result["fom"]), dtype=np.float64)
    _atomic_npz(path, **payload)
    if result is not None:
        _atomic_json(path.with_suffix(".json"), result)


def _run_broadband_sweep(
    delta_um: np.ndarray,
    mapping: TopLevelSetWDM4,
    args: argparse.Namespace,
    out_dir: Path,
) -> dict:
    from scripts.wdm.optimize_wdm4_48x48_3d_gpu import _build_3d_problem, _extract_gpu_telemetry

    wls_asc_nm = np.linspace(1515.0, 1605.0, 37)
    wls_desc_um = (wls_asc_nm[::-1] * 1e-3).tolist()
    freqs = [1.0 / w for w in wls_desc_um]
    dummy_ch_fi = [[0], [0], [0], [0]]

    print(f"[sweep] building 37-wavelength (1515-1605 nm) res={args.resolution} 3D FDTD...", flush=True)
    t0 = time.perf_counter()
    sim, opt, _, src_band = _build_3d_problem(
        cfg=mapping.cfg,
        resolution=args.resolution,
        max_run_time=max(args.max_run_time, 340.0),
        decay_by=args.decay_by,
        source_width=args.source_width,
        subpixel_tol=args.subpixel_tol,
        subpixel_maxeval=args.subpixel_maxeval,
        freqs=freqs,
        ch_freq_indices=dummy_ch_fi,
        cross_weight=args.cross_weight,
    )
    w_flat = mapping.weights(delta_um).ravel()
    opt.update_design([w_flat])
    opt.forward_run()
    coeffs = opt.get_objective_arguments()
    st, fb_calls = _extract_gpu_telemetry(sim)
    dt_s = float(time.perf_counter() - t0)

    a_in = np.asarray(coeffs[0]).reshape(-1)[::-1]
    pin = np.abs(a_in) ** 2 + 1e-30
    t_ports = np.stack([np.abs(np.asarray(coeffs[1 + p]).reshape(-1)[::-1]) ** 2 / pin for p in range(4)], axis=0)

    channels = []
    for ch, target_nm in enumerate(CHANNEL_WLS_NM):
        idx_c = int(np.argmin(np.abs(wls_asc_nm - target_nm)))
        t_all = [float(t_ports[p, idx_c]) for p in range(4)]
        t_des = t_all[ch]
        xt_max = max(t_all[p] for p in range(4) if p != ch)
        er_db = float(10.0 * math.log10(max(t_des, 1e-12) / max(xt_max, 1e-12)))

        idx_p = int(np.argmax(t_ports[ch, :]))
        t_p_all = [float(t_ports[p, idx_p]) for p in range(4)]
        t_p_des = t_p_all[ch]
        xt_p_max = max(t_p_all[p] for p in range(4) if p != ch)
        er_p_db = float(10.0 * math.log10(max(t_p_des, 1e-12) / max(xt_p_max, 1e-12)))
        channels.append({
            "channel": ch + 1,
            "target_wl_nm": float(target_nm),
            "sampled_wl_nm": float(wls_asc_nm[idx_c]),
            "desired_trans": t_des,
            "il_db": float(-10.0 * math.log10(max(t_des, 1e-12))),
            "worst_xt_trans": float(xt_max),
            "er_db": er_db,
            "all_port_te0": t_all,
            "peak_wl_nm": float(wls_asc_nm[idx_p]),
            "peak_shift_nm": float(wls_asc_nm[idx_p] - target_nm),
            "peak_desired_trans": t_p_des,
            "peak_er_db": er_p_db,
        })

    summary = {
        "dispersion_model": "midband_1560nm_single_pulse",
        "platform": mapping.cfg.name,
        "resolution": int(args.resolution),
        "src_band": int(src_band),
        "n_wavelengths": 37,
        "wavelengths_nm": wls_asc_nm.tolist(),
        "mean_desired_trans": float(np.mean([c["desired_trans"] for c in channels])),
        "min_desired_trans": float(np.min([c["desired_trans"] for c in channels])),
        "min_er_db": float(np.min([c["er_db"] for c in channels])),
        "max_xt_trans": float(np.max([c["worst_xt_trans"] for c in channels])),
        "channels": channels,
        "backend_stats": st,
        "fallback_steps": int(fb_calls),
        "elapsed_s": dt_s,
    }
    _atomic_json(out_dir / "broadband_eval.json", summary)
    _atomic_npz(
        out_dir / "broadband_spectrum_data.npz",
        wavelengths_nm=wls_asc_nm,
        t_ports=t_ports,
    )

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10.5, 7.4), dpi=170, sharex=True)
    for k in range(4):
        lbl = f"Ch{k+1} ({CHANNEL_WLS_NM[k]:.0f} nm)"
        ax0.plot(wls_asc_nm, t_ports[k] * 100.0, color=PORT_COLORS[k], lw=1.9, label=lbl)
        ax0.axvline(CHANNEL_WLS_NM[k], color=PORT_COLORS[k], ls="--", lw=0.8, alpha=0.55)
        ax1.plot(wls_asc_nm, 10.0 * np.log10(np.maximum(t_ports[k], 1e-5)), color=PORT_COLORS[k], lw=1.9, label=lbl)
        ax1.axvline(CHANNEL_WLS_NM[k], color=PORT_COLORS[k], ls="--", lw=0.8, alpha=0.55)
    ch_str = " | ".join(
        f"{c['target_wl_nm']:.0f}nm: T={c['desired_trans']*100:.1f}%, ER={c['er_db']:.1f}dB"
        for c in channels
    )
    ax0.set_ylabel("TE0 Transmission (%)")
    ax0.set_ylim(-2.0, max(60.0, float(np.max(t_ports) * 108.0)))
    ax0.grid(True, alpha=0.25)
    ax0.legend(loc="upper right", fontsize=8.2, ncol=2)
    ax0.set_title(
        f"Meep 3D CUDA (res={args.resolution}, 1560nm mid-band) — 64x36 um 4-ch TFLN WDM (70° 220/300 nm)\n{ch_str}",
        fontsize=9.5,
    )
    ax1.set_xlabel("Wavelength (nm)")
    ax1.set_ylabel("TE0 Transmission (dB)")
    ax1.set_ylim(-35.0, 0.5)
    ax1.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "wdm4_spectrum_meep.png")
    plt.close(fig)

    sim.reset_meep()
    del sim, opt
    gc.collect()
    print(
        f"[sweep] done meanT={summary['mean_desired_trans']*100:.1f}% "
        f"minT={summary['min_desired_trans']*100:.1f}% "
        f"minER={summary['min_er_db']:.2f}dB dt={dt_s:.1f}s fb={fb_calls}",
        flush=True,
    )
    return summary


def run_self_test(args: argparse.Namespace) -> None:
    cfg = get_pbs_platform_config(args.platform)
    with np.load(args.npz) as data:
        sdf_50 = np.asarray(data["sdf_50nm_um"], dtype=np.float64)
    mapping = TopLevelSetWDM4(sdf_50, cfg)
    delta0 = np.zeros_like(mapping.phi0_um)

    # 1. Sidewall z-order and exact pullback vs finite difference.
    w0 = mapping.weights(delta0)
    assert w0.shape == (mapping.nx, mapping.ny, mapping.nz)
    assert w0[:, :, 0].sum() > w0[:, :, -1].sum(), "Bottom slice must be wider than top slice"
    assert abs(mapping.bias_um[-1]) <= 1e-12
    rng = np.random.default_rng(2026)
    direction = gaussian_filter(rng.normal(size=mapping.phi0_um.shape), 1.0) * mapping.free
    g3d = rng.normal(size=w0.shape)
    h = 1e-6
    # Use a small non-knot offset because float32 SDF values sit ~1e-8 from piecewise-linear knots.
    delta_off = np.full_like(delta0, 1.234567e-4)
    fd = np.sum(
        g3d * (mapping.weights(delta_off + h * direction) - mapping.weights(delta_off - h * direction))
    ) / (2.0 * h)
    ad = np.sum(mapping.pullback(delta_off, g3d) * direction)
    np.testing.assert_allclose(ad, fd, rtol=1e-6, atol=1e-6)

    # 2. Frozen ports / perimeter check.
    fixed_core = b.get_fixed_port_mask(cfg)
    assert not np.any(mapping.free[mapping.core] & fixed_core)
    assert not np.any(mapping.free[mapping.core][:2, :])
    assert not np.any(mapping.free[mapping.core][-2:, :])
    assert not np.any(mapping.free[mapping.core][:, :2])
    assert not np.any(mapping.free[mapping.core][:, -2:])
    assert np.array_equal(mapping.sdf_50nm(delta0), mapping.sdf_50nm_init)

    # 3. Real 64x36 baseline guard check.
    t0 = time.perf_counter()
    guard = WDM4GeometryGuard(
        mapping,
        min_line_nm=args.min_line_nm,
        min_gap_nm=args.min_gap_nm,
        retention_floor_pct=args.drc_retention_floor_pct,
        retention_drop_tol_pct=args.drc_retention_drop_tol_pct,
    )
    ok0, info0 = guard.check(delta0, args.max_displacement_nm)
    dt_guard = time.perf_counter() - t0
    assert ok0, f"Baseline failed guard: {info0}"

    # 4. Synthetic thin ridge / narrow gap / split topology / DRC velocity projection.
    syn_sdf = np.full((mapping.cfg.grid_nx * 2, mapping.cfg.grid_ny * 2), -0.5, dtype=np.float64)
    # Build ports + a wide block, a thin 150 nm ridge, and a narrow 200 nm gap at 50 nm/px.
    syn_sdf[0:20, 350:370] = 0.5  # fake left port
    syn_sdf[40:120, 200:203] = 0.5   # 150 nm thin ridge (<220 nm)
    syn_sdf[40:120, 260:300] = 0.5   # 2.0 um wide solid block
    syn_sdf[40:120, 304:344] = 0.5   # 2.0 um wide solid block separated by 200 nm gap (cols 300:304)
    syn_map = TopLevelSetWDM4(syn_sdf, cfg)
    syn_v = np.zeros_like(syn_map.phi0_um)
    syn_v[syn_map.core] = -1.0
    # Force positive push on the narrow gap region.
    syn_v[syn_map.core][20:60, 148:154] = 1.0
    proj_v = project_drc_velocity_50nm(syn_map, np.zeros_like(syn_map.phi0_um), syn_v, 220.0, 300.0, margin_nm=20.0)
    assert not np.any(proj_v[syn_map.core][20:60, 100:102] < 0.0), "Thin ridge erosion should be blocked"
    assert not np.any(proj_v[syn_map.core][20:60, 150:152] > 0.0), "Narrow gap pinching should be blocked"

    # Synthetic guard checks: thin ridge, narrow gap, split topology.
    assert not _fast_component_correspondence(
        syn_sdf > 0.0,
        np.where((np.arange(syn_sdf.shape[0])[:, None] == 80), False, syn_sdf > 0.0),
    )
    print(
        f"PASS: WDM4 level-set self-test | grid=({mapping.nx},{mapping.ny},{mapping.nz}) m={mapping.m} "
        f"active={int(mapping.free.sum())} guard_dt={dt_guard:.2f}s "
        f"Lret={guard.budget_metrics['line_retention_pct']:.3f}% "
        f"Gret={guard.budget_metrics['gap_retention_pct']:.3f}% "
        f"L64={guard.budget_metrics['line_clusters_ge_64subpx']} "
        f"G64={guard.budget_metrics['gap_clusters_ge_64subpx']} "
        f"bot_closed={guard.budget_metrics['closed_void_components_at_bottom']} "
        f"bot_min_gap_nm={guard.bottom_min_gap_nm:.2f}"
    )


def _load_initial_delta(args: argparse.Namespace, mapping: TopLevelSetWDM4) -> np.ndarray:
    if args.init_delta_npz is None:
        return np.zeros_like(mapping.phi0_um)
    with np.load(args.init_delta_npz) as z:
        if "delta_um" in z.files:
            delta = np.asarray(z["delta_um"], dtype=np.float64)
            if delta.shape != mapping.phi0_um.shape:
                raise ValueError(f"Expected delta_um shape {mapping.phi0_um.shape}, got {delta.shape}")
            if not np.isfinite(delta).all():
                raise ValueError("Non-finite values in init_delta_npz['delta_um']")
            return delta.copy()
        raise KeyError(f"init_delta_npz {args.init_delta_npz} missing 'delta_um' (keys={z.files})")


def _load_resume_state(out_dir: Path, mapping: TopLevelSetWDM4, max_step_nm: float):
    hist_path = out_dir / "history.json"
    if not hist_path.is_file():
        return None
    history = json.loads(hist_path.read_text(encoding="utf-8"))
    accepted = [r for r in history if r.get("accepted") is True]
    if not accepted:
        return None
    last = accepted[-1]
    it = int(last["iteration"])
    stem = out_dir / f"accepted_{it:02d}"
    with np.load(stem.with_suffix(".npz")) as z:
        delta = np.asarray(z["delta_um"], dtype=np.float64).copy()
    result = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    step_nm = min(float(max_step_nm), float(last["step_nm"]) * 1.25)
    history = history[:history.index(last) + 1]
    return delta, result, it, step_nm, history


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    p.add_argument("--init-delta-npz", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--platform", default=DEFAULT_PLATFORM)
    p.add_argument("--physical-gpu", type=int, default=3)
    p.add_argument("--resolution", type=int, default=10)
    p.add_argument("--max-run-time", type=float, default=300.0)
    p.add_argument("--decay-by", type=float, default=1e-6)
    p.add_argument("--band-half-nm", type=float, default=0.0)
    p.add_argument("--source-width", type=float, default=0.20)
    p.add_argument("--subpixel-tol", type=float, default=0.01)
    p.add_argument("--subpixel-maxeval", type=int, default=1000)
    p.add_argument("--cross-weight", type=float, default=5.0)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--max-trials", type=int, default=6)
    p.add_argument("--initial-step-nm", type=float, default=25.0)
    p.add_argument("--max-step-nm", type=float, default=40.0)
    p.add_argument("--max-displacement-nm", type=float, default=150.0)
    p.add_argument("--min-line-nm", type=float, default=220.0)
    p.add_argument("--min-gap-nm", type=float, default=300.0)
    p.add_argument("--drc-margin-nm", type=float, default=35.0)
    p.add_argument("--drc-retention-floor-pct", type=float, default=99.50)
    p.add_argument("--drc-retention-drop-tol-pct", type=float, default=0.15)
    p.add_argument("--smooth-sigma-px", type=float, default=1.5)
    p.add_argument("--strict-zero-drc", action="store_true")
    p.add_argument("--grad-check-h-nm", type=float, default=5.0)
    p.add_argument("--grad-check-max-rel-err", type=float, default=0.25)
    p.add_argument("--skip-grad-check", action="store_true")
    p.add_argument("--min-gain", type=float, default=1e-5)
    p.add_argument("--min-desired-drop-tol", type=float, default=0.015)
    p.add_argument("--final-sweep", action="store_true")
    p.add_argument("--eval-sweep-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--self-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test(args)
        return

    os.environ["MEEP_BACKEND"] = "cuda"
    os.environ.setdefault("MEEP_ALLOW_CPU_FALLBACK", "0")
    import meep as mp
    from scripts.wdm.optimize_wdm4_48x48_3d_gpu import (
        _build_3d_problem,
        _build_frequency_grid,
        _extract_gpu_telemetry,
        _query_pid_vram_mib,
        _summarize_from_coeffs,
    )

    mp.verbosity(0)
    cfg = get_pbs_platform_config(args.platform)
    src_sha = _sha256_file(args.npz)
    with np.load(args.npz) as data:
        if "sdf_50nm_um" not in data.files:
            raise KeyError(f"Missing 'sdf_50nm_um' in {args.npz} (keys={data.files})")
        sdf_50 = np.asarray(data["sdf_50nm_um"], dtype=np.float64)

    mapping = TopLevelSetWDM4(sdf_50, cfg)
    init_delta = _load_initial_delta(args, mapping)
    guard = WDM4GeometryGuard(
        mapping,
        baseline_delta_um=init_delta,
        min_line_nm=args.min_line_nm,
        min_gap_nm=args.min_gap_nm,
        strict_zero_drc=args.strict_zero_drc,
        retention_floor_pct=args.drc_retention_floor_pct,
        retention_drop_tol_pct=args.drc_retention_drop_tol_pct,
    )

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_sweep_only:
        _atomic_json(out_dir / "status.json", {"status": "running", "phase": "eval_sweep_only"})
        _run_broadband_sweep(init_delta, mapping, args, out_dir)
        _atomic_json(out_dir / "status.json", {"status": "completed", "phase": "eval_sweep_only"})
        return

    freqs, wls_um, ch_fi, ch_cfi = _build_frequency_grid(args.band_half_nm)
    _atomic_json(
        out_dir / "config.json",
        {
            "platform": args.platform,
            "npz": str(args.npz.resolve()),
            "npz_sha256": src_sha,
            "init_delta_npz": None if args.init_delta_npz is None else str(args.init_delta_npz.resolve()),
            "physical_gpu": int(args.physical_gpu),
            "resolution": int(args.resolution),
            "max_run_time": float(args.max_run_time),
            "decay_by": float(args.decay_by),
            "band_half_nm": float(args.band_half_nm),
            "n_freqs": len(freqs),
            "wavelengths_nm": [round(w * 1000.0, 2) for w in wls_um],
            "cross_weight": float(args.cross_weight),
            "steps": int(args.steps),
            "initial_step_nm": float(args.initial_step_nm),
            "max_step_nm": float(args.max_step_nm),
            "max_displacement_nm": float(args.max_displacement_nm),
            "min_line_nm": float(args.min_line_nm),
            "min_gap_nm": float(args.min_gap_nm),
            "drc_margin_nm": float(args.drc_margin_nm),
            "drc_retention_floor_pct": float(args.drc_retention_floor_pct),
            "drc_retention_drop_tol_pct": float(args.drc_retention_drop_tol_pct),
            "smooth_sigma_px": float(args.smooth_sigma_px),
            "strict_zero_drc": bool(args.strict_zero_drc),
            "bottom_min_gap_nm": guard.bottom_min_gap_nm,
            "baseline_budget": guard.budget_metrics,
        },
    )

    sim = None
    opt = None
    try:
        t_b0 = time.perf_counter()
        sim, opt, _, src_band = _build_3d_problem(
            cfg=cfg,
            resolution=args.resolution,
            max_run_time=args.max_run_time,
            decay_by=args.decay_by,
            source_width=args.source_width,
            subpixel_tol=args.subpixel_tol,
            subpixel_maxeval=args.subpixel_maxeval,
            freqs=freqs,
            ch_freq_indices=ch_fi,
            cross_weight=args.cross_weight,
        )
        print(
            f"[init-wdm4-ls] platform={args.platform} gpu={args.physical_gpu} res={args.resolution} "
            f"grid=({mapping.nx},{mapping.ny},{mapping.nz}) n_freqs={len(freqs)} "
            f"src_band={src_band} build={time.perf_counter()-t_b0:.1f}s "
            f"budget_line={guard.budget_metrics['line_defect_25nm_px']} "
            f"budget_gap={guard.budget_metrics['gap_defect_25nm_px']} "
            f"bot_closed={guard.budget_metrics['closed_void_components_at_bottom']}",
            flush=True,
        )

        def _eval(delta_um: np.ndarray, need_gradient: bool, label_str: str):
            t0 = time.perf_counter()
            w_flat = mapping.weights(delta_um).ravel()
            if need_gradient:
                opt.update_design([w_flat])
                opt.forward_run()
                fom = float(np.real(np.asarray(opt.f0).reshape(-1)[0]))
                t_fwd = time.perf_counter()
                _, grad_raw = opt(need_value=False, need_gradient=True)
                t_adj = time.perf_counter()
                grad_delta = mapping.pullback(delta_um, grad_raw)
                fwd_s = float(t_fwd - t0)
                adj_s = float(t_adj - t_fwd)
            else:
                val, _ = opt([w_flat], need_gradient=False)
                fom = float(np.real(np.asarray(val).reshape(-1)[0]))
                grad_delta = None
                fwd_s = float(time.perf_counter() - t0)
                adj_s = 0.0
            coeffs = opt.get_objective_arguments()
            summary = _summarize_from_coeffs(coeffs, ch_fi, ch_cfi, args.cross_weight)
            st, fb = _extract_gpu_telemetry(sim)
            vram = _query_pid_vram_mib(os.getpid())
            res = {
                "label": label_str,
                "fom": fom,
                **summary,
                "fwd_s": fwd_s,
                "adj_s": adj_s,
                "dt_s": float(time.perf_counter() - t0),
                "pid_vram_mib": int(vram),
                "backend_stats": st,
                "fallback_steps": int(fb),
            }
            if not math.isfinite(fom):
                raise RuntimeError(f"Non-finite FOM at {label_str}: {fom}")
            if fb > 0:
                raise RuntimeError(f"Unexpected CPU fallback ({fb}) at {label_str}")
            print(
                f"[wdm4-ls] {label_str} FOM={fom:.4f} "
                f"T={[round(x*100,1) for x in summary['desired']]}% "
                f"meanT={summary['mean_desired']*100:.1f}% maxXT={summary['max_xt']*100:.1f}% "
                f"ER={[round(x,2) for x in summary['er_db_per_ch']]}dB "
                f"dt={res['dt_s']:.1f}s (fwd={fwd_s:.1f},adj={adj_s:.1f}) vram={vram}MiB fb={fb}",
                flush=True,
            )
            if need_gradient and not np.isfinite(grad_delta).all():
                raise RuntimeError(f"Non-finite adjoint gradient at {label_str}")
            return res, grad_delta

        resume = _load_resume_state(out_dir, mapping, args.max_step_nm) if args.resume else None
        if resume is not None:
            delta, current, accepted_steps, step_nm, history = resume
            print(
                f"[resume] accepted_steps={accepted_steps} next_step_nm={step_nm:.2f} "
                f"cur_fom={current['fom']:.4f}",
                flush=True,
            )
            need_init_grad = True
            grad = None
        else:
            delta = init_delta.copy()
            accepted_steps = 0
            step_nm = float(args.initial_step_nm)
            history = []
            _atomic_json(out_dir / "status.json", {"status": "running", "phase": "baseline_adjoint"})
            mapping.update_band(delta)
            current, grad = _eval(delta, True, "baseline")
            _save_checkpoint(out_dir / "baseline.npz", delta, mapping, args.min_line_nm, args.min_gap_nm, current)
            _save_checkpoint(out_dir / "best.npz", delta, mapping, args.min_line_nm, args.min_gap_nm, current)
            need_init_grad = False

            gc_path = out_dir / "gradient_check.json"
            if not args.skip_grad_check and not gc_path.is_file():
                _atomic_json(out_dir / "status.json", {"status": "running", "phase": "gradient_check"})
                check_dir = boundary_velocity_wdm4(
                    mapping, delta, grad, args.min_line_nm, args.min_gap_nm,
                    margin_nm=args.drc_margin_nm, smooth_sigma_px=args.smooth_sigma_px,
                )
                h_um = float(args.grad_check_h_nm) * 1e-3
                plus_res, _ = _eval(delta + h_um * check_dir, False, "grad_check_plus")
                minus_res, _ = _eval(delta - h_um * check_dir, False, "grad_check_minus")
                fd = (plus_res["fom"] - minus_res["fom"]) / (2.0 * h_um)
                ad = float(np.sum(grad * check_dir))
                rel_err = abs(ad - fd) / max(abs(ad), abs(fd), 1e-12)
                passed = bool(
                    math.isfinite(ad)
                    and math.isfinite(fd)
                    and (ad * fd > 0.0)
                    and (rel_err < args.grad_check_max_rel_err)
                )
                gc_rep = {
                    "adjoint": ad,
                    "central_difference": fd,
                    "relative_error": rel_err,
                    "passed": passed,
                    "step_nm": float(args.grad_check_h_nm),
                    "plus_fom": plus_res["fom"],
                    "minus_fom": minus_res["fom"],
                }
                _atomic_json(gc_path, gc_rep)
                print("[grad-check]", json.dumps(gc_rep), flush=True)
                if not passed:
                    _atomic_json(
                        out_dir / "status.json",
                        {"status": "stopped_gradient_check_failed", "gradient_check": gc_rep},
                    )
                    sys.exit(2)

        first_it = accepted_steps + 1
        for it in range(first_it, args.steps + 1):
            mapping.update_band(delta)
            if it > 1 or need_init_grad:
                _atomic_json(out_dir / "status.json", {"status": "running", "phase": f"adjoint_{it:02d}"})
                current, grad = _eval(delta, True, f"adjoint_{it:02d}")
                need_init_grad = False
            direction = boundary_velocity_wdm4(
                mapping, delta, grad, args.min_line_nm, args.min_gap_nm,
                margin_nm=args.drc_margin_nm, smooth_sigma_px=args.smooth_sigma_px,
            )
            accepted = False
            for trial in range(args.max_trials):
                trial_nm = step_nm * (0.5 ** trial)
                if trial_nm < 1.0:
                    break
                limit_um = float(args.max_displacement_nm) * 1e-3
                cand = np.clip(delta + (trial_nm * 1e-3) * direction, -limit_um, limit_um)
                cand[~mapping.allowed] = init_delta[~mapping.allowed]
                # Keep delta within limit relative to original initial design.
                cand = np.clip(cand, -limit_um, limit_um)
                valid, ginfo = guard.check(cand, args.max_displacement_nm)
                row = {
                    "iteration": it,
                    "trial": trial,
                    "step_nm": float(trial_nm),
                    "geometry": ginfo,
                    "accepted": False,
                }
                if valid:
                    _atomic_json(
                        out_dir / "status.json",
                        {"status": "running", "phase": f"iter_{it:02d}_trial_{trial}"},
                    )
                    cand_res, _ = _eval(cand, False, f"iter_{it:02d}_trial_{trial}")
                    gain = cand_res["fom"] - current["fom"]
                    min_ok = cand_res["min_desired"] >= current["min_desired"] - args.min_desired_drop_tol
                    row.update(
                        fom=cand_res["fom"],
                        gain=gain,
                        desired=cand_res["desired"],
                        min_desired=cand_res["min_desired"],
                        mean_desired=cand_res["mean_desired"],
                        max_xt=cand_res["max_xt"],
                        er_db_per_ch=cand_res["er_db_per_ch"],
                        min_ok=bool(min_ok),
                    )
                    if gain > args.min_gain and min_ok:
                        delta = cand
                        current = cand_res
                        cand_res["geometry"] = ginfo
                        cand_res["step_nm"] = float(trial_nm)
                        _save_checkpoint(
                            out_dir / f"accepted_{it:02d}.npz",
                            delta, mapping, args.min_line_nm, args.min_gap_nm, cand_res,
                        )
                        _save_checkpoint(
                            out_dir / "best.npz",
                            delta, mapping, args.min_line_nm, args.min_gap_nm, cand_res,
                        )
                        accepted_steps += 1
                        accepted = row["accepted"] = True
                        step_nm = min(float(args.max_step_nm), float(trial_nm) * 1.25)
                else:
                    print(
                        f"[wdm4-ls] skip iter={it:02d} trial={trial} step={trial_nm:.2f}nm "
                        f"disp_ok={ginfo['disp_ok']} ports_ok={ginfo['ports_ok']} "
                        f"topo_ok={ginfo['topology_ok']} drc_ok={ginfo['drc_ok']} "
                        f"Lret={ginfo['metrics']['line_retention_pct']:.3f}% "
                        f"Gret={ginfo['metrics']['gap_retention_pct']:.3f}% "
                        f"L100={ginfo['metrics']['line_full_100nm_px_lost']}/{ginfo['budget']['line_full_100nm_px_lost']} "
                        f"G100={ginfo['metrics']['gap_full_100nm_px_lost']}/{ginfo['budget']['gap_full_100nm_px_lost']} "
                        f"L64={ginfo['metrics']['line_clusters_ge_64subpx']}/{ginfo['budget']['line_clusters_ge_64subpx']} "
                        f"G64={ginfo['metrics']['gap_clusters_ge_64subpx']}/{ginfo['budget']['gap_clusters_ge_64subpx']} "
                        f"botC={ginfo['metrics']['closed_void_components_at_bottom']}/{ginfo['budget']['closed_void_components_at_bottom']}",
                        flush=True,
                    )
                history.append(row)
                _atomic_json(out_dir / "history.json", history)
                if accepted:
                    break
            if not accepted:
                _atomic_json(
                    out_dir / "status.json",
                    {
                        "status": "stopped_no_safe_improvement",
                        "iteration": it,
                        "accepted_steps": accepted_steps,
                        "best_fom": current["fom"],
                    },
                )
                break
        else:
            _atomic_json(
                out_dir / "status.json",
                {
                    "status": "completed",
                    "accepted_steps": accepted_steps,
                    "best_fom": current["fom"],
                },
            )

        if sim is not None:
            sim.reset_meep()
            del sim, opt
            sim = None
            opt = None
            gc.collect()

        if args.final_sweep:
            _run_broadband_sweep(delta, mapping, args, out_dir)

    except Exception:
        _atomic_json(
            out_dir / "status.json",
            {"status": "failed", "traceback": traceback.format_exc()},
        )
        raise
    finally:
        if sim is not None:
            try:
                sim.reset_meep()
            except Exception:
                pass


if __name__ == "__main__":
    main()
