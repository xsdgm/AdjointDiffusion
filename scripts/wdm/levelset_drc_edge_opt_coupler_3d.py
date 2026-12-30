#!/usr/bin/env python3
"""Stages 3 & 4 for Hybrid AMZI couplers:
  --mode trim-sdf : Strict continuous Shapely top-face 220/300 nm DRC repair &
                    exact SDF export (runs in robotics-agent-asic with shapely).
  --mode edge-opt : DRC-preserving 3D continuous level-set edge optimization
                    with velocity projection & 25 nm Euclidean GeometryGuard
                    (runs in adjdiff with CUDA Meep; zero shapely dependency).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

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


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _upsample_center_bilinear(arr: np.ndarray, factor: int) -> np.ndarray:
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
    lo, no = label(old)
    ln, nn = label(new)
    if no != nn:
        return False
    if no == 0:
        return True
    lo_f, ln_f = lo.ravel(), ln.ravel()
    keep = (lo_f > 0) & (ln_f > 0)
    if not np.any(keep):
        return False
    keys = (lo_f[keep].astype(np.int64) << 32) | ln_f[keep].astype(np.int64)
    uniq = np.unique(keys)
    if uniq.size != no:
        return False
    return (np.unique(uniq >> 32).size == no) and (np.unique(uniq & 0xFFFFFFFF).size == nn)


def _coupler_dims(kind: str) -> tuple[float, float, list[float], list[float], int, int]:
    if kind == "1x2":
        return 12.0, 5.0, [0.0], [1.20, -1.20], 240, 100
    return 22.0, 6.0, [1.20, -1.20], [1.20, -1.20], 440, 120


def run_trim_sdf(args: argparse.Namespace) -> None:
    # Lazy import shapely so --mode edge-opt needs zero shapely.
    from shapely.affinity import scale
    from shapely.geometry import LineString, Point, box
    from shapely.ops import unary_union
    import scripts.wdm.export_hybrid_amzi_drc_gds as ehd

    kind = args.kind
    sx, sy, in_ys, out_ys, nx50, ny50 = _coupler_dims(kind)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    wg_hw = ehd.WG_HW

    with np.load(args.in_npz.resolve()) as z:
        arr = np.squeeze(np.asarray(z["arr_0"], dtype=np.float64))
    raw_50 = arr > (127.5 if float(np.max(arr)) > 1.5 else 0.5)
    if raw_50.shape != (nx50, ny50):
        raise ValueError(f"Expected shape {(nx50, ny50)} for {kind}, got {raw_50.shape}")
    raw_50 = (0.5 * (raw_50.astype(np.float64) + raw_50[:, ::-1].astype(np.float64))) >= 0.5

    # Keep only the single solid connected component containing all ports.
    ys50 = -0.5 * sy + (np.arange(ny50) + 0.5) * (sy / ny50)
    lbl, n_comp = label(raw_50)
    port_lbls = []
    for py in in_ys:
        port_lbls.append(int(lbl[0, int(np.argmin(np.abs(ys50 - py)))]))
    for py in out_ys:
        port_lbls.append(int(lbl[nx50 - 1, int(np.argmin(np.abs(ys50 - py)))]))
    if port_lbls[0] <= 0 or not all(v == port_lbls[0] for v in port_lbls):
        raise RuntimeError(f"{kind}: input/output ports not connected in single component: {port_lbls}")
    cleaned_50 = (lbl == port_lbls[0])
    dropped_islands = int(n_comp - 1)
    # Enforce exact y-symmetry and fixed port stubs (0.60 um)
    xs50 = -0.5 * sx + (np.arange(nx50) + 0.5) * (sx / nx50)
    cleaned_50 = (0.5 * (cleaned_50.astype(np.float64) + cleaned_50[:, ::-1].astype(np.float64))) >= 0.5
    left = xs50 < (-0.5 * sx + 0.60 + 1e-12)
    right = xs50 > (0.5 * sx - 0.60 - 1e-12)
    for py in in_ys:
        cleaned_50[np.ix_(left, np.abs(ys50 - py) <= wg_hw + 1e-12)] = True
    for py in out_ys:
        cleaned_50[np.ix_(right, np.abs(ys50 - py) <= wg_hw + 1e-12)] = True

    ext = 3.0
    g0, core, ports_ext, ports_far = ehd._extract_smooth_coupler_geom(cleaned_50, sx, sy, in_ys, out_ys, ext=ext)
    clip_box = box(-0.5 * sx - ext, -0.5 * sy - 1.5, 0.5 * sx + ext, 0.5 * sy + 1.5)
    eval_box = box(-0.5 * sx - 1.5, -0.5 * sy - 1.5, 0.5 * sx + 1.5, 0.5 * sy + 1.5)
    raw_drc = ehd._strict_drc_metrics(g0, clip_box, eval_box, args.min_line_nm, args.min_gap_nm, quad_segs=16)

    r_line = 0.5 * (args.min_line_nm + args.margin_nm) * 1e-3
    r_gap = 0.5 * (args.min_gap_nm + args.margin_nm) * 1e-3
    min_island = math.pi * (0.5 * args.min_line_nm * 1e-3) ** 2
    min_hole = max(math.pi * (0.5 * args.min_gap_nm * 1e-3) ** 2, float(args.min_hole_area_um2))

    g = g0
    passes = 0
    for it in range(1, 10):
        passes = it
        g_prev = g
        g = g.buffer(-r_line, quad_segs=24).buffer(r_line, quad_segs=24)
        g = g.buffer(r_gap, quad_segs=24).buffer(-r_gap, quad_segs=24)
        if args.order == "open-close-open":
            g = g.buffer(-r_line, quad_segs=24).buffer(r_line, quad_segs=24)
        g = ehd._remove_small_features(g, min_island, min_hole)
        g = g.intersection(clip_box).union(ports_far).buffer(0)
        # Drop any satellite solid components pinched off from the port-bearing main body
        parts = list(ehd._iter_polygons(g))
        if len(parts) > 1:
            probe_pts = [Point(-0.5 * sx - 1.5, py) for py in in_ys] + [Point(0.5 * sx + 1.5, py) for py in out_ys]
            keep = [p for p in parts if any(p.contains(pt) for pt in probe_pts)]
            if keep:
                g = unary_union(keep).buffer(0)
        g = unary_union([g, scale(g, yfact=-1.0, origin=(0.0, 0.0))]).buffer(0)
        if g.symmetric_difference(g_prev).area < 1e-6:
            break

    g = g.simplify(0.001, preserve_topology=True).buffer(0)
    g = unary_union([g, scale(g, yfact=-1.0, origin=(0.0, 0.0))]).buffer(0)
    drc_220_300 = ehd._strict_drc_metrics(g, clip_box, eval_box, args.min_line_nm, args.min_gap_nm, quad_segs=24)
    drc_230_310 = ehd._strict_drc_metrics(g, clip_box, eval_box, args.min_line_nm + 10.0, args.min_gap_nm + 10.0, quad_segs=24)

    if drc_220_300["solid_components"] != 1:
        raise RuntimeError(f"{kind}: repaired geometry has {drc_220_300['solid_components']} solid components")
    if drc_220_300["enclosed_holes_top"] != drc_220_300["enclosed_holes_70deg_bottom"]:
        raise RuntimeError(
            f"{kind}: hole closed at 70-deg bottom ({drc_220_300['enclosed_holes_top']} -> {drc_220_300['enclosed_holes_70deg_bottom']})"
        )
    if drc_220_300["line_err_um2"] >= args.max_drc_err_um2 or drc_220_300["gap_err_um2"] >= args.max_drc_err_um2:
        raise RuntimeError(f"{kind}: residual DRC error too large: L={drc_220_300['line_err_um2']:.5f}, G={drc_220_300['gap_err_um2']:.5f} um^2")

    # Compute exact SDF over core [-sx/2, sx/2] x [-sy/2, sy/2] using padded 4x (12.5 nm/px)
    # rasterization WITH external port waveguides attached (avoids false boundaries at x=+/-sx/2).
    pad_um = 1.0
    dx12 = 0.0125
    n_pad = int(round(pad_um / dx12))
    nx12 = nx50 * 4 + 2 * n_pad
    ny12 = ny50 * 4 + 2 * n_pad
    m12 = ehd._rasterize_geom(
        g, -0.5 * sx - pad_um, 0.5 * sx + pad_um, -0.5 * sy - pad_um, 0.5 * sy + pad_um, nx12, ny12
    )
    m12 = (0.5 * (m12.astype(np.float64) + m12[:, ::-1].astype(np.float64))) >= 0.5
    d_in = distance_transform_edt(m12) * dx12
    d_out = distance_transform_edt(~m12) * dx12
    sdf_12 = np.where(m12, d_in - 0.5 * dx12, -(d_out - 0.5 * dx12))
    sdf_12 = 0.5 * (sdf_12 + sdf_12[:, ::-1])
    sdf_12_core = sdf_12[n_pad:n_pad + nx50 * 4, n_pad:n_pad + ny50 * 4]
    sdf_25 = sdf_12_core.reshape(nx50 * 2, 2, ny50 * 2, 2).mean(axis=(1, 3))
    sdf_50 = sdf_25.reshape(nx50, 2, ny50, 2).mean(axis=(1, 3))
    sdf_25 = 0.5 * (sdf_25 + sdf_25[:, ::-1])
    sdf_50 = 0.5 * (sdf_50 + sdf_50[:, ::-1])
    rep_50 = sdf_50 > 0.0
    rep_25 = sdf_25 > 0.0

    # Verify SDF area vs Shapely polygon area inside core
    shapely_area = float(g.intersection(core).area)
    sdf_area = float(np.sum(rep_25) * 0.025 * 0.025)
    area_rel_diff = abs(sdf_area - shapely_area) / max(shapely_area, 1e-9)
    if area_rel_diff > 0.01:
        raise RuntimeError(f"{kind}: SDF area mismatch {area_rel_diff*100:.2f}% ({sdf_area:.3f} vs {shapely_area:.3f})")

    # Verify ports on 50 nm mask
    for py in in_ys:
        if not np.all(rep_50[0, np.abs(ys50 - py) <= wg_hw - 0.05]):
            raise RuntimeError(f"{kind}: input port y={py} disconnected on trimmed 50 nm mask")
    for py in out_ys:
        if not np.all(rep_50[-1, np.abs(ys50 - py) <= wg_hw - 0.05]):
            raise RuntimeError(f"{kind}: output port y={py} disconnected on trimmed 50 nm mask")

    chg_area_pct = float(g.intersection(core).symmetric_difference(g0.intersection(core)).area / core.area * 100.0)
    rep_payload = {
        "kind": kind,
        "dropped_stray_islands": dropped_islands,
        "passes": passes,
        "margin_nm": float(args.margin_nm),
        "changed_area_pct": chg_area_pct,
        "shapely_core_area_um2": shapely_area,
        "sdf_25nm_core_area_um2": sdf_area,
        "area_rel_diff_pct": area_rel_diff * 100.0,
        "raw_drc": raw_drc,
        "drc_220_300": drc_220_300,
        "drc_230_310_margin": drc_230_310,
    }
    _atomic_npz(
        out_dir / "trimmed_drc_sdf.npz",
        sdf_50nm_um=sdf_50.astype(np.float64),
        sdf_25nm_um=sdf_25.astype(np.float64),
        mask_50nm=rep_50.astype(np.uint8),
        mask_25nm=rep_25.astype(np.uint8),
        arr_0=(rep_50.astype(np.uint8) * 255)[None, :, :, None],
    )
    _atomic_json(out_dir / "trimmed_drc_report.json", rep_payload)

    # Preview plot
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=165)
    ext_xy = [-0.5 * sx, 0.5 * sx, -0.5 * sy, 0.5 * sy]
    axes[0].imshow(raw_50.T, origin="lower", extent=ext_xy, cmap="gray_r", vmin=0, vmax=1, aspect="equal")
    axes[0].set_title(f"{kind} Raw Stage 2 (3D Diff)\nL220={raw_drc['line_err_um2']:.4f} | G300={raw_drc['gap_err_um2']:.4f} um²", fontsize=9.2)
    axes[1].imshow(rep_25.T, origin="lower", extent=ext_xy, cmap="gray_r", vmin=0, vmax=1, aspect="equal")
    axes[1].set_title(
        f"Trimmed 220/300 nm ({passes}p, Δ={chg_area_pct:.2f}%)\n"
        f"L220={drc_220_300['line_err_um2']:.5f} | G300={drc_220_300['gap_err_um2']:.5f} um² | h={drc_220_300['enclosed_holes_top']}→{drc_220_300['enclosed_holes_70deg_bottom']}",
        fontsize=9.2,
    )
    r25 = np.repeat(np.repeat(raw_50, 2, axis=0), 2, axis=1)
    diff = rep_25.astype(np.int8) - r25.astype(np.int8)
    rgb = np.ones((diff.shape[1], diff.shape[0], 3), dtype=np.float32)
    rgb[(r25 & rep_25).T] = [0.18, 0.25, 0.36]
    rgb[(diff > 0).T] = [0.85, 0.16, 0.16]
    rgb[(diff < 0).T] = [0.12, 0.45, 0.90]
    axes[2].imshow(rgb, origin="lower", extent=ext_xy, aspect="equal")
    axes[2].set_title(f"Diff (red=added, blue=removed, dropped={dropped_islands})", fontsize=9.2)
    for ax in axes:
        ax.set_xlabel("x (um)")
        ax.set_ylabel("y (um)")
    fig.suptitle(f"Stage 3 Continuous Top-Face 220/300 nm DRC Trim & SDF — {kind}", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "trimmed_drc_preview.png")
    plt.close(fig)
    print(
        f"[trim-sdf-{kind}] passes={passes} dropped={dropped_islands} Δarea={chg_area_pct:.2f}% "
        f"raw(L={raw_drc['line_err_um2']:.4f},G={raw_drc['gap_err_um2']:.4f}) -> "
        f"rep(L={drc_220_300['line_err_um2']:.6f},G={drc_220_300['gap_err_um2']:.6f}) um² "
        f"holes={drc_220_300['enclosed_holes_top']}->{drc_220_300['enclosed_holes_70deg_bottom']} "
        f"sdf_area_diff={area_rel_diff*100:.3f}%",
        flush=True,
    )


class CouplerLevelSet3D:
    """50 nm core top-face SDF level set with 8-slice 70-deg sidewall extrusion."""

    def __init__(self, sdf_50nm: np.ndarray, sdf_25nm: np.ndarray, cfg, kind: str, ramp_um: float = 0.050):
        from guided_diffusion import pbs_builder as b
        import scripts.wdm.optimize_hybrid_coupler_3d_gpu as ohc

        self.cfg = cfg
        self.kind = kind
        self.ramp_um = float(ramp_um)
        self.size_x = float(cfg.design_region_size_x_um)
        self.size_y = float(cfg.design_region_size_y_um)
        self.sdf_50_init = np.asarray(sdf_50nm, dtype=np.float64).copy()
        self.sdf_25_init = np.asarray(sdf_25nm, dtype=np.float64).copy()
        self.m = b.get_design_flare_margin_px(cfg)
        self.nx, self.ny, self.nz = b.get_sim_design_grid(cfg)
        self.core = (slice(self.m, self.m + cfg.grid_nx), slice(self.m, self.m + cfg.grid_ny))

        phi0 = np.full((self.nx, self.ny), -0.5, dtype=np.float64)
        phi0[self.core] = self.sdf_50_init
        if self.m > 0:
            bridge = np.zeros((self.nx, self.ny), dtype=bool)
            ohc._bridge_coupler_margin(bridge, self.m, cfg, kind)
            phi0 = np.where(bridge, np.maximum(phi0, 0.25), phi0)
        self.phi0_um = 0.5 * (phi0 + phi0[:, ::-1])

        allowed_core = ~ohc.get_coupler_fixed_mask(cfg, kind)
        allowed_core[:2, :] = False
        allowed_core[-2:, :] = False
        allowed_core[:, :2] = False
        allowed_core[:, -2:] = False
        self.allowed = np.zeros((self.nx, self.ny), dtype=bool)
        self.allowed[self.core] = allowed_core

        if self.nz > 1:
            depth_from_top = cfg.design_region_thickness_um * (
                1.0 - np.arange(self.nz, dtype=np.float64) / float(self.nz - 1)
            )
        else:
            depth_from_top = np.zeros(1, dtype=np.float64)
        self.bias_um = depth_from_top * math.tan(math.radians(float(cfg.sidewall_angle_deg)))
        assert abs(self.bias_um[-1]) <= 1e-12
        assert np.all(np.diff(self.bias_um) <= 1e-12)
        self.free = np.zeros((self.nx, self.ny), dtype=bool)
        self.update_band(np.zeros_like(self.phi0_um))

    def update_band(self, delta_um: np.ndarray, band_um: float = 0.30) -> None:
        self.free = self.allowed & (np.abs(self.phi0_um + delta_um) <= float(band_um))

    def weights(self, delta_um: np.ndarray) -> np.ndarray:
        phi = self.phi0_um + delta_um
        q = 0.5 + (phi[:, :, None] + self.bias_um[None, None, :]) / self.ramp_um
        return np.clip(q, 0.0, 1.0)

    def pullback(self, delta_um: np.ndarray, grad_raw) -> np.ndarray:
        n_vars_3d = self.nx * self.ny * self.nz
        ga = np.asarray(grad_raw, dtype=np.float64)
        if ga.ndim == 2 and ga.shape[0] == n_vars_3d:
            g_flat = ga.sum(axis=1)
        elif ga.ndim == 2 and ga.shape[1] == n_vars_3d:
            g_flat = ga.sum(axis=0)
        else:
            g_flat = ga.reshape(n_vars_3d)
        g3d = g_flat.reshape(self.nx, self.ny, self.nz)
        phi = self.phi0_um + delta_um
        q = 0.5 + (phi[:, :, None] + self.bias_um[None, None, :]) / self.ramp_um
        deriv = ((q > 0.0) & (q < 1.0)).astype(np.float64)
        deriv[(q == 0.0) | (q == 1.0)] = 0.5
        deriv /= self.ramp_um
        g = np.sum(g3d * deriv, axis=2) * self.free
        return 0.5 * (g + g[:, ::-1]) * self.free

    def sdf_50nm(self, delta_um: np.ndarray) -> np.ndarray:
        return self.sdf_50_init + delta_um[self.core]

    def sdf_25nm(self, delta_um: np.ndarray) -> np.ndarray:
        dc = delta_um[self.core]
        if not np.any(dc):
            return self.sdf_25_init.copy()
        return self.sdf_25_init + _upsample_center_bilinear(dc, 2)


class CouplerGeometryGuard:
    """25 nm Euclidean 220/300 nm DRC + 70-deg trench + topology + port guard."""

    def __init__(self, mapping: CouplerLevelSet3D, min_line_nm: float = 220.0, min_gap_nm: float = 300.0):
        self.mapping = mapping
        self.min_line_nm = float(min_line_nm)
        self.min_gap_nm = float(min_gap_nm)
        self.dx_25_um = 0.025
        self.bot_bias_um = float(mapping.cfg.etch_depth_um) * math.tan(math.radians(float(mapping.cfg.sidewall_angle_deg)))
        self.mask0_25 = mapping.sdf_25_init > 0.0
        self.budget = self.audit_25nm(self.mask0_25)

    def _check_ports(self, mask_25: np.ndarray) -> bool:
        import scripts.wdm.optimize_hybrid_coupler_3d_gpu as ohc

        in_ys, out_ys = ohc.get_coupler_port_ys(self.mapping.kind)
        ny2 = mask_25.shape[1]
        y = -0.5 * self.mapping.size_y + (np.arange(ny2) + 0.5) * (self.mapping.size_y / ny2)
        hw = 0.5 * float(self.mapping.cfg.input_wg_width)
        for py in in_ys:
            if not np.all(mask_25[0, np.abs(y - py) <= hw - 0.05]):
                return False
        for py in out_ys:
            if not np.all(mask_25[-1, np.abs(y - py) <= hw - 0.05]):
                return False
        return True

    def defect_masks_25nm(self, mask_25: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r_line = 0.5 * self.min_line_nm * 1e-3
        r_gap = 0.5 * self.min_gap_nm * 1e-3
        op_s = _open_euclid_padded(mask_25, r_line, self.dx_25_um)
        def_s = mask_25 & (~op_s)
        void_25 = ~mask_25
        op_v = _open_euclid_padded(void_25, r_gap, self.dx_25_um)
        def_v = void_25 & (~op_v)
        return def_s, def_v

    def audit_25nm(self, mask_25: np.ndarray) -> dict:
        def _cstats(dm: np.ndarray) -> tuple[int, int]:
            ld, nd = label(dm)
            if nd == 0:
                return 0, 0
            sz = np.bincount(ld.ravel())[1:]
            return int(np.sum(sz >= 64)), int(sz.max())

        def_s, def_v = self.defect_masks_25nm(mask_25)
        c64_s, maxc_s = _cstats(def_s)
        c64_v, maxc_v = _cstats(def_v)

        void_25 = ~mask_25
        pad = 24
        edt_v = distance_transform_edt(np.pad(void_25, pad, mode="edge"))[pad:-pad, pad:-pad] * self.dx_25_um
        bot_v = edt_v > self.bot_bias_um
        lbl_v, n_v = label(void_25)
        closed_v = int(n_v - int(np.count_nonzero(np.unique(lbl_v[bot_v]) > 0))) if n_v > 0 else 0

        tot_s = max(int(np.sum(mask_25)), 1)
        tot_v = max(int(np.sum(void_25)), 1)
        return {
            "line_retention_pct": float(100.0 * (1.0 - int(np.sum(def_s)) / tot_s)),
            "line_defect_25nm_px": int(np.sum(def_s)),
            "line_clusters_ge_64subpx": c64_s,
            "line_max_cluster_subpx": maxc_s,
            "gap_retention_pct": float(100.0 * (1.0 - int(np.sum(def_v)) / tot_v)),
            "gap_defect_25nm_px": int(np.sum(def_v)),
            "gap_clusters_ge_64subpx": c64_v,
            "gap_max_cluster_subpx": maxc_v,
            "bot_void_survival_pct": float(100.0 * np.sum(bot_v) / tot_v),
            "closed_void_components_at_bottom": closed_v,
            "void_components": int(n_v),
        }

    def check(self, delta_um: np.ndarray, max_disp_nm: float) -> tuple[bool, dict]:
        max_d = float(np.max(np.abs(delta_um))) * 1000.0
        disp_ok = max_d <= max_disp_nm + 1e-6
        m25 = self.mapping.sdf_25nm(delta_um) > 0.0
        m50 = self.mapping.sdf_50nm(delta_um) > 0.0
        ports_ok = self._check_ports(m25)
        topo_ok = (
            _fast_component_correspondence(self.mask0_25, m25)
            and _fast_component_correspondence(~self.mask0_25, ~m25)
            and int(label(m50)[1]) == 1
        )
        m = self.audit_25nm(m25)
        b0 = self.budget
        line_floor = max(99.40, b0["line_retention_pct"] - 0.25)
        gap_floor = max(99.40, b0["gap_retention_pct"] - 0.25)
        drc_ok = (
            m["line_retention_pct"] >= line_floor
            and m["gap_retention_pct"] >= gap_floor
            and m["line_clusters_ge_64subpx"] <= b0["line_clusters_ge_64subpx"]
            and m["gap_clusters_ge_64subpx"] <= b0["gap_clusters_ge_64subpx"]
            and m["closed_void_components_at_bottom"] <= b0["closed_void_components_at_bottom"]
            and m["bot_void_survival_pct"] >= b0["bot_void_survival_pct"] - 1.0
        )
        return bool(disp_ok and ports_ok and topo_ok and drc_ok), {
            "disp_ok": disp_ok, "ports_ok": ports_ok, "topo_ok": topo_ok, "drc_ok": drc_ok,
            "max_disp_nm": max_d, "metrics": m, "budget": b0,
        }


def _boundary_velocity_coupler(
    mapping: CouplerLevelSet3D,
    delta_um: np.ndarray,
    grad_v: np.ndarray,
    min_line_nm: float,
    min_gap_nm: float,
    margin_nm: float = 45.0,
    sigma_px: float = 1.5,
    max_disp_um: float | None = None,
    extra_block_e_50: np.ndarray | None = None,
    extra_block_d_50: np.ndarray | None = None,
) -> np.ndarray:
    phi = mapping.phi0_um + delta_um
    q = 0.5 + (phi[:, :, None] + mapping.bias_um[None, None, :]) / mapping.ramp_um
    active = np.any((q >= 0.0) & (q <= 1.0), axis=2) & mapping.free
    if not active.any():
        raise ValueError("No active boundary pixels inside design band")
    idx = distance_transform_edt(~active, return_distances=False, return_indices=True)
    smoothed = gaussian_filter(grad_v[tuple(idx)], float(sigma_px)) * mapping.free
    smoothed = 0.5 * (smoothed + smoothed[:, ::-1]) * mapping.free

    # Project out eroding velocity near thin ridges and dilating velocity near narrow gaps on 25 nm grid
    solid_25 = mapping.sdf_25nm(delta_um) > 0.0
    dx25 = 0.025
    r_line = 0.5 * min_line_nm * 1e-3 + margin_nm * 1e-3
    r_gap = 0.5 * min_gap_nm * 1e-3 + margin_nm * 1e-3
    near_thin_25 = binary_dilation(solid_25 & ~_open_euclid_padded(solid_25, r_line, dx25), iterations=3)
    near_gap_25 = binary_dilation((~solid_25) & ~_open_euclid_padded(~solid_25, r_gap, dx25), iterations=3)
    nx50, ny50 = mapping.sdf_50_init.shape
    near_thin = near_thin_25.reshape(nx50, 2, ny50, 2).any(axis=(1, 3))
    near_gap = near_gap_25.reshape(nx50, 2, ny50, 2).any(axis=(1, 3))
    if extra_block_e_50 is not None:
        near_thin = near_thin | extra_block_e_50
    if extra_block_d_50 is not None:
        near_gap = near_gap | extra_block_d_50
    near_thin = near_thin | near_thin[:, ::-1]
    near_gap = near_gap | near_gap[:, ::-1]

    block_e = np.zeros((mapping.nx, mapping.ny), dtype=bool)
    block_d = np.zeros((mapping.nx, mapping.ny), dtype=bool)
    block_e[mapping.core] = near_thin
    block_d[mapping.core] = near_gap

    def _apply_masks(field: np.ndarray) -> np.ndarray:
        p = field.copy()
        p[(p < 0.0) & block_e] = 0.0
        p[(p > 0.0) & block_d] = 0.0
        if max_disp_um is not None:
            p[(delta_um >= max_disp_um - 1e-4) & (p > 0.0)] = 0.0
            p[(delta_um <= -max_disp_um + 1e-4) & (p < 0.0)] = 0.0
        return 0.5 * (p + p[:, ::-1]) * mapping.free

    proj = _apply_masks(smoothed)
    if float(np.sum(proj * grad_v)) <= 0.0:
        proj = _apply_masks(grad_v * mapping.free)
    sc = float(np.max(np.abs(proj)))
    if not np.isfinite(sc) or sc < 1e-15:
        return np.zeros_like(proj)
    return proj / sc


def run_edge_opt(args: argparse.Namespace) -> None:
    import meep as mp
    import scripts.wdm.optimize_hybrid_coupler_3d_gpu as ohc

    mp.verbosity(0)
    ohc.mp = mp
    os.environ["MEEP_BACKEND"] = "cuda"
    os.environ.setdefault("MEEP_ALLOW_CPU_FALLBACK", "0")

    kind = args.kind
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.txt"
    status_path.write_text("running\n", encoding="utf-8")

    with np.load(args.in_sdf_npz.resolve()) as z:
        sdf_50 = np.asarray(z["sdf_50nm_um"], dtype=np.float64)
        sdf_25 = np.asarray(z["sdf_25nm_um"], dtype=np.float64)

    if args.redistance_init:
        pad = 24
        m25 = (sdf_25 > 0.0)
        d_in = distance_transform_edt(np.pad(m25, pad, mode="edge"))[pad:-pad, pad:-pad] * 0.025
        d_out = distance_transform_edt(np.pad(~m25, pad, mode="edge"))[pad:-pad, pad:-pad] * 0.025
        sdf_25 = np.where(m25, d_in - 0.0125, -(d_out - 0.0125))
        sdf_25 = 0.5 * (sdf_25 + sdf_25[:, ::-1])
        nx50, ny50 = sdf_50.shape
        sdf_50 = sdf_25.reshape(nx50, 2, ny50, 2).mean(axis=(1, 3))
        sdf_50 = 0.5 * (sdf_50 + sdf_50[:, ::-1])
        print(f"[edge-opt-{kind}] redistanced initial SDF from m25 (shape={sdf_25.shape})", flush=True)

    cfg = ohc.make_coupler_cfg(kind, resolution=20)
    if args.max_run_time > 0.0:
        from dataclasses import replace
        cfg = replace(cfg, default_max_run_time=float(args.max_run_time))
    mapping = CouplerLevelSet3D(sdf_50, sdf_25, cfg, kind, ramp_um=0.050)
    guard = CouplerGeometryGuard(mapping, min_line_nm=args.min_line_nm, min_gap_nm=args.min_gap_nm)
    print(f"[edge-opt-{kind}] init guard budget: {json.dumps(guard.budget)}", flush=True)

    freqs = [1.0 / (w * 1e-3) for w in ohc.OPT_WLS_NM]
    sim, opt, src_band = ohc._build_opt_problem(cfg, kind, freqs, cfg.default_max_run_time, args.decay_by, 0.20)
    delta = np.zeros_like(mapping.phi0_um)
    rows: list[dict] = []
    hist_path = out_dir / "edge_opt_history.csv"
    if hist_path.exists():
        hist_path.unlink()
    fields = ["iter", "step_nm", "accepted", "fom", "il_mean_db", "max_imb_db", "mean_phase_deg", "max_disp_nm", "line_ret_pct", "gap_ret_pct", "elapsed_s", "cpu_fb"]
    t_start = time.perf_counter()

    def _save_best(d_arr: np.ndarray, fom_v: float, metrics: dict, ginfo: dict) -> None:
        s50 = mapping.sdf_50nm(d_arr)
        s25 = mapping.sdf_25nm(d_arr)
        m50 = s50 > 0.0
        m25 = s25 > 0.0
        _atomic_npz(
            out_dir / "best_edge_opt.npz",
            sdf_50nm_um=s50.astype(np.float64),
            sdf_25nm_um=s25.astype(np.float64),
            mask_50nm=m50.astype(np.uint8),
            mask_25nm=m25.astype(np.uint8),
            arr_0=(m50.astype(np.uint8) * 255)[None, :, :, None],
            phi_um=(mapping.phi0_um + d_arr),
            delta_um=d_arr,
            material_weights=mapping.weights(d_arr),
        )
        _atomic_json(out_dir / "best_edge_opt_meta.json", {"kind": kind, "fom": fom_v, **metrics, "guard": ginfo})

    try:
        opt.update_design([mapping.weights(delta).ravel()])
        opt.forward_run()
        best_fom = float(np.asarray(opt.f0).reshape(-1)[0])
        base_m = ohc._summarize_coeffs(opt.get_objective_arguments(), kind)
        _, ginfo0 = guard.check(delta, args.max_displacement_nm)
        base_fb = ohc._cpu_fallback_calls(opt.sim)
        print(
            f"[edge-opt-{kind}] baseline FOM={best_fom:+.5f} IL={base_m['il_mean_db']:.3f}dB "
            f"|imb|={base_m['max_imb_db']:.2f}dB φ={base_m['mean_phase_deg']:.1f}° fb={base_fb}",
            flush=True,
        )
        _save_best(delta, best_fom, base_m, ginfo0)

        # Central finite-difference gradient check on initial projected velocity
        _, g_raw0 = opt(need_value=False, need_gradient=True)
        g0 = mapping.pullback(delta, g_raw0)
        v0 = _boundary_velocity_coupler(
            mapping, delta, g0, args.min_line_nm, args.min_gap_nm,
            max_disp_um=args.max_displacement_nm * 1e-3,
        )
        if float(np.max(np.abs(v0))) < 1e-15:
            raise RuntimeError(f"{kind} edge-opt initial projected boundary velocity vanished")
        h = 0.005
        adj_dir = float(np.sum(g0 * v0))
        opt.update_design([mapping.weights(delta + h * v0).ravel()]); opt.forward_run(); fp = float(np.asarray(opt.f0).reshape(-1)[0])
        opt.update_design([mapping.weights(delta - h * v0).ravel()]); opt.forward_run(); fm = float(np.asarray(opt.f0).reshape(-1)[0])
        fd_dir = (fp - fm) / (2.0 * h)
        rel_err = abs(adj_dir - fd_dir) / max(abs(adj_dir), abs(fd_dir), 1e-12)
        gc_fb = ohc._cpu_fallback_calls(opt.sim)
        print(f"[edge-opt-{kind}:grad-check] adj={adj_dir:+.5e} fd={fd_dir:+.5e} rel_err={rel_err*100:.2f}% fb={gc_fb}", flush=True)
        if rel_err >= 0.12:
            raise RuntimeError(f"{kind} edge-opt FD gradient check failed: rel_err={rel_err:.4f}")
        _atomic_json(out_dir / "grad_check.json", {"adj_dir": adj_dir, "fd_dir": fd_dir, "rel_err": rel_err, "cpu_fb": gc_fb})

        cur_grad = g0
        stale = 0
        raw_trials = [float(args.max_step_nm), 50.0, 30.0, 18.0, 10.0, 5.0]
        trial_nms = tuple(sorted({t for t in raw_trials if t <= float(args.max_step_nm) + 1e-6 and t > 0.0}, reverse=True))
        nx50, ny50 = mapping.sdf_50_init.shape
        extra_block_e_50 = np.zeros((nx50, ny50), dtype=bool)
        extra_block_d_50 = np.zeros((nx50, ny50), dtype=bool)
        max_disp_um = float(args.max_displacement_nm) * 1e-3
        for it in range(1, args.max_iters + 1):
            t_it = time.perf_counter()
            mapping.update_band(delta)
            accepted = False
            chosen_nm = 0.0
            chosen_m = base_m
            chosen_g = ginfo0
            vel_vanished = False
            for retry_idx in range(3):
                vel = _boundary_velocity_coupler(
                    mapping, delta, cur_grad, args.min_line_nm, args.min_gap_nm,
                    max_disp_um=max_disp_um,
                    extra_block_e_50=extra_block_e_50,
                    extra_block_d_50=extra_block_d_50,
                )
                if float(np.max(np.abs(vel))) < 1e-15:
                    print(f"  [iter {it:02d}] retry={retry_idx} projected velocity vanished", flush=True)
                    vel_vanished = True
                    break
                d_last_drc_fail = None
                had_fom_reject = False
                for s_nm in trial_nms:
                    d_try = delta + (s_nm * 1e-3) * vel
                    ok, g_try = guard.check(d_try, args.max_displacement_nm)
                    if not ok:
                        if not g_try["drc_ok"]:
                            d_last_drc_fail = d_try
                        print(f"  [iter {it:02d}] step={s_nm:.0f}nm REJECTED by guard (disp={g_try['disp_ok']} port={g_try['ports_ok']} topo={g_try['topo_ok']} drc={g_try['drc_ok']})", flush=True)
                        continue
                    opt.update_design([mapping.weights(d_try).ravel()])
                    opt.forward_run()
                    f_try = float(np.asarray(opt.f0).reshape(-1)[0])
                    m_try = ohc._summarize_coeffs(opt.get_objective_arguments(), kind)
                    if f_try > best_fom + 1e-6:
                        delta = d_try
                        best_fom = f_try
                        base_m = m_try
                        ginfo0 = g_try
                        chosen_nm = s_nm
                        chosen_m = m_try
                        chosen_g = g_try
                        accepted = True
                        _save_best(delta, best_fom, base_m, ginfo0)
                        print(
                            f"[edge-opt-{kind}] iter={it:02d}/{args.max_iters} ACCEPT {s_nm:.0f}nm "
                            f"FOM={best_fom:+.5f} IL={base_m['il_mean_db']:.3f}dB |imb|={base_m['max_imb_db']:.2f}dB "
                            f"φ={base_m['mean_phase_deg']:.1f}° L={ginfo0['metrics']['line_retention_pct']:.2f}% "
                            f"G={ginfo0['metrics']['gap_retention_pct']:.2f}% disp={ginfo0['max_disp_nm']:.1f}nm",
                            flush=True,
                        )
                        break
                    else:
                        had_fom_reject = True
                        print(f"  [iter {it:02d}] step={s_nm:.0f}nm FOM={f_try:+.5f} <= best {best_fom:+.5f}", flush=True)
                if accepted or had_fom_reject or d_last_drc_fail is None or retry_idx >= 2:
                    break
                cur_ds, cur_dv = guard.defect_masks_25nm(mapping.sdf_25nm(delta) > 0.0)
                fail_ds, fail_dv = guard.defect_masks_25nm(mapping.sdf_25nm(d_last_drc_fail) > 0.0)
                new_ds = fail_ds & (~cur_ds)
                new_dv = fail_dv & (~cur_dv)
                new_any = new_ds | new_dv
                if not new_any.any():
                    break
                add_both = binary_dilation(new_any, iterations=4).reshape(nx50, 2, ny50, 2).any(axis=(1, 3))
                add_both = add_both | add_both[:, ::-1]
                extra_block_e_50 = extra_block_e_50 | add_both
                extra_block_d_50 = extra_block_d_50 | add_both
                print(
                    f"  [iter {it:02d}] local-freeze retry={retry_idx+1}: "
                    f"+{int(add_both.sum())} bidirectional 50nm px frozen "
                    f"(new_ds={int(new_ds.sum())}, new_dv={int(new_dv.sum())})",
                    flush=True,
                )

            fb = ohc._cpu_fallback_calls(opt.sim)
            row = {
                "iter": it, "step_nm": chosen_nm, "accepted": int(accepted),
                "fom": best_fom, "il_mean_db": chosen_m["il_mean_db"], "max_imb_db": chosen_m["max_imb_db"],
                "mean_phase_deg": chosen_m["mean_phase_deg"], "max_disp_nm": chosen_g["max_disp_nm"],
                "line_ret_pct": chosen_g["metrics"]["line_retention_pct"], "gap_ret_pct": chosen_g["metrics"]["gap_retention_pct"],
                "elapsed_s": time.perf_counter() - t_it, "cpu_fb": fb,
            }
            rows.append(row)
            ex = hist_path.exists()
            with hist_path.open("a", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=fields)
                if not ex:
                    wr.writeheader()
                wr.writerow(row)
            if vel_vanished:
                print(f"[edge-opt-{kind}] stop: projected velocity vanished", flush=True)
                break
            if not accepted:
                stale += 1
                if stale >= 2:
                    print(f"[edge-opt-{kind}] early stop after 2 stale iterations", flush=True)
                    break
            else:
                stale = 0
                if it < args.max_iters:
                    opt.update_design([mapping.weights(delta).ravel()])
                    opt.forward_run()
                    _, g_raw = opt(need_value=False, need_gradient=True)
                    cur_grad = mapping.pullback(delta, g_raw)
            gc.collect()
    finally:
        try:
            sim.reset_meep()
        except Exception:
            pass
        gc.collect()

    final_m50 = (mapping.sdf_50nm(delta) > 0.0).astype(np.float64)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3), dpi=165)
    its = [0] + [r["iter"] for r in rows]
    foms = [rows[0]["fom"] if rows else best_fom] + [r["fom"] for r in rows]
    axes[0].plot(its[1:], [r["fom"] for r in rows], "-o", color="#1d4ed8", lw=1.8)
    axes[0].set_title(f"{kind} DRC-Preserving Edge Opt FOM")
    axes[0].set_xlabel("Iteration"); axes[0].set_ylabel("FOM"); axes[0].grid(True, alpha=0.3)
    axes[1].plot([r["iter"] for r in rows], [r["il_mean_db"] for r in rows], "-o", color="#0f766e", lw=1.8, label="IL (dB)")
    axes[1].plot([r["iter"] for r in rows], [r["max_imb_db"] for r in rows], "-s", color="#d97706", lw=1.5, label="|imb| (dB)")
    axes[1].set_title(f"IL={base_m['il_mean_db']:.3f} dB, |imb|={base_m['max_imb_db']:.2f} dB, φ={base_m['mean_phase_deg']:.1f}°")
    axes[1].set_xlabel("Iteration"); axes[1].set_ylabel("dB"); axes[1].grid(True, alpha=0.3); axes[1].legend(fontsize=8)
    hx, hy = 0.5 * mapping.size_x, 0.5 * mapping.size_y
    axes[2].imshow(final_m50.T, origin="lower", extent=[-hx, hx, -hy, hy], cmap="gray_r", vmin=0, vmax=1, aspect="equal")
    axes[2].set_title(f"Final Top-Face (disp={ginfo0['max_disp_nm']:.0f} nm)\nL={ginfo0['metrics']['line_retention_pct']:.2f}% G={ginfo0['metrics']['gap_retention_pct']:.2f}%")
    axes[2].set_xlabel("x (um)"); axes[2].set_ylabel("y (um)")
    fig.tight_layout()
    fig.savefig(out_dir / "edge_opt_summary.png")
    plt.close(fig)

    if args.verify_after:
        print(f"[edge-opt-{kind}] running exact 4-band res=20 verification on final phi=0 50 nm mask...", flush=True)
        ohc.verify_coupler_exact_4band(final_m50, cfg, kind, out_dir, physical_gpu=args.physical_gpu)

    status_path.write_text("completed\n", encoding="utf-8")
    print(f"[edge-opt-{kind}] DONE ({time.perf_counter()-t_start:.1f}s) | continuous FOM={best_fom:+.5f} IL={base_m['il_mean_db']:.3f}dB |imb|={base_m['max_imb_db']:.2f}dB φ={base_m['mean_phase_deg']:.1f}°", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("trim-sdf", "edge-opt"), required=True)
    p.add_argument("--kind", choices=("1x2", "2x2"), required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--in-npz", type=Path, default=None)
    p.add_argument("--in-sdf-npz", type=Path, default=None)
    p.add_argument("--physical-gpu", type=int, default=0)
    p.add_argument("--min-line-nm", type=float, default=220.0)
    p.add_argument("--min-gap-nm", type=float, default=300.0)
    p.add_argument("--margin-nm", type=float, default=15.0)
    p.add_argument("--min-hole-area-um2", type=float, default=0.0)
    p.add_argument("--order", choices=("open-close", "open-close-open"), default="open-close-open")
    p.add_argument("--max-drc-err-um2", type=float, default=0.03)
    p.add_argument("--max-iters", type=int, default=15)
    p.add_argument("--max-displacement-nm", type=float, default=250.0)
    p.add_argument("--max-step-nm", type=float, default=50.0)
    p.add_argument("--max-run-time", type=float, default=0.0)
    p.add_argument("--decay-by", type=float, default=1e-5)
    p.add_argument("--redistance-init", action="store_true")
    p.add_argument("--verify-after", action="store_true")
    args = p.parse_args()

    if args.mode == "trim-sdf":
        if args.in_npz is None:
            raise ValueError("--in-npz required for --mode trim-sdf")
        run_trim_sdf(args)
    else:
        if args.in_sdf_npz is None:
            raise ValueError("--in-sdf-npz required for --mode edge-opt")
        run_edge_opt(args)


if __name__ == "__main__":
    main()
