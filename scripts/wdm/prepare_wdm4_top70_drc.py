#!/usr/bin/env python3
"""Continuous Shapely 220/300 nm top-face DRC trimming and GDS export for the 64x36 um 4-ch TFLN WDM.

Starts from the latest 300/150 nm post-trim binary layout (``640x360``, 100 nm/px, 70-deg sidewall,
top-face reference plane) and performs continuous Euclidean morphological closing/opening via Shapely
without re-quantizing back to the 100 nm grid. Outputs:
  - ``wdm4_64x36_top70_drc220_300_trimmed.npz`` (subpixel 50 nm SDF + 25 nm/100 nm masks)
  - ``wdm4_64x36_top70_drc220_300_trimmed.gds`` (hole-free binary GDSII with 5 um access waveguides)
  - ``drc_report.json``
  - ``trim_preview.png`` and ``gds_preview.png``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import contourpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guided_diffusion import pbs_builder as b
from guided_diffusion.pbs_platform import get_pbs_platform_config
from scripts.wdm.export_levelset_gds import (
    _iter_polygons,
    _split_polygon_holes,
    read_gds_polygons,
    write_gds,
)

DEFAULT_SOURCE = (
    REPO_ROOT
    / "logs"
    / "pipelines"
    / "wdm4_300_150_64x36_3d_posttrim_drc220_300_20261230_112430"
    / "stage2_posttrim_12freq"
    / "best_binary_verified.npz"
)
DEFAULT_REPAIRED_REF = (
    REPO_ROOT
    / "logs"
    / "pipelines"
    / "wdm4_300_150_64x36_3d_posttrim_drc220_300_20261230_112430"
    / "stage2_posttrim_12freq"
    / "best_binary_drc_repaired.npz"
)
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "wdm4_64x36_top70_drc220_300"
DEFAULT_PLATFORM = "tfln_xcut_300_150_wdm4_64x36_3d"


def _load_binary_mask(path: Path) -> tuple[np.ndarray, str]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as data:
        key = "arr_0" if "arr_0" in data.files else data.files[0]
        raw = np.squeeze(np.asarray(data[key], dtype=float))
    if raw.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {raw.shape}")
    thr = 0.5 if float(np.nanmax(raw)) <= 1.0 else 127.5
    return raw > thr, digest


def _extract_smooth_geom(mask_2d: np.ndarray, size_x: float, size_y: float):
    """Extract smooth continuous polygons at level 0.5 from a binary (nx, ny) mask."""
    nx, ny = mask_2d.shape
    dx = size_x / float(nx)
    dy = size_y / float(ny)
    # Pad by 1 pixel of edge values along x (ports) and 0 along y so contours close cleanly.
    arr = np.pad(mask_2d.astype(float), ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    arr[0, 1:-1] = mask_2d[0, :].astype(float)
    arr[-1, 1:-1] = mask_2d[-1, :].astype(float)
    xs = -0.5 * size_x + (np.arange(nx + 2) - 0.5) * dx
    ys = -0.5 * size_y + (np.arange(ny + 2) - 0.5) * dy

    cg = contourpy.contour_generator(
        x=xs,
        y=ys,
        z=arr.T,
        fill_type=contourpy.FillType.ChunkCombinedOffsetOffset,
    )
    filled = cg.filled(0.5, 1.5)
    polys = []
    for pts_chunk, off_chunk, out_off_chunk in zip(*filled):
        if pts_chunk is None:
            continue
        for k in range(len(out_off_chunk) - 1):
            i0, i1 = out_off_chunk[k], out_off_chunk[k + 1]
            shell = pts_chunk[off_chunk[i0]:off_chunk[i0 + 1]]
            holes = [pts_chunk[off_chunk[j]:off_chunk[j + 1]] for j in range(i0 + 1, i1)]
            p = Polygon(shell, holes)
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty and p.area > 0.0:
                polys.append(p)
    if not polys:
        raise ValueError("Contour extraction produced no valid polygons")
    merged = unary_union(polys)
    if not merged.is_valid:
        merged = merged.buffer(0)
    return merged


def _remove_small_features(geom, min_island_area_um2: float, min_hole_area_um2: float):
    kept = []
    for poly in _iter_polygons(geom):
        if poly.area < min_island_area_um2:
            continue
        holes = [ring for ring in poly.interiors if Polygon(ring).area >= min_hole_area_um2]
        clean = Polygon(poly.exterior, holes)
        if not clean.is_valid:
            clean = clean.buffer(0)
        if not clean.is_empty and clean.area >= min_island_area_um2:
            kept.append(clean)
    merged = unary_union(kept) if kept else Polygon()
    if not merged.is_valid:
        merged = merged.buffer(0)
    return merged


def _port_boxes(cfg, size_x: float, ext_out_um: float, include_lead_in: bool = True):
    hx = 0.5 * size_x
    lead = float(cfg.fixed_port_extension_um) if include_lead_in else 0.0
    in_hw = 0.5 * float(cfg.input_wg_width)
    out_hw = 0.5 * float(cfg.output_wg_width)
    layout = b.get_transverse_port_layout(cfg)
    boxes = [
        box(-hx - ext_out_um, layout["input_center_y"] - in_hw, -hx + lead, layout["input_center_y"] + in_hw)
    ]
    for spec in b.get_output_port_specs(cfg):
        boxes.append(
            box(hx - lead, spec["center_y"] - out_hw, hx + ext_out_um, spec["center_y"] + out_hw)
        )
    return unary_union(boxes)


def _rasterize_shapely_bool(geom, size_x: float, size_y: float, nx: int, ny: int) -> np.ndarray:
    """Rasterize a Shapely (Multi)Polygon exactly at pixel centers using prepared contains_xy."""
    hx, hy = 0.5 * size_x, 0.5 * size_y
    dx = size_x / float(nx)
    dy = size_y / float(ny)
    xs = -hx + (np.arange(nx) + 0.5) * dx
    ys = -hy + (np.arange(ny) + 0.5) * dy
    out = np.zeros((nx, ny), dtype=bool)
    # Process polygons within their bounding boxes with a prepared STRtree-free check.
    for poly in _iter_polygons(geom):
        if poly.is_empty:
            continue
        minx, miny, maxx, maxy = poly.bounds
        i0 = max(0, int(np.searchsorted(xs, minx, side="left")) - 1)
        i1 = min(nx, int(np.searchsorted(xs, maxx, side="right")) + 1)
        j0 = max(0, int(np.searchsorted(ys, miny, side="left")) - 1)
        j1 = min(ny, int(np.searchsorted(ys, maxy, side="right")) + 1)
        if i1 <= i0 or j1 <= j0:
            continue
        shapely.prepare(poly)
        xx, yy = np.meshgrid(xs[i0:i1], ys[j0:j1], indexing="ij")
        out[i0:i1, j0:j1] |= shapely.contains_xy(poly, xx, yy)
    return out


def _verify_ports_on_mask(
    mask_2d: np.ndarray,
    raw_ref_2d: np.ndarray,
    size_x: float,
    size_y: float,
    cfg,
    label: str,
) -> dict:
    nx, ny = mask_2d.shape
    dy = size_y / float(ny)
    y = -0.5 * size_y + (np.arange(ny) + 0.5) * dy
    left_col = mask_2d[0, :]
    right_col = mask_2d[-1, :]

    in_hw = 0.5 * float(cfg.input_wg_width)
    out_hw = 0.5 * float(cfg.output_wg_width)
    out_ys = [float(spec["center_y"]) for spec in b.get_output_port_specs(cfg)]

    left_ok_in = bool(np.all(left_col[np.abs(y) <= in_hw - 0.05]))
    right_ok_ports = {}
    for py in out_ys:
        right_ok_ports[f"{py:+.1f}"] = bool(np.all(right_col[np.abs(y - py) <= out_hw - 0.05]))
    # Guard against accidental (x, y) transpose during PIL rasterization.
    agreement = float(np.mean(mask_2d == raw_ref_2d))
    all_ok = left_ok_in and all(right_ok_ports.values()) and (agreement > 0.90)
    if not all_ok:
        raise RuntimeError(
            f"Port alignment check failed for {label}: left_in={left_ok_in}, "
            f"right_ports={right_ok_ports}, agreement_vs_raw={agreement:.4f}"
        )
    return {
        "ok": True,
        "left_in_solid": left_ok_in,
        "right_ports_solid": right_ok_ports,
        "agreement_vs_raw_25nm": agreement,
    }


def _audit_mask_25nm(
    mask_25: np.ndarray,
    dx_nm: float = 25.0,
    min_line_nm: float = 220.0,
    min_gap_nm: float = 300.0,
    etch_nm: float = 150.0,
    sidewall_deg_horiz: float = 70.0,
) -> dict:
    nx4, ny4 = mask_25.shape
    nx1, ny1 = nx4 // 4, ny4 // 4
    pad = 24

    def _check_open(m_bool: np.ndarray, diam_nm: float) -> dict:
        r_nm = 0.5 * diam_nm
        mp = np.pad(m_bool, pad, mode="edge")
        d_in = ndimage.distance_transform_edt(mp) * dx_nm
        er = d_in >= (r_nm - 1e-6)
        if not np.any(er):
            op = np.zeros_like(m_bool, dtype=bool)
        else:
            op = ((ndimage.distance_transform_edt(~er) * dx_nm) <= (r_nm + 1e-6))[pad:-pad, pad:-pad]
        def_m = m_bool & (~op)
        tot = max(int(np.sum(m_bool)), 1)
        def_px = int(np.sum(def_m))
        lbl_d, n_d = ndimage.label(def_m)
        sz = np.bincount(lbl_d.ravel())[1:] if n_d > 0 else np.array([], dtype=int)
        full_100 = int(np.sum(def_m.reshape(nx1, 4, ny1, 4).all(axis=(1, 3))))
        return {
            "retention_pct": float(100.0 * (1.0 - def_px / tot)),
            "defect_25nm_px": def_px,
            "full_100nm_px_lost": full_100,
            "clusters_ge_24subpx": int(np.sum(sz >= 24)),
            "clusters_ge_64subpx": int(np.sum(sz >= 64)),
            "max_cluster_subpx": int(sz.max()) if sz.size else 0,
        }

    solid_res = _check_open(mask_25, min_line_nm)
    gap_res = _check_open(~mask_25, min_gap_nm)

    # 70-deg sidewall bottom trench survival (etch=150nm -> bias=54.60 nm/side).
    bias_nm = etch_nm * math.tan(math.radians(90.0 - sidewall_deg_horiz))
    mv_p = np.pad(~mask_25, pad, mode="edge")
    edt_v = ndimage.distance_transform_edt(mv_p)[pad:-pad, pad:-pad] * dx_nm
    bot_v = edt_v > bias_nm
    lbl_s, n_s = ndimage.label(mask_25)
    lbl_v, n_v = ndimage.label(~mask_25)
    surv_per_v = ndimage.sum(bot_v, lbl_v, index=np.arange(1, n_v + 1)) if n_v > 0 else np.array([])
    closed_v = int(np.sum(surv_per_v == 0)) if n_v > 0 else 0
    s_sizes = np.bincount(lbl_s.ravel())[1:] if n_s > 0 else np.array([], dtype=int)
    v_sizes = np.bincount(lbl_v.ravel())[1:] if n_v > 0 else np.array([], dtype=int)
    px_area_um2 = (dx_nm * 1e-3) ** 2

    return {
        "solid_fraction": float(np.mean(mask_25)),
        "solid_components": int(n_s),
        "void_components": int(n_v),
        "min_solid_island_area_um2": float(s_sizes.min() * px_area_um2) if s_sizes.size else 0.0,
        "min_void_hole_area_um2": float(v_sizes.min() * px_area_um2) if v_sizes.size else 0.0,
        f"solid_ge_{int(round(min_line_nm))}nm": solid_res,
        f"gap_ge_{int(round(min_gap_nm))}nm": gap_res,
        "sidewall_70deg": {
            "etch_nm": float(etch_nm),
            "lateral_bias_per_side_nm": float(bias_nm),
            "bottom_void_survival_pct": float(100.0 * np.sum(bot_v) / max(int(np.sum(~mask_25)), 1)),
            "closed_void_components_at_bottom": closed_v,
        },
    }


def _plot_trim_preview(
    out_png: Path,
    raw_25: np.ndarray,
    trim_25: np.ndarray,
    size_x: float,
    size_y: float,
    report: dict,
) -> None:
    hx, hy = 0.5 * size_x, 0.5 * size_y
    extent = [-hx, hx, -hy, hy]
    # Downsample by 2 for crisp lightweight rendering (1280x720) on full views.
    r_disp = raw_25[::2, ::2].T
    t_disp = trim_25[::2, ::2].T
    diff_disp = (trim_25[::2, ::2].astype(np.int8) - raw_25[::2, ::2].astype(np.int8)).T

    # Find highest-density diff window (8x8 um) for zoomed inspection.
    diff_abs = (trim_25 != raw_25).astype(np.float32)
    win = 320  # 8 um at 25 nm/px
    ds = 8
    d_coarse = diff_abs.reshape(diff_abs.shape[0] // ds, ds, diff_abs.shape[1] // ds, ds).mean(axis=(1, 3))
    w_c = win // ds
    ker = np.ones((w_c, w_c), dtype=np.float32)
    score = ndimage.uniform_filter(d_coarse, size=w_c, mode="constant")
    # Keep inside valid bounds
    ix_c, iy_c = np.unravel_index(int(np.argmax(score)), score.shape)
    cx = -hx + (ix_c + 0.5) * ds * 0.025
    cy = -hy + (iy_c + 0.5) * ds * 0.025
    cx = float(np.clip(cx, -hx + 4.5, hx - 4.5))
    cy = float(np.clip(cy, -hy + 4.5, hy - 4.5))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=170)
    ax0, ax1, ax2, ax3 = axes.ravel()

    ax0.imshow(r_disp, origin="lower", extent=extent, cmap="binary", vmin=0, vmax=1)
    ax0.set_title("Raw 100 nm grid (best_binary_verified)\n"
                  f"220nm L={report['audit_raw_staircase_25nm']['solid_ge_220nm']['retention_pct']:.2f}%  "
                  f"300nm G={report['audit_raw_staircase_25nm']['gap_ge_300nm']['retention_pct']:.2f}%",
                  fontsize=9.5)
    ax0.set_ylabel("y (um)")

    ax1.imshow(t_disp, origin="lower", extent=extent, cmap="binary", vmin=0, vmax=1)
    ax1.set_title("Trimmed continuous Shapely (25 nm audit)\n"
                  f"220nm L={report['audit_trimmed_25nm']['solid_ge_220nm']['retention_pct']:.2f}%  "
                  f"300nm G={report['audit_trimmed_25nm']['gap_ge_300nm']['retention_pct']:.2f}%  "
                  f"(Δarea={report['changed_area_pct_vs_raw']:.2f}%)",
                  fontsize=9.5)
    rect = plt.Rectangle((cx - 4.0, cy - 4.0), 8.0, 8.0, fill=False, edgecolor="#e04f33", linewidth=1.3)
    ax1.add_patch(rect)

    # Full-device diff overlay: gray unchanged solid, white void, blue removed, red added
    rgb_diff = np.ones((diff_disp.shape[0], diff_disp.shape[1], 3), dtype=np.float32)
    rgb_diff[r_disp & t_disp] = [0.18, 0.25, 0.36]
    rgb_diff[diff_disp > 0] = [0.85, 0.16, 0.16]   # added solid (gap closing)
    rgb_diff[diff_disp < 0] = [0.12, 0.45, 0.90]   # removed solid (line opening)
    ax2.imshow(rgb_diff, origin="lower", extent=extent)
    ax2.set_title("Trim diff overlay (red=added LN, blue=removed LN)", fontsize=9.5)
    ax2.set_xlabel("x (um)")
    ax2.set_ylabel("y (um)")

    # Zoomed 8x8 um at full 25 nm/px resolution
    x0_i = max(0, int(round((cx - 4.0 + hx) / 0.025)))
    x1_i = min(trim_25.shape[0], x0_i + win)
    y0_i = max(0, int(round((cy - 4.0 + hy) / 0.025)))
    y1_i = min(trim_25.shape[1], y0_i + win)
    rz = raw_25[x0_i:x1_i, y0_i:y1_i].T
    tz = trim_25[x0_i:x1_i, y0_i:y1_i].T
    dz = (tz.astype(np.int8) - rz.astype(np.int8))
    rgb_z = np.ones((tz.shape[0], tz.shape[1], 3), dtype=np.float32)
    rgb_z[rz & tz] = [0.18, 0.25, 0.36]
    rgb_z[dz > 0] = [0.85, 0.16, 0.16]
    rgb_z[dz < 0] = [0.12, 0.45, 0.90]
    ax3.imshow(rgb_z, origin="lower", extent=[cx - 4.0, cx + 4.0, cy - 4.0, cy + 4.0])
    ax3.set_title(f"Zoom 8x8 um (densest edit @ ({cx:.1f}, {cy:.1f}) um)", fontsize=9.5)
    ax3.set_xlabel("x (um)")

    for ax in (ax0, ax1, ax2, ax3):
        ax.set_aspect("equal")

    fig.suptitle("4-ch TFLN WDM 64x36 um (300/150 nm, 70° top-face) — Continuous 220/300 nm Trim", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _export_gds_and_preview(
    geom_core,
    cfg,
    size_x: float,
    size_y: float,
    out_gds: Path,
    out_png: Path,
    port_length_um: float = 5.0,
    cell_name: str = "WDM4_64X36_TOP70",
    simplify_um: float = 0.002,
) -> dict:
    ports_ext = _port_boxes(cfg, size_x, ext_out_um=port_length_um, include_lead_in=True)
    merged = geom_core.union(ports_ext)
    if simplify_um > 0:
        merged = merged.simplify(simplify_um, preserve_topology=True)
    if not merged.is_valid:
        merged = merged.buffer(0)

    simple_polys = []
    for poly in _iter_polygons(merged):
        simple_polys.extend(_split_polygon_holes(poly, max_verts=4000))
    hole_count_after_split = sum(len(p.interiors) for p in simple_polys)
    if hole_count_after_split != 0:
        raise RuntimeError(f"Expected 0 holes after splitting, got {hole_count_after_split}")
    split_area = sum(p.area for p in simple_polys)
    split_area_diff = abs(split_area - merged.area)
    if split_area_diff > 1e-4:
        raise RuntimeError(f"Hole-splitting area mismatch: {split_area_diff:.3e} um^2")

    n_written = write_gds(simple_polys, out_gds, cell_name=cell_name, layer=1, datatype=0)
    rb_polys, rb_units, rb_cell = read_gds_polygons(out_gds)
    if abs(rb_units[0] - 1e-3) > 1e-12 or abs(rb_units[1] - 1e-9) > 1e-18:
        raise RuntimeError(f"Unexpected GDSII units: {rb_units}")
    if len(rb_polys) != n_written:
        raise RuntimeError(f"GDS polygon count mismatch: wrote {n_written}, read {len(rb_polys)}")
    rb_hole_count = sum(len(p.interiors) for p in rb_polys)
    if rb_hole_count != 0:
        raise RuntimeError(f"Read-back GDS contains {rb_hole_count} hole polygons")
    max_verts = max(len(p.exterior.coords) for p in rb_polys)
    if max_verts > 8000:
        raise RuntimeError(f"Read-back polygon vertex count too large: {max_verts}")
    rb_union = unary_union([p.buffer(0) if not p.is_valid else p for p in rb_polys])
    rb_area_diff = abs(rb_union.area - merged.area)
    if rb_area_diff > 0.05:
        raise RuntimeError(f"GDS read-back area error too large: {rb_area_diff:.5f} um^2")

    # Render GDS read-back preview.
    fig, ax = plt.subplots(figsize=(12.4, 7.2), dpi=170)
    ax.set_facecolor("white")
    for poly in rb_polys:
        ex, ey = poly.exterior.xy
        ax.fill(ex, ey, facecolor="#1f3b6e", edgecolor="#1f3b6e", linewidth=0.35, antialiased=False)
    hx, hy = 0.5 * size_x, 0.5 * size_y
    ax.plot([-hx, hx, hx, -hx, -hx], [-hy, -hy, hy, hy, -hy],
            color="#e04f33", linestyle="--", linewidth=1.0, label="64x36 um design region")
    ax.text(-hx - port_length_um + 0.5, 0.0, "IN\n(TE0)", color="white", fontsize=7.0,
            fontweight="bold", va="center", ha="left")
    for wl_nm, spec in zip((1530, 1550, 1570, 1590), b.get_output_port_specs(cfg)):
        ax.text(hx + 0.5, spec["center_y"], f"{wl_nm} nm", color="white",
                fontsize=6.8, fontweight="bold", va="center", ha="left")
    minx, miny, maxx, maxy = rb_union.bounds
    ax.set(
        xlabel="x (um)",
        ylabel="y (um)",
        xlim=(minx - 1.0, maxx + 1.0),
        ylim=(miny - 1.5, maxy + 1.5),
        title=(
            f"GDSII read-back preview: {out_gds.name} ({rb_cell})\n"
            f"polygons={len(rb_polys)} (hole-free), max_verts={max_verts}, "
            f"area={rb_union.area:.3f} um², Δarea={rb_area_diff:.2e} um², dbu=1 nm"
        ),
    )
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)

    return {
        "output_gds": str(out_gds.resolve()),
        "preview_png": str(out_png.resolve()),
        "cell_name": rb_cell,
        "layer": 1,
        "datatype": 0,
        "units": list(rb_units),
        "polygon_count": len(rb_polys),
        "hole_polygons": rb_hole_count,
        "max_vertices_per_polygon": int(max_verts),
        "bounds_um": [float(v) for v in rb_union.bounds],
        "merged_area_um2": float(merged.area),
        "split_area_diff_um2": float(split_area_diff),
        "readback_area_um2": float(rb_union.area),
        "readback_area_diff_um2": float(rb_area_diff),
        "file_size_bytes": int(out_gds.stat().st_size),
    }


def prepare_wdm4_trimmed(
    source_path: Path,
    repaired_ref_path: Path | None,
    out_dir: Path,
    platform: str,
    min_line_nm: float = 220.0,
    min_gap_nm: float = 300.0,
    repair_margin_nm: float = 15.0,
    quad_segs: int = 10,
    simplify_um: float = 0.002,
    max_passes: int = 6,
) -> dict:
    t0 = time.perf_counter()
    cfg = get_pbs_platform_config(platform)
    size_x, size_y = b.get_design_size_xy_um(cfg)
    hx, hy = 0.5 * size_x, 0.5 * size_y
    upsample = 4
    nx1, ny1 = int(cfg.grid_nx), int(cfg.grid_ny)
    nx4, ny4 = nx1 * upsample, ny1 * upsample
    dx_hi_nm = (size_x / nx4) * 1000.0  # 25.0 nm

    raw_100, src_digest = _load_binary_mask(source_path)
    if raw_100.shape != (nx1, ny1):
        raise ValueError(f"Expected mask shape {(nx1, ny1)}, got {raw_100.shape}")
    raw_100 = b.apply_fixed_port_mask(raw_100.astype(float), cfg) > 0.5
    raw_25 = np.repeat(np.repeat(raw_100, upsample, axis=0), upsample, axis=1)

    core_box = box(-hx, -hy, hx, hy)
    ext_pad = 2.0
    padded_clip_box = box(-hx - ext_pad, -hy, hx + ext_pad, hy)
    ports_buf = _port_boxes(cfg, size_x, ext_out_um=ext_pad, include_lead_in=True)

    print(f"[trim] extracting smooth 0.5 contour from {source_path.name} ({nx1}x{ny1})...", flush=True)
    geom_raw_smooth = _extract_smooth_geom(raw_100, size_x, size_y)
    geom_raw_smooth = geom_raw_smooth.intersection(core_box).union(ports_buf)
    if simplify_um > 0:
        geom_raw_smooth = geom_raw_smooth.simplify(simplify_um, preserve_topology=True)
    if not geom_raw_smooth.is_valid:
        geom_raw_smooth = geom_raw_smooth.buffer(0)

    r_line_um = 0.5 * (min_line_nm + repair_margin_nm) * 1e-3
    r_gap_um = 0.5 * (min_gap_nm + repair_margin_nm) * 1e-3
    min_island_area = math.pi * (0.5 * min_line_nm * 1e-3) ** 2
    min_hole_area = math.pi * (0.5 * min_gap_nm * 1e-3) ** 2

    geom = geom_raw_smooth
    passes_done = 0
    pass_diffs = []
    for p in range(1, max_passes + 1):
        passes_done = p
        tp = time.perf_counter()
        g2 = geom.buffer(r_gap_um, quad_segs=quad_segs).buffer(-r_gap_um, quad_segs=quad_segs)
        g2 = g2.intersection(padded_clip_box)
        g2 = g2.buffer(-r_line_um, quad_segs=quad_segs).buffer(r_line_um, quad_segs=quad_segs)
        g2 = g2.intersection(padded_clip_box)
        g2 = _remove_small_features(g2, min_island_area, min_hole_area)
        g2 = g2.union(ports_buf)
        if simplify_um > 0:
            g2 = g2.simplify(simplify_um, preserve_topology=True)
        if not g2.is_valid:
            g2 = g2.buffer(0)
        diff_area = float(g2.symmetric_difference(geom).area)
        pass_diffs.append(diff_area)
        geom = g2
        print(f"[trim] pass {p}/{max_passes}: diff_area={diff_area:.6f} um^2 ({time.perf_counter() - tp:.1f}s)", flush=True)
        if diff_area < 1e-4:
            break

    geom_core = geom.intersection(core_box).union(_port_boxes(cfg, size_x, ext_out_um=0.0, include_lead_in=True))
    geom_core = geom_core.intersection(core_box)
    if not geom_core.is_valid:
        geom_core = geom_core.buffer(0)
    raw_core = geom_raw_smooth.intersection(core_box)

    # Continuous Shapely DRC error audit inside interior box (excludes outer cut corners).
    inner_box = box(-hx + 0.25, -hy + 0.25, hx - 0.25, hy - 0.25)
    r_line_req = 0.5 * min_line_nm * 1e-3
    r_gap_req = 0.5 * min_gap_nm * 1e-3
    line_err_um2 = float(
        geom_core.difference(geom_core.buffer(-r_line_req, quad_segs=12).buffer(r_line_req, quad_segs=12))
        .intersection(inner_box).area
    )
    void_core = core_box.difference(geom_core)
    gap_err_um2 = float(
        void_core.difference(void_core.buffer(-r_gap_req, quad_segs=12).buffer(r_gap_req, quad_segs=12))
        .intersection(inner_box).area
    )

    print(f"[trim] rasterizing to 25 nm/px ({nx4}x{ny4})...", flush=True)
    raw_smooth_25 = _rasterize_shapely_bool(raw_core, size_x, size_y, nx4, ny4)
    trim_25 = _rasterize_shapely_bool(geom_core, size_x, size_y, nx4, ny4)
    port_check_raw = _verify_ports_on_mask(raw_smooth_25, raw_25, size_x, size_y, cfg, "raw_smooth_25nm")
    port_check_trim = _verify_ports_on_mask(trim_25, raw_25, size_x, size_y, cfg, "trimmed_25nm")

    # Compute subpixel 25 nm SDF (edge-padded so ports at x=+/-32 remain positive) and 50 nm average.
    print("[trim] computing 25 nm & 50 nm signed distance fields...", flush=True)
    pad_sdf = 16
    solid_p = np.pad(trim_25, pad_sdf, mode="edge")
    edt_s = ndimage.distance_transform_edt(solid_p)[pad_sdf:-pad_sdf, pad_sdf:-pad_sdf]
    edt_v = ndimage.distance_transform_edt(~solid_p)[pad_sdf:-pad_sdf, pad_sdf:-pad_sdf]
    sdf_25nm_um = np.where(trim_25, edt_s - 0.5, -(edt_v - 0.5)) * (dx_hi_nm * 1e-3)
    sdf_50nm_um = sdf_25nm_um.reshape(nx1 * 2, 2, ny1 * 2, 2).mean(axis=(1, 3)).astype(np.float32)
    mask_100 = trim_25.reshape(nx1, upsample, ny1, upsample).mean(axis=(1, 3)) >= 0.5

    # Audits (before vs after).
    etch_nm = float(cfg.etch_depth_um) * 1000.0
    sw_deg_horiz = 90.0 - float(cfg.sidewall_angle_deg)
    audit_raw_stair = _audit_mask_25nm(raw_25, dx_hi_nm, min_line_nm, min_gap_nm, etch_nm, sw_deg_horiz)
    audit_raw_smooth = _audit_mask_25nm(raw_smooth_25, dx_hi_nm, min_line_nm, min_gap_nm, etch_nm, sw_deg_horiz)
    audit_trim = _audit_mask_25nm(trim_25, dx_hi_nm, min_line_nm, min_gap_nm, etch_nm, sw_deg_horiz)

    total_area = size_x * size_y
    changed_pct_vs_raw = float(100.0 * np.mean(trim_25 != raw_25))
    changed_pct_vs_smooth = float(100.0 * np.mean(trim_25 != raw_smooth_25))
    changed_pct_vs_repaired = None
    if repaired_ref_path is not None and repaired_ref_path.is_file():
        rep_100, _ = _load_binary_mask(repaired_ref_path)
        rep_25 = np.repeat(np.repeat(rep_100, upsample, axis=0), upsample, axis=1)
        changed_pct_vs_repaired = float(100.0 * np.mean(trim_25 != rep_25))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / "wdm4_64x36_top70_drc220_300_trimmed.npz"
    out_gds = out_dir / "wdm4_64x36_top70_drc220_300_trimmed.gds"
    out_trim_png = out_dir / "trim_preview.png"
    out_gds_png = out_dir / "gds_preview.png"
    out_json = out_dir / "drc_report.json"

    np.savez_compressed(
        out_npz,
        sdf_50nm_um=sdf_50nm_um,
        mask_25nm=trim_25,
        mask_100nm=mask_100.astype(np.uint8),
        raw_mask_100nm=raw_100.astype(np.uint8),
        design_size_xy_um=np.asarray([size_x, size_y], dtype=np.float64),
        drc_targets_nm=np.asarray([min_line_nm, min_gap_nm], dtype=np.float64),
        repair_margin_nm=np.asarray(repair_margin_nm, dtype=np.float64),
        etch_depth_um=np.asarray(cfg.etch_depth_um, dtype=np.float64),
        sidewall_from_horiz_deg=np.asarray(sw_deg_horiz, dtype=np.float64),
    )

    print(f"[trim] exporting hole-free GDSII -> {out_gds.name}...", flush=True)
    gds_info = _export_gds_and_preview(
        geom_core,
        cfg,
        size_x=size_x,
        size_y=size_y,
        out_gds=out_gds,
        out_png=out_gds_png,
        port_length_um=5.0,
        cell_name="WDM4_64X36_TOP70",
        simplify_um=simplify_um,
    )

    report = {
        "source_npz": str(source_path.resolve()),
        "source_sha256": src_digest,
        "repaired_ref_npz": str(repaired_ref_path.resolve()) if repaired_ref_path else None,
        "platform": platform,
        "design_size_xy_um": [size_x, size_y],
        "sidewall_from_horiz_deg": sw_deg_horiz,
        "etch_depth_nm": etch_nm,
        "min_line_nm": min_line_nm,
        "min_gap_nm": min_gap_nm,
        "repair_margin_nm": repair_margin_nm,
        "target_buffer_line_nm": min_line_nm + repair_margin_nm,
        "target_buffer_gap_nm": min_gap_nm + repair_margin_nm,
        "passes_done": passes_done,
        "pass_symdiff_area_um2": pass_diffs,
        "changed_area_pct_vs_raw": changed_pct_vs_raw,
        "changed_area_pct_vs_raw_smooth": changed_pct_vs_smooth,
        "changed_area_pct_vs_drc_repaired": changed_pct_vs_repaired,
        "continuous_shapely_area_um2": {
            "raw_smooth": float(raw_core.area),
            "trimmed": float(geom_core.area),
            "symdiff": float(geom_core.symmetric_difference(raw_core).area),
            "symdiff_pct": float(100.0 * geom_core.symmetric_difference(raw_core).area / total_area),
            "interior_line_220nm_err_um2": line_err_um2,
            "interior_gap_300nm_err_um2": gap_err_um2,
        },
        "port_check_raw_smooth": port_check_raw,
        "port_check_trimmed": port_check_trim,
        "audit_raw_staircase_25nm": audit_raw_stair,
        "audit_raw_smooth_25nm": audit_raw_smooth,
        "audit_trimmed_25nm": audit_trim,
        "output_npz": str(out_npz.resolve()),
        "gds": gds_info,
        "elapsed_s": float(time.perf_counter() - t0),
    }
    _plot_trim_preview(out_trim_png, raw_25, trim_25, size_x, size_y, report)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--repaired-ref", type=Path, default=DEFAULT_REPAIRED_REF)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--platform", default=DEFAULT_PLATFORM)
    p.add_argument("--min-line-nm", type=float, default=220.0)
    p.add_argument("--min-gap-nm", type=float, default=300.0)
    p.add_argument("--repair-margin-nm", type=float, default=15.0)
    p.add_argument("--quad-segs", type=int, default=10)
    p.add_argument("--simplify-um", type=float, default=0.002)
    p.add_argument("--max-passes", type=int, default=6)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rep = prepare_wdm4_trimmed(
        source_path=args.source,
        repaired_ref_path=args.repaired_ref,
        out_dir=args.out_dir,
        platform=args.platform,
        min_line_nm=args.min_line_nm,
        min_gap_nm=args.min_gap_nm,
        repair_margin_nm=args.repair_margin_nm,
        quad_segs=args.quad_segs,
        simplify_um=args.simplify_um,
        max_passes=args.max_passes,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
