#!/usr/bin/env python3
"""Convert a mid-plane 12x12 um WDM mask to a 70-deg top-face level set with 220/300 nm DRC repair.

Uses Shapely continuous Euclidean morphology (exact circular structuring elements)
followed by subpixel signed-distance sampling onto the native simulation grid so
downstream 3-D top-face level-set optimization can start directly from ``phi0``
without coarse binary staircase quantization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import contourpy
import matplotlib.pyplot as plt
import numpy as np
import shapely
from matplotlib.patches import Polygon as MplPolygon
from scipy import ndimage
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guided_diffusion import pbs_builder as b
from guided_diffusion.pbs_platform import get_pbs_platform_config
from scripts.wdm.refine_wdm_3d_adaptive import GeometryGuard, prepare_mapping, update_band
from scripts.wdm.refine_wdm_3d_levelset import TopLevelSet

DEFAULT_SOURCE = (
    REPO_ROOT
    / "logs"
    / "refine"
    / "wdm_12x12_1310_1550_bei_paper_500plus100_from_diffusion_best_20260905_202221"
    / "final_structure_bin_3pixel_solid_void_cleaned.npz"
)
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "wdm_12x12_top70_drc220_300"
DEFAULT_PLATFORM = "tfln_xcut_300_150_wdm_top12x12_128_1310_1550_70_3d"


def _filled_to_shapely(filled) -> shapely.Geometry:
    polys = []
    for pts_chunk, off_chunk, out_off_chunk in zip(*filled):
        if pts_chunk is None:
            continue
        for k in range(len(out_off_chunk) - 1):
            i0, i1 = out_off_chunk[k], out_off_chunk[k + 1]
            shell = pts_chunk[off_chunk[i0]:off_chunk[i0 + 1]]
            holes = [pts_chunk[off_chunk[j]:off_chunk[j + 1]] for j in range(i0 + 1, i1)]
            poly = Polygon(shell, holes)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if not poly.is_empty and poly.area > 0.0:
                polys.append(poly)
    if not polys:
        raise ValueError("Contour extraction produced no valid polygons")
    merged = unary_union(polys)
    if not merged.is_valid:
        merged = merged.buffer(0)
    return merged


def _extract_levelset_geom(field_xy: np.ndarray, x_um: np.ndarray, y_um: np.ndarray, level: float):
    cg = contourpy.contour_generator(
        x=x_um,
        y=y_um,
        z=np.asarray(field_xy, dtype=float).T,
        fill_type=contourpy.FillType.ChunkCombinedOffsetOffset,
    )
    filled = cg.filled(float(level), 1e9)
    return _filled_to_shapely(filled)


def _remove_small_features_geom(geom, min_island_area: float, min_hole_area: float):
    parts = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    kept = []
    for poly in parts:
        if not isinstance(poly, Polygon) or poly.area < min_island_area:
            continue
        holes = [ring for ring in poly.interiors if Polygon(ring).area >= min_hole_area]
        clean = Polygon(poly.exterior, holes)
        if not clean.is_valid:
            clean = clean.buffer(0)
        if not clean.is_empty and clean.area >= min_island_area:
            kept.append(clean)
    return unary_union(kept) if kept else Polygon()


def _iter_polygons(geom):
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    out = []
    for item in getattr(geom, "geoms", ()):
        out.extend(_iter_polygons(item))
    return out


def _plot_shapely(ax, geom, facecolor, edgecolor="none", linewidth=0.8, linestyle="-", alpha=1.0):
    for poly in _iter_polygons(geom):
        ex, ey = poly.exterior.xy
        if facecolor != "none":
            ax.fill(ex, ey, facecolor=facecolor, edgecolor="none", alpha=alpha)
            for ring in poly.interiors:
                hx, hy = ring.xy
                ax.fill(hx, hy, facecolor="white", edgecolor="none", alpha=1.0)
        if edgecolor != "none":
            ax.plot(ex, ey, color=edgecolor, linewidth=linewidth, linestyle=linestyle, alpha=alpha)
            for ring in poly.interiors:
                hx, hy = ring.xy
                ax.plot(hx, hy, color=edgecolor, linewidth=linewidth, linestyle=linestyle, alpha=alpha)


def _load_binary_mask(path: Path) -> tuple[np.ndarray, str]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as data:
        key = "arr_0" if "arr_0" in data.files else data.files[0]
        raw = np.squeeze(np.asarray(data[key], dtype=float))
    if raw.ndim != 2:
        raise ValueError(f"Expected 2D binary mask, got shape {raw.shape}")
    thr = 0.5 if float(np.nanmax(raw)) <= 1.0 else 127.5
    return raw > thr, digest


def _open_euclid_mask(mask_hi: np.ndarray, diam_nm: float, dx_hi_nm: float) -> np.ndarray:
    r = 0.5 * diam_nm
    pad = int(math.ceil(r / dx_hi_nm)) + 2
    mp = np.pad(mask_hi, pad, mode="edge")
    edt_in = ndimage.distance_transform_edt(mp, sampling=(dx_hi_nm, dx_hi_nm))
    eroded = edt_in >= r
    if not np.any(eroded):
        return np.zeros_like(mask_hi, dtype=bool)
    dist_out = ndimage.distance_transform_edt(~eroded, sampling=(dx_hi_nm, dx_hi_nm))
    return (dist_out <= r)[pad:-pad, pad:-pad]


def _edt_retention(mask_hi: np.ndarray, diam_nm: float, dx_hi_nm: float) -> float:
    opened = _open_euclid_mask(mask_hi, diam_nm, dx_hi_nm)
    return float(np.sum(opened & mask_hi) / max(int(np.sum(mask_hi)), 1))


def _check_three_port_connectivity(geom, size_x: float) -> bool:
    p_in = Point(-0.5 * size_x + 0.2, 0.0)
    p_top = Point(0.5 * size_x - 0.2, 1.0)
    p_bot = Point(0.5 * size_x - 0.2, -1.0)
    return any(
        poly.contains(p_in) and poly.contains(p_top) and poly.contains(p_bot)
        for poly in _iter_polygons(geom)
    )


def _count_components(geom, core_box):
    solid_polys = _iter_polygons(geom.intersection(core_box))
    void_polys = _iter_polygons(core_box.difference(geom))
    return len(solid_polys), len(void_polys)


def _port_boxes(cfg, size_x: float, margin_um: float):
    ext = float(cfg.fixed_port_extension_um)
    in_hw = 0.5 * float(cfg.input_wg_width)
    out_hw = 0.5 * float(cfg.output_wg_width)
    layout = b.get_transverse_port_layout(cfg)
    boxes = [
        box(
            -0.5 * size_x - margin_um,
            layout["input_center_y"] - in_hw,
            -0.5 * size_x + ext,
            layout["input_center_y"] + in_hw,
        )
    ]
    for spec in b.get_output_port_specs(cfg):
        boxes.append(
            box(
                0.5 * size_x - ext,
                spec["center_y"] - out_hw,
                0.5 * size_x + margin_um,
                spec["center_y"] + out_hw,
            )
        )
    return unary_union(boxes)


def prepare_top_levelset(
    source_path: Path,
    out_dir: Path,
    platform: str,
    source_plane: str = "midplane",
    min_line_nm: float = 220.0,
    min_gap_nm: float = 300.0,
    repair_margin_nm: float = 25.0,
    upsample: int = 4,
    quad_segs: int = 12,
    simplify_um: float = 0.001,
    max_iters: int = 8,
) -> dict:
    cfg = get_pbs_platform_config(platform)
    if cfg.simulation_dim != 3 or cfg.sidewall_reference_plane != "top":
        raise ValueError(f"Platform '{platform}' must be a top-referenced 3D platform")
    dx_um, dy_um = b.get_design_pixel_sizes_um(cfg)
    if not np.isclose(dx_um, dy_um):
        raise ValueError("Square process pixels are required")

    size_x, size_y = b.get_design_size_xy_um(cfg)
    m = b.get_design_flare_margin_px(cfg)
    nx_sim, ny_sim, _ = b.get_sim_design_grid(cfg)
    margin_um = m * dx_um
    dx_nm = dx_um * 1000.0
    dx_hi_um = dx_um / upsample
    dx_hi_nm = dx_hi_um * 1000.0

    src_mask, src_digest = _load_binary_mask(source_path)
    if src_mask.shape != (cfg.grid_nx, cfg.grid_ny):
        raise ValueError(f"Expected mask shape {(cfg.grid_nx, cfg.grid_ny)}, got {src_mask.shape}")

    padded_src = np.zeros((nx_sim, ny_sim), dtype=float)
    padded_src[m:m + cfg.grid_nx, m:m + cfg.grid_ny] = src_mask.astype(float)
    if m > 0:
        b._bridge_fixed_ports_across_margin(padded_src, m, cfg)
    padded_bool = padded_src > 0.5

    # Sidewall geometry (angle measured from vertical in cfg.sidewall_angle_deg).
    tan_vert = math.tan(math.radians(float(cfg.sidewall_angle_deg)))
    etch_depth_nm = float(cfg.design_region_thickness_um) * 1000.0
    half_bias_nm = 0.5 * etch_depth_nm * tan_vert
    bot_bias_nm = etch_depth_nm * tan_vert
    sidewall_from_horiz_deg = 90.0 - float(cfg.sidewall_angle_deg)
    shift_level_nm = half_bias_nm if source_plane == "midplane" else 0.0

    nx_hi, ny_hi = nx_sim * upsample, ny_sim * upsample
    src_hi = np.repeat(np.repeat(padded_bool, upsample, axis=0), upsample, axis=1)
    sdf_src_nm = (
        ndimage.distance_transform_edt(src_hi, sampling=(dx_hi_nm, dx_hi_nm))
        - ndimage.distance_transform_edt(~src_hi, sampling=(dx_hi_nm, dx_hi_nm))
    )

    x_hi = -0.5 * size_x - margin_um + (np.arange(nx_hi) + 0.5) * dx_hi_um
    y_hi = -0.5 * size_y - margin_um + (np.arange(ny_hi) + 0.5) * dx_hi_um
    core_box = box(-0.5 * size_x, -0.5 * size_y, 0.5 * size_x, 0.5 * size_y)
    padded_clip_box = box(
        -0.5 * size_x - margin_um, -0.5 * size_y,
        0.5 * size_x + margin_um, 0.5 * size_y,
    )
    ports_geom = _port_boxes(cfg, size_x, margin_um)

    geom_top_raw = _extract_levelset_geom(sdf_src_nm, x_hi, y_hi, shift_level_nm)
    geom_top_raw = geom_top_raw.intersection(core_box).union(ports_geom)
    if simplify_um > 0:
        geom_top_raw = geom_top_raw.simplify(simplify_um, preserve_topology=True)
    if not geom_top_raw.is_valid:
        geom_top_raw = geom_top_raw.buffer(0)

    r_line_um = 0.5 * (min_line_nm + repair_margin_nm) * 1e-3
    r_gap_um = 0.5 * (min_gap_nm + repair_margin_nm) * 1e-3
    min_island_area = math.pi * (0.5 * min_line_nm * 1e-3) ** 2
    min_hole_area = math.pi * (0.5 * min_gap_nm * 1e-3) ** 2

    geom = geom_top_raw
    iters_done = 0
    for it in range(1, max_iters + 1):
        iters_done = it
        g2 = geom.buffer(r_gap_um, quad_segs=quad_segs).buffer(-r_gap_um, quad_segs=quad_segs)
        g2 = g2.intersection(padded_clip_box)
        g2 = g2.buffer(-r_line_um, quad_segs=quad_segs).buffer(r_line_um, quad_segs=quad_segs)
        g2 = _remove_small_features_geom(g2, min_island_area, min_hole_area)
        g2 = g2.union(ports_geom)
        if simplify_um > 0:
            g2 = g2.simplify(simplify_um, preserve_topology=True)
        if not g2.is_valid:
            g2 = g2.buffer(0)
        diff_area = g2.symmetric_difference(geom).area
        geom = g2
        if diff_area < 1e-4:
            break

    # Verify connectivity immediately before generating phi.
    connected = _check_three_port_connectivity(geom, size_x)
    if not connected:
        raise RuntimeError(
            f"220/300 nm repair broke 3-port connectivity (margin={repair_margin_nm} nm)"
        )

    # Continuous Shapely DRC audit (interior avoids artificial outer-box corners).
    inner_box = box(-0.5 * size_x + 0.2, -0.5 * size_y + 0.2,
                    0.5 * size_x - 0.2, 0.5 * size_y - 0.2)
    r_line_req = 0.5 * min_line_nm * 1e-3
    r_gap_req = 0.5 * min_gap_nm * 1e-3
    line_err_um2 = float(
        geom.difference(geom.buffer(-r_line_req, quad_segs=16).buffer(r_line_req, quad_segs=16))
        .intersection(inner_box).area
    )
    void_geom = core_box.difference(geom)
    gap_err_um2 = float(
        void_geom.difference(void_geom.buffer(-r_gap_req, quad_segs=16).buffer(r_gap_req, quad_segs=16))
        .intersection(inner_box).area
    )
    # Also compute bottom-plane continuous geometry under sloped sidewall.
    geom_bottom = geom.buffer(bot_bias_nm * 1e-3, quad_segs=quad_segs).intersection(core_box)
    raw_solid_frac = float(geom_top_raw.intersection(core_box).area / (size_x * size_y))
    repaired_solid_frac = float(geom.intersection(core_box).area / (size_x * size_y))
    changed_frac = float(
        geom.intersection(core_box).symmetric_difference(geom_top_raw.intersection(core_box)).area
        / (size_x * size_y)
    )
    bot_solid_frac = float(geom_bottom.area / (size_x * size_y))
    raw_void_area = float(core_box.difference(geom_top_raw).area)
    rep_void_area = float(core_box.difference(geom).area)
    bot_void_area = float(core_box.difference(geom_bottom).area)
    bot_void_survival = bot_void_area / max(rep_void_area, 1e-12)

    # Rasterize onto 4x grid and compute exact continuous signed distance for phi0.
    xx_hi, yy_hi = np.meshgrid(x_hi, y_hi, indexing="ij")
    top_mask_4x = shapely.contains_xy(geom, xx_hi, yy_hi)
    raw_mask_4x = shapely.contains_xy(geom_top_raw, xx_hi, yy_hi)
    sdf_hi_px = (
        ndimage.distance_transform_edt(top_mask_4x)
        - ndimage.distance_transform_edt(~top_mask_4x)
    ) / float(upsample)
    # Sample at indices aligned with scipy.ndimage.zoom(phi, upsample, order=1).
    idx_x = np.linspace(0, nx_hi - 1, nx_sim)
    idx_y = np.linspace(0, ny_hi - 1, ny_sim)
    phi = ndimage.map_coordinates(sdf_hi_px, np.meshgrid(idx_x, idx_y, indexing="ij"), order=1)

    core = (slice(m, m + cfg.grid_nx), slice(m, m + cfg.grid_ny))
    preview_top_mask = phi[core] > 0.0

    # Check directly with TopLevelSet + GeometryGuard (same code path used in 3-D optimization).
    mapping = TopLevelSet(preview_top_mask.astype(float), cfg, initial_phi=phi)
    prepare_mapping(mapping)
    update_band(mapping, mapping.phi0)
    guard = GeometryGuard(
        mapping,
        min_line_nm=min_line_nm,
        min_gap_nm=min_gap_nm,
        upsample=upsample,
        strict_zero_drc=False,
    )
    guard_ok, guard_info = guard.check(mapping.phi0, 0.1)
    reconstructed_4x = ndimage.zoom(phi, upsample, order=1) > 0
    core_slice_4x = (slice(m * upsample, (m + cfg.grid_nx) * upsample),
                     slice(m * upsample, (m + cfg.grid_ny) * upsample))
    rec_core = reconstructed_4x[core_slice_4x]
    raw_core = raw_mask_4x[core_slice_4x]
    top_core_4x = top_mask_4x[core_slice_4x]

    raw_line_ret = _edt_retention(raw_core, min_line_nm, dx_hi_nm)
    raw_gap_ret = _edt_retention(~raw_core, min_gap_nm, dx_hi_nm)
    shp4x_line_ret = _edt_retention(top_core_4x, min_line_nm, dx_hi_nm)
    shp4x_gap_ret = _edt_retention(~top_core_4x, min_gap_nm, dx_hi_nm)
    rec_line_ret = _edt_retention(rec_core, min_line_nm, dx_hi_nm)
    rec_gap_ret = _edt_retention(~rec_core, min_gap_nm, dx_hi_nm)
    rec_bot_void_surv = float(
        np.sum(_open_euclid_mask(~rec_core, 2.0 * bot_bias_nm, dx_hi_nm))
        / max(int(np.sum(~rec_core)), 1)
    )
    n_ln_raw, n_air_raw = _count_components(geom_top_raw, core_box)
    n_ln_rep, n_air_rep = _count_components(geom, core_box)
    guard_line_viol_4x, guard_gap_viol_4x = guard.budget
    guard_line_ret_4x = 1.0 - guard_line_viol_4x / max(int(np.sum(guard.initial & guard.roi)), 1)
    guard_gap_ret_4x = 1.0 - guard_gap_viol_4x / max(int(np.sum((~guard.initial) & guard.roi)), 1)

    out_dir.mkdir(parents=True, exist_ok=True)
    phi_path = out_dir / "top70_drc220_300_init_phi.npz"
    report_path = out_dir / "top70_drc220_300_drc_report.json"
    preview_path = out_dir / "top70_drc220_300_preview.png"

    np.savez_compressed(
        phi_path,
        phi=phi,
        material_weights=mapping.weights(phi),
        preview_top_mask=preview_top_mask,
        top_mask_4x=top_mask_4x,
        pitch_um=np.asarray(dx_um, dtype=float),
        flare_margin_px=np.asarray(m, dtype=int),
        sidewall_angle_from_horizontal_deg=np.asarray(sidewall_from_horiz_deg, dtype=float),
        etch_depth_nm=np.asarray(etch_depth_nm, dtype=float),
        min_line_nm=np.asarray(min_line_nm, dtype=float),
        min_gap_nm=np.asarray(min_gap_nm, dtype=float),
        source_path=np.asarray(str(source_path.resolve())),
        source_sha256=np.asarray(src_digest),
    )

    report = {
        "source_path": str(source_path.resolve()),
        "source_sha256": src_digest,
        "source_plane": source_plane,
        "platform": platform,
        "output_phi_npz": str(phi_path.resolve()),
        "grid_shape_core": [int(cfg.grid_nx), int(cfg.grid_ny)],
        "grid_shape_padded": [int(nx_sim), int(ny_sim)],
        "flare_margin_px": int(m),
        "pitch_nm": dx_nm,
        "upsample": upsample,
        "edt_pitch_nm": dx_hi_nm,
        "etch_depth_nm": etch_depth_nm,
        "sidewall_from_horizontal_deg": sidewall_from_horiz_deg,
        "sidewall_from_vertical_deg": float(cfg.sidewall_angle_deg),
        "mid_to_top_bias_per_side_nm": half_bias_nm,
        "top_to_bottom_bias_per_side_nm": bot_bias_nm,
        "min_line_nm": min_line_nm,
        "min_gap_nm": min_gap_nm,
        "nominal_bottom_min_gap_nm": min_gap_nm - 2.0 * bot_bias_nm,
        "repair_margin_nm": repair_margin_nm,
        "repair_iterations": iters_done,
        "three_port_connected": connected,
        "solid_fraction": {
            "source_mask": float(np.mean(src_mask)),
            "top_raw_continuous": raw_solid_frac,
            "top_repaired_continuous": repaired_solid_frac,
            "bottom_repaired_continuous": bot_solid_frac,
            "changed_fraction_vs_top_raw": changed_frac,
        },
        "components_in_core": {
            "top_raw": {"ln": n_ln_raw, "air": n_air_raw},
            "top_repaired": {"ln": n_ln_rep, "air": n_air_rep},
        },
        "continuous_shapely_drc_inner_box": {
            "inner_box_um": [-0.5 * size_x + 0.2, -0.5 * size_y + 0.2,
                             0.5 * size_x - 0.2, 0.5 * size_y - 0.2],
            "line_violation_area_um2": line_err_um2,
            "gap_violation_area_um2": gap_err_um2,
            "raw_void_area_um2": raw_void_area,
            "repaired_void_area_um2": rep_void_area,
            "bottom_void_area_um2": bot_void_area,
            "bottom_void_survival_ratio": bot_void_survival,
        },
        "edt_4x_retention_core": {
            "top_raw": {"line_ge_min": raw_line_ret, "gap_ge_min": raw_gap_ret},
            "top_repaired_4x": {"line_ge_min": shp4x_line_ret, "gap_ge_min": shp4x_gap_ret},
            "phi_zoom4x_reconstructed": {
                "line_ge_min": rec_line_ret,
                "gap_ge_min": rec_gap_ret,
                "euclid_bottom_void_survival": rec_bot_void_surv,
            },
        },
        "geometry_guard_baseline": {
            "guard_ok": bool(guard_ok),
            "budget_defect_pixels_4x": guard.budget,
            "roi_solid_retention_4x": guard_line_ret_4x,
            "roi_void_retention_4x": guard_gap_ret_4x,
            "active_levelset_pixels": int(mapping.free.sum()),
            "info": guard_info,
        },
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # 3-panel high-resolution preview figure.
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6), dpi=180)
    half_x, half_y = 0.5 * size_x, 0.5 * size_y

    ax0 = axes[0]
    ax0.imshow(src_mask.T, origin="lower", extent=(-half_x, half_x, -half_y, half_y), cmap="gray_r")
    ax0.set_title(
        f"Source {source_plane} mask (128x128)\n"
        f"solid={src_mask.mean()*100:.1f}%, pitch={dx_nm:.2f} nm",
        fontsize=10,
    )
    ax0.set(xlabel="x (um)", ylabel="y (um)", xlim=(-half_x, half_x), ylim=(-half_y, half_y))
    ax0.set_aspect("equal")

    ax1 = axes[1]
    ax1.set_facecolor("white")
    _plot_shapely(ax1, geom, facecolor="#1f3b6e", edgecolor="#0c1c38", linewidth=0.55)
    _plot_shapely(ax1, geom_bottom, facecolor="none", edgecolor="#e04f33",
                  linewidth=0.45, linestyle="--", alpha=0.85)
    ax1.text(-half_x + 0.15, 0.0, "In", color="white", fontsize=8, fontweight="bold", va="center")
    ax1.text(half_x - 0.95, 1.0, "1550", color="white", fontsize=7, fontweight="bold", va="center")
    ax1.text(half_x - 0.95, -1.0, "1310", color="white", fontsize=7, fontweight="bold", va="center")
    ax1.set_title(
        f"70° Top repaired (solid={repaired_solid_frac*100:.1f}%)\n"
        f"blue=top, red dashed=bottom (+{bot_bias_nm:.1f} nm/side)",
        fontsize=10,
    )
    ax1.set(xlabel="x (um)", ylabel="y (um)", xlim=(-half_x, half_x), ylim=(-half_y, half_y))
    ax1.set_aspect("equal")

    ax2 = axes[2]
    diff_img = np.zeros((cfg.grid_nx * upsample, cfg.grid_ny * upsample, 3), dtype=float)
    diff_img[~raw_core & ~top_core_4x] = [1.0, 1.0, 1.0]
    diff_img[raw_core & top_core_4x] = [0.22, 0.27, 0.34]
    diff_img[~raw_core & top_core_4x] = [0.16, 0.68, 0.42]   # filled narrow gap
    diff_img[raw_core & ~top_core_4x] = [0.92, 0.48, 0.14]   # trimmed narrow ridge
    # Overlay residual GeometryGuard defects in magenta.
    def_line_mask = (guard.initial & ~ndimage.binary_opening(guard.initial, guard.disk_line) & guard.roi)[core_slice_4x]
    def_gap_mask = ((~guard.initial) & ~ndimage.binary_opening(~guard.initial, guard.disk_gap) & guard.roi)[core_slice_4x]
    diff_img[def_line_mask | def_gap_mask] = [0.95, 0.10, 0.65]
    ax2.imshow(
        np.transpose(diff_img, (1, 0, 2)),
        origin="lower",
        extent=(-half_x, half_x, -half_y, half_y),
    )
    ax2.set_title(
        f"Diff vs raw 70° top (chg={changed_frac*100:.2f}%)\n"
        f"4x ret: L={shp4x_line_ret*100:.2f}% G={shp4x_gap_ret*100:.2f}% | "
        f"phi ret: L={rec_line_ret*100:.2f}% G={rec_gap_ret*100:.2f}%",
        fontsize=9.5,
    )
    ax2.set(xlabel="x (um)", ylabel="y (um)", xlim=(-half_x, half_x), ylim=(-half_y, half_y))
    ax2.set_aspect("equal")

    fig.suptitle(
        f"12x12 um TFLN WDM (300/150/150 nm, 70° sidewall) | Top DRC {min_line_nm:.0f}/{min_gap_nm:.0f} nm "
        f"(margin +{repair_margin_nm:.0f} nm, bot gap ≥ {min_gap_nm - 2*bot_bias_nm:.1f} nm) | "
        f"green=fill gap, orange=trim ridge, magenta=phi 4x guard defect",
        fontsize=10.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(preview_path)
    plt.close(fig)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--platform", default=DEFAULT_PLATFORM)
    parser.add_argument("--source-plane", choices=("midplane", "top"), default="midplane")
    parser.add_argument("--min-line-nm", type=float, default=220.0)
    parser.add_argument("--min-gap-nm", type=float, default=300.0)
    parser.add_argument("--repair-margin-nm", type=float, default=25.0)
    parser.add_argument("--upsample", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = prepare_top_levelset(
        source_path=args.source,
        out_dir=args.out_dir,
        platform=args.platform,
        source_plane=args.source_plane,
        min_line_nm=args.min_line_nm,
        min_gap_nm=args.min_gap_nm,
        repair_margin_nm=args.repair_margin_nm,
        upsample=args.upsample,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
