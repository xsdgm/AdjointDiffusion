#!/usr/bin/env python3
"""Strict continuous top-face 220/300 nm DRC repair and GDSII export for Hybrid AMZI WDM4.

Runs under a Python environment with shapely + contourpy + scipy + matplotlib
(e.g., ``/home/zhangqiling/miniconda3/envs/robotics-agent-asic/bin/python``).

Outputs under ``--out-dir``:
  - ``coupler_1x2_drc_repaired_50nm.npz`` / ``_25nm.npz``
  - ``coupler_2x2_drc_repaired_50nm.npz`` / ``_25nm.npz``
  - ``wdm4_hybrid_amzi_top70_drc220_300.gds`` (full-chip top-face GDS, 1 nm DBU, hole-free)
  - ``coupler_{1x2,2x2}_drc220_300_top.gds`` and ``stage{1,2a,2b}_amzi_top70_drc220_300.gds``
  - ``lumerical_slices/{full_chip,coupler_1x2,coupler_2x2,stage1,stage2a,stage2b}/slice_{0..7}.gds``
  - ``wdm4_hybrid_amzi_top70_drc220_300_meta.json``
  - ``drc_trim_comparison.png`` and ``gds_preview.png``
"""

from __future__ import annotations

import argparse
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
from shapely.affinity import scale, translate
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.wdm.export_levelset_gds import (
    _iter_polygons,
    _split_polygon_holes,
    read_gds_polygons,
    read_gds_texts,
    write_gds,
)

DEFAULT_PIPELINE_DIR = (
    REPO_ROOT
    / "logs"
    / "pipelines"
    / "wdm4_300_150_hybrid_amzi_3d_20261230_182756"
)
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "wdm4_hybrid_amzi_300_150_top70_drc220_300"

WG_W = 0.80
WG_HW = 0.5 * WG_W
PORT_DY = 1.20
C1_LEN = 12.0
C1_H = 5.0
C2_LEN = 22.0
C2_H = 6.0
ETCH_DEPTH_NM = 150.0
SLAB_THICKNESS_NM = 150.0
FILM_THICKNESS_NM = 300.0
SIDEWALL_HORIZ_DEG = 70.0
SIDEWALL_VERT_DEG = 90.0 - SIDEWALL_HORIZ_DEG
N_SLICES = 8
MIN_LINE_NM = 220.0
MIN_GAP_NM = 300.0
GAP_STAGE_UM = 28.5
Y2A_IN_UM = 6.0
Y2B_IN_UM = -6.0
PORT_EXT_UM = 5.0


def _circular_sbend_curve(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    R_bend: float,
    n_arc: int = 160,
) -> np.ndarray:
    """Exact C1-continuous 2-arc circular S-bend with horizontal end tangents and R_min >= R_bend."""
    dx = float(x1 - x0)
    dy = float(y1 - y0)
    if dx <= 0.0:
        raise ValueError(f"S-bend requires x1 > x0, got dx={dx}")
    ady = abs(dy)
    if ady < 1e-9:
        return np.column_stack([np.linspace(x0, x1, max(20, n_arc)), np.full(max(20, n_arc), y0)])
    cos_min = 1.0 - ady / (2.0 * R_bend)
    if cos_min < 0.0:
        raise ValueError(f"S-bend |dy|={ady} exceeds 2*R_bend={2.0*R_bend}")
    th_min = math.acos(cos_min)
    dx_min = 2.0 * R_bend * math.sin(th_min)
    if dx + 1e-9 < dx_min:
        raise ValueError(f"S-bend dx={dx:.3f} um < minimum {dx_min:.3f} um for R_bend={R_bend}")
    R_eff = max(R_bend, (dx * dx + ady * ady) / (4.0 * ady))
    th = math.acos(max(-1.0, min(1.0, 1.0 - ady / (2.0 * R_eff))))
    dx_arc = 2.0 * R_eff * math.sin(th)
    lead = max(0.0, 0.5 * (dx - dx_arc))
    sgn = 1.0 if dy > 0.0 else -1.0

    pts = [(x0, y0)]
    if lead > 1e-9:
        for s in np.linspace(0.0, lead, 16)[1:]:
            pts.append((x0 + s, y0))
    xs0, ys0 = pts[-1]
    cx1, cy1 = xs0, ys0 + sgn * R_eff
    for a in np.linspace(0.0, th, n_arc)[1:]:
        pts.append((cx1 + R_eff * math.sin(a), cy1 - sgn * R_eff * math.cos(a)))
    xm, ym = pts[-1]
    cx2, cy2 = xm + R_eff * math.sin(th), ym - sgn * R_eff * math.cos(th)
    for a in np.linspace(th, 0.0, n_arc)[1:]:
        pts.append((cx2 - R_eff * math.sin(a), cy2 + sgn * R_eff * math.cos(a)))
    if lead > 1e-9:
        xe, ye = pts[-1]
        for s in np.linspace(0.0, lead, 16)[1:]:
            pts.append((xe + s, y1))
    arr = np.asarray(pts, dtype=np.float64)
    arr[-1] = (x1, y1)
    return arr


def _load_bin(path: Path) -> np.ndarray:
    with np.load(path) as z:
        k = "arr_0" if "arr_0" in z.files else z.files[0]
        arr = np.squeeze(np.asarray(z[k], dtype=np.float64))
    if np.nanmax(arr) > 1.0:
        arr = arr / 255.0
    return arr > 0.5


def _rasterize_geom(geom, x0: float, x1: float, y0: float, y1: float, nx: int, ny: int) -> np.ndarray:
    dx = (x1 - x0) / float(nx)
    dy = (y1 - y0) / float(ny)
    xs = x0 + (np.arange(nx) + 0.5) * dx
    ys = y0 + (np.arange(ny) + 0.5) * dy
    out = np.zeros((nx, ny), dtype=bool)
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


def _count_holes(geom) -> int:
    return sum(len(p.interiors) for p in _iter_polygons(geom))


def _remove_small_features(geom, min_island_um2: float, min_hole_um2: float):
    kept = []
    for poly in _iter_polygons(geom):
        if poly.area < min_island_um2:
            continue
        holes = [ring for ring in poly.interiors if Polygon(ring).area >= min_hole_um2]
        p = Polygon(poly.exterior, holes)
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty and p.area >= min_island_um2:
            kept.append(p)
    merged = unary_union(kept) if kept else Polygon()
    if not merged.is_valid:
        merged = merged.buffer(0)
    return merged


def _strict_drc_metrics(geom, clip_box, eval_box, min_line_nm: float = MIN_LINE_NM, min_gap_nm: float = MIN_GAP_NM, quad_segs: int = 24) -> dict:
    r_line = 0.5 * min_line_nm * 1e-3
    r_gap = 0.5 * min_gap_nm * 1e-3
    line_err = float(
        geom.difference(geom.buffer(-r_line, quad_segs=quad_segs).buffer(r_line, quad_segs=quad_segs))
        .intersection(eval_box).area
    )
    void = clip_box.difference(geom)
    gap_err = float(
        void.difference(void.buffer(-r_gap, quad_segs=quad_segs).buffer(r_gap, quad_segs=quad_segs))
        .intersection(eval_box).area
    )
    bias_um = ETCH_DEPTH_NM * math.tan(math.radians(SIDEWALL_VERT_DEG)) * 1e-3
    bot_solid = geom.buffer(bias_um, quad_segs=quad_segs)
    bot_void_area = float(clip_box.difference(bot_solid).intersection(eval_box).area)
    top_void_area = float(void.intersection(eval_box).area)
    return {
        "solid_components": len(list(_iter_polygons(geom))),
        "enclosed_holes_top": _count_holes(geom),
        "enclosed_holes_70deg_bottom": _count_holes(bot_solid),
        "line_req_nm": float(min_line_nm),
        "gap_req_nm": float(min_gap_nm),
        "line_err_um2": line_err,
        "gap_err_um2": gap_err,
        "sidewall_70deg_bias_per_side_nm": float(bias_um * 1000.0),
        "bottom_void_survival_pct": float(100.0 * bot_void_area / max(top_void_area, 1e-12)),
    }


def _extract_smooth_coupler_geom(mask_2d: np.ndarray, sx: float, sy: float, in_ys: list[float], out_ys: list[float], ext: float = 3.0):
    nx, ny = mask_2d.shape
    dx, dy = sx / nx, sy / ny
    # Pad with true external waveguides (NOT edge replicate) so narrow boundary bridges are exposed!
    arr = np.pad(mask_2d.astype(float), ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    ys_pad = -0.5 * sy + (np.arange(ny + 2) - 0.5) * dy
    for py in in_ys:
        arr[0, np.abs(ys_pad - py) <= WG_HW] = 1.0
    for py in out_ys:
        arr[-1, np.abs(ys_pad - py) <= WG_HW] = 1.0
    xs = -0.5 * sx + (np.arange(nx + 2) - 0.5) * dx
    cg = contourpy.contour_generator(x=xs, y=ys_pad, z=arr.T, fill_type=contourpy.FillType.ChunkCombinedOffsetOffset)
    polys = []
    for pts, offs, outs in zip(*cg.filled(0.5, 1.5)):
        if pts is None:
            continue
        for k in range(len(outs) - 1):
            i0, i1 = outs[k], outs[k + 1]
            p = Polygon(pts[offs[i0]:offs[i0 + 1]], [pts[offs[j]:offs[j + 1]] for j in range(i0 + 1, i1)])
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty and p.area > 0.0:
                polys.append(p)
    core = box(-0.5 * sx, -0.5 * sy, 0.5 * sx, 0.5 * sy)
    ports_ext = unary_union(
        [box(-0.5 * sx - ext, py - WG_HW, -0.5 * sx + 0.02, py + WG_HW) for py in in_ys] +
        [box(0.5 * sx - 0.02, py - WG_HW, 0.5 * sx + ext, py + WG_HW) for py in out_ys]
    )
    ports_far = unary_union(
        [box(-0.5 * sx - ext, py - WG_HW, -0.5 * sx - 0.5, py + WG_HW) for py in in_ys] +
        [box(0.5 * sx + 0.5, py - WG_HW, 0.5 * sx + ext, py + WG_HW) for py in out_ys]
    )
    g0 = unary_union(polys).intersection(core).union(ports_ext).buffer(0)
    g0 = unary_union([g0, scale(g0, yfact=-1.0, origin=(0.0, 0.0))]).buffer(0)
    return g0, core, ports_ext, ports_far


def repair_coupler(
    name: str,
    npz_path: Path,
    sx: float,
    sy: float,
    in_ys: list[float],
    out_ys: list[float],
    margin_nm: float = 15.0,
    quad_segs: int = 24,
    simplify_um: float = 0.001,
) -> dict:
    raw_50 = _load_bin(npz_path)
    ext = 3.0
    g0, core, ports_ext, ports_far = _extract_smooth_coupler_geom(raw_50, sx, sy, in_ys, out_ys, ext=ext)
    clip_box = box(-0.5 * sx - ext, -0.5 * sy - 1.5, 0.5 * sx + ext, 0.5 * sy + 1.5)
    eval_box = box(-0.5 * sx - 1.5, -0.5 * sy - 1.5, 0.5 * sx + 1.5, 0.5 * sy + 1.5)
    raw_drc = _strict_drc_metrics(g0, clip_box, eval_box, MIN_LINE_NM, MIN_GAP_NM, quad_segs=16)

    r_line = 0.5 * (MIN_LINE_NM + margin_nm) * 1e-3
    r_gap = 0.5 * (MIN_GAP_NM + margin_nm) * 1e-3
    min_island = math.pi * (0.5 * MIN_LINE_NM * 1e-3) ** 2
    min_hole = math.pi * (0.5 * MIN_GAP_NM * 1e-3) ** 2

    g = g0
    passes = 0
    for it in range(1, 8):
        passes = it
        g_prev = g
        g = g.buffer(-r_line, quad_segs=quad_segs).buffer(r_line, quad_segs=quad_segs)
        g = g.buffer(r_gap, quad_segs=quad_segs).buffer(-r_gap, quad_segs=quad_segs)
        g = g.buffer(-r_line, quad_segs=quad_segs).buffer(r_line, quad_segs=quad_segs)
        g = _remove_small_features(g, min_island, min_hole)
        g = g.intersection(clip_box).union(ports_far).buffer(0)
        g = unary_union([g, scale(g, yfact=-1.0, origin=(0.0, 0.0))]).buffer(0)
        if g.symmetric_difference(g_prev).area < 1e-6:
            break

    if simplify_um > 0.0:
        g = g.simplify(simplify_um, preserve_topology=True).buffer(0)
    # Re-enforce exact y-symmetry after simplification
    g = unary_union([g, scale(g, yfact=-1.0, origin=(0.0, 0.0))]).buffer(0)

    drc_220_300 = _strict_drc_metrics(g, clip_box, eval_box, MIN_LINE_NM, MIN_GAP_NM, quad_segs=quad_segs)
    drc_230_310 = _strict_drc_metrics(g, clip_box, eval_box, 230.0, 310.0, quad_segs=quad_segs)
    if drc_220_300["solid_components"] != 1:
        raise RuntimeError(f"{name}: expected 1 solid component, got {drc_220_300['solid_components']}")
    if drc_220_300["enclosed_holes_top"] != drc_220_300["enclosed_holes_70deg_bottom"]:
        raise RuntimeError(f"{name}: hole closed at 70-deg bottom ({drc_220_300['enclosed_holes_top']} -> {drc_220_300['enclosed_holes_70deg_bottom']})")

    # Keep the core design body + short smooth transition (+/-0.5 um) for stitching into AMZI blocks.
    geom_stitch = g.intersection(box(-0.5 * sx, -0.5 * sy - 1.0, 0.5 * sx, 0.5 * sy + 1.0)).buffer(0)
    # Standalone GDS geometry with exact 5.0 um ports
    ports_5 = unary_union(
        [box(-0.5 * sx - PORT_EXT_UM, py - WG_HW, -0.5 * sx - 0.5, py + WG_HW) for py in in_ys] +
        [box(0.5 * sx + 0.5, py - WG_HW, 0.5 * sx + PORT_EXT_UM, py + WG_HW) for py in out_ys]
    )
    geom_standalone = g.intersection(box(-0.5 * sx - 1.0, -0.5 * sy - 1.0, 0.5 * sx + 1.0, 0.5 * sy + 1.0)).union(ports_5).buffer(0)
    # Rasterize 50 nm and 25 nm masks over exact [-sx/2, +sx/2] x [-sy/2, +sy/2]
    nx50, ny50 = raw_50.shape
    rep_50 = _rasterize_geom(geom_stitch, -0.5 * sx, 0.5 * sx, -0.5 * sy, 0.5 * sy, nx50, ny50)
    rep_25 = _rasterize_geom(geom_stitch, -0.5 * sx, 0.5 * sx, -0.5 * sy, 0.5 * sy, nx50 * 2, ny50 * 2)
    # Verify port connectivity on 50 nm mask
    ys50 = -0.5 * sy + (np.arange(ny50) + 0.5) * (sy / ny50)
    for py in in_ys:
        if not np.all(rep_50[0, np.abs(ys50 - py) <= WG_HW - 0.05]):
            raise RuntimeError(f"{name}: input port y={py} disconnected on repaired 50 nm mask")
    for py in out_ys:
        if not np.all(rep_50[-1, np.abs(ys50 - py) <= WG_HW - 0.05]):
            raise RuntimeError(f"{name}: output port y={py} disconnected on repaired 50 nm mask")

    chg_area_pct = float(g.intersection(core).symmetric_difference(g0.intersection(core)).area / core.area * 100.0)
    # Measure 2x2 centerline bridge thickness if 2x2
    bridge_info = {}
    if name == "2x2":
        for side, x0, x1 in (("left", -11.0, -10.0), ("right", 10.0, 11.0)):
            inter = g.intersection(LineString([(x0, 0.0), (x1, 0.0)]))
            bridge_info[f"{side}_center_solid_length_nm"] = float(inter.length * 1000.0)
        bridge_info["right_bridge_present_at_10p9"] = bool(g.contains(Point(10.9, 0.0)))

    return {
        "name": name,
        "sx": sx,
        "sy": sy,
        "in_ys": in_ys,
        "out_ys": out_ys,
        "passes": passes,
        "changed_area_pct": chg_area_pct,
        "raw_50": raw_50,
        "rep_50": rep_50,
        "rep_25": rep_25,
        "geom_stitch": geom_stitch,
        "geom_standalone": geom_standalone,
        "raw_drc": raw_drc,
        "drc_220_300": drc_220_300,
        "drc_230_310": drc_230_310,
        "bridge_info": bridge_info,
    }


def _export_single_gds(
    geom,
    out_gds: Path,
    cell_name: str,
    simplify_um: float = 0.002,
    texts: list[dict] | None = None,
) -> dict:
    g = geom.buffer(0) if not geom.is_valid else geom
    if simplify_um > 0.0:
        g = g.simplify(simplify_um, preserve_topology=True)
        if not g.is_valid:
            g = g.buffer(0)
    simple_polys = []
    for poly in _iter_polygons(g):
        simple_polys.extend(_split_polygon_holes(poly, max_verts=4000))
    if sum(len(p.interiors) for p in simple_polys) != 0:
        raise RuntimeError(f"{out_gds.name}: hole polygons remained after splitting")
    split_diff = abs(sum(p.area for p in simple_polys) - g.area)
    if split_diff > 1e-3:
        raise RuntimeError(f"{out_gds.name}: hole-splitting area diff {split_diff:.4e} um^2")
    n_written = write_gds(simple_polys, out_gds, cell_name=cell_name, layer=1, datatype=0, texts=texts)
    rb_polys, rb_units, rb_cell = read_gds_polygons(out_gds)
    rb_texts = read_gds_texts(out_gds)
    exp_texts = list(texts or ())
    if len(rb_texts) != len(exp_texts):
        raise RuntimeError(f"{out_gds.name}: text count mismatch {len(exp_texts)} vs {len(rb_texts)}")
    for exp_t, got_t in zip(exp_texts, rb_texts):
        if got_t["text"] != str(exp_t["text"]):
            raise RuntimeError(f"{out_gds.name}: text mismatch {exp_t['text']!r} vs {got_t['text']!r}")
        if got_t["layer"] != int(exp_t.get("layer", 10)) or got_t["texttype"] != int(exp_t.get("texttype", 0)):
            raise RuntimeError(f"{out_gds.name}: text layer/type mismatch {exp_t} vs {got_t}")
        if abs(got_t["x_um"] - float(exp_t["x_um"])) > 0.002 or abs(got_t["y_um"] - float(exp_t["y_um"])) > 0.002:
            raise RuntimeError(f"{out_gds.name}: text coords mismatch {exp_t} vs {got_t}")
    if abs(rb_units[0] - 1e-3) > 1e-12 or abs(rb_units[1] - 1e-9) > 1e-18:
        raise RuntimeError(f"{out_gds.name}: unexpected units {rb_units}")
    if len(rb_polys) != n_written:
        raise RuntimeError(f"{out_gds.name}: polygon count mismatch {n_written} vs {len(rb_polys)}")
    if sum(len(p.interiors) for p in rb_polys) != 0:
        raise RuntimeError(f"{out_gds.name}: read-back GDS has holes")
    max_verts = max(len(p.exterior.coords) for p in rb_polys)
    if max_verts > 4000:
        raise RuntimeError(f"{out_gds.name}: max_verts={max_verts} > 4000")
    rb_union = unary_union([p.buffer(0) if not p.is_valid else p for p in rb_polys])
    rb_area_diff = abs(rb_union.area - g.area)
    if rb_area_diff > max(0.05, 1e-3 * g.area):
        raise RuntimeError(f"{out_gds.name}: read-back area diff {rb_area_diff:.5f} um^2")
    info = {
        "path": str(out_gds.resolve()),
        "rel_path": None,
        "cell_name": rb_cell,
        "layer": 1,
        "datatype": 0,
        "units": list(rb_units),
        "polygon_count": len(rb_polys),
        "hole_polygons": 0,
        "max_vertices": int(max_verts),
        "bounds_um": [float(v) for v in rb_union.bounds],
        "area_um2": float(rb_union.area),
        "split_area_diff_um2": float(split_diff),
        "readback_area_diff_um2": float(rb_area_diff),
        "file_size_bytes": int(out_gds.stat().st_size),
    }
    if rb_texts:
        info["texts"] = rb_texts
    return info


def _export_8_slices(geom, out_dir: Path, slice_group: str, cell_prefix: str, simplify_um: float = 0.002) -> list[dict]:
    sdir = out_dir / "lumerical_slices" / slice_group
    sdir.mkdir(parents=True, exist_ok=True)
    dz_nm = ETCH_DEPTH_NM / float(N_SLICES)
    tan_v = math.tan(math.radians(SIDEWALL_VERT_DEG))
    slices = []
    for k in range(N_SLICES):
        z0_nm = k * dz_nm
        z1_nm = (k + 1) * dz_nm
        z_mid_nm = 0.5 * (z0_nm + z1_nm)
        flare_nm = (ETCH_DEPTH_NM - z_mid_nm) * tan_v
        flare_um = flare_nm * 1e-3
        gs = geom.buffer(flare_um, quad_segs=12).buffer(0)
        # Keep the slice bounds flat at exact x-ends of standalone/full-chip geometry!
        bx0, by0, bx1, by1 = geom.bounds
        gs = gs.intersection(box(bx0, by0 - flare_um - 0.1, bx1, by1 + flare_um + 0.1)).buffer(0)
        sp = sdir / f"slice_{k}.gds"
        meta = _export_single_gds(gs, sp, cell_name=f"{cell_prefix}_S{k}", simplify_um=simplify_um)
        meta["rel_path"] = str(sp.relative_to(out_dir))
        meta["slice_index"] = k
        meta["z0_nm"] = float(z0_nm)
        meta["z1_nm"] = float(z1_nm)
        meta["z_mid_nm"] = float(z_mid_nm)
        meta["flare_nm"] = float(flare_nm)
        slices.append(meta)
    # Verify monotonic area: bottom slice_0 > ... > top slice_7
    areas = [s["area_um2"] for s in slices]
    for k in range(N_SLICES - 1):
        if not (areas[k] > areas[k + 1]):
            raise RuntimeError(f"{slice_group}: non-monotonic slice areas at k={k}: {areas[k]:.4f} vs {areas[k+1]:.4f}")
    return slices


def _make_amzi_block_geom(
    up_pts: np.ndarray,
    lo_pts: np.ndarray,
    Lx_arm: float,
    c1_stitch,
    c2_stitch,
    port_len: float = PORT_EXT_UM,
):
    c1_t = translate(c1_stitch, xoff=0.5 * C1_LEN, yoff=0.0)
    x_arm0 = C1_LEN
    up = up_pts.copy(); up[:, 0] += x_arm0
    lo = lo_pts.copy(); lo[:, 0] += x_arm0
    up_ext = np.vstack([[x_arm0 - 0.08, PORT_DY], up, [x_arm0 + Lx_arm + 0.08, PORT_DY]])
    lo_ext = np.vstack([[x_arm0 - 0.08, -PORT_DY], lo, [x_arm0 + Lx_arm + 0.08, -PORT_DY]])
    arm_up = LineString(up_ext).buffer(WG_HW, cap_style="flat", join_style="round", quad_segs=16)
    arm_lo = LineString(lo_ext).buffer(WG_HW, cap_style="flat", join_style="round", quad_segs=16)
    c2_t = translate(c2_stitch, xoff=C1_LEN + Lx_arm + 0.5 * C2_LEN, yoff=0.0)
    L_core = C1_LEN + Lx_arm + C2_LEN
    stub_in = box(-port_len, -WG_HW, 0.08, WG_HW)
    stub_out_t = box(L_core - 0.08, PORT_DY - WG_HW, L_core + port_len, PORT_DY + WG_HW)
    stub_out_b = box(L_core - 0.08, -PORT_DY - WG_HW, L_core + port_len, -PORT_DY + WG_HW)
    core_geom = unary_union([c1_t, arm_up, arm_lo, c2_t]).buffer(0)
    full_geom = unary_union([stub_in, core_geom, stub_out_t, stub_out_b]).buffer(0)
    return core_geom, full_geom, L_core


def _plot_drc_comparison(out_png: Path, c1: dict, c2: dict) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 7.6), dpi=170)
    configs = [
        (c1, (1.10, 0.0, 1.4), "1x2 Zoom @ hole (x=+1.1 um)"),
        (c2, (10.35, 0.0, 1.8), "2x2 Zoom @ right end (x=+10.4 um)"),
    ]
    for row, (cd, (zx, zy, zw), ztitle) in enumerate(configs):
        sx, sy = cd["sx"], cd["sy"]
        ext = [-0.5 * sx, 0.5 * sx, -0.5 * sy, 0.5 * sy]
        r25 = np.repeat(np.repeat(cd["raw_50"], 2, axis=0), 2, axis=1)
        t25 = cd["rep_25"]
        diff = t25.astype(np.int8) - r25.astype(np.int8)

        axes[row, 0].imshow(r25.T, origin="lower", extent=ext, cmap="gray_r", vmin=0, vmax=1)
        axes[row, 0].set_title(
            f"{cd['name']} Raw (50 nm)\nL220 err={cd['raw_drc']['line_err_um2']:.4f} | G300 err={cd['raw_drc']['gap_err_um2']:.4f} um²",
            fontsize=8.6,
        )
        axes[row, 1].imshow(t25.T, origin="lower", extent=ext, cmap="gray_r", vmin=0, vmax=1)
        axes[row, 1].set_title(
            f"{cd['name']} Repaired ({cd['passes']} pass, Δ={cd['changed_area_pct']:.2f}%)\n"
            f"L220 err={cd['drc_220_300']['line_err_um2']:.5f} | G300 err={cd['drc_220_300']['gap_err_um2']:.5f} um²",
            fontsize=8.6,
        )
        rgb = np.ones((diff.shape[1], diff.shape[0], 3), dtype=np.float32)
        rgb[(r25 & t25).T] = [0.18, 0.25, 0.36]
        rgb[(diff > 0).T] = [0.85, 0.16, 0.16]
        rgb[(diff < 0).T] = [0.12, 0.45, 0.90]
        axes[row, 2].imshow(rgb, origin="lower", extent=ext)
        axes[row, 2].set_title("Diff (red=added LN, blue=removed LN)", fontsize=8.6)
        rect = plt.Rectangle((zx - 0.5 * zw, zy - 0.5 * zw), zw, zw, fill=False, edgecolor="#16a34a", lw=1.2)
        axes[row, 2].add_patch(rect)

        axes[row, 3].imshow(rgb, origin="lower", extent=ext)
        axes[row, 3].set_xlim(zx - 0.5 * zw, zx + 0.5 * zw)
        axes[row, 3].set_ylim(zy - 0.5 * zw, zy + 0.5 * zw)
        axes[row, 3].set_title(ztitle, fontsize=8.6)

        for c_i in range(4):
            axes[row, c_i].set_aspect("equal")
            axes[row, c_i].set_xlabel("x (um)", fontsize=8)
            if c_i == 0:
                axes[row, c_i].set_ylabel("y (um)", fontsize=8)
    fig.suptitle("Strict Continuous Top-Face 220/300 nm DRC Repair (70° Sidewall, 300/150 nm X-cut TFLN)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_png)
    plt.close(fig)


def _plot_gds_preview(out_png: Path, full_gds_path: Path, full_meta: dict, x_s1_right: float, x_s2_left: float, x_s1_c: float, x_s2_c: float) -> None:
    polys, _, cell = read_gds_polygons(full_gds_path)
    gds_texts = read_gds_texts(full_gds_path)
    fig = plt.figure(figsize=(14.5, 8.2), dpi=170)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])
    ax_full = fig.add_subplot(gs[0, :])
    ax_sb = fig.add_subplot(gs[1, 0])
    ax_c1 = fig.add_subplot(gs[1, 1])
    ax_c2 = fig.add_subplot(gs[1, 2])

    for ax in (ax_full, ax_sb, ax_c1, ax_c2):
        ax.set_facecolor("white")
        for poly in polys:
            ex, ey = poly.exterior.xy
            ax.fill(ex, ey, facecolor="#1f3b6e", edgecolor="#1f3b6e", linewidth=0.25, antialiased=True)
        ax.set_aspect("equal")

    minx, miny, maxx, maxy = full_meta["bounds_um"]
    text_ymax = max([maxy + 3.0] + [float(t["y_um"]) + 8.0 for t in gds_texts])
    ax_full.set_xlim(minx - 3.0, maxx + 3.0)
    ax_full.set_ylim(miny - 3.0, text_ymax)
    for t in gds_texts:
        ax_full.text(
            t["x_um"], t["y_um"], t["text"],
            color="#9333ea", fontsize=11.0, fontweight="bold",
            va="center", ha="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#faf5ff", edgecolor="#9333ea", lw=0.8),
        )
    for label, (px, py) in full_meta["ports"].items():
        ha = "right" if label == "IN" else "left"
        dx = -1.2 if label == "IN" else 1.2
        ax_full.text(px + dx, py, label, color="#b91c1c" if label != "IN" else "#0f766e", fontsize=7.5, fontweight="bold", va="center", ha=ha)
    ax_full.set_title(
        f"Full-Chip Top-Face GDSII Read-Back: {full_gds_path.name} ({cell}) | "
        f"{full_meta['polygon_count']} polys (0 holes), {maxx-minx:.1f}x{maxy-miny:.1f} um², dbu=1 nm",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_full.set_xlabel("x (um)"); ax_full.set_ylabel("y (um)")

    ax_sb.set_xlim(x_s1_right - 14.0, x_s2_left + 14.0)
    ax_sb.set_ylim(-10.0, 10.0)
    ax_sb.set_title("Stage 1 -> Stage 2A/2B Circular S-Bends (R >= 35 um)", fontsize=9.2, fontweight="bold")
    ax_sb.set_xlabel("x (um)"); ax_sb.set_ylabel("y (um)")

    ax_c1.set_xlim(x_s1_c - 7.5, x_s1_c + 7.5)
    ax_c1.set_ylim(-3.8, 3.8)
    ax_c1.set_title("Stage 1 Input 1x2 Coupler (DRC-repaired GDS)", fontsize=9.2, fontweight="bold")
    ax_c1.set_xlabel("x (um)")

    ax_c2.set_xlim(x_s2_c - 12.5, x_s2_c + 12.5)
    ax_c2.set_ylim(2.0, 10.0)
    ax_c2.set_title("Stage 2A Output 2x2 Coupler (DRC-repaired GDS)", fontsize=9.2, fontweight="bold")
    ax_c2.set_xlabel("x (um)")

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pipeline-dir", type=Path, default=DEFAULT_PIPELINE_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--r-bend", type=float, default=35.0)
    p.add_argument("--gap-stage", type=float, default=GAP_STAGE_UM)
    p.add_argument("--margin-nm", type=float, default=15.0)
    p.add_argument("--skip-slices", action="store_true")
    args = p.parse_args()

    t0 = time.perf_counter()
    pipe = args.pipeline_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = pipe / "stage3_hybrid_amzi_verify" / "cache"

    print("[drc] repairing 1x2 and 2x2 couplers (strict continuous Shapely 220/300 nm)...", flush=True)
    c1 = repair_coupler(
        "1x2",
        pipe / "stage1_coupler_1x2_res20" / "best_binary_verified.npz",
        C1_LEN, C1_H, [0.0], [PORT_DY, -PORT_DY],
        margin_nm=args.margin_nm,
    )
    c2 = repair_coupler(
        "2x2",
        pipe / "stage2_coupler_2x2_res20" / "best_binary_verified.npz",
        C2_LEN, C2_H, [PORT_DY, -PORT_DY], [PORT_DY, -PORT_DY],
        margin_nm=args.margin_nm,
    )
    for cd in (c1, c2):
        np.savez_compressed(out_dir / f"coupler_{cd['name']}_drc_repaired_50nm.npz", arr_0=(cd["rep_50"].astype(np.uint8) * 255)[None, :, :, None])
        np.savez_compressed(out_dir / f"coupler_{cd['name']}_drc_repaired_25nm.npz", arr_0=(cd["rep_25"].astype(np.uint8) * 255)[None, :, :, None])
        print(
            f"  [{cd['name']}] passes={cd['passes']} Δarea={cd['changed_area_pct']:.3f}% "
            f"raw(L={cd['raw_drc']['line_err_um2']:.5f},G={cd['raw_drc']['gap_err_um2']:.5f}) -> "
            f"rep(L={cd['drc_220_300']['line_err_um2']:.6f},G={cd['drc_220_300']['gap_err_um2']:.6f}) um² "
            f"holes={cd['drc_220_300']['enclosed_holes_top']}->{cd['drc_220_300']['enclosed_holes_70deg_bottom']}",
            flush=True,
        )
    if c2["bridge_info"]:
        print(f"  [2x2 bridge_info] {c2['bridge_info']}", flush=True)
    _plot_drc_comparison(out_dir / "drc_trim_comparison.png", c1, c2)

    # Load Pass 3 calibrated delay arms
    stage_data = {}
    for sname in ("stage1", "stage2a", "stage2b"):
        meta = json.loads((cache_dir / f"stage_{sname}.json").read_text(encoding="utf-8"))
        with np.load(cache_dir / f"stage_{sname}.npz") as z:
            up = np.asarray(z["upper_pts"], dtype=np.float64)
            lo = np.asarray(z["lower_pts"], dtype=np.float64)
        stage_data[sname] = {"meta": meta, "arm": meta["arm"], "upper_pts": up, "lower_pts": lo}

    # Build upright standalone AMZI block geometries (each with 5.0 um access waveguides)
    s1_core, s1_full, L1 = _make_amzi_block_geom(
        stage_data["stage1"]["upper_pts"], stage_data["stage1"]["lower_pts"],
        float(stage_data["stage1"]["arm"]["Lx_um"]), c1["geom_stitch"], c2["geom_stitch"], port_len=PORT_EXT_UM,
    )
    s2a_core, s2a_full, L2a = _make_amzi_block_geom(
        stage_data["stage2a"]["upper_pts"], stage_data["stage2a"]["lower_pts"],
        float(stage_data["stage2a"]["arm"]["Lx_um"]), c1["geom_stitch"], c2["geom_stitch"], port_len=PORT_EXT_UM,
    )
    s2b_core, s2b_full, L2b = _make_amzi_block_geom(
        stage_data["stage2b"]["upper_pts"], stage_data["stage2b"]["lower_pts"],
        float(stage_data["stage2b"]["arm"]["Lx_um"]), c1["geom_stitch"], c2["geom_stitch"], port_len=PORT_EXT_UM,
    )

    # Butterfly-symmetric full-chip assembly (Stage 2B mirrored vertically across y=0)
    x_s1_left = 0.0
    x_s1_right = L1
    x_s2_left = x_s1_right + args.gap_stage
    x_out_right = x_s2_left + max(L2a, L2b)
    x_in_edge = -PORT_EXT_UM
    x_out_edge = x_out_right + PORT_EXT_UM
    x_shift = -0.5 * (x_in_edge + x_out_edge)

    s1_g = translate(s1_core, xoff=x_s1_left + x_shift, yoff=0.0)
    s2a_g = translate(s2a_core, xoff=x_s2_left + x_shift, yoff=Y2A_IN_UM)
    s2b_mir = scale(s2b_core, yfact=-1.0, origin=(0.0, 0.0))
    s2b_g = translate(s2b_mir, xoff=x_s2_left + x_shift, yoff=Y2B_IN_UM)

    cb_top = _circular_sbend_curve(x_s1_right - 0.1 + x_shift, PORT_DY, x_s2_left + 0.1 + x_shift, Y2A_IN_UM, args.r_bend)
    cb_bot = _circular_sbend_curve(x_s1_right - 0.1 + x_shift, -PORT_DY, x_s2_left + 0.1 + x_shift, Y2B_IN_UM, args.r_bend)
    sb_top_g = LineString(cb_top).buffer(WG_HW, cap_style="flat", join_style="round", quad_segs=16)
    sb_bot_g = LineString(cb_bot).buffer(WG_HW, cap_style="flat", join_style="round", quad_segs=16)

    xg_in = x_in_edge + x_shift
    xg_out = x_out_edge + x_shift
    wg_in = box(xg_in, -WG_HW, x_s1_left + x_shift + 0.08, WG_HW)
    wg_p1 = box(x_s2_left + L2a + x_shift - 0.08, Y2A_IN_UM + PORT_DY - WG_HW, xg_out, Y2A_IN_UM + PORT_DY + WG_HW)
    wg_p3 = box(x_s2_left + L2a + x_shift - 0.08, Y2A_IN_UM - PORT_DY - WG_HW, xg_out, Y2A_IN_UM - PORT_DY + WG_HW)
    wg_p4 = box(x_s2_left + L2b + x_shift - 0.08, Y2B_IN_UM + PORT_DY - WG_HW, xg_out, Y2B_IN_UM + PORT_DY + WG_HW)
    wg_p2 = box(x_s2_left + L2b + x_shift - 0.08, Y2B_IN_UM - PORT_DY - WG_HW, xg_out, Y2B_IN_UM - PORT_DY + WG_HW)

    full_geom = unary_union([wg_in, s1_g, sb_top_g, sb_bot_g, s2a_g, s2b_g, wg_p1, wg_p3, wg_p4, wg_p2]).buffer(0)

    # Full-chip strict connectivity & DRC check
    full_ports = {
        "IN": (xg_in, 0.0),
        "P1_1530": (xg_out, Y2A_IN_UM + PORT_DY),
        "P3_1570": (xg_out, Y2A_IN_UM - PORT_DY),
        "P4_1590": (xg_out, Y2B_IN_UM + PORT_DY),
        "P2_1550": (xg_out, Y2B_IN_UM - PORT_DY),
    }
    full_polys_list = list(_iter_polygons(full_geom))
    if len(full_polys_list) != 1:
        raise RuntimeError(f"Full-chip geometry is disconnected: {len(full_polys_list)} solid components")
    for pname, (px, py) in full_ports.items():
        probe_x = px + 0.05 if pname == "IN" else px - 0.05
        if not full_geom.contains(Point(probe_x, py)):
            raise RuntimeError(f"Full-chip port {pname} at ({px:.2f}, {py:.2f}) not inside solid polygon")
    # Measure clear gap between Stage 2A and Stage 2B
    gap_2a_2b_um = float(s2a_g.distance(s2b_g))
    bx0, by0, bx1, by1 = full_geom.bounds
    full_clip = box(bx0, by0 - 2.0, bx1, by1 + 2.0)
    full_eval = box(bx0 + 0.5, by0 - 1.0, bx1 - 0.5, by1 + 1.0)
    full_drc = _strict_drc_metrics(full_geom, full_clip, full_eval, MIN_LINE_NM, MIN_GAP_NM, quad_segs=16)
    print(
        f"[full-chip] comps={full_drc['solid_components']} holes={full_drc['enclosed_holes_top']}->{full_drc['enclosed_holes_70deg_bottom']} "
        f"gap_2a_2b={gap_2a_2b_um:.2f}um L220_err={full_drc['line_err_um2']:.6f} G300_err={full_drc['gap_err_um2']:.6f} um²",
        flush=True,
    )

    # Export top-face GDS files
    gds_specs = [
        ("full_chip", full_geom, "wdm4_hybrid_amzi_top70_drc220_300.gds", "WDM4_HYBRID_AMZI_TOP70"),
        ("coupler_1x2", c1["geom_standalone"], "coupler_1x2_drc220_300_top.gds", "COUPLER_1X2_TOP70"),
        ("coupler_2x2", c2["geom_standalone"], "coupler_2x2_drc220_300_top.gds", "COUPLER_2X2_TOP70"),
        ("stage1", s1_full, "stage1_amzi_top70_drc220_300.gds", "AMZI_STAGE1_TOP70"),
        ("stage2a", s2a_full, "stage2a_amzi_top70_drc220_300.gds", "AMZI_STAGE2A_TOP70"),
        ("stage2b", s2b_full, "stage2b_amzi_top70_drc220_300.gds", "AMZI_STAGE2B_TOP70"),
    ]
    gds_meta = {}
    slice_meta = {}
    for key, geom, fname, cname in gds_specs:
        gpath = out_dir / fname
        gbx0, gby0, gbx1, gby1 = geom.bounds
        gcx = 0.5 * (gbx0 + gbx1)
        gy_lbl = gby1 + max(2.0, 0.08 * (gby1 - gby0))
        t_mag = 6.0 if key == "full_chip" else (1.5 if key.startswith("coupler") else 3.5)
        top_texts = [{"text": "Y-prop", "x_um": gcx, "y_um": gy_lbl, "layer": 10, "texttype": 0, "mag": t_mag}]
        gm = _export_single_gds(geom, gpath, cell_name=cname, simplify_um=0.002, texts=top_texts)
        gm["rel_path"] = fname
        gds_meta[key] = gm
        print(f"[gds] {fname}: {gm['polygon_count']} polys, {len(gm.get('texts', []))} text(L10/0), max_v={gm['max_vertices']}, area={gm['area_um2']:.3f} um², Δ={gm['readback_area_diff_um2']:.2e}", flush=True)
        if not args.skip_slices:
            slice_meta[key] = _export_8_slices(geom, out_dir, key, cname, simplify_um=0.002)
            print(f"  [slices:{key}] 8 slices ok (area {slice_meta[key][0]['area_um2']:.2f} -> {slice_meta[key][-1]['area_um2']:.2f} um²)", flush=True)

    # Preview plot from read-back full-chip GDS
    _plot_gds_preview(
        out_dir / "gds_preview.png",
        out_dir / "wdm4_hybrid_amzi_top70_drc220_300.gds",
        {**gds_meta["full_chip"], "ports": {k: list(v) for k, v in full_ports.items()}},
        x_s1_right + x_shift,
        x_s2_left + x_shift,
        x_s1_left + 0.5 * C1_LEN + x_shift,
        x_s2_left + L2a - 0.5 * C2_LEN + x_shift,
    )

    # Exact port maps for Lumerical scripts
    blocks_ports = {
        "coupler_1x2": {
            "x_left_core": -0.5 * C1_LEN, "x_right_core": 0.5 * C1_LEN,
            "x_in_src": -0.5 * C1_LEN - 2.0, "x_in_mon": -0.5 * C1_LEN - 1.0, "x_out_mon": 0.5 * C1_LEN + 1.0,
            "in_ys": [0.0], "out_ys": [PORT_DY, -PORT_DY], "out_labels": ["top", "bot"],
            "slab_y_span": C1_H + 3.0,
        },
        "coupler_2x2": {
            "x_left_core": -0.5 * C2_LEN, "x_right_core": 0.5 * C2_LEN,
            "x_in_src": -0.5 * C2_LEN - 2.0, "x_in_mon": -0.5 * C2_LEN - 1.0, "x_out_mon": 0.5 * C2_LEN + 1.0,
            "in_ys": [PORT_DY, -PORT_DY], "out_ys": [PORT_DY, -PORT_DY], "out_labels": ["bar", "cross"],
            "slab_y_span": C2_H + 3.0,
        },
        "stage1": {
            "x_left_core": 0.0, "x_right_core": L1,
            "x_in_src": -2.5, "x_in_mon": -1.2, "x_out_mon": L1 + 1.2,
            "in_ys": [0.0], "out_ys": [PORT_DY, -PORT_DY], "out_labels": ["top_1530_1570", "bot_1550_1590"],
            "dL_geom_um": float(stage_data["stage1"]["arm"]["dL_geom_um"]),
        },
        "stage2a": {
            "x_left_core": 0.0, "x_right_core": L2a,
            "x_in_src": -2.5, "x_in_mon": -1.2, "x_out_mon": L2a + 1.2,
            "in_ys": [0.0], "out_ys": [PORT_DY, -PORT_DY], "out_labels": ["P1_1530", "P3_1570"],
            "dL_geom_um": float(stage_data["stage2a"]["arm"]["dL_geom_um"]),
        },
        "stage2b": {
            "x_left_core": 0.0, "x_right_core": L2b,
            "x_in_src": -2.5, "x_in_mon": -1.2, "x_out_mon": L2b + 1.2,
            "in_ys": [0.0], "out_ys": [PORT_DY, -PORT_DY], "out_labels": ["P2_1550", "P4_1590"],
            "dL_geom_um": float(stage_data["stage2b"]["arm"]["dL_geom_um"]),
        },
    }

    meta_out = {
        "pipeline_dir": str(pipe),
        "reference_plane": "top (z = +150 nm)",
        "propagation_axis": "Y-prop",
        "text_annotation_layer": [10, 0],
        "platform": "tfln_xcut_300_150_wdm4_hybrid_amzi",
        "film_thickness_nm": FILM_THICKNESS_NM,
        "etch_depth_nm": ETCH_DEPTH_NM,
        "slab_thickness_nm": SLAB_THICKNESS_NM,
        "sidewall_from_horiz_deg": SIDEWALL_HORIZ_DEG,
        "wg_top_width_um": WG_W,
        "r_bend_um": float(args.r_bend),
        "gap_stage_um": float(args.gap_stage),
        "port_ext_um": PORT_EXT_UM,
        "n_slices": N_SLICES,
        "min_line_nm": MIN_LINE_NM,
        "min_gap_nm": MIN_GAP_NM,
        "gap_stage2a_2b_um": gap_2a_2b_um,
        "layout": {
            "x_shift_um": float(x_shift),
            "x_s1_left_um": float(x_s1_left + x_shift),
            "x_s1_right_um": float(x_s1_right + x_shift),
            "x_s2_left_um": float(x_s2_left + x_shift),
            "x_out_right_um": float(x_out_right + x_shift),
            "x_in_src_um": float(xg_in + 2.5),
            "x_in_mon_um": float(xg_in + 3.8),
            "x_out_mon_um": float(xg_out - 3.8),
            "y2a_in_um": Y2A_IN_UM,
            "y2b_in_um": Y2B_IN_UM,
            "stage2b_mirrored_y": True,
            "ports_um": {k: [float(v[0]), float(v[1])] for k, v in full_ports.items()},
        },
        "drc": {
            "coupler_1x2": {
                "passes": c1["passes"],
                "changed_area_pct": c1["changed_area_pct"],
                "raw": c1["raw_drc"],
                "repaired_220_300": c1["drc_220_300"],
                "repaired_230_310_margin": c1["drc_230_310"],
            },
            "coupler_2x2": {
                "passes": c2["passes"],
                "changed_area_pct": c2["changed_area_pct"],
                "raw": c2["raw_drc"],
                "repaired_220_300": c2["drc_220_300"],
                "repaired_230_310_margin": c2["drc_230_310"],
                "bridge_info": c2["bridge_info"],
            },
            "full_chip_220_300": full_drc,
        },
        "stages": {
            k: {
                "dL_geom_um": float(v["arm"]["dL_geom_um"]),
                "Lx_um": float(v["arm"]["Lx_um"]),
                "H_upper_um": float(v["arm"]["H_upper_um"]),
                "H_bow_um": float(v["arm"]["H_bow_um"]),
                "theta_deg": float(v["arm"]["theta_deg"]),
                "L_diag_um": float(v["arm"]["L_diag_um"]),
                "peak_top_wl_nm": float(v["meta"]["peak_top_wl_nm"]),
                "peak_bot_wl_nm": float(v["meta"]["peak_bot_wl_nm"]),
            }
            for k, v in stage_data.items()
        },
        "blocks_ports_um": blocks_ports,
        "gds_top": gds_meta,
        "lumerical_slices": slice_meta,
        "elapsed_s": float(time.perf_counter() - t0),
    }
    meta_path = out_dir / "wdm4_hybrid_amzi_top70_drc220_300_meta.json"
    meta_path.write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")
    print(f"[done] exported top-face GDS + 8-slice 70deg stacks -> {out_dir} ({meta_out['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
