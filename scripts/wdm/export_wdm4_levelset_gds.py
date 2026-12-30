#!/usr/bin/env python3
"""Export a hole-free GDSII layout and 25 nm 220/300 nm DRC report for 64x36 um 4-ch WDM."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import contourpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
from scripts.wdm.prepare_wdm4_top70_drc import (
    _audit_mask_25nm,
    _port_boxes,
    _rasterize_shapely_bool,
)

DEFAULT_PLATFORM = "tfln_xcut_300_150_wdm4_64x36_3d"


def _extract_sdf_geom(sdf_50nm_um: np.ndarray, size_x: float, size_y: float):
    nx_s, ny_s = sdf_50nm_um.shape
    dx = size_x / float(nx_s)
    dy = size_y / float(ny_s)
    # Pad by 1 pixel repeating x edges so access waveguides close smoothly; 0 along y.
    arr = np.pad(sdf_50nm_um, ((1, 1), (1, 1)), mode="constant", constant_values=-1.0)
    arr[0, 1:-1] = sdf_50nm_um[0, :]
    arr[-1, 1:-1] = sdf_50nm_um[-1, :]
    xs = -0.5 * size_x + (np.arange(nx_s + 2) - 0.5) * dx
    ys = -0.5 * size_y + (np.arange(ny_s + 2) - 0.5) * dy

    cg = contourpy.contour_generator(
        x=xs,
        y=ys,
        z=arr.T,
        fill_type=contourpy.FillType.ChunkCombinedOffsetOffset,
    )
    filled = cg.filled(0.0, 1e9)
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
        raise ValueError("Contour extraction at level=0.0 produced no valid polygons")
    merged = unary_union(polys)
    if not merged.is_valid:
        merged = merged.buffer(0)
    return merged


def export_wdm4_gds(
    npz_path: Path,
    out_dir: Path,
    platform: str = DEFAULT_PLATFORM,
    cell_name: str = "WDM4_64X36_TOP70_OPT",
    gds_name: str = "wdm4_64x36_top70_drc220_300_optimized.gds",
    port_length_um: float = 5.0,
    min_line_nm: float = 220.0,
    min_gap_nm: float = 300.0,
    simplify_um: float = 0.002,
) -> dict:
    cfg = get_pbs_platform_config(platform)
    size_x, size_y = b.get_design_size_xy_um(cfg)
    hx, hy = 0.5 * size_x, 0.5 * size_y
    core_box = box(-hx, -hy, hx, hy)
    inner_box = box(-hx + 0.25, -hy + 0.25, hx - 0.25, hy - 0.25)

    with np.load(npz_path) as data:
        if "sdf_50nm_um" not in data.files:
            raise KeyError(f"Missing 'sdf_50nm_um' in {npz_path} (keys={data.files})")
        sdf_50 = np.asarray(data["sdf_50nm_um"], dtype=np.float64)

    geom_core = _extract_sdf_geom(sdf_50, size_x, size_y).intersection(core_box)
    geom_core = geom_core.union(_port_boxes(cfg, size_x, ext_out_um=0.0, include_lead_in=True)).intersection(core_box)
    if not geom_core.is_valid:
        geom_core = geom_core.buffer(0)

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

    nx4, ny4 = cfg.grid_nx * 4, cfg.grid_ny * 4
    mask_25 = _rasterize_shapely_bool(geom_core, size_x, size_y, nx4, ny4)
    etch_nm = float(cfg.etch_depth_um) * 1000.0
    sw_deg_horiz = 90.0 - float(cfg.sidewall_angle_deg)
    audit_25 = _audit_mask_25nm(mask_25, 25.0, min_line_nm, min_gap_nm, etch_nm, sw_deg_horiz)

    ports_ext = _port_boxes(cfg, size_x, ext_out_um=port_length_um, include_lead_in=True)
    merged = geom_core.union(ports_ext)
    if simplify_um > 0.0:
        merged = merged.simplify(simplify_um, preserve_topology=True)
    if not merged.is_valid:
        merged = merged.buffer(0)

    simple_polys = []
    for poly in _iter_polygons(merged):
        simple_polys.extend(_split_polygon_holes(poly, max_verts=4000))
    if sum(len(p.interiors) for p in simple_polys) != 0:
        raise RuntimeError("Found hole polygons after hole splitting")
    split_area_diff = abs(sum(p.area for p in simple_polys) - merged.area)
    if split_area_diff > 1e-4:
        raise RuntimeError(f"Hole-splitting area mismatch: {split_area_diff:.3e} um^2")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_gds = out_dir / gds_name
    out_png = out_dir / "gds_preview.png"
    out_json = out_dir / "drc_report.json"

    n_written = write_gds(simple_polys, out_gds, cell_name=cell_name, layer=1, datatype=0)
    rb_polys, rb_units, rb_cell = read_gds_polygons(out_gds)
    if abs(rb_units[0] - 1e-3) > 1e-12 or abs(rb_units[1] - 1e-9) > 1e-18:
        raise RuntimeError(f"Unexpected GDSII units: {rb_units}")
    if len(rb_polys) != n_written:
        raise RuntimeError(f"GDS polygon count mismatch: wrote {n_written}, read {len(rb_polys)}")
    if sum(len(p.interiors) for p in rb_polys) != 0:
        raise RuntimeError("Read-back GDS contains hole polygons")
    max_verts = max(len(p.exterior.coords) for p in rb_polys)
    if max_verts > 8000:
        raise RuntimeError(f"Read-back polygon vertex count too large: {max_verts}")
    rb_union = unary_union([p.buffer(0) if not p.is_valid else p for p in rb_polys])
    rb_area_diff = abs(rb_union.area - merged.area)
    rb_area_rel_diff = rb_area_diff / max(float(merged.area), 1e-12)
    area_tol = max(0.05, 1e-4 * float(merged.area))
    if rb_area_diff > area_tol:
        raise RuntimeError(
            f"GDS read-back area error too large: {rb_area_diff:.5f} um^2 "
            f"(rel={rb_area_rel_diff:.2e}, tol={area_tol:.5f} um^2)"
        )

    fig, ax = plt.subplots(figsize=(12.4, 7.2), dpi=170)
    ax.set_facecolor("white")
    for poly in rb_polys:
        ex, ey = poly.exterior.xy
        ax.fill(ex, ey, facecolor="#1f3b6e", edgecolor="#1f3b6e", linewidth=0.35, antialiased=False)
    ax.plot([-hx, hx, hx, -hx, -hx], [-hy, -hy, hy, hy, -hy],
            color="#e04f33", linestyle="--", linewidth=1.0, label="64x36 um design region")
    ax.text(-hx - port_length_um + 0.5, 0.0, "IN\n(TE0)", color="white",
            fontsize=7.0, fontweight="bold", va="center", ha="left")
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

    report = {
        "input_npz": str(Path(npz_path).resolve()),
        "platform": platform,
        "min_line_nm": float(min_line_nm),
        "min_gap_nm": float(min_gap_nm),
        "sidewall_from_horiz_deg": float(sw_deg_horiz),
        "etch_depth_nm": float(etch_nm),
        "continuous_shapely_drc_inner_box": {
            "inner_box_um": [-hx + 0.25, -hy + 0.25, hx - 0.25, hy - 0.25],
            "interior_line_220nm_err_um2": line_err_um2,
            "interior_gap_300nm_err_um2": gap_err_um2,
        },
        "audit_25nm": audit_25,
        "gds": {
            "output_gds": str(out_gds.resolve()),
            "preview_png": str(out_png.resolve()),
            "cell_name": rb_cell,
            "layer": 1,
            "datatype": 0,
            "units": list(rb_units),
            "polygon_count": len(rb_polys),
            "hole_polygons": 0,
            "max_vertices_per_polygon": int(max_verts),
            "bounds_um": [float(v) for v in rb_union.bounds],
            "merged_area_um2": float(merged.area),
            "split_area_diff_um2": float(split_area_diff),
            "readback_area_um2": float(rb_union.area),
            "readback_area_diff_um2": float(rb_area_diff),
            "readback_area_rel_diff": float(rb_area_rel_diff),
            "file_size_bytes": int(out_gds.stat().st_size),
        },
    }
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--platform", default=DEFAULT_PLATFORM)
    p.add_argument("--cell-name", default="WDM4_64X36_TOP70_OPT")
    p.add_argument("--gds-name", default="wdm4_64x36_top70_drc220_300_optimized.gds")
    p.add_argument("--port-length-um", type=float, default=5.0)
    p.add_argument("--min-line-nm", type=float, default=220.0)
    p.add_argument("--min-gap-nm", type=float, default=300.0)
    p.add_argument("--simplify-um", type=float, default=0.002)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rep = export_wdm4_gds(
        npz_path=args.npz,
        out_dir=args.out_dir,
        platform=args.platform,
        cell_name=args.cell_name,
        gds_name=args.gds_name,
        port_length_um=args.port_length_um,
        min_line_nm=args.min_line_nm,
        min_gap_nm=args.min_gap_nm,
        simplify_um=args.simplify_um,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
