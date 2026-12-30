#!/usr/bin/env python3
"""Export the zero-level-set top-face contour of ``phi`` to a clean, hole-free GDSII file.

Includes a dependency-free pure-Python GDSII stream writer and read-back verifier
(also uses ``gdstk`` if explicitly requested and installed).
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import contourpy
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import split, unary_union


def _float_to_gds_real(val: float) -> bytes:
    """Encode a Python float into IBM/Calma excess-64 base-16 8-byte GDSII real."""
    if val == 0.0:
        return b"\x00" * 8
    sign = 0x80 if val < 0.0 else 0x00
    x = abs(float(val))
    exp = 0
    while x >= 1.0:
        x /= 16.0
        exp += 1
    while x < 1.0 / 16.0:
        x *= 16.0
        exp -= 1
    mantissa = int(round(x * (1 << 56)))
    if mantissa >= (1 << 56):
        mantissa //= 16
        exp += 1
    biased_exp = exp + 64
    if not 0 <= biased_exp <= 127:
        raise OverflowError(f"GDSII exponent out of range for {val!r}")
    return bytes([sign | biased_exp]) + struct.pack(">Q", mantissa)[1:8]


def _gds_real_to_float(raw: bytes) -> float:
    b0 = raw[0]
    if b0 == 0 and raw[1:] == b"\x00" * 7:
        return 0.0
    sign = -1.0 if (b0 & 0x80) else 1.0
    exp = (b0 & 0x7F) - 64
    mantissa = int.from_bytes(raw[1:8], "big")
    return sign * (mantissa / float(1 << 56)) * (16.0 ** exp)


def _gds_record(rec_type: int, data_type: int, payload: bytes = b"") -> bytes:
    length = 4 + len(payload)
    if length > 65535:
        raise ValueError(f"GDSII record too large: {length} bytes")
    return struct.pack(">HBB", length, rec_type, data_type) + payload


def _gds_ascii(text: str) -> bytes:
    raw = text.encode("ascii")
    if len(raw) % 2 == 1:
        raw += b"\x00"
    return raw


def _gds_timestamp() -> bytes:
    t = time.localtime()
    vals = (t.tm_year, t.tm_mon, t.tm_mday, t.tm_hour, t.tm_min, t.tm_sec)
    return struct.pack(">12h", *(vals + vals))


def _iter_polygons(geom):
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    out = []
    for item in getattr(geom, "geoms", ()):
        out.extend(_iter_polygons(item))
    return out


def _split_polygon_holes(poly: Polygon, max_verts: int = 4000, _depth: int = 0) -> list[Polygon]:
    """Recursively cut polygons with holes or >max_verts into simple hole-free polygons."""
    if poly.is_empty or poly.area <= 1e-9:
        return []
    if not poly.is_valid:
        poly = poly.buffer(0)
        parts = _iter_polygons(poly)
        out = []
        for p in parts:
            out.extend(_split_polygon_holes(p, max_verts=max_verts, _depth=_depth + 1))
        return out

    has_holes = len(poly.interiors) > 0
    too_many_verts = len(poly.exterior.coords) > max_verts
    if not has_holes and not too_many_verts:
        return [poly]

    if _depth > 64:
        raise RuntimeError("Exceeded maximum recursion depth while splitting GDS polygon holes")

    minx, miny, maxx, maxy = poly.bounds
    pad = max(maxx - minx, maxy - miny, 1.0) + 1.0
    candidates = []
    if has_holes:
        hole = Polygon(poly.interiors[0])
        h_minx, h_miny, h_maxx, h_maxy = hole.bounds
        cx, cy = hole.centroid.x, hole.centroid.y
        candidates.extend([
            LineString([(cx, miny - pad), (cx, maxy + pad)]),
            LineString([(minx - pad, cy), (maxx + pad, cy)]),
            LineString([(0.5 * (h_minx + h_maxx), miny - pad), (0.5 * (h_minx + h_maxx), maxy + pad)]),
            LineString([(minx - pad, 0.5 * (h_miny + h_maxy)), (maxx + pad, 0.5 * (h_miny + h_maxy))]),
            LineString([(h_minx, miny - pad), (h_minx, maxy + pad)]),
            LineString([(h_maxx, miny - pad), (h_maxx, maxy + pad)]),
        ])
    else:
        mx, my = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
        if (maxx - minx) >= (maxy - miny):
            candidates.extend([
                LineString([(mx, miny - pad), (mx, maxy + pad)]),
                LineString([(minx - pad, my), (maxx + pad, my)]),
            ])
        else:
            candidates.extend([
                LineString([(minx - pad, my), (maxx + pad, my)]),
                LineString([(mx, miny - pad), (mx, maxy + pad)]),
            ])

    for cutter in candidates:
        pieces = _iter_polygons(split(poly, cutter))
        if len(pieces) >= 2:
            # Ensure split actually made progress (each piece strictly smaller than parent).
            if max(p.area for p in pieces) < poly.area - 1e-10:
                out = []
                for p in pieces:
                    out.extend(_split_polygon_holes(p, max_verts=max_verts, _depth=_depth + 1))
                return out

    raise RuntimeError(f"Failed to split polygon with {len(poly.interiors)} hole(s) at bounds {poly.bounds}")


def write_gds(
    polygons: list[Polygon],
    out_path: Path,
    cell_name: str = "WDM_1310_1550_TOP70",
    layer: int = 1,
    datatype: int = 0,
    user_unit_um: float = 1.0,
    dbu_nm: float = 1.0,
    texts: list[dict] | None = None,
) -> int:
    """Write simple hole-free polygons (in um) to a standard GDSII stream file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    unit_ratio = user_unit_um / (dbu_nm * 1e3)  # dbu in user units (default 1e-3)
    dbu_meters = dbu_nm * 1e-9                  # dbu in meters (default 1e-9)
    scale_to_dbu = (user_unit_um * 1000.0) / dbu_nm

    chunks = [
        _gds_record(0x00, 0x02, struct.pack(">H", 600)),   # HEADER v6
        _gds_record(0x01, 0x02, _gds_timestamp()),         # BGNLIB
        _gds_record(0x02, 0x06, _gds_ascii("WDM_LIB")),    # LIBNAME
        _gds_record(0x03, 0x05, _float_to_gds_real(unit_ratio) + _float_to_gds_real(dbu_meters)),
        _gds_record(0x05, 0x02, _gds_timestamp()),         # BGNSTR
        _gds_record(0x06, 0x06, _gds_ascii(cell_name)),    # STRNAME
    ]
    written = 0
    for poly in polygons:
        if poly.interiors:
            raise ValueError("write_gds expects hole-free simple polygons")
        coords = np.asarray(poly.exterior.coords, dtype=float)
        if len(coords) < 4:
            continue
        xy_dbu = np.rint(coords * scale_to_dbu).astype(np.int32)
        if not np.array_equal(xy_dbu[0], xy_dbu[-1]):
            xy_dbu = np.vstack([xy_dbu, xy_dbu[0]])
        if len(xy_dbu) > 8191:
            raise ValueError(f"Polygon exceeds GDSII XY limit: {len(xy_dbu)} vertices")
        xy_bytes = xy_dbu.astype(">i4").tobytes()
        chunks.extend([
            _gds_record(0x08, 0x00),                                # BOUNDARY
            _gds_record(0x0D, 0x02, struct.pack(">h", layer)),      # LAYER
            _gds_record(0x0E, 0x02, struct.pack(">h", datatype)),   # DATATYPE
            _gds_record(0x10, 0x03, xy_bytes),                      # XY
            _gds_record(0x11, 0x00),                                # ENDEL
        ])
        written += 1

    for t in (texts or ()):
        t_layer = int(t.get("layer", 10))
        t_type = int(t.get("texttype", 0))
        t_mag = float(t.get("mag", 1.0))
        tx_dbu = int(round(float(t["x_um"]) * scale_to_dbu))
        ty_dbu = int(round(float(t["y_um"]) * scale_to_dbu))
        chunks.extend([
            _gds_record(0x0C, 0x00),                                        # TEXT
            _gds_record(0x0D, 0x02, struct.pack(">h", t_layer)),            # LAYER
            _gds_record(0x16, 0x02, struct.pack(">h", t_type)),             # TEXTTYPE
            _gds_record(0x17, 0x01, struct.pack(">H", 0x0005)),             # PRESENTATION (middle-center)
            _gds_record(0x1A, 0x01, struct.pack(">H", 0)),                  # STRANS
            _gds_record(0x1B, 0x05, _float_to_gds_real(t_mag)),             # MAG
            _gds_record(0x10, 0x03, struct.pack(">2i", tx_dbu, ty_dbu)),    # XY
            _gds_record(0x19, 0x06, _gds_ascii(str(t["text"]))),            # STRING
            _gds_record(0x11, 0x00),                                        # ENDEL
        ])

    chunks.extend([
        _gds_record(0x07, 0x00),  # ENDSTR
        _gds_record(0x04, 0x00),  # ENDLIB
    ])
    out_path.write_bytes(b"".join(chunks))
    return written


def read_gds_polygons(gds_path: Path) -> tuple[list[Polygon], tuple[float, float], str]:
    """Read back polygons (in um), units (unit_ratio, dbu_m), and cell name from GDSII."""
    raw = Path(gds_path).read_bytes()
    pos = 0
    units = (0.0, 0.0)
    cell_name = ""
    polygons: list[Polygon] = []
    in_boundary = False
    cur_xy: np.ndarray | None = None

    while pos < len(raw):
        length, rec_type, data_type = struct.unpack(">HBB", raw[pos:pos + 4])
        if length < 4 or pos + length > len(raw):
            raise ValueError(f"Malformed GDSII record at offset {pos}")
        payload = raw[pos + 4:pos + length]
        pos += length
        if rec_type == 0x03:  # UNITS
            units = (_gds_real_to_float(payload[:8]), _gds_real_to_float(payload[8:16]))
        elif rec_type == 0x06:  # STRNAME
            cell_name = payload.rstrip(b"\x00").decode("ascii")
        elif rec_type == 0x08:  # BOUNDARY
            in_boundary = True
            cur_xy = None
        elif rec_type == 0x10 and in_boundary:  # XY
            arr = np.frombuffer(payload, dtype=">i4").reshape(-1, 2).astype(float)
            dbu_um = units[1] * 1e6
            cur_xy = arr * dbu_um
        elif rec_type == 0x11 and in_boundary:  # ENDEL
            if cur_xy is not None and len(cur_xy) >= 4:
                poly = Polygon(cur_xy)
                polygons.append(poly)
            in_boundary = False
            cur_xy = None
        elif rec_type == 0x04:  # ENDLIB
            break

    return polygons, units, cell_name


def read_gds_texts(gds_path: Path) -> list[dict]:
    """Read back TEXT elements (coordinates in um) from a GDSII stream file."""
    raw = Path(gds_path).read_bytes()
    pos = 0
    units = (0.0, 0.0)
    texts: list[dict] = []
    in_text = False
    cur: dict | None = None

    while pos < len(raw):
        length, rec_type, data_type = struct.unpack(">HBB", raw[pos:pos + 4])
        if length < 4 or pos + length > len(raw):
            raise ValueError(f"Malformed GDSII record at offset {pos}")
        payload = raw[pos + 4:pos + length]
        pos += length
        if rec_type == 0x03:  # UNITS
            units = (_gds_real_to_float(payload[:8]), _gds_real_to_float(payload[8:16]))
        elif rec_type == 0x0C:  # TEXT
            in_text = True
            cur = {"text": "", "x_um": 0.0, "y_um": 0.0, "layer": 0, "texttype": 0, "mag": 1.0}
        elif rec_type == 0x0D and in_text and cur is not None:  # LAYER
            cur["layer"] = int(struct.unpack(">h", payload[:2])[0])
        elif rec_type == 0x16 and in_text and cur is not None:  # TEXTTYPE
            cur["texttype"] = int(struct.unpack(">h", payload[:2])[0])
        elif rec_type == 0x1B and in_text and cur is not None:  # MAG
            cur["mag"] = float(_gds_real_to_float(payload[:8]))
        elif rec_type == 0x10 and in_text and cur is not None:  # XY
            tx_dbu, ty_dbu = struct.unpack(">2i", payload[:8])
            dbu_um = units[1] * 1e6
            cur["x_um"] = float(tx_dbu * dbu_um)
            cur["y_um"] = float(ty_dbu * dbu_um)
        elif rec_type == 0x19 and in_text and cur is not None:  # STRING
            cur["text"] = payload.rstrip(b"\x00").decode("ascii")
        elif rec_type == 0x11 and in_text:  # ENDEL
            if cur is not None:
                texts.append(cur)
            in_text = False
            cur = None
        elif rec_type == 0x04:  # ENDLIB
            break

    return texts


def _extract_phi_polygons(
    phi: np.ndarray,
    pitch_um: float,
    design_size_x_um: float = 12.0,
    design_size_y_um: float = 12.0,
    port_length_um: float = 5.0,
    port_width_um: float = 1.0,
    port_offset_y_um: float = 1.0,
    port_lead_in_um: float = 0.5,
    simplify_um: float = 0.001,
) -> tuple[list[Polygon], object]:
    nx, ny = phi.shape
    xs = (-0.5 * nx + np.arange(nx) + 0.5) * pitch_um
    ys = (-0.5 * ny + np.arange(ny) + 0.5) * pitch_um
    cg = contourpy.contour_generator(
        x=xs,
        y=ys,
        z=np.asarray(phi, dtype=float).T,
        fill_type=contourpy.FillType.ChunkCombinedOffsetOffset,
    )
    filled = cg.filled(0.0, 1e9)
    raw_polys = []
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
                raw_polys.append(p)
    if not raw_polys:
        raise ValueError("No phi>=0 polygons found")

    hx, hy = 0.5 * design_size_x_um, 0.5 * design_size_y_um
    hw = 0.5 * port_width_um
    core_box = box(-hx, -hy, hx, hy)
    core_geom = unary_union(raw_polys).intersection(core_box)
    ports = [
        box(-hx - port_length_um, -hw, -hx + port_lead_in_um, hw),
        box(hx - port_lead_in_um, port_offset_y_um - hw, hx + port_length_um, port_offset_y_um + hw),
        box(hx - port_lead_in_um, -port_offset_y_um - hw, hx + port_length_um, -port_offset_y_um + hw),
    ]
    merged = core_geom.union(unary_union(ports))
    if simplify_um > 0:
        merged = merged.simplify(simplify_um, preserve_topology=True)
    if not merged.is_valid:
        merged = merged.buffer(0)

    simple_polys = []
    for poly in _iter_polygons(merged):
        simple_polys.extend(_split_polygon_holes(poly, max_verts=4000))
    return simple_polys, merged


def export_levelset_gds(
    npz_path: Path,
    out_gds: Path,
    preview_png: Path | None = None,
    cell_name: str = "WDM_1310_1550_TOP70",
    layer: int = 1,
    datatype: int = 0,
    design_size_x_um: float = 12.0,
    design_size_y_um: float = 12.0,
    port_length_um: float = 5.0,
    port_width_um: float = 1.0,
    port_offset_y_um: float = 1.0,
    simplify_um: float = 0.001,
) -> dict:
    with np.load(npz_path) as data:
        if "phi" not in data.files:
            raise ValueError(f"{npz_path} does not contain a 'phi' level-set array")
        phi = np.asarray(data["phi"], dtype=float)
        if "pitch_um" in data.files:
            pitch_um = float(np.asarray(data["pitch_um"]).reshape(-1)[0])
        else:
            pitch_um = design_size_x_um / max(phi.shape[0] - 2, 1)

    simple_polys, merged = _extract_phi_polygons(
        phi,
        pitch_um=pitch_um,
        design_size_x_um=design_size_x_um,
        design_size_y_um=design_size_y_um,
        port_length_um=port_length_um,
        port_width_um=port_width_um,
        port_offset_y_um=port_offset_y_um,
        simplify_um=simplify_um,
    )
    split_area = sum(p.area for p in simple_polys)
    area_diff_split = abs(split_area - merged.area)
    if area_diff_split > 1e-5:
        raise RuntimeError(f"Hole-splitting area mismatch: {area_diff_split:.3e} um^2")

    n_written = write_gds(
        simple_polys,
        out_gds,
        cell_name=cell_name,
        layer=layer,
        datatype=datatype,
    )

    # Read-back verification from the written binary GDSII file.
    rb_polys, rb_units, rb_cell = read_gds_polygons(out_gds)
    rb_union = unary_union([p.buffer(0) if not p.is_valid else p for p in rb_polys])
    area_diff_rb = abs(rb_union.area - merged.area)
    if abs(rb_units[0] - 1e-3) > 1e-12 or abs(rb_units[1] - 1e-9) > 1e-18:
        raise RuntimeError(f"Unexpected GDSII units on read-back: {rb_units}")
    if len(rb_polys) != n_written:
        raise RuntimeError(f"GDSII polygon count mismatch: wrote {n_written}, read {len(rb_polys)}")
    if area_diff_rb > 0.05:
        raise RuntimeError(f"GDSII read-back area mismatch after 1 nm quantization: {area_diff_rb:.5f} um^2")

    if preview_png is not None:
        preview_png = Path(preview_png)
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=180)
        ax.set_facecolor("white")
        for poly in rb_polys:
            ex, ey = poly.exterior.xy
            ax.fill(ex, ey, facecolor="#1f3b6e", edgecolor="#1f3b6e", linewidth=0.25)
        hx, hy = 0.5 * design_size_x_um, 0.5 * design_size_y_um
        ax.plot([-hx, hx, hx, -hx, -hx], [-hy, -hy, hy, hy, -hy],
                color="#e04f33", linestyle="--", linewidth=1.0, label="12x12 um design region")
        ax.text(-hx - port_length_um + 0.4, 0.0, "IN\n(TE0)", color="white",
                fontsize=7.5, fontweight="bold", va="center")
        ax.text(hx + 0.6, port_offset_y_um, "1550 nm", color="white",
                fontsize=7.5, fontweight="bold", va="center")
        ax.text(hx + 0.6, -port_offset_y_um, "1310 nm", color="white",
                fontsize=7.5, fontweight="bold", va="center")
        minx, miny, maxx, maxy = rb_union.bounds
        ax.set(
            xlabel="x (um)",
            ylabel="y (um)",
            xlim=(minx - 0.5, maxx + 0.5),
            ylim=(miny - 0.8, maxy + 0.8),
            title=(
                f"GDSII read-back preview: {out_gds.name} ({rb_cell})\n"
                f"polygons={len(rb_polys)} (hole-free), area={rb_union.area:.4f} um², "
                f"Δarea={area_diff_rb:.2e} um², dbu=1 nm"
            ),
        )
        ax.set_aspect("equal")
        ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(preview_png)
        plt.close(fig)

    return {
        "input_npz": str(Path(npz_path).resolve()),
        "output_gds": str(Path(out_gds).resolve()),
        "cell_name": rb_cell,
        "layer": layer,
        "datatype": datatype,
        "units": list(rb_units),
        "polygon_count": len(rb_polys),
        "max_vertices_per_polygon": max(len(p.exterior.coords) for p in rb_polys),
        "bounds_um": list(rb_union.bounds),
        "merged_area_um2": float(merged.area),
        "split_area_um2": float(split_area),
        "readback_area_um2": float(rb_union.area),
        "split_area_diff_um2": float(area_diff_split),
        "readback_area_diff_um2": float(area_diff_rb),
        "file_size_bytes": Path(out_gds).stat().st_size,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--preview", type=Path, default=None)
    p.add_argument("--cell-name", default="WDM_1310_1550_TOP70")
    p.add_argument("--layer", type=int, default=1)
    p.add_argument("--datatype", type=int, default=0)
    p.add_argument("--design-size-x-um", type=float, default=12.0)
    p.add_argument("--design-size-y-um", type=float, default=12.0)
    p.add_argument("--port-length-um", type=float, default=5.0)
    p.add_argument("--port-width-um", type=float, default=1.0)
    p.add_argument("--port-offset-y-um", type=float, default=1.0)
    p.add_argument("--simplify-um", type=float, default=0.001)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    summary = export_levelset_gds(
        npz_path=args.npz,
        out_gds=args.out,
        preview_png=args.preview,
        cell_name=args.cell_name,
        layer=args.layer,
        datatype=args.datatype,
        design_size_x_um=args.design_size_x_um,
        design_size_y_um=args.design_size_y_um,
        port_length_um=args.port_length_um,
        port_width_um=args.port_width_um,
        port_offset_y_um=args.port_offset_y_um,
        simplify_um=args.simplify_um,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
