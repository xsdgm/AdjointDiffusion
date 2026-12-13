#!/usr/bin/env python3
"""Create minimally edited, permanently connected WDM candidates."""

from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, label


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--widths", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def load_structure(path):
    with np.load(path) as data:
        raw = np.asarray(data[data.files[0]])
    raw = np.squeeze(raw)
    density = raw.astype(float)
    if np.issubdtype(raw.dtype, np.integer) or density.max(initial=0.0) > 1.0:
        density /= 255.0
    if density.shape != (64, 64):
        raise ValueError(f"Expected a 64x64 structure, got {density.shape}")
    return np.clip(np.nan_to_num(density, nan=0.5), 0.0, 1.0)


def port_masks(shape):
    nx, ny = shape
    y = -3.0 + (np.arange(ny) + 0.5) * (6.0 / ny)
    masks = {name: np.zeros(shape, dtype=bool) for name in ("input", "top", "bottom")}
    masks["input"][0, np.abs(y) <= 0.5] = True
    masks["top"][-1, np.abs(y - 1.5) <= 0.5] = True
    masks["bottom"][-1, np.abs(y + 1.5) <= 0.5] = True
    return masks


def component_touching(binary, terminal):
    components, _ = label(binary)
    ids = set(int(value) for value in components[terminal] if value > 0)
    return np.isin(components, list(ids)) if ids else terminal.copy()


def shortest_density_path(density, sources, targets):
    nx, ny = density.shape
    distance = np.full((nx, ny), np.inf)
    previous = np.full((nx, ny, 2), -1, dtype=np.int16)
    queue = []
    for x, y in np.argwhere(sources):
        distance[x, y] = 0.0
        heapq.heappush(queue, (0.0, int(x), int(y)))
    target = None
    neighbors = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 2 ** 0.5), (-1, 1, 2 ** 0.5),
        (1, -1, 2 ** 0.5), (1, 1, 2 ** 0.5),
    ]
    while queue:
        cost, x, y = heapq.heappop(queue)
        if cost != distance[x, y]:
            continue
        if targets[x, y]:
            target = (x, y)
            break
        for dx, dy, length in neighbors:
            xx, yy = x + dx, y + dy
            if not (0 <= xx < nx and 0 <= yy < ny):
                continue
            step = length * (0.05 + 8.0 * (1.0 - density[xx, yy]) ** 4)
            candidate = cost + step
            if candidate < distance[xx, yy]:
                distance[xx, yy] = candidate
                previous[xx, yy] = (x, y)
                heapq.heappush(queue, (candidate, xx, yy))
    if target is None:
        raise RuntimeError("No grid path found between WDM terminals")
    path = np.zeros_like(sources)
    cursor = target
    while cursor[0] >= 0:
        path[cursor] = True
        px, py = previous[cursor]
        if px < 0:
            break
        cursor = (int(px), int(py))
    return path, float(distance[target])


def disk(radius):
    coords = np.arange(-radius, radius + 1)
    xx, yy = np.meshgrid(coords, coords, indexing="ij")
    return xx * xx + yy * yy <= radius * radius


def connectivity(binary, terminals):
    components, count = label(binary)
    ids = {
        name: sorted(set(int(v) for v in components[terminal] if v > 0))
        for name, terminal in terminals.items()
    }
    return {
        "component_count": int(count),
        "terminal_component_ids": ids,
        "input_to_top": bool(set(ids["input"]) & set(ids["top"])),
        "input_to_bottom": bool(set(ids["input"]) & set(ids["bottom"])),
    }


def save_structure(path, array):
    gray = (np.clip(array, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    np.savez(path, gray[None, :, :, None])


def main():
    args = parse_args()
    if any(width < 1 for width in args.widths):
        raise ValueError("All skeleton widths must be positive")
    density = load_structure(args.structure)
    terminals = port_masks(density.shape)
    binary = density > args.threshold

    input_component = component_touching(binary, terminals["input"])
    top_component = component_touching(binary, terminals["top"])
    top_path, top_cost = shortest_density_path(density, input_component, top_component)
    joined_input = component_touching(binary | top_path, terminals["input"])
    bottom_component = component_touching(binary, terminals["bottom"])
    bottom_path, bottom_cost = shortest_density_path(
        density, joined_input, bottom_component
    )
    centerline = top_path | bottom_path

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": str(args.structure.resolve()),
        "threshold": float(args.threshold),
        "pixel_um": 6.0 / 64.0,
        "original": connectivity(binary, terminals),
        "path_cost": {"top": top_cost, "bottom": bottom_cost},
        "candidates": [],
    }
    for width in sorted(set(args.widths)):
        radius = max((int(width) - 1) // 2, 0)
        skeleton = binary_dilation(centerline, structure=disk(radius))
        if width % 2 == 0:
            skeleton |= np.roll(skeleton, 1, axis=1)
        edited = density.copy()
        edited[skeleton] = 1.0
        name = f"connected_w{width}px"
        structure_path = args.output_dir / f"{name}.npz"
        mask_path = args.output_dir / f"{name}_mask.npz"
        save_structure(structure_path, edited)
        np.savez(mask_path, mask=skeleton.astype(np.uint8))
        result = connectivity(edited > args.threshold, terminals)
        result.update({
            "width_px": int(width),
            "nominal_width_um": float(width * 6.0 / 64.0),
            "fixed_pixels": int(skeleton.sum()),
            "changed_pixels": int(np.count_nonzero(skeleton & (density < 1.0))),
            "structure": str(structure_path.resolve()),
            "mask": str(mask_path.resolve()),
        })
        if not result["input_to_top"] or not result["input_to_bottom"]:
            raise RuntimeError(f"Candidate {name} is not globally connected")
        summary["candidates"].append(result)
    (args.output_dir / "connectivity_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
