"""Shared utilities for baseline topology optimization algorithms (PBS, CIS, Waveguide)."""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation, label
from skimage.measure import euler_number
from skimage.measure import label as sklabel

DEFAULT_PLOT_PARAMS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "figure.figsize": (3.5, 3.5),
    "figure.dpi": 300,
    "figure.autolayout": True,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "axes.titlepad": 6,
    "axes.labelpad": 4,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "lines.markersize": 3,
    "font.size": 10,
}


def configure_matplotlib() -> None:
    plt.rcParams.update(DEFAULT_PLOT_PARAMS)


def load_initial_design(npz_path: Optional[str], sample_index: int, n: int) -> np.ndarray:
    if not npz_path:
        return 0.5 * np.ones(n, dtype=float)
    arr = np.load(npz_path)["arr_0"][sample_index, :, :, 0].astype("float32")
    if arr.max(initial=0.0) > 1.0:
        arr = arr / 255.0
    return arr.flatten().astype(float)


def save_binary_structure(
    flat_design: np.ndarray,
    out_dir: Path,
    file_name: str = "optimized_structure.npz",
    shape: tuple[int, int] = (64, 64),
) -> Path:
    binary = (flat_design.reshape(shape) > 0.5).astype(np.uint8) * 255
    packed = binary[np.newaxis, :, :, np.newaxis]
    out_path = out_dir / file_name
    np.savez(out_path, packed)
    return out_path


def delete_islands_with_size_1(array: np.ndarray) -> np.ndarray:
    """Remove all connected components of size 1 from a binary array."""
    labeled_array, num_features = label(array)
    islands_to_delete = [
        i for i in range(1, num_features + 1) if np.sum(labeled_array == i) == 1
    ]
    for island in islands_to_delete:
        array[labeled_array == island] = 0
    if array.ndim > 2:
        array = np.squeeze(array, axis=2)
    return array


def find_minimum_feature_size(array: np.ndarray):
    """Return (min_size, label_id, labeled_array) for connected components."""
    labeled_array, num_features = label(array)
    feature_sizes = [(i, int(np.sum(labeled_array == i))) for i in range(1, num_features + 1)]
    min_feature = min(feature_sizes, key=lambda x: x[1]) if feature_sizes else (0, 0)
    return min_feature[1], min_feature[0], labeled_array


def highlight_minimum_island(
    array: np.ndarray,
    min_label: int,
    labeled_array: np.ndarray,
    title: Optional[str] = None,
):
    coords = np.argwhere(labeled_array == min_label)
    if coords.size == 0:
        return array
    boundary_mask = np.zeros_like(array)
    boundary_mask[labeled_array == min_label] = 1
    boundary = binary_dilation(boundary_mask) - boundary_mask

    fig, ax = plt.subplots()
    ax.imshow(1 - array, cmap="gray")
    ax.imshow(boundary, cmap="Reds", alpha=0.5)
    if title:
        ax.set_title(title)
    for y, x in np.argwhere(boundary):
        ax.add_patch(
            plt.Rectangle((x - 0.5, y - 0.5), 1, 1, edgecolor="red", facecolor="red", linewidth=1)
        )
    return fig


def summarize_topology(binary_2d: np.ndarray, opt) -> dict:
    """Clean single-pixel islands/holes and report topology metrics + post-cleanup FOM."""
    island_deleted = delete_islands_with_size_1(binary_2d.copy())
    min_size_1, min_label_1, _ = find_minimum_feature_size(island_deleted)
    fom_island, _ = opt([island_deleted.flatten()])

    inverted_cleaned = delete_islands_with_size_1(1 - island_deleted.copy())
    cleaned = 1 - inverted_cleaned
    min_size_2, _, _ = find_minimum_feature_size(inverted_cleaned)

    euler_orig = int(euler_number(cleaned, connectivity=1))
    _, num_islands_1 = sklabel(island_deleted, connectivity=1, return_num=True)
    num_holes_1 = int(num_islands_1 - euler_orig)

    euler_inv = int(euler_number(inverted_cleaned, connectivity=1))
    _, num_islands_2 = sklabel(inverted_cleaned, connectivity=1, return_num=True)
    num_holes_2 = int(num_islands_2 - euler_inv)

    fom_cleaned, _ = opt([cleaned.flatten()])
    return {
        "min_feature_size_solid": int(min_size_1),
        "min_feature_label_solid": int(min_label_1),
        "min_feature_size_void": int(min_size_2),
        "num_islands": int(num_islands_1),
        "num_holes": num_holes_1,
        "num_void_islands": int(num_islands_2),
        "num_void_holes": num_holes_2,
        "fom_after_island_cleanup": float(np.real(np.asarray(fom_island).reshape(-1)[0])),
        "fom_after_hole_cleanup": float(np.real(np.asarray(fom_cleaned).reshape(-1)[0])),
    }
