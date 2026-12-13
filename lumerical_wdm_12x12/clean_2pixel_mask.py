#!/usr/bin/env python3
"""Create a non-destructive two-pixel linewidth/spacing cleanup variant."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label
from skimage.morphology import (
    binary_closing,
    binary_opening,
    remove_small_holes,
    remove_small_objects,
)


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "best_structure_bin.npz"
OUTPUT = ROOT / "best_structure_bin_2pixel_cleaned.npz"
PITCH_NM = 12_000.0 / 128.0
SIDEWALL_BIAS_NM = 150.0 * np.tan(np.deg2rad(27.0))
FOOTPRINT = np.ones((2, 2), dtype=bool)


def component_stats(mask):
    labels, count = label(mask, np.ones((3, 3), dtype=int))
    sizes = np.bincount(labels.ravel())[1:]
    return {
        "count": int(count),
        "minimum_area_pixels": int(sizes.min()) if sizes.size else 0,
        "components_below_4_pixels": int(np.count_nonzero(sizes < 4)),
    }


def fixed_port_mask(n=128):
    centers = -6.0 + (np.arange(n) + 0.5) * (12.0 / n)
    fixed = np.zeros((n, n), dtype=bool)
    fixed[np.ix_(centers < -5.5, np.abs(centers) <= 0.5)] = True
    outputs = (np.abs(centers - 1.0) <= 0.5) | (np.abs(centers + 1.0) <= 0.5)
    fixed[np.ix_(centers > 5.5, outputs)] = True
    return fixed


def main():
    raw = np.squeeze(np.load(SOURCE)["arr_0"]).astype(float)
    original = raw > (0.5 if raw.max(initial=0.0) <= 1.0 else 127.5)
    fixed = fixed_port_mask(original.shape[0])
    original |= fixed

    cleaned = binary_closing(original, FOOTPRINT)
    cleaned = binary_opening(cleaned, FOOTPRINT)
    cleaned = remove_small_objects(cleaned, min_size=4, connectivity=2)
    cleaned = remove_small_holes(cleaned, area_threshold=4, connectivity=2)
    cleaned |= fixed

    # Audit the free design interior; fixed port pixels are intentionally restored last.
    opening_changed = int(np.count_nonzero(binary_opening(cleaned, FOOTPRINT) ^ cleaned))
    changed = original ^ cleaned
    np.savez_compressed(OUTPUT, arr_0=cleaned.astype(np.uint8) * 255)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=160)
    for ax, image, title, cmap in (
        (axes[0], original, "Original", "gray_r"),
        (axes[1], cleaned, "2-pixel cleaned", "gray_r"),
        (axes[2], changed, "Changed pixels", "magma"),
    ):
        ax.imshow(image.T, origin="lower", extent=(-6, 6, -6, 6), cmap=cmap)
        ax.set(title=title, xlabel="x (um)", ylabel="y (um)")
    fig.tight_layout()
    fig.savefig(ROOT / "2pixel_island_cleanup.png")
    plt.close(fig)

    report = {
        "source": str(SOURCE),
        "output": str(OUTPUT),
        "pitch_nm": PITCH_NM,
        "enforced_midplane_pixels": 2,
        "enforced_midplane_linewidth_nm": 2 * PITCH_NM,
        "nominal_top_linewidth_nm_after_63deg_sidewall": 2 * PITCH_NM - SIDEWALL_BIAS_NM,
        "changed_pixels": int(changed.sum()),
        "changed_fraction": float(changed.mean()),
        "original_ln_pixels": int(original.sum()),
        "cleaned_ln_pixels": int(cleaned.sum()),
        "opening_difference_pixels_after_cleanup": opening_changed,
        "ln_components": {"original": component_stats(original), "cleaned": component_stats(cleaned)},
        "air_components": {"original": component_stats(~original), "cleaned": component_stats(~cleaned)},
    }
    (ROOT / "2pixel_island_cleanup_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
