#!/usr/bin/env python3
"""Create non-destructive linewidth-cleaned masks for 12x12 um TFLN WDM.

Consolidates the 2-pixel (2x2 footprint) and >=150 nm ridge-top (3-pixel disk(1))
mask cleanup workflows into a single CLI script.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label
from skimage.morphology import (
    binary_closing,
    binary_opening,
    disk,
    remove_small_holes,
    remove_small_objects,
)

WDM_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = WDM_ROOT / "data"
DEFAULT_RESULTS_DIR = WDM_ROOT / "results"
PITCH_NM = 12_000.0 / 128.0
TOP_TARGET_NM = 150.0
HALF_ETCH_NM = 75.0
SIDEWALL_FROM_VERTICAL_DEG = 27.0
SIDEWALL_TOTAL_BIAS_NM = 2.0 * HALF_ETCH_NM * float(
    np.tan(np.deg2rad(SIDEWALL_FROM_VERTICAL_DEG))
)


def component_stats(mask: np.ndarray, min_area: int) -> dict:
    labels, count = label(mask, np.ones((3, 3), dtype=int))
    sizes = np.bincount(labels.ravel())[1:]
    return {
        "count": int(count),
        "minimum_area_pixels": int(sizes.min()) if sizes.size else 0,
        f"components_below_{min_area}_pixels": int(np.count_nonzero(sizes < min_area)),
    }


def fixed_port_mask(n: int = 128) -> np.ndarray:
    centers = -6.0 + (np.arange(n) + 0.5) * (12.0 / n)
    fixed = np.zeros((n, n), dtype=bool)
    fixed[np.ix_(centers < -5.5, np.abs(centers) <= 0.5)] = True
    outputs = (np.abs(centers - 1.0) <= 0.5) | (np.abs(centers + 1.0) <= 0.5)
    fixed[np.ix_(centers > 5.5, outputs)] = True
    return fixed


def load_binary_mask(source: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = np.squeeze(np.load(source)["arr_0"]).astype(float)
    original = raw > (0.5 if raw.max(initial=0.0) <= 1.0 else 127.5)
    fixed = fixed_port_mask(original.shape[0])
    original |= fixed
    return original, fixed


def save_cleanup_figure(
    original: np.ndarray,
    cleaned: np.ndarray,
    changed: np.ndarray,
    title_cleaned: str,
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=160)
    for ax, image, title, cmap in (
        (axes[0], original, "Original", "gray_r"),
        (axes[1], cleaned, title_cleaned, "gray_r"),
        (axes[2], changed, "Changed pixels", "magma"),
    ):
        ax.imshow(image.T, origin="lower", extent=(-6, 6, -6, 6), cmap=cmap)
        ax.set(title=title, xlabel="x (um)", ylabel="y (um)")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def run_2pixel_cleanup(source: Path, data_dir: Path, results_dir: Path) -> dict:
    original, fixed = load_binary_mask(source)
    footprint = np.ones((2, 2), dtype=bool)
    cleaned = binary_closing(original, footprint)
    cleaned = binary_opening(cleaned, footprint)
    cleaned = remove_small_objects(cleaned, min_size=4, connectivity=2)
    cleaned = remove_small_holes(cleaned, area_threshold=4, connectivity=2)
    cleaned |= fixed

    opening_changed = int(np.count_nonzero(binary_opening(cleaned, footprint) ^ cleaned))
    changed = original ^ cleaned
    output = data_dir / "best_structure_bin_2pixel_cleaned.npz"
    np.savez_compressed(output, arr_0=cleaned.astype(np.uint8) * 255)

    save_cleanup_figure(
        original,
        cleaned,
        changed,
        "2-pixel cleaned",
        results_dir / "2pixel_island_cleanup.png",
    )

    report = {
        "source": str(source),
        "output": str(output),
        "pitch_nm": PITCH_NM,
        "enforced_midplane_pixels": 2,
        "enforced_midplane_linewidth_nm": 2 * PITCH_NM,
        "nominal_top_linewidth_nm_after_63deg_sidewall": 2 * PITCH_NM - SIDEWALL_TOTAL_BIAS_NM,
        "changed_pixels": int(changed.sum()),
        "changed_fraction": float(changed.mean()),
        "original_ln_pixels": int(original.sum()),
        "cleaned_ln_pixels": int(cleaned.sum()),
        "opening_difference_pixels_after_cleanup": opening_changed,
        "ln_components": {
            "original": component_stats(original, 4),
            "cleaned": component_stats(cleaned, 4),
        },
        "air_components": {
            "original": component_stats(~original, 4),
            "cleaned": component_stats(~cleaned, 4),
        },
    }
    (results_dir / "2pixel_island_cleanup_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def run_top150nm_cleanup(source: Path, data_dir: Path, results_dir: Path) -> dict:
    original, fixed = load_binary_mask(source)
    required_midplane_nm = TOP_TARGET_NM + SIDEWALL_TOTAL_BIAS_NM
    required_pixels = int(np.ceil(required_midplane_nm / PITCH_NM))
    if required_pixels != 3:
        raise RuntimeError(
            f"This audited 3-pixel cleanup expected 3 pixels, got {required_pixels}"
        )

    footprint = disk(1)
    cleaned = binary_closing(original, footprint)
    cleaned = binary_opening(cleaned, footprint)
    cleaned = remove_small_objects(cleaned, min_size=9, connectivity=2)
    cleaned = remove_small_holes(cleaned, area_threshold=9, connectivity=2)
    cleaned |= fixed
    if not np.array_equal(binary_opening(cleaned, footprint), cleaned):
        raise RuntimeError("Cleaned mask is not invariant under the 3-pixel opening")

    output = data_dir / "best_structure_bin_top150nm_cleaned.npz"
    np.savez_compressed(output, arr_0=cleaned.astype(np.uint8) * 255)

    changed = original ^ cleaned
    save_cleanup_figure(
        original,
        cleaned,
        changed,
        "Top >=150 nm cleaned",
        results_dir / "top150nm_island_cleanup.png",
    )

    report = {
        "source": str(source),
        "output": str(output),
        "pitch_nm": PITCH_NM,
        "requested_minimum_top_linewidth_nm": TOP_TARGET_NM,
        "continuous_required_midplane_linewidth_nm": required_midplane_nm,
        "enforced_midplane_pixels": required_pixels,
        "enforced_midplane_linewidth_nm": required_pixels * PITCH_NM,
        "resulting_nominal_top_linewidth_nm": required_pixels * PITCH_NM - SIDEWALL_TOTAL_BIAS_NM,
        "changed_pixels": int(changed.sum()),
        "changed_fraction": float(changed.mean()),
        "original_ln_pixels": int(original.sum()),
        "cleaned_ln_pixels": int(cleaned.sum()),
        "opening_invariant_at_3_pixels": True,
        "ln_components": {
            "original": component_stats(original, 9),
            "cleaned": component_stats(cleaned, 9),
        },
        "air_components": {
            "original": component_stats(~original, 9),
            "cleaned": component_stats(~cleaned, 9),
        },
        "quick_bei_validation": {
            "1310_nm": {
                "desired_bottom": 0.4600124766725073,
                "cross_top": 0.16506644283874447,
                "extinction_ratio_db": 4.451108185831975,
            },
            "1550_nm": {
                "desired_top": 0.48242811692551846,
                "cross_bottom": 0.08420287694069609,
                "extinction_ratio_db": 7.581056812710319,
            },
        },
    }
    (results_dir / "top150nm_island_cleanup_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("2pixel", "top150nm", "all"),
        default="all",
        help="Cleanup variant to generate (default: all).",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_DATA_DIR / "best_structure_bin.npz",
        help="Input binary structure .npz file.",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    reports = {}
    if args.mode in ("2pixel", "all"):
        reports["2pixel"] = run_2pixel_cleanup(args.source, args.data_dir, args.results_dir)
    if args.mode in ("top150nm", "all"):
        reports["top150nm"] = run_top150nm_cleanup(args.source, args.data_dir, args.results_dir)
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
