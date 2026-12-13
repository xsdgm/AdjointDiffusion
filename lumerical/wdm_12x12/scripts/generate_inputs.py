#!/usr/bin/env python3
"""Convert a 128x128 binary WDM mask into Lumerical anisotropic nk .mat volumes.

Also supports preparing a standalone 2-pixel 3D validation bundle with matching
.lsf scripts (replaces prepare_2pixel_3d_validation.py).
"""

import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.io import savemat
from scipy.ndimage import distance_transform_edt

WDM_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = WDM_ROOT.parents[1]
DEFAULT_REFINE_NPZ = (
    REPO_ROOT
    / "logs"
    / "refine"
    / "wdm_12x12_1310_1550_paper_minimax_adam400_step79_20260903"
    / "best_structure_bin.npz"
)
DEFAULT_DATA_DIR = WDM_ROOT / "data"
DEFAULT_RESULTS_DIR = WDM_ROOT / "results"
DEFAULT_LSF_DIR = WDM_ROOT / "lsf"

DESIGN_SIZE_UM = 12.0
NPIX = 128
PIXEL_UM = DESIGN_SIZE_UM / NPIX
SIDEWALL_FROM_VERTICAL_DEG = 27.0
N_CLAD = float(np.sqrt(2.085))

# Same per-band, nondispersive bulk tensors used by the project's BEI/Meep runs.
BANDS = {
    1310: (4.904464833051687, 4.607265369150982),
    1550: (4.873, 4.585),
}


def load_mask(npz_path: Path) -> np.ndarray:
    raw = np.squeeze(np.load(npz_path)["arr_0"]).astype(float)
    mask = raw > (0.5 if raw.max(initial=0.0) <= 1.0 else 127.5)
    if mask.shape != (NPIX, NPIX):
        raise ValueError(f"Expected {(NPIX, NPIX)}, got {mask.shape}")

    # Match pbs_builder.apply_fixed_port_mask(): 0.5 um lead-ins, 1 um ports.
    centers = -6.0 + (np.arange(NPIX) + 0.5) * PIXEL_UM
    left = centers < -5.5 + 1e-12
    right = centers > 5.5 - 1e-12
    input_y = np.abs(centers) <= 0.5 + 1e-12
    outputs_y = (np.abs(centers - 1.0) <= 0.5 + 1e-12) | (
        np.abs(centers + 1.0) <= 0.5 + 1e-12
    )
    mask[np.ix_(left, input_y)] = True
    mask[np.ix_(right, outputs_y)] = True
    return mask


def make_midplane_sdf(mask: np.ndarray, x_um: np.ndarray, y_um: np.ndarray) -> np.ndarray:
    sdf_um = (distance_transform_edt(mask) - distance_transform_edt(~mask)) * PIXEL_UM
    centers = -6.0 + (np.arange(NPIX) + 0.5) * PIXEL_UM
    interp = RegularGridInterpolator(
        (centers, centers), sdf_um, bounds_error=False, fill_value=-100.0
    )
    xx, yy = np.meshgrid(x_um, y_um, indexing="ij")
    return interp(np.column_stack((xx.ravel(), yy.ravel()))).reshape(xx.shape)


def build_ridge_mask(
    mask: np.ndarray, x_um: np.ndarray, y_um: np.ndarray, z_um: float
) -> np.ndarray:
    sdf = make_midplane_sdf(mask, x_um, y_um)
    threshold_um = (z_um - 0.075) * np.tan(np.deg2rad(SIDEWALL_FROM_VERTICAL_DEG))
    ridge = sdf >= threshold_um

    xx, yy = np.meshgrid(x_um, y_um, indexing="ij")
    half_width = 0.5 - threshold_um
    external = ((xx < -6.0) & (np.abs(yy) <= half_width)) | (
        (xx > 6.0)
        & ((np.abs(yy - 1.0) <= half_width) | (np.abs(yy + 1.0) <= half_width))
    )
    return ridge | external


def generate_volumes(npz_path: Path, data_dir: Path, results_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    mask = load_mask(npz_path)
    np.savez_compressed(data_dir / "best_structure_bin.npz", arr_0=mask.astype(np.uint8))

    plt.figure(figsize=(6, 6), dpi=160)
    plt.imshow(mask.T, origin="lower", extent=(-6, 6, -6, 6), cmap="gray_r")
    plt.xlabel("x (um)")
    plt.ylabel("y (um)")
    plt.title("Adjoint-refined binary mask (mid-plane)")
    plt.tight_layout()
    plt.savefig(results_dir / "best_structure_mask.png")
    plt.close()

    # 50 nm lateral samples match the Meep resolution=20 verification grid.
    x_um = np.linspace(-16.0, 16.0, 641)
    y_um = np.linspace(-10.0, 10.0, 401)
    z_um = np.array([-0.150, -0.125, -0.075, -0.025, 0.0, 0.025, 0.075, 0.125, 0.150])

    ridge_by_z = {
        float(zv): build_ridge_mask(mask, x_um, y_um, float(zv))
        for zv in z_um
        if zv >= 0.0
    }

    for wavelength_nm, (eps_o, eps_e) in BANDS.items():
        principal_n = np.sqrt([eps_o, eps_e, eps_o]).astype(np.float64)
        n = np.full((x_um.size, y_um.size, z_um.size, 3), N_CLAD, dtype=np.float64)
        for iz, zv in enumerate(z_um):
            if zv < 0.0:
                material = np.ones((x_um.size, y_um.size), dtype=bool)
            else:
                material = ridge_by_z[float(zv)]
            for axis in range(3):
                n[:, :, iz, axis][material] = principal_n[axis]

        out_mat = data_dir / f"anisotropic_index_{wavelength_nm}nm.mat"
        savemat(
            out_mat,
            {
                "n": n,
                "x": (x_um * 1e-6)[:, None],
                "y": (y_um * 1e-6)[:, None],
                "z": (z_um * 1e-6)[:, None],
                "n_clad": np.array([[N_CLAD]]),
                "wavelength_nm": np.array([[wavelength_nm]], dtype=float),
            },
            do_compression=True,
        )
        print(f"wrote {wavelength_nm} nm volume -> {out_mat} ({n.shape})")


def prepare_2pixel_bundle(
    source_mask: Path, out_dir: Path, lsf_dir: Path = DEFAULT_LSF_DIR
) -> None:
    bundle_data = out_dir / "data"
    bundle_results = out_dir / "results"
    bundle_lsf = out_dir / "lsf"
    bundle_lsf.mkdir(parents=True, exist_ok=True)
    generate_volumes(source_mask, bundle_data, bundle_results)
    shutil.copy2(source_mask, bundle_data / source_mask.name)
    for wavelength_nm in (1310, 1550):
        for prefix in ("run", "extract"):
            src = lsf_dir / f"{prefix}_{wavelength_nm}nm.lsf"
            if src.is_file():
                shutil.copy2(src, bundle_lsf / src.name)
    print(f"prepared standalone 2-pixel 3D validation bundle in {out_dir}")


def parse_args() -> argparse.Namespace:
    default_npz = (
        DEFAULT_REFINE_NPZ
        if DEFAULT_REFINE_NPZ.is_file()
        else DEFAULT_DATA_DIR / "best_structure_bin.npz"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, default=default_npz, help="Source binary .npz mask.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--prepare-2pixel-dir",
        type=Path,
        default=None,
        help="Optional directory to build a standalone 2-pixel 3D validation bundle.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.prepare_2pixel_dir is not None:
        source_2px = (
            args.npz
            if args.npz.name == "best_structure_bin_2pixel_cleaned.npz"
            else DEFAULT_DATA_DIR / "best_structure_bin_2pixel_cleaned.npz"
        )
        prepare_2pixel_bundle(source_2px, args.prepare_2pixel_dir)
    else:
        generate_volumes(args.npz, args.data_dir, args.results_dir)


if __name__ == "__main__":
    main()
