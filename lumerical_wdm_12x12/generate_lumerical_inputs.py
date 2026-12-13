#!/usr/bin/env python3
"""Convert the optimized 128x128 mask into Lumerical anisotropic nk volumes."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.io import savemat
from scipy.ndimage import distance_transform_edt


ROOT = Path(__file__).resolve().parent
NPZ = Path(
    "/home/kylin/AdjointDiffusion/logs/refine/"
    "wdm_12x12_1310_1550_paper_minimax_adam400_step79_20260903/"
    "best_structure_bin.npz"
)

DESIGN_SIZE_UM = 12.0
NPIX = 128
PIXEL_UM = DESIGN_SIZE_UM / NPIX
SIDEWALL_FROM_VERTICAL_DEG = 27.0
N_CLAD = np.sqrt(2.085)

# Same per-band, nondispersive bulk tensors used by the project's BEI/Meep runs.
BANDS = {
    1310: (4.904464833051687, 4.607265369150982),
    1550: (4.873, 4.585),
}


def load_mask() -> np.ndarray:
    mask = np.squeeze(np.load(NPZ)["arr_0"]).astype(float) > 127.5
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


def make_midplane_sdf(mask: np.ndarray, x_um: np.ndarray, y_um: np.ndarray):
    # Positive inside LN ridge, negative in etched regions. Axis 0 is x.
    sdf_um = (distance_transform_edt(mask) - distance_transform_edt(~mask)) * PIXEL_UM
    centers = -6.0 + (np.arange(NPIX) + 0.5) * PIXEL_UM
    interp = RegularGridInterpolator(
        (centers, centers), sdf_um, bounds_error=False, fill_value=-100.0
    )
    xx, yy = np.meshgrid(x_um, y_um, indexing="ij")
    return interp(np.column_stack((xx.ravel(), yy.ravel()))).reshape(xx.shape)


def build_ridge_mask(mask: np.ndarray, x_um: np.ndarray, y_um: np.ndarray, z_um: float):
    sdf = make_midplane_sdf(mask, x_um, y_um)
    # The supplied 2-D mask is referenced to the etched-layer mid-plane z=75 nm.
    threshold_um = (z_um - 0.075) * np.tan(
        np.deg2rad(SIDEWALL_FROM_VERTICAL_DEG)
    )
    ridge = sdf >= threshold_um

    # Fixed external ridges use the identical physical sidewall.
    xx, yy = np.meshgrid(x_um, y_um, indexing="ij")
    half_width = 0.5 - threshold_um
    external = ((xx < -6.0) & (np.abs(yy) <= half_width)) | (
        (xx > 6.0)
        & ((np.abs(yy - 1.0) <= half_width) | (np.abs(yy + 1.0) <= half_width))
    )
    return ridge | external


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    mask = load_mask()
    np.savez_compressed(ROOT / "best_structure_bin.npz", arr_0=mask.astype(np.uint8))

    plt.figure(figsize=(6, 6), dpi=160)
    plt.imshow(mask.T, origin="lower", extent=(-6, 6, -6, 6), cmap="gray_r")
    plt.xlabel("x (um)")
    plt.ylabel("y (um)")
    plt.title("Adjoint-refined binary mask (mid-plane)")
    plt.tight_layout()
    plt.savefig(ROOT / "best_structure_mask.png")
    plt.close()

    # 50 nm lateral samples match the Meep resolution=20 verification grid.
    x_um = np.linspace(-16.0, 16.0, 641)
    y_um = np.linspace(-10.0, 10.0, 401)
    # Extra samples around both material interfaces improve import interpolation.
    z_um = np.array([-0.150, -0.125, -0.075, -0.025, 0.0, 0.025, 0.075, 0.125, 0.150])

    ridge_by_z = {
        float(zv): build_ridge_mask(mask, x_um, y_um, float(zv))
        for zv in z_um
        if zv >= 0.0
    }

    for wavelength_nm, (eps_o, eps_e) in BANDS.items():
        # Lumerical v231 matlabload accepts MATLAB double matrices, not float32.
        principal_n = np.sqrt([eps_o, eps_e, eps_o]).astype(np.float64)
        n = np.full(
            (x_um.size, y_um.size, z_um.size, 3), N_CLAD, dtype=np.float64
        )
        for iz, zv in enumerate(z_um):
            if zv < 0.0:
                # 150 nm residual LN slab across the full simulation cross-section.
                material = np.ones((x_um.size, y_um.size), dtype=bool)
            else:
                material = ridge_by_z[float(zv)]
            for axis in range(3):
                n[:, :, iz, axis][material] = principal_n[axis]

        savemat(
            ROOT / f"anisotropic_index_{wavelength_nm}nm.mat",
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
        print(f"wrote {wavelength_nm} nm volume: {n.shape}")


if __name__ == "__main__":
    main()
