#!/usr/bin/env python3
"""Generate a globally connected, non-saturated adiabatic funnel 3-D PBS init.

Starting direct 3-D adjoint optimization from a connected 600-nm guiding core
(base density ~0.62 inside a smooth adiabatic funnel connecting the input port
to both output ports, with smooth symmetry breaking and optional diffusion-seed
modulation) prevents the 400-nm etched-cliff vertical radiation collapse while
leaving all interior pixels unsaturated for ``tanh_projection`` at low ``beta``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, label

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guided_diffusion.pbs_builder import (
    apply_fixed_port_mask,
    get_design_size_xy_um,
    get_transverse_port_layout,
)
from guided_diffusion.pbs_platform import get_pbs_platform_config


def _smooth_ramp(x: np.ndarray, x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
    u = np.clip((x - x0) / max(x1 - x0, 1e-12), 0.0, 1.0)
    return y0 + (y1 - y0) * (0.5 - 0.5 * np.cos(np.pi * u))


def _load_optional_diffusion(path: Path, shape: tuple[int, int]) -> np.ndarray:
    with np.load(path) as data:
        key = "arr_0" if "arr_0" in data.files else data.files[0]
        raw = np.asarray(data[key])
    arr = np.squeeze(raw).astype(np.float64)
    if arr.ndim == 3:
        arr = arr[0]
    if np.nanmax(arr) > 1.0:
        arr = arr / 255.0
    arr = np.clip(np.nan_to_num(arr, nan=0.5), 0.0, 1.0)
    if arr.shape != shape:
        from skimage.transform import resize

        arr = resize(arr, shape, order=1, anti_aliasing=True, preserve_range=True)
    return arr


def build_connected_pbs_init(
    cfg,
    diffusion_npz: Path | None = None,
    core_density: float = 0.55,
    taper_density: float = 0.76,
    clad_density: float = 0.16,
    diff_amplitude: float = 0.14,
    asym_amplitude: float = 0.03,
) -> tuple[np.ndarray, dict]:
    nx, ny = cfg.grid_nx, cfg.grid_ny
    size_x, size_y = get_design_size_xy_um(cfg)
    layout = get_transverse_port_layout(cfg)
    x = (-0.5 * size_x + (np.arange(nx) + 0.5) * (size_x / nx))[:, None]
    y = (-0.5 * size_y + (np.arange(ny) + 0.5) * (size_y / ny))[None, :]

    half_x = 0.5 * size_x
    scale_x = size_x / 12.0
    scale_y = size_y / 12.0
    x_in = -half_x + max(float(getattr(cfg, "fixed_port_extension_um", 0.5)), 0.5)
    x_out = half_x - max(float(getattr(cfg, "fixed_port_extension_um", 0.5)), 0.5)
    out_y = float(layout["output_center_y"])
    out_w = float(max(layout["output_top_interface_width_y"], layout["output_bottom_interface_width_y"]))
    in_w = float(layout["input_width_y"])

    # Protected-taper wide adiabatic MMI coupler:
    #   - Smoothly tapers from the input ridge into a wide central MMI body
    #     so TE and TM interfere before dividing into the two output ports.
    #   - Higher base density (taper_density ~0.76) in the input/output tapers
    #     prevents abrupt 400-nm etched cliffs while leaving the central MMI
    #     body unsaturated (~0.55) for responsive tanh_projection updates.
    taper_x = 3.0 * scale_x
    core_ramp_x = 3.5 * scale_x
    notch_start_x = 3.2 * scale_x
    outer_y_in = max(0.90 * scale_y, 0.5 * in_w + 0.40 * scale_y)
    outer_y_mid = min(0.5 * size_y - 1.2 * scale_y, max(3.6 * scale_y, out_y + 0.5 * out_w + 0.25))
    outer_y_out = out_y + 0.5 * out_w + 0.25
    outer_half_y = np.where(
        x < -taper_x,
        _smooth_ramp(x, x_in, -taper_x, outer_y_in, outer_y_mid),
        np.where(
            x <= taper_x,
            outer_y_mid,
            _smooth_ramp(x, taper_x, x_out, outer_y_mid, outer_y_out),
        ),
    )
    notch_max_y = max(0.0, out_y - 0.5 * out_w - 0.15)
    inner_notch_y = np.where(
        x < notch_start_x,
        -1.0,
        _smooth_ramp(x, notch_start_x, x_out, 0.0, notch_max_y),
    )
    mmi_mask = (np.abs(y) <= outer_half_y) & (np.abs(y) >= inner_notch_y)

    core_profile = np.where(
        np.abs(x) > core_ramp_x,
        _smooth_ramp(np.abs(x), core_ramp_x, x_out, float(core_density), float(taper_density)),
        float(core_density),
    )
    base = np.where(mmi_mask, core_profile, float(clad_density))
    smooth_base = gaussian_filter(base, sigma=1.3, mode="nearest")

    # Apply symmetry breaking and optional diffusion-seed modulation inside the
    # central MMI body while leaving the adiabatic port tapers protected.
    mmi_interior = gaussian_filter(
        ((np.abs(x) <= 3.8 * scale_x) & (np.abs(y) <= (outer_y_mid - 0.1 * scale_y))).astype(np.float64),
        sigma=1.2,
        mode="nearest",
    )
    asym = float(asym_amplitude) * np.tanh(y / max(1.2 * scale_y, 0.4))
    density = smooth_base + mmi_interior * asym

    used_diffusion = None
    if diffusion_npz is not None and diffusion_npz.is_file():
        diff_arr = _load_optional_diffusion(diffusion_npz, (nx, ny))
        diff_smooth = gaussian_filter(diff_arr - 0.5, sigma=1.8, mode="nearest")
        density = density + mmi_interior * (float(diff_amplitude) * diff_smooth)
        used_diffusion = str(diffusion_npz.resolve())

    density = np.clip(density, 0.05, 0.95)
    density = apply_fixed_port_mask(density, cfg).astype(np.float64)

    # Verify global connectivity of (density > 0.5) from input terminal to BOTH output terminals.
    binary = density > 0.5
    components, n_comp = label(binary)
    y_1d = y[0]
    in_term = np.abs(y_1d - layout["input_center_y"]) <= 0.5 * in_w + 1e-9
    top_term = np.abs(y_1d - out_y) <= 0.5 * layout["output_top_interface_width_y"] + 1e-9
    bot_term = np.abs(y_1d + out_y) <= 0.5 * layout["output_bottom_interface_width_y"] + 1e-9

    in_ids = set(int(v) for v in components[0, in_term] if v > 0)
    top_ids = set(int(v) for v in components[-1, top_term] if v > 0)
    bot_ids = set(int(v) for v in components[-1, bot_term] if v > 0)
    conn_top = bool(in_ids & top_ids)
    conn_bot = bool(in_ids & bot_ids)
    if not (conn_top and conn_bot):
        raise RuntimeError(
            f"Generated connected PBS init failed connectivity check: "
            f"conn_top={conn_top}, conn_bot={conn_bot}"
        )

    meta = {
        "platform": cfg.name,
        "shape": [nx, ny],
        "core_density": float(core_density),
        "taper_density": float(taper_density),
        "clad_density": float(clad_density),
        "diff_amplitude": float(diff_amplitude),
        "asym_amplitude": float(asym_amplitude),
        "diffusion_npz": used_diffusion,
        "mean_density": float(np.mean(density)),
        "fill_gt_0p5": float(np.mean(binary)),
        "solid_components": int(n_comp),
        "connected_input_to_top": conn_top,
        "connected_input_to_bottom": conn_bot,
    }
    return density, meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-npz", type=Path, required=True)
    parser.add_argument("--platform", default="tfln_xcut_zprop_600_pbs_3d_12x12_128")
    parser.add_argument("--diffusion-npz", type=Path, default=None)
    parser.add_argument("--core-density", type=float, default=0.55)
    parser.add_argument("--taper-density", type=float, default=0.76)
    parser.add_argument("--clad-density", type=float, default=0.16)
    parser.add_argument("--diff-amplitude", type=float, default=0.14)
    parser.add_argument("--asym-amplitude", type=float, default=0.03)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_pbs_platform_config(args.platform)
    density, meta = build_connected_pbs_init(
        cfg,
        diffusion_npz=args.diffusion_npz,
        core_density=args.core_density,
        taper_density=args.taper_density,
        clad_density=args.clad_density,
        diff_amplitude=args.diff_amplitude,
        asym_amplitude=args.asym_amplitude,
    )
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    payload = np.rint(np.clip(density, 0.0, 1.0) * 255.0).astype(np.uint8)[None, :, :, None]
    np.savez_compressed(args.out_npz, arr_0=payload)
    meta_path = args.out_npz.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
