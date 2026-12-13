#!/usr/bin/env python3
"""Reconstruct the optimized BEI edge as a 63-degree anisotropic 3-D volume."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.io import savemat
from scipy.ndimage import distance_transform_edt

SCRIPTS_DIR = Path(__file__).resolve().parent
WDM_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import edge_optimize_bei as eo  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mask",
        type=Path,
        default=WDM_ROOT / "data" / "best_structure_bin_top150nm_cleaned.npz",
    )
    parser.add_argument("--work-dir", type=Path, default=WDM_ROOT / "edge_optimization")
    parser.add_argument("--lsf-dir", type=Path, default=WDM_ROOT / "lsf")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    raw = np.squeeze(np.load(args.mask)["arr_0"])
    mask = raw > (0.5 if raw.max() <= 1 else 127.5)
    best = np.load(work / "checkpoint.npz")["best_params"]

    c = -6.0 + (np.arange(128) + 0.5) * eo.PITCH_UM
    sdf = (distance_transform_edt(mask) - distance_transform_edt(~mask)) * eo.PITCH_UM
    x = np.linspace(-16.0, 16.0, 641)
    y = np.linspace(-10.0, 10.0, 401)
    z = np.array([-0.15, -0.125, -0.075, -0.025, 0.0, 0.025, 0.075, 0.125, 0.15])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    base = RectBivariateSpline(c, c, sdf, kx=1, ky=1)(x, y)
    disp = eo.MAX_EDGE_SHIFT_UM * RectBivariateSpline(
        np.linspace(-6.0, 6.0, 8), np.linspace(-6.0, 6.0, 8), best.reshape(8, 8), kx=3, ky=3
    )(x, y)
    mid = base + disp
    left = xx < -6.0
    right = xx > 6.0
    external = np.full_like(mid, -1.0)
    external[left] = 0.5 - np.abs(yy[left])
    external[right] = np.maximum(
        0.5 - np.abs(yy[right] - 1.0), 0.5 - np.abs(yy[right] + 1.0)
    )
    mid = np.where(left | right, external, mid)

    ncl = float(np.sqrt(2.085))
    bulk = {1310: (4.904464833051687, 4.607265369150982), 1550: (4.873, 4.585)}
    work_str = work.as_posix().rstrip("/") + "/"

    for wl, (eo2, ee2) in bulk.items():
        eps = np.full((len(x), len(y), len(z), 3), ncl * ncl)
        core = np.array([eo2, ee2, eo2])
        for iz, zv in enumerate(z):
            if zv < 0:
                occ = np.ones_like(mid)
            else:
                threshold = (zv - 0.075) * np.tan(np.deg2rad(27))
                occ = np.clip(0.5 + (mid - threshold) / 0.05, 0.0, 1.0)
            eps[:, :, iz, :] = eps[:, :, iz, :] + occ[:, :, None] * (
                core[None, None, :] - eps[:, :, iz, :]
            )
        savemat(
            work / f"best_edge_anisotropic_{wl}nm.mat",
            {
                "n": np.sqrt(eps),
                "x": x[:, None] * 1e-6,
                "y": y[:, None] * 1e-6,
                "z": z[:, None] * 1e-6,
                "n_clad": np.array([[ncl]]),
            },
            do_compression=True,
        )
        print(wl, float(np.min(mid)), float(np.max(mid)))

        run = (args.lsf_dir / f"run_{wl}nm.lsf").read_text(encoding="utf-8")
        run = run.replace('data_dir = "../data/";', f'data_dir = "{work_str}";')
        run = run.replace('out_dir = "../results/";', f'out_dir = "{work_str}";')
        run = run.replace(f"anisotropic_index_{wl}nm.mat", f"best_edge_anisotropic_{wl}nm.mat")
        run = run.replace(f"wdm_{wl}nm.fsp", f"best_edge_3d_{wl}nm.fsp")
        run = run.replace(f"raw_results_{wl}nm.mat", f"best_edge_3d_raw_{wl}nm.mat")
        run = run.replace(f"result_names_{wl}nm.txt", f"best_edge_3d_result_names_{wl}nm.txt")
        run = run.replace(f"total_power_{wl}nm.txt", f"best_edge_3d_total_power_{wl}nm.txt")
        (work / f"run_best_edge_3d_{wl}nm.lsf").write_text(run, encoding="utf-8")

        ext = (args.lsf_dir / f"extract_{wl}nm.lsf").read_text(encoding="utf-8")
        ext = ext.replace('out_dir = "../results/";', f'out_dir = "{work_str}";')
        ext = ext.replace(f"wdm_{wl}nm.fsp", f"best_edge_3d_{wl}nm.fsp")
        ext = ext.replace(f"mode_results_{wl}nm.mat", f"best_edge_3d_mode_{wl}nm.mat")
        (work / f"extract_best_edge_3d_{wl}nm.lsf").write_text(ext, encoding="utf-8")


if __name__ == "__main__":
    main()
