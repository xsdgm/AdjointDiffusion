#!/usr/bin/env python3
"""Headless single-session 3D anisotropic Lumerical FDTD broadband evaluator for the trimmed 64x36 um 4-ch TFLN WDM.

Uses ONE reused ``active_wdm4.fsp`` file (saved in place before ``run()``) to prevent Save As dialogs
and avoid creating extra ``.fsp`` files. Evaluates 1515--1605 nm (37 pts, 2.5 nm step, hitting
1530 / 1550 / 1570 / 1590 nm directly) in a single broadband 3D FDTD run.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import constants

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_NPZ = (
    REPO_ROOT
    / "results"
    / "wdm4_64x36_top70_drc220_300"
    / "wdm4_64x36_top70_drc220_300_trimmed.npz"
)
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "wdm4_64x36_top70_drc220_300" / "lumerical_eval"

# Exact platform dimensions matching tfln_xcut_300_150_wdm4_64x36_3d (top-face 70-deg sidewall).
DESIGN_SIZE_X_M = 64.0e-6
DESIGN_SIZE_Y_M = 36.0e-6
DESIGN_HALF_X_M = 32.0e-6
DESIGN_HALF_Y_M = 18.0e-6
SLAB_HALF_Y_M = 19.0e-6  # slab_confinement_width_um = 38.0
WG_HALF_WIDTH_M = 0.40e-6  # 0.80 um top width
PORT_YS_M = (9.0e-6, 3.0e-6, -3.0e-6, -9.0e-6)  # ch1..ch4 = 1530, 1550, 1570, 1590 nm
PORT_WLS_NM = (1530.0, 1550.0, 1570.0, 1590.0)
PORT_COLORS = ("#2563eb", "#059669", "#d97706", "#dc2626")

SLAB_BOT_Z_M = -0.150e-6
SLAB_TOP_Z_M = 0.0
RIDGE_TOP_Z_M = 0.150e-6
SIDEWALL_FROM_VERT_DEG = 20.0  # 70 deg from horizontal
RAMP_WIDTH_M = 50.0e-9

# Mid-band 1560 nm X-cut Y-prop LN indices from pbs_platform.py Zelmon table.
N_CLAD = 1.44395
EPS_CLAD = N_CLAD ** 2
N_O_MID = math.sqrt(0.5 * (4.88906 + 4.88608))  # 2.210785
N_E_MID = math.sqrt(0.5 * (4.56925 + 4.56693))  # 2.137309
EPS_O_MID = N_O_MID ** 2
EPS_E_MID = N_E_MID ** 2

# Non-uniform importnk2 grid: 50 nm inside design region, coarse lead-ins outside, sharp z steps.
X_GRID = np.concatenate([
    np.array([-38.0e-6, -36.0e-6, -34.0e-6, -32.6e-6]),
    np.linspace(-32.5e-6, 32.5e-6, 1301),
    np.array([32.6e-6, 34.0e-6, 36.0e-6, 38.0e-6]),
])
Y_GRID = np.concatenate([
    np.array([-22.0e-6, -19.05e-6, -18.95e-6]),
    np.linspace(-18.5e-6, 18.5e-6, 741),
    np.array([18.95e-6, 19.05e-6, 22.0e-6]),
])
Z_GRID = np.array([
    -0.155e-6, -0.150e-6, -0.075e-6, -0.001e-6,
    0.0, 0.025e-6, 0.050e-6, 0.075e-6, 0.100e-6, 0.125e-6, 0.150e-6, 0.155e-6,
], dtype=np.float64)


def resolve_lumerical_api(lumerical_root: str | None = None) -> Path:
    candidates = []
    if lumerical_root:
        candidates.append(Path(lumerical_root))
    env_root = os.environ.get("LUMERICAL_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    candidates.extend([Path(r"D:\Lumerical\v241"), Path(r"C:\Program Files\Lumerical\v241")])
    for root in candidates:
        api = root / "api" / "python"
        if (api / "lumapi.py").is_file():
            return api
    raise FileNotFoundError(f"Could not find Lumerical api/python in: {[str(c) for c in candidates]}")


def save_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _bilinear_interp(field: np.ndarray, xs: np.ndarray, ys: np.ndarray, xq: np.ndarray, yq: np.ndarray) -> np.ndarray:
    nx, ny = field.shape
    dx = float(xs[1] - xs[0])
    dy = float(ys[1] - ys[0])
    ux = np.clip((xq - xs[0]) / dx, 0.0, nx - 1.0 - 1e-12)
    uy = np.clip((yq - ys[0]) / dy, 0.0, ny - 1.0 - 1e-12)
    ix = np.floor(ux).astype(np.int64)
    iy = np.floor(uy).astype(np.int64)
    fx = (ux - ix)[:, None]
    fy = (uy - iy)[None, :]
    v00 = field[ix[:, None], iy[None, :]]
    v10 = field[ix[:, None] + 1, iy[None, :]]
    v01 = field[ix[:, None], iy[None, :] + 1]
    v11 = field[ix[:, None] + 1, iy[None, :] + 1]
    return (1.0 - fx) * (1.0 - fy) * v00 + fx * (1.0 - fy) * v10 + (1.0 - fx) * fy * v01 + fx * fy * v11


def build_sdf_xy_m(sdf_50nm_um: np.ndarray) -> np.ndarray:
    """Assemble full-grid top-face signed distance (meters) on (X_GRID, Y_GRID)."""
    nx_s, ny_s = sdf_50nm_um.shape
    dx_s = DESIGN_SIZE_X_M / float(nx_s)
    dy_s = DESIGN_SIZE_Y_M / float(ny_s)
    xs = -DESIGN_HALF_X_M + (np.arange(nx_s) + 0.5) * dx_s
    ys = -DESIGN_HALF_Y_M + (np.arange(ny_s) + 0.5) * dy_s

    sdf_full = np.full((X_GRID.size, Y_GRID.size), -1.0e-6, dtype=np.float64)

    # Interior 64x36 um design region.
    ix_in = np.where(np.abs(X_GRID) <= DESIGN_HALF_X_M + 1e-12)[0]
    iy_in = np.where(np.abs(Y_GRID) <= DESIGN_HALF_Y_M + 1e-12)[0]
    sdf_full[np.ix_(ix_in, iy_in)] = _bilinear_interp(
        np.asarray(sdf_50nm_um, dtype=np.float64) * 1.0e-6,
        xs,
        ys,
        X_GRID[ix_in],
        Y_GRID[iy_in],
    )

    # Input straight waveguide (x < -32 um, y = 0, top width 0.80 um).
    ix_left = np.where(X_GRID < -DESIGN_HALF_X_M - 1e-12)[0]
    sdf_left = WG_HALF_WIDTH_M - np.abs(Y_GRID)
    sdf_full[ix_left, :] = sdf_left[None, :]

    # Output straight waveguides (x > +32 um, y = +9, +3, -3, -9 um, top width 0.80 um).
    ix_right = np.where(X_GRID > DESIGN_HALF_X_M + 1e-12)[0]
    sdf_right = np.full(Y_GRID.size, -1.0e-6, dtype=np.float64)
    for py in PORT_YS_M:
        sdf_right = np.maximum(sdf_right, WG_HALF_WIDTH_M - np.abs(Y_GRID - py))
    sdf_full[ix_right, :] = sdf_right[None, :]

    return sdf_full


def make_n_volume(sdf_50nm_um: np.ndarray) -> np.ndarray:
    """Build 3D anisotropic (nx, ny, nz, 3) refractive-index tensor for Lumerical importnk2."""
    sdf_xy = build_sdf_xy_m(sdf_50nm_um)
    n_vol = np.full((X_GRID.size, Y_GRID.size, Z_GRID.size, 3), N_CLAD, dtype=np.float64)
    tan_vert = math.tan(math.radians(SIDEWALL_FROM_VERT_DEG))
    slab_y = np.abs(Y_GRID) <= SLAB_HALF_Y_M + 1e-12

    for kz, zv in enumerate(Z_GRID):
        if SLAB_BOT_Z_M - 1e-12 <= zv < SLAB_TOP_Z_M - 1e-12:
            # Unetched residual 150 nm slab confined to |y| <= 19 um.
            n_vol[:, slab_y, kz, 0] = N_O_MID
            n_vol[:, slab_y, kz, 1] = N_E_MID
            n_vol[:, slab_y, kz, 2] = N_O_MID
        elif SLAB_TOP_Z_M - 1e-12 <= zv <= RIDGE_TOP_Z_M + 1e-12:
            depth_from_top = max(0.0, RIDGE_TOP_Z_M - float(zv))
            flare = depth_from_top * tan_vert
            occ = np.clip(0.5 + (sdf_xy + flare) / RAMP_WIDTH_M, 0.0, 1.0)
            n_vol[:, :, kz, 0] = np.sqrt(EPS_CLAD + occ * (EPS_O_MID - EPS_CLAD))
            n_vol[:, :, kz, 1] = np.sqrt(EPS_CLAD + occ * (EPS_E_MID - EPS_CLAD))
            n_vol[:, :, kz, 2] = n_vol[:, :, kz, 0]
    return n_vol


def _plot_results(out_dir: Path, summary: dict, wls_nm: np.ndarray, t_ports_norm: np.ndarray, t_src_norm: np.ndarray, field_data: dict | None) -> None:
    # 1. Broadband transmission spectrum (% and dB)
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10.5, 7.6), dpi=170, sharex=True)
    for k in range(4):
        lbl = f"Ch{k+1} ({PORT_WLS_NM[k]:.0f} nm, y={PORT_YS_M[k]*1e6:+.0f} um)"
        ax0.plot(wls_nm, t_ports_norm[k] * 100.0, color=PORT_COLORS[k], lw=1.9, label=lbl)
        ax0.axvline(PORT_WLS_NM[k], color=PORT_COLORS[k], ls="--", lw=0.8, alpha=0.55)
        t_db = 10.0 * np.log10(np.maximum(t_ports_norm[k], 1e-5))
        ax1.plot(wls_nm, t_db, color=PORT_COLORS[k], lw=1.9, label=lbl)
        ax1.axvline(PORT_WLS_NM[k], color=PORT_COLORS[k], ls="--", lw=0.8, alpha=0.55)

    ax0.set_ylabel("TE0 Transmission (%)")
    ax0.set_ylim(-2.0, max(100.0, float(np.max(t_ports_norm) * 105.0)))
    ax0.grid(True, alpha=0.25)
    ax0.legend(loc="upper right", fontsize=8.2, ncol=2)
    ch_summary = " | ".join(
        f"{c['target_wl_nm']:.0f}nm: T={c['desired_trans']*100:.1f}%, ER={c['er_db']:.1f}dB"
        for c in summary["channels"]
    )
    ax0.set_title(
        f"Lumerical 3D Anisotropic FDTD — Trimmed 64x36 um 4-ch TFLN WDM (70° top-face 220/300 nm)\n{ch_summary}",
        fontsize=9.5,
    )
    ax1.set_xlabel("Wavelength (nm)")
    ax1.set_ylabel("TE0 Transmission (dB)")
    ax1.set_ylim(-40.0, 1.0)
    ax1.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "wdm4_spectrum.png")
    plt.close(fig)

    # 2. 2x2 |Ey|^2 routing field maps at z = 0.0
    if field_data is not None:
        xf = field_data["x_um"]
        yf = field_data["y_um"]
        ey2 = field_data["ey2"]  # (nx, ny, nf)
        fwls = field_data["wls_nm"]
        fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.6), dpi=170, sharex=True, sharey=True)
        for k, ax in enumerate(axes.ravel()):
            idx = int(np.argmin(np.abs(fwls - PORT_WLS_NM[k])))
            img = ey2[:, :, idx].T
            vmax = max(float(np.percentile(img, 99.6)), 1e-12)
            ax.imshow(
                img / vmax,
                origin="lower",
                extent=[xf[0], xf[-1], yf[0], yf[-1]],
                cmap="inferno",
                vmin=0.0,
                vmax=1.0,
            )
            ax.plot([-32, 32, 32, -32, -32], [-18, -18, 18, 18, -18], color="cyan", ls="--", lw=0.7, alpha=0.75)
            ch = summary["channels"][k]
            ax.set_title(
                f"Ch{k+1} @ {fwls[idx]:.1f} nm (target y={PORT_YS_M[k]*1e6:+.0f} um) — "
                f"T={ch['desired_trans']*100:.1f}%, ER={ch['er_db']:.1f} dB",
                fontsize=9.2,
            )
            ax.set_aspect("equal")
            if k >= 2:
                ax.set_xlabel("x (um)")
            if k % 2 == 0:
                ax.set_ylabel("y (um)")
        fig.suptitle("3D Lumerical |Ey|² at z = 0 (ridge/slab interface) — Trimmed 4-ch TFLN WDM", fontsize=11.0)
        fig.tight_layout()
        fig.savefig(out_dir / "wdm4_fields_z0.png")
        plt.close(fig)


def run_self_test(args: argparse.Namespace) -> None:
    with np.load(args.npz) as data:
        sdf_50 = np.asarray(data["sdf_50nm_um"], dtype=np.float64)
    assert sdf_50.shape == (1280, 720), f"Unexpected sdf_50nm_um shape: {sdf_50.shape}"
    t0 = time.perf_counter()
    n_vol = make_n_volume(sdf_50)
    dt = time.perf_counter() - t0

    assert n_vol.shape == (X_GRID.size, Y_GRID.size, Z_GRID.size, 3)
    assert np.isfinite(n_vol).all(), "Non-finite refractive index values"

    # Check slab below z=0 (confined to |y| <= 19 um).
    iz_slab = int(np.where(np.isclose(Z_GRID, -0.075e-6))[0][0])
    y_in_slab = np.abs(Y_GRID) <= 18.9e-6
    y_out_slab = np.abs(Y_GRID) >= 19.1e-6
    assert np.allclose(n_vol[:, y_in_slab, iz_slab, 0], N_O_MID)
    assert np.allclose(n_vol[:, y_in_slab, iz_slab, 1], N_E_MID)
    assert np.allclose(n_vol[:, y_out_slab, iz_slab, 0], N_CLAD)

    # Check top-narrow / bottom-wide 70-deg sidewall in design region.
    iz_bot = int(np.where(np.isclose(Z_GRID, 0.0))[0][0])
    iz_top = int(np.where(np.isclose(Z_GRID, 0.150e-6))[0][0])
    cx = np.abs(X_GRID) <= DESIGN_HALF_X_M
    cy = np.abs(Y_GRID) <= DESIGN_HALF_Y_M
    bot_area = int(np.sum(n_vol[np.ix_(cx, cy, [iz_bot], [0])] > 1.8))
    top_area = int(np.sum(n_vol[np.ix_(cx, cy, [iz_top], [0])] > 1.8))
    assert bot_area > top_area, f"Expected bottom ({bot_area}) > top ({top_area})"

    # Check straight input and 4 output waveguides at x=-34 and x=+34 um.
    ix_l = int(np.argmin(np.abs(X_GRID + 34.0e-6)))
    ix_r = int(np.argmin(np.abs(X_GRID - 34.0e-6)))
    assert np.all(n_vol[ix_l, np.abs(Y_GRID) <= 0.35e-6, iz_top, 0] > 2.1)
    assert np.all(n_vol[ix_l, np.abs(Y_GRID) >= 0.50e-6, iz_top, 0] < 1.5)
    for py in PORT_YS_M:
        assert np.all(n_vol[ix_r, np.abs(Y_GRID - py) <= 0.35e-6, iz_top, 0] > 2.1)
    assert np.all(n_vol[ix_r, np.abs(Y_GRID) <= 1.0e-6, iz_top, 0] < 1.5)

    # Check top/bottom cladding caps.
    assert np.allclose(n_vol[:, :, 0, :], N_CLAD)
    assert np.allclose(n_vol[:, :, -1, :], N_CLAD)

    n_bytes_mb = n_vol.nbytes / (1024.0 ** 2)
    est_yee_m = (74.0 / 0.1) * (44.0 / 0.1) * (0.45 / 0.0375) / 1e6
    print(
        f"PASS self-test: n_vol={n_vol.shape} ({n_bytes_mb:.1f} MiB, built in {dt:.2f}s), "
        f"bot_area={bot_area} > top_area={top_area}, N_O={N_O_MID:.5f}, N_E={N_E_MID:.5f}, "
        f"core_yee_approx={est_yee_m:.1f}M"
    )


def run_eval(args: argparse.Namespace) -> None:
    api_path = resolve_lumerical_api(args.lumerical_root)
    if str(api_path) not in sys.path:
        sys.path.insert(0, str(api_path))
    import lumapi

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fsp_path = (out_dir / "active_wdm4.fsp").resolve()

    with np.load(args.npz) as data:
        sdf_50 = np.asarray(data["sdf_50nm_um"], dtype=np.float64)
    print(f"[wdm4-lum] building 3D anisotropic n_vol from {args.npz.name}...", flush=True)
    t_build = time.perf_counter()
    n_vol = make_n_volume(sdf_50)
    print(f"[wdm4-lum] n_vol={n_vol.shape} ({n_vol.nbytes / 1024**2:.1f} MiB) in {time.perf_counter()-t_build:.2f}s", flush=True)

    save_json(out_dir / "status.json", {"status": "running", "phase": "setup", "fsp": str(fsp_path)})
    save_json(out_dir / "config.json", {
        "npz": str(args.npz.resolve()),
        "lumerical_api": str(api_path),
        "fsp_path": str(fsp_path),
        "sim_time_fs": args.sim_time_fs,
        "mesh_accuracy": args.mesh_accuracy,
        "fine_mesh_nm": [100.0, 100.0, 37.5],
        "wavelength_range_nm": [1515.0, 1605.0],
        "frequency_points": 37,
        "n_clad": N_CLAD,
        "n_o_mid_1560nm": N_O_MID,
        "n_e_mid_1560nm": N_E_MID,
        "sidewall_from_horiz_deg": 70.0,
    })

    fdtd = lumapi.FDTD(hide=True)
    try:
        fdtd.cd(str(out_dir))
        fdtd.switchtolayout()
        fdtd.deleteall()

        fdtd.addfdtd()
        fdtd.set("dimension", "3D")
        fdtd.set("x", 0.0)
        fdtd.set("x span", 74.0e-6)
        fdtd.set("y", 0.0)
        fdtd.set("y span", 44.0e-6)
        fdtd.set("z", 0.0)
        fdtd.set("z span", 4.0e-6)
        fdtd.set("background material", "<Object defined dielectric>")
        fdtd.set("index", N_CLAD)
        fdtd.set("mesh accuracy", int(args.mesh_accuracy))
        fdtd.set("simulation time", float(args.sim_time_fs) * 1.0e-15)
        fdtd.set("use auto shutoff", 1)
        fdtd.set("auto shutoff min", float(args.auto_shutoff_min))
        for bc in ("x min bc", "x max bc", "y min bc", "y max bc", "z min bc", "z max bc"):
            fdtd.set(bc, "PML")

        fdtd.setglobalsource("wavelength start", 1.515e-6)
        fdtd.setglobalsource("wavelength stop", 1.605e-6)
        fdtd.setglobalmonitor("use source limits", 1)
        fdtd.setglobalmonitor("use linear wavelength spacing", 1)
        fdtd.setglobalmonitor("frequency points", 37)

        fdtd.addimport()
        fdtd.set("name", "anisotropic_LN_3D")

        fdtd.addmesh()
        fdtd.set("name", "fine_mesh")
        fdtd.set("x", 0.0)
        fdtd.set("x span", 70.0e-6)
        fdtd.set("y", 0.0)
        fdtd.set("y span", 38.0e-6)
        fdtd.set("z", 0.0)
        fdtd.set("z span", 0.45e-6)
        fdtd.set("override x mesh", 1)
        fdtd.set("dx", 100.0e-9)
        fdtd.set("override y mesh", 1)
        fdtd.set("dy", 100.0e-9)
        fdtd.set("override z mesh", 1)
        fdtd.set("dz", 37.5e-9)

        # Broadband input TE0 source.
        fdtd.addmode()
        fdtd.set("name", "TE0_input")
        fdtd.set("injection axis", "x-axis")
        fdtd.set("direction", "Forward")
        fdtd.set("x", -34.0e-6)
        fdtd.set("y", 0.0)
        fdtd.set("y span", 2.4e-6)
        fdtd.set("z", 0.0)
        fdtd.set("z span", 2.0e-6)
        fdtd.set("mode selection", "fundamental TE mode")
        fdtd.set("override global source settings", 0)
        if fdtd.haveproperty("multifrequency mode calculation"):
            fdtd.set("multifrequency mode calculation", 1)
            fdtd.set("frequency points", 5)

        # Input mode monitor for forward-injection normalization & reflection.
        fdtd.addpower()
        fdtd.set("name", "in_power")
        fdtd.set("monitor type", "2D X-normal")
        fdtd.set("x", -33.0e-6)
        fdtd.set("y", 0.0)
        fdtd.set("y span", 2.4e-6)
        fdtd.set("z", 0.0)
        fdtd.set("z span", 2.0e-6)
        fdtd.set("override global monitor settings", 0)

        fdtd.addmodeexpansion()
        fdtd.set("name", "in_mode")
        fdtd.set("monitor type", "2D X-normal")
        fdtd.set("x", -33.0e-6)
        fdtd.set("y", 0.0)
        fdtd.set("y span", 2.4e-6)
        fdtd.set("z", 0.0)
        fdtd.set("z span", 2.0e-6)
        fdtd.set("mode selection", "fundamental TE mode")
        fdtd.set("override global monitor settings", 0)
        fdtd.set("auto update before analysis", 1)
        fdtd.setexpansion("in_TE0", "in_power")

        # 4 output ports ch1..ch4 = 1530, 1550, 1570, 1590 nm.
        for k, py in enumerate(PORT_YS_M, start=1):
            fdtd.addpower()
            fdtd.set("name", f"ch{k}_power")
            fdtd.set("monitor type", "2D X-normal")
            fdtd.set("x", 33.0e-6)
            fdtd.set("y", py)
            fdtd.set("y span", 2.4e-6)
            fdtd.set("z", 0.0)
            fdtd.set("z span", 2.0e-6)
            fdtd.set("override global monitor settings", 0)

            fdtd.addmodeexpansion()
            fdtd.set("name", f"ch{k}_mode")
            fdtd.set("monitor type", "2D X-normal")
            fdtd.set("x", 33.0e-6)
            fdtd.set("y", py)
            fdtd.set("y span", 2.4e-6)
            fdtd.set("z", 0.0)
            fdtd.set("z span", 2.0e-6)
            fdtd.set("mode selection", "fundamental TE mode")
            fdtd.set("override global monitor settings", 0)
            fdtd.set("auto update before analysis", 1)
            fdtd.setexpansion(f"ch{k}_TE0", f"ch{k}_power")

        # Lightweight 2D Z-normal DFT field monitor at z=0.0 for the 4 center wavelengths.
        fdtd.addpower()
        fdtd.set("name", "field_mid")
        fdtd.set("monitor type", "2D Z-normal")
        fdtd.set("x", 0.0)
        fdtd.set("x span", 68.0e-6)
        fdtd.set("y", 0.0)
        fdtd.set("y span", 40.0e-6)
        fdtd.set("z", 0.0)
        fdtd.set("override global monitor settings", 1)
        fdtd.set("use source limits", 0)
        fdtd.set("wavelength center", 1.56e-6)
        fdtd.set("wavelength span", 0.06e-6)
        fdtd.set("use linear wavelength spacing", 1)
        fdtd.set("frequency points", 4)
        for comp in ("output Ex", "output Ez", "output Hx", "output Hy", "output Hz", "output Px", "output Py", "output Pz"):
            fdtd.set(comp, 0)
        fdtd.set("output Ey", 1)

        # Upload refractive index grid, then solve source & monitor eigenmodes.
        print("[wdm4-lum] uploading anisotropic_LN_3D via importnk2...", flush=True)
        fdtd.putv("edge_x", X_GRID[:, None])
        fdtd.putv("edge_y", Y_GRID[:, None])
        fdtd.putv("edge_z", Z_GRID[:, None])
        fdtd.putv("edge_n", n_vol)
        fdtd.eval("select('anisotropic_LN_3D'); import_ok = importnk2(edge_n, edge_x, edge_y, edge_z);")
        if float(fdtd.getv("import_ok")) != 1.0:
            raise RuntimeError("importnk2 failed for wdm4 64x36 geometry")
        # Clear temporary script variables to free RAM before running solver.
        fdtd.eval("clear(edge_n, edge_x, edge_y, edge_z);")

        fdtd.select("TE0_input")
        fdtd.updatesourcemode()
        for mon in ("in_mode", "ch1_mode", "ch2_mode", "ch3_mode", "ch4_mode"):
            fdtd.select(mon)
            fdtd.updatemodes()

        # Bind session to ONE reused .fsp file BEFORE running so no Save As dialog ever pops up.
        fdtd.save(str(fsp_path))
        save_json(out_dir / "status.json", {"status": "running", "phase": "fdtd_run", "fsp": str(fsp_path)})
        print(f"[wdm4-lum] saved single FSP ({fsp_path.name}); starting 3D broadband FDTD...", flush=True)
        t_run0 = time.perf_counter()
        fdtd.run()
        run_s = time.perf_counter() - t_run0
        print(f"[wdm4-lum] FDTD completed in {run_s:.1f}s ({run_s/60.0:.2f} min)", flush=True)

        def _read_port(mon_name: str, exp_label: str) -> dict:
            res = fdtd.getresult(mon_name, f"expansion for {exp_label}")
            lam = np.asarray(res["lambda"], dtype=float).reshape(-1)
            order = np.argsort(lam)
            lam = lam[order]
            freq = constants.speed_of_light / lam
            spow = np.asarray(fdtd.sourcepower(freq), dtype=float).reshape(-1)
            a = np.asarray(res["a"], dtype=np.complex128).reshape(-1)[order]
            b = np.asarray(res["b"], dtype=np.complex128).reshape(-1)[order]
            n_val = np.real(np.asarray(res["N"], dtype=np.complex128).reshape(-1)[order])
            t_fwd_a = np.real(a * np.conj(a) * np.maximum(n_val, 0.0) / np.maximum(spow, 1e-30))
            t_back_b = np.real(b * np.conj(b) * np.maximum(n_val, 0.0) / np.maximum(spow, 1e-30))
            t_fwd_bi = np.real(np.asarray(res["T_forward"], dtype=float).reshape(-1)[order])
            t_total = np.real(np.asarray(res["T_total"], dtype=float).reshape(-1)[order])
            return {
                "wls_nm": lam * 1e9,
                "t_fwd_a": t_fwd_a,
                "t_back_b": t_back_b,
                "t_fwd_builtin": t_fwd_bi,
                "t_total": t_total,
                "max_t_fwd_diff": float(np.max(np.abs(t_fwd_a - t_fwd_bi))),
            }

        in_res = _read_port("in_mode", "in_TE0")
        wls_nm = in_res["wls_nm"]
        in_fwd = np.maximum(in_res["t_fwd_a"], 1e-12)
        refl = in_res["t_back_b"] / in_fwd

        ch_raw = [_read_port(f"ch{k}_mode", f"ch{k}_TE0") for k in range(1, 5)]
        t_src_norm = np.vstack([c["t_fwd_a"] for c in ch_raw])
        t_ports_norm = np.vstack([c["t_fwd_a"] / in_fwd for c in ch_raw])
        t_total_norm = np.vstack([c["t_total"] / in_fwd for c in ch_raw])
        max_bi_diff = max([in_res["max_t_fwd_diff"]] + [c["max_t_fwd_diff"] for c in ch_raw])

        # Read z=0 Ey^2 field map for 2x2 plot.
        field_data = None
        try:
            ey_arr = np.asarray(fdtd.getdata("field_mid", "Ey"), dtype=np.complex128)
            xf = np.asarray(fdtd.getdata("field_mid", "x"), dtype=float).reshape(-1) * 1e6
            yf = np.asarray(fdtd.getdata("field_mid", "y"), dtype=float).reshape(-1) * 1e6
            ffreq = np.asarray(fdtd.getdata("field_mid", "f"), dtype=float).reshape(-1)
            flam = (constants.speed_of_light / ffreq) * 1e9
            if ey_arr.ndim == 4:
                ey2 = np.abs(ey_arr[:, :, 0, :]) ** 2
            elif ey_arr.ndim == 3:
                ey2 = np.abs(ey_arr) ** 2
            else:
                ey2 = None
            if ey2 is not None:
                field_data = {"x_um": xf, "y_um": yf, "wls_nm": flam, "ey2": ey2}
        except Exception as exc:
            print(f"[wdm4-lum] WARNING: could not read field_mid: {exc}", flush=True)

        channels_out = []
        xt_matrix = []
        for k in range(4):
            target_wl = PORT_WLS_NM[k]
            idx_c = int(np.argmin(np.abs(wls_nm - target_wl)))
            t_vec = [float(t_ports_norm[p, idx_c]) for p in range(4)]
            xt_matrix.append(t_vec)
            t_des = t_vec[k]
            worst_xt = max(t_vec[j] for j in range(4) if j != k)
            peak_idx = int(np.argmax(t_ports_norm[k]))
            t_peak_vec = [float(t_ports_norm[p, peak_idx]) for p in range(4)]
            t_des_peak = t_peak_vec[k]
            worst_xt_peak = max(t_peak_vec[j] for j in range(4) if j != k)
            channels_out.append({
                "channel": k + 1,
                "target_wl_nm": target_wl,
                "sampled_wl_nm": float(wls_nm[idx_c]),
                "port_y_um": float(PORT_YS_M[k] * 1e6),
                "desired_trans": float(t_des),
                "desired_trans_source_norm": float(t_src_norm[k, idx_c]),
                "il_db": float(-10.0 * math.log10(max(t_des, 1e-12))),
                "worst_xt_trans": float(worst_xt),
                "worst_xt_db": float(10.0 * math.log10(max(worst_xt, 1e-12) / max(t_des, 1e-12))),
                "er_db": float(10.0 * math.log10(max(t_des, 1e-12) / max(worst_xt, 1e-12))),
                "total_power_sum_te0": float(sum(t_vec)),
                "total_power_sum_dft": float(np.sum(t_total_norm[:, idx_c])),
                "in_mode_forward_src_norm": float(in_res["t_fwd_a"][idx_c]),
                "reflection_te0": float(refl[idx_c]),
                "all_port_te0": t_vec,
                "peak_wl_nm": float(wls_nm[peak_idx]),
                "peak_shift_nm": float(wls_nm[peak_idx] - target_wl),
                "peak_desired_trans": float(t_des_peak),
                "peak_il_db": float(-10.0 * math.log10(max(t_des_peak, 1e-12))),
                "peak_er_db": float(10.0 * math.log10(max(t_des_peak, 1e-12) / max(worst_xt_peak, 1e-12))),
            })

        summary = {
            "status": "completed",
            "fsp_path": str(fsp_path),
            "fdtd_run_time_s": float(run_s),
            "max_t_fwd_builtin_diff": float(max_bi_diff),
            "n_wavelengths": int(wls_nm.size),
            "wavelengths_nm": [float(v) for v in wls_nm],
            "mean_desired_trans": float(np.mean([c["desired_trans"] for c in channels_out])),
            "min_desired_trans": float(np.min([c["desired_trans"] for c in channels_out])),
            "min_er_db": float(np.min([c["er_db"] for c in channels_out])),
            "max_xt_trans": float(np.max([c["worst_xt_trans"] for c in channels_out])),
            "channels": channels_out,
            "crosstalk_matrix_4x4": xt_matrix,
        }
        save_json(out_dir / "wdm4_eval_result.json", summary)
        np.savez_compressed(
            out_dir / "wdm4_spectrum_data.npz",
            wls_nm=wls_nm,
            t_ports_norm=t_ports_norm,
            t_src_norm=t_src_norm,
            t_total_norm=t_total_norm,
            in_fwd_src_norm=in_res["t_fwd_a"],
            reflection_te0=refl,
        )
        _plot_results(out_dir, summary, wls_nm, t_ports_norm, t_src_norm, field_data)
        save_json(out_dir / "status.json", {"status": "completed", "fdtd_run_time_s": float(run_s)})
        print(json.dumps(summary, indent=2), flush=True)
    except Exception:
        save_json(out_dir / "status.json", {"status": "failed", "traceback": traceback.format_exc()})
        raise
    finally:
        try:
            fdtd.close()
        except Exception:
            pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("self-test", "eval"), default="eval")
    p.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--lumerical-root", type=str, default=None)
    p.add_argument("--sim-time-fs", type=float, default=1000.0)
    p.add_argument("--mesh-accuracy", type=int, default=1)
    p.add_argument("--auto-shutoff-min", type=float, default=1.0e-5)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self-test":
        run_self_test(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
