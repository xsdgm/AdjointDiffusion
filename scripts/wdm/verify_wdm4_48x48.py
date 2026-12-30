#!/usr/bin/env python3
"""Verify the 48x48 um 4-ch 400/200 TFLN WDM binary design.

Runs:
  1. High-resolution (res=20) piecewise band-matched 2D BEI spectral scan across
     1510-1610 nm (41 points, 2.5 nm step) plus steady-state |Ey|^2 field maps
     at 1530, 1550, 1570, and 1590 nm.
  2. Publication-quality plots: binary layout, 4-ch spectrum (linear & dB),
     2x2 field maps, and Stage 1 + Stage 2 convergence history.
  3. Sidewall/DRC geometry audit for both 70-deg and 63-deg sidewalls.
  4. Optional full-vector 3D FDTD forward verification (res=10 z-aligned) at
     1530, 1550, 1570, 1590 nm +/- 5 nm.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import meep as mp
from mpi4py import MPI
import numpy as np
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guided_diffusion.pbs_builder import (
    apply_fixed_port_mask,
    build_pbs_geometry,
    build_stack_geometry,
    create_pbs_mediums,
    flatten_design_weights,
    get_cell_size,
    get_design_pixel_sizes_um,
    get_design_volume,
    get_monitor_volume,
    get_output_port_specs,
    get_pbs_mode_parity,
    get_source_size,
    get_transverse_port_layout,
    make_design_grid,
    select_pol_band,
)
from guided_diffusion.pbs_platform import get_pbs_platform_config
from guided_diffusion.process_mapping import offset_density


CHANNEL_COLORS = ["#2563eb", "#059669", "#d97706", "#dc2626"]
CHANNEL_WLS_NM = [1530, 1550, 1570, 1590]


def _load_binary(path: Path) -> np.ndarray:
    with np.load(path) as archive:
        key = "arr_0" if "arr_0" in archive.files else archive.files[0]
        arr = np.asarray(archive[key], dtype=np.float64)
    arr = np.squeeze(arr)
    if np.nanmax(arr) > 1.0:
        arr = arr / 255.0
    return (arr > 0.5).astype(np.float64)


def _run_forward_band(
    struct_top: np.ndarray,
    platform: str,
    band_center_um: float,
    eval_wls_um: list[float],
    resolution: int,
    max_run_time: float,
    record_field_wl_um: float | None = None,
    source_width: float = 0.25,
    subpixel_tol: float = 1e-3,
    subpixel_maxeval: int = 10000,
) -> dict:
    """Single forward Meep run extracting eigenmode power at multiple wavelengths."""
    os.environ["RESOLUTION"] = str(resolution)
    os.environ["PBS_SOURCE_WIDTH"] = str(source_width)
    os.environ["PBS_SUBPIXEL_TOL"] = str(subpixel_tol)
    os.environ["PBS_SUBPIXEL_MAXEVAL"] = str(subpixel_maxeval)

    cfg = get_pbs_platform_config(platform)
    dx, dy = get_design_pixel_sizes_um(cfg)
    if cfg.simulation_dim == 2 and str(getattr(cfg, "bei_design_reference_plane", "midplane")).lower() == "top":
        half_run_um = 0.5 * float(cfg.etch_depth_um) * float(np.tan(np.deg2rad(float(cfg.sidewall_angle_deg))))
        sim_struct = np.asarray(offset_density(struct_top, half_run_um, dx, dy), dtype=np.float64)
    else:
        sim_struct = struct_top

    sim_struct = apply_fixed_port_mask(sim_struct, cfg)
    fcen = 1.0 / band_center_um
    fwidth = source_width * fcen
    freqs = [1.0 / w for w in sorted(eval_wls_um, reverse=True)]
    sorted_wls = sorted(eval_wls_um, reverse=True)

    core, top_clad, bot_clad = create_pbs_mediums(mp, cfg, fcen)
    parity = get_pbs_mode_parity(mp, cfg, "TE")
    layout = get_transverse_port_layout(cfg)
    output_specs = get_output_port_specs(cfg)

    design_vars = mp.MaterialGrid(make_design_grid(mp, cfg), top_clad, core, grid_type="U_MEAN")
    design_vars.update_weights(flatten_design_weights(sim_struct, cfg))

    if cfg.simulation_dim == 3:
        pml = [
            mp.PML(cfg.pml_x or cfg.pml_thickness, direction=mp.X),
            mp.PML(cfg.pml_y or cfg.pml_thickness, direction=mp.Y),
            mp.PML(cfg.pml_z or cfg.pml_thickness, direction=mp.Z),
        ]
    else:
        pml = [
            mp.PML(cfg.pml_x or cfg.pml_thickness, direction=mp.X),
            mp.PML(cfg.pml_y or cfg.pml_thickness, direction=mp.Y),
        ]

    src_vol = mp.Volume(
        center=mp.Vector3(cfg.source_x, layout["input_center_y"], 0.0),
        size=get_source_size(mp, cfg),
    )

    def _make_src(band_idx: int):
        return mp.EigenModeSource(
            mp.GaussianSource(frequency=fcen, fwidth=fwidth),
            eig_parity=parity,
            eig_band=band_idx,
            direction=mp.NO_DIRECTION,
            eig_kpoint=mp.Vector3(cfg.kpoint_x, 0.0, 0.0),
            size=get_source_size(mp, cfg),
            center=mp.Vector3(cfg.source_x, layout["input_center_y"], 0.0),
        )

    sim = mp.Simulation(
        cell_size=get_cell_size(mp, cfg),
        boundary_layers=pml,
        geometry=build_stack_geometry(mp, cfg, core, top_clad, bot_clad)
        + build_pbs_geometry(mp, design_vars, cfg, core),
        sources=[_make_src(1)] if cfg.simulation_dim == 2 else [],
        eps_averaging=True,
        subpixel_tol=subpixel_tol,
        subpixel_maxeval=subpixel_maxeval,
        resolution=resolution,
        default_material=top_clad,
    )
    try:
        if cfg.simulation_dim == 3:
            src_band = select_pol_band(mp, sim, cfg, fcen, src_vol, "TE", parity)
            sim.change_sources([_make_src(src_band)])
        in_vol = get_monitor_volume(mp, cfg, cfg.monitor_x_in, layout["input_center_y"], layout["input_monitor_span_y"])
        in_band = select_pol_band(mp, sim, cfg, fcen, in_vol, "TE", parity)
        in_mon = sim.add_mode_monitor(freqs, mp.ModeRegion(volume=in_vol))

        out_mons = []
        out_bands = []
        for spec in output_specs:
            ov = get_monitor_volume(mp, cfg, cfg.monitor_x_out, spec["center_y"], spec["monitor_span_y"])
            out_bands.append(select_pol_band(mp, sim, cfg, fcen, ov, "TE", parity))
            out_mons.append(sim.add_mode_monitor(freqs, mp.ModeRegion(volume=ov)))

        dft_field = None
        if record_field_wl_um is not None and cfg.simulation_dim == 2:
            f_rec = 1.0 / record_field_wl_um
            dft_field = sim.add_dft_fields(
                [mp.Ey],
                f_rec,
                0.0,
                1,
                where=mp.Volume(center=mp.Vector3(), size=mp.Vector3(cfg.cell_size_x, cfg.cell_size_y, 0.0)),
            )

        t0 = time.time()
        sim.run(
            until_after_sources=mp.stop_when_dft_decayed(
                tol=1e-7,
                minimum_run_time=20.0,
                maximum_run_time=max_run_time,
            )
        )
        elapsed = time.time() - t0

        in_res = sim.get_eigenmode_coefficients(
            in_mon, [in_band], eig_parity=parity, kpoint_func=lambda f, n: mp.Vector3(cfg.kpoint_x, 0.0, 0.0)
        )
        a_in = np.asarray(in_res.alpha[0, :, 0])
        a_ref = np.asarray(in_res.alpha[0, :, 1])
        denom = np.abs(a_in) ** 2 + 1e-30
        refl = (np.abs(a_ref) ** 2 / denom).tolist()

        t_ports = []
        for mon, b in zip(out_mons, out_bands):
            ores = sim.get_eigenmode_coefficients(
                mon, [b], eig_parity=parity, kpoint_func=lambda f, n: mp.Vector3(cfg.kpoint_x, 0.0, 0.0)
            )
            a_out = np.asarray(ores.alpha[0, :, 0])
            t_ports.append((np.abs(a_out) ** 2 / denom).tolist())

        ey_power = None
        if dft_field is not None:
            ey = sim.get_dft_array(dft_field, mp.Ey, 0)
            if mp.am_master():
                ey_power = np.abs(np.asarray(ey, dtype=np.complex128)) ** 2

        return {
            "wavelengths_um": sorted_wls,
            "trans": t_ports,  # [port][wl_idx]
            "reflection": refl,
            "elapsed_s": elapsed,
            "ey_power": ey_power,
        }
    finally:
        sim.reset_meep()


def _geometry_audit(bin_mask: np.ndarray, cfg) -> dict:
    solid = bin_mask > 0.5
    void = ~solid
    _, n_solid = ndimage.label(solid)
    _, n_void = ndimage.label(void)
    dx, dy = get_design_pixel_sizes_um(cfg)
    # Count single-pixel isolated islands / holes (4-connected).
    lbl_s, ns = ndimage.label(solid)
    sizes_s = np.bincount(lbl_s.ravel())[1:] if ns > 0 else np.array([], dtype=int)
    lbl_v, nv = ndimage.label(void)
    sizes_v = np.bincount(lbl_v.ravel())[1:] if nv > 0 else np.array([], dtype=int)

    # Upsample 4x (25 nm/px) for exact Euclidean EDT sidewall & opening audits.
    upsample = 4
    solid_hi = np.repeat(np.repeat(solid, upsample, axis=0), upsample, axis=1)
    void_hi = ~solid_hi
    dx_hi = dx / upsample
    dy_hi = dy / upsample
    edt_void_um = ndimage.distance_transform_edt(void_hi, sampling=(dx_hi, dy_hi))
    edt_solid_um = ndimage.distance_transform_edt(solid_hi, sampling=(dx_hi, dy_hi))

    def _opening_retention(mask_hi: np.ndarray, edt_in_um: np.ndarray, diam_um: float) -> float:
        radius = 0.5 * diam_um
        eroded = edt_in_um >= radius
        if not np.any(eroded):
            return 0.0
        dist_from_eroded = ndimage.distance_transform_edt(~eroded, sampling=(dx_hi, dy_hi))
        opened = dist_from_eroded <= radius
        return float(np.sum(opened & mask_hi) / max(int(np.sum(mask_hi)), 1))

    sidewalls = {}
    for theta_deg in (70.0, 63.0):
        tan_vert = math.tan(math.radians(90.0 - theta_deg))
        mid_bias = 0.5 * float(cfg.etch_depth_um) * tan_vert
        bot_bias = float(cfg.etch_depth_um) * tan_vert
        mid_w = np.asarray(offset_density(solid.astype(float), mid_bias, dx, dy))
        bot_w = np.asarray(offset_density(solid.astype(float), bot_bias, dx, dy))
        bot_void = bot_w < 0.5
        mid_void = mid_w < 0.5
        _, n_bot_void = ndimage.label(bot_void)
        euclid_mid_void_hi = edt_void_um > mid_bias
        euclid_bot_void_hi = edt_void_um > bot_bias
        sidewalls[f"{int(theta_deg)}deg"] = {
            "lateral_bias_per_side_nm": bot_bias * 1000.0,
            "midplane_solid_fraction": float(np.mean(mid_w >= 0.5)),
            "meep_offset_midplane_void_survival": float(np.sum(mid_void) / max(int(np.sum(void)), 1)),
            "bottom_solid_fraction": float(np.mean(~bot_void)),
            "meep_offset_bottom_void_survival": float(np.sum(bot_void) / max(int(np.sum(void)), 1)),
            "bottom_void_components": int(n_bot_void),
            "euclid_midplane_void_survival": float(np.sum(euclid_mid_void_hi) / max(int(np.sum(void_hi)), 1)),
            "euclid_bottom_void_survival": float(np.sum(euclid_bot_void_hi) / max(int(np.sum(void_hi)), 1)),
            "euclid_bottom_solid_fraction": float(1.0 - np.mean(euclid_bot_void_hi)),
        }

    return {
        "shape": list(solid.shape),
        "pixel_size_nm": [dx * 1000.0, dy * 1000.0],
        "edt_upsample": upsample,
        "edt_pixel_size_nm": [dx_hi * 1000.0, dy_hi * 1000.0],
        "solid_fraction": float(np.mean(solid)),
        "solid_components": int(n_solid),
        "void_components": int(n_void),
        "single_pixel_solid_islands": int(np.sum(sizes_s == 1)),
        "single_pixel_void_holes": int(np.sum(sizes_v == 1)),
        "small_solid_islands_le4px": int(np.sum(sizes_s <= 4)),
        "small_void_holes_le4px": int(np.sum(sizes_v <= 4)),
        "solid_ge_150nm_frac": _opening_retention(solid_hi, edt_solid_um, 0.150),
        "void_ge_150nm_frac": _opening_retention(void_hi, edt_void_um, 0.150),
        "solid_ge_200nm_frac": _opening_retention(solid_hi, edt_solid_um, 0.200),
        "void_ge_200nm_frac": _opening_retention(void_hi, edt_void_um, 0.200),
        "sidewalls": sidewalls,
    }


def _plot_all(
    fig_dir: Path,
    bin_mask: np.ndarray,
    spectrum: dict,
    fields: list[np.ndarray],
    cfg,
    stage1_csv: Path | None,
    stage2_csv: Path | None,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})

    # 1. Crisp B&W binary layout with 5 um scale bar and external waveguides.
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.set_facecolor("white")
    # Display with solid = black, void = white (matching lithography mask / screenshot).
    ax.imshow(
        1.0 - bin_mask.T,
        origin="lower",
        extent=[-24.0, 24.0, -24.0, 24.0],
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    # Input waveguide
    ax.add_patch(Rectangle((-29.5, -0.4), 5.5, 0.8, facecolor="black", edgecolor="none"))
    ax.text(-29.2, 1.3, "Input\n(TE0)", fontsize=9, fontweight="bold", va="bottom")
    # 4 output waveguides
    for idx, (spec, wl_nm, col) in enumerate(zip(get_output_port_specs(cfg), CHANNEL_WLS_NM, CHANNEL_COLORS)):
        cy = spec["center_y"]
        ax.add_patch(Rectangle((24.0, cy - 0.4), 5.5, 0.8, facecolor="black", edgecolor="none"))
        ax.text(29.8, cy, f"P{idx+1}: {wl_nm} nm", color=col, fontsize=9, fontweight="bold", va="center")
    # 5 um scale bar
    ax.plot([-22.0, -17.0], [-21.5, -21.5], color="black", lw=3.0)
    ax.text(-19.5, -20.5, "5 um", fontsize=9, fontweight="bold", ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(-30.0, 36.0)
    ax.set_ylim(-25.5, 25.5)
    ax.set_aspect("equal")
    ax.set_title("48x48 um2 4-ch X-cut TFLN WDM (400/200 nm, 70° Top Mask)", fontsize=11, fontweight="bold")
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    fig.tight_layout()
    fig.savefig(fig_dir / "layout_48x48_binary.png", dpi=220)
    plt.close(fig)

    # 2. Broadband 4-channel spectrum (linear & dB).
    wls_nm = np.array(spectrum["wavelengths_um"]) * 1000.0
    t_mat = np.array(spectrum["trans"])  # shape (4, N)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 6.4), sharex=True)
    for k in range(4):
        ax1.plot(wls_nm, t_mat[k] * 100.0, color=CHANNEL_COLORS[k], lw=2.0, label=f"P{k+1} ({CHANNEL_WLS_NM[k]} nm)")
        ax2.plot(wls_nm, 10.0 * np.log10(np.maximum(t_mat[k], 1e-6)), color=CHANNEL_COLORS[k], lw=2.0, label=f"P{k+1} ({CHANNEL_WLS_NM[k]} nm)")
        ax1.axvline(CHANNEL_WLS_NM[k], color=CHANNEL_COLORS[k], ls="--", lw=0.9, alpha=0.5)
        ax2.axvline(CHANNEL_WLS_NM[k], color=CHANNEL_COLORS[k], ls="--", lw=0.9, alpha=0.5)
    ax1.set_ylabel("Transmission (%)")
    ax1.set_ylim(0, 100)
    ax1.grid(True, alpha=0.3)
    ax1.legend(ncol=4, loc="upper center", fontsize=8.5, frameon=True)
    ax1.set_title("2D BEI High-Res (res=20) Broadband Spectrum — 48x48 um2 TFLN 400/200 WDM", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Transmission (dB)")
    ax2.set_xlabel("Wavelength (nm)")
    ax2.set_ylim(-35, 1)
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "spectrum_4ch_2d_res20.png", dpi=200)
    plt.close(fig)

    # 3. 2x2 steady-state |Ey|^2 field maps.
    if len(fields) == 4 and all(f is not None for f in fields):
        fig, axes = plt.subplots(2, 2, figsize=(10.4, 9.2))
        extent_cell = [-cfg.cell_size_x / 2, cfg.cell_size_x / 2, -cfg.cell_size_y / 2, cfg.cell_size_y / 2]
        for k, ax in enumerate(axes.ravel()):
            fp = fields[k].T
            vmax = float(np.percentile(fp, 99.6)) + 1e-12
            ax.imshow(fp, origin="lower", extent=extent_cell, cmap="inferno", vmin=0.0, vmax=vmax)
            ax.contour(
                np.linspace(-24, 24, bin_mask.shape[0]),
                np.linspace(-24, 24, bin_mask.shape[1]),
                bin_mask.T,
                levels=[0.5],
                colors="white",
                linewidths=0.35,
                alpha=0.45,
            )
            ch_t = spectrum["channel_summary"][k]["desired_trans"] * 100.0
            ch_er = spectrum["channel_summary"][k]["er_db"]
            ax.set_title(
                f"lambda = {CHANNEL_WLS_NM[k]} nm -> P{k+1} (T={ch_t:.1f}%, ER={ch_er:.1f} dB)",
                fontsize=10,
                fontweight="bold",
                color=CHANNEL_COLORS[k],
            )
            ax.set_xlim(-27, 27)
            ax.set_ylim(-24, 24)
            ax.set_xlabel("x (um)")
            ax.set_ylabel("y (um)")
        fig.suptitle("Steady-State |Ey|^2 Field Maps (2D BEI, res=20)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "fields_4ch_2d_res20.png", dpi=200)
        plt.close(fig)

    # 4. Convergence history.
    rows = []
    offset = 0
    for csv_path, tag in ((stage1_csv, "S1"), (stage2_csv, "S2")):
        if csv_path is not None and csv_path.is_file():
            with csv_path.open("r", encoding="utf-8") as f:
                stage_rows = list(csv.DictReader(f))
            for r in stage_rows:
                r["_global_iter"] = offset + int(r["iteration"])
                r["_stage_tag"] = tag
                rows.append(r)
            if stage_rows:
                offset += int(stage_rows[-1]["iteration"])
    if rows:
        it = np.array([r["_global_iter"] for r in rows])
        fom = np.array([float(r["fom"]) for r in rows])
        max_xt = np.array([float(r["max_xt"]) * 100.0 for r in rows])
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8.2, 7.6), sharex=True)
        ax1.plot(it, fom, color="#111827", lw=2.0)
        ax1.set_ylabel("4-ch Mean Quadratic FOM")
        ax1.grid(True, alpha=0.3)
        ax1.set_title("Optimization Convergence (Stage 1 res=10 + Stage 2 res=15)", fontsize=11, fontweight="bold")
        for k in range(4):
            tk = np.array([float(r[f"t{k}"]) * 100.0 for r in rows])
            ax2.plot(it, tk, color=CHANNEL_COLORS[k], lw=1.6, label=f"P{k+1} ({CHANNEL_WLS_NM[k]} nm)")
        ax2.set_ylabel("Target T (%)")
        ax2.set_ylim(0, 100)
        ax2.grid(True, alpha=0.3)
        ax2.legend(ncol=4, fontsize=8.5, loc="lower right")
        ax3.plot(it, max_xt, color="#b91c1c", lw=1.8, label="Worst-port crosstalk")
        ax3.set_ylabel("Max XT (%)")
        ax3.set_xlabel("Global Iteration")
        ax3.grid(True, alpha=0.3)
        if stage1_csv is not None and stage1_csv.is_file() and stage2_csv is not None and stage2_csv.is_file():
            with stage1_csv.open("r", encoding="utf-8") as f:
                s1_len = len(list(csv.DictReader(f)))
            for ax in (ax1, ax2, ax3):
                ax.axvline(s1_len + 0.5, color="#6b7280", ls="--", lw=1.2)
        fig.tight_layout()
        fig.savefig(fig_dir / "convergence_history.png", dpi=200)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary-npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--platform-2d", default="tfln_xcut_bei_400_200_wdm4_48x48")
    parser.add_argument("--platform-3d", default="tfln_xcut_400_200_wdm4_48x48_3d")
    parser.add_argument("--resolution-2d", type=int, default=20)
    parser.add_argument("--max-run-time-2d", type=float, default=450.0)
    parser.add_argument("--run-3d", action="store_true")
    parser.add_argument("--resolution-3d", type=int, default=10)
    parser.add_argument("--max-run-time-3d", type=float, default=260.0)
    parser.add_argument("--stage1-csv", type=Path, default=None)
    parser.add_argument("--stage2-csv", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mp.verbosity(0)
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    comm.Barrier()

    cfg2 = get_pbs_platform_config(args.platform_2d)
    bin_mask = _load_binary(args.binary_npz)
    bin_mask = apply_fixed_port_mask(bin_mask, cfg2)

    # 1. Geometry audit on rank 0.
    if rank == 0:
        geom_audit = _geometry_audit(bin_mask, cfg2)
        (args.out_dir / "geometry_audit.json").write_text(
            json.dumps(geom_audit, indent=2) + "\n", encoding="utf-8"
        )
        print("[verify] geometry_audit:", json.dumps(geom_audit), flush=True)

    # 2. Piecewise band-matched 2D BEI 41-point scan (1510-1610 nm, 2.5 nm step).
    all_wls = [round(1.510 + 0.0025 * i, 6) for i in range(41)]
    bands = [
        (1.53, [w for w in all_wls if w <= 1.540 + 1e-9]),
        (1.55, [w for w in all_wls if 1.540 + 1e-9 < w <= 1.560 + 1e-9]),
        (1.57, [w for w in all_wls if 1.560 + 1e-9 < w <= 1.580 + 1e-9]),
        (1.59, [w for w in all_wls if w > 1.580 + 1e-9]),
    ]
    stitched_wls = []
    stitched_trans = [[], [], [], []]
    stitched_refl = []
    fields_2d = []
    for band_center, band_wls in bands:
        res_band = _run_forward_band(
            struct_top=bin_mask,
            platform=args.platform_2d,
            band_center_um=band_center,
            eval_wls_um=band_wls,
            resolution=args.resolution_2d,
            max_run_time=args.max_run_time_2d,
            record_field_wl_um=band_center,
        )
        if rank == 0:
            print(
                f"[verify-2d] band={band_center:.2f} um n_pts={len(band_wls)} "
                f"elapsed={res_band['elapsed_s']:.1f}s",
                flush=True,
            )
            # Re-order ascending wavelength.
            order = np.argsort(res_band["wavelengths_um"])
            for idx in order:
                stitched_wls.append(res_band["wavelengths_um"][idx])
                stitched_refl.append(res_band["reflection"][idx])
                for p in range(4):
                    stitched_trans[p].append(res_band["trans"][p][idx])
            fields_2d.append(res_band["ey_power"])

    if rank == 0:
        order = np.argsort(stitched_wls)
        stitched_wls = [stitched_wls[i] for i in order]
        stitched_refl = [stitched_refl[i] for i in order]
        stitched_trans = [[stitched_trans[p][i] for i in order] for p in range(4)]

        ch_summary = []
        for k, wl_target in enumerate((1.53, 1.55, 1.57, 1.59)):
            idx = int(np.argmin(np.abs(np.array(stitched_wls) - wl_target)))
            t_des = stitched_trans[k][idx]
            others = [stitched_trans[j][idx] for j in range(4) if j != k]
            worst_xt = max(others)
            total_xt = sum(others)
            peak_idx = int(np.argmax(stitched_trans[k]))
            ch_summary.append({
                "channel": k + 1,
                "target_wl_nm": int(round(wl_target * 1000)),
                "desired_trans": float(t_des),
                "il_db": float(-10.0 * math.log10(max(t_des, 1e-12))),
                "worst_xt_trans": float(worst_xt),
                "worst_xt_db": float(10.0 * math.log10(max(worst_xt, 1e-12) / max(t_des, 1e-12))),
                "total_xt_db": float(10.0 * math.log10(max(total_xt, 1e-12) / max(t_des, 1e-12))),
                "er_db": float(10.0 * math.log10(max(t_des, 1e-12) / max(worst_xt, 1e-12))),
                "reflection": float(stitched_refl[idx]),
                "peak_wl_nm": float(stitched_wls[peak_idx] * 1000.0),
                "peak_trans": float(stitched_trans[k][peak_idx]),
                "all_port_trans": [float(stitched_trans[p][idx]) for p in range(4)],
            })

        spectrum_payload = {
            "platform": args.platform_2d,
            "resolution": args.resolution_2d,
            "wavelengths_um": stitched_wls,
            "trans": stitched_trans,
            "reflection": stitched_refl,
            "channel_summary": ch_summary,
        }
        (args.out_dir / "spectrum_2d_res20.json").write_text(
            json.dumps(spectrum_payload, indent=2) + "\n", encoding="utf-8"
        )
        with (args.out_dir / "spectrum_2d_res20.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["wavelength_nm", "P1_1530", "P2_1550", "P3_1570", "P4_1590", "reflection"])
            for i, w in enumerate(stitched_wls):
                writer.writerow([
                    f"{w*1000:.2f}",
                    f"{stitched_trans[0][i]:.6f}",
                    f"{stitched_trans[1][i]:.6f}",
                    f"{stitched_trans[2][i]:.6f}",
                    f"{stitched_trans[3][i]:.6f}",
                    f"{stitched_refl[i]:.6f}",
                ])

        _plot_all(
            fig_dir=args.out_dir / "figures",
            bin_mask=bin_mask,
            spectrum=spectrum_payload,
            fields=fields_2d,
            cfg=cfg2,
            stage1_csv=args.stage1_csv,
            stage2_csv=args.stage2_csv,
        )
        print("[verify-2d] summary:", json.dumps(ch_summary, indent=2), flush=True)

    # 3. Optional full-vector 3D FDTD verification (+/-15 nm sweep, 2.5 nm step).
    if args.run_3d:
        summary_3d = []
        for k, wl_center in enumerate((1.53, 1.55, 1.57, 1.59)):
            eval_wls = [round(wl_center + 0.0025 * m, 6) for m in range(-6, 7)]
            res3 = _run_forward_band(
                struct_top=bin_mask,
                platform=args.platform_3d,
                band_center_um=wl_center,
                eval_wls_um=eval_wls,
                resolution=args.resolution_3d,
                max_run_time=args.max_run_time_3d,
                record_field_wl_um=None,
                source_width=0.20,
                subpixel_tol=0.01,
                subpixel_maxeval=1000,
            )
            if rank == 0:
                wls_s = res3["wavelengths_um"]
                order = np.argsort(wls_s)
                wls_asc = [float(wls_s[i]) for i in order]
                t_sweep = [[float(res3["trans"][p][i]) for i in order] for p in range(4)]
                refl_sweep = [float(res3["reflection"][i]) for i in order]

                idx_c = int(np.argmin(np.abs(np.array(wls_asc) - wl_center)))
                t_at_c = [t_sweep[p][idx_c] for p in range(4)]
                t_des = t_at_c[k]
                worst_xt = max(t_at_c[j] for j in range(4) if j != k)
                t_des_sweep = t_sweep[k]
                peak_idx = int(np.argmax(t_des_sweep))
                t_at_peak = [t_sweep[p][peak_idx] for p in range(4)]
                t_des_peak = t_at_peak[k]
                worst_xt_peak = max(t_at_peak[j] for j in range(4) if j != k)
                peak_wl_nm = round(wls_asc[peak_idx] * 1000.0, 2)
                peak_shift_nm = round((wls_asc[peak_idx] - wl_center) * 1000.0, 2)

                entry = {
                    "channel": k + 1,
                    "target_wl_nm": int(round(wl_center * 1000)),
                    "eval_wls_nm": [round(w * 1000.0, 2) for w in wls_asc],
                    "desired_trans": float(t_des),
                    "il_db": float(-10.0 * math.log10(max(t_des, 1e-12))),
                    "worst_xt_trans": float(worst_xt),
                    "worst_xt_db": float(10.0 * math.log10(max(worst_xt, 1e-12) / max(t_des, 1e-12))),
                    "er_db": float(10.0 * math.log10(max(t_des, 1e-12) / max(worst_xt, 1e-12))),
                    "reflection": float(refl_sweep[idx_c]),
                    "all_port_trans_center": t_at_c,
                    "all_port_trans_sweep": t_sweep,
                    "reflection_sweep": refl_sweep,
                    "desired_trans_pm5nm": [
                        t_sweep[k][i]
                        for i, w in enumerate(wls_asc)
                        if abs(w - wl_center) <= 0.005 + 1e-9
                    ],
                    "peak_wl_nm": peak_wl_nm,
                    "peak_shift_nm": peak_shift_nm,
                    "peak_desired_trans": float(t_des_peak),
                    "peak_il_db": float(-10.0 * math.log10(max(t_des_peak, 1e-12))),
                    "peak_worst_xt_trans": float(worst_xt_peak),
                    "peak_er_db": float(10.0 * math.log10(max(t_des_peak, 1e-12) / max(worst_xt_peak, 1e-12))),
                    "peak_all_port_trans": t_at_peak,
                    "best_neigh_wl_nm": peak_wl_nm,
                    "best_neigh_shift_nm": peak_shift_nm,
                    "elapsed_s": float(res3["elapsed_s"]),
                }
                summary_3d.append(entry)
                print(
                    f"[verify-3d] ch{k+1} ({int(round(wl_center*1000))} nm): "
                    f"T={t_des*100:.2f}% IL={entry['il_db']:.2f}dB "
                    f"worstXT={worst_xt*100:.2f}% ER={entry['er_db']:.2f}dB | "
                    f"peak={peak_wl_nm:.1f}nm ({peak_shift_nm:+.1f}nm) "
                    f"T_peak={t_des_peak*100:.2f}% ER_peak={entry['peak_er_db']:.2f}dB "
                    f"dt={res3['elapsed_s']:.1f}s",
                    flush=True,
                )
        if rank == 0:
            payload_3d = {
                "platform": args.platform_3d,
                "resolution": args.resolution_3d,
                "max_run_time": args.max_run_time_3d,
                "channels": summary_3d,
            }
            (args.out_dir / "verification_3d_res10.json").write_text(
                json.dumps(payload_3d, indent=2) + "\n", encoding="utf-8"
            )
            fig_dir = args.out_dir / "figures"
            fig_dir.mkdir(parents=True, exist_ok=True)
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.4, 6.4), sharex=True)
            for k, entry in enumerate(summary_3d):
                w_nm = np.array(entry["eval_wls_nm"], dtype=np.float64)
                t_sw = np.array(entry["all_port_trans_sweep"], dtype=np.float64)
                ax1.plot(w_nm, t_sw[k] * 100.0, color=CHANNEL_COLORS[k], lw=2.0, marker="o", ms=3.5,
                         label=f"P{k+1} ({entry['target_wl_nm']} nm)")
                ax2.plot(w_nm, 10.0 * np.log10(np.maximum(t_sw[k], 1e-6)), color=CHANNEL_COLORS[k], lw=2.0, marker="o", ms=3.5,
                         label=f"P{k+1} ({entry['target_wl_nm']} nm)")
                for j in range(4):
                    if j != k:
                        ax1.plot(w_nm, t_sw[j] * 100.0, color=CHANNEL_COLORS[j], lw=0.8, alpha=0.35, ls=":")
                        ax2.plot(w_nm, 10.0 * np.log10(np.maximum(t_sw[j], 1e-6)), color=CHANNEL_COLORS[j], lw=0.8, alpha=0.35, ls=":")
                ax1.axvline(entry["target_wl_nm"], color=CHANNEL_COLORS[k], ls="--", lw=0.9, alpha=0.55)
                ax2.axvline(entry["target_wl_nm"], color=CHANNEL_COLORS[k], ls="--", lw=0.9, alpha=0.55)
                ax1.plot([entry["peak_wl_nm"]], [entry["peak_desired_trans"] * 100.0], marker="*", ms=10,
                         color=CHANNEL_COLORS[k], markeredgecolor="black", markeredgewidth=0.6, zorder=5)
                ax2.plot([entry["peak_wl_nm"]], [10.0 * math.log10(max(entry["peak_desired_trans"], 1e-6))], marker="*", ms=10,
                         color=CHANNEL_COLORS[k], markeredgecolor="black", markeredgewidth=0.6, zorder=5)
            ax1.set_ylabel("Transmission (%)")
            ax1.set_ylim(0, 100)
            ax1.grid(True, alpha=0.3)
            ax1.legend(ncol=4, loc="upper center", fontsize=8.5, frameon=True)
            ax1.set_title(
                f"Full-Vector 3D FDTD (res={args.resolution_3d}) +/-15 nm Passbands — 48x48 um2 TFLN 400/200 WDM",
                fontsize=11,
                fontweight="bold",
            )
            ax2.set_ylabel("Transmission (dB)")
            ax2.set_xlabel("Wavelength (nm)")
            ax2.set_ylim(-35, 1)
            ax2.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(fig_dir / "spectrum_4ch_3d_res10.png", dpi=200)
            plt.close(fig)

    comm.Barrier()


if __name__ == "__main__":
    main()
