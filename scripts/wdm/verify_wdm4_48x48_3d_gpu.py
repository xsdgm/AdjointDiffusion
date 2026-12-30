#!/usr/bin/env python3
"""Exact 4-band 3D gpmeep verification + 6-face closed-box power audit + plots.

For a strict binary {0, 1} 48x48 um2 400/200 nm X-cut TFLN 4-ch WDM mask:
  1. Geometry / DRC audit with 4x-upsampled (25 nm/px) Euclidean EDT (70 & 63 deg).
  2. 4 independent exact-Zelmon-dispersion 3D FDTD GPU runs (1530/1550/1570/1590 nm):
       - +/-15 nm passband sweep (13 pts, 2.5 nm step) for TE0 (+ TM0 cross-pol)
       - 6-face closed-box Poynting flux power audit at wl_c +/- 5 nm & wl_c
       - Mid-film (z=0.0) DFT |Ey|^2 and |Ez|^2 field maps at wl_c
  3. Publication-quality plots: binary layout, 4-ch 3D spectrum, 2x2 z=0 fields,
     4-ch stacked power budget, and 100-eval convergence history.
"""

from __future__ import annotations

import argparse
import csv
import gc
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
from meep import backend_policy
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
CHANNEL_WLS_UM = [1.53, 1.55, 1.57, 1.59]


def _load_binary(path: Path) -> np.ndarray:
    with np.load(path) as archive:
        key = "arr_0" if "arr_0" in archive.files else archive.files[0]
        arr = np.asarray(archive[key], dtype=np.float64)
    arr = np.squeeze(arr)
    if np.nanmax(arr) > 1.0:
        arr = arr / 255.0
    return (arr > 0.5).astype(np.float64)


def _atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _call_with_guard(fn):
    try:
        return fn()
    except backend_policy.BackendRecommendationMismatch as mismatch:
        print(f"[gpmeep] acknowledging recommendation mismatch: {mismatch}", flush=True)
        mp.gpu.acknowledge_backend_mismatch(
            mismatch.challenge,
            reason="3D exact 4-band verification & power audit",
            scope="process",
        )
        return fn()


def _geom_bounds(cfg) -> dict:
    sx = float(cfg.design_region_size_x_um or cfg.design_region_size_um)
    sy = float(cfg.design_region_size_y_um or cfg.design_region_size_um)
    hx, hy = 0.5 * sx, 0.5 * sy
    box_x_in = float(cfg.monitor_x_in)
    box_x_out = float(cfg.monitor_x_out)
    box_lx = box_x_out - box_x_in
    box_cx = 0.5 * (box_x_in + box_x_out)
    box_hy = hy + 1.5
    box_ly = 2.0 * box_hy
    box_hz = 0.90
    box_lz = 2.0 * box_hz
    pml_x = float(cfg.pml_x or cfg.pml_thickness)
    pml_y = float(cfg.pml_y or cfg.pml_thickness)
    field_lx = float(cfg.cell_size_x) - 2.0 * pml_x
    field_ly = float(cfg.cell_size_y) - 2.0 * pml_y
    return {
        "sx": sx, "sy": sy, "hx": hx, "hy": hy,
        "box_x_in": box_x_in, "box_x_out": box_x_out,
        "box_lx": box_lx, "box_cx": box_cx,
        "box_hy": box_hy, "box_ly": box_ly,
        "box_hz": box_hz, "box_lz": box_lz,
        "field_lx": field_lx, "field_ly": field_ly,
    }


def _add_single_flux(sim, freq: float, center, size, weight: float = 1.0):
    return sim.add_flux(
        float(freq),
        0.0,
        1,
        mp.FluxRegion(center=center, size=size, weight=float(weight)),
    )


def _flux_scalar(mon) -> float:
    return float(np.asarray(mp.get_fluxes(mon), dtype=np.float64)[0])


def _geometry_audit(bin_mask: np.ndarray, cfg) -> dict:
    solid = bin_mask > 0.5
    void = ~solid
    _, n_solid = ndimage.label(solid)
    _, n_void = ndimage.label(void)
    dx, dy = get_design_pixel_sizes_um(cfg)

    lbl_s, ns = ndimage.label(solid)
    sizes_s = np.bincount(lbl_s.ravel())[1:] if ns > 0 else np.array([], dtype=int)
    lbl_v, nv = ndimage.label(void)
    sizes_v = np.bincount(lbl_v.ravel())[1:] if nv > 0 else np.array([], dtype=int)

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
        "solid_ge_220nm_frac": _opening_retention(solid_hi, edt_solid_um, 0.220),
        "void_ge_220nm_frac": _opening_retention(void_hi, edt_void_um, 0.220),
        "solid_ge_300nm_frac": _opening_retention(solid_hi, edt_solid_um, 0.300),
        "void_ge_300nm_frac": _opening_retention(void_hi, edt_void_um, 0.300),
        "sidewalls": sidewalls,
    }


def _run_channel_3d_verify_and_audit(
    bin_mask: np.ndarray,
    cfg,
    ch_idx: int,
    resolution: int,
    max_run_time: float,
    source_width: float = 0.20,
    subpixel_tol: float = 0.01,
    subpixel_maxeval: int = 1000,
) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    os.environ["RESOLUTION"] = str(resolution)
    os.environ["PBS_SOURCE_WIDTH"] = str(source_width)
    os.environ["PBS_SUBPIXEL_TOL"] = str(subpixel_tol)
    os.environ["PBS_SUBPIXEL_MAXEVAL"] = str(subpixel_maxeval)

    wl_center_um = CHANNEL_WLS_UM[ch_idx]
    fcen = 1.0 / wl_center_um
    fwidth = source_width * fcen

    # +/-15 nm sweep (13 pts, 2.5 nm step), descending wavelength -> ascending frequency.
    sweep_wls_um = sorted([round(wl_center_um + 0.0025 * m, 6) for m in range(-6, 7)], reverse=True)
    freqs = [1.0 / w for w in sweep_wls_um]
    audit_offsets = (-0.005, 0.0, 0.005)
    audit_indices = [
        int(np.argmin(np.abs(np.array(sweep_wls_um) - (wl_center_um + off))))
        for off in audit_offsets
    ]
    # Keep audit wavelengths sorted descending (matching sweep_wls_um order).
    audit_indices = sorted(set(audit_indices))

    core, top_clad, bot_clad = create_pbs_mediums(mp, cfg, fcen)
    parity_te = get_pbs_mode_parity(mp, cfg, "TE")
    parity_tm = get_pbs_mode_parity(mp, cfg, "TM")
    layout = get_transverse_port_layout(cfg)
    output_specs = get_output_port_specs(cfg)

    design_vars = mp.MaterialGrid(make_design_grid(mp, cfg), top_clad, core, grid_type="U_MEAN")
    design_vars.update_weights(flatten_design_weights(bin_mask, cfg))

    pml = [
        mp.PML(cfg.pml_x or cfg.pml_thickness, direction=mp.X),
        mp.PML(cfg.pml_y or cfg.pml_thickness, direction=mp.Y),
        mp.PML(cfg.pml_z or cfg.pml_thickness, direction=mp.Z),
    ]
    src_vol = mp.Volume(
        center=mp.Vector3(cfg.source_x, layout["input_center_y"], 0.0),
        size=get_source_size(mp, cfg),
    )

    def _make_src(band_idx: int):
        return mp.EigenModeSource(
            mp.GaussianSource(frequency=fcen, fwidth=fwidth),
            eig_parity=parity_te,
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
        sources=[],
        eps_averaging=True,
        subpixel_tol=subpixel_tol,
        subpixel_maxeval=subpixel_maxeval,
        resolution=resolution,
        default_material=top_clad,
    )

    try:
        src_band = select_pol_band(mp, sim, cfg, fcen, src_vol, "TE", parity_te)
        sim.change_sources([_make_src(src_band)])

        in_vol = get_monitor_volume(
            mp, cfg, cfg.monitor_x_in, layout["input_center_y"], layout["input_monitor_span_y"]
        )
        in_band_te = select_pol_band(mp, sim, cfg, fcen, in_vol, "TE", parity_te)
        in_mon = sim.add_mode_monitor(freqs, mp.ModeRegion(volume=in_vol))

        out_mons = []
        out_bands_te = []
        out_bands_tm = []
        for spec in output_specs:
            ov = get_monitor_volume(mp, cfg, cfg.monitor_x_out, spec["center_y"], spec["monitor_span_y"])
            out_bands_te.append(select_pol_band(mp, sim, cfg, fcen, ov, "TE", parity_te))
            out_bands_tm.append(select_pol_band(mp, sim, cfg, fcen, ov, "TM", parity_tm))
            out_mons.append(sim.add_mode_monitor(freqs, mp.ModeRegion(volume=ov)))

        # Closed 6-face Poynting flux box strictly inside non-PML region.
        gb = _geom_bounds(cfg)
        flux_mons = {}
        for fi in audit_indices:
            f = freqs[fi]
            flux_mons[fi] = {
                "x_in": _add_single_flux(sim, f, mp.Vector3(gb["box_x_in"], 0.0, 0.0), mp.Vector3(0.0, gb["box_ly"], gb["box_lz"]), +1.0),
                "x_out": _add_single_flux(sim, f, mp.Vector3(gb["box_x_out"], 0.0, 0.0), mp.Vector3(0.0, gb["box_ly"], gb["box_lz"]), +1.0),
                "y_plus": _add_single_flux(sim, f, mp.Vector3(gb["box_cx"], +gb["box_hy"], 0.0), mp.Vector3(gb["box_lx"], 0.0, gb["box_lz"]), +1.0),
                "y_minus": _add_single_flux(sim, f, mp.Vector3(gb["box_cx"], -gb["box_hy"], 0.0), mp.Vector3(gb["box_lx"], 0.0, gb["box_lz"]), -1.0),
                "z_plus": _add_single_flux(sim, f, mp.Vector3(gb["box_cx"], 0.0, +gb["box_hz"]), mp.Vector3(gb["box_lx"], gb["box_ly"], 0.0), +1.0),
                "z_minus": _add_single_flux(sim, f, mp.Vector3(gb["box_cx"], 0.0, -gb["box_hz"]), mp.Vector3(gb["box_lx"], gb["box_ly"], 0.0), -1.0),
            }

        dft_field = sim.add_dft_fields(
            [mp.Ey, mp.Ez],
            fcen,
            0.0,
            1,
            where=mp.Volume(center=mp.Vector3(0.0, 0.0, 0.0), size=mp.Vector3(gb["field_lx"], gb["field_ly"], 0.0)),
        )

        t0 = time.perf_counter()
        _call_with_guard(
            lambda: sim.run(
                until_after_sources=mp.stop_when_dft_decayed(
                    tol=1e-7,
                    minimum_run_time=20.0,
                    maximum_run_time=max_run_time,
                )
            )
        )
        elapsed_s = time.perf_counter() - t0

        kfunc = lambda f, n: mp.Vector3(cfg.kpoint_x, 0.0, 0.0)
        in_res = sim.get_eigenmode_coefficients(in_mon, [in_band_te], eig_parity=parity_te, kpoint_func=kfunc)
        a_in = np.asarray(in_res.alpha[0, :, 0])
        a_ref = np.asarray(in_res.alpha[0, :, 1])
        p_in_mode = np.abs(a_in) ** 2
        p_ref_mode = np.abs(a_ref) ** 2

        out_te_pow = []
        out_tm_pow = []
        for mon, b_te, b_tm in zip(out_mons, out_bands_te, out_bands_tm):
            r_te = sim.get_eigenmode_coefficients(mon, [b_te], eig_parity=parity_te, kpoint_func=kfunc)
            r_tm = sim.get_eigenmode_coefficients(mon, [b_tm], eig_parity=parity_tm, kpoint_func=kfunc)
            out_te_pow.append(np.abs(np.asarray(r_te.alpha[0, :, 0])) ** 2)
            out_tm_pow.append(np.abs(np.asarray(r_tm.alpha[0, :, 0])) ** 2)

        flux_vals = {fi: {k: _flux_scalar(m) for k, m in fm.items()} for fi, fm in flux_mons.items()}
        ey_arr = np.asarray(sim.get_dft_array(dft_field, mp.Ey, 0), dtype=np.complex128)
        ez_arr = np.asarray(sim.get_dft_array(dft_field, mp.Ez, 0), dtype=np.complex128)
        ey2 = np.abs(ey_arr) ** 2
        ez2 = np.abs(ez_arr) ** 2
        ez_over_ey_sum = float(np.sum(ez2) / max(float(np.sum(ey2)), 1e-30))
        ez_over_ey_max = float(np.max(ez2) / max(float(np.max(ey2)), 1e-30))

        # Assemble ascending-wavelength spectrum entry.
        order = np.argsort(sweep_wls_um)
        wls_asc = [float(sweep_wls_um[i]) for i in order]
        t_sweep = [[float(out_te_pow[p][i] / (p_in_mode[i] + 1e-30)) for i in order] for p in range(4)]
        tm_sweep = [[float(out_tm_pow[p][i] / (p_in_mode[i] + 1e-30)) for i in order] for p in range(4)]
        refl_sweep = [float(p_ref_mode[i] / (p_in_mode[i] + 1e-30)) for i in order]

        idx_c = int(np.argmin(np.abs(np.array(wls_asc) - wl_center_um)))
        t_at_c = [t_sweep[p][idx_c] for p in range(4)]
        t_des = t_at_c[ch_idx]
        worst_xt = max(t_at_c[j] for j in range(4) if j != ch_idx)
        peak_idx = int(np.argmax(t_sweep[ch_idx]))
        t_at_peak = [t_sweep[p][peak_idx] for p in range(4)]
        t_des_peak = t_at_peak[ch_idx]
        worst_xt_peak = max(t_at_peak[j] for j in range(4) if j != ch_idx)
        peak_wl_nm = round(wls_asc[peak_idx] * 1000.0, 2)
        peak_shift_nm = round((wls_asc[peak_idx] - wl_center_um) * 1000.0, 2)

        spec_entry = {
            "channel": ch_idx + 1,
            "target_wl_nm": CHANNEL_WLS_NM[ch_idx],
            "eval_wls_nm": [round(w * 1000.0, 2) for w in wls_asc],
            "desired_trans": float(t_des),
            "il_db": float(-10.0 * math.log10(max(t_des, 1e-12))),
            "worst_xt_trans": float(worst_xt),
            "worst_xt_db": float(10.0 * math.log10(max(worst_xt, 1e-12) / max(t_des, 1e-12))),
            "er_db": float(10.0 * math.log10(max(t_des, 1e-12) / max(worst_xt, 1e-12))),
            "reflection": float(refl_sweep[idx_c]),
            "all_port_trans_center": t_at_c,
            "all_port_tm_center": [tm_sweep[p][idx_c] for p in range(4)],
            "all_port_trans_sweep": t_sweep,
            "all_port_tm_sweep": tm_sweep,
            "reflection_sweep": refl_sweep,
            "peak_wl_nm": peak_wl_nm,
            "peak_shift_nm": peak_shift_nm,
            "peak_desired_trans": float(t_des_peak),
            "peak_il_db": float(-10.0 * math.log10(max(t_des_peak, 1e-12))),
            "peak_worst_xt_trans": float(worst_xt_peak),
            "peak_er_db": float(10.0 * math.log10(max(t_des_peak, 1e-12) / max(worst_xt_peak, 1e-12))),
            "peak_all_port_trans": t_at_peak,
            "elapsed_s": float(elapsed_s),
        }

        per_wl_audit = []
        for fi in sorted(audit_indices, key=lambda idx: sweep_wls_um[idx]):
            w_um = sweep_wls_um[fi]
            pin = float(p_in_mode[fi]) + 1e-30
            fv = flux_vals[fi]
            net_x_in = fv["x_in"] / pin
            out_x = fv["x_out"] / pin
            y_plus = fv["y_plus"] / pin
            y_minus = fv["y_minus"] / pin
            z_plus = fv["z_plus"] / pin
            z_minus = fv["z_minus"] / pin
            out_sum_all = out_x + y_plus + y_minus + z_plus + z_minus
            closure = out_sum_all / max(net_x_in, 1e-30)

            refl_te0 = float(p_ref_mode[fi]) / pin
            unguided_back = max(0.0, 1.0 - net_x_in - refl_te0)
            te0_ports = [float(out_te_pow[p][fi]) / pin for p in range(4)]
            tm0_ports = [float(out_tm_pow[p][fi]) / pin for p in range(4)]
            te0_sum = float(sum(te0_ports))
            tm0_sum = float(sum(tm0_ports))
            out_x_unguided = out_x - te0_sum - tm0_sum
            abs_resid = net_x_in - out_sum_all

            per_wl_audit.append({
                "wl_nm": round(w_um * 1000.0, 2),
                "p_in_mode_raw": float(p_in_mode[fi]),
                "net_x_in_over_mode": float(net_x_in),
                "power_closure_over_net_in": float(closure),
                "guided_refl_te0": float(refl_te0),
                "unguided_backscatter": float(unguided_back),
                "out_ports_te0": te0_ports,
                "out_ports_te0_sum": te0_sum,
                "out_ports_tm0": tm0_ports,
                "out_ports_tm0_sum": tm0_sum,
                "out_x_total_flux": float(out_x),
                "out_x_unguided": float(out_x_unguided),
                "rad_z_plus": float(z_plus),
                "rad_z_minus": float(z_minus),
                "rad_z_total": float(z_plus + z_minus),
                "leak_y_plus": float(y_plus),
                "leak_y_minus": float(y_minus),
                "leak_y_total": float(y_plus + y_minus),
                "absorption_and_residual": float(abs_resid),
            })

        audit_entry = {
            "channel": ch_idx + 1,
            "target_wl_nm": CHANNEL_WLS_NM[ch_idx],
            "src_band": src_band,
            "in_band_te": in_band_te,
            "out_bands_te": out_bands_te,
            "out_bands_tm": out_bands_tm,
            "ez2_over_ey2_sum_z0": ez_over_ey_sum,
            "ez2_over_ey2_max_z0": ez_over_ey_max,
            "elapsed_s": float(elapsed_s),
            "per_wl": per_wl_audit,
        }
        return spec_entry, audit_entry, ey2, ez2
    finally:
        sim.reset_meep()


def _plot_all(
    fig_dir: Path,
    bin_mask: np.ndarray,
    cfg,
    summary_3d: list[dict],
    audits_3d: list[dict],
    ey2_fields: list[np.ndarray],
    history_csv: Path | None,
    stage2_history_csv: Path | None,
    extra_history_csvs: list[Path],
    binary_meta: dict | None,
    resolution_3d: int,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})

    gb = _geom_bounds(cfg)
    sx_i, sy_i = int(round(gb["sx"])), int(round(gb["sy"]))
    hx, hy = gb["hx"], gb["hy"]

    # 1. Crisp B&W binary layout with 5 um scale bar and external waveguides.
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.set_facecolor("white")
    ax.imshow(
        1.0 - bin_mask.T,
        origin="lower",
        extent=[-hx, hx, -hy, hy],
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    ax.add_patch(Rectangle((-hx - 5.5, -0.4), 5.5, 0.8, facecolor="black", edgecolor="none"))
    ax.text(-hx - 5.2, 1.3, "Input\n(TE0)", fontsize=9, fontweight="bold", va="bottom")
    for idx, (spec, wl_nm, col) in enumerate(zip(get_output_port_specs(cfg), CHANNEL_WLS_NM, CHANNEL_COLORS)):
        cy = spec["center_y"]
        ax.add_patch(Rectangle((hx, cy - 0.4), 5.5, 0.8, facecolor="black", edgecolor="none"))
        ax.text(hx + 5.8, cy, f"P{idx+1}: {wl_nm} nm", color=col, fontsize=9, fontweight="bold", va="center")
    sb_x0 = -hx + 2.0
    sb_y0 = -hy + 2.5
    ax.plot([sb_x0, sb_x0 + 5.0], [sb_y0, sb_y0], color="black", lw=3.0)
    ax.text(sb_x0 + 2.5, sb_y0 + 1.0, "5 um", fontsize=9, fontweight="bold", ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(-hx - 6.0, hx + 12.0)
    ax.set_ylim(-hy - 1.5, hy + 1.5)
    ax.set_aspect("equal")
    film_nm = int(round(float(cfg.film_thickness_um) * 1000.0))
    etch_nm = int(round(float(cfg.etch_depth_um) * 1000.0))
    sw_deg = int(round(90.0 - float(cfg.sidewall_angle_deg)))
    ax.set_title(
        f"{sx_i}x{sy_i} um2 4-ch X-cut TFLN WDM — Direct 3D gpmeep ({film_nm}/{etch_nm} nm, {sw_deg}° Top Mask)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    fig.tight_layout()
    fig.savefig(fig_dir / "layout_48x48_3d_binary.png", dpi=220)
    plt.close(fig)

    # 2. 4-ch 3D spectrum (linear & dB).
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
        f"Exact 4-Band 3D FDTD (res={resolution_3d}) +/-15 nm Passbands — Direct 3D gpmeep WDM",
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

    # 3. 2x2 mid-film z=0 |Ey|^2 field maps.
    if len(ey2_fields) == 4:
        fig, axes = plt.subplots(2, 2, figsize=(10.4, 9.2))
        extent_field = [-0.5 * gb["field_lx"], 0.5 * gb["field_lx"], -0.5 * gb["field_ly"], 0.5 * gb["field_ly"]]
        xs_m = np.linspace(-hx, hx, bin_mask.shape[0])
        ys_m = np.linspace(-hy, hy, bin_mask.shape[1])
        for k, ax in enumerate(axes.ravel()):
            fp = ey2_fields[k].T
            vmax = float(np.percentile(fp, 99.6)) + 1e-12
            ax.imshow(fp, origin="lower", extent=extent_field, cmap="inferno", vmin=0.0, vmax=vmax)
            ax.contour(xs_m, ys_m, bin_mask.T, levels=[0.5], colors="white", linewidths=0.35, alpha=0.45)
            ch_t = summary_3d[k]["desired_trans"] * 100.0
            ch_er = summary_3d[k]["er_db"]
            ax.set_title(
                f"lambda = {CHANNEL_WLS_NM[k]} nm -> P{k+1} (T={ch_t:.1f}%, ER={ch_er:.1f} dB)",
                fontsize=10,
                fontweight="bold",
                color=CHANNEL_COLORS[k],
            )
            ax.set_xlim(-0.5 * gb["field_lx"], 0.5 * gb["field_lx"])
            ax.set_ylim(-gb["box_hy"], gb["box_hy"])
            ax.set_xlabel("x (um)")
            ax.set_ylabel("y (um)")
        fig.suptitle(
            f"Mid-Film (z=0) |Ey|^2 Field Maps — Exact 4-Band 3D FDTD (res={resolution_3d})",
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(fig_dir / "fields_4ch_3d_z0.png", dpi=200)
        plt.close(fig)

    # 4. 4-channel stacked 6-face power budget bar chart at center wavelengths.
    if len(audits_3d) == 4:
        labels = [f"P{k+1}\n{CHANNEL_WLS_NM[k]} nm" for k in range(4)]
        c_entries = []
        for k, aud in enumerate(audits_3d):
            target_nm = CHANNEL_WLS_NM[k]
            pw = min(aud["per_wl"], key=lambda e: abs(e["wl_nm"] - target_nm))
            c_entries.append(pw)

        cats = [
            ("Guided TE0 (all ports)", [e["out_ports_te0_sum"] * 100.0 for e in c_entries], "#059669"),
            ("Guided TM0 (cross-pol)", [e["out_ports_tm0_sum"] * 100.0 for e in c_entries], "#7c3aed"),
            ("Unguided fwd (+x)", [max(0.0, e["out_x_unguided"]) * 100.0 for e in c_entries], "#2563eb"),
            ("Vertical rad (+/-z)", [max(0.0, e["rad_z_total"]) * 100.0 for e in c_entries], "#dc2626"),
            ("Lateral leak (+/-y)", [max(0.0, e["leak_y_total"]) * 100.0 for e in c_entries], "#d97706"),
            ("Refl TE0 + back ug", [(e["guided_refl_te0"] + e["unguided_backscatter"]) * 100.0 for e in c_entries], "#4b5563"),
            ("Abs / residual", [max(0.0, e["absorption_and_residual"]) * 100.0 for e in c_entries], "#9ca3af"),
        ]
        x = np.arange(4)
        fig, ax = plt.subplots(figsize=(8.8, 6.2))
        bottom = np.zeros(4, dtype=np.float64)
        for lbl, vals, col in cats:
            arr = np.asarray(vals, dtype=np.float64)
            ax.bar(x, arr, bottom=bottom, width=0.58, label=lbl, color=col, edgecolor="white", linewidth=0.6)
            bottom += arr
        for k in range(4):
            ez_ey = audits_3d[k]["ez2_over_ey2_sum_z0"]
            clos = c_entries[k]["power_closure_over_net_in"] * 100.0
            ax.text(
                x[k],
                bottom[k] + 1.8,
                f"clos={clos:.1f}%\n|Ez|2/|Ey|2={ez_ey:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Power Fraction (% of Input TE0 Mode)")
        ax.set_ylim(0, max(122.0, float(np.max(bottom)) + 18.0))
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(ncol=3, fontsize=8.2, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=True)
        fig.suptitle("6-Face Closed-Box 3D Power Audit at Channel Centers", fontsize=11.5, fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
        fig.savefig(fig_dir / "power_audit_3d_4ch.png", dpi=200)
        plt.close(fig)

    # 5. Stitched multi-stage convergence history with beta-stage boundaries and binary gate markers.
    all_csvs: list[Path] = []
    seen_csvs: set[str] = set()
    for csv_path in [history_csv, stage2_history_csv, *extra_history_csvs]:
        if csv_path is None:
            continue
        key = str(csv_path.resolve()) if csv_path.exists() else str(csv_path)
        if key in seen_csvs or not csv_path.is_file():
            continue
        seen_csvs.add(key)
        all_csvs.append(csv_path)

    rows = []
    offset = 0
    for csv_path in all_csvs:
        with csv_path.open("r", encoding="utf-8") as f:
            part_rows = list(csv.DictReader(f))
        for r in part_rows:
            r = dict(r)
            r["_global_eval"] = offset + int(r["eval"])
            rows.append(r)
        if part_rows:
            offset += int(part_rows[-1]["eval"])
    if rows:
        it = np.array([int(r["_global_eval"]) for r in rows])
        fom = np.array([float(r["fom"]) for r in rows])
        max_xt = np.array([float(r["max_xt"]) * 100.0 for r in rows])
        betas = [float(r["beta"]) for r in rows]

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8.4, 7.8), sharex=True)
        ax1.plot(it, fom, color="#111827", lw=2.0, label="3D broadband FOM")
        ax1.set_ylabel("4-ch Mean Quadratic FOM")
        ax1.grid(True, alpha=0.3)
        ax1.set_title(
            f"Direct 3D gpmeep Optimization Convergence ({sx_i}x{sy_i}x{cfg.cell_size_z:g} um3, res={resolution_3d})",
            fontsize=11,
            fontweight="bold",
        )

        for k in range(4):
            tk = np.array([float(r[f"t{k}"]) * 100.0 for r in rows])
            ax2.plot(it, tk, color=CHANNEL_COLORS[k], lw=1.6, label=f"P{k+1} ({CHANNEL_WLS_NM[k]} nm)")
        ax2.set_ylabel("Target T (%)")
        ax2.set_ylim(0, 100)
        ax2.grid(True, alpha=0.3)
        ax2.legend(ncol=4, fontsize=8.3, loc="upper left")

        ax3.plot(it, max_xt, color="#b91c1c", lw=1.8, label="Worst-port XT")
        ax3.set_ylabel("Max XT (%)")
        ax3.set_xlabel("Evaluation")
        ax3.grid(True, alpha=0.3)

        # Vertical beta-stage boundaries (labels at TOP so they never collide with bottom-right legend).
        fom_max = float(np.max(fom))
        fom_span = max(float(np.ptp(fom)), 0.1)
        y_label = fom_max - 0.04 * fom_span
        prev_b = betas[0]
        ax1.text(it[0] + 0.4, y_label, f"b={prev_b:g}", fontsize=7.5, color="#4b5563", va="top")
        for idx in range(1, len(rows)):
            if betas[idx] != prev_b:
                xline = it[idx] - 0.5
                for ax in (ax1, ax2, ax3):
                    ax.axvline(xline, color="#6b7280", ls="--", lw=0.9, alpha=0.7)
                ax1.text(it[idx] + 0.4, y_label, f"b={betas[idx]:g}", fontsize=7.5, color="#4b5563", va="top")
                prev_b = betas[idx]

        # Binary gate horizontal dashed markers.
        if binary_meta is not None:
            if "fom" in binary_meta:
                ax1.axhline(float(binary_meta["fom"]), color="#059669", ls=":", lw=1.5, label=f"Binary thr={binary_meta.get('threshold', 0.5):.2f}")
            if "desired" in binary_meta:
                for k, val in enumerate(binary_meta["desired"]):
                    ax2.axhline(float(val) * 100.0, color=CHANNEL_COLORS[k], ls=":", lw=1.0, alpha=0.6)
            if "max_xt" in binary_meta:
                ax3.axhline(float(binary_meta["max_xt"]) * 100.0, color="#059669", ls=":", lw=1.4, label="Binary max XT")
            ax1.legend(fontsize=8.2, loc="lower right")
            ax3.legend(fontsize=8.2, loc="upper right")

        fig.tight_layout()
        fig.savefig(fig_dir / "convergence_history_3d.png", dpi=200)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary-npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--platform-3d", default="tfln_xcut_400_200_wdm4_48x48_3d")
    parser.add_argument("--resolution-3d", type=int, default=10)
    parser.add_argument("--max-run-time-3d", type=float, default=280.0)
    parser.add_argument("--history-csv", type=Path, default=None)
    parser.add_argument("--stage2-history-csv", type=Path, default=None)
    parser.add_argument("--extra-history-csvs", default="")
    parser.add_argument("--binary-meta", type=Path, default=None)
    parser.add_argument("--physical-gpu", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mp.verbosity(0)
    cfg = get_pbs_platform_config(args.platform_3d)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    bin_mask = apply_fixed_port_mask(_load_binary(args.binary_npz), cfg)
    geom_audit = _geometry_audit(bin_mask, cfg)
    _atomic_json(args.out_dir / "geometry_audit.json", geom_audit)
    print(
        f"[verify-3d] geometry_audit solid_frac={geom_audit['solid_fraction']:.4f} "
        f"solid_ge220={geom_audit['solid_ge_220nm_frac']:.4f} void_ge300={geom_audit['void_ge_300nm_frac']:.4f} "
        f"70deg_euclid_bot_void={geom_audit['sidewalls']['70deg']['euclid_bottom_void_survival']:.4f}",
        flush=True,
    )

    if args.dry_run:
        summary = {
            "mode": "dry-run",
            "platform_3d": args.platform_3d,
            "resolution_3d": args.resolution_3d,
            "max_run_time_3d": args.max_run_time_3d,
            "physical_gpu": args.physical_gpu,
            "binary_npz": str(args.binary_npz),
            "binary_shape": list(bin_mask.shape),
            "binary_unique": [float(v) for v in np.unique(bin_mask)],
            "channel_wls_nm": CHANNEL_WLS_NM,
            "sweep_pts_per_channel": 13,
            "audit_offsets_nm": [-5.0, 0.0, 5.0],
        }
        print(json.dumps(summary, indent=2), flush=True)
        return

    mp.gpu.set_backend("cuda")
    binary_meta = None
    if args.binary_meta is not None and args.binary_meta.is_file():
        binary_meta = json.loads(args.binary_meta.read_text(encoding="utf-8"))

    summary_3d = []
    audits_3d = []
    ey2_fields = []
    for ch_idx in range(4):
        print(f"[verify-3d] starting channel {ch_idx+1}/4 ({CHANNEL_WLS_NM[ch_idx]} nm) on GPU {args.physical_gpu}...", flush=True)
        spec_entry, audit_entry, ey2, _ez2 = _run_channel_3d_verify_and_audit(
            bin_mask=bin_mask,
            cfg=cfg,
            ch_idx=ch_idx,
            resolution=args.resolution_3d,
            max_run_time=args.max_run_time_3d,
        )
        summary_3d.append(spec_entry)
        audits_3d.append(audit_entry)
        ey2_fields.append(ey2)
        c_aud = min(audit_entry["per_wl"], key=lambda e: abs(e["wl_nm"] - CHANNEL_WLS_NM[ch_idx]))
        print(
            f"[verify-3d] ch{ch_idx+1} ({CHANNEL_WLS_NM[ch_idx]} nm): "
            f"T={spec_entry['desired_trans']*100:.2f}% IL={spec_entry['il_db']:.2f}dB "
            f"worstXT={spec_entry['worst_xt_trans']*100:.2f}% ER={spec_entry['er_db']:.2f}dB | "
            f"peak={spec_entry['peak_wl_nm']:.1f}nm ({spec_entry['peak_shift_nm']:+.1f}nm) "
            f"T_peak={spec_entry['peak_desired_trans']*100:.2f}% | "
            f"clos={c_aud['power_closure_over_net_in']*100:.1f}% radZ={c_aud['rad_z_total']*100:.1f}% "
            f"TE={c_aud['out_ports_te0_sum']*100:.1f}% TM={c_aud['out_ports_tm0_sum']*100:.1f}% "
            f"dt={spec_entry['elapsed_s']:.1f}s",
            flush=True,
        )
        gc.collect()

    _atomic_json(
        args.out_dir / "verification_3d_res10.json",
        {
            "platform": args.platform_3d,
            "physical_gpu": args.physical_gpu,
            "resolution": args.resolution_3d,
            "max_run_time": args.max_run_time_3d,
            "channels": summary_3d,
        },
    )
    gb = _geom_bounds(cfg)
    _atomic_json(
        args.out_dir / "power_audit_3d_res10.json",
        {
            "platform": args.platform_3d,
            "physical_gpu": args.physical_gpu,
            "resolution": args.resolution_3d,
            "max_run_time": args.max_run_time_3d,
            "box_um": {
                "x": [gb["box_x_in"], gb["box_x_out"]],
                "y": [-gb["box_hy"], gb["box_hy"]],
                "z": [-gb["box_hz"], gb["box_hz"]],
            },
            "channels": audits_3d,
        },
    )

    with (args.out_dir / "spectrum_3d_res10.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["channel", "wavelength_nm", "P1_1530", "P2_1550", "P3_1570", "P4_1590", "reflection"])
        for entry in summary_3d:
            ch = entry["channel"]
            t_sw = entry["all_port_trans_sweep"]
            for i, w_nm in enumerate(entry["eval_wls_nm"]):
                writer.writerow([
                    ch,
                    f"{w_nm:.2f}",
                    f"{t_sw[0][i]:.6f}",
                    f"{t_sw[1][i]:.6f}",
                    f"{t_sw[2][i]:.6f}",
                    f"{t_sw[3][i]:.6f}",
                    f"{entry['reflection_sweep'][i]:.6f}",
                ])

    extra_csvs = [Path(s.strip()) for s in args.extra_history_csvs.split(",") if s.strip()]
    _plot_all(
        fig_dir=args.out_dir / "figures",
        bin_mask=bin_mask,
        cfg=cfg,
        summary_3d=summary_3d,
        audits_3d=audits_3d,
        ey2_fields=ey2_fields,
        history_csv=args.history_csv,
        stage2_history_csv=args.stage2_history_csv,
        extra_history_csvs=extra_csvs,
        binary_meta=binary_meta,
        resolution_3d=args.resolution_3d,
    )
    print(f"[verify-3d] completed -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
