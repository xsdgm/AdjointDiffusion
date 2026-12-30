#!/usr/bin/env python3
"""2D BEI AdjointDiffusion coupler generator, 2D-vs-3D calibration, and zero-shot gap auditor.

Reuses the pretrained 128x256 rectangular diffusion model
(`logs/train/train_logs_128x256_gpu1_25k/ema_0.9999_025000.pt`) with DPS exact-VJP
guidance driven by 2D BEI CUDA Meep adjoints on the locked 300/150 nm X-cut TFLN
stack (70-deg sidewall, 0.80 um top waveguide width, exact 4-band Zelmon dispersion).

Modes:
  --mode calibrate : Evaluate existing DRC-repaired 1x2 & 2x2 couplers in 2D BEI vs
                     existing 3D res=20 results, run 2D FD adjoint gradient checks,
                     and smoke-test the PyTorch 128x256 UNet + exact_vjp path.
  --mode sample    : Run one AdjointDiffusion 2D BEI DPS sampling trajectory for
                     (--kind, --seed, --eta) and track the best connected binary mask.
  --mode audit-gap : Select the best connected 2D diffusion binary mask across seeds
                     for --kind, run exact 4-band 2D BEI and exact 4-band 3D res=20
                     zero-shot verification, and write gap JSON + overlay plot.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import autograd.numpy as anp
from autograd import tensor_jacobian_product
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import meep as mp
import meep.adjoint as mpa
import numpy as np
from scipy import ndimage
import torch as th
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guided_diffusion import dist_util
from guided_diffusion.bei import extract_birefringent_effective_indices, nearest_band_index
from guided_diffusion.diffusion_schedule import continuation, project_density
from guided_diffusion.guidance_utils import exact_vjp
from guided_diffusion.pbs_builder import (
    db_per_cm_to_d_conductivity,
    get_design_pixel_sizes_um,
)
from guided_diffusion.process_mapping import offset_density
from guided_diffusion.script_util import create_model_and_diffusion
import scripts.wdm.optimize_hybrid_coupler_3d_gpu as ohc

DEFAULT_MODEL_PATH = REPO_ROOT / "logs" / "train" / "train_logs_128x256_gpu1_25k" / "ema_0.9999_025000.pt"
DEFAULT_REF_ASSET_DIR = REPO_ROOT / "results" / "wdm4_hybrid_amzi_300_150_top70_drc220_300"

ZELMON_BANDS_UM = (1.53, 1.55, 1.57, 1.59)
ZELMON_EPS_O = (4.89201, 4.88906, 4.88608, 4.88306)
ZELMON_EPS_E = (4.57154, 4.56925, 4.56693, 4.56459)
CLAD_EPS = 1.44395 ** 2
FILM_UM = 0.30
SLAB_UM = 0.15
ETCH_UM = 0.15
SIDEWALL_VERT_DEG = 20.0  # 70 deg from horizontal
HALF_RUN_UM = 0.5 * ETCH_UM * math.tan(math.radians(SIDEWALL_VERT_DEG))  # 0.027298 um
LOSS_DB_PER_CM = 0.2


def _atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _create_2d_bei_mediums(wl_um: float, include_loss: bool = True):
    band = nearest_band_index(wl_um, ZELMON_BANDS_UM)
    idx = extract_birefringent_effective_indices(
        wavelength_um=ZELMON_BANDS_UM[band],
        ordinary_epsilon=ZELMON_EPS_O[band],
        extraordinary_epsilon=ZELMON_EPS_E[band],
        cladding_epsilon=CLAD_EPS,
        film_thickness_um=FILM_UM,
        slab_thickness_um=SLAB_UM,
    )
    if include_loss and LOSS_DB_PER_CM > 0.0:
        sr = db_per_cm_to_d_conductivity(LOSS_DB_PER_CM, ZELMON_BANDS_UM[band], idx.structure_ordinary)
        ss = db_per_cm_to_d_conductivity(LOSS_DB_PER_CM, ZELMON_BANDS_UM[band], idx.slab_ordinary)
        ridge = mp.Medium(
            epsilon_diag=mp.Vector3(*idx.structure_epsilon_diag),
            D_conductivity_diag=mp.Vector3(sr, sr, sr),
        )
        slab = mp.Medium(
            epsilon_diag=mp.Vector3(*idx.slab_epsilon_diag),
            D_conductivity_diag=mp.Vector3(ss, ss, ss),
        )
    else:
        ridge = mp.Medium(epsilon_diag=mp.Vector3(*idx.structure_epsilon_diag))
        slab = mp.Medium(epsilon_diag=mp.Vector3(*idx.slab_epsilon_diag))
    return ridge, slab, idx


def _build_2d_geometry(design_material, cfg, kind: str, ridge_med):
    sx = float(cfg.cell_size_x)
    dsx = float(cfg.design_region_size_x_um)
    dsy = float(cfg.design_region_size_y_um)
    wg_mid_w = float(cfg.input_wg_width) + 2.0 * HALF_RUN_UM
    in_ys, out_ys = ohc.get_coupler_port_ys(kind)
    stub_len = 0.5 * (sx - dsx) + 0.1
    cx_left = -0.5 * dsx - 0.5 * stub_len + 0.1
    cx_right = 0.5 * dsx + 0.5 * stub_len - 0.1
    geom = []
    for yc in in_ys:
        geom.append(mp.Block(center=mp.Vector3(cx_left, yc, 0.0), size=mp.Vector3(stub_len, wg_mid_w, mp.inf), material=ridge_med))
    for yc in out_ys:
        geom.append(mp.Block(center=mp.Vector3(cx_right, yc, 0.0), size=mp.Vector3(stub_len, wg_mid_w, mp.inf), material=ridge_med))
    geom.append(mp.Block(center=mp.Vector3(0.0, 0.0, 0.0), size=mp.Vector3(dsx, dsy, mp.inf), material=design_material))
    return geom


def _top_to_mid_2d(struct_top, dx: float, dy: float):
    return offset_density(struct_top, HALF_RUN_UM, dx, dy)


def _check_port_connectivity(bin_mask: np.ndarray, cfg, kind: str) -> bool:
    solid = np.asarray(bin_mask) > 0.5
    nx, ny = solid.shape
    sy = float(cfg.design_region_size_y_um)
    _, dy = get_design_pixel_sizes_um(cfg)
    y = -0.5 * sy + (np.arange(ny) + 0.5) * dy
    in_ys, out_ys = ohc.get_coupler_port_ys(kind)
    lbl, _ = ndimage.label(solid)
    port_labels = []
    for yc in in_ys:
        iy = int(np.argmin(np.abs(y - yc)))
        port_labels.append(int(lbl[0, iy]))
    for yc in out_ys:
        iy = int(np.argmin(np.abs(y - yc)))
        port_labels.append(int(lbl[nx - 1, iy]))
    return (port_labels[0] > 0) and all(v == port_labels[0] for v in port_labels)


def _build_2d_opt_problem(cfg, kind: str, freqs: list[float], max_run_time: float, decay_by: float, src_width: float = 0.15):
    os.environ["RESOLUTION"] = str(cfg.resolution)
    fcen = 1.0 / 1.56
    fwidth = src_width * fcen
    ridge_med, slab_med, _ = _create_2d_bei_mediums(1.56, include_loss=True)
    in_ys, out_ys = ohc.get_coupler_port_ys(kind)
    src_y = in_ys[0]
    dsx = float(cfg.design_region_size_x_um)
    dsy = float(cfg.design_region_size_y_um)

    design_vars = mp.MaterialGrid(mp.Vector3(cfg.grid_nx, cfg.grid_ny), slab_med, ridge_med, grid_type="U_MEAN")
    design_region = mpa.DesignRegion(design_vars, volume=mp.Volume(center=mp.Vector3(), size=mp.Vector3(dsx, dsy, 0.0)))
    pml = [mp.PML(cfg.pml_x, direction=mp.X), mp.PML(cfg.pml_y, direction=mp.Y)]
    src = mp.EigenModeSource(
        mp.GaussianSource(frequency=fcen, fwidth=fwidth),
        eig_parity=mp.EVEN_Z,
        eig_band=1,
        direction=mp.NO_DIRECTION,
        eig_kpoint=mp.Vector3(1.0, 0.0, 0.0),
        size=mp.Vector3(0.0, cfg.source_span_y, 0.0),
        center=mp.Vector3(cfg.source_x, src_y, 0.0),
    )
    sim = mp.Simulation(
        cell_size=mp.Vector3(cfg.cell_size_x, cfg.cell_size_y, 0.0),
        boundary_layers=pml,
        geometry=_build_2d_geometry(design_vars, cfg, kind, ridge_med),
        sources=[src],
        eps_averaging=True,
        subpixel_tol=0.01,
        subpixel_maxeval=1000,
        resolution=cfg.resolution,
        default_material=slab_med,
    )
    mon_in_vol = mp.Volume(center=mp.Vector3(cfg.monitor_x_in, src_y, 0.0), size=mp.Vector3(0.0, cfg.monitor_span_y_in, 0.0))
    port_in = mpa.EigenmodeCoefficient(sim, mon_in_vol, mode=1, forward=True, eig_parity=mp.EVEN_Z)
    port_r_top = mpa.EigenmodeCoefficient(sim, mon_in_vol, mode=1, forward=False, eig_parity=mp.EVEN_Z)
    out_top_vol = mp.Volume(center=mp.Vector3(cfg.monitor_x_out, out_ys[0], 0.0), size=mp.Vector3(0.0, cfg.monitor_span_y_out, 0.0))
    out_bot_vol = mp.Volume(center=mp.Vector3(cfg.monitor_x_out, out_ys[1], 0.0), size=mp.Vector3(0.0, cfg.monitor_span_y_out, 0.0))
    port_out_top = mpa.EigenmodeCoefficient(sim, out_top_vol, mode=1, forward=True, eig_parity=mp.EVEN_Z)
    port_out_bot = mpa.EigenmodeCoefficient(sim, out_bot_vol, mode=1, forward=True, eig_parity=mp.EVEN_Z)

    if kind == "1x2":
        obj_args = [port_in, port_out_top, port_out_bot, port_r_top]

        def objective(a_in, a_top, a_bot, a_r):
            pin = anp.abs(a_in) ** 2 + 1e-30
            t_top = anp.abs(a_top) ** 2 / pin
            t_bot = anp.abs(a_bot) ** 2 / pin
            r_in = anp.abs(a_r) ** 2 / pin
            return -anp.mean((0.5 - t_top) ** 2 + (0.5 - t_bot) ** 2 + 0.5 * r_in ** 2)
    else:
        mon_in_bot_vol = mp.Volume(center=mp.Vector3(cfg.monitor_x_in, in_ys[1], 0.0), size=mp.Vector3(0.0, cfg.monitor_span_y_in, 0.0))
        port_r_bot = mpa.EigenmodeCoefficient(sim, mon_in_bot_vol, mode=1, forward=False, eig_parity=mp.EVEN_Z)
        obj_args = [port_in, port_out_top, port_out_bot, port_r_top, port_r_bot]

        def objective(a_in, a_bar, a_cross, a_r1, a_r2):
            pin = anp.abs(a_in) ** 2 + 1e-30
            t = a_bar / (a_in + 1e-30)
            k = a_cross / (a_in + 1e-30)
            t_bar = anp.abs(t) ** 2
            t_cross = anp.abs(k) ** 2
            r1 = anp.abs(a_r1) ** 2 / pin
            r2 = anp.abs(a_r2) ** 2 / pin
            quad_err = (anp.real(anp.conj(t) * k) / (anp.sqrt(t_bar * t_cross) + 1e-8)) ** 2
            return -anp.mean(
                (0.5 - t_bar) ** 2
                + (0.5 - t_cross) ** 2
                + 2.0 * (t_bar - t_cross) ** 2
                + 0.10 * quad_err
                + 0.5 * (r1 ** 2 + r2 ** 2)
            )

    opt = mpa.OptimizationProblem(
        simulation=sim,
        objective_functions=objective,
        objective_arguments=obj_args,
        design_regions=[design_region],
        frequencies=freqs,
        decay_by=decay_by,
        maximum_run_time=max_run_time,
    )
    return sim, opt


def _eval_and_grad_2d(opt, rho_top_2d: np.ndarray, cfg, fixed_mask: np.ndarray, need_grad: bool = True):
    shape = (cfg.grid_nx, cfg.grid_ny)
    dx, dy = get_design_pixel_sizes_um(cfg)
    rho_clean = np.clip(np.asarray(rho_top_2d, dtype=np.float64), 0.0, 1.0)
    rho_clean = 0.5 * (rho_clean + rho_clean[:, ::-1])
    rho_clean[fixed_mask] = 1.0
    rho_mid = np.asarray(_top_to_mid_2d(rho_clean, dx, dy), dtype=np.float64)
    opt.update_design([rho_mid.ravel()])
    if need_grad:
        fom_v, grad_raw = opt(need_value=True, need_gradient=True)
        fom = float(np.asarray(fom_v).reshape(-1)[0])
        ga = np.asarray(grad_raw, dtype=np.float64)
        n_vars = shape[0] * shape[1]
        if ga.ndim == 2 and ga.shape[0] == n_vars:
            g_mid = ga.sum(axis=1).reshape(shape)
        elif ga.ndim == 2 and ga.shape[1] == n_vars:
            g_mid = ga.sum(axis=0).reshape(shape)
        else:
            g_mid = ga.reshape(shape)
        g_top = np.asarray(tensor_jacobian_product(_top_to_mid_2d, 0)(rho_clean, dx, dy, g_mid), dtype=np.float64)
        g_top = 0.5 * (g_top + g_top[:, ::-1])
        g_top[fixed_mask] = 0.0
    else:
        opt.forward_run()
        fom = float(np.asarray(opt.f0).reshape(-1)[0])
        g_top = None
    return fom, g_top


def verify_coupler_2d_exact_4band(bin_mask: np.ndarray, cfg, kind: str, out_dir: Path | None = None) -> dict:
    """Exact 4-band 2D BEI res=20 sweep (1515..1605 nm, 37 pts) matching 3D verify_coupler_exact_4band."""
    os.environ["RESOLUTION"] = str(cfg.resolution)
    dx, dy = get_design_pixel_sizes_um(cfg)
    bm = (np.asarray(bin_mask, dtype=np.float64) > 0.5).astype(np.float64)
    rho_mid = np.asarray(_top_to_mid_2d(bm, dx, dy), dtype=np.float64).ravel()
    in_ys, out_ys = ohc.get_coupler_port_ys(kind)
    pml = [mp.PML(cfg.pml_x, direction=mp.X), mp.PML(cfg.pml_y, direction=mp.Y)]

    wls_all, s_top_all, s_bot_all, s_r1_all, s_r2_all = [], [], [], [], []
    for band_wl, eval_wls, center_nm in ohc.VERIFY_BAND_SPECS:
        f_eval = [1.0 / (w * 1e-3) for w in eval_wls]
        f_min, f_max = min(f_eval), max(f_eval)
        fcen_src = 0.5 * (f_min + f_max)
        fwidth = max(0.20 * fcen_src, 1.5 * (f_max - f_min))
        ridge_med, slab_med, _ = _create_2d_bei_mediums(band_wl, include_loss=True)
        design_vars = mp.MaterialGrid(mp.Vector3(cfg.grid_nx, cfg.grid_ny), slab_med, ridge_med, weights=rho_mid, grid_type="U_MEAN")
        sim = mp.Simulation(
            cell_size=mp.Vector3(cfg.cell_size_x, cfg.cell_size_y, 0.0),
            boundary_layers=pml,
            geometry=_build_2d_geometry(design_vars, cfg, kind, ridge_med),
            sources=[
                mp.EigenModeSource(
                    mp.GaussianSource(frequency=fcen_src, fwidth=fwidth),
                    eig_parity=mp.EVEN_Z,
                    eig_band=1,
                    direction=mp.NO_DIRECTION,
                    eig_kpoint=mp.Vector3(1.0, 0.0, 0.0),
                    size=mp.Vector3(0.0, cfg.source_span_y, 0.0),
                    center=mp.Vector3(cfg.source_x, in_ys[0], 0.0),
                )
            ],
            eps_averaging=True,
            subpixel_tol=0.01,
            subpixel_maxeval=1000,
            resolution=cfg.resolution,
            default_material=slab_med,
        )
        m_in = sim.add_mode_monitor(f_eval, mp.ModeRegion(center=mp.Vector3(cfg.monitor_x_in, in_ys[0], 0.0), size=mp.Vector3(0.0, cfg.monitor_span_y_in, 0.0)))
        m_top = sim.add_mode_monitor(f_eval, mp.ModeRegion(center=mp.Vector3(cfg.monitor_x_out, out_ys[0], 0.0), size=mp.Vector3(0.0, cfg.monitor_span_y_out, 0.0)))
        m_bot = sim.add_mode_monitor(f_eval, mp.ModeRegion(center=mp.Vector3(cfg.monitor_x_out, out_ys[1], 0.0), size=mp.Vector3(0.0, cfg.monitor_span_y_out, 0.0)))
        m_r2 = None
        if kind == "2x2":
            m_r2 = sim.add_mode_monitor(f_eval, mp.ModeRegion(center=mp.Vector3(cfg.monitor_x_in, in_ys[1], 0.0), size=mp.Vector3(0.0, cfg.monitor_span_y_in, 0.0)))
        t0 = time.perf_counter()
        sim.run(until_after_sources=mp.stop_when_dft_decayed(tol=1e-6, minimum_run_time=45.0, maximum_run_time=cfg.default_max_run_time + 40.0))
        dt = time.perf_counter() - t0
        ci_in = sim.get_eigenmode_coefficients(m_in, [1], eig_parity=mp.EVEN_Z).alpha[0]
        a_in, a_r1 = ci_in[:, 0], ci_in[:, 1]
        a_top = sim.get_eigenmode_coefficients(m_top, [1], eig_parity=mp.EVEN_Z).alpha[0, :, 0]
        a_bot = sim.get_eigenmode_coefficients(m_bot, [1], eig_parity=mp.EVEN_Z).alpha[0, :, 0]
        a_r2 = sim.get_eigenmode_coefficients(m_r2, [1], eig_parity=mp.EVEN_Z).alpha[0, :, 1] if m_r2 is not None else np.zeros_like(a_r1)
        sim.reset_meep()
        gc.collect()

        st, sb = a_top / (a_in + 1e-30), a_bot / (a_in + 1e-30)
        sr1, sr2 = a_r1 / (a_in + 1e-30), a_r2 / (a_in + 1e-30)
        wls_all.extend(eval_wls)
        s_top_all.append(st)
        s_bot_all.append(sb)
        s_r1_all.append(sr1)
        s_r2_all.append(sr2)
        ci = min(range(len(eval_wls)), key=lambda i: abs(eval_wls[i] - center_nm))
        t1, t2 = abs(st[ci]) ** 2, abs(sb[ci]) ** 2
        ph = math.degrees(np.angle(sb[ci] / (st[ci] + 1e-30)))
        print(
            f"[verify2d-{kind}] band={center_nm:.0f}nm: T_top={t1*100:.2f}% T_bot={t2*100:.2f}% "
            f"IL={-10*math.log10(max(t1+t2,1e-12)):.3f}dB imb={10*math.log10(max(t1,1e-12)/max(t2,1e-12)):+.2f}dB "
            f"dphi={ph:+.1f}deg dt={dt:.1f}s",
            flush=True,
        )

    wls_arr = np.asarray(wls_all, dtype=np.float64)
    s_top = np.concatenate(s_top_all)
    s_bot = np.concatenate(s_bot_all)
    s_r1 = np.concatenate(s_r1_all)
    s_r2 = np.concatenate(s_r2_all)
    t_top = np.abs(s_top) ** 2
    t_bot = np.abs(s_bot) ** 2
    t_tot = t_top + t_bot
    il_db = -10.0 * np.log10(np.maximum(t_tot, 1e-12))
    imb_db = 10.0 * np.log10(np.maximum(t_top, 1e-12) / np.maximum(t_bot, 1e-12))
    phase_deg = np.degrees(np.unwrap(np.angle(s_bot / (s_top + 1e-30))))
    phase_wrap = ((phase_deg + 180.0) % 360.0) - 180.0
    refl_tot = np.abs(s_r1) ** 2 + np.abs(s_r2) ** 2
    refl_db = 10.0 * np.log10(np.maximum(refl_tot, 1e-12))
    in_band = (wls_arr >= 1530.0) & (wls_arr <= 1590.0)

    summary = {
        "kind": kind,
        "model": "2d_bei_exact_4band_res20",
        "connected": bool(_check_port_connectivity(bm, cfg, kind)),
        "inband_1530_1590": {
            "il_mean_db": float(np.mean(il_db[in_band])),
            "il_min_db": float(np.min(il_db[in_band])),
            "il_max_db": float(np.max(il_db[in_band])),
            "max_abs_imbalance_db": float(np.max(np.abs(imb_db[in_band]))),
            "phase_mean_deg": float(np.mean(phase_wrap[in_band])),
            "phase_min_deg": float(np.min(phase_wrap[in_band])),
            "phase_max_deg": float(np.max(phase_wrap[in_band])),
            "max_refl_db": float(np.max(refl_db[in_band])),
        },
        "wls_nm": [float(v) for v in wls_arr],
        "t_top": [float(v) for v in t_top],
        "t_bot": [float(v) for v in t_bot],
        "il_db": [float(v) for v in il_db],
        "imb_db": [float(v) for v in imb_db],
        "phase_deg": [float(v) for v in phase_wrap],
        "refl_db": [float(v) for v in refl_db],
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        _atomic_json(out_dir / f"verify2d_{kind}.json", summary)
        _atomic_npz(
            out_dir / f"verify2d_sparams_{kind}.npz",
            wls_nm=wls_arr, s_bar=s_top, s_cross=s_bot, s_r1=s_r1, s_r2=s_r2,
        )
    return summary


def _load_diffusion_model(model_path: Path, tsr: int, device: th.device):
    model, diffusion = create_model_and_diffusion(
        image_size=128,
        class_cond=False,
        learn_sigma=True,
        num_channels=64,
        num_res_blocks=2,
        channel_mult="1,2,3,4",
        num_heads=4,
        num_head_channels=-1,
        num_heads_upsample=-1,
        attention_resolutions="32,16",
        dropout=0.0,
        diffusion_steps=1000,
        noise_schedule="cosine",
        timestep_respacing=str(tsr),
        use_kl=False,
        predict_xstart=False,
        rescale_timesteps=False,
        rescale_learned_sigmas=False,
        use_checkpoint=False,
        use_scale_shift_norm=True,
        resblock_updown=False,
        use_fp16=False,
        use_new_attention_order=False,
        gray_imgs=True,
    )
    sd = dist_util.load_state_dict(str(model_path), map_location="cpu")
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()
    return model, diffusion


def _xstart_to_top_density_th(pred_xstart: th.Tensor, target_shape: tuple[int, int], fixed_mask_t: th.Tensor, beta_proj: float) -> th.Tensor:
    d_img = 0.5 * pred_xstart + 0.5  # (1, 1, 128, 256)
    d_t = d_img.transpose(-2, -1)    # (1, 1, 256, 128): long axis = x, short axis = y
    d_res = F.interpolate(d_t, size=target_shape, mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
    d_sym = 0.5 * (d_res + th.flip(d_res, dims=[-1]))
    d_proj = project_density(d_sym, float(beta_proj))
    return th.where(fixed_mask_t, th.ones_like(d_proj), d_proj)


def _compare_2d_vs_3d_metrics(s2d: dict, s3d: dict) -> dict:
    i2 = s2d["inband_1530_1590"]
    i3 = s3d["inband_1530_1590"]
    t2_top = np.asarray(s2d["t_top"], dtype=np.float64)
    t2_bot = np.asarray(s2d["t_bot"], dtype=np.float64)
    t3_top = np.asarray(s3d["t_top"], dtype=np.float64)
    t3_bot = np.asarray(s3d["t_bot"], dtype=np.float64)
    wls = np.asarray(s2d["wls_nm"], dtype=np.float64)
    ib = (wls >= 1530.0) & (wls <= 1590.0)
    dph = ((i3["phase_mean_deg"] - i2["phase_mean_deg"] + 180.0) % 360.0) - 180.0
    return {
        "inband_2d": i2,
        "inband_3d": i3,
        "delta_3d_minus_2d": {
            "il_mean_db": float(i3["il_mean_db"] - i2["il_mean_db"]),
            "il_max_db": float(i3["il_max_db"] - i2["il_max_db"]),
            "max_abs_imbalance_db": float(i3["max_abs_imbalance_db"] - i2["max_abs_imbalance_db"]),
            "phase_mean_deg": float(dph),
            "max_refl_db": float(i3["max_refl_db"] - i2["max_refl_db"]),
            "max_abs_t_diff_inband": float(max(np.max(np.abs(t3_top[ib] - t2_top[ib])), np.max(np.abs(t3_bot[ib] - t2_bot[ib])))),
            "mean_abs_t_diff_inband": float(0.5 * (np.mean(np.abs(t3_top[ib] - t2_top[ib])) + np.mean(np.abs(t3_bot[ib] - t2_bot[ib])))),
        },
    }


def _plot_gap_overlay(out_png: Path, kind: str, bin_mask: np.ndarray, cfg, s2d: dict, s3d: dict, gap: dict, title_extra: str = "") -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=170)
    sx, sy = float(cfg.design_region_size_x_um), float(cfg.design_region_size_y_um)
    axes[0, 0].imshow(bin_mask.T, origin="lower", extent=[-0.5 * sx, 0.5 * sx, -0.5 * sy, 0.5 * sy], cmap="gray_r", vmin=0, vmax=1, aspect="equal")
    axes[0, 0].set_title(f"{kind} Diffusion Binary Topology ({bin_mask.shape[0]}x{bin_mask.shape[1]}, 50 nm)\n{title_extra}", fontsize=9.8, fontweight="bold")
    axes[0, 0].set_xlabel("x (um)")
    axes[0, 0].set_ylabel("y (um)")

    wls = np.asarray(s2d["wls_nm"], dtype=np.float64)
    axes[0, 1].axvspan(1530, 1590, color="#eef2ff", alpha=0.8)
    axes[0, 1].plot(wls, np.asarray(s2d["t_top"]) * 100, "--", color="#2563eb", lw=1.8, label="2D BEI T_top")
    axes[0, 1].plot(wls, np.asarray(s2d["t_bot"]) * 100, "--", color="#dc2626", lw=1.8, label="2D BEI T_bot")
    axes[0, 1].plot(wls, np.asarray(s3d["t_top"]) * 100, "-", color="#1d4ed8", lw=2.1, label="3D FDTD T_top")
    axes[0, 1].plot(wls, np.asarray(s3d["t_bot"]) * 100, "-", color="#b91c1c", lw=2.1, label="3D FDTD T_bot")
    axes[0, 1].set_title(f"Transmission: 2D BEI vs 3D res=20 (max|ΔT|={gap['delta_3d_minus_2d']['max_abs_t_diff_inband']*100:.2f}%)", fontsize=9.8, fontweight="bold")
    axes[0, 1].set_xlabel("Wavelength (nm)")
    axes[0, 1].set_ylabel("Transmission (%)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8.2)

    axes[1, 0].axvspan(1530, 1590, color="#eef2ff", alpha=0.8)
    axes[1, 0].plot(wls, s2d["il_db"], "--", color="#0f766e", lw=1.9, label=f"2D BEI (mean {gap['inband_2d']['il_mean_db']:.3f} dB)")
    axes[1, 0].plot(wls, s3d["il_db"], "-", color="#115e59", lw=2.2, label=f"3D FDTD (mean {gap['inband_3d']['il_mean_db']:.3f} dB)")
    axes[1, 0].set_title(f"Insertion Loss (ΔIL={gap['delta_3d_minus_2d']['il_mean_db']:+.3f} dB)", fontsize=9.8, fontweight="bold")
    axes[1, 0].set_xlabel("Wavelength (nm)")
    axes[1, 0].set_ylabel("IL (dB)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8.2)

    axes[1, 1].axvspan(1530, 1590, color="#eef2ff", alpha=0.8)
    axes[1, 1].plot(wls, s2d["phase_deg"], "--", color="#9333ea", lw=1.9, label=f"2D BEI (mean {gap['inband_2d']['phase_mean_deg']:+.1f}°)")
    axes[1, 1].plot(wls, s3d["phase_deg"], "-", color="#6b21a8", lw=2.2, label=f"3D FDTD (mean {gap['inband_3d']['phase_mean_deg']:+.1f}°)")
    axes[1, 1].set_title(f"Relative Phase (Δφ={gap['delta_3d_minus_2d']['phase_mean_deg']:+.2f}°)", fontsize=9.8, fontweight="bold")
    axes[1, 1].set_xlabel("Wavelength (nm)")
    axes[1, 1].set_ylabel("Phase (deg)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=8.2)

    fig.suptitle(f"2D BEI vs 3D FDTD (res=20) Zero-Shot Model Gap — {kind}", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png)
    plt.close(fig)


def run_calibrate(args: argparse.Namespace) -> None:
    mp.verbosity(0)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = args.ref_asset_dir.resolve()
    device = th.device("cuda:0" if th.cuda.is_available() else "cpu")

    print(f"[cal] loading 128x256 diffusion UNet from {args.model_path} on {device}...", flush=True)
    model, diffusion = _load_diffusion_model(args.model_path, args.tsr, device)

    results = {"model_path": str(args.model_path), "device": str(device), "couplers": {}}
    freqs = [1.0 / (w * 1e-3) for w in ohc.OPT_WLS_NM]
    for kind in ("1x2", "2x2"):
        cfg = ohc.make_coupler_cfg(kind, resolution=20)
        fixed_mask = ohc.get_coupler_fixed_mask(cfg, kind)
        npz_path = ref_dir / f"coupler_{kind}_drc_repaired_50nm.npz"
        ref3d_path = ref_dir / "meep_reverify" / kind / "verify_res20" / "coupler_verify_res20.json"
        with np.load(npz_path) as z:
            bm = (np.squeeze(z["arr_0"]) > 127.5).astype(np.float64)
        s2d = verify_coupler_2d_exact_4band(bm, cfg, kind, out_dir=out_dir)
        s3d_raw = json.loads(ref3d_path.read_text(encoding="utf-8"))
        # Normalize 3D JSON schema keys to match _compare_2d_vs_3d_metrics
        s3d = {
            "inband_1530_1590": s3d_raw["inband_1530_1590"],
            "wls_nm": s3d_raw["wls_nm"],
            "t_top": s3d_raw["t_top"],
            "t_bot": s3d_raw["t_bot"],
            "il_db": s3d_raw["il_db"],
            "phase_deg": s3d_raw["phase_deg"],
        }
        gap = _compare_2d_vs_3d_metrics(s2d, s3d)
        _plot_gap_overlay(out_dir / f"calibration_2d_vs_3d_{kind}.png", kind, bm, cfg, s2d, s3d, gap, title_extra="Ground-truth DRC-repaired coupler")

        # 2D BEI FD adjoint gradient check on softened ground-truth mask
        sim, opt = _build_2d_opt_problem(cfg, kind, freqs, max_run_time=80.0 if kind == "1x2" else 110.0, decay_by=1e-6)
        try:
            rng_g = np.random.default_rng(0)
            # Slightly jitter interior pixels to avoid flat max/min ties in offset_density
            soft = np.where(bm > 0.5, 0.78, 0.22).astype(np.float64) + rng_g.uniform(-0.02, 0.02, size=bm.shape)
            soft = np.clip(0.5 * (soft + soft[:, ::-1]), 0.05, 0.95)
            soft[fixed_mask] = 1.0
            fom0, g_top = _eval_and_grad_2d(opt, soft, cfg, fixed_mask, need_grad=True)
            h = 1e-3
            d = np.where(~fixed_mask, g_top, 0.0)
            d = 0.5 * (d + d[:, ::-1])
            d = d / max(float(np.max(np.abs(d))), 1e-12)
            adj_dir = float(np.sum(g_top * d))
            fp, _ = _eval_and_grad_2d(opt, soft + h * d, cfg, fixed_mask, need_grad=False)
            fm, _ = _eval_and_grad_2d(opt, soft - h * d, cfg, fixed_mask, need_grad=False)
            fd_dir = (fp - fm) / (2.0 * h)
            rel_err = abs(adj_dir - fd_dir) / max(abs(adj_dir), abs(fd_dir), 1e-12)
            fb = int(getattr(getattr(sim.fields, "backend_stats", None), "fallback_steps", -1))
            print(f"[cal-grad-{kind}] fom0={fom0:+.5f} adj={adj_dir:+.6e} fd={fd_dir:+.6e} rel_err={rel_err*100:.2f}% cpu_fb={fb}", flush=True)
            if rel_err >= 0.05:
                raise RuntimeError(f"2D BEI gradient check failed for {kind}: rel_err={rel_err:.4f}")
        finally:
            sim.reset_meep()
            gc.collect()

        # PyTorch UNet + exact_vjp smoke test
        th.manual_seed(42)
        xt = th.randn((1, 1, 128, 256), device=device, dtype=th.float32)
        t_idx = th.tensor([diffusion.num_timesteps - 1], device=device, dtype=th.long)
        fixed_t = th.as_tensor(fixed_mask, device=device, dtype=th.bool)
        g_top_t = th.as_tensor(g_top, device=device, dtype=th.float32)
        with th.enable_grad():
            xt_r = xt.detach().clone().requires_grad_(True)
            out_pmv = diffusion.p_mean_variance(model, xt_r, t_idx, clip_denoised=True)
            d_top = _xstart_to_top_density_th(out_pmv["pred_xstart"], (cfg.grid_nx, cfg.grid_ny), fixed_t, beta_proj=0.0)
            xt_g = exact_vjp(d_top, xt_r, g_top_t)
        vjp_norm = float(xt_g.norm().item())
        assert th.isfinite(xt_g).all() and vjp_norm > 0.0, f"Invalid exact_vjp for {kind}: norm={vjp_norm}"
        print(f"[cal-vjp-{kind}] OK norm={vjp_norm:.4e} d_top_shape={tuple(d_top.shape)}", flush=True)

        results["couplers"][kind] = {
            "gap": gap,
            "grad_check": {"fom0": fom0, "adj_dir": adj_dir, "fd_dir": fd_dir, "rel_err": rel_err, "cpu_fb": fb},
            "vjp_smoke_norm": vjp_norm,
        }
        print(
            f"[cal-{kind}] 2D IL={gap['inband_2d']['il_mean_db']:.3f}dB vs 3D IL={gap['inband_3d']['il_mean_db']:.3f}dB "
            f"(Δ={gap['delta_3d_minus_2d']['il_mean_db']:+.3f}dB) | "
            f"2D φ={gap['inband_2d']['phase_mean_deg']:+.1f}° vs 3D φ={gap['inband_3d']['phase_mean_deg']:+.1f}° "
            f"(Δφ={gap['delta_3d_minus_2d']['phase_mean_deg']:+.2f}°) | max|ΔT|={gap['delta_3d_minus_2d']['max_abs_t_diff_inband']*100:.2f}%",
            flush=True,
        )

    _atomic_json(out_dir / "calibration_2d_vs_3d.json", results)
    print(f"[cal] DONE -> {out_dir / 'calibration_2d_vs_3d.json'}", flush=True)


def _plot_trajectory(out_png: Path, rows: list[dict], best_mask: np.ndarray, cfg, kind: str, seed: int, eta: float, best_meta: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3), dpi=160)
    steps = [r["step"] for r in rows]
    axes[0].plot(steps, [r["fom"] for r in rows], color="#1d4ed8", lw=1.7, label="continuous x0_hat")
    b_rows = [r for r in rows if r["bin_fom"] != ""]
    if b_rows:
        axes[0].scatter([r["step"] for r in b_rows], [float(r["bin_fom"]) for r in b_rows], color="#dc2626", s=34, zorder=4, label="binary check")
    axes[0].set_title(f"{kind} seed={seed} eta={eta} FOM")
    axes[0].set_xlabel("DPS step")
    axes[0].set_ylabel("FOM (higher better)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(steps, [r["il_mean_db"] for r in rows], color="#0f766e", lw=1.7, label="IL mean (dB)")
    axes[1].plot(steps, [r["max_imb_db"] for r in rows], color="#d97706", lw=1.4, label="max|imb| (dB)")
    axes[1].set_title(f"IL / Imbalance (best bin IL={best_meta['il_mean_db']:.3f} dB)")
    axes[1].set_xlabel("DPS step")
    axes[1].set_ylabel("dB")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    sx, sy = float(cfg.design_region_size_x_um), float(cfg.design_region_size_y_um)
    axes[2].imshow(best_mask.T, origin="lower", extent=[-0.5 * sx, 0.5 * sx, -0.5 * sy, 0.5 * sy], cmap="gray_r", vmin=0, vmax=1, aspect="equal")
    axes[2].set_title(f"Best 2D binary (step {best_meta['step']}, conn={best_meta['connected']})\nφ={best_meta['mean_phase_deg']:.1f}° |imb|={best_meta['max_imb_db']:.2f}dB")
    axes[2].set_xlabel("x (um)")
    axes[2].set_ylabel("y (um)")

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def run_sample(args: argparse.Namespace) -> None:
    mp.verbosity(0)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    kind = args.kind
    seed = int(args.seed)
    base_eta = float(args.eta)
    T = int(args.tsr)

    cfg = ohc.make_coupler_cfg(kind, resolution=20)
    shape = (cfg.grid_nx, cfg.grid_ny)
    fixed_mask = ohc.get_coupler_fixed_mask(cfg, kind)
    freqs = [1.0 / (w * 1e-3) for w in ohc.OPT_WLS_NM]
    device = th.device("cuda:0" if th.cuda.is_available() else "cpu")

    th.manual_seed(seed)
    np.random.seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)

    model, diffusion = _load_diffusion_model(args.model_path, T, device)
    fixed_t = th.as_tensor(fixed_mask, device=device, dtype=th.bool)
    sim, opt = _build_2d_opt_problem(cfg, kind, freqs, max_run_time=60.0 if kind == "1x2" else 80.0, decay_by=1e-5)
    check_steps = set(int(s) for s in (60, 70, 80, 90, 95, T) if 1 <= s <= T)

    hist_path = out_dir / "history.csv"
    if hist_path.exists():
        hist_path.unlink()
    fields = [
        "step", "t_cur", "eta", "beta_proj", "fom", "il_mean_db", "il_max_db",
        "max_imb_db", "mean_phase_deg", "max_refl", "bin_err", "adj_norm",
        "xt_norm", "bin_fom", "elapsed_s", "cpu_fb",
    ]
    rows: list[dict] = []
    best_score = (0, float("-inf"))  # (connected_int, fom)
    best_mask = None
    best_meta = None
    t_start = time.perf_counter()

    def _eval_binary_candidate(d_cont: np.ndarray, step_num: int, tag: str) -> float:
        nonlocal best_score, best_mask, best_meta
        cand_best_f = float("-inf")
        for thr in (0.45, 0.50, 0.55):
            bm = (d_cont >= thr).astype(np.float64)
            bm = ((0.5 * (bm + bm[:, ::-1])) >= 0.5).astype(np.float64)
            bm[fixed_mask] = 1.0
            cm, cstats = ohc._clean_binary_specks_sym(bm, 4, fixed_mask)
            for variant, vmask in (("raw", bm), ("clean", cm)):
                if variant == "clean" and cstats["changed_pixels"] == 0:
                    continue
                f_b, _ = _eval_and_grad_2d(opt, vmask, cfg, fixed_mask, need_grad=False)
                m_b = ohc._summarize_coeffs(opt.get_objective_arguments(), kind)
                conn = _check_port_connectivity(vmask, cfg, kind)
                if f_b > cand_best_f:
                    cand_best_f = f_b
                sc = (1 if conn else 0, f_b)
                if sc > best_score:
                    best_score = sc
                    best_mask = vmask.copy()
                    best_meta = {
                        "kind": kind, "seed": seed, "base_eta": base_eta, "tsr": T,
                        "step": int(step_num), "tag": f"{tag}_thr{thr:.2f}_{variant}",
                        "connected": bool(conn), "fom": float(f_b), **m_b,
                    }
                    _atomic_npz(out_dir / "best_2d_binary.npz", arr_0=((best_mask > 0.5).astype(np.uint8) * 255)[None, :, :, None])
                    _atomic_json(out_dir / "best_2d_meta.json", best_meta)
        return cand_best_f

    try:
        x = th.randn((1, 1, 128, 256), device=device, dtype=th.float32)
        indices = list(range(diffusion.num_timesteps))[::-1]
        print(f"[diff2d-{kind}:s{seed}] start T={T} eta={base_eta} device={device} shape={shape}", flush=True)
        for idx_i, t_cur in enumerate(indices):
            t_step0 = time.perf_counter()
            step_num = idx_i + 1
            step_eta, beta_proj = continuation(step_num, T, base_eta)
            t_tensor = th.tensor([t_cur], device=device, dtype=th.long)

            with th.no_grad():
                out_pmv = diffusion.p_mean_variance(model, x, t_tensor, clip_denoised=True)
                d_top_np = _xstart_to_top_density_th(out_pmv["pred_xstart"], shape, fixed_t, beta_proj).detach().cpu().numpy()

            fom, g_top = _eval_and_grad_2d(opt, d_top_np, cfg, fixed_mask, need_grad=True)
            m = ohc._summarize_coeffs(opt.get_objective_arguments(), kind)
            adj_norm = float(np.linalg.norm(g_top))
            bin_err = float(np.mean(4.0 * d_top_np * (1.0 - d_top_np)))

            g_top_t = th.as_tensor(g_top, device=device, dtype=th.float32)
            with th.enable_grad():
                xt_r = x.detach().clone().requires_grad_(True)
                pmv_g = diffusion.p_mean_variance(model, xt_r, t_tensor, clip_denoised=True)
                d_top_g = _xstart_to_top_density_th(pmv_g["pred_xstart"], shape, fixed_t, beta_proj)
                xt_grad = exact_vjp(d_top_g, xt_r, g_top_t)
            xt_norm = float(xt_grad.norm().item())
            xt_rms = xt_grad.pow(2).mean().sqrt().clamp(min=1e-12)
            xt_step = xt_grad / xt_rms

            noise = th.randn_like(x)
            nonzero = 1.0 if t_cur != 0 else 0.0
            x = out_pmv["mean"] + nonzero * th.exp(0.5 * out_pmv["log_variance"]) * noise + float(step_eta) * xt_step
            x = th.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)

            bin_fom_str = ""
            if step_num in check_steps:
                tag = "final_x0" if t_cur == 0 else f"ckpt{step_num}"
                bf = _eval_binary_candidate(d_top_np, step_num, tag)
                bin_fom_str = f"{bf:.6f}"
                if t_cur == 0:
                    x0_final = (0.5 * x + 0.5).transpose(-2, -1)
                    x0_final = F.interpolate(x0_final, size=shape, mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
                    x0_final = (0.5 * (x0_final + th.flip(x0_final, dims=[-1]))).detach().cpu().numpy()
                    _eval_binary_candidate(x0_final, step_num, "final_sample")

            fb = int(getattr(getattr(sim.fields, "backend_stats", None), "fallback_steps", -1))
            row = {
                "step": step_num, "t_cur": t_cur, "eta": step_eta, "beta_proj": beta_proj,
                "fom": fom, "il_mean_db": m["il_mean_db"], "il_max_db": m["il_max_db"],
                "max_imb_db": m["max_imb_db"], "mean_phase_deg": m["mean_phase_deg"],
                "max_refl": m["max_refl"], "bin_err": bin_err, "adj_norm": adj_norm,
                "xt_norm": xt_norm, "bin_fom": bin_fom_str,
                "elapsed_s": time.perf_counter() - t_step0, "cpu_fb": fb,
            }
            rows.append(row)
            ex = hist_path.exists()
            with hist_path.open("a", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=fields)
                if not ex:
                    wr.writeheader()
                wr.writerow(row)
            if step_num == 1 or step_num % 10 == 0 or step_num in check_steps:
                bstr = f" binFOM={bin_fom_str}" if bin_fom_str else ""
                print(
                    f"[diff2d-{kind}:s{seed}] step={step_num:03d}/{T} eta={step_eta:.4f} beta={beta_proj:.1f} "
                    f"FOM={fom:+.5f} IL={m['il_mean_db']:.2f}dB |imb|={m['max_imb_db']:.2f}dB "
                    f"φ={m['mean_phase_deg']:.1f}° bin={bin_err:.3f}{bstr} dt={row['elapsed_s']:.2f}s fb={fb}",
                    flush=True,
                )
    finally:
        sim.reset_meep()
        gc.collect()

    assert best_mask is not None and best_meta is not None
    best_meta["total_elapsed_s"] = float(time.perf_counter() - t_start)
    _atomic_json(out_dir / "best_2d_meta.json", best_meta)
    _plot_trajectory(out_dir / "trajectory_summary.png", rows, best_mask, cfg, kind, seed, base_eta, best_meta)
    (out_dir / "status.txt").write_text("completed\n", encoding="utf-8")
    print(
        f"[diff2d-{kind}:s{seed}] DONE ({best_meta['total_elapsed_s']:.1f}s) | "
        f"best step={best_meta['step']} conn={best_meta['connected']} FOM={best_meta['fom']:+.5f} "
        f"IL={best_meta['il_mean_db']:.3f}dB |imb|={best_meta['max_imb_db']:.2f}dB φ={best_meta['mean_phase_deg']:.1f}°",
        flush=True,
    )


def run_audit_gap(args: argparse.Namespace) -> None:
    mp.verbosity(0)
    kind = args.kind
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_dirs = sorted(p for p in args.seeds_root.resolve().iterdir() if p.is_dir() and (p / "best_2d_meta.json").is_file() and (p / "best_2d_binary.npz").is_file())
    if not seed_dirs:
        raise FileNotFoundError(f"No completed seed directories found under {args.seeds_root}")

    candidates = []
    for sd in seed_dirs:
        meta = json.loads((sd / "best_2d_meta.json").read_text(encoding="utf-8"))
        candidates.append((1 if meta["connected"] else 0, float(meta["fom"]), sd, meta))
        print(
            f"[seed-{kind}] {sd.name}: conn={meta['connected']} FOM={meta['fom']:+.5f} "
            f"IL={meta['il_mean_db']:.3f}dB |imb|={meta['max_imb_db']:.2f}dB φ={meta['mean_phase_deg']:.1f}° "
            f"({meta['tag']})",
            flush=True,
        )
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, _, best_dir, best_meta = candidates[0]
    best_npz = best_dir / "best_2d_binary.npz"
    with np.load(best_npz) as z:
        bm = (np.squeeze(z["arr_0"]) > 127.5).astype(np.float64)
    print(f"[audit-gap-{kind}] selected {best_dir.name} (conn={best_meta['connected']}, FOM={best_meta['fom']:+.5f})", flush=True)

    cfg = ohc.make_coupler_cfg(kind, resolution=20)
    s2d = verify_coupler_2d_exact_4band(bm, cfg, kind, out_dir=out_dir)
    # Exact 3D res=20 zero-shot verification (same function as main pipeline)
    ohc.mp = mp
    s3d_dir = out_dir / "verify_3d_zeroshot"
    s3d = ohc.verify_coupler_exact_4band(bm, cfg, kind, s3d_dir, physical_gpu=int(args.physical_gpu))
    gap = _compare_2d_vs_3d_metrics(s2d, s3d)

    out_payload = {
        "kind": kind,
        "selected_seed_dir": str(best_dir),
        "selected_binary_npz": str(best_npz),
        "selected_seed_meta": best_meta,
        "all_seeds": [{"dir": sd.name, **meta} for _, _, sd, meta in candidates],
        "gap_2d_vs_3d": gap,
        "verify_2d": s2d,
        "verify_3d_inband": s3d["inband_1530_1590"],
    }
    _atomic_json(out_dir / f"gap_2d_vs_3d_{kind}.json", out_payload)
    _plot_gap_overlay(
        out_dir / f"gap_2d_vs_3d_{kind}.png",
        kind, bm, cfg, s2d, s3d, gap,
        title_extra=f"Selected {best_dir.name} (conn={best_meta['connected']})",
    )
    print(
        f"[GAP-{kind}] 2D IL={gap['inband_2d']['il_mean_db']:.3f}dB vs 3D IL={gap['inband_3d']['il_mean_db']:.3f}dB "
        f"(ΔIL={gap['delta_3d_minus_2d']['il_mean_db']:+.3f}dB) | "
        f"2D |imb|={gap['inband_2d']['max_abs_imbalance_db']:.2f}dB vs 3D |imb|={gap['inband_3d']['max_abs_imbalance_db']:.2f}dB | "
        f"2D φ={gap['inband_2d']['phase_mean_deg']:+.1f}° vs 3D φ={gap['inband_3d']['phase_mean_deg']:+.1f}° "
        f"(Δφ={gap['delta_3d_minus_2d']['phase_mean_deg']:+.2f}°) | max|ΔT|={gap['delta_3d_minus_2d']['max_abs_t_diff_inband']*100:.2f}%",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("calibrate", "sample", "audit-gap"), required=True)
    p.add_argument("--kind", choices=("1x2", "2x2"), default="1x2")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    p.add_argument("--ref-asset-dir", type=Path, default=DEFAULT_REF_ASSET_DIR)
    p.add_argument("--seeds-root", type=Path, default=None)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--eta", type=float, default=0.15)
    p.add_argument("--tsr", type=int, default=100)
    p.add_argument("--physical-gpu", type=int, default=3)
    args = p.parse_args()

    if args.mode == "calibrate":
        run_calibrate(args)
    elif args.mode == "sample":
        run_sample(args)
    else:
        if args.seeds_root is None:
            raise ValueError("--seeds-root is required for --mode audit-gap")
        run_audit_gap(args)


if __name__ == "__main__":
    main()
