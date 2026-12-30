#!/usr/bin/env python3
"""Calibrate smooth 3D 70-deg delay arms, assemble the Hybrid 1->2->4 Cascaded
AMZI 4-channel X-cut TFLN WDM (300/150 nm, 1530/1550/1570/1590 nm), and verify
both via Tier A (res=20 couplers + res=12 delay S-matrix cascade) and Tier B
(monolithic 3D Meep 1.37+ CUDA FDTD blocks + full-chip if < 105M voxels).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guided_diffusion.pbs_platform import get_pbs_platform_config

BASE_PLATFORM = "tfln_xcut_300_150_wdm4_64x36_3d"
CHANNEL_WLS_NM = (1530.0, 1550.0, 1570.0, 1590.0)
CHANNEL_COLORS = ("#2563eb", "#059669", "#d97706", "#dc2626")
WG_W = 0.80
PORT_DY = 1.20
C1_LEN = 12.0
C2_LEN = 22.0
VERIFY_BAND_SPECS = (
    (1.53, [1515.0 + 2.5 * i for i in range(11)], 1530.0),  # 1515..1540
    (1.55, [1542.5 + 2.5 * i for i in range(8)], 1550.0),   # 1542.5..1560
    (1.57, [1562.5 + 2.5 * i for i in range(8)], 1570.0),   # 1562.5..1580
    (1.59, [1582.5 + 2.5 * i for i in range(10)], 1590.0),  # 1582.5..1605
)
PASS1_BAND_SPECS = (
    (1.54, [1515.0 + 2.5 * i for i in range(19)], 1540.0),  # 1515..1560
    (1.58, [1562.5 + 2.5 * i for i in range(18)], 1580.0),  # 1562.5..1605
)

_MEEP_MOD = None
_PRINT_LOCK = threading.Lock()


def _import_meep():
    global _MEEP_MOD
    if _MEEP_MOD is None:
        import meep as mp
        mp.verbosity(0)
        _MEEP_MOD = mp
    return _MEEP_MOD


def _safe_print(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, flush=True)


def _atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _query_gpus_nvidia_smi() -> list[dict]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,utilization.gpu,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            gpus.append({
                "index": int(parts[0]),
                "free_mib": int(float(parts[1])),
                "util_pct": int(float(parts[2])),
                "total_mib": int(float(parts[3])),
            })
        except ValueError:
            continue
    return gpus


def _select_worker_gpus(primary_gpu: int, gpus_arg: str, min_secondary_vram_mib: int) -> list[int]:
    spec = (gpus_arg or "auto").strip().lower()
    if spec != "auto":
        selected: list[int] = []
        for tok in spec.split(","):
            tok = tok.strip()
            if not tok:
                continue
            gid = int(tok)
            if gid not in selected:
                selected.append(gid)
        return selected if selected else [int(primary_gpu)]

    primary = int(primary_gpu)
    info = _query_gpus_nvidia_smi()
    candidates = [
        g for g in info
        if g["index"] != primary and g["free_mib"] >= int(min_secondary_vram_mib)
    ]
    candidates.sort(key=lambda g: (-g["free_mib"], g["util_pct"], g["index"]))
    if candidates:
        return [primary, int(candidates[0]["index"])]
    return [primary]


def _atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_bin(path: Path) -> np.ndarray:
    with np.load(path) as z:
        k = "arr_0" if "arr_0" in z.files else z.files[0]
        arr = np.squeeze(np.asarray(z[k], dtype=np.float64))
    if np.nanmax(arr) > 1.0:
        arr = arr / 255.0
    return (arr > 0.5).astype(np.float64)


def _downsample_2x_xy(arr: np.ndarray) -> np.ndarray:
    nx, ny = arr.shape[0] // 2 * 2, arr.shape[1] // 2 * 2
    sub = arr[:nx, :ny]
    if arr.ndim == 2:
        return sub.reshape(nx // 2, 2, ny // 2, 2).mean(axis=(1, 3))
    return sub.reshape(nx // 2, 2, ny // 2, 2, arr.shape[2]).mean(axis=(1, 3))


def _upper_arm_half_curve(R_bend: float, theta_deg: float, L_diag: float, y_base: float = PORT_DY, n_arc: int = 240):
    """First half of symmetric 4-arc upper arm: Arc 1 + optional Ramp 1 + Arc 2, ending horizontal at y_base + H."""
    th = math.radians(theta_deg)
    pts = [(0.0, y_base)]
    x, y = 0.0, y_base
    # Arc 1: 0 -> +th
    cx, cy = x, y + R_bend
    for a in np.linspace(0.0, th, n_arc)[1:]:
        pts.append((cx + R_bend * math.sin(a), cy - R_bend * math.cos(a)))
    x, y = pts[-1]
    if L_diag > 0.0:
        for s in np.linspace(0.0, L_diag, max(10, int(L_diag * 20)))[1:]:
            pts.append((x + s * math.cos(th), y + s * math.sin(th)))
        x, y = pts[-1]
    # Arc 2: +th -> 0
    cx, cy = x + R_bend * math.sin(th), y - R_bend * math.cos(th)
    for a in np.linspace(th, 0.0, n_arc)[1:]:
        pts.append((cx - R_bend * math.sin(a), cy + R_bend * math.cos(a)))
    arr = np.asarray(pts, dtype=np.float64)
    arc_half = float(np.sum(np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))))
    Lx_half = float(arr[-1, 0])
    H = float(np.max(arr[:, 1]) - y_base)
    return arr, Lx_half, H, arc_half


def _upper_arm_curve(R_bend: float, theta_deg: float, L_diag: float, y_base: float = PORT_DY, n_arc: int = 240):
    """4 circular arcs of radius R_bend + symmetric straight ramps L_diag at +/-theta (exact mirror symmetry)."""
    half, Lx_half, H, _ = _upper_arm_half_curve(R_bend, theta_deg, L_diag, y_base=y_base, n_arc=n_arc)
    right = half[-2::-1].copy()
    right[:, 0] = 2.0 * Lx_half - right[:, 0]
    arr = np.vstack([half, right])
    arc = float(np.sum(np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))))
    Lx = float(arr[-1, 0])
    return arr, Lx, H, arc


def _circular_sbend_curve(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    R_bend: float,
    n_arc: int = 120,
) -> np.ndarray:
    """C1-continuous 2-arc circular S-bend with horizontal end tangents and R_min >= R_bend."""
    dx = float(x1 - x0)
    dy = float(y1 - y0)
    if dx <= 0.0:
        raise ValueError(f"S-bend requires x1 > x0, got dx={dx}")
    ady = abs(dy)
    if ady < 1e-9:
        return np.column_stack([np.linspace(x0, x1, max(20, n_arc)), np.full(max(20, n_arc), y0)])
    cos_min = 1.0 - ady / (2.0 * R_bend)
    if cos_min < 0.0:
        raise ValueError(f"S-bend |dy|={ady} exceeds 2*R_bend={2.0*R_bend}")
    th_min = math.acos(cos_min)
    dx_min = 2.0 * R_bend * math.sin(th_min)
    if dx + 1e-9 < dx_min:
        raise ValueError(f"S-bend dx={dx:.3f} um < minimum dx={dx_min:.3f} um for R_bend={R_bend}")
    # Prefer the largest single tangent-arc radius R_eff >= R_bend spanning dx exactly.
    R_eff = max(R_bend, (dx * dx + ady * ady) / (4.0 * ady))
    th = math.acos(max(-1.0, min(1.0, 1.0 - ady / (2.0 * R_eff))))
    dx_arc = 2.0 * R_eff * math.sin(th)
    lead = max(0.0, 0.5 * (dx - dx_arc))
    sgn = 1.0 if dy > 0.0 else -1.0

    pts = [(x0, y0)]
    if lead > 1e-9:
        for s in np.linspace(0.0, lead, 16)[1:]:
            pts.append((x0 + s, y0))
    xs0, ys0 = pts[-1]
    cx1, cy1 = xs0, ys0 + sgn * R_eff
    for a in np.linspace(0.0, th, n_arc)[1:]:
        pts.append((cx1 + R_eff * math.sin(a), cy1 - sgn * R_eff * math.cos(a)))
    xm, ym = pts[-1]
    cx2, cy2 = xm + R_eff * math.sin(th), ym - sgn * R_eff * math.cos(th)
    for a in np.linspace(th, 0.0, n_arc)[1:]:
        pts.append((cx2 - R_eff * math.sin(a), cy2 + sgn * R_eff * math.cos(a)))
    if lead > 1e-9:
        xe, ye = pts[-1]
        for s in np.linspace(0.0, lead, 16)[1:]:
            pts.append((xe + s, y1))
    arr = np.asarray(pts, dtype=np.float64)
    arr[-1] = (x1, y1)
    return arr


def _lower_arm_curve(Lx: float, H_bow: float = 1.50, y_base: float = -PORT_DY, n_pts: int = 800):
    xs = np.linspace(0.0, Lx, n_pts)
    ys = y_base - 0.5 * H_bow * (1.0 - np.cos(2.0 * math.pi * xs / Lx))
    arr = np.column_stack([xs, ys])
    arc = float(np.sum(np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))))
    return arr, arc


def _lower_arm_half_curve(Lx: float, H_bow: float = 1.50, y_base: float = -PORT_DY, n_pts: int = 400):
    xs = np.linspace(0.0, 0.5 * Lx, n_pts)
    ys = y_base - 0.5 * H_bow * (1.0 - np.cos(2.0 * math.pi * xs / Lx))
    arr = np.column_stack([xs, ys])
    arc_half = float(np.sum(np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))))
    return arr, arc_half


def solve_delay_arm_params(dL_target: float, R_bend: float, theta_pref_deg: float = 45.0, H_bow: float = 1.50) -> dict:
    """Solve (theta_deg, L_diag) so S_upper - S_lower == dL_target with exact R_min=R_bend."""
    def _dL_for_theta_only(th_deg: float) -> float:
        _, lx, _, su = _upper_arm_curve(R_bend, th_deg, 0.0, n_arc=120)
        _, sl = _lower_arm_curve(lx, H_bow=H_bow, n_pts=400)
        return (su - sl) - dL_target

    f_pref = _dL_for_theta_only(theta_pref_deg)
    if f_pref >= 0.0:
        th_sol = float(brentq(_dL_for_theta_only, 5.0, theta_pref_deg, xtol=1e-4))
        ld_sol = 0.0
    else:
        th_sol = float(theta_pref_deg)
        def _dL_for_ld(ld: float) -> float:
            _, lx, _, su = _upper_arm_curve(R_bend, th_sol, ld, n_arc=120)
            _, sl = _lower_arm_curve(lx, H_bow=H_bow, n_pts=400)
            return (su - sl) - dL_target
        ld_sol = float(brentq(_dL_for_ld, 0.0, 200.0, xtol=1e-4))

    up_half, _, _, _ = _upper_arm_half_curve(R_bend, th_sol, ld_sol, n_arc=240)
    up, lx, H, su = _upper_arm_curve(R_bend, th_sol, ld_sol, n_arc=240)
    lo_half, _ = _lower_arm_half_curve(lx, H_bow=H_bow, n_pts=400)
    lo, sl = _lower_arm_curve(lx, H_bow=H_bow, n_pts=800)
    return {
        "R_bend_um": float(R_bend),
        "theta_deg": th_sol,
        "L_diag_um": ld_sol,
        "Lx_um": lx,
        "H_upper_um": H,
        "H_bow_um": float(H_bow),
        "arc_upper_um": su,
        "arc_lower_um": sl,
        "dL_geom_um": su - sl,
        "upper_pts": up,
        "lower_pts": lo,
        "upper_half_pts": up_half,
        "lower_half_pts": lo_half,
    }


def _rasterize_curves_3d(curves: list[np.ndarray], xs: np.ndarray, ys: np.ndarray, cfg, wg_w: float = WG_W, nz: int = 8):
    dx_g = float(xs[1] - xs[0])
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    pts_xy = np.column_stack([X.ravel(), Y.ravel()])
    min_dist = np.full(pts_xy.shape[0], 1e9, dtype=np.float64)
    for c in curves:
        tree = cKDTree(c)
        d, _ = tree.query(pts_xy, workers=1)
        min_dist = np.minimum(min_dist, d)
    dist = min_dist.reshape(len(xs), len(ys))
    h_etch = cfg.etch_depth_um
    tan_a = math.tan(math.radians(cfg.sidewall_angle_deg))
    w3d = np.zeros((len(xs), len(ys), nz), dtype=np.float64)
    for k in range(nz):
        depth_from_top = h_etch * (1.0 - k / (nz - 1))
        hw = 0.5 * wg_w + depth_from_top * tan_a
        w3d[:, :, k] = np.clip(0.5 + (hw - dist) / dx_g, 0.0, 1.0)
    top_bin = (dist <= 0.5 * wg_w).astype(np.float64)
    return w3d, top_bin


def _paste_block(dst: np.ndarray, xs: np.ndarray, ys: np.ndarray, src: np.ndarray, cx: float, cy: float, lx: float, ly: float) -> None:
    """Bilinear-safe nearest/index paste of a 2D or 3D block centered at (cx, cy) spanning (lx, ly)."""
    ix = np.where((xs >= cx - 0.5 * lx - 1e-9) & (xs <= cx + 0.5 * lx + 1e-9))[0]
    iy = np.where((ys >= cy - 0.5 * ly - 1e-9) & (ys <= cy + 0.5 * ly + 1e-9))[0]
    if len(ix) == 0 or len(iy) == 0:
        return
    sx_n, sy_n = src.shape[0], src.shape[1]
    u = np.clip(np.rint(((xs[ix] - (cx - 0.5 * lx)) / lx) * (sx_n - 1)).astype(int), 0, sx_n - 1)
    v = np.clip(np.rint(((ys[iy] - (cy - 0.5 * ly)) / ly) * (sy_n - 1)).astype(int), 0, sy_n - 1)
    sub = src[np.ix_(u, v)] if src.ndim == 2 else src[np.ix_(u, v, np.arange(src.shape[2]))]
    dst[np.ix_(ix, iy)] = np.maximum(dst[np.ix_(ix, iy)], sub)


def _measure_single_arm_3d(
    curve_pts: np.ndarray,
    Lx: float,
    y_in: float,
    y_lo: float,
    y_hi: float,
    res: int,
    cfg,
    label: str,
    y_out: float | None = None,
    band_specs=VERIFY_BAND_SPECS,
    half_arm: bool = False,
    cache_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Measure exact Zelmon complex S21(wl) of one slanted 70-deg arm (or symmetric half-arm) at res."""
    if cache_path is not None and cache_path.is_file():
        with np.load(cache_path) as zc:
            wls_cached = np.asarray(zc["wls_nm"], dtype=np.float64)
            s21_cached = np.asarray(zc["s21"], dtype=np.complex128)
        t_pct = np.abs(s21_cached) ** 2 * 100.0
        print(
            f"  [arm-3d:{label}] cache hit -> {cache_path.name} "
            f"T=[{t_pct.min():.2f}%, {t_pct.max():.2f}%] mean={t_pct.mean():.2f}%",
            flush=True,
        )
        return wls_cached, s21_cached

    if y_out is None:
        y_out = y_in
    mp = _import_meep()
    from guided_diffusion.pbs_builder import create_pbs_mediums, select_pol_band

    t_arm0 = time.perf_counter()
    os.environ["RESOLUTION"] = str(res)
    dx_g = 1.0 / res
    wx = round((Lx + 6.0) * res) / res
    wy = round((y_hi - y_lo) * res) / res
    sx = round((wx + 4.0) * res) / res
    sy = round((wy + 3.0) * res) / res
    sz = 4.0
    yc_box = 0.5 * (y_lo + y_hi)
    y_in_sim = y_in - yc_box
    y_out_sim = y_out - yc_box
    nx, ny, nz = int(round(wx * res)), int(round(wy * res)), 8
    xs = np.linspace(-0.5 * wx + 0.5 * dx_g, 0.5 * wx - 0.5 * dx_g, nx)
    ys = np.linspace(-0.5 * wy + 0.5 * dx_g, 0.5 * wy - 0.5 * dx_g, ny)

    # Shift curve x from [0, Lx] -> [-Lx/2, +Lx/2] and y by -yc_box so cell is centered at (0, 0)
    c = curve_pts.copy()
    c[:, 0] -= 0.5 * Lx
    c[:, 1] -= yc_box
    ll = np.column_stack([np.linspace(-0.5 * wx - 1.5, -0.5 * Lx, 30), np.full(30, y_in_sim)])
    lr = np.column_stack([np.linspace(0.5 * Lx, 0.5 * wx + 1.5, 30), np.full(30, y_out_sim)])
    c_full = np.vstack([ll[:-1], c, lr[1:]])
    arc_total = float(np.sum(np.hypot(np.diff(c[:, 0]), np.diff(c[:, 1]))))
    w3d, _ = _rasterize_curves_3d([c_full], xs, ys, cfg, wg_w=WG_W, nz=nz)
    weights_flat = w3d.ravel()

    src_x = -0.5 * Lx - 2.2
    mon_in_x = -0.5 * Lx - 1.4
    mon_out_x = 0.5 * Lx + 1.4
    pml = [mp.PML(1.5, direction=mp.X), mp.PML(1.5, direction=mp.Y), mp.PML(1.0, direction=mp.Z)]
    h_etch = cfg.etch_depth_um
    z_slab_top = -0.5 * cfg.film_thickness_um + cfg.slab_thickness_um
    z_slab_c = -0.5 * cfg.film_thickness_um + 0.5 * cfg.slab_thickness_um
    tan_a = math.tan(math.radians(cfg.sidewall_angle_deg))
    w_bot = WG_W + 2.0 * h_etch * tan_a

    wls_all, s21_all, t_ends = [], [], []
    for band_wl, eval_wls, _ in band_specs:
        fcen = 1.0 / band_wl
        f_eval = [1.0 / (w * 1e-3) for w in eval_wls]
        f_min, f_max = min(f_eval), max(f_eval)
        fcen_src = 0.5 * (f_min + f_max)
        fwidth = max(0.25 * fcen_src, 1.5 * (f_max - f_min))
        t_src_est = 10.0 / fwidth
        t_min_total = t_src_est + (arc_total + 4.0) * 2.05
        t_max_total = t_src_est + (arc_total + 6.0) * 2.15 + 90.0
        core, clad, _ = create_pbs_mediums(mp, cfg, fcen)
        mg = mp.MaterialGrid(mp.Vector3(nx, ny, nz), clad, core, weights=weights_flat, grid_type="U_MEAN")
        geom = [
            mp.Block(size=mp.Vector3(sx, wy + 1.0, cfg.slab_thickness_um), center=mp.Vector3(0.0, 0.0, z_slab_c), material=core),
            mp.Block(size=mp.Vector3(wx, wy, h_etch), center=mp.Vector3(0.0, 0.0, z_slab_top + 0.5 * h_etch), material=mg),
        ]
        for side, y_stub in ((-1.0, y_in_sim), (1.0, y_out_sim)):
            stub_l = 0.5 * sx - 0.5 * wx + 0.5
            stub_cx = side * (0.5 * wx + 0.5 * stub_l - 0.25)
            verts = [
                mp.Vector3(stub_cx - 0.5 * stub_l, y_stub - 0.5 * w_bot, z_slab_top),
                mp.Vector3(stub_cx + 0.5 * stub_l, y_stub - 0.5 * w_bot, z_slab_top),
                mp.Vector3(stub_cx + 0.5 * stub_l, y_stub + 0.5 * w_bot, z_slab_top),
                mp.Vector3(stub_cx - 0.5 * stub_l, y_stub + 0.5 * w_bot, z_slab_top),
            ]
            geom.append(mp.Prism(verts, height=h_etch, axis=mp.Vector3(0, 0, 1), sidewall_angle=math.radians(cfg.sidewall_angle_deg), material=core))
        src_vol = mp.Volume(center=mp.Vector3(src_x, y_in_sim, 0.0), size=mp.Vector3(0.0, 2.2, 2.0))
        sim = mp.Simulation(
            cell_size=mp.Vector3(sx, sy, sz),
            boundary_layers=pml,
            geometry=geom,
            default_material=clad,
            sources=[],
            resolution=res,
            eps_averaging=False,
        )
        src_band = select_pol_band(mp, sim, cfg, fcen, src_vol, "TE", mp.NO_PARITY)
        sim.change_sources([
            mp.EigenModeSource(
                mp.GaussianSource(fcen_src, fwidth=fwidth),
                center=mp.Vector3(src_x, y_in_sim, 0.0),
                size=mp.Vector3(0.0, 2.2, 2.0),
                eig_band=src_band,
                eig_parity=mp.NO_PARITY,
                direction=mp.NO_DIRECTION,
                eig_kpoint=mp.Vector3(1.0, 0.0, 0.0),
            )
        ])
        m_in = sim.add_mode_monitor(f_eval, mp.ModeRegion(center=mp.Vector3(mon_in_x, y_in_sim, 0.0), size=mp.Vector3(0.0, 2.2, 2.0)))
        m_out = sim.add_mode_monitor(f_eval, mp.ModeRegion(center=mp.Vector3(mon_out_x, y_out_sim, 0.0), size=mp.Vector3(0.0, 2.2, 2.0)))
        sim.run(
            until_after_sources=mp.stop_when_dft_decayed(
                tol=1e-6,
                minimum_run_time=t_min_total,
                maximum_run_time=t_max_total,
            )
        )
        t_ends.append(float(sim.meep_time()))
        a_in = sim.get_eigenmode_coefficients(m_in, [src_band], eig_parity=mp.NO_PARITY).alpha[0, :, 0]
        a_out = sim.get_eigenmode_coefficients(m_out, [src_band], eig_parity=mp.NO_PARITY).alpha[0, :, 0]
        s21 = a_out / (a_in + 1e-30)
        wls_all.extend(eval_wls)
        s21_all.append(s21)
        sim.reset_meep()
        gc.collect()
    wls_arr = np.asarray(wls_all, dtype=np.float64)
    s21_arr = np.asarray(np.concatenate(s21_all), dtype=np.complex128)
    if half_arm:
        s21_arr = s21_arr ** 2
    if cache_path is not None:
        _atomic_npz(cache_path, wls_nm=wls_arr, s21=s21_arr, half_arm=np.array(half_arm))
    dt_arm = time.perf_counter() - t_arm0
    t_pct = np.abs(s21_arr) ** 2 * 100.0
    print(
        f"  [arm-3d:{label}] res={res} {'half->full' if half_arm else 'full'} bands={len(band_specs)} "
        f"arc={arc_total:.2f}um T=[{t_pct.min():.2f}%, {t_pct.max():.2f}%] mean={t_pct.mean():.2f}% "
        f"t_end=[{','.join(f'{t:.0f}' for t in t_ends)}] dt={dt_arm:.1f}s",
        flush=True,
    )
    return wls_arr, s21_arr


def _amzi_transfer(s1_top, s1_bot, s2_bar, s2_cross, s_up, s_lo):
    u = s1_top * s_up
    l = s1_bot * s_lo
    e_top = s2_bar * u + s2_cross * l
    e_bot = s2_cross * u + s2_bar * l
    return e_top, e_bot


def _load_stage_checkpoint(name: str, cache_dir: Path, R_bend: float, res_cal: int, n_wls: int) -> dict | None:
    jp = cache_dir / f"stage_{name}.json"
    npzp = cache_dir / f"stage_{name}.npz"
    if not (jp.is_file() and npzp.is_file()):
        return None
    meta = json.loads(jp.read_text(encoding="utf-8"))
    if abs(float(meta.get("r_bend_um", -1.0)) - float(R_bend)) > 1e-6:
        return None
    if int(meta.get("res_cal", -1)) != int(res_cal):
        return None
    with np.load(npzp) as z:
        s_up = np.asarray(z["s_up"], dtype=np.complex128)
        if s_up.shape[0] != n_wls:
            return None
        return {
            "name": name,
            "arm": meta["arm"],
            "upper_pts": np.asarray(z["upper_pts"], dtype=np.float64),
            "lower_pts": np.asarray(z["lower_pts"], dtype=np.float64),
            "s_up": s_up,
            "s_lo": np.asarray(z["s_lo"], dtype=np.complex128),
            "e_top": np.asarray(z["e_top"], dtype=np.complex128),
            "e_bot": np.asarray(z["e_bot"], dtype=np.complex128),
            "peak_top_wl_nm": float(meta["peak_top_wl_nm"]),
            "peak_bot_wl_nm": float(meta["peak_bot_wl_nm"]),
            "shift_top_nm": float(meta["shift_top_nm"]),
            "shift_bot_nm": float(meta["shift_bot_nm"]),
        }


def _compute_trim_update(
    dL_cur: float,
    s_up: np.ndarray,
    s_lo: np.ndarray,
    s1_top: np.ndarray,
    s1_bot: np.ndarray,
    s2_bar: np.ndarray,
    s2_cross: np.ndarray,
    wls_nm: np.ndarray,
    target_top_wl_nm: float,
    target_bot_wl_nm: float,
    adjust_fsr: bool,
    neff_est: float = 1.674,
) -> tuple[float, float, float, float]:
    """Compute next delay length with FSR-scaling phase compensation."""
    idx_t = int(np.argmin(np.abs(wls_nm - target_top_wl_nm)))
    idx_b = int(np.argmin(np.abs(wls_nm - target_bot_wl_nm)))
    phi_rel = np.unwrap(np.angle(s_up / (s_lo + 1e-30)))
    phi_tot = np.angle((s1_top * s_up * s2_bar) / (s1_bot * s_lo * s2_cross + 1e-30))
    i1 = int(np.argmin(np.abs(wls_nm - 1530.0)))
    i2 = int(np.argmin(np.abs(wls_nm - 1590.0)))
    target_fsr = 2.0 * abs(target_bot_wl_nm - target_top_wl_nm)
    meas_fsr = 2.0 * math.pi / (abs(float(phi_rel[i1] - phi_rel[i2])) / 60.0 + 1e-12)
    scale_fsr = float(np.clip(meas_fsr / target_fsr, 0.90, 1.10)) if adjust_fsr else 1.0
    dL_fsr = dL_cur * scale_fsr
    delta_fsr = dL_fsr - dL_cur
    wl_t_um = target_top_wl_nm * 1e-3
    wl_b_um = target_bot_wl_nm * 1e-3
    phi_t_pred = float(phi_tot[idx_t]) + 2.0 * math.pi * neff_est * delta_fsr / wl_t_um
    phi_b_pred = float(phi_tot[idx_b]) + 2.0 * math.pi * neff_est * delta_fsr / wl_b_um
    err_t = float(np.angle(np.exp(-1j * phi_t_pred)))
    err_b = float(np.angle(np.exp(1j * (math.pi - phi_b_pred))))
    dphi_err = float(np.angle(np.exp(1j * err_t) + np.exp(1j * err_b)))
    wl_mid_um = 0.5 * (wl_t_um + wl_b_um)
    dL_trim = dphi_err * wl_mid_um / (2.0 * math.pi * neff_est)
    return dL_fsr + dL_trim, dphi_err, dL_trim, meas_fsr


def _calibrate_stage(
    name: str,
    target_dL_init: float,
    target_top_wl_nm: float,
    target_bot_wl_nm: float,
    R_bend: float,
    s1_top: np.ndarray,
    s1_bot: np.ndarray,
    s2_bar: np.ndarray,
    s2_cross: np.ndarray,
    wls_nm: np.ndarray,
    cfg,
    res_cal: int,
    cache_dir: Path,
    fast_pass1: bool = True,
    theta_pref: float = 45.0,
) -> dict:
    """Up to 3-pass exact 3D FDTD phase & FSR calibration for one AMZI stage.

    With fast_pass1=True, Pass 1 uses exact symmetric half-arm + 2-band (shared
    via geometry-keyed cache between stage2a and stage2b), while Pass 2 & Pass 3
    always run full-arm exact 4-band Zelmon dispersion for zero loss of final accuracy.
    If an existing checkpoint is misaligned (|shift| > 1.5 nm), Pass 3 warm-starts
    directly from that full-arm checkpoint with a pure-phase trim.
    """
    cached = _load_stage_checkpoint(name, cache_dir, R_bend, res_cal, len(wls_nm))
    if cached is not None and abs(cached["shift_top_nm"]) <= 1.5 and abs(cached["shift_bot_nm"]) <= 1.5:
        print(
            f"[cal:{name}] checkpoint hit -> stage_{name}.npz "
            f"(peak_top={cached['peak_top_wl_nm']:.1f}nm, peak_bot={cached['peak_bot_wl_nm']:.1f}nm)",
            flush=True,
        )
        return cached

    if cached is not None:
        start_it = 2
        best = cached
        best_was_fast = False
        dL_cur, dphi_err, dL_trim, meas_fsr = _compute_trim_update(
            float(cached["arm"]["dL_geom_um"]),
            cached["s_up"],
            cached["s_lo"],
            s1_top,
            s1_bot,
            s2_bar,
            s2_cross,
            wls_nm,
            target_top_wl_nm,
            target_bot_wl_nm,
            adjust_fsr=False,
        )
        print(
            f"[cal:{name}:resume-p3] cached shift=({cached['shift_top_nm']:+.1f}, {cached['shift_bot_nm']:+.1f})nm "
            f"dphi_err={dphi_err:+.3f}rad dL_trim={dL_trim:+.4f}um meas_FSR={meas_fsr:.1f}nm -> p3 dL={dL_cur:.4f}um",
            flush=True,
        )
    else:
        dL_cur = target_dL_init
        start_it = 0
        best = None
        best_was_fast = True

    arm_json_exclude = ("upper_half_pts", "lower_half_pts")
    for it in range(start_it, 3):
        use_fast = bool(fast_pass1 and it == 0)
        arm = solve_delay_arm_params(dL_cur, R_bend=R_bend, theta_pref_deg=theta_pref, H_bow=1.50)
        print(
            f"[cal:{name}:pass{it+1}] mode={'half+2band' if use_fast else 'full+4band'} "
            f"dL={arm['dL_geom_um']:.3f}um Lx={arm['Lx_um']:.2f}um H={arm['H_upper_um']:.2f}um "
            f"th={arm['theta_deg']:.2f}deg Ld={arm['L_diag_um']:.2f}um",
            flush=True,
        )
        if use_fast:
            # Geometry-keyed cache enables exact zero-cost Pass 1 sharing between stage2a & stage2b.
            up_cache = cache_dir / f"arm_p1_dL{dL_cur:.4f}_R{R_bend:.2f}_res{res_cal}_up.npz"
            lo_cache = cache_dir / f"arm_p1_dL{dL_cur:.4f}_R{R_bend:.2f}_res{res_cal}_lo.npz"
            _, s_up = _measure_single_arm_3d(
                arm["upper_half_pts"],
                0.5 * arm["Lx_um"],
                PORT_DY,
                -0.5,
                PORT_DY + arm["H_upper_um"] + 2.5,
                res_cal,
                cfg,
                f"{name}_up_{it+1}",
                y_out=PORT_DY + arm["H_upper_um"],
                band_specs=PASS1_BAND_SPECS,
                half_arm=True,
                cache_path=up_cache,
            )
            _, s_lo = _measure_single_arm_3d(
                arm["lower_half_pts"],
                0.5 * arm["Lx_um"],
                -PORT_DY,
                -PORT_DY - 3.5,
                0.5,
                res_cal,
                cfg,
                f"{name}_lo_{it+1}",
                y_out=-PORT_DY - arm["H_bow_um"],
                band_specs=PASS1_BAND_SPECS,
                half_arm=True,
                cache_path=lo_cache,
            )
        else:
            up_cache = cache_dir / f"arm_{name}_p{it+1}_dL{dL_cur:.4f}_R{R_bend:.2f}_res{res_cal}_up.npz"
            lo_cache = cache_dir / f"arm_{name}_p{it+1}_dL{dL_cur:.4f}_R{R_bend:.2f}_res{res_cal}_lo.npz"
            _, s_up = _measure_single_arm_3d(
                arm["upper_pts"],
                arm["Lx_um"],
                PORT_DY,
                -0.5,
                PORT_DY + arm["H_upper_um"] + 2.5,
                res_cal,
                cfg,
                f"{name}_up_{it+1}",
                band_specs=VERIFY_BAND_SPECS,
                half_arm=False,
                cache_path=up_cache,
            )
            _, s_lo = _measure_single_arm_3d(
                arm["lower_pts"],
                arm["Lx_um"],
                -PORT_DY,
                -PORT_DY - 3.5,
                0.5,
                res_cal,
                cfg,
                f"{name}_lo_{it+1}",
                band_specs=VERIFY_BAND_SPECS,
                half_arm=False,
                cache_path=lo_cache,
            )
        et, eb = _amzi_transfer(s1_top, s1_bot, s2_bar, s2_cross, s_up, s_lo)
        tt, tb = np.abs(et) ** 2, np.abs(eb) ** 2

        idx_t = int(np.argmin(np.abs(wls_nm - target_top_wl_nm)))
        idx_b = int(np.argmin(np.abs(wls_nm - target_bot_wl_nm)))
        win_t = np.where(np.abs(wls_nm - target_top_wl_nm) <= 18.0)[0]
        peak_t_wl = float(wls_nm[win_t[np.argmax(tt[win_t])]])
        win_b = np.where(np.abs(wls_nm - target_bot_wl_nm) <= 18.0)[0]
        peak_b_wl = float(wls_nm[win_b[np.argmax(tb[win_b])]])
        shift_t = peak_t_wl - target_top_wl_nm
        shift_b = peak_b_wl - target_bot_wl_nm
        print(
            f"  [cal:{name}:pass{it+1}] top@{target_top_wl_nm:.0f}={tt[idx_t]*100:.1f}% "
            f"(peak={peak_t_wl:.1f}nm, {shift_t:+.1f}nm) | bot@{target_bot_wl_nm:.0f}={tb[idx_b]*100:.1f}% "
            f"(peak={peak_b_wl:.1f}nm, {shift_b:+.1f}nm)",
            flush=True,
        )

        arm_serial = {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in arm.items()
            if k not in arm_json_exclude
        }
        cand = {
            "name": name,
            "arm": arm_serial,
            "upper_pts": arm["upper_pts"],
            "lower_pts": arm["lower_pts"],
            "s_up": s_up,
            "s_lo": s_lo,
            "e_top": et,
            "e_bot": eb,
            "peak_top_wl_nm": peak_t_wl,
            "peak_bot_wl_nm": peak_b_wl,
            "shift_top_nm": shift_t,
            "shift_bot_nm": shift_b,
        }
        cand_err = max(abs(shift_t), abs(shift_b))
        if best is None:
            best = cand
            best_was_fast = use_fast
        elif (not use_fast) and (best_was_fast or cand_err <= max(abs(best["shift_top_nm"]), abs(best["shift_bot_nm"]))):
            best = cand
            best_was_fast = False

        # Only allow early exit after an exact full-arm 4-band pass (never skip Pass 2 when fast_pass1=True).
        if (not use_fast) and abs(shift_t) <= 1.5 and abs(shift_b) <= 1.5:
            break
        if it == 2:
            break
        target_fsr = 2.0 * abs(target_bot_wl_nm - target_top_wl_nm)
        dL_cur, dphi_err, dL_trim, meas_fsr = _compute_trim_update(
            dL_cur,
            s_up,
            s_lo,
            s1_top,
            s1_bot,
            s2_bar,
            s2_cross,
            wls_nm,
            target_top_wl_nm,
            target_bot_wl_nm,
            adjust_fsr=(it == 0),
        )
        print(
            f"  [cal:{name}:trim] dphi_err={dphi_err:+.3f}rad dL_trim={dL_trim:+.4f}um "
            f"meas_FSR={meas_fsr:.1f}nm (tgt {target_fsr:.0f}) -> next dL={dL_cur:.4f}um",
            flush=True,
        )

    assert best is not None
    _atomic_npz(
        cache_dir / f"stage_{name}.npz",
        upper_pts=best["upper_pts"],
        lower_pts=best["lower_pts"],
        s_up=best["s_up"],
        s_lo=best["s_lo"],
        e_top=best["e_top"],
        e_bot=best["e_bot"],
    )
    _atomic_json(
        cache_dir / f"stage_{name}.json",
        {
            "name": name,
            "r_bend_um": float(R_bend),
            "res_cal": int(res_cal),
            "arm": best["arm"],
            "peak_top_wl_nm": best["peak_top_wl_nm"],
            "peak_bot_wl_nm": best["peak_bot_wl_nm"],
            "shift_top_nm": best["shift_top_nm"],
            "shift_bot_nm": best["shift_bot_nm"],
        },
    )
    return best


def _build_amzi_block_grid(stage_dict: dict, c1_bin: np.ndarray, c2_bin: np.ndarray, cfg, res: int):
    """Build monolithic 3D slanted MaterialGrid + 2D top binary mask for one AMZI block."""
    from scripts.wdm.optimize_hybrid_coupler_3d_gpu import (
        _slanted_3d_weights_coupler,
        make_coupler_cfg,
    )
    arm_dict = stage_dict["arm"]
    cfg_1x2 = make_coupler_cfg("1x2", resolution=20)
    cfg_2x2 = make_coupler_cfg("2x2", resolution=20)
    w1_hi = np.asarray(_slanted_3d_weights_coupler(c1_bin, cfg_1x2, "1x2"), dtype=np.float64)
    w2_hi = np.asarray(_slanted_3d_weights_coupler(c2_bin, cfg_2x2, "2x2"), dtype=np.float64)
    # Remove flare margin before pasting (curves carry continuous flare directly)
    m1 = (w1_hi.shape[0] - cfg_1x2.grid_nx) // 2
    m2 = (w2_hi.shape[0] - cfg_2x2.grid_nx) // 2
    w1_core = w1_hi[m1:m1 + cfg_1x2.grid_nx, m1:m1 + cfg_1x2.grid_ny, :]
    w2_core = w2_hi[m2:m2 + cfg_2x2.grid_nx, m2:m2 + cfg_2x2.grid_ny, :]
    if res == 10:
        w1_use = _downsample_2x_xy(w1_core)
        w2_use = _downsample_2x_xy(w2_core)
    else:
        w1_use, w2_use = w1_core, w2_core

    Lx_arm = float(arm_dict["Lx_um"])
    H_up = float(arm_dict["H_upper_um"])
    H_bow = float(arm_dict["H_bow_um"])
    # Total block x: [0 .. C1_LEN] coupler1, [C1_LEN .. C1_LEN+Lx_arm] delay, [C1_LEN+Lx_arm .. C1_LEN+Lx_arm+C2_LEN] coupler2
    gap_stub = 1.5
    total_x = C1_LEN + Lx_arm + C2_LEN + 2.0 * gap_stub
    y_lo = -PORT_DY - H_bow - 3.0
    y_hi = PORT_DY + H_up + 3.0
    total_y = y_hi - y_lo
    dx_g = 1.0 / res
    wx = round(total_x * res) / res
    wy = round(total_y * res) / res
    nx, ny, nz = int(round(wx * res)), int(round(wy * res)), 8
    yc_box = 0.5 * (y_lo + y_hi)
    xs = np.linspace(-0.5 * wx + 0.5 * dx_g, 0.5 * wx - 0.5 * dx_g, nx)
    ys = np.linspace(yc_box - 0.5 * wy + 0.5 * dx_g, yc_box + 0.5 * wy - 0.5 * dx_g, ny)

    x_c1 = -0.5 * wx + gap_stub + 0.5 * C1_LEN
    x_arm0 = x_c1 + 0.5 * C1_LEN
    x_c2 = x_arm0 + Lx_arm + 0.5 * C2_LEN

    up = np.asarray(stage_dict["upper_pts"], dtype=np.float64).copy(); up[:, 0] += x_arm0
    lo = np.asarray(stage_dict["lower_pts"], dtype=np.float64).copy(); lo[:, 0] += x_arm0
    # Straight input/output lead-ins at left of 1x2 and right of 2x2
    lead_in = np.column_stack([np.linspace(-0.5 * wx - 1.0, x_c1 - 0.5 * C1_LEN + 0.1, 20), np.zeros(20)])
    lead_out_t = np.column_stack([np.linspace(x_c2 + 0.5 * C2_LEN - 0.1, 0.5 * wx + 1.0, 20), np.full(20, PORT_DY)])
    lead_out_b = np.column_stack([np.linspace(x_c2 + 0.5 * C2_LEN - 0.1, 0.5 * wx + 1.0, 20), np.full(20, -PORT_DY)])
    w3d, top_bin = _rasterize_curves_3d([lead_in, up, lo, lead_out_t, lead_out_b], xs, ys, cfg, wg_w=WG_W, nz=nz)
    _paste_block(w3d, xs, ys, w1_use, x_c1, 0.0, C1_LEN, 5.0)
    _paste_block(w3d, xs, ys, w2_use, x_c2, 0.0, C2_LEN, 6.0)
    _paste_block(top_bin, xs, ys, c1_bin, x_c1, 0.0, C1_LEN, 5.0)
    _paste_block(top_bin, xs, ys, c2_bin, x_c2, 0.0, C2_LEN, 6.0)
    return {
        "w3d": w3d, "top_bin": top_bin, "xs": xs, "ys": ys,
        "wx": wx, "wy": wy, "yc_box": yc_box,
        "x_c1": x_c1, "x_c2": x_c2, "Lx_arm": Lx_arm,
    }


def _load_mono_checkpoint(name: str, cache_dir: Path, res: int | None = None, eval_wls_nm: list[float] | None = None, wx: float | None = None, wy: float | None = None) -> dict | None:
    jp = cache_dir / f"mono_{name}.json"
    npzp = cache_dir / f"mono_{name}.npz"
    if not (jp.is_file() and npzp.is_file()):
        return None
    meta = json.loads(jp.read_text(encoding="utf-8"))
    if res is not None and int(meta.get("res", -1)) != int(res):
        return None
    if eval_wls_nm is not None and [float(w) for w in meta.get("eval_wls_nm", [])] != [float(w) for w in eval_wls_nm]:
        return None
    if wx is not None and abs(float(meta.get("wx", -1.0)) - float(wx)) > 1e-6:
        return None
    if wy is not None and abs(float(meta.get("wy", -1.0)) - float(wy)) > 1e-6:
        return None
    with np.load(npzp) as z:
        ey2_maps = {k: np.asarray(z[f"ey2_{k}"]) for k in meta["results"].keys()}
        top_bin = np.asarray(z["top_bin"], dtype=np.float64) if "top_bin" in z.files else None
    out = {
        "name": name,
        "cell_um": meta["cell_um"],
        "voxels": int(meta["voxels"]),
        "dt_s": float(meta["dt_s"]),
        "results": meta["results"],
        "ey2_maps": ey2_maps,
        "wx": float(meta["wx"]),
        "wy": float(meta["wy"]),
        "yc_box": float(meta["yc_box"]),
    }
    if top_bin is not None:
        out["top_bin"] = top_bin
    return out


def _verify_monolithic_block_3d(
    blk: dict,
    eval_wls_nm: list[float],
    name: str,
    cfg,
    res: int,
    cache_dir: Path | None = None,
) -> dict:
    wx, wy, yc_box = blk["wx"], blk["wy"], blk["yc_box"]
    if cache_dir is not None:
        cached = _load_mono_checkpoint(name, cache_dir, res=res, eval_wls_nm=eval_wls_nm, wx=wx, wy=wy)
        if cached is not None:
            print(f"  [mono:{name}] checkpoint hit -> mono_{name}.npz", flush=True)
            return cached

    mp = _import_meep()
    from guided_diffusion.pbs_builder import create_pbs_mediums, select_pol_band

    os.environ["RESOLUTION"] = str(res)
    nx, ny, nz = blk["w3d"].shape
    sx = round((wx + 4.0) * res) / res
    sy = round((wy + 3.0) * res) / res
    sz = 4.0
    pml = [mp.PML(1.5, direction=mp.X), mp.PML(1.5, direction=mp.Y), mp.PML(1.0, direction=mp.Z)]
    src_x = -0.5 * wx - 0.5
    mon_in_x = -0.5 * wx + 0.4
    mon_out_x = 0.5 * wx - 0.4
    # Map physical y -> Meep cell-centered y_sim = y - yc_box
    y_in_sim = 0.0 - yc_box
    y_top_sim = PORT_DY - yc_box
    y_bot_sim = -PORT_DY - yc_box
    h_etch = cfg.etch_depth_um
    z_slab_top = -0.5 * cfg.film_thickness_um + cfg.slab_thickness_um
    z_slab_c = -0.5 * cfg.film_thickness_um + 0.5 * cfg.slab_thickness_um
    tan_a = math.tan(math.radians(cfg.sidewall_angle_deg))
    w_bot = WG_W + 2.0 * h_etch * tan_a
    weights_flat = blk["w3d"].ravel()

    results = {}
    ey2_maps = {}
    t_start = time.perf_counter()
    for wl_nm in eval_wls_nm:
        wl_key = f"{wl_nm:.0f}"
        wl_cache = cache_dir / f"mono_{name}_wl{wl_key}_res{res}.npz" if cache_dir is not None else None
        if wl_cache is not None and wl_cache.is_file():
            with np.load(wl_cache) as zw:
                if abs(float(zw["wx"]) - float(wx)) <= 1e-6 and abs(float(zw["wy"]) - float(wy)) <= 1e-6:
                    t_top = float(zw["t_top"])
                    t_bot = float(zw["t_bot"])
                    t_sum = float(zw["t_sum"])
                    il_db = float(zw["il_db"])
                    ey2_maps[wl_key] = np.asarray(zw["ey2"])
                    results[wl_key] = {"t_top": t_top, "t_bot": t_bot, "t_sum": t_sum, "il_db": il_db}
                    print(
                        f"  [mono:{name}] wl={wl_key}nm cache hit -> "
                        f"T_top={t_top*100:.2f}% T_bot={t_bot*100:.2f}% T_sum={t_sum*100:.2f}% IL={il_db:.2f}dB",
                        flush=True,
                    )
                    continue

        t_wl0 = time.perf_counter()
        fcen = 1.0 / (wl_nm * 1e-3)
        fwidth = 0.25 * fcen
        t_src_est = 10.0 / fwidth
        t_min_total = t_src_est + (wx + 24.0) * 2.05
        t_max_total = t_src_est + (wx + 32.0) * 2.15 + 110.0
        core, clad, _ = create_pbs_mediums(mp, cfg, fcen)
        mg = mp.MaterialGrid(mp.Vector3(nx, ny, nz), clad, core, weights=weights_flat, grid_type="U_MEAN")
        geom = [
            mp.Block(size=mp.Vector3(sx, wy + 1.0, cfg.slab_thickness_um), center=mp.Vector3(0.0, 0.0, z_slab_c), material=core),
            mp.Block(size=mp.Vector3(wx, wy, h_etch), center=mp.Vector3(0.0, 0.0, z_slab_top + 0.5 * h_etch), material=mg),
        ]
        # External straight stubs into PML
        stub_l = 0.5 * sx - 0.5 * wx + 0.5
        for side, ylist in ((-1.0, [y_in_sim]), (1.0, [y_top_sim, y_bot_sim])):
            stub_cx = side * (0.5 * wx + 0.5 * stub_l - 0.25)
            for yc in ylist:
                verts = [
                    mp.Vector3(stub_cx - 0.5 * stub_l, yc - 0.5 * w_bot, z_slab_top),
                    mp.Vector3(stub_cx + 0.5 * stub_l, yc - 0.5 * w_bot, z_slab_top),
                    mp.Vector3(stub_cx + 0.5 * stub_l, yc + 0.5 * w_bot, z_slab_top),
                    mp.Vector3(stub_cx - 0.5 * stub_l, yc + 0.5 * w_bot, z_slab_top),
                ]
                geom.append(mp.Prism(verts, height=h_etch, axis=mp.Vector3(0, 0, 1), sidewall_angle=math.radians(cfg.sidewall_angle_deg), material=core))
        src_vol = mp.Volume(center=mp.Vector3(src_x, y_in_sim, 0.0), size=mp.Vector3(0.0, 2.2, 2.0))
        sim = mp.Simulation(
            cell_size=mp.Vector3(sx, sy, sz),
            boundary_layers=pml,
            geometry=geom,
            default_material=clad,
            sources=[],
            resolution=res,
            eps_averaging=False,
        )
        src_band = select_pol_band(mp, sim, cfg, fcen, src_vol, "TE", mp.NO_PARITY)
        sim.change_sources([
            mp.EigenModeSource(
                mp.GaussianSource(fcen, fwidth=fwidth),
                center=mp.Vector3(src_x, y_in_sim, 0.0),
                size=mp.Vector3(0.0, 2.2, 2.0),
                eig_band=src_band,
                eig_parity=mp.NO_PARITY,
                direction=mp.NO_DIRECTION,
                eig_kpoint=mp.Vector3(1.0, 0.0, 0.0),
            )
        ])
        m_in = sim.add_mode_monitor([fcen], mp.ModeRegion(center=mp.Vector3(mon_in_x, y_in_sim, 0.0), size=mp.Vector3(0.0, 2.2, 2.0)))
        m_top = sim.add_mode_monitor([fcen], mp.ModeRegion(center=mp.Vector3(mon_out_x, y_top_sim, 0.0), size=mp.Vector3(0.0, 2.0, 2.0)))
        m_bot = sim.add_mode_monitor([fcen], mp.ModeRegion(center=mp.Vector3(mon_out_x, y_bot_sim, 0.0), size=mp.Vector3(0.0, 2.0, 2.0)))
        dft_z0 = sim.add_dft_fields([mp.Ey], [fcen], center=mp.Vector3(0.0, 0.0, 0.0), size=mp.Vector3(wx, wy, 0.0))
        sim.run(
            until_after_sources=mp.stop_when_dft_decayed(
                tol=1e-6,
                minimum_run_time=t_min_total,
                maximum_run_time=t_max_total,
            )
        )
        t_end = float(sim.meep_time())
        a_in = sim.get_eigenmode_coefficients(m_in, [src_band], eig_parity=mp.NO_PARITY).alpha[0, 0, 0]
        a_top = sim.get_eigenmode_coefficients(m_top, [src_band], eig_parity=mp.NO_PARITY).alpha[0, 0, 0]
        a_bot = sim.get_eigenmode_coefficients(m_bot, [src_band], eig_parity=mp.NO_PARITY).alpha[0, 0, 0]
        ey = np.asarray(sim.get_dft_array(dft_z0, mp.Ey, 0))
        ey2 = np.abs(ey) ** 2
        ey2_maps[wl_key] = ey2
        t_top = float(abs(a_top / (a_in + 1e-30)) ** 2)
        t_bot = float(abs(a_bot / (a_in + 1e-30)) ** 2)
        t_sum = t_top + t_bot
        il_db = float(-10.0 * math.log10(max(t_sum, 1e-12)))
        dt_wl = time.perf_counter() - t_wl0
        results[wl_key] = {"t_top": t_top, "t_bot": t_bot, "t_sum": t_sum, "il_db": il_db}
        if wl_cache is not None:
            _atomic_npz(
                wl_cache,
                wx=np.array(float(wx)),
                wy=np.array(float(wy)),
                t_top=np.array(t_top),
                t_bot=np.array(t_bot),
                t_sum=np.array(t_sum),
                il_db=np.array(il_db),
                dt_s=np.array(dt_wl),
                t_end=np.array(t_end),
                ey2=ey2,
            )
        print(
            f"  [mono:{name}] wl={wl_key}nm: T_top={t_top*100:.2f}% T_bot={t_bot*100:.2f}% "
            f"T_sum={t_sum*100:.2f}% IL={il_db:.2f}dB t_end={t_end:.0f} dt={dt_wl:.1f}s",
            flush=True,
        )
        sim.reset_meep()
        gc.collect()

    out = {
        "name": name,
        "cell_um": [sx, sy, sz],
        "voxels": int(sx * sy * sz * res ** 3),
        "dt_s": time.perf_counter() - t_start,
        "results": results,
        "ey2_maps": ey2_maps,
        "wx": float(wx),
        "wy": float(wy),
        "yc_box": float(yc_box),
        "top_bin": blk["top_bin"],
    }
    if cache_dir is not None:
        npz_kwargs = {f"ey2_{k}": v for k, v in ey2_maps.items()}
        npz_kwargs["top_bin"] = blk["top_bin"]
        _atomic_npz(cache_dir / f"mono_{name}.npz", **npz_kwargs)
        _atomic_json(
            cache_dir / f"mono_{name}.json",
            {
                "name": name,
                "res": int(res),
                "eval_wls_nm": [float(w) for w in eval_wls_nm],
                "cell_um": out["cell_um"],
                "voxels": out["voxels"],
                "dt_s": out["dt_s"],
                "results": results,
                "wx": float(wx),
                "wy": float(wy),
                "yc_box": float(yc_box),
            },
        )
    return out


def _run_worker_group(
    group: str,
    args,
    cfg,
    c1_bin: np.ndarray,
    c2_bin: np.ndarray,
    wls_nm: np.ndarray,
    s1_top: np.ndarray,
    s1_bot: np.ndarray,
    s2_bar: np.ndarray,
    s2_cross: np.ndarray,
    cache_dir: Path,
) -> None:
    fast_pass1 = not args.no_fast_pass1
    if group == "stage1":
        s1 = _calibrate_stage(
            "stage1", 29.62, 1530.0, 1550.0, args.r_bend,
            s1_top, s1_bot, s2_bar, s2_cross, wls_nm, cfg, args.res_cal,
            cache_dir=cache_dir, fast_pass1=fast_pass1,
        )
        blk1 = _build_amzi_block_grid(s1, c1_bin, c2_bin, cfg, args.res_mono)
        _verify_monolithic_block_3d(blk1, [1530.0, 1550.0, 1570.0, 1590.0], "stage1", cfg, args.res_mono, cache_dir=cache_dir)
    elif group == "stage2":
        s2a = _calibrate_stage(
            "stage2a", 14.81, 1530.0, 1570.0, args.r_bend,
            s1_top, s1_bot, s2_bar, s2_cross, wls_nm, cfg, args.res_cal,
            cache_dir=cache_dir, fast_pass1=fast_pass1,
        )
        s2b = _calibrate_stage(
            "stage2b", 14.81, 1550.0, 1590.0, args.r_bend,
            s1_top, s1_bot, s2_bar, s2_cross, wls_nm, cfg, args.res_cal,
            cache_dir=cache_dir, fast_pass1=fast_pass1,
        )
        blk2a = _build_amzi_block_grid(s2a, c1_bin, c2_bin, cfg, args.res_mono)
        blk2b = _build_amzi_block_grid(s2b, c1_bin, c2_bin, cfg, args.res_mono)
        _verify_monolithic_block_3d(blk2a, [1530.0, 1570.0], "stage2a", cfg, args.res_mono, cache_dir=cache_dir)
        _verify_monolithic_block_3d(blk2b, [1550.0, 1590.0], "stage2b", cfg, args.res_mono, cache_dir=cache_dir)
    else:
        raise ValueError(f"Unknown worker group: {group}")


def _launch_worker_subprocess(group: str, gpu_id: int, args) -> tuple[subprocess.Popen, threading.Thread]:
    cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--coupler-1x2-dir", str(args.coupler_1x2_dir),
        "--coupler-2x2-dir", str(args.coupler_2x2_dir),
        "--out-dir", str(args.out_dir),
        "--physical-gpu", str(gpu_id),
        "--r-bend", str(args.r_bend),
        "--res-cal", str(args.res_cal),
        "--res-mono", str(args.res_mono),
        "--gpus", str(gpu_id),
        "--min-secondary-vram-mib", str(args.min_secondary_vram_mib),
        "--worker-group", group,
    ]
    if args.no_fast_pass1:
        cmd.append("--no-fast-pass1")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["MEEP_BACKEND"] = "cuda"
    env["MEEP_ALLOW_CPU_FALLBACK"] = "0"
    env.setdefault("MEEP_PRECISION", "single")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("PYTHONPATH", str(REPO_ROOT))

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    prefix = f"[gpu{gpu_id}:{group}]"

    def _pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            _safe_print(f"{prefix} {line.rstrip()}")

    t = threading.Thread(target=_pump, daemon=True)
    t.start()
    return proc, t


def _run_worker_sync(group: str, gpu_id: int, args) -> int:
    proc, reader = _launch_worker_subprocess(group, gpu_id, args)
    rc = proc.wait()
    reader.join()
    return rc


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coupler-1x2-dir", type=Path, required=True)
    p.add_argument("--coupler-2x2-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--physical-gpu", type=int, default=3)
    p.add_argument("--r-bend", type=float, default=35.0)
    p.add_argument("--res-cal", type=int, default=12)
    p.add_argument("--res-mono", type=int, default=10)
    p.add_argument("--gpus", type=str, default="auto")
    p.add_argument("--min-secondary-vram-mib", type=int, default=10000)
    p.add_argument("--no-fast-pass1", action="store_true")
    p.add_argument("--worker-group", choices=["stage1", "stage2"], default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    cfg = get_pbs_platform_config(BASE_PLATFORM)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Preview geometry solver & GPU selection without importing Meep/MPI/CUDA
    if args.dry_run:
        a1 = solve_delay_arm_params(29.62, R_bend=args.r_bend)
        a2 = solve_delay_arm_params(14.81, R_bend=args.r_bend)
        worker_gpus = _select_worker_gpus(args.physical_gpu, args.gpus, args.min_secondary_vram_mib)
        print(json.dumps({
            "mode": "dry-run",
            "r_bend": args.r_bend,
            "fast_pass1": not args.no_fast_pass1,
            "worker_gpus": worker_gpus,
            "stage1": {k: a1[k] for k in ("Lx_um", "H_upper_um", "theta_deg", "L_diag_um", "dL_geom_um")},
            "stage2": {k: a2[k] for k in ("Lx_um", "H_upper_um", "theta_deg", "L_diag_um", "dL_geom_um")},
        }, indent=2), flush=True)
        return

    c1_bin = _load_bin(args.coupler_1x2_dir / "best_binary_verified.npz")
    c2_bin = _load_bin(args.coupler_2x2_dir / "best_binary_verified.npz")
    with np.load(args.coupler_1x2_dir / "verify_res20/coupler_sparams_res20.npz") as z1:
        wls_nm = np.asarray(z1["wls_nm"], dtype=np.float64)
        s1_top = np.asarray(z1["s_bar"])
        s1_bot = np.asarray(z1["s_cross"])
    with np.load(args.coupler_2x2_dir / "verify_res20/coupler_sparams_res20.npz") as z2:
        s2_bar = np.asarray(z2["s_bar"])
        s2_cross = np.asarray(z2["s_cross"])

    # Worker subprocess mode: imports Meep lazily inside this isolated process only.
    if args.worker_group is not None:
        os.environ["MEEP_BACKEND"] = "cuda"
        os.environ.setdefault("MEEP_ALLOW_CPU_FALLBACK", "0")
        _run_worker_group(
            args.worker_group, args, cfg, c1_bin, c2_bin,
            wls_nm, s1_top, s1_bot, s2_bar, s2_cross, cache_dir,
        )
        return

    # Coordinator mode: never imports Meep or creates a CUDA context.
    gpus = _select_worker_gpus(args.physical_gpu, args.gpus, args.min_secondary_vram_mib)
    if len(gpus) >= 2:
        gpu_a, gpu_b = gpus[0], gpus[1]
        _safe_print(
            f"[plan] dual-gpu: stage1->GPU {gpu_a}, stage2->GPU {gpu_b} "
            f"(fast_pass1={not args.no_fast_pass1}, res_cal={args.res_cal}, res_mono={args.res_mono})"
        )
        p1, t1 = _launch_worker_subprocess("stage1", gpu_a, args)
        p2, t2 = _launch_worker_subprocess("stage2", gpu_b, args)
        rc1 = p1.wait()
        rc2 = p2.wait()
        t1.join()
        t2.join()
        if rc2 != 0:
            _safe_print(f"[warn] stage2 failed on GPU {gpu_b} (rc={rc2}); retrying on primary GPU {gpu_a} with checkpoint resume")
            rc2 = _run_worker_sync("stage2", gpu_a, args)
        if rc1 != 0 or rc2 != 0:
            raise RuntimeError(f"Stage 3 worker failed (stage1 rc={rc1}, stage2 rc={rc2})")
    else:
        gpu_a = gpus[0]
        _safe_print(
            f"[plan] single-gpu: GPU {gpu_a} "
            f"(fast_pass1={not args.no_fast_pass1}, res_cal={args.res_cal}, res_mono={args.res_mono})"
        )
        rc1 = _run_worker_sync("stage1", gpu_a, args)
        if rc1 != 0:
            raise RuntimeError(f"Stage 3 worker stage1 failed (rc={rc1})")
        rc2 = _run_worker_sync("stage2", gpu_a, args)
        if rc2 != 0:
            raise RuntimeError(f"Stage 3 worker stage2 failed (rc={rc2})")

    s1 = _load_stage_checkpoint("stage1", cache_dir, args.r_bend, args.res_cal, len(wls_nm))
    s2a = _load_stage_checkpoint("stage2a", cache_dir, args.r_bend, args.res_cal, len(wls_nm))
    s2b = _load_stage_checkpoint("stage2b", cache_dir, args.r_bend, args.res_cal, len(wls_nm))
    mono1 = _load_mono_checkpoint("stage1", cache_dir, res=args.res_mono, eval_wls_nm=[1530.0, 1550.0, 1570.0, 1590.0])
    mono2a = _load_mono_checkpoint("stage2a", cache_dir, res=args.res_mono, eval_wls_nm=[1530.0, 1570.0])
    mono2b = _load_mono_checkpoint("stage2b", cache_dir, res=args.res_mono, eval_wls_nm=[1550.0, 1590.0])
    if any(x is None for x in (s1, s2a, s2b, mono1, mono2a, mono2b)):
        raise RuntimeError("Missing expected Stage 3 checkpoint artifacts after workers exited")
    assert s1 is not None and s2a is not None and s2b is not None
    assert mono1 is not None and mono2a is not None and mono2b is not None

    # Tier A: Full 4-channel S-matrix cascade (res=20 couplers + res=12 calibrated delay arms)
    e_p1 = s1["e_top"] * s2a["e_top"]
    e_p3 = s1["e_top"] * s2a["e_bot"]
    e_p2 = s1["e_bot"] * s2b["e_top"]
    e_p4 = s1["e_bot"] * s2b["e_bot"]
    T_casc = np.stack([np.abs(e_p1) ** 2, np.abs(e_p2) ** 2, np.abs(e_p3) ** 2, np.abs(e_p4) ** 2], axis=0)

    casc_summary = []
    print("=== Tier A: Exact S-Matrix Cascade (res=20 couplers + res=12 3D delay arms) ===", flush=True)
    for k, wl_t in enumerate(CHANNEL_WLS_NM):
        ic = int(np.argmin(np.abs(wls_nm - wl_t)))
        t_des = float(T_casc[k, ic])
        others = [float(T_casc[j, ic]) for j in range(4) if j != k]
        xt = max(others)
        er = 10.0 * math.log10(max(t_des, 1e-12) / max(xt, 1e-12))
        il = -10.0 * math.log10(max(t_des, 1e-12))
        win = np.where(np.abs(wls_nm - wl_t) <= 15.0)[0]
        pk_i = win[np.argmax(T_casc[k, win])]
        entry = {
            "channel": k + 1, "target_wl_nm": wl_t, "t_center": t_des, "il_db": il,
            "worst_xt": xt, "er_db": er, "peak_wl_nm": float(wls_nm[pk_i]),
            "peak_shift_nm": float(wls_nm[pk_i] - wl_t), "t_peak": float(T_casc[k, pk_i]),
            "il_peak_db": float(-10.0 * math.log10(max(float(T_casc[k, pk_i]), 1e-12))),
        }
        casc_summary.append(entry)
        print(f"  P{k+1} ({wl_t:.0f}nm): T={t_des*100:.2f}% IL={il:.2f}dB XT={xt*100:.2f}% ER={er:.2f}dB | peak={entry['peak_wl_nm']:.1f}nm ({entry['peak_shift_nm']:+.1f}nm)", flush=True)
    _atomic_json(args.out_dir / "verify_cascade_3d.json", {
        "r_bend_um": args.r_bend,
        "res_cal": args.res_cal,
        "mean_il_db": float(np.mean([e["il_db"] for e in casc_summary])),
        "mean_t": float(np.mean([e["t_center"] for e in casc_summary])),
        "min_er_db": float(np.min([e["er_db"] for e in casc_summary])),
        "channels": casc_summary,
        "stages": {"stage1": s1["arm"], "stage2a": s2a["arm"], "stage2b": s2b["arm"]},
        "wls_nm": wls_nm.tolist(),
        "T_cascade": T_casc.tolist(),
    })

    # Tier B metadata saved by workers; assemble full-chip 2D layout from checkpointed block masks
    print("=== Tier B: Monolithic 3D FDTD Block Results (res=10) ===", flush=True)
    blk1 = {"wx": mono1["wx"], "wy": mono1["wy"], "yc_box": mono1["yc_box"], "top_bin": mono1["top_bin"]}
    blk2a = {"wx": mono2a["wx"], "wy": mono2a["wy"], "yc_box": mono2a["yc_box"], "top_bin": mono2a["top_bin"]}
    blk2b = {"wx": mono2b["wx"], "wy": mono2b["wy"], "yc_box": mono2b["yc_box"], "top_bin": mono2b["top_bin"]}

    # Full-chip 2D layout assembly (butterfly-symmetric, exact C1 S-bend connections)
    gap_stage = 28.5
    y2a_in = 6.0
    y2b_in = -6.0
    y2a_c = y2a_in + blk2a["yc_box"]
    y2b_c = y2b_in - blk2b["yc_box"]
    max_w2 = max(blk2a["wx"], blk2b["wx"])
    chip_lx = blk1["wx"] + gap_stage + max_w2 + 8.0
    chip_y_lo = min(blk1["yc_box"] - 0.5 * blk1["wy"], y2b_c - 0.5 * blk2b["wy"]) - 2.0
    chip_y_hi = max(blk1["yc_box"] + 0.5 * blk1["wy"], y2a_c + 0.5 * blk2a["wy"]) + 2.0
    chip_ly = chip_y_hi - chip_y_lo
    chip_voxels_res10 = int((chip_lx + 4.0) * (chip_ly + 3.0) * 4.0 * (args.res_mono ** 3))

    # Build 100 nm/px binary layout mask
    nx_c, ny_c = int(round(chip_lx * 10.0)), int(round(chip_ly * 10.0))
    xs_c = np.linspace(-0.5 * chip_lx, 0.5 * chip_lx, nx_c)
    ys_c = np.linspace(chip_y_lo, chip_y_hi, ny_c)
    x1_left = -0.5 * chip_lx + 4.0
    x1_c = x1_left + 0.5 * blk1["wx"]
    x1_right = x1_left + blk1["wx"]
    x_s2_left = x1_right + gap_stage
    x2a_c = x_s2_left + 0.5 * blk2a["wx"]
    x2b_c = x_s2_left + 0.5 * blk2b["wx"]

    c_in = np.column_stack([np.linspace(-0.5 * chip_lx - 1.0, x1_left + 0.2, 24), np.zeros(24)])
    c_conn_top = _circular_sbend_curve(x1_right - 0.1, PORT_DY, x_s2_left + 0.1, y2a_in, args.r_bend)
    c_conn_bot = _circular_sbend_curve(x1_right - 0.1, -PORT_DY, x_s2_left + 0.1, y2b_in, args.r_bend)
    c_out_p1 = np.column_stack([np.linspace(x_s2_left + blk2a["wx"] - 0.2, 0.5 * chip_lx + 1.0, 24), np.full(24, y2a_in + PORT_DY)])
    c_out_p3 = np.column_stack([np.linspace(x_s2_left + blk2a["wx"] - 0.2, 0.5 * chip_lx + 1.0, 24), np.full(24, y2a_in - PORT_DY)])
    c_out_p4 = np.column_stack([np.linspace(x_s2_left + blk2b["wx"] - 0.2, 0.5 * chip_lx + 1.0, 24), np.full(24, y2b_in + PORT_DY)])
    c_out_p2 = np.column_stack([np.linspace(x_s2_left + blk2b["wx"] - 0.2, 0.5 * chip_lx + 1.0, 24), np.full(24, y2b_in - PORT_DY)])
    _, chip_bin = _rasterize_curves_3d(
        [c_in, c_conn_top, c_conn_bot, c_out_p1, c_out_p3, c_out_p4, c_out_p2],
        xs_c, ys_c, cfg, wg_w=WG_W, nz=2,
    )
    _paste_block(chip_bin, xs_c, ys_c, blk1["top_bin"], x1_c, blk1["yc_box"], blk1["wx"], blk1["wy"])
    _paste_block(chip_bin, xs_c, ys_c, blk2a["top_bin"], x2a_c, y2a_c, blk2a["wx"], blk2a["wy"])
    _paste_block(chip_bin, xs_c, ys_c, blk2b["top_bin"][:, ::-1], x2b_c, y2b_c, blk2b["wx"], blk2b["wy"])
    np.savez_compressed(args.out_dir / "hybrid_amzi_wdm4_binary.npz", arr_0=((chip_bin > 0.5).astype(np.uint8) * 255)[None, :, :, None])

    mono_prod = {
        "P1_1530": {"t_est": mono1["results"]["1530"]["t_top"] * mono2a["results"]["1530"]["t_top"]},
        "P2_1550": {"t_est": mono1["results"]["1550"]["t_bot"] * mono2b["results"]["1550"]["t_top"]},
        "P3_1570": {"t_est": mono1["results"]["1570"]["t_top"] * mono2a["results"]["1570"]["t_bot"]},
        "P4_1590": {"t_est": mono1["results"]["1590"]["t_bot"] * mono2b["results"]["1590"]["t_bot"]},
    }
    for k, d in mono_prod.items():
        d["il_db"] = float(-10.0 * math.log10(max(d["t_est"], 1e-12)))

    _mono_drop = {"ey2_maps", "top_bin", "wx", "wy", "yc_box"}
    _atomic_json(args.out_dir / "verification_hybrid_amzi_3d.json", {
        "chip_size_um": [float(chip_lx), float(chip_ly)],
        "chip_voxels_res10": chip_voxels_res10,
        "monolithic_full_chip_executed": False,
        "monolithic_blocks_res": args.res_mono,
        "stage1": {k: v for k, v in mono1.items() if k not in _mono_drop},
        "stage2a": {k: v for k, v in mono2a.items() if k not in _mono_drop},
        "stage2b": {k: v for k, v in mono2b.items() if k not in _mono_drop},
        "monolithic_block_cascade_centers": mono_prod,
        "tier_a_mean_il_db": float(np.mean([e["il_db"] for e in casc_summary])),
        "tier_b_mean_il_db": float(np.mean([v["il_db"] for v in mono_prod.values()])),
    })

    # Plot 1: combined 1x2 & 2x2 coupler summary (loaded from verify_res20)
    j1 = json.loads((args.coupler_1x2_dir / "verify_res20/coupler_verify_res20.json").read_text())
    j2 = json.loads((args.coupler_2x2_dir / "verify_res20/coupler_verify_res20.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0), gridspec_kw={"width_ratios": [1.0, 1.35]})
    for r, (j, bm, title) in enumerate([(j1, c1_bin, "1x2 50:50 Splitter (12x5 um2)"), (j2, c2_bin, "2x2 3-dB Coupler (22x6 um2)")]):
        sx_r, sy_r = j["design_size_um"]
        axes[r, 0].imshow(bm.T, origin="lower", cmap="gray_r", extent=[-0.5*sx_r, 0.5*sx_r, -0.5*sy_r, 0.5*sy_r], vmin=0, vmax=1, aspect="equal")
        ga = j["geometry_audit"]
        axes[r, 0].set_title(f"{title}\n>=220nm: {ga['solid_ge_220nm_frac']*100:.1f}%, >=300nm gap: {ga['void_ge_300nm_frac']*100:.1f}%", fontsize=10, fontweight="bold")
        axes[r, 0].set_xlabel("x (um)"); axes[r, 0].set_ylabel("y (um)")
        w = np.asarray(j["wls_nm"]); tt = np.asarray(j["t_top"]) * 100; tb = np.asarray(j["t_bot"]) * 100
        axes[r, 1].plot(w, tt, color="#2563eb", lw=2.0, label="Top / Bar")
        axes[r, 1].plot(w, tb, color="#dc2626", lw=2.0, ls="--", label="Bottom / Cross")
        axes[r, 1].plot(w, tt + tb, color="#059669", lw=2.2, label="Total T")
        axes[r, 1].axvspan(1530, 1590, color="#e2e8f0", alpha=0.45, zorder=0)
        axes[r, 1].set_ylim(0, 105); axes[r, 1].grid(True, alpha=0.3)
        ib = j["inband_1530_1590"]
        axes[r, 1].set_title(f"res=20 Exact 4-Band: IL={ib['il_mean_db']:.2f} dB (max {ib['il_max_db']:.2f}), |imb|<={ib['max_abs_imbalance_db']:.2f} dB", fontsize=10, fontweight="bold")
        axes[r, 1].set_xlabel("Wavelength (nm)"); axes[r, 1].set_ylabel("Transmission (%)")
        axes[r, 1].legend(loc="center right", fontsize=8.5)
    fig.suptitle("3D Inverse-Designed Broadband Couplers (300/150 nm X-cut TFLN, 70° Sidewall)", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(fig_dir / "coupler_1x2_and_2x2_res20.png", dpi=200)
    plt.close(fig)

    # Plot 2: full 2-stage binary layout
    fig, ax = plt.subplots(figsize=(12.6, 5.0))
    ax.imshow(chip_bin.T, origin="lower", cmap="gray_r", extent=[-0.5*chip_lx, 0.5*chip_lx, chip_y_lo, chip_y_hi], vmin=0, vmax=1, aspect="equal")
    ax.set_title(f"Hybrid 1->2->4 Cascaded AMZI 4-ch X-cut TFLN WDM ({chip_lx:.0f} x {chip_ly:.0f} um2, 300/150 nm, R={args.r_bend:.0f} um)", fontsize=11, fontweight="bold")
    ax.set_xlabel("x (um)"); ax.set_ylabel("y (um)")
    fig.tight_layout()
    fig.savefig(fig_dir / "hybrid_amzi_layout.png", dpi=200)
    plt.close(fig)

    # Plot 3: 4-channel passbands (Tier A continuous + Tier B monolithic block centers)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 6.6), sharex=True)
    mono_pts = [mono_prod["P1_1530"]["t_est"], mono_prod["P2_1550"]["t_est"], mono_prod["P3_1570"]["t_est"], mono_prod["P4_1590"]["t_est"]]
    for k, wl_t in enumerate(CHANNEL_WLS_NM):
        ax1.plot(wls_nm, T_casc[k] * 100.0, color=CHANNEL_COLORS[k], lw=2.0, label=f"P{k+1} ({wl_t:.0f} nm) Tier-A")
        ax1.plot([wl_t], [mono_pts[k] * 100.0], marker="D", ms=7, color=CHANNEL_COLORS[k], markeredgecolor="black", zorder=5)
        ax2.plot(wls_nm, 10.0 * np.log10(np.maximum(T_casc[k], 1e-6)), color=CHANNEL_COLORS[k], lw=2.0)
        ax2.plot([wl_t], [10.0 * math.log10(max(mono_pts[k], 1e-6))], marker="D", ms=7, color=CHANNEL_COLORS[k], markeredgecolor="black", zorder=5)
        ax1.axvline(wl_t, color=CHANNEL_COLORS[k], ls="--", lw=0.8, alpha=0.5)
        ax2.axvline(wl_t, color=CHANNEL_COLORS[k], ls="--", lw=0.8, alpha=0.5)
    ax1.set_ylabel("Transmission (%)"); ax1.set_ylim(0, 100); ax1.grid(True, alpha=0.3)
    ax1.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=8.5, frameon=True)
    ax2.set_ylabel("Transmission (dB)"); ax2.set_xlabel("Wavelength (nm)"); ax2.set_ylim(-35, 1); ax2.grid(True, alpha=0.3)
    fig.suptitle(f"Hybrid AMZI 4-ch WDM (Diamonds = Monolithic 3D Block Product res={args.res_mono})", fontsize=11.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(fig_dir / "hybrid_amzi_spectrum_4ch.png", dpi=200)
    plt.close(fig)

    # Plot 4: 2x2 monolithic z=0 |Ey|^2 fields (Stage 1 @ 1530/1550, Stage 2A @ 1530, Stage 2B @ 1590)
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.2))
    panels = [
        (blk1, mono1["ey2_maps"]["1530"], "Stage 1 @ 1530 nm -> Upper"),
        (blk1, mono1["ey2_maps"]["1550"], "Stage 1 @ 1550 nm -> Lower"),
        (blk2a, mono2a["ey2_maps"]["1530"], "Stage 2A @ 1530 nm -> P1"),
        (blk2b, mono2b["ey2_maps"]["1590"], "Stage 2B @ 1590 nm -> P4"),
    ]
    for ax, (blk, fp, ttl) in zip(axes.ravel(), panels):
        ext = [-0.5*blk["wx"], 0.5*blk["wx"], blk["yc_box"]-0.5*blk["wy"], blk["yc_box"]+0.5*blk["wy"]]
        vm = float(np.percentile(fp, 99.6)) + 1e-12
        ax.imshow(fp.T, origin="lower", extent=ext, cmap="inferno", vmin=0.0, vmax=vm, aspect="equal")
        ax.set_title(ttl, fontsize=10, fontweight="bold")
        ax.set_xlabel("x (um)"); ax.set_ylabel("y (um)")
    fig.suptitle(f"Monolithic 3D Block z=0 |Ey|^2 Fields (res={args.res_mono}, Exact Zelmon Dispersion)", fontsize=11.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(fig_dir / "hybrid_amzi_fields_3d_z0.png", dpi=200)
    plt.close(fig)
    print(f"[done] Hybrid AMZI verification saved -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
