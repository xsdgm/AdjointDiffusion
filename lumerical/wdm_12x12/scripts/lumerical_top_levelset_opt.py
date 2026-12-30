#!/usr/bin/env python3
"""Full-3D anisotropic Lumerical FDTD evaluation & DRC-gated level-set edge optimization.

Targets the 12x12 um X-cut TFLN 1310/1550 nm WDM (300 nm film, 150 nm etch, 150 nm slab,
70-deg sidewall from wafer plane = 20 deg from vertical, top-referenced level-set ``phi``).

Reuses a single headless ``lumapi.FDTD(hide=True)`` session, computes exact 3D anisotropic
adjoint gradients via single-port backward ModeMatch sources (verified by central finite
differences before any step is taken), and gates every trial step with ``GeometryGuard``
(asymmetric 220 nm solid / 300 nm gap + topology preservation + frozen ports).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy import constants

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from guided_diffusion.pbs_platform import get_pbs_platform_config
from scripts.wdm.refine_wdm_3d_adaptive import (
    GeometryGuard,
    boundary_direction,
    prepare_mapping,
    update_band,
)
from scripts.wdm.refine_wdm_3d_levelset import TopLevelSet, _load_levelset_input

DEFAULT_PLATFORM = "tfln_xcut_300_150_wdm_top12x12_128_1310_1550_70_3d"
DEFAULT_NPZ = REPO_ROOT / "results" / "wdm_12x12_top70_drc220_300" / "top70_drc220_300_init_phi.npz"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "wdm_12x12_top70_drc220_300" / "lumerical_opt"

DESIGN_HALF_X_M = 6.0e-6
DESIGN_HALF_Y_M = 6.0e-6
ETCH_DEPTH_M = 0.15e-6
SLAB_TOP_Z_M = 0.0
RIDGE_TOP_Z_M = 0.15e-6
RAMP_WIDTH_M = 50.0e-9
SIDEWALL_FROM_VERT_DEG = 20.0
N_CLAD = float(np.sqrt(2.085))
EPS_CLAD = 2.085
BULK_EPS = {
    1310: (4.904464833051687, 4.607265369150982),
    1550: (4.873, 4.585),
}
CHANNELS = (
    (1310, "bottom", "top"),
    (1550, "top", "bottom"),
)
SOFTMIN_TAU = 0.03

X_GRID = np.linspace(-16.0e-6, 16.0e-6, 641)  # 50 nm pitch
Y_GRID = np.linspace(-10.0e-6, 10.0e-6, 401)  # 50 nm pitch
Z_GRID = np.linspace(-0.15e-6, 0.15e-6, 13)   # 25 nm pitch: z<0 slab, z>=0 ridge


def resolve_lumerical_api(lumerical_root: str | None = None) -> Path:
    """Locate Ansys Lumerical Python API directory across Windows and Linux."""
    candidates: list[Path] = []
    if lumerical_root:
        candidates.append(Path(lumerical_root) / "api" / "python")
    env_api = os.environ.get("LUMERICAL_API")
    if env_api:
        candidates.append(Path(env_api))
    env_root = os.environ.get("LUMERICAL_ROOT")
    if env_root:
        candidates.append(Path(env_root) / "api" / "python")
    if platform.system() == "Windows":
        candidates.extend([
            Path("D:/Lumerical/v241/api/python"),
            Path("D:/Lumerical/v231/api/python"),
            Path("C:/Program Files/Lumerical/v241/api/python"),
            Path("C:/Program Files/Lumerical/v231/api/python"),
        ])
    else:
        candidates.extend([
            Path("/opt/lumerical/v241/api/python"),
            Path("/opt/lumerical/v231/api/python"),
        ])
    for cand in candidates:
        if (cand / "lumapi.py").is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate Lumerical lumapi.py. Tried: "
        + ", ".join(str(c) for c in candidates)
    )


def _node_coords_m(n: int, pitch_m: float) -> np.ndarray:
    return (-0.5 * n + np.arange(n) + 0.5) * pitch_m


def _build_1d_interp_matrix(src_coords: np.ndarray, q_coords: np.ndarray) -> np.ndarray:
    """Build linear interpolation weight matrix W of shape (len(q_coords), len(src_coords))."""
    n = src_coords.size
    m = q_coords.size
    spacing = float(src_coords[1] - src_coords[0])
    w = np.zeros((m, n), dtype=float)
    u = (q_coords - src_coords[0]) / spacing
    i0 = np.clip(np.floor(u).astype(int), 0, n - 2)
    frac = np.clip(u - i0, 0.0, 1.0)
    rows = np.arange(m)
    w[rows, i0] = 1.0 - frac
    w[rows, i0 + 1] = frac
    return w


def _bilinear_interp(
    field_2d: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    x_q: np.ndarray,
    y_q: np.ndarray,
) -> np.ndarray:
    """Bilinearly interpolate field_2d(xs, ys) onto rectilinear grid (x_q, y_q)."""
    wx = _build_1d_interp_matrix(xs, x_q)
    wy = _build_1d_interp_matrix(ys, y_q)
    return wx @ field_2d @ wy.T


def _bilinear_scatter_add(
    grad_q: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    x_q: np.ndarray,
    y_q: np.ndarray,
) -> np.ndarray:
    """Exact matrix transpose of ``_bilinear_interp``."""
    wx = _build_1d_interp_matrix(xs, x_q)
    wy = _build_1d_interp_matrix(ys, y_q)
    return wx.T @ grad_q @ wy


def _external_port_sdf(xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    """Analytic 1.0-um top-width external ridge SDF (input at y=0, outputs at y=+/-1 um)."""
    ext = np.full_like(xx, -1.0e-6, dtype=float)
    left = xx < -DESIGN_HALF_X_M
    right = xx > DESIGN_HALF_X_M
    ext[left] = 0.5e-6 - np.abs(yy[left])
    ext[right] = np.maximum(
        0.5e-6 - np.abs(yy[right] - 1.0e-6),
        0.5e-6 - np.abs(yy[right] + 1.0e-6),
    )
    return ext


def make_n_volume(
    phi: np.ndarray,
    pitch_um: float,
    wl_nm: int,
    x_grid: np.ndarray = X_GRID,
    y_grid: np.ndarray = Y_GRID,
    z_grid: np.ndarray = Z_GRID,
    sidewall_from_vert_deg: float = SIDEWALL_FROM_VERT_DEG,
    ramp_width_m: float = RAMP_WIDTH_M,
) -> np.ndarray:
    """Build 4D anisotropic refractive index volume (nx, ny, nz, 3) from top-plane ``phi``."""
    pitch_m = float(pitch_um) * 1.0e-6
    nx_phi, ny_phi = phi.shape
    xs = _node_coords_m(nx_phi, pitch_m)
    ys = _node_coords_m(ny_phi, pitch_m)

    xx, yy = np.meshgrid(x_grid, y_grid, indexing="ij")
    in_design = (np.abs(xx) <= DESIGN_HALF_X_M + 1.0e-15) & (
        np.abs(yy) <= DESIGN_HALF_Y_M + 1.0e-15
    )
    sdf_top = _external_port_sdf(xx, yy)
    ix_in = np.where(np.abs(x_grid) <= DESIGN_HALF_X_M + 1.0e-15)[0]
    iy_in = np.where(np.abs(y_grid) <= DESIGN_HALF_Y_M + 1.0e-15)[0]
    if ix_in.size and iy_in.size:
        sdf_core = _bilinear_interp(
            np.asarray(phi, dtype=float) * pitch_m, xs, ys, x_grid[ix_in], y_grid[iy_in]
        )
        sdf_top[np.ix_(ix_in, iy_in)] = np.where(
            in_design[np.ix_(ix_in, iy_in)], sdf_core, sdf_top[np.ix_(ix_in, iy_in)]
        )

    eo2, ee2 = BULK_EPS[int(wl_nm)]
    core_eps = np.array([eo2, ee2, eo2], dtype=float)
    tan_vert = math.tan(math.radians(float(sidewall_from_vert_deg)))
    eps = np.full((x_grid.size, y_grid.size, z_grid.size, 3), EPS_CLAD, dtype=float)
    for iz, zv in enumerate(z_grid):
        if zv < SLAB_TOP_Z_M - 1.0e-12:
            occ = np.ones_like(sdf_top)
        else:
            depth_from_top = RIDGE_TOP_Z_M - float(zv)
            q = 0.5 + (sdf_top + depth_from_top * tan_vert) / ramp_width_m
            occ = np.clip(q, 0.0, 1.0)
        eps[:, :, iz, :] = EPS_CLAD + occ[:, :, None] * (core_eps[None, None, :] - EPS_CLAD)
    return np.sqrt(eps)


def _cell_widths(coords: np.ndarray) -> np.ndarray:
    if coords.size == 1:
        return np.array([1.0], dtype=float)
    edges = np.empty(coords.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (coords[:-1] + coords[1:])
    edges[0] = coords[0] - 0.5 * (coords[1] - coords[0])
    edges[-1] = coords[-1] + 0.5 * (coords[-1] - coords[-2])
    return np.diff(edges)


def compute_softmin(margins: np.ndarray, tau: float = SOFTMIN_TAU) -> tuple[float, np.ndarray]:
    a = -np.asarray(margins, dtype=float) / float(tau)
    amax = float(np.max(a))
    exp_a = np.exp(a - amax)
    score = float(-tau * (amax + np.log(np.sum(exp_a))))
    weights = exp_a / np.sum(exp_a)
    return score, weights


def save_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


class LumericalTopLevelSetSolver:
    """Persistent single-session headless Lumerical v241 3D anisotropic FDTD solver."""

    def __init__(
        self,
        api_path: Path,
        sim_time_fs: float = 400.0,
        mesh_accuracy: int = 2,
        hide: bool = True,
        work_fsp: Path = DEFAULT_OUT_DIR / "active_sim.fsp",
    ):
        if str(api_path) not in sys.path:
            sys.path.insert(0, str(api_path))
        import lumapi

        self.lumapi = lumapi
        self.sim_time_s = float(sim_time_fs) * 1.0e-15
        self.mesh_accuracy = int(mesh_accuracy)
        self.fsp_path = Path(work_fsp).resolve()
        self.fsp_path.parent.mkdir(parents=True, exist_ok=True)
        self.fdtd = lumapi.FDTD(hide=hide)
        self.fdtd.cd(str(self.fsp_path.parent))
        self.built_wl_nm: int | None = None
        self._monitor_mode_wl: int | None = None
        self._source_mode_wl: dict[str, int] = {}
        self.last_n_shape: tuple[int, ...] | None = None
        self._build_scene(1310)

    def close(self) -> None:
        try:
            self.fdtd.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _build_scene(self, wl_nm: int) -> None:
        fdtd = self.fdtd
        lam = float(wl_nm) * 1.0e-9
        fdtd.switchtolayout()
        fdtd.deleteall()

        fdtd.addfdtd()
        fdtd.set("dimension", "3D")
        fdtd.set("x", 0.0)
        fdtd.set("x span", 32.0e-6)
        fdtd.set("y", 0.0)
        fdtd.set("y span", 20.0e-6)
        fdtd.set("z", 0.0)
        fdtd.set("z span", 4.0e-6)
        fdtd.set("background material", "<Object defined dielectric>")
        fdtd.set("index", N_CLAD)
        fdtd.set("mesh accuracy", self.mesh_accuracy)
        fdtd.set("simulation time", self.sim_time_s)
        fdtd.set("use auto shutoff", 1)
        fdtd.set("auto shutoff min", 1.0e-6)
        for bc in ("x min bc", "x max bc", "y min bc", "y max bc", "z min bc", "z max bc"):
            fdtd.set(bc, "PML")

        fdtd.setglobalsource("wavelength start", lam / 1.1)
        fdtd.setglobalsource("wavelength stop", lam / 0.9)
        fdtd.setglobalmonitor("use source limits", 1)
        fdtd.setglobalmonitor("use linear wavelength spacing", 0)
        fdtd.setglobalmonitor("frequency points", 1)

        fdtd.addimport()
        fdtd.set("name", "anisotropic_LN_3D")

        fdtd.addmesh()
        fdtd.set("name", "fine_mesh")
        fdtd.set("x", 0.0)
        fdtd.set("x span", 30.0e-6)
        fdtd.set("y", 0.0)
        fdtd.set("y span", 13.0e-6)
        fdtd.set("z", 0.0)
        fdtd.set("z span", 0.50e-6)
        fdtd.set("override x mesh", 1)
        fdtd.set("dx", 50.0e-9)
        fdtd.set("override y mesh", 1)
        fdtd.set("dy", 50.0e-9)
        fdtd.set("override z mesh", 1)
        fdtd.set("dz", 25.0e-9)

        # Forward input mode source.
        fdtd.addmode()
        fdtd.set("name", "TE0_input")
        fdtd.set("injection axis", "x-axis")
        fdtd.set("direction", "Forward")
        fdtd.set("x", -8.0e-6)
        fdtd.set("y", 0.0)
        fdtd.set("y span", 2.4e-6)
        fdtd.set("z", 0.0)
        fdtd.set("z span", 1.8e-6)
        fdtd.set("mode selection", "fundamental TE mode")
        fdtd.set("override global source settings", 0)

        # Output DFT monitors, mode expansions, and backward adjoint sources.
        for port_name, y_pos in (("top", 1.0e-6), ("bottom", -1.0e-6)):
            fdtd.addpower()
            fdtd.set("name", f"{port_name}_power")
            fdtd.set("monitor type", "2D X-normal")
            fdtd.set("x", 7.0e-6)
            fdtd.set("y", y_pos)
            fdtd.set("y span", 1.4e-6)
            fdtd.set("z", 0.0)
            fdtd.set("z span", 1.5e-6)
            fdtd.set("override global monitor settings", 0)

            fdtd.addmodeexpansion()
            fdtd.set("name", f"{port_name}_mode")
            fdtd.set("monitor type", "2D X-normal")
            fdtd.set("x", 7.0e-6)
            fdtd.set("y", y_pos)
            fdtd.set("y span", 1.4e-6)
            fdtd.set("z", 0.0)
            fdtd.set("z span", 1.5e-6)
            fdtd.set("mode selection", "fundamental TE mode")
            fdtd.set("override global monitor settings", 0)
            fdtd.set("auto update before analysis", 1)
            fdtd.setexpansion(f"{port_name}_TE0", f"{port_name}_power")

            fdtd.addmode()
            fdtd.set("name", f"{port_name}_adj_src")
            fdtd.set("injection axis", "x-axis")
            fdtd.set("direction", "Backward")
            fdtd.set("x", 7.0e-6)
            fdtd.set("y", y_pos)
            fdtd.set("y span", 1.4e-6)
            fdtd.set("z", 0.0)
            fdtd.set("z span", 1.5e-6)
            fdtd.set("mode selection", "fundamental TE mode")
            fdtd.set("override global source settings", 0)
            fdtd.set("enabled", 0)

        # 3D E-field monitor restricted to the etched ridge layer (0 <= z <= 150 nm).
        fdtd.addpower()
        fdtd.set("name", "opt_fields")
        fdtd.set("monitor type", "3D")
        fdtd.set("x", 0.0)
        fdtd.set("x span", 12.2e-6)
        fdtd.set("y", 0.0)
        fdtd.set("y span", 12.2e-6)
        fdtd.set("z", 0.075e-6)
        fdtd.set("z span", 0.16e-6)
        fdtd.set("override global monitor settings", 0)
        fdtd.set("output Hx", 0)
        fdtd.set("output Hy", 0)
        fdtd.set("output Hz", 0)
        fdtd.set("output Px", 0)
        fdtd.set("output Py", 0)
        fdtd.set("output Pz", 0)
        fdtd.set("enabled", 0)

        # Upload coordinate axes once and bind the session to a single reused .fsp file.
        fdtd.putv("edge_x", X_GRID[:, None])
        fdtd.putv("edge_y", Y_GRID[:, None])
        fdtd.putv("edge_z", Z_GRID[:, None])
        self.built_wl_nm = int(wl_nm)
        fdtd.save(str(self.fsp_path))

    def _set_wavelength_and_material(self, wl_nm: int, n_vol: np.ndarray) -> None:
        fdtd = self.fdtd
        fdtd.switchtolayout()
        lam = float(wl_nm) * 1.0e-9
        if self.built_wl_nm != int(wl_nm):
            fdtd.setglobalsource("wavelength start", lam / 1.1)
            fdtd.setglobalsource("wavelength stop", lam / 0.9)
            self.built_wl_nm = int(wl_nm)
            self._source_mode_wl.clear()
        fdtd.putv("edge_n", n_vol)
        fdtd.eval("select('anisotropic_LN_3D'); import_ok = importnk2(edge_n, edge_x, edge_y, edge_z);")
        if float(fdtd.getv("import_ok")) != 1.0:
            raise RuntimeError(f"importnk2 failed for wavelength {wl_nm} nm")
        if self._monitor_mode_wl != int(wl_nm):
            for mon in ("top_mode", "bottom_mode"):
                fdtd.select(mon)
                fdtd.updatemodes()
            self._monitor_mode_wl = int(wl_nm)
        self.last_n_shape = n_vol.shape

    def _set_active_source(self, active_name: str, record_opt_fields: bool) -> None:
        fdtd = self.fdtd
        fdtd.switchtolayout()
        for src in ("TE0_input", "top_adj_src", "bottom_adj_src"):
            fdtd.setnamed(src, "enabled", 1 if src == active_name else 0)
        if self.built_wl_nm is not None and self._source_mode_wl.get(active_name) != int(self.built_wl_nm):
            fdtd.select(active_name)
            fdtd.updatesourcemode()
            self._source_mode_wl[active_name] = int(self.built_wl_nm)
        fdtd.setnamed("opt_fields", "enabled", 1 if record_opt_fields else 0)

    def _read_mode_port(self, port_name: str, wl_nm: int) -> dict:
        fdtd = self.fdtd
        mon = f"{port_name}_mode"
        exp_name = f"expansion for {port_name}_TE0"
        res = fdtd.getresult(mon, exp_name)
        lam = float(np.asarray(res["lambda"]).reshape(-1)[0])
        freq = constants.speed_of_light / lam
        spow = float(np.asarray(fdtd.sourcepower(freq)).reshape(-1)[0])
        a = complex(np.asarray(res["a"]).reshape(-1)[0])
        n_val = float(np.real(np.asarray(res["N"]).reshape(-1)[0]))
        trans_coeff = a * math.sqrt(max(n_val, 0.0))
        t_fwd = float(np.real(trans_coeff * np.conj(trans_coeff) / max(spow, 1.0e-30)))
        t_total = float(np.real(np.asarray(res["T_total"]).reshape(-1)[0]))
        phase_pref = trans_coeff / (4.0 * max(spow, 1.0e-30))
        return {
            "wavelength_nm": float(wl_nm),
            "sampled_wavelength_nm": lam * 1.0e9,
            "T_fwd": t_fwd,
            "T_total": t_total,
            "phase_prefactor": phase_pref,
            "source_power": spow,
            "freq": freq,
        }

    def _read_opt_e_field(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        res = self.fdtd.getresult("opt_fields", "E")
        xm = np.asarray(res["x"], dtype=float).reshape(-1)
        ym = np.asarray(res["y"], dtype=float).reshape(-1)
        zm = np.asarray(res["z"], dtype=float).reshape(-1)
        e_arr = np.asarray(res["E"], dtype=np.complex128)
        # Squeeze singleton frequency axis -> (nx, ny, nz, 3).
        if e_arr.ndim == 5:
            e_arr = e_arr[:, :, :, 0, :]
        if e_arr.shape != (xm.size, ym.size, zm.size, 3):
            raise RuntimeError(f"Unexpected opt_fields E shape: {e_arr.shape}")
        return xm, ym, zm, e_arr

    def evaluate_channel(
        self,
        phi: np.ndarray,
        pitch_um: float,
        wl_nm: int,
        desired_port: str,
        cross_port: str,
        need_gradient: bool,
        free_mask: np.ndarray | None = None,
    ) -> tuple[dict, np.ndarray | None]:
        n_vol = make_n_volume(phi, pitch_um, wl_nm)
        self._set_wavelength_and_material(wl_nm, n_vol)
        self._set_active_source("TE0_input", record_opt_fields=need_gradient)

        t0 = time.perf_counter()
        self.fdtd.save(str(self.fsp_path))
        self.fdtd.run()
        t_fwd_s = time.perf_counter() - t0

        top_info = self._read_mode_port("top", wl_nm)
        bot_info = self._read_mode_port("bottom", wl_nm)
        desired_info = bot_info if desired_port == "bottom" else top_info
        cross_info = top_info if desired_port == "bottom" else bot_info
        er_db = 10.0 * math.log10(
            max(desired_info["T_fwd"], 1.0e-12) / max(cross_info["T_fwd"], 1.0e-12)
        )
        margin = float(desired_info["T_fwd"] - 0.5 * cross_info["T_fwd"])

        ch_result = {
            "wavelength_nm": int(wl_nm),
            "sampled_wavelength_nm": desired_info["sampled_wavelength_nm"],
            "desired_port": desired_port,
            "desired": desired_info["T_fwd"],
            "cross": cross_info["T_fwd"],
            "desired_total": desired_info["T_total"],
            "cross_total": cross_info["T_total"],
            "extinction_ratio_db": er_db,
            "margin": margin,
            "forward_time_s": float(t_fwd_s),
        }
        if not need_gradient:
            return ch_result, None

        xm, ym, zm, e_fwd = self._read_opt_e_field()
        pitch_m = float(pitch_um) * 1.0e-6
        xs = _node_coords_m(phi.shape[0], pitch_m)
        ys = _node_coords_m(phi.shape[1], pitch_m)
        ix_in = np.where(np.abs(xm) <= DESIGN_HALF_X_M + 1.0e-15)[0]
        iy_in = np.where(np.abs(ym) <= DESIGN_HALF_Y_M + 1.0e-15)[0]
        iz_in = np.where((zm >= SLAB_TOP_Z_M - 1.0e-12) & (zm <= RIDGE_TOP_Z_M + 1.0e-12))[0]

        sdf_sub = _bilinear_interp(
            np.asarray(phi, dtype=float) * pitch_m, xs, ys, xm[ix_in], ym[iy_in]
        )
        dx_w = _cell_widths(xm)[ix_in]
        dy_w = _cell_widths(ym)[iy_in]
        dz_w = _cell_widths(zm)[iz_in]
        vol_3d = dx_w[:, None, None] * dy_w[None, :, None] * dz_w[None, None, :]

        eo2, ee2 = BULK_EPS[int(wl_nm)]
        delta_eps = np.array([eo2 - EPS_CLAD, ee2 - EPS_CLAD, eo2 - EPS_CLAD], dtype=float)
        tan_vert = math.tan(math.radians(SIDEWALL_FROM_VERT_DEG))

        d_occ_d_phim = np.zeros((ix_in.size, iy_in.size, iz_in.size), dtype=float)
        for kz, zv in enumerate(zm[iz_in]):
            depth_from_top = RIDGE_TOP_Z_M - float(zv)
            q = 0.5 + (sdf_sub + depth_from_top * tan_vert) / RAMP_WIDTH_M
            ramp = ((q > 0.0) & (q < 1.0)).astype(float)
            ramp[(q == 0.0) | (q == 1.0)] = 0.5
            d_occ_d_phim[:, :, kz] = ramp / RAMP_WIDTH_M

        e_fwd_sub = e_fwd[np.ix_(ix_in, iy_in, iz_in, np.arange(3))]
        port_grads: dict[str, np.ndarray] = {}
        t_adj_total = 0.0
        for p_name, p_info in ((desired_port, desired_info), (cross_port, cross_info)):
            self._set_active_source(f"{p_name}_adj_src", record_opt_fields=True)
            ta0 = time.perf_counter()
            self.fdtd.save(str(self.fsp_path))
            self.fdtd.run()
            t_adj_total += time.perf_counter() - ta0

            adj_freq = p_info["freq"]
            adj_spow = float(np.asarray(self.fdtd.sourcepower(adj_freq)).reshape(-1)[0])
            omega = 2.0 * math.pi * adj_freq
            scale = np.conj(p_info["phase_prefactor"]) * omega * 1.0j / math.sqrt(max(adj_spow, 1.0e-30))
            _, _, _, e_adj = self._read_opt_e_field()
            e_adj_sub = e_adj[np.ix_(ix_in, iy_in, iz_in, np.arange(3))]
            # dT_p / deps_c * deps_c / d_occ * d_occ / d_phi_m * dV
            integrand = (
                2.0
                * constants.epsilon_0
                * np.real(np.sum(e_fwd_sub * (scale * e_adj_sub) * delta_eps[None, None, None, :], axis=3))
            )
            g_sub_2d = np.sum(integrand * d_occ_d_phim * vol_3d, axis=2)
            # Backprop through bilinear interpolation and scale from phi_m to phi (pixels).
            g_phi = _bilinear_scatter_add(g_sub_2d, xs, ys, xm[ix_in], ym[iy_in]) * pitch_m
            port_grads[p_name] = g_phi

        ch_grad = port_grads[desired_port] - 0.5 * port_grads[cross_port]
        if free_mask is not None:
            ch_grad = ch_grad * free_mask
        ch_result["adjoint_time_s"] = float(t_adj_total)
        return ch_result, ch_grad

    def evaluate_design(
        self,
        phi: np.ndarray,
        pitch_um: float,
        need_gradient: bool,
        free_mask: np.ndarray | None = None,
    ) -> tuple[dict, np.ndarray | None]:
        channels = []
        grads = []
        for wl_nm, desired_port, cross_port in CHANNELS:
            ch_res, ch_grad = self.evaluate_channel(
                phi, pitch_um, wl_nm, desired_port, cross_port, need_gradient, free_mask
            )
            channels.append(ch_res)
            if need_gradient:
                grads.append(ch_grad)
        margins = np.array([c["margin"] for c in channels], dtype=float)
        score, weights = compute_softmin(margins, SOFTMIN_TAU)
        grad = None
        if need_gradient:
            grad = sum(float(w) * g for w, g in zip(weights, grads))
            if not np.isfinite(grad).all():
                raise RuntimeError("Non-finite Lumerical adjoint gradient encountered")
        result = {
            "score": score,
            "softmin_weights": weights.tolist(),
            "channels": channels,
        }
        return result, grad


def _checkpoint(out_dir: Path, name: str, phi: np.ndarray, mapping: TopLevelSet, result: dict) -> None:
    np.savez_compressed(
        out_dir / f"{name}.npz",
        phi=phi,
        material_weights=mapping.weights(phi),
        initial_phi=mapping.phi0,
        free_mask=mapping.free,
        preview_top_mask=(phi[mapping.core] > 0.0),
        pitch_um=np.asarray(mapping.pitch, dtype=float),
        score=np.asarray(result["score"], dtype=float),
    )
    save_json(out_dir / f"{name}.json", result)


def _export_gds_if_requested(npz_path: Path, out_dir: Path, stem: str) -> None:
    gds_script = REPO_ROOT / "scripts" / "wdm" / "export_levelset_gds.py"
    out_gds = out_dir / f"{stem}.gds"
    out_png = out_dir / f"{stem}_gds_preview.png"
    subprocess.run(
        [
            sys.executable,
            str(gds_script),
            "--npz",
            str(npz_path),
            "--out",
            str(out_gds),
            "--preview",
            str(out_png),
            "--cell-name",
            "WDM_1310_1550_TOP70",
        ],
        check=True,
    )


def run_self_test(args: argparse.Namespace) -> None:
    cfg = get_pbs_platform_config(args.platform)
    structure, _, initial_phi = _load_levelset_input(args.npz, cfg, 0)
    mapping = TopLevelSet(structure, cfg, initial_phi=initial_phi)
    prepare_mapping(mapping)
    update_band(mapping, mapping.phi0)
    guard = GeometryGuard(
        mapping,
        min_line_nm=args.min_line_nm,
        min_gap_nm=args.min_gap_nm,
        strict_zero_drc=args.strict_zero_drc,
    )
    ok, info = guard.check(mapping.phi0, args.max_displacement_nm / 1000.0)
    assert ok, f"Baseline failed guard: {info}"

    # Verify 70-deg sidewall top-narrow / bottom-wide and slab below z=0.
    n_vol = make_n_volume(mapping.phi0, mapping.pitch, 1550)
    assert n_vol.shape == (X_GRID.size, Y_GRID.size, Z_GRID.size, 3)
    iz_slab = np.where(Z_GRID < 0.0)[0]
    iz_bot = int(np.where(np.isclose(Z_GRID, 0.0))[0][0])
    iz_top = int(np.where(np.isclose(Z_GRID, 0.15e-6))[0][0])
    core_x = np.abs(X_GRID) <= DESIGN_HALF_X_M
    core_y = np.abs(Y_GRID) <= DESIGN_HALF_Y_M
    slab_min = float(n_vol[np.ix_(core_x, core_y, iz_slab, [0])].min())
    assert slab_min > 2.1, f"Expected full LN slab below z=0, got min n={slab_min}"
    bot_area = float(np.sum(n_vol[np.ix_(core_x, core_y, [iz_bot], [0])] > 1.8))
    top_area = float(np.sum(n_vol[np.ix_(core_x, core_y, [iz_top], [0])] > 1.8))
    assert bot_area > top_area, f"Expected bottom ({bot_area}) wider than top ({top_area})"

    # Verify exact inner-product transpose identity for bilinear interpolation.
    rng = np.random.default_rng(42)
    pitch_m = mapping.pitch * 1.0e-6
    xs = _node_coords_m(mapping.phi0.shape[0], pitch_m)
    ys = _node_coords_m(mapping.phi0.shape[1], pitch_m)
    xq = np.linspace(-6.0e-6, 6.0e-6, 241)
    yq = np.linspace(-6.0e-6, 6.0e-6, 241)
    f_rand = rng.normal(size=mapping.phi0.shape)
    g_rand = rng.normal(size=(xq.size, yq.size))
    lhs = float(np.sum(_bilinear_interp(f_rand, xs, ys, xq, yq) * g_rand))
    rhs = float(np.sum(f_rand * _bilinear_scatter_add(g_rand, xs, ys, xq, yq)))
    np.testing.assert_allclose(lhs, rhs, rtol=1.0e-12, atol=1.0e-12)

    print(
        f"PASS self-test: n_vol={n_vol.shape}, bot_area={bot_area:.0f} > top_area={top_area:.0f}, "
        f"transpose_err={abs(lhs - rhs):.2e}, guard_budget={guard.budget}, "
        f"bottom_min_gap_nm={guard.bottom_min_gap_nm:.2f}"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("self-test", "eval", "optimize"), default="eval")
    p.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--platform", default=DEFAULT_PLATFORM)
    p.add_argument("--lumerical-root", type=str, default=None)
    p.add_argument("--sim-time-fs", type=float, default=400.0)
    p.add_argument("--mesh-accuracy", type=int, default=2)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--initial-step-nm", type=float, default=20.0)
    p.add_argument("--max-step-nm", type=float, default=35.0)
    p.add_argument("--max-displacement-nm", type=float, default=100.0)
    p.add_argument("--min-line-nm", type=float, default=220.0)
    p.add_argument("--min-gap-nm", type=float, default=300.0)
    p.add_argument("--strict-zero-drc", action="store_true")
    p.add_argument("--grad-check-h-px", type=float, default=0.05)
    p.add_argument("--grad-check-max-rel-err", type=float, default=0.35)
    p.add_argument("--skip-grad-check", action="store_true")
    p.add_argument("--export-gds", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self-test":
        run_self_test(args)
        return

    api_path = resolve_lumerical_api(args.lumerical_root)
    cfg = get_pbs_platform_config(args.platform)
    structure, digest, initial_phi = _load_levelset_input(args.npz, cfg, 0)
    mapping = TopLevelSet(structure, cfg, initial_phi=initial_phi)
    prepare_mapping(mapping)
    update_band(mapping, mapping.phi0)
    guard = GeometryGuard(
        mapping,
        min_line_nm=args.min_line_nm,
        min_gap_nm=args.min_gap_nm,
        strict_zero_drc=args.strict_zero_drc,
    )

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        out_dir / "config.json",
        {
            "mode": args.mode,
            "npz": str(args.npz.resolve()),
            "structure_sha256": digest,
            "platform": args.platform,
            "lumerical_api": str(api_path),
            "sim_time_fs": args.sim_time_fs,
            "mesh_accuracy": args.mesh_accuracy,
            "sidewall_from_horizontal_deg": 70.0,
            "min_line_nm": guard.min_line_nm,
            "min_gap_nm": guard.min_gap_nm,
            "bottom_min_gap_nm": guard.bottom_min_gap_nm,
            "strict_zero_drc": guard.strict_zero_drc,
            "initial_feature_defect_pixels_4x": guard.budget,
            "steps": args.steps,
            "initial_step_nm": args.initial_step_nm,
            "max_step_nm": args.max_step_nm,
            "max_displacement_nm": args.max_displacement_nm,
            "objective": "softmin(Tdesired - 0.5*Tcross), tau=0.03",
        },
    )

    try:
        with LumericalTopLevelSetSolver(
            api_path,
            sim_time_fs=args.sim_time_fs,
            mesh_accuracy=args.mesh_accuracy,
            hide=True,
            work_fsp=out_dir / "active_sim.fsp",
        ) as solver:
            if args.mode == "eval":
                save_json(out_dir / "status.json", {"status": "running", "phase": "eval"})
                result, _ = solver.evaluate_design(
                    mapping.phi0, mapping.pitch, need_gradient=False
                )
                save_json(out_dir / "baseline_eval.json", result)
                save_json(out_dir / "status.json", {"status": "completed", "phase": "eval"})
                print(json.dumps(result, indent=2), flush=True)
                return

            # Optimize mode: baseline adjoint -> finite-diff check -> DRC-gated backtracking loop.
            phi = mapping.phi0.copy()
            step_nm = args.initial_step_nm
            history: list[dict] = []
            accepted_steps = 0

            save_json(out_dir / "status.json", {"status": "running", "phase": "baseline_adjoint"})
            current, grad = solver.evaluate_design(
                phi, mapping.pitch, need_gradient=True, free_mask=mapping.free
            )
            _checkpoint(out_dir, "baseline", phi, mapping, current)
            _checkpoint(out_dir, "best", phi, mapping, current)
            print("[baseline]", json.dumps(current), flush=True)

            if not args.skip_grad_check:
                save_json(out_dir / "status.json", {"status": "running", "phase": "gradient_check"})
                check_dir = boundary_direction(mapping, phi, grad)
                if float(np.sum(check_dir * grad)) <= 0.0:
                    check_dir = grad * mapping.free
                    check_dir /= max(float(np.max(np.abs(check_dir))), 1.0e-15)
                h_px = float(args.grad_check_h_px)
                plus_res, _ = solver.evaluate_design(
                    phi + h_px * check_dir, mapping.pitch, need_gradient=False
                )
                minus_res, _ = solver.evaluate_design(
                    phi - h_px * check_dir, mapping.pitch, need_gradient=False
                )
                fd = (plus_res["score"] - minus_res["score"]) / (2.0 * h_px)
                ad = float(np.sum(grad * check_dir))
                rel_err = abs(ad - fd) / max(abs(ad), abs(fd), 1.0e-12)
                passed = bool(
                    math.isfinite(ad)
                    and math.isfinite(fd)
                    and (ad * fd > 0.0)
                    and (rel_err < args.grad_check_max_rel_err)
                )
                gc_report = {
                    "adjoint": ad,
                    "central_difference": fd,
                    "relative_error": rel_err,
                    "passed": passed,
                    "step_px": h_px,
                    "step_nm": h_px * mapping.pitch * 1000.0,
                    "plus_score": plus_res["score"],
                    "minus_score": minus_res["score"],
                }
                save_json(out_dir / "gradient_check.json", gc_report)
                print("[gradient_check]", json.dumps(gc_report), flush=True)
                if not passed:
                    save_json(
                        out_dir / "status.json",
                        {"status": "stopped_gradient_check_failed", "gradient_check": gc_report},
                    )
                    sys.exit(2)

            for it in range(1, args.steps + 1):
                if it > 1:
                    update_band(mapping, phi)
                    save_json(
                        out_dir / "status.json",
                        {"status": "running", "phase": f"adjoint_{it:02d}"},
                    )
                    current, grad = solver.evaluate_design(
                        phi, mapping.pitch, need_gradient=True, free_mask=mapping.free
                    )
                    print(f"[adjoint_{it:02d}]", json.dumps(current), flush=True)

                direction = boundary_direction(mapping, phi, grad)
                if float(np.sum(direction * grad)) <= 0.0:
                    direction = grad * mapping.free
                    direction /= max(float(np.max(np.abs(direction))), 1.0e-15)

                accepted = False
                for trial in range(6):
                    trial_nm = step_nm * (0.5 ** trial)
                    if trial_nm < 1.0:
                        break
                    limit_px = args.max_displacement_nm / (1000.0 * mapping.pitch)
                    delta = np.clip(
                        phi + (trial_nm / (1000.0 * mapping.pitch)) * direction - mapping.phi0,
                        -limit_px,
                        limit_px,
                    )
                    candidate = mapping.phi0 + delta
                    valid, geom_info = guard.check(candidate, args.max_displacement_nm / 1000.0)
                    row = {
                        "iteration": it,
                        "trial": trial,
                        "step_nm": trial_nm,
                        "geometry": geom_info,
                        "accepted": False,
                    }
                    if valid:
                        save_json(
                            out_dir / "status.json",
                            {"status": "running", "phase": f"iter_{it:02d}_trial_{trial}"},
                        )
                        cand_res, _ = solver.evaluate_design(
                            candidate, mapping.pitch, need_gradient=False
                        )
                        gain = cand_res["score"] - current["score"]
                        ports_ok = all(
                            n["desired"] >= o["desired"] - 0.005
                            for n, o in zip(cand_res["channels"], current["channels"])
                        )
                        row.update(
                            score=cand_res["score"],
                            gain=gain,
                            ports_ok=ports_ok,
                            channels=cand_res["channels"],
                        )
                        if gain > 1.0e-6 and ports_ok:
                            phi = candidate
                            current = cand_res
                            cand_res["geometry"] = geom_info
                            cand_res["step_nm"] = trial_nm
                            _checkpoint(out_dir, f"accepted_{it:02d}", phi, mapping, cand_res)
                            _checkpoint(out_dir, "best", phi, mapping, cand_res)
                            accepted_steps += 1
                            accepted = row["accepted"] = True
                            step_nm = min(args.max_step_nm, trial_nm * 1.25)
                    history.append(row)
                    save_json(out_dir / "history.json", history)
                    print(f"[trial] it={it} t={trial} step={trial_nm:.2f}nm valid={valid} acc={accepted}", flush=True)
                    if accepted:
                        break

                if not accepted:
                    save_json(
                        out_dir / "status.json",
                        {
                            "status": "stopped_no_safe_improvement",
                            "iteration": it,
                            "accepted_steps": accepted_steps,
                        },
                    )
                    break
            else:
                save_json(
                    out_dir / "status.json",
                    {"status": "completed", "accepted_steps": accepted_steps},
                )

            if args.export_gds and (out_dir / "best.npz").is_file():
                _export_gds_if_requested(
                    out_dir / "best.npz",
                    out_dir,
                    "top70_drc220_300_lumerical_opt",
                )
    except Exception:
        save_json(
            out_dir / "status.json",
            {"status": "failed", "traceback": traceback.format_exc()},
        )
        raise


if __name__ == "__main__":
    main()
