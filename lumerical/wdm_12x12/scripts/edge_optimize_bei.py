#!/usr/bin/env python3
"""Low-dimensional boundary optimization using Lumerical 2-D BEI FDTD.

The 8x8 parameters are bounded normal displacements of a signed-distance edge.
SPSA needs two objective probes per iteration regardless of parameter count.
"""

import argparse
import json
import os
import platform
import subprocess
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.io import savemat
from scipy.ndimage import distance_transform_edt

WDM_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = WDM_ROOT / "data"
DEFAULT_WORK_DIR = WDM_ROOT / "edge_optimization"

PITCH_UM = 12.0 / 128.0
MAX_EDGE_SHIFT_UM = 0.020  # +/-20 nm preserves >150 nm top width from 204.8 nm start.
BEI = {
    1310: (
        [1.8969484641781296, 1.8377958915024977, 1.8969484641781296],
        [1.6700086545489985, 1.6330993609084337, 1.6700086545489985],
    ),
    1550: (
        [1.835392290943107, 1.7821923189240338, 1.835392290943107],
        [1.6202551394789353, 1.5907412235598253, 1.6202551394789353],
    ),
}


def resolve_lumerical_binary(lumerical_root: str | None = None) -> str:
    env_bin = os.environ.get("LUMERICAL_BIN")
    if env_bin:
        return env_bin
    root = lumerical_root or os.environ.get("LUMERICAL_ROOT")
    if not root:
        root = "D:/Lumerical/v231" if platform.system() == "Windows" else "/opt/lumerical/v231"
    exe = "fdtd-solutions.exe" if platform.system() == "Windows" else "fdtd-solutions"
    return str(Path(root) / "bin" / exe)


def lsf_text(wl: int, base_dir: Path) -> str:
    base_str = base_dir.resolve().as_posix().rstrip("/") + "/"
    return f'''clear; deleteall;
base="{base_str}"; lambda={wl * 1e-9:.12g}; matlabload(base+"current_{wl}nm.mat");
addfdtd; set("dimension","2D"); set("x",0); set("x span",32e-6); set("y",0); set("y span",20e-6);
set("background material","<Object defined dielectric>"); set("index",1.6);
set("mesh accuracy",2); set("simulation time",400e-15); set("use auto shutoff",1); set("auto shutoff min",1e-6);
set("x min bc","PML"); set("x max bc","PML"); set("y min bc","PML"); set("y max bc","PML");
set("global monitor use source limits",1); set("global monitor frequency points",1);
addimport; set("name","BEI_edge"); import_ok=importnk2(n,x,y,z);
addmesh; set("x",0); set("x span",30e-6); set("y",0); set("y span",13e-6);
set("override x mesh",1); set("dx",50e-9); set("override y mesh",1); set("dy",50e-9);
addmode; set("name","TE0_input"); set("injection axis","x-axis"); set("direction","Forward");
set("x",-8e-6); set("y",0); set("y span",2.4e-6); set("mode selection","fundamental TE mode");
set("override global source settings",1); set("set wavelength",1);
set("wavelength start",lambda/1.1); set("wavelength stop",lambda/0.9);
addpower; set("name","top_power"); set("monitor type","2D X-normal"); set("x",7e-6); set("y",1e-6); set("y span",1.4e-6);
set("override global monitor settings",1); set("use source limits",1); set("frequency points",1);
addpower; set("name","bottom_power"); set("monitor type","2D X-normal"); set("x",7e-6); set("y",-1e-6); set("y span",1.4e-6);
set("override global monitor settings",1); set("use source limits",1); set("frequency points",1);
addmodeexpansion; set("name","top_mode"); set("monitor type","2D X-normal"); set("x",7e-6); set("y",1e-6); set("y span",1.4e-6);
set("mode selection","fundamental TE mode"); set("override global monitor settings",1); set("use source limits",1); set("frequency points",1);
setexpansion("top_TE0","top_power");
addmodeexpansion; set("name","bottom_mode"); set("monitor type","2D X-normal"); set("x",7e-6); set("y",-1e-6); set("y span",1.4e-6);
set("mode selection","fundamental TE mode"); set("override global monitor settings",1); set("use source limits",1); set("frequency points",1);
setexpansion("bottom_TE0","bottom_power"); save(base+"temp_eval_{wl}nm.fsp"); run;
Rt=getresult("top_mode","expansion for top_TE0"); Rb=getresult("bottom_mode","expansion for bottom_TE0");
Ttop=Rt.T_forward; Tbottom=Rb.T_forward; matlabsave(base+"current_result_{wl}nm.mat",Ttop,Tbottom);
'''


def load_scalar_mat(path: Path, key: str) -> float:
    with h5py.File(path, "r") as handle:
        return float(np.asarray(handle[key][()]).squeeze())


class EdgeModel:
    def __init__(self, mask: np.ndarray):
        self.mask = mask
        self.centers = -6.0 + (np.arange(128) + 0.5) * PITCH_UM
        self.sdf = (distance_transform_edt(mask) - distance_transform_edt(~mask)) * PITCH_UM
        self.ctrl = np.linspace(-6.0, 6.0, 8)
        self.x = np.linspace(-16.0, 16.0, 641)
        self.y = np.linspace(-10.0, 10.0, 401)
        self.xx, self.yy = np.meshgrid(self.x, self.y, indexing="ij")
        self.sdf_interp = RectBivariateSpline(self.centers, self.centers, self.sdf, kx=1, ky=1)

    def occupancy(self, params: np.ndarray) -> np.ndarray:
        displacement = RectBivariateSpline(
            self.ctrl, self.ctrl, params.reshape(8, 8), kx=3, ky=3
        )(self.x, self.y)
        sdf = self.sdf_interp(self.x, self.y) + MAX_EDGE_SHIFT_UM * displacement
        external = np.full_like(sdf, -1.0)
        left = self.xx < -6.0
        right = self.xx > 6.0
        external[left] = 0.5 - np.abs(self.yy[left])
        external[right] = np.maximum(
            0.5 - np.abs(self.yy[right] - 1.0), 0.5 - np.abs(self.yy[right] + 1.0)
        )
        sdf = np.where(left | right, external, sdf)
        # 50-nm linear subpixel interface; interior stays exactly binary.
        return np.clip(0.5 + sdf / 0.05, 0.0, 1.0)

    def write_material(self, params: np.ndarray, wl: int, out: Path) -> None:
        occ = self.occupancy(params)
        ns, nb = [np.asarray(v) for v in BEI[wl]]
        eps = nb[None, None, :] ** 2 + occ[:, :, None] * (
            ns[None, None, :] ** 2 - nb[None, None, :] ** 2
        )
        n2 = np.sqrt(eps)
        n = np.repeat(n2[:, :, None, :], 2, axis=2)
        savemat(
            out,
            {
                "n": n,
                "x": self.x[:, None] * 1e-6,
                "y": self.y[:, None] * 1e-6,
                "z": np.array([[-1e-9], [1e-9]]),
            },
            do_compression=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260903)
    parser.add_argument(
        "--mask",
        type=Path,
        default=DEFAULT_DATA_DIR / "best_structure_bin_top150nm_cleaned.npz",
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--lumerical-root", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lumerical_bin = resolve_lumerical_binary(args.lumerical_root)
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    raw = np.squeeze(np.load(args.mask)["arr_0"])
    mask = raw > (0.5 if raw.max() <= 1 else 127.5)
    model = EdgeModel(mask)
    for wl in BEI:
        (work / f"evaluate_{wl}nm.lsf").write_text(lsf_text(wl, work), encoding="utf-8")

    history = []
    rng = np.random.default_rng(args.seed)
    params = np.zeros(64)
    best = (-1e9, None, None)

    def evaluate(p: np.ndarray) -> tuple[float, dict]:
        vals = {}
        for wl in BEI:
            model.write_material(p, wl, work / f"current_{wl}nm.mat")
            subprocess.run(
                [lumerical_bin, "-nw", "-run", str(work / f"evaluate_{wl}nm.lsf")],
                check=True,
                cwd=work,
            )
            vals[wl] = {
                "top": load_scalar_mat(work / f"current_result_{wl}nm.mat", "Ttop"),
                "bottom": load_scalar_mat(work / f"current_result_{wl}nm.mat", "Tbottom"),
            }
        margins = np.array(
            [
                vals[1310]["bottom"] - vals[1310]["top"],
                vals[1550]["top"] - vals[1550]["bottom"],
            ]
        )
        tau = 0.03
        softmin = -tau * np.log(np.exp(-margins / tau).sum())
        score = float(softmin + 0.1 * (vals[1310]["bottom"] + vals[1550]["top"]))
        return score, vals

    for it in range(1, args.iterations + 1):
        delta = rng.choice([-1.0, 1.0], 64)
        c = 0.25 / (it**0.101)
        step = 0.15 / (it**0.602)
        pp = np.clip(params + c * delta, -1.0, 1.0)
        pm = np.clip(params - c * delta, -1.0, 1.0)
        fp, vp = evaluate(pp)
        fm, vm = evaluate(pm)
        grad = ((fp - fm) / (2.0 * c)) * delta
        grad /= max(np.max(np.abs(grad)), 1e-12)
        params = np.clip(params + step * grad, -1.0, 1.0)
        for f_val, p_val, v_val in [(fp, pp, vp), (fm, pm, vm)]:
            if f_val > best[0]:
                best = (f_val, p_val.copy(), v_val)
        row = {
            "iteration": it,
            "f_plus": fp,
            "f_minus": fm,
            "best_fom": best[0],
            "step": step,
            "c": c,
        }
        history.append(row)
        np.savez(
            work / "checkpoint.npz",
            params=params,
            best_params=best[1],
            history=np.array(
                [[r["iteration"], r["f_plus"], r["f_minus"], r["best_fom"]] for r in history]
            ),
        )
        (work / "progress.json").write_text(
            json.dumps({"status": "running", "latest": row, "best_ports": best[2]}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        print("EDGE_OPT_PROGRESS=" + json.dumps(row), flush=True)

    score, vals = evaluate(best[1])
    occ = model.occupancy(best[1])
    final = occ[np.ix_((model.x >= -6.0) & (model.x <= 6.0), (model.y >= -6.0) & (model.y <= 6.0))]
    np.savez_compressed(work / "best_edge_density_50nm.npz", density=final, params=best[1])
    plt.imsave(work / "best_edge_density.png", final.T, origin="lower", cmap="gray_r")
    (work / "result.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "iterations": args.iterations,
                "fom": score,
                "ports": vals,
                "max_edge_shift_nm": 20,
                "nominal_min_top_nm": 164.82,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (work / "progress.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "iterations": args.iterations,
                "best_fom": score,
                "best_ports": vals,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
