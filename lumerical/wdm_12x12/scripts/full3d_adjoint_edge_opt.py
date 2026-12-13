#!/usr/bin/env python3
"""True full-3D, anisotropic, linewidth-constrained Lumerical adjoint edge optimization."""

import argparse
import json
import os
import platform
import sys
import traceback
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import distance_transform_edt

WDM_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = WDM_ROOT / "data"


def resolve_lumerical_api(lumerical_root: str | None = None) -> Path:
    env_api = os.environ.get("LUMERICAL_API")
    if env_api:
        return Path(env_api)
    root = lumerical_root or os.environ.get("LUMERICAL_ROOT")
    if not root:
        root = "D:/Lumerical/v231" if platform.system() == "Windows" else "/opt/lumerical/v231"
    return Path(root) / "api" / "python"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-iter", type=int, default=5)
    parser.add_argument("--initial-params", type=str, default=None)
    parser.add_argument("--skip-gradient-check", action="store_true")
    parser.add_argument(
        "--mask",
        default=str(DEFAULT_DATA_DIR / "best_structure_bin_top150nm_cleaned.npz"),
    )
    parser.add_argument("--output-dir", default=str(WDM_ROOT / "full3d_adjoint_edge"))
    parser.add_argument("--growth-only", action="store_true")
    parser.add_argument("--lumerical-root", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_path = resolve_lumerical_api(args.lumerical_root)
    if str(api_path) not in sys.path:
        sys.path.insert(0, str(api_path))

    import lumapi  # noqa: F401
    from lumopt.figures_of_merit.modematch import ModeMatch
    from lumopt.geometries.parameterized_geometry import ParameterizedGeometry
    from lumopt.optimization import Optimization, SuperOptimization
    from lumopt.optimizers.fixed_step_gradient_descent import FixedStepGradientDescent
    from lumopt.utilities.wavelengths import Wavelengths

    nctrl = 3
    max_shift = 0.020e-6
    pitch = 12e-6 / 128
    x_grid = np.linspace(-16e-6, 16e-6, 641)
    y_grid = np.linspace(-10e-6, 10e-6, 401)
    z_grid = np.array([-0.15, -0.125, -0.075, -0.025, 0.0, 0.025, 0.075, 0.125, 0.15]) * 1e-6
    xx, yy = np.meshgrid(x_grid, y_grid, indexing="ij")
    ctrl = np.linspace(-6e-6, 6e-6, nctrl)

    mask_path = Path(args.mask)
    if not mask_path.is_absolute():
        mask_path = (WDM_ROOT / mask_path).resolve()
    raw = np.squeeze(np.load(mask_path)["arr_0"])
    mask = raw > (0.5 if raw.max() <= 1 else 127.5)
    cent = -6e-6 + (np.arange(128) + 0.5) * pitch
    sdf = (distance_transform_edt(mask) - distance_transform_edt(~mask)) * pitch
    sdf_interp = RectBivariateSpline(cent, cent, sdf, kx=1, ky=1)

    ncl = float(np.sqrt(2.085))
    bulk = {1310: (4.904464833051687, 4.607265369150982), 1550: (4.873, 4.585)}
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = (WDM_ROOT / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    param_bounds = [(0, 1) if args.growth_only else (-1, 1)] * (nctrl * nctrl)

    def make_n(params, wl):
        disp = max_shift * RectBivariateSpline(
            ctrl, ctrl, np.asarray(params).reshape(nctrl, nctrl), kx=2, ky=2
        )(x_grid, y_grid)
        mid = sdf_interp(x_grid, y_grid) + disp
        left = xx < -6e-6
        right = xx > 6e-6
        ext = np.full_like(mid, -1e-6)
        ext[left] = 0.5e-6 - np.abs(yy[left])
        ext[right] = np.maximum(
            0.5e-6 - np.abs(yy[right] - 1e-6), 0.5e-6 - np.abs(yy[right] + 1e-6)
        )
        mid = np.where(left | right, ext, mid)
        eo, ee = bulk[wl]
        core = np.array([eo, ee, eo])
        eps = np.full((len(x_grid), len(y_grid), len(z_grid), 3), ncl * ncl)
        for iz, z_val in enumerate(z_grid):
            if z_val < 0:
                occ = np.ones_like(mid)
            else:
                threshold = (z_val - 0.075e-6) * np.tan(np.deg2rad(27))
                occ = np.clip(0.5 + (mid - threshold) / 50e-9, 0.0, 1.0)
            eps[:, :, iz, :] += occ[:, :, None] * (core[None, None, :] - eps[:, :, iz, :])
        return np.sqrt(eps)

    def geometry_for(wl):
        def update(params, fdtd, only_update):
            fdtd.putv("edge_n", make_n(params, wl))
            fdtd.putv("edge_x", x_grid)
            fdtd.putv("edge_y", y_grid)
            fdtd.putv("edge_z", z_grid)
            if not only_update:
                fdtd.addimport()
                fdtd.set("name", "optimized_anisotropic_edge")
            else:
                fdtd.select("optimized_anisotropic_edge")
            fdtd.eval("edge_import_ok=importnk2(edge_n,edge_x,edge_y,edge_z);")

        return update

    def base(fdtd, wl):
        del wl
        fdtd.addfdtd()
        fdtd.set("dimension", "3D")
        fdtd.set("x span", 32e-6)
        fdtd.set("y span", 20e-6)
        fdtd.set("z span", 4e-6)
        fdtd.set("background material", "<Object defined dielectric>")
        fdtd.set("index", ncl)
        fdtd.set("mesh accuracy", 2)
        fdtd.set("simulation time", 400e-15)
        fdtd.set("use auto shutoff", 1)
        fdtd.set("auto shutoff min", 1e-6)
        for p in ["x min bc", "x max bc", "y min bc", "y max bc", "z min bc", "z max bc"]:
            fdtd.set(p, "PML")
        fdtd.addmesh()
        fdtd.set("name", "fine_mesh")
        fdtd.set("x span", 30e-6)
        fdtd.set("y span", 13e-6)
        fdtd.set("z span", 0.5e-6)
        fdtd.set("override x mesh", 1)
        fdtd.set("dx", 50e-9)
        fdtd.set("override y mesh", 1)
        fdtd.set("dy", 50e-9)
        fdtd.set("override z mesh", 1)
        fdtd.set("dz", 25e-9)
        fdtd.addmode()
        fdtd.set("name", "source")
        fdtd.set("injection axis", "x-axis")
        fdtd.set("direction", "Forward")
        fdtd.set("x", -8e-6)
        fdtd.set("y span", 2.4e-6)
        fdtd.set("z span", 1.8e-6)
        fdtd.set("mode selection", "fundamental TE mode")
        for name, y_pos in [("top_fom", 1e-6), ("bottom_fom", -1e-6)]:
            fdtd.addpower()
            fdtd.set("name", name)
            fdtd.set("monitor type", "2D X-normal")
            fdtd.set("x", 7e-6)
            fdtd.set("y", y_pos)
            fdtd.set("y span", 1.4e-6)
            fdtd.set("z span", 1.5e-6)
        fdtd.addpower()
        fdtd.set("name", "opt_fields")
        fdtd.set("monitor type", "3D")
        fdtd.set("x span", 12.4e-6)
        fdtd.set("y span", 12.4e-6)
        fdtd.set("z span", 0.5e-6)

    class CheckedFixedStep(FixedStepGradientDescent):
        def run(self):
            self.current_params = self.start_point
            while self.iteration < self.max_iter:
                current_fom = self.callable_fom(self.current_params)
                self.current_fom = current_fom
                gradients = self.callable_jac(self.current_params)
                if self.iteration == 0 and self.do_gradient_check:
                    k = len(self.current_params) // 2
                    h = 0.05
                    probe = self.current_params.copy()
                    probe[k] = min(self.bounds[k][1], probe[k] + h)
                    probe_fom = self.callable_fom(probe)
                    fd = (probe_fom - current_fom) / (probe[k] - self.current_params[k])
                    report = {
                        "parameter_index": k,
                        "step_normalized": float(probe[k] - self.current_params[k]),
                        "step_edge_nm": float((probe[k] - self.current_params[k]) * max_shift * 1e9),
                        "adjoint_derivative": float(gradients[k]),
                        "forward_difference": float(fd),
                        "relative_error": float(
                            abs(gradients[k] - fd) / max(abs(fd), abs(gradients[k]), 1e-12)
                        ),
                    }
                    (out_dir / "gradient_check.json").write_text(
                        json.dumps(report, indent=2) + "\n", encoding="utf-8"
                    )
                    self.current_fom = current_fom
                change = self.calculate_change(gradients, self.max_dx)
                self.current_params += change
                self.add_noise()
                self.current_params = self.enforce_bounds(self.current_params)
                self.predictedchange_hist.append(sum(gradients * change))
                self.callback(self.current_params / self.scaling_factor)
            return {
                "fun": self.current_fom,
                "jac": gradients * self.scaling_factor,
                "x": self.current_params / self.scaling_factor,
                "nit": self.iteration,
            }

    class SoftMinSuperOptimization(SuperOptimization):
        tau = 0.03

        class _NullPlotter:
            movie = False

            def clear(self):
                pass

            def update_fom(self, *a):
                pass

            def update_geometry(self, *a):
                pass

            def update_gradient(self, *a):
                pass

            def draw_and_save(self):
                pass

            def set_legend(self, *a):
                pass

        def init_plotter(self):
            self.plotter = self._NullPlotter()

        def initialize(self, *a, **kw):
            super().initialize(*a, **kw)
            raw_fom = self.optimizer.callable_fom

            def softmin_fom(params):
                raw_fom(params)
                t = np.array([float(o.fom.T_fwd_vs_wavelength[0]) for o in self.optimizations])
                margins = np.array([t[0] - t[1], t[2] - t[3]])
                a_vec = -margins / self.tau
                amax = np.max(a_vec)
                softmin = -self.tau * (amax + np.log(np.exp(a_vec - amax).sum()))
                score_value = float(softmin + 0.1 * (t[0] + t[2]))
                score = np.asarray([score_value])
                w = np.exp(a_vec - amax)
                w /= w.sum()
                self.weights = [float(w[0] + 0.1), float(w[0]), float(w[1] + 0.1), float(w[1])]
                self.full_fom_hist[-1] = score
                self.optimizer.current_fom = score
                progress = {
                    "status": "running",
                    "optimizer_iteration": self.optimizer.iteration,
                    "score": score_value,
                    "transmissions": {
                        "1310_desired": t[0],
                        "1310_cross": t[1],
                        "1550_desired": t[2],
                        "1550_cross": t[3],
                    },
                    "margins": margins.tolist(),
                    "softmin_weights": w.tolist(),
                    "params": np.asarray(params).tolist(),
                }
                (out_dir / "progress.json").write_text(
                    json.dumps(progress, indent=2) + "\n", encoding="utf-8"
                )
                np.savez(
                    out_dir / "latest_evaluated_params.npz",
                    params=np.asarray(params),
                    score=score_value,
                    transmissions=t,
                    margins=margins,
                )
                return score

            self.optimizer.callable_fom = softmin_fom

    def make_opt(wl, port, target, label, max_iter, initial_params, gradient_check):
        geo = ParameterizedGeometry(
            geometry_for(wl), initial_params, param_bounds, dx=0.05, deps_num_threads=1
        )
        fom = ModeMatch(
            port + "_fom",
            "fundamental TE mode",
            "Forward",
            target_T_fwd=(lambda x: np.ones(x.size) * target),
            norm_p=1,
            target_fom=target,
        )
        optimizer = CheckedFixedStep(
            max_dx=0.15,
            max_iter=max_iter,
            all_params_equal=False,
            noise_magnitude=0,
            scaling_factor=1,
        )
        optimizer.do_gradient_check = gradient_check
        return Optimization(
            lambda sim: base(sim, wl),
            Wavelengths(wl * 1e-9),
            fom,
            geo,
            optimizer,
            hide_fdtd_cad=True,
            use_deps=True,
            plot_history=False,
            store_all_simulations=False,
            label=label,
            source_name="source",
            fields_on_cad_only=True,
        )

    initial_params = (
        np.zeros(nctrl * nctrl)
        if not args.initial_params
        else np.load(args.initial_params)["params"]
    )
    do_check = not args.skip_gradient_check
    opts = [
        make_opt(1310, "bottom", 1, "1310 desired", args.max_iter, initial_params, do_check),
        make_opt(1310, "top", 0, "1310 cross", args.max_iter, initial_params, do_check),
        make_opt(1550, "top", 1, "1550 desired", args.max_iter, initial_params, do_check),
        make_opt(1550, "bottom", 0, "1550 cross", args.max_iter, initial_params, do_check),
    ]
    superopt = SoftMinSuperOptimization(
        opts, plot_history=False, fields_on_cad_only=True, weights=[0.6, 0.5, 0.6, 0.5]
    )
    try:
        (out_dir / "status.txt").write_text("running\n", encoding="utf-8")
        fom, params = superopt.run(working_dir=str(out_dir / "run"), num_threads=1)
        np.savez(out_dir / "next_candidate_params.npz", params=params, fom=fom)
        last = json.loads((out_dir / "progress.json").read_text(encoding="utf-8"))
        last["status"] = "completed"
        last["next_candidate_params"] = np.asarray(params).tolist()
        (out_dir / "progress.json").write_text(json.dumps(last, indent=2) + "\n", encoding="utf-8")
        (out_dir / "result.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "fom": float(fom),
                    "last_evaluated_params": last["params"],
                    "next_candidate_params": np.asarray(params).tolist(),
                    "iterations": args.max_iter,
                    "mask": str(mask_path),
                    "growth_only": args.growth_only,
                    "midplane_linewidth_hard_bound_nm": 187.5 if args.growth_only else None,
                    "nominal_top_linewidth_hard_bound_nm": 111.0712 if args.growth_only else 164.82,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (out_dir / "status.txt").write_text("completed\n", encoding="utf-8")
    except Exception:
        (out_dir / "status.txt").write_text("failed\n", encoding="utf-8")
        (out_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
