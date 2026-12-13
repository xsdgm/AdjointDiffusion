#!/usr/bin/env python3
"""2D CIS Color Router adjoint baseline optimization (Gradient Ascent / MMA / SLSQP).

Consolidates '[adjoint_optimization] GA_CIS.py' and
'[adjoint_optimization] nlopt_CIS.py' without wandb dependencies.
"""

import argparse
import json
from pathlib import Path
import sys

import autograd.numpy as npa
from autograd import tensor_jacobian_product
import matplotlib.pyplot as plt
import meep as mp
import meep.adjoint as mpa
import nlopt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baseline_algorithms.common import configure_matplotlib, summarize_topology


def build_cis_problem(resolution: int = 21, decay_by: float = 1e-3):
    um_scale = 1.0
    air = mp.Medium(index=1.0)
    si_n = mp.Medium(epsilon=4)
    sio2 = mp.Medium(epsilon=2.1)
    sipd = mp.Medium(epsilon=5)

    design_region_width = 3.0
    design_region_height = 3.0
    dti = 0.4
    subpixelsize = design_region_width / 3.0 - dti
    pd_size = 2.0
    lpml = 0.5
    sourcespace = 2.0
    sx = design_region_width
    sy = pd_size + design_region_height + sourcespace + lpml

    wavelengths = np.linspace(0.40 * um_scale, 0.70 * um_scale, 31)
    frequencies = 1.0 / wavelengths

    width = 0.4
    source_center = mp.Vector3(0, sy / 2 - lpml - sourcespace / 2, 0)
    source_size = mp.Vector3(sx, 0, 0)
    sources = [
        mp.Source(
            mp.GaussianSource(frequency=1.0 / wl, fwidth=(1.0 / wl) * width, is_integrated=True),
            component=mp.Ez,
            size=source_size,
            center=source_center,
        )
        for wl in (0.65 * um_scale, 0.55 * um_scale, 0.45 * um_scale)
    ]

    nx, ny = 64, 64
    design_variables = mp.MaterialGrid(mp.Vector3(nx, ny), sio2, si_n, grid_type="U_MEAN")
    design_region = mpa.DesignRegion(
        design_variables,
        volume=mp.Volume(
            center=mp.Vector3(0, -sy / 2 + pd_size + design_region_height / 2, 0),
            size=mp.Vector3(design_region_width, design_region_height, 0),
        ),
    )

    geometry = [
        mp.Block(center=design_region.center, size=design_region.size, material=design_variables),
        mp.Block(
            center=mp.Vector3(0, -sy / 2 + pd_size / 2, 0),
            size=mp.Vector3(sx, pd_size, 0),
            material=sio2,
        ),
        mp.Block(
            center=mp.Vector3(-design_region_width / 3, -sy / 2 + pd_size / 2, 0),
            size=mp.Vector3(subpixelsize, pd_size, 0),
            material=sipd,
        ),
        mp.Block(
            center=mp.Vector3(0, -sy / 2 + pd_size / 2, 0),
            size=mp.Vector3(subpixelsize, pd_size, 0),
            material=sipd,
        ),
        mp.Block(
            center=mp.Vector3(design_region_width / 3, -sy / 2 + pd_size / 2, 0),
            size=mp.Vector3(subpixelsize, pd_size, 0),
            material=sipd,
        ),
    ]

    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy),
        boundary_layers=[mp.PML(thickness=lpml, direction=mp.Y)],
        geometry=geometry,
        sources=sources,
        default_material=air,
        resolution=resolution,
        k_point=mp.Vector3(0, 0, 0),
    )

    monitors = [
        mpa.FourierFields(
            sim,
            mp.Volume(
                center=mp.Vector3(offset, -sy / 2 + pd_size - 0.5 / resolution),
                size=mp.Vector3(subpixelsize, 0),
            ),
            mp.Ez,
            yee_grid=True,
        )
        for offset in (-design_region_width / 3, 0.0, design_region_width / 3)
    ]

    rgb_hist = {"red": [], "green": [], "blue": []}

    def objective(fields_0, fields_1, fields_2):
        red = npa.sum(npa.abs(fields_0[21:30, :]) ** 2)
        green = npa.sum(npa.abs(fields_1[11:20, :]) ** 2)
        blue = npa.sum(npa.abs(fields_2[1:10, :]) ** 2)
        rgb_hist["red"].append(float(red._value if hasattr(red, "_value") else red))
        rgb_hist["green"].append(float(green._value if hasattr(green, "_value") else green))
        rgb_hist["blue"].append(float(blue._value if hasattr(blue, "_value") else blue))
        return blue + green + red

    opt = mpa.OptimizationProblem(
        simulation=sim,
        objective_functions=[objective],
        objective_arguments=monitors,
        design_regions=[design_region],
        frequencies=frequencies,
        decay_by=decay_by,
    )
    return opt, design_variables, wavelengths, rgb_hist, (nx, ny, design_region_width, design_region_height)


def run_cis_baseline(args: argparse.Namespace) -> dict:
    configure_matplotlib()
    mp.verbosity(0)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    decay_by = 1e-1 if args.method == "ga" else 1e-3
    opt, design_variables, wavelengths, rgb_hist, (nx, ny, dw, dh) = build_cis_problem(
        resolution=args.resolution, decay_by=decay_by
    )
    n = nx * ny
    x = np.ones(n, dtype=float) * 0.5
    evaluation_history: list[float] = []

    def mapping(raw_x, eta, beta):
        filtered = mpa.conic_filter(
            raw_x.flatten(), args.minimum_length, dw, dh, int(args.resolution)
        )
        return mpa.tanh_projection(filtered, float(beta), float(eta)).flatten()

    cur_beta = float(args.beta_init)
    if args.method == "ga":
        for iters in range(args.num_betas):
            x = np.clip(x, 0.0, 1.0)
            f0, dJ_du = opt([mapping(x, args.eta, cur_beta)])
            adjoint_gradient = np.sum(dJ_du, axis=1)
            adjgrad_norm = float(np.linalg.norm(adjoint_gradient.reshape(adjoint_gradient.shape[0], -1), axis=1).mean())
            step_lr = args.lr / max(adjgrad_norm, 1e-12)
            evaluation_history.append(float(np.real(f0)))
            print(f"[CIS-GA] iter={iters:03d} beta={cur_beta:g} fom={evaluation_history[-1]:.6f}", flush=True)
            x = x + step_lr * adjoint_gradient
            cur_beta *= args.beta_scale
        x = (x >= 0.5).astype(float)
    else:
        algo = nlopt.LD_MMA if args.method == "mma" else nlopt.LD_SLSQP
        numevl = [0]

        def nlopt_obj(v, gradient, beta_val):
            f0, dJ_du = opt([mapping(v, args.eta, beta_val)])
            if gradient.size > 0:
                gradient[:] = tensor_jacobian_product(mapping, 0)(
                    v, args.eta, beta_val, np.sum(dJ_du, axis=1)
                )
            fom_val = float(np.real(f0))
            evaluation_history.append(fom_val)
            np.savetxt(out_dir / f"structure_0{numevl[0]}.txt", design_variables.weights)
            numevl[0] += 1
            print(f"[CIS-{args.method.upper()}] eval={numevl[0]:03d} beta={beta_val:g} fom={fom_val:.6f}", flush=True)
            return fom_val

        for _ in range(args.num_betas):
            solver = nlopt.opt(algo, n)
            solver.set_lower_bounds(0.0)
            solver.set_upper_bounds(1.0)
            if cur_beta >= 2 ** (args.num_betas + 1):
                solver.set_max_objective(lambda a, g: nlopt_obj(a, g, mp.inf))
                solver.set_maxeval(1)
            else:
                solver.set_max_objective(lambda a, g, b=cur_beta: nlopt_obj(a, g, b))
                solver.set_maxeval(args.maxeval_per_beta)
            x[:] = solver.optimize(x)
            cur_beta *= args.beta_scale

    x_final = mapping(x, args.eta, mp.inf)
    f_final, dJ_du = opt([x_final])
    final_fom = float(np.real(f_final))
    np.savetxt(out_dir / "evaluation.txt", evaluation_history)
    np.savetxt(out_dir / "lastdesign.txt", design_variables.weights)
    np.save(out_dir / "lastdesign.npy", design_variables.weights)

    fig, ax = plt.subplots()
    ax.plot(evaluation_history, "k-")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("FoM")
    fig.savefig(out_dir / "FoMresult.png")
    plt.close(fig)

    fig, ax = plt.subplots()
    ax.imshow(design_variables.weights.reshape(nx, ny), cmap="binary")
    fig.savefig(out_dir / "lastdesign.png")
    plt.close(fig)

    topo = summarize_topology(x_final.reshape(nx, ny), opt)
    summary = {
        "method": args.method,
        "final_fom": final_fom,
        "minimum_length": args.minimum_length,
        "wavelength_range_um": [float(wavelengths[0]), float(wavelengths[-1])],
        "rgb_samples": len(rgb_hist["red"]),
        "topology": topo,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("ga", "mma", "slsqp"), default="mma")
    parser.add_argument("--out_dir", default="results/baseline_cis")
    parser.add_argument("--resolution", type=int, default=21)
    parser.add_argument("--minimum_length", type=float, default=0.224)
    parser.add_argument("--eta", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--beta_init", type=float, default=2.0)
    parser.add_argument("--beta_scale", type=float, default=2.0)
    parser.add_argument("--num_betas", type=int, default=5)
    parser.add_argument("--maxeval_per_beta", type=int, default=20)
    args = parser.parse_args()
    run_cis_baseline(args)


if __name__ == "__main__":
    main()
