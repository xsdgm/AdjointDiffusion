#!/usr/bin/env python3
"""2D Waveguide bend/splitter adjoint baseline optimization (GA / MMA / SLSQP).

Consolidates '[adjoint_optimization] GA_waveguide.py' and
'[adjoint_optimization] nlopt_waveguide.py' without wandb dependencies.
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


def build_waveguide_problem(prop_dir: str = "top", resolution: int = 21):
    si = mp.Medium(index=3.4)
    sio2 = mp.Medium(index=1.44)
    sx, sy = 10.0, 10.0
    fcen = 1.0 / 1.55
    fwidth = 0.2 * fcen

    source = [
        mp.EigenModeSource(
            mp.GaussianSource(frequency=fcen, fwidth=fwidth),
            eig_band=1,
            direction=mp.NO_DIRECTION,
            eig_kpoint=mp.Vector3(1, 0, 0),
            size=mp.Vector3(0, 2, 0),
            center=mp.Vector3(-2.7, 0, 0),
        )
    ]

    nx, ny = 64, 64
    design_variables = mp.MaterialGrid(mp.Vector3(nx, ny), sio2, si, grid_type="U_MEAN")
    design_region = mpa.DesignRegion(
        design_variables, volume=mp.Volume(center=mp.Vector3(), size=mp.Vector3(3, 3, 0))
    )

    if prop_dir == "top":
        output_block = mp.Block(center=mp.Vector3(y=sy / 4), material=si, size=mp.Vector3(1, sy / 2, 0))
    elif prop_dir == "bottom":
        output_block = mp.Block(center=mp.Vector3(y=-sy / 4), material=si, size=mp.Vector3(1, sy / 2, 0))
    else:
        output_block = mp.Block(center=mp.Vector3(x=sx / 4), material=si, size=mp.Vector3(sx / 2, 1, 0))

    geometry = [
        mp.Block(center=mp.Vector3(x=-sx / 4), material=si, size=mp.Vector3(sx / 2, 1, 0)),
        output_block,
        mp.Block(center=design_region.center, size=design_region.size, material=design_variables),
    ]

    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy),
        boundary_layers=[mp.PML(2.0)],
        geometry=geometry,
        sources=source,
        eps_averaging=True,
        subpixel_tol=1e-4,
        resolution=resolution,
    )

    te_src = mpa.EigenmodeCoefficient(
        sim, mp.Volume(center=mp.Vector3(-2.5, 0, 0), size=mp.Vector3(y=2)), mode=1
    )
    if prop_dir == "top":
        te_out = mpa.EigenmodeCoefficient(
            sim, mp.Volume(center=mp.Vector3(0, 2.5, 0), size=mp.Vector3(x=2)), mode=1
        )
    elif prop_dir == "bottom":
        te_out = mpa.EigenmodeCoefficient(
            sim, mp.Volume(center=mp.Vector3(0, -2.5, 0), size=mp.Vector3(x=2)), mode=1, forward=False
        )
    else:
        te_out = mpa.EigenmodeCoefficient(
            sim, mp.Volume(center=mp.Vector3(2.5, 0, 0), size=mp.Vector3(y=2)), mode=1
        )

    def objective(src_coef, out_coef):
        return npa.abs(out_coef / src_coef) ** 2

    opt = mpa.OptimizationProblem(
        simulation=sim,
        objective_functions=objective,
        objective_arguments=[te_src, te_out],
        design_regions=[design_region],
        fcen=fcen,
        df=0,
        nf=1,
    )
    return opt, (nx, ny, 3.0, 3.0)


def run_waveguide_baseline(args: argparse.Namespace) -> dict:
    configure_matplotlib()
    mp.verbosity(0)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    opt, (nx, ny, dw, dh) = build_waveguide_problem(
        prop_dir=args.prop_dir, resolution=args.resolution
    )
    n = nx * ny
    x = np.ones(n, dtype=float) * 0.5
    opt.update_design([x])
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
            fom_scalar = float(np.real(np.asarray(f0).reshape(-1)[0]))
            adjgrad_norm = float(np.linalg.norm(dJ_du.reshape(dJ_du.shape[0], -1), axis=1).mean())
            step_lr = args.lr / max(adjgrad_norm, 1e-12)
            evaluation_history.append(fom_scalar)
            print(f"[WG-GA] iter={iters:03d} beta={cur_beta:g} fom={fom_scalar:.6f}", flush=True)
            x = x + step_lr * dJ_du
            cur_beta *= args.beta_scale
    else:
        algo = nlopt.LD_MMA if args.method == "mma" else nlopt.LD_SLSQP
        step_counter = [0]

        def nlopt_obj(v, gradient, beta_val):
            mapped = mapping(v, args.eta, beta_val)
            f0, dJ_du = opt([mapped])
            fom_scalar = float(np.real(np.asarray(f0).reshape(-1)[0]))
            if gradient.size > 0:
                gradient[:] = tensor_jacobian_product(mapping, 0)(v, args.eta, beta_val, dJ_du)
            evaluation_history.append(fom_scalar)
            prefix = out_dir / f"{step_counter[0]:02d}_{fom_scalar:.3f}"
            np.save(f"{prefix}.npy", v)
            step_counter[0] += 1
            print(f"[WG-{args.method.upper()}] eval={step_counter[0]:03d} beta={beta_val:g} fom={fom_scalar:.6f}", flush=True)
            return fom_scalar

        for _ in range(args.num_betas):
            x = np.clip(x, 0.0, 1.0)
            solver = nlopt.opt(algo, n)
            solver.set_lower_bounds(0.0)
            solver.set_upper_bounds(1.0)
            if cur_beta >= 2 ** (args.num_betas + 1):
                solver.set_max_objective(lambda a, g: nlopt_obj(a, g, mp.inf))
                solver.set_maxeval(1)
            else:
                solver.set_max_objective(lambda a, g, b=cur_beta: nlopt_obj(a, g, b))
                solver.set_maxeval(args.maxeval_per_beta)
            x = solver.optimize(x)
            np.savetxt(out_dir / "history.txt", evaluation_history)
            cur_beta *= args.beta_scale

    x_final = mapping(x, args.eta, mp.inf)
    f_final, dJ_du = opt([x_final])
    final_fom = float(np.real(np.asarray(f_final).reshape(-1)[0]))

    fig, ax = plt.subplots()
    ax.plot(evaluation_history, "o-")
    ax.grid(True)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Efficiency")
    fig.savefig(out_dir / "log.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(np.squeeze(np.abs(dJ_du.reshape(nx, ny))))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.savefig(out_dir / "sensitivity.png")
    plt.close(fig)

    topo = summarize_topology(x_final.reshape(nx, ny), opt)
    summary = {
        "method": args.method,
        "prop_dir": args.prop_dir,
        "final_fom": final_fom,
        "minimum_length": args.minimum_length,
        "topology": topo,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("ga", "mma", "slsqp"), default="slsqp")
    parser.add_argument("--prop_dir", choices=("top", "bottom", "front"), default="top")
    parser.add_argument("--out_dir", default="results/baseline_waveguide")
    parser.add_argument("--resolution", type=int, default=21)
    parser.add_argument("--minimum_length", type=float, default=0.895)
    parser.add_argument("--eta", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1.0)
    parser.add_argument("--beta_init", type=float, default=2.0)
    parser.add_argument("--beta_scale", type=float, default=2.0)
    parser.add_argument("--num_betas", type=int, default=7)
    parser.add_argument("--maxeval_per_beta", type=int, default=20)
    args = parser.parse_args()
    run_waveguide_baseline(args)


if __name__ == "__main__":
    main()
