#!/usr/bin/env python3
"""PBS baseline optimization using Genetic Algorithm or NLopt (MMA / SLSQP).

Consolidates baseline_algorithms/pbs_baseline_ga.py and
baseline_algorithms/pbs_baseline_nlopt.py.
"""

import argparse
import importlib
import json
from pathlib import Path
import random
import sys
from typing import List, Optional

import meep as mp
import meep.adjoint as mpa
import numpy as np
from autograd import tensor_jacobian_product

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baseline_algorithms.common import load_initial_design, save_binary_structure
from guided_diffusion.simulation import pbs_sim


def _evaluate_ga(individual: np.ndarray, step: int) -> float:
    fom, _ = pbs_sim(
        individual.reshape(64, 64),
        t=step,
        exp_name="pbs_baseline_ga",
        prop_dir="pbs",
    )
    return float(fom)


def run_ga(
    out_dir: str,
    npz_path: Optional[str],
    sample_index: int,
    seed: int,
    population_size: int,
    generations: int,
    mutation_rate: float,
    crossover_rate: float,
    elite_size: int,
) -> dict:
    mp.verbosity(0)
    np.random.seed(seed)
    random.seed(seed)

    n = 64 * 64
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    init = load_initial_design(npz_path=npz_path, sample_index=sample_index, n=n)
    pop = [(init > 0.5).astype(float)]
    for _ in range(population_size - 1):
        pop.append(np.random.randint(0, 2, size=n).astype(float))

    best_ind = None
    best_fom = -np.inf
    history = []

    def tournament_select(scores: List[float], k: int = 3) -> int:
        candidates = np.random.choice(len(scores), size=k, replace=False)
        return int(max(candidates, key=lambda idx: scores[idx]))

    for gen in range(generations):
        scores = [_evaluate_ga(ind, step=gen) for ind in pop]
        gen_best_idx = int(np.argmax(scores))
        gen_best_fom = float(scores[gen_best_idx])
        gen_mean_fom = float(np.mean(scores))

        if gen_best_fom > best_fom:
            best_fom = gen_best_fom
            best_ind = pop[gen_best_idx].copy()

        print(
            f"[GA] gen={gen:03d} best={gen_best_fom:.6f} "
            f"mean={gen_mean_fom:.6f} global_best={best_fom:.6f}"
        )
        history.append(
            {
                "generation": gen,
                "best_fom": gen_best_fom,
                "mean_fom": gen_mean_fom,
                "global_best_fom": float(best_fom),
            }
        )

        elite_indices = np.argsort(scores)[-elite_size:][::-1]
        new_pop = [pop[i].copy() for i in elite_indices]

        while len(new_pop) < population_size:
            p1 = pop[tournament_select(scores)]
            p2 = pop[tournament_select(scores)]
            c1, c2 = p1.copy(), p2.copy()

            if np.random.rand() < crossover_rate:
                point = np.random.randint(1, n - 1)
                c1[:point], c1[point:] = p1[:point], p2[point:]
                c2[:point], c2[point:] = p2[:point], p1[point:]

            m1 = np.random.rand(n) < mutation_rate
            m2 = np.random.rand(n) < mutation_rate
            c1[m1] = 1.0 - c1[m1]
            c2[m2] = 1.0 - c2[m2]

            new_pop.append(c1)
            if len(new_pop) < population_size:
                new_pop.append(c2)
        pop = new_pop

    if best_ind is None:
        raise RuntimeError("GA failed to produce a valid individual.")

    saved_npz = save_binary_structure(best_ind, out_path)
    result = {
        "algorithm": "GA",
        "seed": seed,
        "population_size": population_size,
        "generations": generations,
        "mutation_rate": mutation_rate,
        "crossover_rate": crossover_rate,
        "elite_size": elite_size,
        "best_fom": float(best_fom),
        "output_npz": str(saved_npz),
        "history": history,
    }
    (out_path / "history.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"best_fom": result["best_fom"], "output_npz": result["output_npz"]}, indent=2))
    return result


def run_nlopt(
    out_dir: str,
    npz_path: Optional[str],
    sample_index: int,
    algorithm: str,
    maxeval_per_beta: int,
    num_betas: int,
    beta_init: float,
    beta_scale: float,
    eta: float,
    minimum_length: float,
) -> dict:
    mp.verbosity(0)
    try:
        nlopt = importlib.import_module("nlopt")
    except ModuleNotFoundError as exc:
        raise ImportError(
            "nlopt is required for NLopt PBS baseline. Install it via requirements.txt."
        ) from exc

    n = 64 * 64
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    x = load_initial_design(npz_path=npz_path, sample_index=sample_index, n=n)

    algo_map = {"MMA": nlopt.LD_MMA, "SLSQP": nlopt.LD_SLSQP}
    if algorithm not in algo_map:
        raise ValueError(f"Unsupported algorithm: {algorithm}. Choose from {list(algo_map)}")

    design_region_width = 3.0
    design_region_height = 3.0
    design_region_resolution = 21

    def mapping(raw_x: np.ndarray, eta_val: float, beta_val: float) -> np.ndarray:
        filtered = mpa.conic_filter(
            raw_x,
            minimum_length,
            design_region_width,
            design_region_height,
            design_region_resolution,
        )
        return mpa.tanh_projection(filtered, beta_val, eta_val).flatten()

    history = []
    step_id = 0
    current_beta = beta_init

    def objective(raw_x: np.ndarray, grad: np.ndarray, beta_val: float) -> float:
        nonlocal step_id
        mapped = mapping(raw_x, eta, beta_val)
        fom, g_mapped = pbs_sim(
            mapped.reshape(64, 64),
            t=step_id,
            exp_name="pbs_baseline_nlopt",
            prop_dir="pbs",
        )
        fom = float(fom)
        g_mapped = np.asarray(g_mapped).flatten()
        if grad.size > 0:
            grad[:] = tensor_jacobian_product(mapping, 0)(raw_x, eta, beta_val, g_mapped)
        history.append({"step": step_id, "beta": float(beta_val), "fom": fom})
        print(f"[NLOPT] step={step_id:04d} beta={beta_val:.3f} fom={fom:.6f}")
        step_id += 1
        return fom

    for _ in range(num_betas):
        x = np.clip(x, 0.0, 1.0)
        solver = nlopt.opt(algo_map[algorithm], n)
        solver.set_lower_bounds(0.0)
        solver.set_upper_bounds(1.0)
        beta_for_step = current_beta if np.isinf(current_beta) else float(current_beta)
        solver.set_max_objective(lambda a, g, b=beta_for_step: objective(a, g, b))
        solver.set_maxeval(maxeval_per_beta)
        x = solver.optimize(x)
        if not np.isinf(current_beta):
            current_beta *= beta_scale

    x = np.clip(x, 0.0, 1.0)
    x_final = mapping(x, eta, np.inf)
    final_fom, _ = pbs_sim(
        x_final.reshape(64, 64),
        t=step_id,
        exp_name="pbs_baseline_nlopt",
        prop_dir="pbs",
        flag_last=True,
    )
    final_fom = float(final_fom)
    saved_npz = save_binary_structure(x_final, out_path)
    result = {
        "algorithm": f"NLOPT-{algorithm}",
        "maxeval_per_beta": maxeval_per_beta,
        "num_betas": num_betas,
        "beta_init": beta_init,
        "beta_scale": beta_scale,
        "eta": eta,
        "minimum_length": minimum_length,
        "final_fom": final_fom,
        "output_npz": str(saved_npz),
        "history": history,
    }
    (out_path / "history.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"final_fom": final_fom, "output_npz": str(saved_npz)}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("ga", "nlopt"), default="nlopt")
    parser.add_argument(
        "--npz_path",
        type=str,
        default="logs/sim-guided/pbs_tsr=100_class=0_eta=1/samples_1x64x64x1_bin.npz",
    )
    parser.add_argument("--sample_index", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default=None)
    # GA options
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--population_size", type=int, default=16)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--mutation_rate", type=float, default=0.01)
    parser.add_argument("--crossover_rate", type=float, default=0.9)
    parser.add_argument("--elite_size", type=int, default=2)
    # NLopt options
    parser.add_argument("--algorithm", type=str, default="MMA", choices=["MMA", "SLSQP"])
    parser.add_argument("--maxeval_per_beta", type=int, default=10)
    parser.add_argument("--num_betas", type=int, default=6)
    parser.add_argument("--beta_init", type=float, default=2.0)
    parser.add_argument("--beta_scale", type=float, default=2.0)
    parser.add_argument("--eta", type=float, default=0.5)
    parser.add_argument("--minimum_length", type=float, default=0.224)
    args = parser.parse_args()

    out_dir = args.out_dir or f"results/pbs/baseline_{args.method}"
    if args.method == "ga":
        run_ga(
            out_dir=out_dir,
            npz_path=args.npz_path,
            sample_index=args.sample_index,
            seed=args.seed,
            population_size=args.population_size,
            generations=args.generations,
            mutation_rate=args.mutation_rate,
            crossover_rate=args.crossover_rate,
            elite_size=args.elite_size,
        )
    else:
        run_nlopt(
            out_dir=out_dir,
            npz_path=args.npz_path,
            sample_index=args.sample_index,
            algorithm=args.algorithm,
            maxeval_per_beta=args.maxeval_per_beta,
            num_betas=args.num_betas,
            beta_init=args.beta_init,
            beta_scale=args.beta_scale,
            eta=args.eta,
            minimum_length=args.minimum_length,
        )


if __name__ == "__main__":
    main()
