#!/usr/bin/env python3
"""Forward-only evaluation of one fixed WDM structure.

This intentionally skips the adjoint solve and diffusion update.  It evaluates
the same modal terms and fixed scalar FOM used by the production WDM launcher,
which makes crystal-orientation A/B tests both cheaper and scientifically
controlled.
"""

import argparse
import json
import time
from pathlib import Path

import autograd.numpy as npa
import meep as mp
import meep.adjoint as mpa
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from guided_diffusion.pbs_builder import (
    build_pbs_input_reflection_ports,
    build_pbs_output_mode_mismatch_ports,
    build_pbs_ports,
    build_pbs_simulation,
    get_monitor_volume,
    get_transverse_port_layout,
)
from guided_diffusion.pbs_platform import get_pbs_platform_config


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-run-time", type=float, default=120.0)
    parser.add_argument("--desired-weight", type=float, default=1.0)
    parser.add_argument("--cross-weight", type=float, default=1.5)
    parser.add_argument("--reflection-weight", type=float, default=0.2)
    parser.add_argument("--higher-mode-weight", type=float, default=0.25)
    parser.add_argument("--mode-count", type=int, default=4)
    parser.add_argument("--mode-span-y", type=float, default=3.0)
    parser.add_argument("--short-wavelength", type=float, default=1.31)
    parser.add_argument("--long-wavelength", type=float, default=1.55)
    parser.add_argument("--short-port", choices=("top", "bottom"), default="top")
    parser.add_argument("--long-port", choices=("top", "bottom"), default="bottom")
    return parser.parse_args()


def load_structure(path):
    with np.load(path) as data:
        structure = np.squeeze(data[data.files[0]]).astype(float)
    if structure.max(initial=0.0) > 1.0:
        structure /= 255.0
    return np.clip(np.nan_to_num(structure, nan=0.5), 0.0, 1.0)


def evaluate_channel(structure, cfg, wavelength, desired_port, args):
    fcen = 1.0 / wavelength
    sim_data = build_pbs_simulation(
        mp, mpa, structure, "TE", platform=cfg.name, fcen=fcen
    )
    sim = sim_data["sim"]
    design_region = sim_data["design_region"]
    parity = sim_data["parity"]
    weights = sim_data["flattened_weights"]

    source, top, bottom = build_pbs_ports(
        mp, mpa, sim, cfg, parity, "TE", fcen
    )
    desired, cross = (top, bottom) if desired_port == "top" else (bottom, top)

    layout = get_transverse_port_layout(cfg)
    input_volume = get_monitor_volume(
        mp,
        cfg,
        cfg.monitor_x_in,
        layout["input_center_y"],
        args.mode_span_y,
    )
    reflections, reflection_bands = build_pbs_input_reflection_ports(
        mp,
        mpa,
        sim,
        cfg,
        max_mode=args.mode_count,
        monitor_span_y=args.mode_span_y,
    )
    (
        top_higher,
        bottom_higher,
        top_higher_bands,
        bottom_higher_bands,
    ) = build_pbs_output_mode_mismatch_ports(
        mp,
        mpa,
        sim,
        cfg,
        parity,
        "TE",
        fcen,
        max_mode=args.mode_count,
        monitor_span_y=args.mode_span_y,
    )
    higher_modes = top_higher + bottom_higher

    def objective(source_coef, desired_coef, cross_coef, *unused):
        del cross_coef, unused
        return npa.abs(desired_coef / (source_coef + 1e-12)) ** 2

    problem = mpa.OptimizationProblem(
        simulation=sim,
        objective_functions=objective,
        objective_arguments=[source, desired, cross, *reflections, *higher_modes],
        design_regions=[design_region],
        fcen=fcen,
        df=0,
        nf=1,
        maximum_run_time=args.maximum_run_time,
    )
    problem.update_design([weights])
    try:
        problem([weights], need_gradient=False)
        coefficients = problem.get_objective_arguments()
        amplitudes = [
            float(np.abs(np.asarray(value).reshape(-1)[0]))
            for value in coefficients
        ]
        source_amplitude = amplitudes[0]
        if not np.isfinite(source_amplitude) or source_amplitude <= 1e-12:
            raise RuntimeError("Invalid source-mode amplitude")
        powers = [(value / source_amplitude) ** 2 for value in amplitudes[1:]]
        reflection_start = 2
        reflection_end = reflection_start + len(reflections)
        desired_power = powers[0]
        cross_power = powers[1]
        reflection_power = sum(powers[reflection_start:reflection_end])
        higher_power = sum(powers[reflection_end:])
        margin = (
            args.desired_weight * desired_power
            - args.cross_weight * cross_power
            - args.reflection_weight * reflection_power
            - args.higher_mode_weight * higher_power
        )
        return {
            "wavelength_um": wavelength,
            "desired_port": desired_port,
            "desired": desired_power,
            "cross": cross_power,
            "reflection": reflection_power,
            "higher_mode": higher_power,
            "margin_fom": margin,
            "extinction_ratio_db": 10.0
            * np.log10(max(desired_power, 1e-12) / max(cross_power, 1e-12)),
            "reflection_bands": list(reflection_bands),
            "top_higher_mode_bands": list(top_higher_bands),
            "bottom_higher_mode_bands": list(bottom_higher_bands),
        }
    finally:
        sim.reset_meep()


def main():
    args = parse_args()
    cfg = get_pbs_platform_config(args.platform)
    structure = load_structure(args.structure)
    expected_shape = (cfg.grid_nx, cfg.grid_ny)
    if structure.shape != expected_shape:
        raise ValueError(
            f"Structure shape {structure.shape} does not match {expected_shape}"
        )

    started = time.time()
    short = evaluate_channel(
        structure, cfg, args.short_wavelength, args.short_port, args
    )
    long = evaluate_channel(
        structure, cfg, args.long_wavelength, args.long_port, args
    )
    result = {
        "structure": str(args.structure.resolve()),
        "platform": cfg.name,
        "crystal_cut": cfg.crystal_cut,
        "optic_axis": list(cfg.optic_axis),
        "polarization": "TE",
        "dominant_field": cfg.dominant_field_te,
        "weights": {
            "desired": args.desired_weight,
            "cross": args.cross_weight,
            "reflection": args.reflection_weight,
            "higher_mode": args.higher_mode_weight,
        },
        "short": short,
        "long": long,
        "total_fom": short["margin_fom"] + long["margin_fom"],
        "worst_margin": min(short["margin_fom"], long["margin_fom"]),
        "elapsed_seconds": time.time() - started,
    }
    if mp.am_master():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print("WDM_FIXED_STRUCTURE_RESULT=" + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
