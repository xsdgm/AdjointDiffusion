#!/usr/bin/env python3
"""Extract TE0 transmission metrics from Lumerical v7.3 HDF5 .mat files.

Consolidates baseline 3D validation summary and edge-optimization summary
via --mode {validation, edge, all}.
"""

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

WDM_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = WDM_ROOT / "results"
DEFAULT_EDGE_DIR = WDM_ROOT / "edge_optimization"

BEI_REFERENCE = {
    1310: {"desired": 0.6241447375413626, "cross": 0.06608048692769268},
    1550: {"desired": 0.6215298375347773, "cross": 0.045884776510201376},
}
END_AUTO_SHUTOFF = {1310: 8.89175e-5, 1550: 3.13578e-5}


def _scalar(group, key: str) -> float:
    return float(np.asarray(group[key][()]).squeeze())


def summarize_validation(results_dir: Path) -> dict:
    rows = []
    for wavelength_nm in (1310, 1550):
        with h5py.File(results_dir / f"mode_results_{wavelength_nm}nm.mat", "r") as data:
            top_te0 = _scalar(data["R_top"], "T_forward")
            bottom_te0 = _scalar(data["R_bottom"], "T_forward")
            top_total = _scalar(data["R_top"], "T_total")
            bottom_total = _scalar(data["R_bottom"], "T_total")
            sampled_nm = 1e9 * _scalar(data["R_top"], "lambda")

        desired_port = "bottom" if wavelength_nm == 1310 else "top"
        desired = bottom_te0 if desired_port == "bottom" else top_te0
        cross = top_te0 if desired_port == "bottom" else bottom_te0
        er_db = 10.0 * np.log10(desired / cross)
        rows.append(
            {
                "wavelength_nm": wavelength_nm,
                "sampled_wavelength_nm": sampled_nm,
                "desired_port": desired_port,
                "desired_te0": desired,
                "cross_te0": cross,
                "extinction_ratio_db": er_db,
                "top_te0": top_te0,
                "bottom_te0": bottom_te0,
                "top_total": top_total,
                "bottom_total": bottom_total,
                "bei_desired": BEI_REFERENCE[wavelength_nm]["desired"],
                "bei_cross": BEI_REFERENCE[wavelength_nm]["cross"],
                "desired_difference_percentage_points": 100.0
                * (desired - BEI_REFERENCE[wavelength_nm]["desired"]),
                "cross_difference_percentage_points": 100.0
                * (cross - BEI_REFERENCE[wavelength_nm]["cross"]),
                "end_auto_shutoff": END_AUTO_SHUTOFF[wavelength_nm],
            }
        )

    with (results_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "solver": "Ansys Lumerical FDTD v231 (8.29.3262)",
        "status": "completed",
        "geometry": {
            "design_region_um": [12.0, 12.0],
            "mask_pixels": [128, 128],
            "film_nm": 300,
            "etch_nm": 150,
            "slab_nm": 150,
            "sidewall_from_wafer_plane_deg": 63.0,
            "cell_um": [32.0, 20.0, 4.0],
            "mesh_xy_nm": 50,
            "mesh_z_nm": 25,
            "simulation_time_fs": 400,
            "completed_iterations": 5934,
            "auto_shutoff_target": 1e-6,
        },
        "routing": {"1310_nm": "bottom", "1550_nm": "top"},
        "results": rows,
        "comparison_note": (
            "BEI is a reduced 2D effective-index model. Lumerical values are full-3D "
            "TE0 mode-expansion results from the same binary mid-plane mask."
        ),
        "convergence_note": (
            "Both jobs completed the requested 400 fs maximum time. Their final residual-field "
            "auto-shutoff metrics remained above 1e-6; comparison to the preserved 10 nm "
            "narrowband pre-run changed total port transmission by less than 0.03 percentage point."
        ),
    }
    (results_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return payload


def summarize_edge_optimization(results_dir: Path, edge_dir: Path) -> dict:
    baseline = json.loads((edge_dir / "baseline_ports.json").read_text(encoding="utf-8"))
    bei = json.loads((edge_dir / "result.json").read_text(encoding="utf-8"))
    original = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))

    def mode_t(wl: int, port: str) -> float:
        with h5py.File(edge_dir / f"best_edge_3d_mode_{wl}nm.mat", "r") as handle:
            return float(handle[f"R_{port}"]["T_forward"][()].squeeze())

    rows = []
    for wl, desired, cross in [(1310, "bottom", "top"), (1550, "top", "bottom")]:
        b = baseline[str(wl)]
        o = next(x for x in original["results"] if x["wavelength_nm"] == wl)
        d3 = mode_t(wl, desired)
        c3 = mode_t(wl, cross)
        rows.append(
            {
                "wavelength_nm": wl,
                "desired_port": desired,
                "bei_baseline_desired": b[desired],
                "bei_baseline_cross": b[cross],
                "bei_optimized_desired": bei["ports"][str(wl)][desired],
                "bei_optimized_cross": bei["ports"][str(wl)][cross],
                "original_3d_desired": o["desired_te0"],
                "original_3d_cross": o["cross_te0"],
                "optimized_3d_desired": d3,
                "optimized_3d_cross": c3,
                "optimized_3d_er_db": float(10.0 * np.log10(d3 / c3)),
            }
        )

    report = {
        "status": "completed",
        "method": (
            "64-parameter bounded signed-distance edge optimization; Lumerical BEI FDTD; "
            "SPSA; paper-style soft-min margin FOM"
        ),
        "iterations": 20,
        "edge_shift_bound_nm": 20,
        "conservative_top_linewidth_lower_bound_nm": 164.82,
        "best_bei_fom": bei["fom"],
        "results": rows,
        "conclusion": (
            "BEI objective improved, but the manufacturability cleanup plus reduced-model "
            "mismatch lowers full-3D performance versus the original uncleaned design."
        ),
    }
    (edge_dir / "edge_optimization_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (edge_dir / "progress.json").write_text(
        json.dumps({"status": "completed", "iterations": 20, "best_fom": bei["fom"]}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    with (edge_dir / "edge_optimization_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("validation", "edge", "all"),
        default="validation",
        help="Summary mode to run.",
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--edge-dir", type=Path, default=DEFAULT_EDGE_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = {}
    if args.mode in ("validation", "all"):
        out["validation"] = summarize_validation(args.results_dir)
    if args.mode in ("edge", "all"):
        out["edge"] = summarize_edge_optimization(args.results_dir, args.edge_dir)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
