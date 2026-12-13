#!/usr/bin/env python3
"""Extract TE0 transmission metrics from Lumerical v7.3 MAT result files."""

import csv
import json
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parent
BEI = {
    1310: {"desired": 0.6241447375413626, "cross": 0.06608048692769268},
    1550: {"desired": 0.6215298375347773, "cross": 0.045884776510201376},
}
END_AUTO_SHUTOFF = {1310: 8.89175e-5, 1550: 3.13578e-5}


def scalar(group, key):
    return float(np.asarray(group[key][()]).squeeze())


rows = []
for wavelength_nm in (1310, 1550):
    with h5py.File(ROOT / f"mode_results_{wavelength_nm}nm.mat", "r") as data:
        top_te0 = scalar(data["R_top"], "T_forward")
        bottom_te0 = scalar(data["R_bottom"], "T_forward")
        top_total = scalar(data["R_top"], "T_total")
        bottom_total = scalar(data["R_bottom"], "T_total")
        sampled_nm = 1e9 * scalar(data["R_top"], "lambda")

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
            "bei_desired": BEI[wavelength_nm]["desired"],
            "bei_cross": BEI[wavelength_nm]["cross"],
            "desired_difference_percentage_points": 100
            * (desired - BEI[wavelength_nm]["desired"]),
            "cross_difference_percentage_points": 100
            * (cross - BEI[wavelength_nm]["cross"]),
            "end_auto_shutoff": END_AUTO_SHUTOFF[wavelength_nm],
        }
    )

with open(ROOT / "summary.csv", "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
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
with open(ROOT / "summary.json", "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, ensure_ascii=False)

print(json.dumps(payload["results"], indent=2))
