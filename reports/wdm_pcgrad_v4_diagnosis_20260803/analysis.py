#!/usr/bin/env python3
"""Reproduce the Aug. 3 WDM training diagnosis from saved CSV metrics."""

import csv
import json
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CURRENT = ROOT / (
    "logs/sim-guided/"
    "wdm_tfln_70_wdm_12x12_taper_if1p8_2p2_out1p0_img=64_tsr=100_"
    "class=0_eta=0.5_wdm_12x12_curriculum_pcgrad_v4_if1p8_2p2_"
    "finalxtalk1p5_ref0p2_hom0p25_tau0p005_eta0p5_res20_100step_"
    "20260729_230145"
)
OLD = ROOT / (
    "logs/sim-guided/"
    "wdm_tfln_70_wdm_out1p0_img=64_tsr=50_class=0_eta=1_"
    "pbs_geometry_out1p0_portlead0p5_wdm_1310top_1550bottom_linear_"
    "50step_full_20260714_1422"
)


def read_rows(path):
    with path.open(newline="") as handle:
        rows = []
        for raw in csv.DictReader(handle):
            row = {}
            for key, value in raw.items():
                try:
                    row[key] = float(value)
                except (TypeError, ValueError):
                    row[key] = value
            rows.append(row)
        return rows


def gradient_angle(short_norm, long_norm, cosine):
    """Angle between dF=g_short+g_long and the unit-balanced direction."""
    numerator = (short_norm + long_norm) * (1.0 + cosine)
    true_norm = math.sqrt(
        short_norm**2
        + long_norm**2
        + 2.0 * short_norm * long_norm * cosine
    )
    unit_norm = math.sqrt(2.0 + 2.0 * cosine)
    value = max(-1.0, min(1.0, numerator / (true_norm * unit_norm)))
    return math.degrees(math.acos(value))


current = read_rows(CURRENT / "intermediate_steps.csv")
gradient = read_rows(CURRENT / "wdm_gradient_diagnostics.csv")
modes = read_rows(CURRENT / "wdm_mode_mismatch_diagnostics.csv")
old = read_rows(OLD / "intermediate_steps.csv")

for row, mode in zip(current, modes):
    row["short_higher_mode"] = mode["wdm_short_higher_mode"]
    row["long_higher_mode"] = mode["wdm_long_higher_mode"]

latest = current[-1]
best_strict = max(current, key=lambda row: row["selection_fom"])
old_match = next(row for row in old if int(row["step"]) == 17)
angles = [
    gradient_angle(
        row["wdm_short_grad_norm"],
        row["wdm_long_grad_norm"],
        row["wdm_grad_cosine"],
    )
    for row in gradient
]
norm_ratios = [
    row["wdm_long_grad_norm"] / row["wdm_short_grad_norm"]
    for row in gradient
]

result = {
    "completed_steps": len(current),
    "latest_step": int(latest["step"]),
    "latest_fom": latest["fom"],
    "max_fom": max(row["fom"] for row in current),
    "best_strict_step": int(best_strict["step"]),
    "best_strict_margin": best_strict["selection_fom"],
    "latest_strict_margin": latest["selection_fom"],
    "throughput_share_of_fom": latest["wdm_throughput_bonus"] / latest["fom"],
    "long_share_of_desired_sum": latest["wdm_long_desired"]
    / (latest["wdm_short_desired"] + latest["wdm_long_desired"]),
    "negative_fom_transitions": sum(
        after["fom"] < before["fom"]
        for before, after in zip(current, current[1:])
    ),
    "negative_gradient_cosines": sum(
        row["wdm_grad_cosine"] < 0.0 for row in gradient
    ),
    "mean_gradient_cosine": statistics.mean(
        row["wdm_grad_cosine"] for row in gradient
    ),
    "median_long_short_gradient_norm_ratio": statistics.median(norm_ratios),
    "mean_objective_gradient_angle_deg": statistics.mean(angles),
    "max_objective_gradient_angle_deg": max(angles),
    "latest": latest,
    "old_progress_match_step17": old_match,
}

print(json.dumps(result, ensure_ascii=False, indent=2))
