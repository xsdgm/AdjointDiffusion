"""Small, testable helpers for simulation-guided diffusion."""

import os
from pathlib import Path

import torch as th


# v2 includes the configured output higher-mode penalty in each wavelength
# margin. Scores from v1 are not comparable and must not be reused as the best
# selection baseline after enabling mode-mismatch guidance.
WDM_SELECTION_METRIC = (
    os.environ.get("WDM_SELECTION_METRIC", "wdm_worst_margin_hom_v2").strip()
    or "wdm_worst_margin_hom_v2"
)

PBS_SELECTION_METRIC = (
    os.environ.get("PBS_SELECTION_METRIC", "pbs_worst_margin_v1").strip()
    or "pbs_worst_margin_v1"
)


def selection_metric_for_sim_type(sim_type):
    """Return the versioned best-structure metric for a simulation type."""
    if sim_type == "wdm":
        return WDM_SELECTION_METRIC
    if sim_type == "pbs":
        return PBS_SELECTION_METRIC
    return None


def wdm_worst_margin(short_margin, long_margin):
    """Score a WDM candidate by its weaker wavelength margin."""
    return min(float(short_margin), float(long_margin))


def pbs_worst_margin(te_margin, tm_margin):
    """Score a PBS candidate by its weaker polarization margin."""
    return min(float(te_margin), float(tm_margin))


def exact_vjp(outputs, inputs, cotangent):
    """Compute cotangent @ d(outputs)/d(inputs) without materializing a Jacobian."""
    if outputs.shape != cotangent.shape:
        raise ValueError(
            f"cotangent shape {tuple(cotangent.shape)} does not match "
            f"output shape {tuple(outputs.shape)}"
        )
    return th.autograd.grad(
        outputs=outputs,
        inputs=inputs,
        grad_outputs=cotangent,
        retain_graph=False,
        create_graph=False,
    )[0]


def legacy_wdm_margin_from_meta(meta_path):
    """Recover the saved structure's strict score from a legacy metadata file."""
    path = Path(meta_path)
    if not path.is_file():
        return None

    values = {}
    try:
        for line in path.read_text().splitlines():
            key, separator, value = line.partition("=")
            if separator:
                values[key.strip()] = value.strip()
        return wdm_worst_margin(
            values["wdm_short_fom"], values["wdm_long_fom"]
        )
    except (KeyError, TypeError, ValueError, OSError):
        return None
