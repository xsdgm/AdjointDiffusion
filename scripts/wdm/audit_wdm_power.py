#!/usr/bin/env python3
"""Audit where power leaves a 3-D TFLN WDM design.

The training objective measures one eigenmode at each output.  This script adds
three independent views of the same field:

* full transverse flux before the taper, after the taper, and at the output;
* local top/bottom flux and a multi-band eigenmode decomposition;
* outward flux through y/z side surfaces around the device.

Together these distinguish design-region loss, taper loss, conversion to other
guided modes, lateral slab leakage, and vertical radiation.  All reported
fractions use the forward selected input-mode power as their primary
normalization; full-plane ratios are also reported relative to the net input
flux so power-flow comparisons do not depend on mode normalization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import meep as mp
import meep.adjoint as mpa

from guided_diffusion.pbs_builder import (
    _mode_pol_fraction,
    build_pbs_simulation,
    get_design_size_xy_um,
    get_monitor_volume,
    get_pbs_dominant_component,
    get_transverse_port_layout,
    select_pol_band,
)
from guided_diffusion.pbs_platform import get_pbs_platform_config


def _vec3(x=0.0, y=0.0, z=0.0):
    return mp.Vector3(float(x), float(y), float(z))


def _finite_float(value):
    value = float(np.real(value))
    return value if np.isfinite(value) else None


def _load_structure(path: Path, sample_index: int):
    with np.load(path) as data:
        key = "arr_0" if "arr_0" in data.files else data.files[0]
        raw = np.asarray(data[key])
    if raw.ndim >= 4:
        raw = raw[sample_index, :, :, 0]
    elif raw.ndim == 3:
        raw = raw[sample_index]
    raw = np.squeeze(raw)
    struct = raw.astype(np.float64)
    if np.issubdtype(raw.dtype, np.integer) or np.nanmax(struct) > 1.0:
        struct /= 255.0
    struct = np.clip(np.nan_to_num(struct, nan=0.5), 0.0, 1.0)
    digest = hashlib.sha256(np.ascontiguousarray(struct).tobytes()).hexdigest()
    return struct, digest


def _flux_value(monitor):
    return float(np.asarray(mp.get_fluxes(monitor), dtype=float)[0])


def _add_flux(sim, fcen, center, size, weight=1.0):
    return sim.add_flux(
        fcen,
        0.0,
        1,
        mp.FluxRegion(center=center, size=size, weight=float(weight)),
    )


def _safe_ratio(numerator, denominator):
    if abs(float(denominator)) < 1e-30:
        return None
    return _finite_float(float(numerator) / float(denominator))


def _mode_metadata(sim, cfg, fcen, volume, pol, parity, bands):
    metadata = []
    for band in bands:
        row = {"band": int(band)}
        try:
            mode = sim.get_eigenmode(
                fcen,
                mp.X,
                volume,
                int(band),
                _vec3(cfg.kpoint_x, 0.0, 0.0),
                parity=parity,
            )
            row.update(
                {
                    "neff": _finite_float(mode.k.x / fcen),
                    "polarization_fraction": _finite_float(
                        _mode_pol_fraction(
                            mp, mode, cfg, volume, pol, n_samples=11
                        )
                    ),
                }
            )
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        metadata.append(row)
    return metadata


def _coefficients(sim, monitor, bands, parity, input_forward_power):
    coeff = sim.get_eigenmode_coefficients(
        monitor,
        bands,
        eig_parity=parity,
        direction=mp.X,
    )
    alpha = np.asarray(coeff.alpha)
    rows = []
    for idx, band in enumerate(bands):
        forward = float(abs(complex(alpha[idx, 0, 0])) ** 2)
        backward = float(abs(complex(alpha[idx, 0, 1])) ** 2)
        rows.append(
            {
                "band": int(band),
                "forward_power": forward,
                "backward_power": backward,
                "forward_over_input_mode": _safe_ratio(
                    forward, input_forward_power
                ),
                "backward_over_input_mode": _safe_ratio(
                    backward, input_forward_power
                ),
            }
        )
    return rows


def audit_one(
    struct,
    cfg,
    wavelength_um,
    pol,
    max_bands,
    source_width_fraction,
    maximum_run_time,
    decay_tolerance,
    intermediate_mode_decomposition,
    include_mode_metadata,
):
    try:
        mp.reset_meep()
    except AttributeError:
        pass

    fcen = 1.0 / float(wavelength_um)
    sim_data = build_pbs_simulation(
        mp,
        mpa,
        struct,
        pol,
        platform=cfg.name,
        fcen=fcen,
        fwidth=float(source_width_fraction) * fcen,
    )
    sim = sim_data["sim"]
    parity = sim_data["parity"]
    layout = get_transverse_port_layout(cfg)
    design_size_x, _ = get_design_size_xy_um(cfg)
    taper_start = 0.5 * design_size_x
    taper_end = taper_start + float(cfg.output_taper_length_um)
    plane_x = {
        "input": float(cfg.monitor_x_in),
        "pre_taper": taper_start - 0.25,
        "post_taper": taper_end + 0.25,
        "output": float(cfg.monitor_x_out),
    }

    # Stay clear of PML interfaces and leave a small guard band at the edges.
    y_half = 0.5 * cfg.cell_size_y - float(cfg.pml_y or cfg.pml_thickness) - 0.25
    z_half = 0.5 * cfg.cell_size_z - float(cfg.pml_z or cfg.pml_thickness) - 0.25
    y_span = 2.0 * y_half
    z_span = 2.0 * z_half
    box_x0 = plane_x["input"]
    box_x1 = plane_x["output"]
    box_x_span = box_x1 - box_x0
    box_x_center = 0.5 * (box_x0 + box_x1)

    full_flux = {}
    local_flux = {}
    for label, x in plane_x.items():
        full_flux[label] = _add_flux(
            sim, fcen, _vec3(x, 0.0, 0.0), _vec3(0.0, y_span, z_span)
        )
        if label != "input":
            local_flux[label] = {}
            for port, sign in (("top", 1.0), ("bottom", -1.0)):
                local_flux[label][port] = _add_flux(
                    sim,
                    fcen,
                    _vec3(x, sign * layout["output_center_y"], 0.0),
                    _vec3(0.0, 2.2, z_span),
                )

    side_flux = {
        "y_plus": _add_flux(
            sim,
            fcen,
            _vec3(box_x_center, y_half, 0.0),
            _vec3(box_x_span, 0.0, z_span),
            weight=1.0,
        ),
        "y_minus": _add_flux(
            sim,
            fcen,
            _vec3(box_x_center, -y_half, 0.0),
            _vec3(box_x_span, 0.0, z_span),
            weight=-1.0,
        ),
        "z_plus": _add_flux(
            sim,
            fcen,
            _vec3(box_x_center, 0.0, z_half),
            _vec3(box_x_span, y_span, 0.0),
            weight=1.0,
        ),
        "z_minus": _add_flux(
            sim,
            fcen,
            _vec3(box_x_center, 0.0, -z_half),
            _vec3(box_x_span, y_span, 0.0),
            weight=-1.0,
        ),
    }

    input_volume = get_monitor_volume(
        mp,
        cfg,
        plane_x["input"],
        layout["input_center_y"],
        layout["input_monitor_span_y"],
    )
    input_band = select_pol_band(
        mp, sim, cfg, fcen, input_volume, pol, parity
    )
    input_mode_monitor = sim.add_mode_monitor(
        fcen,
        0.0,
        1,
        mp.ModeRegion(volume=input_volume),
    )

    mode_monitors = {}
    mode_volumes = {}
    mode_selected_bands = {}
    # Resolve the exact output apertures first: select_pol_band caches by plane
    # location, so this preserves an exact reproduction of the production FOM.
    for port, sign, span_key in (
        ("top", 1.0, "output_top_monitor_span_y"),
        ("bottom", -1.0, "output_bottom_monitor_span_y"),
    ):
        key = f"output_{port}_production"
        volume = get_monitor_volume(
            mp,
            cfg,
            plane_x["output"],
            sign * layout["output_center_y"],
            layout[span_key],
        )
        mode_volumes[key] = volume
        mode_selected_bands[key] = select_pol_band(
            mp, sim, cfg, fcen, volume, pol, parity
        )
        mode_monitors[key] = sim.add_mode_monitor(
            fcen, 0.0, 1, mp.ModeRegion(volume=volume)
        )

    # Output-wide monitors expose higher-order/slab content.  Intermediate
    # mode monitors are optional because they noticeably increase FDTD cost;
    # full-plane flux at those locations is always retained.
    mode_labels = ["output"]
    if intermediate_mode_decomposition:
        mode_labels = ["pre_taper", "post_taper", "output"]
    for label in mode_labels:
        x = plane_x[label]
        for port, sign in (("top", 1.0), ("bottom", -1.0)):
            key = f"{label}_{port}_wide"
            volume = get_monitor_volume(
                mp,
                cfg,
                x,
                sign * layout["output_center_y"],
                2.2,
            )
            mode_volumes[key] = volume
            mode_selected_bands[key] = select_pol_band(
                mp, sim, cfg, fcen, volume, pol, parity
            )
            mode_monitors[key] = sim.add_mode_monitor(
                fcen, 0.0, 1, mp.ModeRegion(volume=volume)
            )

    print(
        f"[audit] wavelength={wavelength_um:.4f} um pol={pol} "
        f"input_band={input_band}; running FDTD",
        flush=True,
    )
    # A broad Gaussian pulse can make stop_when_dft_decayed report convergence
    # immediately at source shutoff, before the wave has crossed this 18 um
    # cell.  A fixed post-source propagation window is unambiguous and ensures
    # that the output and side monitors see the complete pulse.
    sim.run(until_after_sources=float(maximum_run_time))

    input_coeff = sim.get_eigenmode_coefficients(
        input_mode_monitor,
        [input_band],
        eig_parity=parity,
        direction=mp.X,
    )
    input_alpha = np.asarray(input_coeff.alpha)
    input_forward_power = float(abs(complex(input_alpha[0, 0, 0])) ** 2)
    input_backward_power = float(abs(complex(input_alpha[0, 0, 1])) ** 2)

    full_values = {key: _flux_value(value) for key, value in full_flux.items()}
    local_values = {
        label: {port: _flux_value(mon) for port, mon in ports.items()}
        for label, ports in local_flux.items()
    }
    side_values = {key: _flux_value(value) for key, value in side_flux.items()}
    net_input_flux = full_values["input"]
    side_total = sum(side_values.values())
    closed_outward = (
        -net_input_flux + full_values["output"] + side_total
    )

    bands = list(range(1, int(max_bands) + 1))
    mode_results = {}
    for key, monitor in mode_monitors.items():
        mode_results[key] = {
            "selected_band": int(mode_selected_bands[key]),
            "modes": _coefficients(
                sim, monitor, bands, parity, input_forward_power
            ),
            "mode_metadata": (
                _mode_metadata(
                    sim,
                    cfg,
                    fcen,
                    mode_volumes[key],
                    pol,
                    parity,
                    bands,
                )
                if include_mode_metadata
                else []
            ),
        }
        selected_band = mode_results[key]["selected_band"]
        selected = next(
            row for row in mode_results[key]["modes"]
            if row["band"] == selected_band
        )
        mode_results[key]["selected_forward_over_input_mode"] = selected[
            "forward_over_input_mode"
        ]
        mode_results[key]["sum_forward_over_input_mode"] = _finite_float(
            sum(
                row["forward_over_input_mode"] or 0.0
                for row in mode_results[key]["modes"]
            )
        )

    short_port = str(getattr(cfg, "wdm_short_output_port", "top")).lower()
    if short_port not in {"top", "bottom"}:
        raise ValueError(
            f"Unsupported wdm_short_output_port={short_port!r} for '{cfg.name}'."
        )
    long_port = "bottom" if short_port == "top" else "top"
    split_wavelength = 0.5 * sum(cfg.objective_wavelengths_um[:2])
    desired_port = short_port if wavelength_um < split_wavelength else long_port
    cross_port = "bottom" if desired_port == "top" else "top"
    desired_key = f"output_{desired_port}_production"
    cross_key = f"output_{cross_port}_production"

    result = {
        "wavelength_um": float(wavelength_um),
        "polarization": pol,
        "input": {
            "selected_band": int(input_band),
            "forward_mode_power": input_forward_power,
            "backward_mode_power": input_backward_power,
            "selected_mode_reflection": _safe_ratio(
                input_backward_power, input_forward_power
            ),
            "net_full_plane_flux": net_input_flux,
            "net_full_plane_over_forward_mode": _safe_ratio(
                net_input_flux, input_forward_power
            ),
        },
        "plane_x_um": plane_x,
        "full_plane_flux": {
            key: {
                "raw": value,
                "over_input_mode": _safe_ratio(value, input_forward_power),
                "over_net_input_flux": _safe_ratio(value, net_input_flux),
            }
            for key, value in full_values.items()
        },
        "local_port_flux": {
            label: {
                port: {
                    "raw": value,
                    "over_input_mode": _safe_ratio(value, input_forward_power),
                    "over_net_input_flux": _safe_ratio(value, net_input_flux),
                }
                for port, value in ports.items()
            }
            for label, ports in local_values.items()
        },
        "outward_side_flux": {
            **{
                key: {
                    "raw": value,
                    "over_input_mode": _safe_ratio(value, input_forward_power),
                }
                for key, value in side_values.items()
            },
            "total": {
                "raw": side_total,
                "over_input_mode": _safe_ratio(
                    side_total, input_forward_power
                ),
            },
        },
        "power_closure": {
            "outward_sum_raw": closed_outward,
            "outward_sum_over_input_mode": _safe_ratio(
                closed_outward, input_forward_power
            ),
            "note": (
                "A small value is expected after DFT convergence; material "
                "absorption inside the box appears as a negative outward sum."
            ),
        },
        "segment_change_over_net_input_flux": {
            "design_to_pre_taper": _safe_ratio(
                net_input_flux - full_values["pre_taper"], net_input_flux
            ),
            "taper": _safe_ratio(
                full_values["pre_taper"] - full_values["post_taper"],
                net_input_flux,
            ),
            "post_taper_lead": _safe_ratio(
                full_values["post_taper"] - full_values["output"],
                net_input_flux,
            ),
        },
        "mode_decomposition": mode_results,
        "production_aperture_summary": {
            "desired_port": desired_port,
            "desired_selected_mode_transmission": mode_results[desired_key][
                "selected_forward_over_input_mode"
            ],
            "cross_selected_mode_transmission": mode_results[cross_key][
                "selected_forward_over_input_mode"
            ],
            "desired_wide_multiband_sum": mode_results[
                f"output_{desired_port}_wide"
            ]["sum_forward_over_input_mode"],
            "cross_wide_multiband_sum": mode_results[
                f"output_{cross_port}_wide"
            ]["sum_forward_over_input_mode"],
        },
    }
    sim.reset_meep()
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", required=True)
    parser.add_argument(
        "--platform",
        default="tfln_70_wdm_6x6_taper_if1p25_1p45_out1p0",
    )
    parser.add_argument("--wavelengths", nargs="+", type=float, default=[1.31, 1.55])
    parser.add_argument("--polarization", choices=["TE", "TM"], default="TE")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=20)
    parser.add_argument("--max-bands", type=int, default=4)
    parser.add_argument(
        "--source-width-fraction",
        type=float,
        default=0.8,
        help=(
            "Gaussian source fwidth/fcen. A broad pulse shortens a single-"
            "frequency diagnostic without changing the frequency-domain ratio."
        ),
    )
    parser.add_argument("--maximum-run-time", type=float, default=60.0)
    parser.add_argument("--decay-tolerance", type=float, default=1e-6)
    parser.add_argument(
        "--intermediate-mode-decomposition",
        action="store_true",
        help="Also decompose modes before and after the taper (slower).",
    )
    parser.add_argument(
        "--include-mode-metadata",
        action="store_true",
        help="Re-solve neff/polarization metadata for every monitored band.",
    )
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    mp.verbosity(1)
    os.environ["RESOLUTION"] = str(args.resolution)
    npz_path = Path(args.npz).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = get_pbs_platform_config(args.platform)
    struct, digest = _load_structure(npz_path, args.sample_index)
    source_shape = tuple(struct.shape)
    # Rectangular diffusion checkpoints are stored as model HxW, whereas the
    # Meep design grid is x-by-y.  Production sampling performs this transpose
    # at the simulator boundary; fixed-structure audits must do the same.
    if bool(getattr(cfg, "model_image_transpose", False)):
        model_shape = (int(cfg.grid_ny), int(cfg.grid_nx))
        simulation_shape = (int(cfg.grid_nx), int(cfg.grid_ny))
        if tuple(struct.shape) == model_shape:
            struct = np.ascontiguousarray(struct.T)
        elif tuple(struct.shape) != simulation_shape:
            raise ValueError(
                f"Structure shape {struct.shape} matches neither model HxW "
                f"{model_shape} nor Meep x-by-y {simulation_shape}."
            )
        digest = hashlib.sha256(struct.tobytes()).hexdigest()

    report = {
        "structure_path": str(npz_path),
        "structure_sha256": digest,
        "source_structure_shape": list(source_shape),
        "structure_shape": list(struct.shape),
        "platform": cfg.name,
        "sidewall_mapping": "shared_density_morphology_v3",
        "sidewall_reference_plane": cfg.sidewall_reference_plane,
        "sidewall_angle_from_vertical_deg": cfg.sidewall_angle_deg,
        "resolution": int(args.resolution),
        "max_bands": int(args.max_bands),
        "source_width_fraction": float(args.source_width_fraction),
        "post_source_run_time": float(args.maximum_run_time),
        "intermediate_mode_decomposition": bool(
            args.intermediate_mode_decomposition
        ),
        "channels": [],
    }
    print(
        f"[audit] frozen structure sha256={digest[:16]} shape={struct.shape}",
        flush=True,
    )
    for wavelength_um in args.wavelengths:
        channel = audit_one(
            struct,
            cfg,
            wavelength_um,
            args.polarization,
            args.max_bands,
            args.source_width_fraction,
            args.maximum_run_time,
            args.decay_tolerance,
            args.intermediate_mode_decomposition,
            args.include_mode_metadata,
        )
        report["channels"].append(channel)
        if mp.am_master():
            output_path.write_text(json.dumps(report, indent=2) + "\n")
        summary = channel["production_aperture_summary"]
        changes = channel["segment_change_over_net_input_flux"]
        side = channel["outward_side_flux"]
        print(
            f"[result] wavelength={wavelength_um:.4f} "
            f"Tdesired={summary['desired_selected_mode_transmission']:.6f} "
            f"Tcross={summary['cross_selected_mode_transmission']:.6f} "
            f"design_change={changes['design_to_pre_taper']:.6f} "
            f"taper_change={changes['taper']:.6f} "
            f"side_y={(side['y_plus']['over_input_mode'] + side['y_minus']['over_input_mode']):.6f} "
            f"side_z={(side['z_plus']['over_input_mode'] + side['z_minus']['over_input_mode']):.6f}",
            flush=True,
        )
    print(f"[done] wrote {output_path}", flush=True)


if __name__ == "__main__":
    main()
