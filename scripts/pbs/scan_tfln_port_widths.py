#!/usr/bin/env python3
"""Scan straight TFLN ridge-port modes and transmission versus waveguide width.

The cross-section is inherited from ``tfln_70_polarizer_dump``.  For every
width and polarization, the script identifies the first TE- or TM-dominant
eigenmode, reports its effective index/polarization fraction, and launches that
mode through a uniform straight waveguide.  Transmission is the forward modal
power at the output plane normalized by the forward modal power shortly after
the source plane.
"""

import argparse
import csv
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import meep as mp

from guided_diffusion.pbs_builder import (
    _mode_pol_fraction,
    build_stack_geometry,
    build_tapered_ridge_blocks,
    create_pbs_mediums,
    get_pbs_mode_parity,
    get_ridge_center_z,
    get_slab_center_z,
    select_pol_band,
)
from guided_diffusion.pbs_platform import get_pbs_platform_config


def _vec3(x=0.0, y=0.0, z=0.0):
    return mp.Vector3(float(x), float(y), float(z))


def make_scan_config(base, width, resolution, preserve_cell=False):
    """Build a uniform-reference configuration from a production platform.

    The default keeps the historical short port-scan cell.  ``preserve_cell``
    changes only the ridge width and FDTD resolution, retaining the production
    cell, PMLs, source, monitors, and monitor apertures.  That mode is intended
    for end-to-end normalization checks rather than inexpensive width scans.
    """
    tag = str(width).replace(".", "p")
    if preserve_cell:
        return replace(
            base,
            name=f"{base.name}_straight_reference_w{tag}",
            resolution=resolution,
            output_wg_width=width,
            output_top_wg_width_um=width,
            output_bottom_wg_width_um=width,
            input_wg_width=width,
            output_interface_width_um=width,
            output_top_interface_width_um=width,
            output_bottom_interface_width_um=width,
            output_taper_length_um=0.0,
            output_offset_y=0.0,
        )
    return replace(
        base,
        name=f"{base.name}_portscan_w{tag}",
        resolution=resolution,
        output_wg_width=width,
        input_wg_width=width,
        cell_size_x=10.0,
        cell_size_y=10.0,
        source_x=-2.5,
        monitor_x_in=-1.5,
        monitor_x_out=2.0,
        source_span_y=4.0,
        source_span_z=2.4,
        monitor_span_y_in=4.0,
        monitor_span_y_out=4.0,
        monitor_span_z=2.4,
    )


def build_uniform_sim(cfg, width, pol, source_width_fraction=None):
    fcen = 1.0 / cfg.wavelength_um
    core, top_cladding, bottom_cladding = create_pbs_mediums(mp, cfg, fcen)
    geometry = build_stack_geometry(mp, cfg, core, top_cladding, bottom_cladding)
    slab_width_y = float(cfg.slab_confinement_width_um or cfg.cell_size_y)
    geometry.append(
        mp.Block(
            center=_vec3(z=get_slab_center_z(cfg)),
            size=_vec3(cfg.cell_size_x, slab_width_y, cfg.slab_thickness_um),
            material=core,
        )
    )
    geometry.extend(
        build_tapered_ridge_blocks(
            mp,
            cfg,
            core,
            center_x=0.0,
            center_y=0.0,
            width=width,
            length=cfg.cell_size_x,
        )
    )

    sim = mp.Simulation(
        cell_size=_vec3(cfg.cell_size_x, cfg.cell_size_y, cfg.cell_size_z),
        boundary_layers=[
            mp.PML(cfg.pml_x or cfg.pml_thickness, direction=mp.X),
            mp.PML(cfg.pml_y or cfg.pml_thickness, direction=mp.Y),
            mp.PML(cfg.pml_z or cfg.pml_thickness, direction=mp.Z),
        ],
        geometry=geometry,
        sources=[],
        resolution=cfg.resolution,
        default_material=top_cladding,
        eps_averaging=True,
        subpixel_tol=1e-4,
    )

    parity = get_pbs_mode_parity(mp, cfg, pol)
    mode_volume = mp.Volume(
        center=_vec3(cfg.monitor_x_out, 0.0, 0.0),
        size=_vec3(0.0, cfg.monitor_span_y_out, cfg.monitor_span_z),
    )
    band = select_pol_band(mp, sim, cfg, fcen, mode_volume, pol, parity)
    mode = sim.get_eigenmode(
        fcen,
        mp.X,
        mode_volume,
        band,
        _vec3(cfg.kpoint_x, 0.0, 0.0),
        parity=parity,
    )
    pol_fraction = float(_mode_pol_fraction(mp, mode, cfg, mode_volume, pol, n_samples=15))
    neff = float(mode.k.x / fcen)

    sim.change_sources(
        [
            mp.EigenModeSource(
                src=mp.GaussianSource(
                    frequency=fcen,
                    fwidth=(
                        cfg.source_width
                        if source_width_fraction is None
                        else float(source_width_fraction)
                    ) * fcen,
                ),
                center=_vec3(cfg.source_x, 0.0, 0.0),
                size=_vec3(0.0, cfg.source_span_y, cfg.source_span_z),
                direction=mp.NO_DIRECTION,
                eig_kpoint=_vec3(cfg.kpoint_x, 0.0, 0.0),
                eig_band=band,
                eig_parity=parity,
                eig_match_freq=True,
            )
        ]
    )
    return sim, fcen, parity, band, neff, pol_fraction


def scan_one(
    base,
    width,
    wavelength_um,
    pol,
    resolution,
    run_time,
    modes_only=False,
    source_width_fraction=None,
    preserve_cell=False,
):
    try:
        mp.reset_meep()
    except AttributeError:
        pass
    cfg = make_scan_config(
        replace(base, wavelength_um=float(wavelength_um)),
        width,
        resolution,
        preserve_cell=preserve_cell,
    )
    sim, fcen, parity, band, neff, pol_fraction = build_uniform_sim(
        cfg, width, pol, source_width_fraction=source_width_fraction
    )

    cladding_index = float(cfg.cladding_index_ref or cfg.cladding_index)
    if modes_only:
        return {
            "wavelength_um": wavelength_um,
            "width_um": width,
            "polarization": pol,
            "band": band,
            "neff": neff,
            "cladding_index": cladding_index,
            "guided": neff > cladding_index,
            "polarization_fraction": pol_fraction,
            "input_modal_power": float("nan"),
            "input_backward_modal_power": float("nan"),
            "output_modal_power": float("nan"),
            "input_net_flux": float("nan"),
            "output_net_flux": float("nan"),
            "input_flux_over_forward_mode": float("nan"),
            "flux_transmission": float("nan"),
            "transmission": float("nan"),
            "insertion_loss_db": float("nan"),
        }

    in_region = mp.ModeRegion(
        center=_vec3(cfg.monitor_x_in, 0.0, 0.0),
        size=_vec3(0.0, cfg.monitor_span_y_in, cfg.monitor_span_z),
    )
    out_region = mp.ModeRegion(
        center=_vec3(cfg.monitor_x_out, 0.0, 0.0),
        size=_vec3(0.0, cfg.monitor_span_y_out, cfg.monitor_span_z),
    )
    in_monitor = sim.add_mode_monitor(fcen, 0.0, 1, in_region)
    out_monitor = sim.add_mode_monitor(fcen, 0.0, 1, out_region)
    flux_span_y = (
        cfg.cell_size_y - 2.0 * float(cfg.pml_y or cfg.pml_thickness) - 0.5
    )
    flux_span_z = (
        cfg.cell_size_z - 2.0 * float(cfg.pml_z or cfg.pml_thickness) - 0.5
    )
    in_flux_monitor = sim.add_flux(
        fcen,
        0.0,
        1,
        mp.FluxRegion(
            center=_vec3(cfg.monitor_x_in, 0.0, 0.0),
            size=_vec3(0.0, flux_span_y, flux_span_z),
        ),
    )
    out_flux_monitor = sim.add_flux(
        fcen,
        0.0,
        1,
        mp.FluxRegion(
            center=_vec3(cfg.monitor_x_out, 0.0, 0.0),
            size=_vec3(0.0, flux_span_y, flux_span_z),
        ),
    )

    print(
        f"[scan] width={width:.2f} um pol={pol} band={band} "
        f"neff={neff:.6f} fraction={pol_fraction:.4f}",
        flush=True,
    )
    sim.run(until_after_sources=run_time)

    kwargs = dict(eig_parity=parity, direction=mp.X)
    coeff_in = sim.get_eigenmode_coefficients(in_monitor, [band], **kwargs)
    coeff_out = sim.get_eigenmode_coefficients(out_monitor, [band], **kwargs)
    alpha_in = complex(coeff_in.alpha[0, 0, 0])
    alpha_in_backward = complex(coeff_in.alpha[0, 0, 1])
    alpha_out = complex(coeff_out.alpha[0, 0, 0])
    input_modal_power = abs(alpha_in) ** 2
    input_backward_modal_power = abs(alpha_in_backward) ** 2
    input_net_flux = float(mp.get_fluxes(in_flux_monitor)[0])
    output_net_flux = float(mp.get_fluxes(out_flux_monitor)[0])
    transmission = abs(alpha_out / (alpha_in + 1e-30)) ** 2
    guided = neff > cladding_index
    return {
        "wavelength_um": wavelength_um,
        "width_um": width,
        "polarization": pol,
        "band": band,
        "neff": neff,
        "cladding_index": cladding_index,
        "guided": guided,
        "polarization_fraction": pol_fraction,
        "input_modal_power": input_modal_power,
        "input_backward_modal_power": input_backward_modal_power,
        "output_modal_power": abs(alpha_out) ** 2,
        "input_net_flux": input_net_flux,
        "output_net_flux": output_net_flux,
        "input_flux_over_forward_mode": input_net_flux / (input_modal_power + 1e-30),
        "flux_transmission": output_net_flux / (input_net_flux + 1e-30),
        "transmission": transmission,
        "insertion_loss_db": -10.0 * np.log10(max(transmission, 1e-30)),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", default="tfln_70_polarizer_dump")
    parser.add_argument("--widths", nargs="+", type=float, default=[1.0, 1.2, 1.5, 2.0])
    parser.add_argument("--wavelengths", nargs="+", type=float, default=[1.55])
    parser.add_argument("--polarizations", nargs="+", choices=["TE", "TM"], default=["TE", "TM"])
    parser.add_argument("--resolution", type=int, default=21)
    parser.add_argument("--run-time", type=float, default=100.0)
    parser.add_argument("--source-width-fraction", type=float, default=None)
    parser.add_argument(
        "--preserve-cell",
        action="store_true",
        help=(
            "Keep the selected platform's production cell, PML, source, and "
            "monitor geometry; use this for an end-to-end straight-reference "
            "normalization check."
        ),
    )
    parser.add_argument("--modes-only", action="store_true")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    base = get_pbs_platform_config(args.platform)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for wavelength_um in args.wavelengths:
        for width in args.widths:
            for pol in args.polarizations:
                row = scan_one(
                    base, width, wavelength_um, pol, args.resolution, args.run_time,
                    modes_only=args.modes_only,
                    source_width_fraction=args.source_width_fraction,
                    preserve_cell=args.preserve_cell,
                )
                rows.append(row)
                print(
                    f"[result] wavelength={wavelength_um:.4f} um "
                    f"width={width:.2f} um pol={pol} "
                    f"guided={row['guided']} pol_fraction={row['polarization_fraction']:.4f} "
                    f"T={row['transmission']:.6f} IL={row['insertion_loss_db']:.4f} dB",
                    flush=True,
                )
                with output.open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
    print(f"[done] wrote {output}", flush=True)


if __name__ == "__main__":
    main()
