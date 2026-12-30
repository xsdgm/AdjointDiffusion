#!/usr/bin/env python3
"""Small-displacement top-surface level-set pilot with full-3D adjoint checks.

The saved phi and material_weights, NOT the thresholded preview mask, define
the subpixel design. No hard minimum-linewidth guarantee is made. Existing
process geometry and its layer ordering are intentionally preserved.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    import meep as mp
    import meep.adjoint as mpa
except ImportError:
    mp = None
    mpa = None
from guided_diffusion import pbs_builder as b
from guided_diffusion.pbs_platform import get_pbs_platform_config


def _am_master():
    return True if mp is None else bool(mp.am_master())


def _all_wait():
    if mp is not None:
        mp.all_wait()


def _count_processors():
    return 1 if mp is None else int(mp.count_processors())


def _load_structure(path: Path, sample_index: int = 0):
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as data:
        key = "arr_0" if "arr_0" in data.files else data.files[0]
        raw = np.asarray(data[key], dtype=float)
    if raw.ndim == 4:
        raw = raw[sample_index, :, :, 0]
    raw = np.squeeze(raw)
    if raw.ndim != 2:
        raise ValueError(f"Expected 2D structure in {path}, got shape {raw.shape}")
    if raw.size and float(np.nanmax(raw)) > 1.0:
        raw = raw / 255.0
    return np.clip(raw, 0.0, 1.0), digest


def _load_levelset_input(path: Path, cfg, sample_index: int = 0):
    """Load either a 2-D mask or a pre-trimmed continuous level-set ``phi``."""
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as data:
        if "phi" in data.files:
            nx, ny, _ = b.get_sim_design_grid(cfg)
            m = b.get_design_flare_margin_px(cfg)
            phi = np.asarray(data["phi"], dtype=float)
            if phi.shape != (nx, ny):
                raise ValueError(
                    f"Expected phi shape {(nx, ny)} for platform '{cfg.name}', got {phi.shape}"
                )
            if not np.isfinite(phi).all():
                raise ValueError(f"Non-finite values in phi loaded from {path}")
            core = (slice(m, m + cfg.grid_nx), slice(m, m + cfg.grid_ny))
            structure = (phi[core] > 0.0).astype(float)
            return structure, digest, phi.copy()
    structure, digest = _load_structure(path, sample_index)
    return structure, digest, None


def save_json(path, value):
    if _am_master():
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(value, indent=2) + '\n')
        tmp.replace(path)


class TopLevelSet:
    def __init__(self, structure, cfg, initial_phi=None):
        self.cfg = cfg
        m = b.get_design_flare_margin_px(cfg)
        self.core = (slice(m, m + cfg.grid_nx), slice(m, m + cfg.grid_ny))
        nx, ny, nz = b.get_sim_design_grid(cfg)
        if initial_phi is not None:
            phi0 = np.asarray(initial_phi, dtype=float)
            if phi0.shape != (nx, ny):
                raise ValueError(
                    f"initial_phi shape {phi0.shape} does not match simulation grid {(nx, ny)}"
                )
            if not np.isfinite(phi0).all():
                raise ValueError("initial_phi contains non-finite values")
            self.phi0 = phi0.copy()
        else:
            padded = np.zeros((nx, ny))
            padded[self.core] = b.resize_structure_to_design_grid(structure, cfg)
            if m:
                b._bridge_fixed_ports_across_margin(padded, m, cfg)
            self.phi0 = b.signed_distance_field_px(padded > .5)
        self.free = np.zeros((nx, ny), dtype=bool)
        free = np.abs(self.phi0[self.core]) <= 2
        free &= ~b.get_fixed_port_mask(cfg)
        # Freeze the perimeter and port joins; do not move the design footprint.
        free[:2, :] = free[-2:, :] = False
        free[:, :2] = free[:, -2:] = False
        self.free[self.core] = free
        dx, dy = b.get_design_pixel_sizes_um(cfg)
        if cfg.simulation_dim != 3 or cfg.sidewall_reference_plane != 'top':
            raise ValueError('This pilot requires a top-referenced 3D platform')
        if not np.isclose(dx, dy):
            raise ValueError('Square process pixels required')
        self.pitch = dx
        # Align with pbs_builder._slanted_3d_weights_from_core: iz=0 is the wide
        # ridge bottom on the slab; iz=nz-1 is the physical top face (bias=0).
        if nz > 1:
            depth_from_top = cfg.design_region_thickness_um * (1.0 - np.arange(nz) / (nz - 1))
        else:
            depth_from_top = np.zeros(1, dtype=float)
        self.bias = depth_from_top * np.tan(np.deg2rad(cfg.sidewall_angle_deg)) / dx
        assert abs(self.bias[-1]) <= 1e-12, "Top-plane bias must be zero at iz=nz-1"
        assert np.all(np.diff(self.bias) <= 1e-12), "Sidewall must widen toward iz=0 bottom"

    def weights(self, phi):
        return np.clip(.5 + phi[:, :, None] + self.bias, 0, 1)

    def pullback(self, phi, gradient):
        q = .5 + phi[:, :, None] + self.bias
        derivative = ((q > 0) & (q < 1)).astype(float)
        # Symmetric derivative at the piecewise-linear ramp knots.
        derivative[(q == 0) | (q == 1)] = .5
        g = np.asarray(gradient).reshape(q.shape)
        return np.sum(g * derivative, axis=2) * self.free


def evaluate(phi, mapping, structure, args, label, need_gradient):
    if mp is None or mpa is None:
        raise RuntimeError('Meep and meep.adjoint are required to run 3D FDTD evaluation')
    import autograd.numpy as npa
    mp.verbosity(0)
    channels, gradients = [], []
    for wl, desired_name in [(1.31, 'bottom'), (1.55, 'top')]:
        t0 = time.perf_counter()
        save_json(args.out / 'status.json', {'status': 'running', 'phase': label,
                  'wavelength_um': wl, 'adjoint_requested': need_gradient})
        data = b.build_pbs_simulation(mp, mpa, structure, 'TE',
                    platform=args.platform, fcen=1 / wl, fwidth=.8 / wl)
        sim = data['sim']
        source, top, bottom = b.build_pbs_ports(mp, mpa, sim, mapping.cfg,
                                   data['parity'], 'TE', 1 / wl)
        desired, cross = (bottom, top) if desired_name == 'bottom' else (top, bottom)

        def objective(s, d, c):
            power = npa.abs(s) ** 2 + 1e-20
            return npa.sum((npa.abs(d) ** 2 - .5 * npa.abs(c) ** 2) / power)

        # stop_when_dft_decayed's limits are absolute simulation times, whereas
        # the audit's runtime is after the Gaussian pulse (cutoff=5).
        end_time = args.run_time + 10 / (.8 / wl)
        opt = mpa.OptimizationProblem(simulation=sim, objective_functions=objective,
                objective_arguments=[source, desired, cross],
                design_regions=[data['design_region']], frequencies=[1 / wl],
                minimum_run_time=end_time, maximum_run_time=end_time)
        value, gradient = opt([mapping.weights(phi).ravel()], need_gradient=need_gradient)
        s, d, c = [np.asarray(v).reshape(-1)[0] for v in opt.get_objective_arguments()]
        dt_s = float(time.perf_counter() - t0)
        channel = {'wavelength_um': wl, 'desired_port': desired_name,
                   'desired': float(abs(d / s) ** 2), 'cross': float(abs(c / s) ** 2),
                   'margin': float(np.real(np.asarray(value).reshape(-1)[0])),
                   'dt_s': dt_s}
        try:
            st = sim.fields.backend_stats
            channel['backend'] = str(sim.fields.backend_name())
            channel['fallback_steps'] = int(st.fallback_steps)
        except Exception:
            pass
        if not all(np.isfinite(channel[k]) for k in ['desired', 'cross', 'margin']):
            raise ValueError('Nonfinite forward result')
        channels.append(channel)
        if need_gradient:
            gradients.append(mapping.pullback(phi, gradient))
        if _am_master():
            print('[channel]', label, json.dumps(channel), flush=True)
        sim.reset_meep()
    margins = np.array([c['margin'] for c in channels])
    a = -margins / .03
    coeff = np.exp(a - a.max()); coeff /= coeff.sum()
    score = float(-.03 * (a.max() + np.log(np.exp(a - a.max()).sum())))
    grad = sum(w * g for w, g in zip(coeff, gradients)) if need_gradient else None
    if need_gradient and not np.isfinite(grad).all():
        raise ValueError('Nonfinite adjoint gradient')
    result = {'label': label, 'score': score, 'channels': channels}
    save_json(args.out / (label + '.json'), result)
    return result, grad


def checkpoint(args, name, phi, mapping, result):
    if _am_master():
        np.savez_compressed(args.out / (name + '.npz'), phi=phi,
            material_weights=mapping.weights(phi), initial_phi=mapping.phi0,
            free_mask=mapping.free, preview_top_mask=(phi[mapping.core] > 0),
            pitch_um=mapping.pitch, score=result['score'])
    save_json(args.out / (name + '.json'), result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--npz', required=True)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--platform', default='tfln_xcut_300_150_wdm_top12x12_128_1310_1550_63_3d')
    p.add_argument('--resolution', type=int, default=20)
    p.add_argument('--run-time', type=float, default=120)
    p.add_argument('--steps', type=int, default=3)
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    os.environ['RESOLUTION'] = str(args.resolution)
    cfg = get_pbs_platform_config(args.platform)
    structure, digest, initial_phi = _load_levelset_input(Path(args.npz), cfg, 0)
    mapping = TopLevelSet(structure, cfg, initial_phi=initial_phi)
    if args.self_test:
        rng = np.random.default_rng(17)
        direction = gaussian_filter(rng.normal(size=mapping.phi0.shape), 1) * mapping.free
        w0 = mapping.weights(mapping.phi0)
        if w0.shape[2] > 1 and cfg.sidewall_angle_deg > 0:
            assert w0[:, :, 0].sum() > w0[:, :, -1].sum(), "Bottom slice must be wider than top slice"
        assert abs(mapping.bias[-1]) <= 1e-12
        g = rng.normal(size=w0.shape)
        h = 1e-6
        fd = np.sum(g * (mapping.weights(mapping.phi0 + h * direction)
                         - mapping.weights(mapping.phi0 - h * direction))) / (2 * h)
        ad = np.sum(mapping.pullback(mapping.phi0, g) * direction)
        np.testing.assert_allclose(ad, fd, rtol=1e-6, atol=1e-6)
        fixed_core = b.get_fixed_port_mask(cfg)
        assert not np.any(mapping.free[mapping.core] & fixed_core)
        assert not np.any(mapping.free[mapping.core][:2, :])
        assert not np.any(mapping.free[mapping.core][-2:, :])
        assert not np.any(mapping.free[mapping.core][:, :2])
        assert not np.any(mapping.free[mapping.core][:, -2:])
        print('PASS: sidewall z-order, process-map derivative, fixed ports/perimeter',
              'initialized_from_phi=', initial_phi is not None,
              'active_pixels=', int(mapping.free.sum()),
              'pitch_um=', mapping.pitch,
              'sidewall_from_horizontal_deg=', 90.0 - cfg.sidewall_angle_deg)
        return
    existed = args.out.exists()
    _all_wait()
    if existed:
        raise FileExistsError('Use a fresh output directory to preserve previous runs')
    if _am_master():
        args.out.mkdir(parents=True)
    _all_wait()
    save_json(args.out / 'config.json', {**vars(args), 'out': str(args.out),
              'structure_sha256': digest, 'step_px': .1, 'max_total_shift_px': .25,
              'sidewall_angle_deg': float(cfg.sidewall_angle_deg),
              'sidewall_from_horizontal_deg': float(90.0 - cfg.sidewall_angle_deg),
              'initialized_from_phi': initial_phi is not None,
              'minimum_linewidth_guaranteed': False,
              'objective': 'softmin(Tdesired - 0.5*Tcross), tau=0.03'})
    try:
        phi = mapping.phi0.copy()
        current, grad = evaluate(phi, mapping, structure, args, 'baseline', True)
        checkpoint(args, 'best', phi, mapping, current)
        direction = gaussian_filter(grad, 1) * mapping.free
        scale = np.max(np.abs(direction))
        if not scale > 1e-15:
            raise ValueError('No usable boundary gradient')
        direction /= scale
        h = .01
        plus, _ = evaluate(phi + h * direction, mapping, structure, args, 'check_plus', False)
        minus, _ = evaluate(phi - h * direction, mapping, structure, args, 'check_minus', False)
        fd = (plus['score'] - minus['score']) / (2 * h)
        ad = float(np.sum(grad * direction))
        error = abs(fd - ad) / max(abs(fd), abs(ad), 1e-12)
        passed = bool(fd * ad > 0 and error < .25)
        save_json(args.out / 'gradient_check.json', {'adjoint': ad, 'central_difference': fd,
            'relative_error': error, 'passed': passed, 'step_px': h})
        if not passed:
            save_json(args.out / 'status.json', {'status': 'stopped_gradient_check_failed',
                'relative_error': error, 'note': 'Original design retained; no updates accepted'})
            return
        for it in range(1, args.steps + 1):
            if it > 1:
                current, grad = evaluate(phi, mapping, structure, args, f'adjoint_{it}', True)
            direction = gaussian_filter(grad, 1) * mapping.free
            direction /= max(np.max(np.abs(direction)), 1e-15)
            accepted = False
            for trial, step in enumerate([.1, .05, .025]):
                candidate = mapping.phi0 + np.clip(phi + step * direction - mapping.phi0, -.25, .25)
                result, _ = evaluate(candidate, mapping, structure, args, f'iter_{it}_trial_{trial}', False)
                guard = all(n['desired'] >= o['desired'] - .005
                            for n, o in zip(result['channels'], current['channels']))
                if result['score'] > current['score'] + 1e-6 and guard:
                    phi, current = candidate, result
                    checkpoint(args, f'accepted_{it}', phi, mapping, current)
                    checkpoint(args, 'best', phi, mapping, current)
                    accepted = True
                    break
            if not accepted:
                save_json(args.out / 'status.json', {'status': 'stopped_no_improvement', 'iteration': it})
                return
        save_json(args.out / 'status.json', {'status': 'completed', 'accepted_steps': args.steps})
    except Exception:
        save_json(args.out / 'status.json', {'status': 'failed', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
