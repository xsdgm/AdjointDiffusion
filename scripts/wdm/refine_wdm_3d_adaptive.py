#!/usr/bin/env python3
"""Adaptive boundary-only continuation gated on a completed 3-D gradient check.

Geometric guards are sampled, non-worsening manufacturing diagnostics, NOT a
proof of a continuous two-pixel minimum linewidth. Subpixel phi/material_weights
are authoritative; the binary preview is not an equivalent simulation input.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
from scipy.ndimage import (binary_opening, distance_transform_edt, gaussian_filter,
                           label, zoom)
from scipy.spatial import cKDTree
from skimage.measure import find_contours

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.wdm.refine_wdm_3d_levelset import (
    TopLevelSet, evaluate, checkpoint, save_json, mp, b,
    get_pbs_platform_config, _load_structure,
)


def validate_gate(pilot, args, digest):
    config = json.loads((pilot / 'config.json').read_text())
    check = json.loads((pilot / 'gradient_check.json').read_text())
    ad, fd = check['adjoint'], check['central_difference']
    error = abs(ad - fd) / max(abs(ad), abs(fd), 1e-12)
    if (check.get('passed') is not True or not np.isfinite([ad, fd, error]).all()
            or ad * fd <= 0 or error >= .25):
        raise ValueError('Completed gradient check did not pass; refusing optimization')
    for key, value in [('structure_sha256', digest), ('platform', args.platform),
                       ('resolution', args.resolution), ('run_time', args.run_time)]:
        if config[key] != value:
            raise ValueError(f'Gradient check configuration mismatch: {key}')
    if config['objective'] != 'softmin(Tdesired - 0.5*Tcross), tau=0.03':
        raise ValueError('Gradient check objective mismatch')
    return check


def component_correspondence(old, new):
    """No component birth/death/split/merge (four-connected sampled pixels)."""
    lo, no = label(old)
    ln, nn = label(new)
    if no != nn:
        return False
    pairs = np.unique(np.stack([lo.ravel(), ln.ravel()], axis=1), axis=0)
    pairs = pairs[(pairs[:, 0] > 0) & (pairs[:, 1] > 0)]
    return (len(pairs) == no and len(np.unique(pairs[:, 0])) == no
            and len(np.unique(pairs[:, 1])) == nn)


class GeometryGuard:
    def __init__(self, mapping):
        self.mapping = mapping
        # Sample at 4x along each axis; do not claim this is a continuous DRC.
        self.initial = zoom(mapping.phi0, 4, order=1) > 0
        self.roi = zoom(mapping.allowed.astype(float), 4, order=0) > .5
        y, x = np.ogrid[-4:5, -4:5]
        self.disk = x*x + y*y <= 16  # diameter two native pixels
        self.budget = self.defects(self.initial)
        self.points0 = self.contours(mapping.phi0)
        self.tree0 = cKDTree(self.points0)

    def contours(self, phi):
        contours = find_contours(phi, 0)
        if not contours:
            raise ValueError('No boundary in level set')
        return np.concatenate(contours) * self.mapping.pitch

    def defects(self, solid):
        return [int(np.count_nonzero(phase & ~binary_opening(phase, self.disk)
                                     & self.roi)) for phase in (solid, ~solid)]

    def check(self, phi, limit_um):
        current = zoom(phi, 4, order=1) > 0
        defects = self.defects(current)
        topology_ok = (component_correspondence(self.initial, current)
                       and component_correspondence(~self.initial, ~current))
        points = self.contours(phi)
        displacement = float(max(self.tree0.query(points)[0].max(),
                                 cKDTree(points).query(self.points0)[0].max()))
        # Sparse contour samples give a conservative sampled-distance check.
        valid = (topology_ok and displacement <= limit_um + 1e-12
                 and all(n <= o for n, o in zip(defects, self.budget)))
        return valid, {'topology_preserved_sampled': bool(topology_ok),
                       'feature_defect_pixels_4x': defects,
                       'initial_feature_defect_pixels_4x': self.budget,
                       'sampled_boundary_distance_um': displacement}


def prepare_mapping(mapping):
    mapping.allowed = np.zeros_like(mapping.free)
    allowed = ~b.get_fixed_port_mask(mapping.cfg)
    allowed[:2, :] = allowed[-2:, :] = False
    allowed[:, :2] = allowed[:, -2:] = False
    mapping.allowed[mapping.core] = allowed


def update_band(mapping, phi):
    mapping.free = mapping.allowed & (np.abs(phi) <= 3)


def boundary_direction(mapping, phi, gradient):
    q = .5 + phi[:, :, None] + mapping.bias
    active = np.any((q >= 0) & (q <= 1), axis=2) & mapping.free
    if not active.any():
        raise ValueError('No active boundary')
    # Extend the normal velocity off the interface so the active band can move.
    indices = distance_transform_edt(~active, return_distances=False, return_indices=True)
    extended = gradient[tuple(indices)]
    velocity = gaussian_filter(extended, 1) * mapping.free
    scale = np.max(np.abs(velocity))
    if not np.isfinite(scale) or scale < 1e-15:
        raise ValueError('No usable boundary velocity')
    return velocity / scale


def load_resume(directory, mapping, guard, args, digest):
    cfg = json.loads((directory / 'config.json').read_text())
    for key in ['platform', 'resolution', 'run_time', 'max_displacement_nm', 'max_step_nm']:
        if cfg[key] != getattr(args, key):
            raise ValueError(f'Resume configuration mismatch: {key}')
    if cfg['structure_sha256'] != digest:
        raise ValueError('Resume initial structure mismatch')
    history = json.loads((directory / 'history.json').read_text())
    accepted = [r for r in history if r.get('accepted') is True]
    if not accepted:
        raise ValueError('No accepted checkpoint to resume')
    last = accepted[-1]
    iteration = int(last['iteration'])
    if [int(r['iteration']) for r in accepted] != list(range(1, iteration + 1)):
        raise ValueError('Non-contiguous accepted history')
    stem = directory / f'accepted_{iteration:02}'
    result = json.loads(stem.with_suffix('.json').read_text())
    with np.load(stem.with_suffix('.npz')) as data:
        phi = data['phi'].copy()
        np.testing.assert_array_equal(data['initial_phi'], mapping.phi0)
        np.testing.assert_allclose(data['material_weights'], mapping.weights(phi), atol=1e-12)
        np.testing.assert_allclose(data['score'], result['score'], atol=1e-12)
    if phi.shape != mapping.phi0.shape or not np.isfinite(phi).all():
        raise ValueError('Invalid checkpoint phi')
    np.testing.assert_array_equal(phi[~mapping.allowed], mapping.phi0[~mapping.allowed])
    if not guard.check(phi, args.max_displacement_nm / 1000)[0]:
        raise ValueError('Checkpoint failed geometry guard')
    np.testing.assert_allclose(last['score'], result['score'], atol=1e-12)
    step_nm = min(args.max_step_nm, float(last['step_nm']) * 1.25)
    # Discard only unaccepted trial history after the checkpoint; source files stay intact.
    history = history[:history.index(last) + 1]
    return phi, result, iteration, step_nm, history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot', required=True, type=Path)
    p.add_argument('--npz', required=True)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--platform', default='tfln_xcut_300_150_wdm_top12x12_128_1310_1550_63_3d')
    p.add_argument('--resolution', type=int, default=20)
    p.add_argument('--run-time', type=float, default=120)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--initial-step-nm', type=float, default=25)
    p.add_argument('--max-step-nm', type=float, default=40)
    p.add_argument('--max-displacement-nm', type=float, default=100)
    p.add_argument('--resume-dir', type=Path)
    p.add_argument('--validate-resume-only', action='store_true')
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    os.environ['RESOLUTION'] = str(args.resolution)
    structure, digest = _load_structure(Path(args.npz), 0)
    mapping = TopLevelSet(structure, get_pbs_platform_config(args.platform))
    prepare_mapping(mapping)
    update_band(mapping, mapping.phi0)
    guard = GeometryGuard(mapping)
    if args.self_test:
        assert guard.check(mapping.phi0, .1)[0]
        toy = np.zeros((20, 20), bool); toy[2:18, 9:11] = True
        broken = toy.copy(); broken[10, :] = False
        assert not component_correspondence(toy, broken)
        wider = toy.copy(); wider[2:18, 8:12] = True
        assert component_correspondence(toy, wider)
        phi = mapping.phi0.copy()
        before = mapping.free.copy()
        phi[mapping.allowed] += 1
        update_band(mapping, phi)
        assert np.any(before != mapping.free)
        velocity = boundary_direction(mapping, phi, np.ones_like(phi))
        assert np.all(velocity[~mapping.allowed] == 0)
        print('PASS baseline guard, split rejection, component match, moving band, frozen ports')
        print('Initial sampled solid/void feature-defect pixels:', guard.budget)
        return
    check = validate_gate(args.pilot, args, digest)
    resume = load_resume(args.resume_dir, mapping, guard, args, digest) if args.resume_dir else None
    if args.validate_resume_only:
        if resume is None:
            raise ValueError('--resume-dir is required')
        print('PASS resume checkpoint:', 'completed=', resume[2], 'next_step_nm=', resume[3])
        return
    existed = args.out.exists()
    mp.all_wait()
    if existed:
        raise FileExistsError('Output must be new')
    if mp.am_master():
        args.out.mkdir(parents=True)
    mp.all_wait()
    save_json(args.out / 'config.json', {**vars(args), 'out': str(args.out),
        'pilot': str(args.pilot), 'resume_dir': str(args.resume_dir) if args.resume_dir else None,
        'mpi_ranks': mp.count_processors(), 'structure_sha256': digest, 'gradient_check': check,
        'minimum_linewidth_guaranteed': False,
        'manufacturing_guard': '4x sampled solid/void opening defects may not increase from baseline; topology preserved',
        'initial_feature_defect_pixels_4x': guard.budget,
        'objective': 'softmin(Tdesired - 0.5*Tcross), tau=0.03'})
    try:
        phi = mapping.phi0.copy()
        step_nm = args.initial_step_nm
        history = []
        accepted_steps = 0
        if resume is not None:
            phi, resumed_result, accepted_steps, step_nm, history = resume
            checkpoint(args, 'resume_initial', phi, mapping, resumed_result)
            checkpoint(args, 'best', phi, mapping, resumed_result)
            save_json(args.out / 'history.json', history)
        first_iteration = accepted_steps + 1
        for it in range(first_iteration, args.steps + 1):
            update_band(mapping, phi)
            current, grad = evaluate(phi, mapping, structure, args, f'adjoint_{it:02}', True)
            if resume is not None and it == first_iteration:
                # Rank-count changes must reproduce the accepted forward metrics.
                for new, old in zip(current['channels'], resumed_result['channels']):
                    if any(abs(new[k] - old[k]) > .005 for k in ['desired', 'cross']):
                        raise ValueError('Resumed forward metrics differ by more than 0.5 percentage point')
            checkpoint(args, 'best', phi, mapping, current)
            direction = boundary_direction(mapping, phi, grad)
            # A filtered/extended direction must still be an ascent direction.
            if float(np.sum(direction * grad)) <= 0:
                direction = grad * mapping.free
                direction /= max(np.max(np.abs(direction)), 1e-15)
            accepted = False
            for trial in range(6):
                trial_nm = step_nm * .5 ** trial
                if trial_nm < 1:
                    break
                delta = np.clip(phi + trial_nm / (1000 * mapping.pitch) * direction
                                - mapping.phi0,
                                -args.max_displacement_nm / (1000 * mapping.pitch),
                                args.max_displacement_nm / (1000 * mapping.pitch))
                candidate = mapping.phi0 + delta
                valid, geometry = guard.check(candidate, args.max_displacement_nm / 1000)
                row = {'iteration': it, 'trial': trial, 'step_nm': trial_nm,
                       'geometry': geometry, 'accepted': False}
                if valid:
                    result, _ = evaluate(candidate, mapping, structure, args,
                                         f'iter_{it:02}_trial_{trial}', False)
                    gain = result['score'] - current['score']
                    ports_ok = all(n['desired'] >= o['desired'] - .005
                                   for n, o in zip(result['channels'], current['channels']))
                    row.update(score=result['score'], gain=gain, ports_ok=ports_ok)
                    if gain > 1e-6 and ports_ok:
                        phi = candidate
                        result['geometry'] = geometry
                        result['step_nm'] = trial_nm
                        checkpoint(args, f'accepted_{it:02}', phi, mapping, result)
                        checkpoint(args, 'best', phi, mapping, result)
                        accepted_steps += 1
                        accepted = row['accepted'] = True
                        step_nm = min(args.max_step_nm, trial_nm * 1.25)
                history.append(row)
                save_json(args.out / 'history.json', history)
                if accepted:
                    break
            if not accepted:
                save_json(args.out / 'status.json', {'status': 'stopped_no_safe_improvement',
                    'iteration': it, 'accepted_steps': accepted_steps})
                return
        save_json(args.out / 'status.json', {'status': 'completed', 'accepted_steps': accepted_steps})
    except Exception:
        save_json(args.out / 'status.json', {'status': 'failed', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
