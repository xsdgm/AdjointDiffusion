#!/usr/bin/env python3
"""Adaptive boundary-only continuation gated on a completed 3-D gradient check.

Geometric guards are sampled, non-worsening manufacturing diagnostics, NOT a
proof of a continuous two-pixel minimum linewidth. Subpixel phi/material_weights
are authoritative; the binary preview is not an equivalent simulation input.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import traceback

import numpy as np
from scipy.ndimage import (binary_dilation, binary_opening, distance_transform_edt,
                           gaussian_filter, label, zoom)
from scipy.spatial import cKDTree
try:
    from skimage.measure import find_contours
except ImportError:
    find_contours = None

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.wdm.refine_wdm_3d_levelset import (
    TopLevelSet, evaluate, checkpoint, save_json, _all_wait, _am_master,
    _count_processors, b, get_pbs_platform_config, _load_levelset_input,
)


def _make_disk(radius_px):
    k = int(math.ceil(radius_px))
    y, x = np.ogrid[-k:k + 1, -k:k + 1]
    return (x * x + y * y) <= (radius_px * radius_px + 1e-12)


def _find_zero_contours(phi):
    arr = np.asarray(phi, dtype=float)
    if find_contours is not None:
        contours = find_contours(arr, 0.0)
        return np.concatenate(contours) if contours else np.empty((0, 2), dtype=float)
    import contourpy
    cg = contourpy.contour_generator(z=arr)
    lines = cg.lines(0.0)
    if not lines:
        return np.empty((0, 2), dtype=float)
    return np.concatenate([line[:, ::-1] for line in lines])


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


def _count_large_clusters(def_mask, min_size=64):
    lbl, n = label(def_mask)
    if n == 0:
        return 0
    sizes = np.bincount(lbl.ravel())[1:]
    return int(np.sum(sizes >= int(min_size)))


class GeometryGuard:
    def __init__(self, mapping, min_line_nm=None, min_gap_nm=None, upsample=4,
                 strict_zero_drc=False, retention_drop_tol_pct=0.0):
        self.mapping = mapping
        self.upsample = int(upsample)
        self.strict_zero_drc = bool(strict_zero_drc)
        self.retention_drop_tol_pct = float(retention_drop_tol_pct)
        pitch_nm = float(mapping.pitch) * 1000.0
        self.min_line_nm = float(2.0 * pitch_nm if min_line_nm is None else min_line_nm)
        self.min_gap_nm = float(self.min_line_nm if min_gap_nm is None else min_gap_nm)
        if self.min_line_nm <= 0.0 or self.min_gap_nm <= 0.0:
            raise ValueError('min_line_nm and min_gap_nm must be positive')
        dx_hi_nm = pitch_nm / self.upsample
        self.disk_line = _make_disk(0.5 * self.min_line_nm / dx_hi_nm)
        self.disk_gap = _make_disk(0.5 * self.min_gap_nm / dx_hi_nm)
        self.bottom_min_gap_nm = float(
            self.min_gap_nm
            - 2.0 * float(mapping.cfg.design_region_thickness_um) * 1000.0
            * math.tan(math.radians(float(mapping.cfg.sidewall_angle_deg)))
        )
        # Sample at upsample x along each axis; do not claim this is a continuous DRC.
        self.initial = zoom(mapping.phi0, self.upsample, order=1) > 0
        self.roi = zoom(mapping.allowed.astype(float), self.upsample, order=0) > .5
        self.roi_solid_px = max(int(np.count_nonzero(self.initial & self.roi)), 1)
        self.roi_void_px = max(int(np.count_nonzero((~self.initial) & self.roi)), 1)
        self.budget, self.init_clusters_ge_64 = self._defect_stats(self.initial)
        self.init_ret_pct = [
            float(100.0 * (1.0 - self.budget[0] / self.roi_solid_px)),
            float(100.0 * (1.0 - self.budget[1] / self.roi_void_px)),
        ]
        self.points0 = self.contours(mapping.phi0)
        self.tree0 = cKDTree(self.points0)

    def contours(self, phi):
        points = _find_zero_contours(phi)
        if points.size == 0:
            raise ValueError('No boundary in level set')
        return points * self.mapping.pitch

    def _defect_stats(self, solid):
        def_s = solid & ~binary_opening(solid, self.disk_line) & self.roi
        def_v = (~solid) & ~binary_opening(~solid, self.disk_gap) & self.roi
        counts = [int(np.count_nonzero(def_s)), int(np.count_nonzero(def_v))]
        clusters = [_count_large_clusters(def_s, 64), _count_large_clusters(def_v, 64)]
        return counts, clusters

    def defects(self, solid):
        return self._defect_stats(solid)[0]

    def check(self, phi, limit_um):
        current = zoom(phi, self.upsample, order=1) > 0
        defects, clusters64 = self._defect_stats(current)
        cur_solid_px = max(int(np.count_nonzero(current & self.roi)), 1)
        cur_void_px = max(int(np.count_nonzero((~current) & self.roi)), 1)
        ret_pct = [
            float(100.0 * (1.0 - defects[0] / cur_solid_px)),
            float(100.0 * (1.0 - defects[1] / cur_void_px)),
        ]
        topology_ok = (component_correspondence(self.initial, current)
                       and component_correspondence(~self.initial, ~current))
        points = self.contours(phi)
        displacement = float(max(self.tree0.query(points)[0].max(),
                                 cKDTree(points).query(self.points0)[0].max()))
        if self.strict_zero_drc:
            drc_ok = (defects[0] == 0 and defects[1] == 0)
        elif self.retention_drop_tol_pct > 0.0:
            line_floor = max(99.0, self.init_ret_pct[0] - self.retention_drop_tol_pct)
            gap_floor = max(99.0, self.init_ret_pct[1] - self.retention_drop_tol_pct)
            drc_ok = (
                ret_pct[0] >= line_floor
                and ret_pct[1] >= gap_floor
                and clusters64[0] <= self.init_clusters_ge_64[0]
                and clusters64[1] <= self.init_clusters_ge_64[1]
            )
        else:
            drc_ok = all(n <= o for n, o in zip(defects, self.budget))
        # Sparse contour samples give a conservative sampled-distance check.
        valid = bool(topology_ok and displacement <= limit_um + 1e-12 and drc_ok)
        return valid, {
            'topology_preserved_sampled': bool(topology_ok),
            'feature_defect_pixels_4x': defects,
            'initial_feature_defect_pixels_4x': self.budget,
            'retention_pct': ret_pct,
            'initial_retention_pct': self.init_ret_pct,
            'clusters_ge_64subpx': clusters64,
            'initial_clusters_ge_64subpx': self.init_clusters_ge_64,
            'retention_drop_tol_pct': self.retention_drop_tol_pct,
            'min_line_nm': self.min_line_nm,
            'min_gap_nm': self.min_gap_nm,
            'bottom_min_gap_nm': self.bottom_min_gap_nm,
            'strict_zero_drc': self.strict_zero_drc,
            'sampled_boundary_distance_um': displacement,
        }


def prepare_mapping(mapping):
    mapping.allowed = np.zeros_like(mapping.free)
    allowed = ~b.get_fixed_port_mask(mapping.cfg)
    allowed[:2, :] = allowed[-2:, :] = False
    allowed[:, :2] = allowed[:, -2:] = False
    mapping.allowed[mapping.core] = allowed


def update_band(mapping, phi):
    mapping.free = mapping.allowed & (np.abs(phi) <= 3)


def _open_euclid_padded(mask_hi, radius_nm, dx_hi_nm):
    pad = int(math.ceil(radius_nm / dx_hi_nm)) + 2
    mp_arr = np.pad(mask_hi, pad, mode='edge')
    edt_in = distance_transform_edt(mp_arr, sampling=(dx_hi_nm, dx_hi_nm))
    eroded = edt_in >= (radius_nm - 1e-9)
    if not np.any(eroded):
        return np.zeros_like(mask_hi, dtype=bool)
    dist_out = distance_transform_edt(~eroded, sampling=(dx_hi_nm, dx_hi_nm))
    return (dist_out <= (radius_nm + 1e-9))[pad:-pad, pad:-pad]


def project_drc_velocity(mapping, phi, velocity, min_line_nm, min_gap_nm,
                         margin_nm=15.0, upsample=4):
    """Zero velocity components that would erode thin solid necks or pinch narrow gaps."""
    pitch_nm = float(mapping.pitch) * 1000.0
    dx_hi_nm = pitch_nm / int(upsample)
    solid_hi = zoom(phi, int(upsample), order=1) > 0.0
    eff_margin = max(float(margin_nm), 25.0)
    r_line_nm = 0.5 * float(min_line_nm) + eff_margin
    r_gap_nm = 0.5 * float(min_gap_nm) + eff_margin

    near_thin_solid = solid_hi & ~_open_euclid_padded(solid_hi, r_line_nm, dx_hi_nm)
    near_narrow_void = (~solid_hi) & ~_open_euclid_padded(~solid_hi, r_gap_nm, dx_hi_nm)

    # Dilate across coarse cells straddling near-limit features so both sides of phi=0 are guarded.
    dil_iters = max(2, int(upsample) // 2 + 1)
    near_thin_solid = binary_dilation(near_thin_solid, iterations=dil_iters)
    near_narrow_void = binary_dilation(near_narrow_void, iterations=dil_iters)

    nx, ny = phi.shape
    block_erode = near_thin_solid.reshape(nx, int(upsample), ny, int(upsample)).any(axis=(1, 3))
    block_dilate = near_narrow_void.reshape(nx, int(upsample), ny, int(upsample)).any(axis=(1, 3))

    proj = np.array(velocity, dtype=float, copy=True) * mapping.free
    proj[(proj < 0.0) & block_erode] = 0.0
    proj[(proj > 0.0) & block_dilate] = 0.0
    scale = float(np.max(np.abs(proj)))
    if np.isfinite(scale) and scale > 1e-15:
        proj /= scale
    return proj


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
    for key in ['min_line_nm', 'min_gap_nm']:
        if key in cfg and cfg[key] is not None:
            expected = getattr(args, key)
            if expected is not None and not math.isclose(
                float(cfg[key]), float(expected), rel_tol=0.0, abs_tol=1e-9
            ):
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
    p.add_argument('--min-line-nm', type=float, default=None)
    p.add_argument('--min-gap-nm', type=float, default=None)
    p.add_argument('--strict-zero-drc', action='store_true')
    p.add_argument('--drc-project-velocity', action='store_true')
    p.add_argument('--drc-margin-nm', type=float, default=15.0)
    p.add_argument('--drc-retention-drop-tol-pct', type=float, default=None)
    p.add_argument('--resume-dir', type=Path)
    p.add_argument('--validate-resume-only', action='store_true')
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    os.environ['RESOLUTION'] = str(args.resolution)
    cfg = get_pbs_platform_config(args.platform)
    structure, digest, initial_phi = _load_levelset_input(Path(args.npz), cfg, 0)
    mapping = TopLevelSet(structure, cfg, initial_phi=initial_phi)
    prepare_mapping(mapping)
    update_band(mapping, mapping.phi0)
    ret_drop_tol = (
        (0.20 if args.drc_project_velocity else 0.0)
        if args.drc_retention_drop_tol_pct is None
        else float(args.drc_retention_drop_tol_pct)
    )
    guard = GeometryGuard(
        mapping,
        min_line_nm=args.min_line_nm,
        min_gap_nm=args.min_gap_nm,
        strict_zero_drc=args.strict_zero_drc,
        retention_drop_tol_pct=ret_drop_tol,
    )
    if args.self_test:
        assert guard.check(mapping.phi0, .1)[0]
        toy = np.zeros((20, 20), bool); toy[2:18, 9:11] = True
        broken = toy.copy(); broken[10, :] = False
        assert not component_correspondence(toy, broken)
        wider = toy.copy(); wider[2:18, 8:12] = True
        assert component_correspondence(toy, wider)
        # Asymmetric disk sanity check on a synthetic 220/300 nm ROI.
        dx_hi_nm = (mapping.pitch * 1000.0) / guard.upsample
        thin_ridge = np.zeros((80, 80), dtype=bool)
        thin_px = max(1, int(math.floor(guard.min_line_nm * 0.85 / dx_hi_nm)))
        thin_ridge[20:60, 40:40 + thin_px] = True
        assert np.count_nonzero(thin_ridge & ~binary_opening(thin_ridge, guard.disk_line)) > 0
        narrow_gap = np.ones((80, 80), dtype=bool)
        gap_px = max(1, int(math.floor(guard.min_gap_nm * 0.85 / dx_hi_nm)))
        narrow_gap[20:60, 40:40 + gap_px] = False
        assert np.count_nonzero((~narrow_gap) & ~binary_opening(~narrow_gap, guard.disk_gap)) > 0
        phi = mapping.phi0.copy()
        before = mapping.free.copy()
        phi[mapping.allowed] += 1
        update_band(mapping, phi)
        assert np.any(before != mapping.free)
        velocity = boundary_direction(mapping, phi, np.ones_like(phi))
        assert np.all(velocity[~mapping.allowed] == 0)
        # Verify DRC velocity projection blocks thinning/pinching while keeping ascent.
        syn_phi = np.full(mapping.phi0.shape, -3.0, dtype=float)
        syn_phi[10:70, 20:22] = 0.6   # ~187 nm thin ridge (<220 nm)
        syn_phi[10:70, 40:60] = 0.6   # ~1.87 um wide solid ridge (safe left wall at col 40)
        syn_phi[10:70, 60:62] = -0.6  # ~187 nm narrow gap (<300 nm)
        syn_phi[10:70, 62:82] = 0.6   # ~1.87 um wide solid ridge
        syn_grad = -np.ones_like(syn_phi)
        syn_grad[10:70, 58:64] = 1.0  # tries to pinch the narrow gap
        raw_v = syn_grad * mapping.free
        proj_v = project_drc_velocity(
            mapping, syn_phi, raw_v, guard.min_line_nm, guard.min_gap_nm,
            margin_nm=args.drc_margin_nm,
        )
        assert not np.any(proj_v[10:70, 20:22] < 0.0), 'Expected thin ridge erosion to be blocked'
        assert not np.any(proj_v[10:70, 60:62] > 0.0), 'Expected narrow gap pinching to be blocked'
        if np.any(proj_v != 0.0):
            assert float(np.sum(proj_v * syn_grad)) >= 0.0
        print('PASS baseline guard, split rejection, asymmetric DRC disks, moving band, frozen ports, DRC projection')
        print(
            f'DRC rule: min_line_nm={guard.min_line_nm:.2f}, min_gap_nm={guard.min_gap_nm:.2f}, '
            f'bottom_min_gap_nm={guard.bottom_min_gap_nm:.2f}, strict_zero_drc={guard.strict_zero_drc}'
        )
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
    _all_wait()
    if existed:
        raise FileExistsError('Output must be new')
    if _am_master():
        args.out.mkdir(parents=True)
    _all_wait()
    guard_desc = (
        f'4x sampled solid>={guard.min_line_nm:.1f}nm / void>={guard.min_gap_nm:.1f}nm '
        f'({"strict zero defects" if guard.strict_zero_drc else "non-worsening vs baseline"}); '
        'topology preserved'
    )
    save_json(args.out / 'config.json', {**vars(args), 'out': str(args.out),
        'pilot': str(args.pilot), 'resume_dir': str(args.resume_dir) if args.resume_dir else None,
        'mpi_ranks': _count_processors(), 'structure_sha256': digest, 'gradient_check': check,
        'sidewall_angle_deg': float(cfg.sidewall_angle_deg),
        'sidewall_from_horizontal_deg': float(90.0 - cfg.sidewall_angle_deg),
        'initialized_from_phi': initial_phi is not None,
        'min_line_nm': guard.min_line_nm,
        'min_gap_nm': guard.min_gap_nm,
        'bottom_min_gap_nm': guard.bottom_min_gap_nm,
        'strict_zero_drc': guard.strict_zero_drc,
        'drc_project_velocity': bool(args.drc_project_velocity),
        'drc_margin_nm': float(args.drc_margin_nm),
        'drc_retention_drop_tol_pct': float(guard.retention_drop_tol_pct),
        'minimum_linewidth_guaranteed': False,
        'manufacturing_guard': guard_desc,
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
            if args.drc_project_velocity:
                proj_dir = project_drc_velocity(
                    mapping, phi, direction, guard.min_line_nm, guard.min_gap_nm,
                    margin_nm=args.drc_margin_nm,
                )
                if float(np.sum(proj_dir * grad)) > 0:
                    direction = proj_dir
                else:
                    proj_raw = project_drc_velocity(
                        mapping, phi, grad * mapping.free, guard.min_line_nm, guard.min_gap_nm,
                        margin_nm=args.drc_margin_nm,
                    )
                    if float(np.sum(proj_raw * grad)) > 0:
                        direction = proj_raw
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
