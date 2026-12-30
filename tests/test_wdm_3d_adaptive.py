"""Fast checks for the gradient gate and topology-preserving continuation."""
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.ndimage import binary_opening, gaussian_filter

from guided_diffusion import pbs_builder as b
from guided_diffusion.pbs_platform import get_pbs_platform_config
from scripts.wdm.handoff_3d_levelset import passing, identity
from scripts.wdm.refine_wdm_3d_adaptive import (
    GeometryGuard,
    _find_zero_contours,
    component_correspondence,
    validate_gate,
)
from scripts.wdm.refine_wdm_3d_levelset import TopLevelSet

try:
    import contourpy as _contourpy
    import shapely as _shapely
    from shapely.geometry import Polygon as _Polygon, box as _box
    from shapely.ops import unary_union as _unary_union
    HAS_GDS_DEPS = True
except ImportError:
    HAS_GDS_DEPS = False


class AdaptiveSafetyTests(unittest.TestCase):
    def test_numeric_gate(self):
        self.assertTrue(passing({'passed': True, 'adjoint': 1., 'central_difference': 1.1}))
        for flag, ad, fd in [(False, 1., 1.), (True, 1., -1.),
                             (True, 1., 2.), (True, float('nan'), 1.),
                             (True, 0., 0.)]:
            self.assertFalse(passing({'passed': flag, 'adjoint': ad, 'central_difference': fd}))

    def test_matching_gradient_configuration_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {'structure_sha256': 'abc', 'platform': 'test', 'resolution': 20,
                   'run_time': 120, 'objective': 'softmin(Tdesired - 0.5*Tcross), tau=0.03'}
            (root / 'config.json').write_text(json.dumps(cfg))
            (root / 'gradient_check.json').write_text(json.dumps(
                {'passed': True, 'adjoint': 1., 'central_difference': 1.1}))
            args = SimpleNamespace(platform='test', resolution=20, run_time=120)
            validate_gate(root, args, 'abc')
            for key, value in [('platform', 'other'), ('resolution', 30), ('run_time', 60)]:
                wrong = SimpleNamespace(**vars(args)); setattr(wrong, key, value)
                with self.assertRaises(ValueError):
                    validate_gate(root, wrong, 'abc')
            with self.assertRaises(ValueError):
                validate_gate(root, args, 'different_structure')

    def test_splits_merges_and_holes(self):
        mask = np.zeros((20, 20), bool); mask[2:18, 2:18] = True
        hole = mask.copy(); hole[9:11, 9:11] = False
        self.assertFalse(component_correspondence(~mask, ~hole))
        split = mask.copy(); split[10, :] = False
        self.assertFalse(component_correspondence(mask, split))
        self.assertFalse(component_correspondence(split, mask))
        self.assertTrue(component_correspondence(mask, mask))

    def test_missing_process_is_not_alive(self):
        self.assertIsNone(identity(999999999))

    def test_top70_platform_and_levelset_z_order(self):
        cfg = get_pbs_platform_config('tfln_xcut_300_150_wdm_top12x12_128_1310_1550_70_3d')
        self.assertEqual(cfg.simulation_dim, 3)
        self.assertEqual(cfg.sidewall_reference_plane, 'top')
        self.assertAlmostEqual(cfg.sidewall_angle_deg, 20.0)
        self.assertAlmostEqual(cfg.bei_sidewall_angle_from_horizontal_deg, 70.0)

        nx, ny, _ = b.get_sim_design_grid(cfg)
        mask = np.zeros((cfg.grid_nx, cfg.grid_ny), dtype=float)
        mask[32:96, 32:96] = 1.0
        mapping = TopLevelSet(mask, cfg)
        self.assertAlmostEqual(mapping.bias[-1], 0.0, places=12)
        self.assertTrue(np.all(np.diff(mapping.bias) <= 1e-12))
        w = mapping.weights(mapping.phi0)
        self.assertGreater(w[:, :, 0].sum(), w[:, :, -1].sum())

        # Continuous initial_phi is preserved verbatim and pullback matches FD.
        custom_phi = mapping.phi0 + 0.12
        mapping_phi = TopLevelSet(mask, cfg, initial_phi=custom_phi)
        self.assertEqual(mapping_phi.phi0.shape, (nx, ny))
        np.testing.assert_array_equal(mapping_phi.phi0, custom_phi)
        rng = np.random.default_rng(7)
        direction = gaussian_filter(rng.normal(size=custom_phi.shape), 1) * mapping_phi.free
        g = rng.normal(size=w.shape)
        h = 1e-6
        fd = np.sum(g * (mapping_phi.weights(custom_phi + h * direction)
                         - mapping_phi.weights(custom_phi - h * direction))) / (2 * h)
        ad = np.sum(mapping_phi.pullback(custom_phi, g) * direction)
        np.testing.assert_allclose(ad, fd, rtol=1e-6, atol=1e-6)

    def test_asymmetric_geometry_guard_220_300(self):
        cfg = get_pbs_platform_config('tfln_xcut_300_150_wdm_top12x12_128_1310_1550_70_3d')
        mask = np.zeros((cfg.grid_nx, cfg.grid_ny), dtype=float)
        mask[32:96, 32:96] = 1.0
        mapping = TopLevelSet(mask, cfg)
        mapping.allowed = np.ones_like(mapping.free, dtype=bool)
        guard = GeometryGuard(mapping, min_line_nm=220.0, min_gap_nm=300.0, strict_zero_drc=True)
        expected_bot = 300.0 - 2.0 * 150.0 * math.tan(math.radians(20.0))
        self.assertAlmostEqual(guard.bottom_min_gap_nm, expected_bot, places=5)

        dx_hi_nm = (mapping.pitch * 1000.0) / guard.upsample  # 23.4375 nm/px
        # 200 nm ridge (~8.5 px) fails 220 nm solid check; 260 nm ridge (~11.1 px) passes.
        n = 100
        thin_ridge = np.zeros((n, n), dtype=bool)
        thin_ridge[20:80, 40:40 + 8] = True
        self.assertGreater(int(np.count_nonzero(thin_ridge & ~binary_opening(thin_ridge, guard.disk_line))), 0)
        wide_ridge = np.zeros((n, n), dtype=bool)
        wide_ridge[20:80, 40:40 + 12] = True
        # Exclude the 4 sharp 90-deg end-corners rounded by the circular disk.
        self.assertEqual(
            int(np.count_nonzero((wide_ridge & ~binary_opening(wide_ridge, guard.disk_line))[26:74, :])),
            0,
        )

        # 250 nm gap (~10.7 px) fails 300 nm void check; 340 nm gap (~14.5 px) passes.
        narrow_gap = np.ones((n, n), dtype=bool)
        narrow_gap[20:80, 40:40 + 10] = False
        self.assertGreater(int(np.count_nonzero((~narrow_gap) & ~binary_opening(~narrow_gap, guard.disk_gap))), 0)
        wide_gap = np.ones((n, n), dtype=bool)
        wide_gap[20:80, 40:40 + 15] = False
        self.assertEqual(
            int(np.count_nonzero(((~wide_gap) & ~binary_opening(~wide_gap, guard.disk_gap))[28:72, :])),
            0,
        )
        self.assertGreater(dx_hi_nm, 20.0)

        # Zero-contour fallback works cleanly.
        pts = _find_zero_contours(mapping.phi0)
        self.assertGreater(pts.shape[0], 100)
        self.assertEqual(pts.shape[1], 2)

    @unittest.skipUnless(HAS_GDS_DEPS, 'requires shapely and contourpy')
    def test_gds_hole_splitting_and_roundtrip(self):
        from scripts.wdm.export_levelset_gds import (
            _split_polygon_holes,
            read_gds_polygons,
            write_gds,
        )
        outer = _box(-5.0, -5.0, 5.0, 5.0)
        hole1 = _box(-3.0, -2.0, -1.0, 2.0)
        hole2 = _box(1.0, -1.5, 3.0, 1.5)
        with_holes = outer.difference(_unary_union([hole1, hole2]))
        self.assertIsInstance(with_holes, _Polygon)
        self.assertEqual(len(with_holes.interiors), 2)
        simple = _split_polygon_holes(with_holes)
        self.assertGreaterEqual(len(simple), 2)
        for p in simple:
            self.assertEqual(len(p.interiors), 0)
        self.assertAlmostEqual(sum(p.area for p in simple), with_holes.area, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            gds_path = Path(tmp) / 'roundtrip.gds'
            n_written = write_gds(simple, gds_path, cell_name='TEST_CELL')
            self.assertEqual(n_written, len(simple))
            rb_polys, rb_units, rb_cell = read_gds_polygons(gds_path)
            self.assertEqual(rb_cell, 'TEST_CELL')
            self.assertAlmostEqual(rb_units[0], 1e-3, places=12)
            self.assertAlmostEqual(rb_units[1], 1e-9, places=18)
            self.assertEqual(len(rb_polys), len(simple))
            rb_union = _unary_union(rb_polys)
            self.assertAlmostEqual(rb_union.area, with_holes.area, places=4)
            np.testing.assert_allclose(rb_union.bounds, with_holes.bounds, atol=1e-3)

    def test_lumerical_top_levelset_volume_and_transpose(self):
        import sys
        lumerical_scripts = str(Path(__file__).resolve().parents[1] / 'lumerical' / 'wdm_12x12' / 'scripts')
        if lumerical_scripts not in sys.path:
            sys.path.insert(0, lumerical_scripts)
        import lumerical_top_levelset_opt as lopt

        cfg = get_pbs_platform_config('tfln_xcut_300_150_wdm_top12x12_128_1310_1550_70_3d')
        mask = np.zeros((cfg.grid_nx, cfg.grid_ny), dtype=float)
        mask[32:96, 32:96] = 1.0
        mapping = TopLevelSet(mask, cfg)

        n_vol = lopt.make_n_volume(mapping.phi0, mapping.pitch, 1550)
        self.assertEqual(n_vol.shape, (lopt.X_GRID.size, lopt.Y_GRID.size, lopt.Z_GRID.size, 3))
        iz_slab = np.where(lopt.Z_GRID < 0.0)[0]
        iz_bot = int(np.where(np.isclose(lopt.Z_GRID, 0.0))[0][0])
        iz_top = int(np.where(np.isclose(lopt.Z_GRID, 0.15e-6))[0][0])
        cx = np.abs(lopt.X_GRID) <= lopt.DESIGN_HALF_X_M
        cy = np.abs(lopt.Y_GRID) <= lopt.DESIGN_HALF_Y_M
        self.assertGreater(float(n_vol[np.ix_(cx, cy, iz_slab, [0])].min()), 2.1)
        self.assertGreater(
            float(np.sum(n_vol[np.ix_(cx, cy, [iz_bot], [0])] > 1.8)),
            float(np.sum(n_vol[np.ix_(cx, cy, [iz_top], [0])] > 1.8)),
        )

        # Bilinear forward/adjoint transpose identity to machine precision.
        rng = np.random.default_rng(19)
        pitch_m = mapping.pitch * 1.0e-6
        xs = lopt._node_coords_m(mapping.phi0.shape[0], pitch_m)
        ys = lopt._node_coords_m(mapping.phi0.shape[1], pitch_m)
        xq = np.linspace(-6.0e-6, 6.0e-6, 201)
        yq = np.linspace(-6.0e-6, 6.0e-6, 201)
        f = rng.normal(size=mapping.phi0.shape)
        g = rng.normal(size=(xq.size, yq.size))
        lhs = float(np.sum(lopt._bilinear_interp(f, xs, ys, xq, yq) * g))
        rhs = float(np.sum(f * lopt._bilinear_scatter_add(g, xs, ys, xq, yq)))
        np.testing.assert_allclose(lhs, rhs, rtol=1.0e-12, atol=1.0e-12)


if __name__ == '__main__':
    unittest.main()
