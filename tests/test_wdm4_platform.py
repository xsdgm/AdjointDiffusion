import unittest

import numpy as np

from guided_diffusion import pbs_builder
from guided_diffusion.pbs_platform import get_pbs_platform_config


class _Vector3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x = x
        self.y = y
        self.z = z


class _Block:
    def __init__(self, center=None, material=None, size=None):
        self.center = center
        self.material = material
        self.size = size


class _Prism:
    def __init__(self, vertices, height=0.0, axis=None, sidewall_angle=0.0, material=None):
        self.vertices = vertices
        self.height = height
        self.axis = axis
        self.sidewall_angle = sidewall_angle
        self.material = material


class _FakeMP:
    Vector3 = _Vector3
    Block = _Block
    Prism = _Prism
    ODD_Z = 1
    EVEN_Z = 2


class WDM4PlatformTests(unittest.TestCase):
    def test_2d_and_3d_platform_configs(self):
        cfg2 = get_pbs_platform_config("tfln_xcut_bei_400_200_wdm4_48x48")
        cfg3 = get_pbs_platform_config("tfln_xcut_400_200_wdm4_48x48_3d")

        for cfg in (cfg2, cfg3):
            self.assertEqual(pbs_builder.get_design_size_xy_um(cfg), (48.0, 48.0))
            self.assertEqual((cfg.grid_nx, cfg.grid_ny), (480, 480))
            self.assertAlmostEqual(pbs_builder.get_design_pixel_sizes_um(cfg)[0], 0.1)
            self.assertAlmostEqual(pbs_builder.get_design_pixel_sizes_um(cfg)[1], 0.1)
            self.assertEqual(cfg.output_port_ys_um, (9.0, 3.0, -3.0, -9.0))
            self.assertAlmostEqual(cfg.input_wg_width, 0.80)
            self.assertAlmostEqual(cfg.output_wg_width, 0.80)
            self.assertAlmostEqual(cfg.film_thickness_um, 0.40)
            self.assertAlmostEqual(cfg.etch_depth_um, 0.20)
            self.assertAlmostEqual(cfg.slab_thickness_um, 0.20)
            self.assertEqual(cfg.objective_wavelengths_um, (1.53, 1.55, 1.57, 1.59))

        self.assertEqual(cfg2.simulation_dim, 2)
        self.assertTrue(cfg2.bei_enabled)
        self.assertEqual(cfg2.bei_design_reference_plane, "top")
        self.assertEqual(cfg3.simulation_dim, 3)
        self.assertFalse(cfg3.bei_enabled)
        self.assertTrue(cfg3.banded_bulk_material_enabled)
        self.assertEqual(cfg3.resolution, 10)
        self.assertEqual(cfg3.sidewall_reference_plane, "top")

        # Distinct per-band BEI indices across 1530, 1550, 1570, 1590 nm.
        indices = [
            pbs_builder.get_bei_effective_indices(cfg2, wl)
            for wl in (1.53, 1.55, 1.57, 1.59)
        ]
        n_ridge_o = [idx.structure_ordinary for idx in indices]
        n_ridge_e = [idx.structure_extraordinary for idx in indices]
        n_slab_o = [idx.slab_ordinary for idx in indices]
        self.assertEqual(len(set(round(v, 6) for v in n_ridge_o)), 4)
        self.assertTrue(all(n_ridge_o[i] > n_ridge_o[i + 1] for i in range(3)))
        self.assertTrue(all(n_ridge_e[i] > n_ridge_e[i + 1] for i in range(3)))
        self.assertTrue(all(n_slab_o[i] > n_slab_o[i + 1] for i in range(3)))

    def test_fixed_port_mask_no_mirroring(self):
        cfg2 = get_pbs_platform_config("tfln_xcut_bei_400_200_wdm4_48x48")
        mask = pbs_builder.get_fixed_port_mask(cfg2)
        self.assertEqual(mask.shape, (480, 480))

        dx, dy = pbs_builder.get_design_pixel_sizes_um(cfg2)
        y = -24.0 + (np.arange(480) + 0.5) * dy
        left_col = mask[0, :]
        right_col = mask[-1, :]

        # Left side: only y=0 input (0.8 um wide => 8 pixels)
        self.assertTrue(np.all(left_col[np.abs(y) < 0.39]))
        self.assertFalse(np.any(left_col[np.abs(y) > 0.45]))

        # Right side: only y in {+9, +3, -3, -9} (not y=0!)
        for py in (9.0, 3.0, -3.0, -9.0):
            self.assertTrue(np.all(right_col[np.abs(y - py) < 0.39]))
        self.assertFalse(np.any(right_col[np.abs(y) < 1.0]))
        self.assertEqual(int(np.sum(mask[:6, :])), 6 * 8)
        self.assertEqual(int(np.sum(mask[-6:, :])), 6 * 4 * 8)
        self.assertEqual(int(np.sum(mask[6:-6, :])), 0)

    def test_3d_weights_flare_and_bridge_without_mirroring(self):
        cfg3 = get_pbs_platform_config("tfln_xcut_400_200_wdm4_48x48_3d")
        mask_2d = np.zeros((480, 480), dtype=float)
        mask_2d[180:300, 180:300] = 1.0
        weights = pbs_builder.build_3d_process_weights(mask_2d, cfg3)
        m = pbs_builder.get_design_flare_margin_px(cfg3)
        self.assertGreater(m, 0)
        self.assertEqual(weights.shape, (480 + 2 * m, 480 + 2 * m, 8))

        # Monotonically wider from top (iz=-1) to bottom (iz=0).
        slice_sums = weights.sum(axis=(0, 1))
        self.assertTrue(np.all(np.diff(slice_sums) <= 1e-12))
        self.assertGreater(slice_sums[0], slice_sums[-1])

        # Port bridging on margin must not mirror ports to the opposite edge.
        dx, dy = pbs_builder.get_design_pixel_sizes_um(cfg3)
        y_pad = -24.0 - m * dy + (np.arange(weights.shape[1]) + 0.5) * dy
        left_top = weights[0, :, -1]
        right_top = weights[-1, :, -1]
        self.assertTrue(np.all(left_top[np.abs(y_pad) < 0.35] > 0.99))
        self.assertTrue(np.all(left_top[np.abs(y_pad - 9.0) < 0.35] < 0.01))
        self.assertTrue(np.all(right_top[np.abs(y_pad) < 0.35] < 0.01))
        for py in (9.0, 3.0, -3.0, -9.0):
            self.assertTrue(np.all(right_top[np.abs(y_pad - py) < 0.35] > 0.99))

    def test_geometry_port_counts_2d_and_3d(self):
        cfg2 = get_pbs_platform_config("tfln_xcut_bei_400_200_wdm4_48x48")
        geom2 = pbs_builder.build_pbs_geometry(_FakeMP, "DG", cfg2, "CORE")
        # 1 input + 4 outputs + 1 design region
        self.assertEqual(len(geom2), 6)
        right_ys = sorted(g.center.y for g in geom2[:-1] if g.center.x > 0)
        self.assertEqual(right_ys, [-9.0, -3.0, 3.0, 9.0])

        cfg3 = get_pbs_platform_config("tfln_xcut_400_200_wdm4_48x48_3d")
        geom3 = pbs_builder.build_pbs_geometry(_FakeMP, "DG", cfg3, "CORE")
        # 1 slab block + 1 input prism + 4 output prisms + 1 design block
        self.assertEqual(len(geom3), 7)
        prisms = [g for g in geom3 if isinstance(g, _Prism)]
        self.assertEqual(len(prisms), 5)

    def test_legacy_two_port_platform_unchanged(self):
        legacy = get_pbs_platform_config(
            "tfln_xcut_bei_300_150_wdm_top12x12_128_1310_1550"
        )
        specs = pbs_builder.get_output_port_specs(legacy)
        self.assertEqual(len(specs), 2)
        self.assertEqual([s["center_y"] for s in specs], [1.0, -1.0])


if __name__ == "__main__":
    unittest.main()
