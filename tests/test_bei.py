import math
import unittest

import numpy as np

from guided_diffusion.bei import (
    extract_axis_aligned_2d_effective_epsilons,
    extract_birefringent_effective_indices,
    midplane_minimum_length_um,
    symmetric_slab_te0_neff,
    symmetric_slab_tm0_neff,
)
from guided_diffusion import pbs_builder
from guided_diffusion.pbs_platform import get_pbs_platform_config


class _Vector3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x = x
        self.y = y
        self.z = z


class _Medium:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _FakeMP:
    Vector3 = _Vector3
    Medium = _Medium
    ODD_Z = 1
    EVEN_Z = 2


class BEITests(unittest.TestCase):
    def test_solver_reproduces_paper_120_nm_etch_table(self):
        # A 120-nm etch leaves a 180-nm residual slab.  The analytic symmetric
        # slab values agree with Table I to within the paper/model tolerance.
        telecom = extract_birefringent_effective_indices(
            wavelength_um=1.55,
            ordinary_epsilon=4.873,
            extraordinary_epsilon=4.585,
            cladding_epsilon=2.085,
            film_thickness_um=0.3,
            slab_thickness_um=0.18,
        )
        self.assertAlmostEqual(telecom.structure_ordinary, 1.8347, delta=0.002)
        self.assertAlmostEqual(telecom.structure_extraordinary, 1.7810, delta=0.002)
        self.assertAlmostEqual(telecom.slab_ordinary, 1.6685, delta=0.002)
        self.assertAlmostEqual(telecom.slab_extraordinary, 1.6322, delta=0.002)

    def test_requested_300_150_150_indices(self):
        cfg = get_pbs_platform_config("tfln_xcut_bei_300_150_wdm_30x10")
        telecom = pbs_builder.get_bei_effective_indices(cfg, 1.55)
        visible = pbs_builder.get_bei_effective_indices(cfg, 0.775)
        self.assertAlmostEqual(telecom.slab_ordinary, 1.620255, places=6)
        self.assertAlmostEqual(telecom.slab_extraordinary, 1.590741, places=6)
        self.assertAlmostEqual(visible.slab_ordinary, 1.879215, places=6)
        self.assertAlmostEqual(visible.slab_extraordinary, 1.812989, places=6)

    def test_bei_medium_uses_slab_as_low_material(self):
        cfg = get_pbs_platform_config("tfln_xcut_bei_300_150_wdm_30x10")
        structure, low_material, background = pbs_builder.create_pbs_mediums(
            _FakeMP, cfg, 1.0 / 1.55
        )
        indices = pbs_builder.get_bei_effective_indices(cfg, 1.55)
        self.assertIs(low_material, background)
        self.assertAlmostEqual(
            structure.epsilon_diag.x, indices.structure_ordinary**2
        )
        self.assertAlmostEqual(
            structure.epsilon_diag.y, indices.structure_extraordinary**2
        )
        self.assertAlmostEqual(low_material.epsilon_diag.x, indices.slab_ordinary**2)
        self.assertAlmostEqual(low_material.epsilon_diag.y, indices.slab_extraordinary**2)

    def test_paper_te_selects_in_plane_electric_branch(self):
        cfg = get_pbs_platform_config("tfln_xcut_bei_300_150_wdm_30x10")
        self.assertEqual(pbs_builder.get_pbs_mode_parity(_FakeMP, cfg, "TE"), 2)
        self.assertEqual(pbs_builder.get_pbs_mode_parity(_FakeMP, cfg, "TM"), 1)

    def test_6x6_platform_matches_compact_optimization_layout(self):
        cfg = get_pbs_platform_config("tfln_xcut_bei_300_150_wdm_6x6")
        self.assertEqual((cfg.grid_nx, cfg.grid_ny), (64, 64))
        self.assertEqual(pbs_builder.get_design_size_xy_um(cfg), (6.0, 6.0))
        self.assertEqual(cfg.output_offset_y, 2.0)
        self.assertEqual(cfg.input_wg_width, 1.0)
        self.assertEqual(cfg.output_wg_width, 1.0)
        self.assertEqual(cfg.film_thickness_um, 0.3)
        self.assertEqual(cfg.etch_depth_um, 0.15)
        self.assertEqual(cfg.slab_thickness_um, 0.15)
        self.assertEqual(cfg.wdm_short_output_port, "bottom")

    def test_compact_1310_1550_platform_has_its_own_bei_bands(self):
        cfg = get_pbs_platform_config(
            "tfln_xcut_bei_300_150_wdm_6x6_1310_1550"
        )
        self.assertEqual(cfg.objective_wavelengths_um, (1.31, 1.55))
        self.assertEqual(cfg.bei_band_wavelengths_um, (1.31, 1.55))
        self.assertAlmostEqual(cfg.bei_ordinary_epsilon[0], 4.904464833051687)
        self.assertAlmostEqual(cfg.bei_extraordinary_epsilon[0], 4.607265369150982)
        self.assertEqual(cfg.wdm_short_output_port, "top")

    def test_12x12_128_bei_platform_preserves_physical_pixel_pitch(self):
        compact = get_pbs_platform_config(
            "tfln_xcut_bei_300_150_wdm_6x6_1310_1550"
        )
        large = get_pbs_platform_config(
            "tfln_xcut_bei_300_150_wdm_12x12_128_1310_1550"
        )
        self.assertEqual((large.grid_nx, large.grid_ny), (128, 128))
        self.assertEqual(pbs_builder.get_design_size_xy_um(large), (12.0, 12.0))
        self.assertAlmostEqual(6.0 / compact.grid_nx, 12.0 / large.grid_nx)
        # Two 1-um-wide output guides separated by a 1-um edge gap, matching
        # the paper geometry.  The monitor is 1 um beyond the x=6 um boundary.
        self.assertEqual(large.output_offset_y, 1.0)
        self.assertEqual(large.monitor_x_out, 7.0)
        self.assertEqual(large.objective_wavelengths_um, (1.31, 1.55))
        self.assertEqual(large.wdm_short_output_port, "top")

    def test_midplane_sidewall_design_rule(self):
        corrected = midplane_minimum_length_um(0.1, 0.15, 63.0)
        self.assertAlmostEqual(corrected, 0.1 + 0.15 / math.tan(math.radians(63.0)))
        self.assertAlmostEqual(corrected, 0.17643, places=5)

    def test_3d_midplane_reconstruction_erodes_top_and_dilates_bottom(self):
        cfg = get_pbs_platform_config(
            "tfln_xcut_300_150_wdm_6x6_midplane63_3d"
        )
        structure = np.zeros((64, 64), dtype=float)
        structure[20:44, 20:44] = 1.0
        weights = pbs_builder.build_3d_process_weights(structure, cfg)
        slice_areas = weights.sum(axis=(0, 1))
        # MaterialGrid z indices increase upwards: bottom must be wider.
        self.assertGreater(slice_areas[0], slice_areas[3])
        self.assertGreater(slice_areas[3], slice_areas[-1])

    def test_top_sidewall_bottom_wider_for_rectangular_grids(self):
        for size, grid in (("12x16", "128x192"), ("12x24", "128x256")):
            cfg = get_pbs_platform_config(
                f"tfln_xcut_300_150_wdm_top{size}_{grid}_1310_1550_63_3d"
            )
            mask = np.zeros((cfg.grid_nx, cfg.grid_ny))
            mask[cfg.grid_nx//4:3*cfg.grid_nx//4, 32:96] = 1
            weights = pbs_builder.build_3d_process_weights(mask, cfg)
            self.assertTrue(np.all(np.diff(weights, axis=2) <= 1e-12))
            self.assertGreater(weights[:, :, 0].sum(), weights[:, :, -1].sum())

    def test_3d_validation_uses_paper_bulk_tensors(self):
        cfg = get_pbs_platform_config(
            "tfln_xcut_300_150_wdm_6x6_midplane63_3d"
        )
        ordinary, extraordinary = pbs_builder.get_banded_bulk_permittivities(
            cfg, 0.775
        )
        self.assertEqual(ordinary, 5.109)
        self.assertEqual(extraordinary, 4.752)
        self.assertEqual(cfg.sidewall_reference_plane, "midplane")
        self.assertEqual(cfg.sidewall_angle_deg, 27.0)

    def test_3d_1310_1550_platform_matches_reduced_material_bands(self):
        cfg = get_pbs_platform_config(
            "tfln_xcut_300_150_wdm_6x6_1310_1550_midplane63_3d"
        )
        ordinary, extraordinary = pbs_builder.get_banded_bulk_permittivities(
            cfg, 1.31
        )
        self.assertAlmostEqual(ordinary, 4.904464833051687)
        self.assertAlmostEqual(extraordinary, 4.607265369150982)
        self.assertEqual(cfg.objective_wavelengths_um, (1.31, 1.55))
        self.assertEqual(cfg.wdm_short_output_port, "top")
        self.assertEqual(cfg.sidewall_reference_plane, "midplane")

    def test_slab_tm0_solver_and_2d_zprop_600_pbs_medium(self):
        no, ne, nclad = 2.211, 2.138, 1.444
        te_600 = symmetric_slab_te0_neff(no**2, nclad**2, 0.60, 1.55)
        tm_600 = symmetric_slab_tm0_neff(no**2, nclad**2, 0.60, 1.55)
        te_200 = symmetric_slab_te0_neff(no**2, nclad**2, 0.20, 1.55)
        tm_200 = symmetric_slab_tm0_neff(no**2, nclad**2, 0.20, 1.55)
        self.assertLess(tm_600, te_600)
        self.assertAlmostEqual(te_600, 2.0401, delta=0.001)
        self.assertAlmostEqual(tm_600, 1.9574, delta=0.001)
        self.assertAlmostEqual(te_200, 1.7041, delta=0.001)
        self.assertAlmostEqual(tm_200, 1.5323, delta=0.001)

        cfg_2d = get_pbs_platform_config("tfln_xcut_zprop_600_pbs_2d_12x12_128")
        cfg_3d = get_pbs_platform_config("tfln_xcut_zprop_600_pbs_3d_12x12_128")
        structure, slab, background = pbs_builder.create_pbs_mediums(
            _FakeMP, cfg_2d, 1.0 / 1.55
        )
        self.assertIs(slab, background)
        n_te_ridge = math.sqrt(structure.epsilon_diag.y)
        n_tm_ridge = math.sqrt(structure.epsilon_diag.z)
        n_te_slab = math.sqrt(slab.epsilon_diag.y)
        n_tm_slab = math.sqrt(slab.epsilon_diag.z)
        # X-cut Z-prop lifts |n_TE - n_TM| above 0.08 while keeping TM0 strongly
        # above the 200-nm residual slab TE0 mode.
        self.assertGreater(n_te_ridge - n_tm_ridge, 0.08)
        self.assertGreater(n_tm_ridge - n_te_slab, 0.25)
        self.assertAlmostEqual(n_tm_slab, tm_200, places=6)
        self.assertEqual(pbs_builder.get_pbs_mode_parity(_FakeMP, cfg_2d, "TE"), 2)
        self.assertEqual(pbs_builder.get_pbs_mode_parity(_FakeMP, cfg_2d, "TM"), 1)
        # In 2-D Meep simulations (z=0 plane), non-50% partial-etch stacks must
        # still place the MaterialGrid and DesignRegion centered at z=0.0.
        self.assertEqual(pbs_builder.get_ridge_center_z(cfg_2d), 0.0)
        # Lateral geometry and fixed port mask must match between 2-D and 3-D.
        self.assertEqual((cfg_2d.grid_nx, cfg_2d.grid_ny), (cfg_3d.grid_nx, cfg_3d.grid_ny))
        np.testing.assert_array_equal(
            pbs_builder.get_fixed_port_mask(cfg_2d),
            pbs_builder.get_fixed_port_mask(cfg_3d),
        )


if __name__ == "__main__":
    unittest.main()
