from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from guided_diffusion import pbs_builder
from guided_diffusion.simulation import (
    _combine_wdm_channel_gradients,
    _paper_minimax_channel_score,
    _softmin_two,
    _sum_wdm_frequency_gradients,
    _validate_fixed_wdm_configuration,
    _wdm_channel_terms,
    _wdm_curriculum_weights,
)
from guided_diffusion.pbs_platform import get_pbs_platform_config


class _Vector3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x = x
        self.y = y
        self.z = z


class _Volume:
    def __init__(self, center=None, size=None):
        self.center = center
        self.size = size


class _FakeMP:
    Vector3 = _Vector3
    Volume = _Volume
    NO_PARITY = 0


class _Coefficient:
    def __init__(self, sim, volume, mode, eig_parity, forward=True):
        self.sim = sim
        self.volume = volume
        self.mode = mode
        self.eig_parity = eig_parity
        self.forward = forward


class _FakeMPA:
    EigenmodeCoefficient = _Coefficient


class WDMModeMismatchTests(unittest.TestCase):
    def test_paper_minimax_is_zero_for_perfect_routing(self):
        score = _paper_minimax_channel_score(
            np,
            np.ones(5),
            np.zeros(5),
            target_error_scale=0.5,
            crosstalk_scale=0.1,
            tau=0.1,
        )
        self.assertAlmostEqual(score, 0.0)

    def test_paper_minimax_normalization_balances_error_families(self):
        target_limited = _paper_minimax_channel_score(
            np,
            np.asarray([0.5]),
            np.asarray([0.0]),
            target_error_scale=0.5,
            crosstalk_scale=0.1,
            tau=0.1,
        )
        crosstalk_limited = _paper_minimax_channel_score(
            np,
            np.asarray([1.0]),
            np.asarray([0.1]),
            target_error_scale=0.5,
            crosstalk_scale=0.1,
            tau=0.1,
        )
        self.assertAlmostEqual(target_limited, crosstalk_limited)

    def test_paper_minimax_penalizes_a_bad_band_edge(self):
        uniform = _paper_minimax_channel_score(
            np,
            np.full(5, 0.8),
            np.full(5, 0.02),
            target_error_scale=0.5,
            crosstalk_scale=0.1,
            tau=0.1,
        )
        bad_edge = _paper_minimax_channel_score(
            np,
            np.asarray([0.4, 0.8, 0.8, 0.8, 0.8]),
            np.full(5, 0.02),
            target_error_scale=0.5,
            crosstalk_scale=0.1,
            tau=0.1,
        )
        self.assertLess(bad_edge, uniform)

    def test_multifrequency_wdm_gradient_sums_frequency_axis(self):
        gradient = np.arange(20, dtype=float).reshape(4, 5)
        collapsed = _sum_wdm_frequency_gradients(gradient, 5)
        np.testing.assert_allclose(collapsed, np.sum(gradient, axis=1))

    def test_production_launcher_uses_one_fixed_scalar_fom(self):
        launcher = (
            Path(__file__).parents[1] / "launchers" / "legacy_3d" / "run_tfln_wdm_12x12_taper_100step.sh"
        ).read_text()
        self.assertIn("WDM_OBJECTIVE=${WDM_OBJECTIVE:-fixed}", launcher)
        self.assertIn("WDM_CURRICULUM=False", launcher)
        self.assertIn("WDM_GRADIENT_BALANCE=sum", launcher)
        self.assertIn("official_adjointdiffusion_64/ema_0.9999_025000.pt", launcher)
        self.assertIn("CLASS_COND=True", launcher)
        self.assertIn(
            "WDM_THROUGHPUT_WEIGHT=${WDM_THROUGHPUT_WEIGHT:-0.0}", launcher
        )
        self.assertNotIn("WDM_GRADIENT_BALANCE=unit_pcgrad", launcher)

    def test_fixed_fom_rejects_step_dependent_or_nonconservative_updates(self):
        _validate_fixed_wdm_configuration("fixed", False, "sum")
        with self.assertRaisesRegex(ValueError, "WDM_CURRICULUM=False"):
            _validate_fixed_wdm_configuration("fixed", True, "sum")
        with self.assertRaisesRegex(ValueError, "WDM_GRADIENT_BALANCE=sum"):
            _validate_fixed_wdm_configuration("fixed", False, "unit_pcgrad")

    def test_sum_is_exact_gradient_of_two_channel_fixed_fom(self):
        short = np.asarray([[1.0, -2.0], [0.5, 4.0]])
        long = np.asarray([[3.0, 0.25], [-0.5, -1.0]])
        combined, diagnostics = _combine_wdm_channel_gradients(
            short, long, mode="sum"
        )
        np.testing.assert_allclose(combined, short + long)
        self.assertEqual(diagnostics["mode"], "sum")

    def test_channel_margin_penalizes_all_higher_mode_power(self):
        desired, cross, reflection, higher, margin = _wdm_channel_terms(
            np,
            2.0 + 0.0j,
            1.0 + 0.0j,
            0.5 + 0.0j,
            0.2 + 0.0j,
            [0.4 + 0.0j, 0.3 + 0.0j],
            desired_weight=1.0,
            cross_weight=1.0,
            reflect_weight=0.2,
            higher_mode_weight=0.25,
        )
        self.assertAlmostEqual(desired, 0.25)
        self.assertAlmostEqual(cross, 0.0625)
        self.assertAlmostEqual(reflection, 0.01)
        self.assertAlmostEqual(higher, 0.0625)
        self.assertAlmostEqual(margin, 0.169875)

    def test_zero_higher_mode_weight_preserves_legacy_margin(self):
        terms = _wdm_channel_terms(
            np,
            1.0,
            0.4,
            0.2,
            0.1,
            [10.0],
            desired_weight=1.0,
            cross_weight=1.0,
            reflect_weight=0.2,
            higher_mode_weight=0.0,
        )
        self.assertAlmostEqual(terms[-1], 0.16 - 0.04 - 0.002)

    def test_output_monitors_exclude_selected_fundamental(self):
        cfg = SimpleNamespace(
            monitor_x_out=6.0,
            monitor_span_z=1.8,
            source_span_y=2.4,
            input_wg_width=1.0,
            monitor_span_y_in=2.4,
            output_offset_y=2.0,
            output_wg_width=1.0,
            output_top_wg_width_um=None,
            output_bottom_wg_width_um=None,
            output_interface_width_um=1.5,
            output_top_interface_width_um=1.25,
            output_bottom_interface_width_um=1.45,
            monitor_span_y_out=1.4,
            monitor_span_y_out_top_um=None,
            monitor_span_y_out_bottom_um=None,
            align_waveguides_to_pixels=False,
        )
        with mock.patch.object(
            pbs_builder, "select_pol_band", side_effect=[1, 1]
        ):
            top, bottom, top_bands, bottom_bands = (
                pbs_builder.build_pbs_output_mode_mismatch_ports(
                    _FakeMP,
                    _FakeMPA,
                    sim=object(),
                    cfg=cfg,
                    parity=7,
                    pol="TE",
                    fcen=1.0 / 1.31,
                    max_mode=4,
                    monitor_span_y=2.2,
                )
            )
        self.assertEqual(top_bands, [2, 3, 4])
        self.assertEqual(bottom_bands, [2, 3, 4])
        self.assertEqual([coefficient.mode for coefficient in top], [2, 3, 4])
        self.assertEqual([coefficient.mode for coefficient in bottom], [2, 3, 4])
        self.assertTrue(all(coefficient.volume.size.y == 2.2 for coefficient in top + bottom))

    def test_reflection_monitor_counts_multiple_no_parity_bands(self):
        cfg = SimpleNamespace(
            monitor_x_in=-7.0,
            monitor_span_z=1.8,
            source_span_y=2.4,
            input_wg_width=1.0,
            monitor_span_y_in=2.4,
            output_offset_y=4.0,
            output_wg_width=1.0,
            output_top_wg_width_um=None,
            output_bottom_wg_width_um=None,
            output_interface_width_um=2.0,
            output_top_interface_width_um=1.8,
            output_bottom_interface_width_um=2.2,
            monitor_span_y_out=1.4,
            monitor_span_y_out_top_um=None,
            monitor_span_y_out_bottom_um=None,
            align_waveguides_to_pixels=False,
        )
        coefficients, bands = pbs_builder.build_pbs_input_reflection_ports(
            _FakeMP,
            _FakeMPA,
            sim=object(),
            cfg=cfg,
            max_mode=4,
            monitor_span_y=3.0,
        )
        self.assertEqual(bands, [1, 2, 3, 4])
        self.assertTrue(all(not coefficient.forward for coefficient in coefficients))
        self.assertTrue(all(coefficient.eig_parity == 0 for coefficient in coefficients))
        self.assertTrue(all(coefficient.volume.size.y == 3.0 for coefficient in coefficients))

    def test_softmin_is_zero_referenced_without_changing_branch_weights(self):
        score, short_weight, long_weight = _softmin_two(0.0, 0.0, 0.02)
        self.assertAlmostEqual(score, 0.0)
        self.assertAlmostEqual(short_weight, 0.5)
        self.assertAlmostEqual(long_weight, 0.5)

    def test_curriculum_warms_up_then_reaches_final_weights(self):
        kwargs = dict(
            warmup_step=30,
            strict_step=70,
            final_cross=1.5,
            final_reflect=0.2,
            final_higher_mode=0.25,
            final_throughput=0.4,
            start_cross=0.1,
            start_reflect=0.0,
            start_higher_mode=0.0,
            start_throughput=1.0,
        )
        warmup = _wdm_curriculum_weights(step=1, **kwargs)
        middle = _wdm_curriculum_weights(step=50, **kwargs)
        strict = _wdm_curriculum_weights(step=70, **kwargs)
        self.assertEqual(warmup["stage"], "throughput_warmup")
        self.assertAlmostEqual(warmup["cross_weight"], 0.1)
        self.assertAlmostEqual(middle["progress"], 0.5)
        self.assertAlmostEqual(middle["cross_weight"], 0.8)
        self.assertEqual(strict["stage"], "strict")
        self.assertAlmostEqual(strict["higher_mode_weight"], 0.25)
        self.assertAlmostEqual(strict["throughput_weight"], 0.4)

    def test_unit_pcgrad_does_not_sacrifice_either_channel(self):
        short = np.asarray([1.0, 0.0])
        long = np.asarray([-2.0, 1.0])
        combined, diagnostics = _combine_wdm_channel_gradients(
            short, long, mode="unit_pcgrad"
        )
        self.assertGreaterEqual(float(np.dot(combined, short)), -1e-12)
        self.assertGreaterEqual(float(np.dot(combined, long)), -1e-12)
        self.assertGreaterEqual(diagnostics["short_progress_dot"], -1e-12)
        self.assertGreaterEqual(diagnostics["long_progress_dot"], -1e-12)

    def test_12x12_padded_design_extent_is_fdtd_aligned(self):
        cfg = get_pbs_platform_config(
            "tfln_70_wdm_12x12_taper_if1p8_2p2_out1p0"
        )
        with mock.patch.dict("os.environ", {"RESOLUTION": "20"}):
            extent_x, extent_y = pbs_builder.get_design_extents_um(cfg)
        self.assertAlmostEqual(extent_x * 20, round(extent_x * 20))
        self.assertAlmostEqual(extent_y * 20, round(extent_y * 20))
        self.assertAlmostEqual(extent_x, 12.4)

    def test_16x12_wdm_has_uniform_one_micron_ports(self):
        cfg = get_pbs_platform_config("tfln_70_wdm_16x12_out1p0")
        size_x, size_y = pbs_builder.get_design_size_xy_um(cfg)
        pixel_x, pixel_y = pbs_builder.get_design_pixel_sizes_um(cfg)
        layout = pbs_builder.get_transverse_port_layout(cfg)

        self.assertEqual((size_x, size_y), (16.0, 12.0))
        self.assertEqual((cfg.grid_nx, cfg.grid_ny), (400, 300))
        self.assertEqual(cfg.sidewall_angle_deg, 0.0)
        self.assertAlmostEqual(pixel_x, 0.04)
        self.assertAlmostEqual(pixel_y, 0.04)
        self.assertAlmostEqual(layout["input_width_y"], 1.0)
        self.assertAlmostEqual(layout["output_top_width_y"], 1.0)
        self.assertAlmostEqual(layout["output_bottom_width_y"], 1.0)
        self.assertAlmostEqual(layout["output_top_interface_width_y"], 1.0)
        self.assertAlmostEqual(layout["output_bottom_interface_width_y"], 1.0)
        self.assertEqual(cfg.output_taper_length_um, 0.0)

        fixed_mask = pbs_builder.get_fixed_port_mask(cfg)
        # A cell-centred even grid cannot place both 1-um edges exactly on cell
        # boundaries (1 um is 25 pixels).  The fixed binary lead is therefore
        # conservative by at most one 40-nm cell; the analytic external ridge
        # remains exactly 1 um wide.
        self.assertLessEqual(
            abs(fixed_mask[0].sum() * pixel_y - 1.0), pixel_y + 1e-12
        )
        self.assertLessEqual(
            abs(fixed_mask[-1].sum() * pixel_y - 2.0), 2 * pixel_y + 1e-12
        )

    def test_12x12_original_64_platform_preserves_first_stage_physics(self):
        cfg = get_pbs_platform_config(
            "tfln_70_wdm_12x12_out1p0_vertical90_64"
        )
        size_x, size_y = pbs_builder.get_design_size_xy_um(cfg)
        pixel_x, pixel_y = pbs_builder.get_design_pixel_sizes_um(cfg)
        layout = pbs_builder.get_transverse_port_layout(cfg)

        self.assertEqual((size_x, size_y), (12.0, 12.0))
        self.assertEqual((cfg.grid_nx, cfg.grid_ny), (64, 64))
        self.assertEqual(cfg.resolution, 25)
        self.assertEqual(cfg.sidewall_angle_deg, 0.0)
        self.assertAlmostEqual(pixel_x, 0.1875)
        self.assertAlmostEqual(pixel_y, 0.1875)
        self.assertAlmostEqual(layout["input_width_y"], 1.0)
        self.assertAlmostEqual(layout["output_top_width_y"], 1.0)
        self.assertAlmostEqual(layout["output_bottom_width_y"], 1.0)
        self.assertAlmostEqual(layout["output_top_interface_width_y"], 1.0)
        self.assertAlmostEqual(layout["output_bottom_interface_width_y"], 1.0)
        self.assertEqual(cfg.output_taper_length_um, 0.0)
        self.assertEqual(cfg.fixed_port_extension_um, 1.0)

        fixed_mask = pbs_builder.get_fixed_port_mask(cfg)
        self.assertEqual(fixed_mask.shape, (64, 64))
        self.assertGreater(int(fixed_mask.sum()), 0)

    def test_12x12_xcut_zprop_changes_only_crystal_orientation(self):
        yprop = get_pbs_platform_config(
            "tfln_70_wdm_12x12_out1p0_vertical90_64"
        )
        zprop = get_pbs_platform_config(
            "tfln_70_wdm_12x12_out1p0_vertical90_64_xcut_zprop"
        )
        self.assertEqual(zprop.crystal_cut, "x-cut-z-prop")
        self.assertEqual(zprop.optic_axis, (1.0, 0.0, 0.0))
        ignored = {"name", "crystal_cut", "optic_axis"}
        for field_name in yprop.__dataclass_fields__:
            if field_name not in ignored:
                self.assertEqual(
                    getattr(zprop, field_name), getattr(yprop, field_name), field_name
                )

    def test_6x6_full_etch_changes_only_vertical_process_stack(self):
        partial = get_pbs_platform_config("tfln_70_xcut_zprop")
        full = get_pbs_platform_config("tfln_70_xcut_zprop_full_etch")

        self.assertEqual(full.design_region_thickness_um, 0.3)
        self.assertEqual(full.etch_depth_um, 0.3)
        self.assertEqual(full.slab_thickness_um, 0.0)
        self.assertEqual(full.waveguide_thickness_um, 0.3)
        self.assertEqual(full.fixed_port_extension_um, 0.5)
        self.assertGreater(int(pbs_builder.get_fixed_port_mask(full).sum()), 0)
        ignored = {
            "name",
            "design_region_thickness_um",
            "etch_depth_um",
            "slab_thickness_um",
            "waveguide_thickness_um",
            "fixed_port_extension_um",
        }
        for field_name in partial.__dataclass_fields__:
            if field_name not in ignored:
                self.assertEqual(
                    getattr(full, field_name),
                    getattr(partial, field_name),
                    field_name,
                )

    def test_run_specific_fixed_material_skeleton_is_enforced(self):
        cfg = get_pbs_platform_config("tfln_70_xcut_zprop_full_etch")
        skeleton = np.zeros((cfg.grid_nx, cfg.grid_ny), dtype=np.uint8)
        skeleton[cfg.grid_nx // 2, cfg.grid_ny // 2] = 1
        old_value = os.environ.get("PBS_FIXED_MATERIAL_MASK_NPZ")
        try:
            with tempfile.NamedTemporaryFile(suffix=".npz") as handle:
                np.savez(handle.name, mask=skeleton)
                os.environ["PBS_FIXED_MATERIAL_MASK_NPZ"] = handle.name
                fixed = pbs_builder.get_fixed_port_mask(cfg)
                self.assertTrue(fixed[cfg.grid_nx // 2, cfg.grid_ny // 2])
                density = np.zeros((cfg.grid_nx, cfg.grid_ny), dtype=float)
                enforced = pbs_builder.apply_fixed_port_mask(density, cfg)
                self.assertEqual(enforced[cfg.grid_nx // 2, cfg.grid_ny // 2], 1.0)
                nx, ny, nz = pbs_builder.get_sim_design_grid(cfg)
                gradient = np.ones((nx, ny, nz))
                projected = pbs_builder.project_design_gradient_to_structure(
                    gradient, cfg, density.shape
                )
                self.assertEqual(
                    projected[cfg.grid_nx // 2, cfg.grid_ny // 2], 0.0
                )
        finally:
            if old_value is None:
                os.environ.pop("PBS_FIXED_MATERIAL_MASK_NPZ", None)
            else:
                os.environ["PBS_FIXED_MATERIAL_MASK_NPZ"] = old_value

    def test_vertical_3d_extrusion_has_exact_gradient_map(self):
        base = get_pbs_platform_config("tfln_70_wdm_16x12_out1p0")
        cfg = replace(
            base,
            grid_nx=2,
            grid_ny=2,
            grid_nz=3,
            design_region_size_x_um=0.08,
            design_region_size_y_um=0.08,
            fixed_port_extension_um=0.0,
            sidewall_angle_deg=0.0,
        )
        density = np.asarray([[0.15, 0.35], [0.65, 0.85]])
        weights = pbs_builder.build_3d_process_weights(density, cfg)
        np.testing.assert_allclose(
            weights, np.repeat(density[:, :, None], cfg.grid_nz, axis=2)
        )

        material_grad = np.asarray(
            [
                [[1.0, 2.0, 3.0], [0.5, -1.0, 4.0]],
                [[-2.0, 1.5, 0.25], [3.0, 2.0, -0.5]],
            ]
        )
        projected = pbs_builder.project_design_gradient_to_structure(
            material_grad, cfg, density.shape
        )
        np.testing.assert_allclose(projected, material_grad.sum(axis=2))

        # Central finite differences verify the complete forward/reverse pair.
        eps = 1e-6
        numerical = np.zeros_like(density)
        for index in np.ndindex(density.shape):
            plus = density.copy()
            minus = density.copy()
            plus[index] += eps
            minus[index] -= eps
            loss_plus = np.sum(
                pbs_builder.build_3d_process_weights(plus, cfg) * material_grad
            )
            loss_minus = np.sum(
                pbs_builder.build_3d_process_weights(minus, cfg) * material_grad
            )
            numerical[index] = (loss_plus - loss_minus) / (2.0 * eps)
        np.testing.assert_allclose(projected, numerical, rtol=1e-8, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
