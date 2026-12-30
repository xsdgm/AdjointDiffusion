import unittest
from dataclasses import replace
import numpy as np
from autograd import grad
import autograd.numpy as anp
from guided_diffusion.process_mapping import offset_density
from guided_diffusion.pbs_platform import get_pbs_platform_config
from guided_diffusion.pbs_builder import (
    apply_fixed_port_mask,
    build_3d_process_weights,
    get_design_flare_margin_px,
    get_sim_design_grid,
    project_design_gradient_to_structure,
)


class ProcessMappingTests(unittest.TestCase):
    def test_constant_preserved(self):
        for density in (0., .2, .5, .8, 1.):
            x = np.full((24, 32), density)
            for offset in (-.08, 0., .038214, .08):
                np.testing.assert_allclose(offset_density(x, offset, .083333, .09375), x)

    def test_directional_derivative(self):
        rng = np.random.default_rng(52)
        x = rng.uniform(.1, .9, (16, 24))
        direction = rng.normal(size=x.shape)
        weights = rng.normal(size=x.shape)
        for offset in (-.038214, .038214):
            fun = lambda a: anp.sum(offset_density(a, offset, .083333, .09375) * weights)
            analytical = np.sum(grad(fun)(x) * direction)
            h = 1e-7
            numerical = (fun(x+h*direction)-fun(x-h*direction))/(2*h)
            np.testing.assert_allclose(analytical, numerical, rtol=1e-6, atol=1e-7)

    def test_binary_midplane_matches_3d(self):
        cfg = replace(get_pbs_platform_config(
            'tfln_xcut_300_150_wdm_top12x16_128x192_1310_1550_63_3d'),
            grid_nz=9)
        x = np.zeros((192, 128)); x[50:130, 40:90] = 1
        w = build_3d_process_weights(x, cfg)
        m = get_design_flare_margin_px(cfg)
        offset = .075*np.tan(np.deg2rad(27))
        expected = offset_density(x, offset, 16/192, 12/128)
        # Port bridges are outside this central comparison window.
        np.testing.assert_allclose(w[m+10:m+182, m+10:m+118, 4], expected[10:182,10:118])
        self.assertTrue(np.all(np.diff(w, axis=2) <= 1e-12))

    def test_slanted_3d_extrusion_has_exact_gradient_map(self):
        base = get_pbs_platform_config('tfln_xcut_zprop_600_pbs_3d_12x12_128')
        cfg = replace(
            base,
            grid_nx=8,
            grid_ny=8,
            grid_nz=4,
            design_region_size_um=1.6,
            design_region_size_x_um=1.6,
            design_region_size_y_um=1.6,
            fixed_port_extension_um=0.2,
        )
        rng = np.random.default_rng(123)
        density = rng.uniform(0.1, 0.9, (cfg.grid_nx, cfg.grid_ny))
        density = density + 1e-3 * np.arange(density.size).reshape(density.shape)
        material_grad = rng.normal(size=get_sim_design_grid(cfg))

        projected = project_design_gradient_to_structure(
            material_grad, cfg, density.shape, struct=density
        )

        eps = 1e-7
        numerical = np.zeros_like(density)
        for idx in np.ndindex(density.shape):
            plus = density.copy()
            minus = density.copy()
            plus[idx] += eps
            minus[idx] -= eps
            loss_plus = np.sum(
                build_3d_process_weights(apply_fixed_port_mask(plus, cfg), cfg) * material_grad
            )
            loss_minus = np.sum(
                build_3d_process_weights(apply_fixed_port_mask(minus, cfg), cfg) * material_grad
            )
            numerical[idx] = (loss_plus - loss_minus) / (2.0 * eps)

        np.testing.assert_allclose(projected, numerical, rtol=1e-6, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
