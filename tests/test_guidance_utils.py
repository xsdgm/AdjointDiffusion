import tempfile
from pathlib import Path
import unittest

import torch

from guided_diffusion.guidance_utils import (
    WDM_SELECTION_METRIC,
    exact_vjp,
    legacy_wdm_margin_from_meta,
    selection_metric_for_sim_type,
    wdm_worst_margin,
)


class GuidanceUtilsTests(unittest.TestCase):
    def test_wdm_selection_uses_weaker_margin(self):
        self.assertEqual(wdm_worst_margin(0.2, -0.1), -0.1)
        self.assertEqual(selection_metric_for_sim_type("wdm"), WDM_SELECTION_METRIC)
        self.assertIsNone(selection_metric_for_sim_type("polarizer"))

    def test_exact_vjp_matches_explicit_jacobian(self):
        def function(value):
            return torch.sin(value) + value.square() + value.mean()

        x = torch.tensor(
            [[0.2, -0.5], [1.1, 0.7]], dtype=torch.float64, requires_grad=True
        )
        cotangent = torch.tensor(
            [[1.0, -0.3], [0.4, 0.8]], dtype=torch.float64
        )
        actual = exact_vjp(function(x), x, cotangent)

        x_for_jacobian = x.detach().clone().requires_grad_(True)
        jacobian = torch.autograd.functional.jacobian(function, x_for_jacobian)
        expected = torch.matmul(
            cotangent.reshape(1, -1),
            jacobian.reshape(cotangent.numel(), x.numel()),
        ).reshape_as(x)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_legacy_wdm_metadata_migrates_strict_score(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best_structure_meta.txt"
            path.write_text("wdm_short_fom=0.002\nwdm_long_fom=0.001\n")
            self.assertEqual(legacy_wdm_margin_from_meta(path), 0.001)


if __name__ == "__main__":
    unittest.main()
