import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from guided_diffusion.guidance_utils import (
    PBS_SELECTION_METRIC,
    WDM_SELECTION_METRIC,
    exact_vjp,
    legacy_wdm_margin_from_meta,
    pbs_worst_margin,
    selection_metric_for_sim_type,
    wdm_worst_margin,
)
from guided_diffusion.simulation import _parse_pbs_band_wavelengths, _softmin_two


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

    def test_pbs_worst_margin_and_softmin_prevent_single_port_collapse(self):
        self.assertEqual(pbs_worst_margin(-0.17, 0.70), -0.17)
        self.assertEqual(selection_metric_for_sim_type("pbs"), PBS_SELECTION_METRIC)
        # When TE lags badly behind TM, softmin focuses gradient weight onto TE.
        score, w_te, w_tm = _softmin_two(-0.17, 0.70, tau=0.05, sum_weight=0.1)
        self.assertLess(score, 0.0)
        self.assertGreater(w_te, 10.0 * w_tm)
        # Balanced dual-port PBS beats a single-port collapsed design.
        balanced_score, _, _ = _softmin_two(0.35, 0.35, tau=0.05, sum_weight=0.1)
        self.assertGreater(balanced_score, score)

    def test_parse_pbs_band_wavelengths_orders_ascending_frequencies(self):
        wls, freqs = _parse_pbs_band_wavelengths("1.51, 1.59, 1.55")
        self.assertEqual(wls, (1.59, 1.55, 1.51))
        self.assertEqual(freqs, (1.0 / 1.59, 1.0 / 1.55, 1.0 / 1.51))
        self.assertEqual(_parse_pbs_band_wavelengths(""), ((), ()))
        with self.assertRaises(ValueError):
            _parse_pbs_band_wavelengths("1.55,-0.1")

    def test_refine_pbs_two_stage_dry_run_and_default_filter_radius(self):
        from guided_diffusion.pbs_platform import get_pbs_platform_config
        from scripts.pbs.refine_pbs_two_stage import compute_default_filter_radius_um

        cfg = get_pbs_platform_config("tfln_xcut_zprop_600_pbs_3d_12x12_128")
        radius_um = compute_default_filter_radius_um(cfg, 100.0)
        # 100 nm bottom void + 2 * 400 nm * tan(20 deg) ~= 391.18 nm
        self.assertAlmostEqual(radius_um, 0.391176, places=4)

        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            init_npz = tmp / "init.npz"
            out_dir = tmp / "out"
            arr = (np.ones((1, 128, 128, 1), dtype=np.uint8) * 255)
            arr[0, 30:90, 20:50, 0] = 0
            np.savez(init_npz, arr_0=arr)
            repo_root = Path(__file__).resolve().parents[1]
            res = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "scripts/pbs/refine_pbs_two_stage.py"),
                    "--init-npz",
                    str(init_npz),
                    "--out-dir",
                    str(out_dir),
                    "--platform",
                    "tfln_xcut_zprop_600_pbs_2d_12x12_128",
                    "--dry-run",
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("dry-run passed", res.stdout)
            self.assertEqual((out_dir / "status.txt").read_text().strip(), "dry-run-completed")

    def test_band_cache_key_isolates_resolution_changes(self):
        import os
        from types import SimpleNamespace
        from guided_diffusion.pbs_builder import _pbs_band_cache_key
        from guided_diffusion.pbs_platform import get_pbs_platform_config

        cfg = get_pbs_platform_config("tfln_xcut_zprop_600_pbs_3d_12x12_128")
        vol = SimpleNamespace(
            center=SimpleNamespace(x=-8.0, y=0.0, z=0.0),
            size=SimpleNamespace(x=0.0, y=2.4, z=2.2),
        )
        old_res = os.environ.get("RESOLUTION")
        try:
            os.environ["RESOLUTION"] = "10"
            k10 = _pbs_band_cache_key(cfg, 1.0 / 1.55, vol, "TE", 2)
            os.environ["RESOLUTION"] = "15"
            k15 = _pbs_band_cache_key(cfg, 1.0 / 1.55, vol, "TE", 2)
            self.assertNotEqual(k10, k15)
        finally:
            if old_res is None:
                os.environ.pop("RESOLUTION", None)
            else:
                os.environ["RESOLUTION"] = old_res

    def test_connected_pbs_init_and_latent_warm_start_dry_run(self):
        from guided_diffusion.pbs_platform import get_pbs_platform_config
        from scripts.pbs.make_connected_pbs_init import build_connected_pbs_init

        cfg = get_pbs_platform_config("tfln_xcut_zprop_600_pbs_3d_12x12_128")
        density, meta = build_connected_pbs_init(cfg)
        self.assertEqual(density.shape, (128, 128))
        self.assertTrue(meta["connected_input_to_top"])
        self.assertTrue(meta["connected_input_to_bottom"])
        self.assertGreater(meta["fill_gt_0p5"], 0.25)

        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            init_npz = tmp / "connected_init.npz"
            state_npz = tmp / "refine_state.npz"
            out_dir = tmp / "warm_out"
            np.savez(
                init_npz,
                arr_0=np.rint(density * 255.0).astype(np.uint8)[None, :, :, None],
            )
            np.savez(state_npz, latent=density)
            repo_root = Path(__file__).resolve().parents[1]
            res = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "scripts/pbs/refine_pbs_two_stage.py"),
                    "--init-npz",
                    str(init_npz),
                    "--init-from-latent-state",
                    str(state_npz),
                    "--out-dir",
                    str(out_dir),
                    "--platform",
                    "tfln_xcut_zprop_600_pbs_3d_12x12_128",
                    "--dry-run",
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("dry-run passed", res.stdout)

    def test_pbs_sim_without_redundant_update_design_and_source_width(self):
        import os
        from guided_diffusion.simulation import pbs_sim

        old_sw = os.environ.get("PBS_SOURCE_WIDTH")
        old_rt = os.environ.get("PBS_MAX_RUN_TIME")
        old_fwd_rt = os.environ.get("PBS_FORWARD_MAX_RUN_TIME")
        old_decay = os.environ.get("PBS_DECAY_BY")
        try:
            os.environ["PBS_SOURCE_WIDTH"] = "0.8"
            os.environ["PBS_FORWARD_MAX_RUN_TIME"] = "25"
            os.environ["PBS_MAX_RUN_TIME"] = "25"
            os.environ["PBS_DECAY_BY"] = "1e-11"
            arr = np.full((64, 64), 0.55, dtype=float)
            fom, grad = pbs_sim(
                arr,
                t=0,
                exp_name="unit_test_pbs_opt",
                prop_dir="pbs",
                platform="tfln_xcut_zprop_600_pbs_2d_6x6",
                grad_blur_sigma_px=0.0,
                need_gradient=True,
            )
            fom_fwd, grad_fwd = pbs_sim(
                arr,
                t=0,
                exp_name="unit_test_pbs_opt_fwd",
                prop_dir="pbs",
                platform="tfln_xcut_zprop_600_pbs_2d_6x6",
                grad_blur_sigma_px=0.0,
                need_gradient=False,
            )
            self.assertTrue(np.isfinite(float(fom)))
            self.assertAlmostEqual(float(fom), float(fom_fwd), places=6)
            self.assertEqual(np.asarray(grad).shape, (64, 64))
            self.assertGreater(float(np.linalg.norm(grad)), 0.0)
            self.assertEqual(float(np.linalg.norm(grad_fwd)), 0.0)
        finally:
            for k, v in (
                ("PBS_SOURCE_WIDTH", old_sw),
                ("PBS_MAX_RUN_TIME", old_rt),
                ("PBS_FORWARD_MAX_RUN_TIME", old_fwd_rt),
                ("PBS_DECAY_BY", old_decay),
            ):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_pbs_paper_minimax_penalizes_dead_ports(self):
        import os
        from guided_diffusion.simulation import (
            LAST_PBS_METRICS,
            _paper_minimax_channel_score,
            _softmin_two,
            pbs_sim,
        )

        # Dead ports (0%/0%) must score strictly worse than guided routing (45%/5%).
        dead_ch = float(_paper_minimax_channel_score(np, 0.0, 0.0, 0.5, 0.15, 0.10))
        good_ch = float(_paper_minimax_channel_score(np, 0.45, 0.05, 0.5, 0.15, 0.10))
        dead_score, _, _ = _softmin_two(dead_ch, dead_ch, 0.10, sum_weight=0.25)
        good_score, _, _ = _softmin_two(good_ch, good_ch, 0.10, sum_weight=0.25)
        self.assertLess(dead_score, -1.8)
        self.assertGreater(good_score, dead_score + 0.5)

        env_keys = (
            "PBS_OBJECTIVE",
            "PBS_SOURCE_WIDTH",
            "PBS_FORWARD_MAX_RUN_TIME",
            "PBS_MAX_RUN_TIME",
            "PBS_DECAY_BY",
            "PBS_PAPER_TARGET_ERROR_SCALE",
            "PBS_PAPER_CROSSTALK_SCALE",
            "PBS_PAPER_SMOOTHMAX_TAU",
            "PBS_PAPER_SUM_WEIGHT",
        )
        saved = {k: os.environ.get(k) for k in env_keys}
        try:
            os.environ["PBS_OBJECTIVE"] = "paper_minimax"
            os.environ["PBS_SOURCE_WIDTH"] = "0.8"
            os.environ["PBS_FORWARD_MAX_RUN_TIME"] = "25"
            os.environ["PBS_MAX_RUN_TIME"] = "25"
            os.environ["PBS_DECAY_BY"] = "1e-11"
            os.environ["PBS_PAPER_TARGET_ERROR_SCALE"] = "0.5"
            os.environ["PBS_PAPER_CROSSTALK_SCALE"] = "0.15"
            os.environ["PBS_PAPER_SMOOTHMAX_TAU"] = "0.10"
            os.environ["PBS_PAPER_SUM_WEIGHT"] = "0.25"
            arr = np.full((64, 64), 0.55, dtype=float)
            fom, grad = pbs_sim(
                arr,
                t=0,
                exp_name="unit_test_pbs_pm",
                prop_dir="pbs",
                platform="tfln_xcut_zprop_600_pbs_2d_6x6",
                grad_blur_sigma_px=0.0,
                need_gradient=True,
            )
            fom_fwd, grad_fwd = pbs_sim(
                arr,
                t=0,
                exp_name="unit_test_pbs_pm_fwd",
                prop_dir="pbs",
                platform="tfln_xcut_zprop_600_pbs_2d_6x6",
                grad_blur_sigma_px=0.0,
                need_gradient=False,
            )
            self.assertTrue(np.isfinite(float(fom)))
            self.assertAlmostEqual(float(fom), float(fom_fwd), places=6)
            self.assertEqual(LAST_PBS_METRICS["pbs_objective"], "paper_minimax")
            self.assertEqual(
                LAST_PBS_METRICS["selection_metric"],
                "pbs_paper_normalized_minimax_v1",
            )
            self.assertAlmostEqual(
                float(LAST_PBS_METRICS["selection_fom"]), float(fom), places=6
            )
            self.assertGreater(float(np.linalg.norm(grad)), 0.0)
            self.assertEqual(float(np.linalg.norm(grad_fwd)), 0.0)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
