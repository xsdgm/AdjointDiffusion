import importlib.util
import math
from pathlib import Path
import unittest


SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "watch_wdm_pilot_resume.py"
SPEC = importlib.util.spec_from_file_location("watch_wdm_pilot_resume", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class PilotGateTests(unittest.TestCase):
    def setUp(self):
        # Five-row shape of the observed pilot: the first guided update dips,
        # then both the total objective and the worst branch recover.
        values = [
            (-0.0010367, -0.0053185, 0.0014111),
            (-0.0025654, -0.0089109, 0.0023566),
            (-0.0013904, -0.0076124, 0.0036941),
            (-0.0016814, -0.0063292, 0.0001014),
            (-0.0012518, -0.0074459, 0.0038341),
        ]
        self.rows = [
            {
                "fom": str(fom),
                "wdm_short_fom": str(short_fom),
                "wdm_long_fom": str(long_fom),
            }
            for fom, short_fom, long_fom in values
        ]

    def test_current_recovering_pilot_passes_post_warmup_gate(self):
        summary, reasons = MODULE.evaluate_pilot(
            self.rows, pilot_steps=5, warmup_steps=1, window_steps=2
        )
        self.assertEqual(reasons, [])
        values = dict(item.split("=", 1) for item in summary)
        self.assertGreater(float(values["fom_window_delta"]), 0.0)
        self.assertGreater(float(values["worst_margin_window_delta"]), 0.0)

    def test_declining_recent_window_stops(self):
        rows = [dict(row) for row in self.rows]
        for index in (3, 4):
            rows[index]["fom"] = "-1"
            rows[index]["wdm_short_fom"] = "-1"
        _, reasons = MODULE.evaluate_pilot(
            rows, pilot_steps=5, warmup_steps=1, window_steps=2
        )
        self.assertEqual(len(reasons), 2)

    def test_nonfinite_metric_stops(self):
        rows = [dict(row) for row in self.rows]
        rows[-1]["fom"] = str(math.nan)
        _, reasons = MODULE.evaluate_pilot(
            rows, pilot_steps=5, warmup_steps=1, window_steps=2
        )
        self.assertEqual(reasons, ["pilot metrics contain non-finite values"])

    def _mode_rows(self, higher_values, weight="0.25", count="4"):
        return [
            {
                "wdm_short_higher_mode": str(short),
                "wdm_long_higher_mode": str(long),
                "wdm_higher_mode_weight": weight,
                "wdm_higher_mode_count": count,
                "wdm_higher_mode_span_y_um": "2.2",
            }
            for short, long in higher_values
        ]

    def _mode_metric_rows(self, desired_values):
        rows = [dict(row) for row in self.rows]
        for row, (short, long) in zip(rows, desired_values):
            row["wdm_short_desired"] = str(short)
            row["wdm_long_desired"] = str(long)
        return rows

    def test_active_mode_penalty_and_stable_purity_pass(self):
        rows = self._mode_metric_rows([(0.1, 0.1)] * 5)
        mode_rows = self._mode_rows([
            (0.04, 0.04),
            (0.04, 0.04),
            (0.035, 0.035),
            (0.03, 0.03),
            (0.025, 0.025),
        ])
        summary, reasons = MODULE.evaluate_mode_diagnostics(
            rows, mode_rows, pilot_steps=5
        )
        self.assertEqual(reasons, [])
        values = dict(item.split("=", 1) for item in summary)
        self.assertGreater(float(values["mode_purity_window_delta"]), 0.0)

    def test_inactive_mode_penalty_stops(self):
        rows = self._mode_metric_rows([(0.1, 0.1)] * 5)
        mode_rows = self._mode_rows([(0.04, 0.04)] * 5, weight="0")
        _, reasons = MODULE.evaluate_mode_diagnostics(
            rows, mode_rows, pilot_steps=5
        )
        self.assertIn(
            "higher-mode penalty was not active for every pilot step", reasons
        )

    def test_large_mode_purity_drop_stops(self):
        rows = self._mode_metric_rows([(0.1, 0.1)] * 5)
        mode_rows = self._mode_rows([
            (0.01, 0.01),
            (0.01, 0.01),
            (0.01, 0.01),
            (0.2, 0.2),
            (0.2, 0.2),
        ])
        _, reasons = MODULE.evaluate_mode_diagnostics(
            rows, mode_rows, pilot_steps=5, purity_tolerance=0.05
        )
        self.assertIn(
            "recent worst mode purity fell beyond the allowed tolerance", reasons
        )

    def _crosstalk_rows(self, values):
        rows = [dict(row) for row in self.rows]
        for row, (short_desired, short_cross, long_desired, long_cross) in zip(
            rows, values
        ):
            row.update({
                "wdm_short_desired": str(short_desired),
                "wdm_short_cross": str(short_cross),
                "wdm_long_desired": str(long_desired),
                "wdm_long_cross": str(long_cross),
            })
        return rows

    def test_crosstalk_recovery_with_preserved_throughput_passes(self):
        rows = self._crosstalk_rows([
            (0.10, 0.06, 0.12, 0.08),
            (0.10, 0.055, 0.12, 0.075),
            (0.10, 0.050, 0.12, 0.070),
            (0.10, 0.040, 0.12, 0.055),
            (0.10, 0.035, 0.12, 0.050),
        ])
        summary, reasons = MODULE.evaluate_crosstalk_diagnostics(rows, 5)
        self.assertEqual(reasons, [])
        values = dict(item.split("=", 1) for item in summary)
        self.assertGreater(float(values["short_er_window_delta_db"]), 0.0)
        self.assertGreater(float(values["long_er_window_delta_db"]), 0.0)

    def test_declining_er_stops_crosstalk_pilot(self):
        rows = self._crosstalk_rows([
            (0.10, 0.04, 0.12, 0.05),
            (0.10, 0.04, 0.12, 0.05),
            (0.10, 0.04, 0.12, 0.05),
            (0.10, 0.07, 0.12, 0.09),
            (0.10, 0.07, 0.12, 0.09),
        ])
        _, reasons = MODULE.evaluate_crosstalk_diagnostics(rows, 5)
        self.assertIn("recent 1310 nm extinction ratio did not recover", reasons)
        self.assertIn("recent 1550 nm extinction ratio did not recover", reasons)

    def test_throughput_collapse_stops_crosstalk_pilot(self):
        rows = self._crosstalk_rows([
            (0.10, 0.05, 0.12, 0.06),
            (0.10, 0.05, 0.12, 0.06),
            (0.10, 0.05, 0.12, 0.06),
            (0.04, 0.01, 0.05, 0.01),
            (0.04, 0.01, 0.05, 0.01),
        ])
        _, reasons = MODULE.evaluate_crosstalk_diagnostics(rows, 5)
        self.assertIn(
            "recent desired throughput fell beyond the allowed limit", reasons
        )


if __name__ == "__main__":
    unittest.main()
