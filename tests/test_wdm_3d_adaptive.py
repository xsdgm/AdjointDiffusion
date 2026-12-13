"""Fast checks for the gradient gate and topology-preserving continuation."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.wdm.handoff_3d_levelset import passing, identity
from scripts.wdm.refine_wdm_3d_adaptive import component_correspondence, validate_gate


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


if __name__ == '__main__':
    unittest.main()
