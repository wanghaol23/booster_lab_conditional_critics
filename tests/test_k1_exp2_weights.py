"""CPU unit tests for K1 Exp 2 balanced MotionWeight override."""

import glob
import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "rsl_rl") not in sys.path:
    sys.path.insert(0, str(ROOT / "rsl_rl"))

import numpy as np  # noqa: E402
from rsl_rl.utils.motion_loader import AMPLoader  # noqa: E402


class TestK1Exp2MotionWeights(unittest.TestCase):
    def setUp(self):
        self.motion_dir = ROOT / "legged_lab" / "envs" / "booster" / "datasets" / "k1_motion_amp"
        self.motion_files = sorted(glob.glob(str(self.motion_dir / "*.txt")))
        diag_path = ROOT / "docs" / "k1_amp_data_diagnosis.json"
        self.exp2_weights = json.loads(diag_path.read_text(encoding="utf-8"))["exp2_motion_weights"]

    def test_baseline_weights_stay_uniform(self):
        loader = AMPLoader(
            device="cpu",
            time_between_frames=0.02,
            num_preload_transitions=100,
            preload_transition_steps=5,
            motion_files=self.motion_files,
            joint_size=20,
            target_end_size=12,
            motion_weights_override=None,
        )
        expected = 1.0 / len(self.motion_files)
        np.testing.assert_allclose(loader.trajectory_weights, expected, atol=1e-6)

    def test_exp2_weights_rebalance_families(self):
        loader = AMPLoader(
            device="cpu",
            time_between_frames=0.02,
            num_preload_transitions=100,
            preload_transition_steps=5,
            motion_files=self.motion_files,
            joint_size=20,
            target_end_size=12,
            motion_weights_override=self.exp2_weights,
        )
        self.assertAlmostEqual(float(loader.trajectory_weights.sum()), 1.0, places=6)

        def family_prob(prefix):
            return sum(
                float(w)
                for mf, w in zip(self.motion_files, loader.trajectory_weights)
                if os.path.basename(mf).startswith(prefix)
            )

        self.assertAlmostEqual(family_prob("JZB1"), 0.26, places=2)
        self.assertAlmostEqual(family_prob("YDZQ"), 0.18, places=2)
        self.assertAlmostEqual(family_prob("PB_"), 0.12, places=2)
        self.assertAlmostEqual(family_prob("Stand"), 0.11, places=2)
        self.assertAlmostEqual(family_prob("ZL_"), 0.17, places=2)
        self.assertAlmostEqual(family_prob("HT"), 0.16, places=2)


if __name__ == "__main__":
    unittest.main()
