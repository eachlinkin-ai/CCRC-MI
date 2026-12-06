"""Synthetic, CPU-only checks; no data downloads or training."""
from __future__ import annotations

import itertools
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit_dataset import MOTOR_IDX
from cluster_resampling import crossed_cluster_samples
from conditional_geometry_matching_analysis import control_views
from counterfactual_ops import remove_artifact_low_frequency, remove_artifact_muscle_band, remove_task_erd_ers
from frequency_aligned_artifact_validation import matched_views, response
from spatial_nulls import geometry_nulls
from train_audit_sota_loso import ARCHITECTURE_MODEL_BUILDERS, HealthStabilizedEEGNetAdapter


class AuditSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(17)
        cls.x = np.random.default_rng(17).normal(size=(8, 22, 1000)).astype(np.float32)

    def test_all_18_final_model_builders(self):
        builders = {k: v for k, v in ARCHITECTURE_MODEL_BUILDERS.items() if k != "fbcnetofficial"}
        self.assertEqual(len(builders), 18)
        for name, (_, builder) in builders.items():
            with self.subTest(model=name):
                model = builder(n_channels=22, n_times=1000, n_classes=4).eval()
                self.assertNotIsInstance(model, HealthStabilizedEEGNetAdapter)
                with torch.no_grad():
                    output = model(torch.from_numpy(self.x[:2]))
                self.assertEqual(tuple(output.shape), (2, 4))
                self.assertTrue(torch.isfinite(output).all())

    def test_total_variation_response(self):
        p = np.asarray([[0.6, 0.4], [1.0, 0.0]])
        q = np.asarray([[0.4, 0.6], [0.0, 1.0]])
        _, tv, _ = response(p, q)
        np.testing.assert_allclose(tv, [0.2, 1.0])
        np.testing.assert_array_equal(response(p, p)[1], 0.0)

    def test_operator_trial_independence(self):
        before = self.x.copy()
        for operator in [remove_task_erd_ers, remove_artifact_low_frequency, remove_artifact_muscle_band]:
            with self.subTest(operator=operator.__name__):
                batch = operator(self.x, 250.0)
                singles = np.concatenate([operator(x[None], 250.0) for x in self.x])
                np.testing.assert_allclose(batch, singles, rtol=1e-6, atol=1e-6)
                self.assertTrue(np.isfinite(batch).all())
        np.testing.assert_array_equal(self.x, before)
        untouched = np.setdiff1d(np.arange(22), MOTOR_IDX)
        np.testing.assert_array_equal(remove_task_erd_ers(self.x, 250.0)[:, untouched], self.x[:, untouched])

    def test_geometry_control_energy(self):
        target = remove_artifact_muscle_band(self.x, 250.0)
        controls = control_views(self.x, target)
        self.assertEqual(controls.shape, (8, 7, 22, 1000))
        for item in geometry_nulls():
            self.assertEqual(sorted(item.permutation.tolist()), list(range(22)))
        delta = (target - self.x).astype(np.float64)
        control_delta = controls.astype(np.float64) - self.x[:, None]
        expected = np.broadcast_to(np.linalg.norm(delta.reshape(8, -1), axis=1)[:, None], (8, 7))
        np.testing.assert_allclose(np.linalg.norm(control_delta.reshape(8, 7, -1), axis=2), expected, rtol=1e-6)

    def test_final_view_top_three(self):
        source, val, test = self.x[:4], self.x[4:6], self.x[6:]
        target_val = remove_artifact_muscle_band(val, 250.0)
        target_test = remove_artifact_muscle_band(test, 250.0)
        selected, diagnostics = matched_views(source, val, test, target_val, target_test, 250.0)
        self.assertEqual(selected.shape, (2, 3, 22, 1000))
        self.assertTrue(np.isfinite(selected).all())
        self.assertLessEqual(diagnostics["selected_composite_distance"], diagnostics["all_composite_distance"] + 1e-10)

    def test_crossed_bootstrap_preserves_paired_conditions(self):
        frame = pd.DataFrame(itertools.product(["a", "b"], [1, 2], [7, 8], [0.25, 0.5]), columns=["model_id", "fold_id", "seed", "q"])
        first = crossed_cluster_samples(frame, samples=5, seed=17)
        second = crossed_cluster_samples(frame, samples=5, seed=17)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)
            sample = frame.iloc[a]
            for _, group in sample.groupby(["model_id", "fold_id", "seed"]):
                self.assertEqual(group.q.eq(0.25).sum(), group.q.eq(0.5).sum())


if __name__ == "__main__":
    unittest.main()
