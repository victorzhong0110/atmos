"""Opt-in tests for the procedural latent diagnostic (requires numpy + torch)."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@unittest.skipUnless(
    os.environ.get("ATMOS_TEST_DIAGNOSTIC") == "1",
    "set ATMOS_TEST_DIAGNOSTIC=1 to run latent diagnostic tests",
)
class LatentDiagnosticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from diagnostics import latent_control as lc

        cls.lc = lc
        cls.dynamics = lc.generate_dynamics()
        cls.conversations = lc.generate_conversations(cls.dynamics)
        cls.probe_inputs = lc.generate_probe_inputs()

    def test_dynamics_bounded_and_history_sensitive(self):
        lc = self.lc
        import numpy as np

        weights = self.dynamics["W"]
        self.assertEqual(weights.shape, (6, 6))
        radius = float(np.max(np.abs(np.linalg.eigvals(weights))))
        self.assertAlmostEqual(radius, 0.9, places=6)

        rng = np.random.default_rng(7)
        inputs = rng.uniform(-1.0, 1.0, size=(10, 4))
        y_history, z_history = lc.simulate(self.dynamics, inputs, True)
        y_current, z_current = lc.simulate(self.dynamics, inputs, False)
        self.assertEqual(y_history.shape, (10, 8))
        self.assertEqual(z_history.shape, (10, 6))
        self.assertTrue(np.all(np.abs(y_history) <= 1.0))
        self.assertTrue(np.all(np.abs(z_history) <= 1.0))
        self.assertTrue(np.all(np.abs(y_current) <= 1.0))
        self.assertTrue(np.all(np.abs(z_current) <= 1.0))
        self.assertGreater(
            float(np.abs(y_history - y_current).max()), 1e-4
        )

    def test_probe_matched_current_and_target_gap(self):
        lc = self.lc
        import numpy as np

        history_rows, history_gap = lc.build_probe_targets(
            self.probe_inputs, self.dynamics, True
        )
        current_rows, current_gap = lc.build_probe_targets(
            self.probe_inputs, self.dynamics, False
        )
        self.assertEqual(len(history_rows), lc.PROBE_PAIRS * 2)
        for index in range(0, len(history_rows), 2):
            x_a = history_rows[index]["x"]
            x_b = history_rows[index + 1]["x"]
            self.assertTrue(np.array_equal(x_a[-1], x_b[-1]))
            self.assertTrue(
                np.array_equal(
                    current_rows[index]["y"], current_rows[index + 1]["y"]
                )
            )
        self.assertGreater(history_gap["max_abs_across_pairs"], 0.0)
        self.assertGreater(history_gap["min_pair_max_abs"], 0.0)
        self.assertEqual(current_gap["max_abs_across_pairs"], 0.0)
        # Identity lower bound compares targets with themselves; it is not
        # an analytic oracle or an independent verification of the generator.
        targets = np.stack([row["y"] for row in history_rows], axis=0)
        lower_bound = lc.build_identity_lower_bound(
            "history_dependent", {"val": {"y": targets}}, history_rows
        )
        self.assertEqual(lower_bound["val"]["mae"], 0.0)
        self.assertEqual(lower_bound["val"]["normalized_mae"], 0.0)
        self.assertEqual(lower_bound["probe"]["mae"], 0.0)
        self.assertIn("identity lower bound", lower_bound["note"])
        self.assertIn("not an analytic oracle", lower_bound["note"])

    def test_group_held_out_split_and_nested_subsets(self):
        lc = self.lc

        val_groups = {
            conv["group_id"]
            for conv in self.conversations
            if conv["split"] == "val"
        }
        test_groups = {
            conv["group_id"]
            for conv in self.conversations
            if conv["split"] == "test"
        }
        train_groups = {
            conv["group_id"]
            for conv in self.conversations
            if conv["split"] == "train"
        }
        self.assertEqual(val_groups, {0, 1})
        self.assertEqual(test_groups, {2, 3})
        self.assertEqual(len(train_groups), 32)
        self.assertFalse(val_groups & train_groups)
        self.assertFalse(test_groups & train_groups)
        self.assertFalse(val_groups & test_groups)
        self.assertEqual(len(self.conversations), 288)

        for seed in (0, 1, 2):
            groups_16 = set(lc.select_train_groups(seed, 16))
            groups_64 = set(lc.select_train_groups(seed, 64))
            groups_256 = set(lc.select_train_groups(seed, 256))
            self.assertEqual(len(groups_16), 2)
            self.assertEqual(len(groups_64), 8)
            self.assertEqual(len(groups_256), 32)
            self.assertTrue(groups_16 <= groups_64 <= groups_256)
            self.assertFalse(groups_256 & (val_groups | test_groups))

    def test_neural_models_forward_bounds_and_gru_reset(self):
        lc = self.lc
        import torch

        torch.manual_seed(0)
        x = torch.rand(3, 10, lc.INPUT_DIM) * 2.0 - 1.0
        for model_cls in (lc.MLPController, lc.GRUController):
            with self.subTest(model=model_cls.__name__):
                model = model_cls().eval()
                with torch.no_grad():
                    out = model(x)
                self.assertEqual(tuple(out.shape), (3, 10, 8))
                self.assertTrue(torch.isfinite(out).all())
                self.assertLessEqual(out.abs().max().item(), 1.0)
                if model_cls is lc.GRUController:
                    with torch.no_grad():
                        alone = model(x[:1])
                        first_in_batch = model(x)[:1]
                    self.assertTrue(
                        torch.allclose(alone, first_in_batch, atol=1e-6)
                    )

    def test_metric_normalization_and_zero_baseline(self):
        lc = self.lc
        import numpy as np

        targets = np.array(
            [[[0.5, -0.5] * 4, [-0.5, 0.5] * 4]], dtype=np.float64
        )
        zeros = np.zeros_like(targets)
        metrics = lc.compute_metrics(zeros, targets)
        self.assertAlmostEqual(
            metrics["normalized_mae"],
            metrics["mae"] / metrics["target_std"],
        )
        self.assertAlmostEqual(
            metrics["target_variance"],
            float(targets.reshape(-1).var()),
        )
        self.assertAlmostEqual(
            metrics["prediction_target_scale_ratio"], 0.0
        )

    def test_tiny_diagnostic_is_complete_and_deterministic(self):
        lc = self.lc
        import json

        first = lc.run_diagnostic(
            epochs=2, sample_sizes=(16,), seeds=(0,)
        )
        second = lc.run_diagnostic(
            epochs=2, sample_sizes=(16,), seeds=(0,)
        )
        self.assertEqual(
            json.dumps(first, sort_keys=True),
            json.dumps(second, sort_keys=True),
        )
        self.assertEqual(first["schema"], "p2-latent-diagnostic-v2")
        self.assertEqual(
            set(first["provenance"]),
            {
                "kind",
                "real_agent_traces",
                "human_ratings",
                "semantic_claims",
                "uses_p1_evaluation_probes",
                "modifies_existing_fixture_or_results",
                "uses_direct_latent_inputs",
                "uses_minilm",
            },
        )
        self.assertFalse(first["provenance"]["uses_minilm"])
        self.assertTrue(first["provenance"]["uses_direct_latent_inputs"])
        for task in lc.TASKS:
            lower_bound = first["identity_lower_bound"][task]
            for split in ("train", "val", "test", "probe"):
                self.assertEqual(lower_bound[split]["mae"], 0.0)
            self.assertIn("identity lower bound", lower_bound["note"])
            self.assertEqual(
                first["probes"][task]["identity_lower_bound"]["mae"], 0.0
            )
            stats = first["target_stats"][task]
            self.assertGreater(stats["val"]["variance"], 0.0)
            self.assertGreater(stats["test"]["variance"], 0.0)
            self.assertGreater(stats["test"]["std"], 0.0)
            self.assertIn("target_gap", first["probes"][task])
        self.assertGreater(
            first["probes"]["history_dependent"]["target_gap"][
                "max_abs_across_pairs"
            ],
            0.0,
        )
        self.assertEqual(
            first["probes"]["current_only"]["target_gap"][
                "max_abs_across_pairs"
            ],
            0.0,
        )
        self.assertEqual(len(first["aggregates"]), len(lc.MODELS) * 2)
        self.assertEqual(
            len(first["learning_curves"]), 2 * 2
        )
        run_fields = {"splits", "probe", "learning_curve", "model"}
        for run in first["runs"]:
            self.assertTrue(run_fields <= set(run))
            self.assertIn("normalized_mae", run["splits"]["test"])
            self.assertIn("target_variance", run["splits"]["test"])
        for curve in first["learning_curves"]:
            self.assertEqual(curve["epochs"], [1, 2])
            self.assertEqual(len(curve["train_mae_mean"]), 2)
            self.assertEqual(len(curve["val_mae_std"]), 2)


if __name__ == "__main__":
    unittest.main()
