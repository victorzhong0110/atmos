"""Opt-in tests for the P2 prediction trace export (needs torch + cached model)."""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@unittest.skipUnless(
    os.environ.get("ATMOS_TEST_TRACE") == "1",
    "set ATMOS_TEST_TRACE=1 to run prediction trace tests",
)
class PredictionTraceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from controllers import export_trace

        cls.et = export_trace
        cls.trace_path = ROOT / "results" / "p2_prediction_trace.json"
        cls.trace = json.loads(cls.trace_path.read_text())
        cls.fixture_path = ROOT / "fixtures" / "p2_teacher_synthetic.json"
        cls.fixture = json.loads(cls.fixture_path.read_text())
        cls.smoke_path = ROOT / "results" / "p2_smoke.json"

    def test_build_frames_protocol_and_zero_frame_event(self):
        et = self.et
        targets = [[float(index)] * 8 for index in range(4)]
        result = et.build_frames(
            [0, 800, 830, 3200],
            targets,
            frame_ms=50,
            tail_ms=1000,
            alpha=0.18,
        )
        self.assertEqual(result["total_frames"], 84)
        self.assertEqual(len(result["frames"]), 84)
        self.assertEqual(result["event_frame_counts"], [16, 0, 48, 20])
        self.assertEqual(result["zero_frame_event_indices"], [1])
        self.assertEqual(result["frames"][0]["t_ms"], 50)
        self.assertEqual(result["frames"][0]["target_event_index"], 0)
        self.assertEqual(result["frames"][-1]["t_ms"], 4200)
        self.assertEqual(result["frames"][-1]["target_event_index"], 3)

        # Frame 800 still renders event 0; frame 850 renders event 2
        # because event 1 (800 ms) and event 2 (830 ms) both apply before it.
        frame_800 = next(
            frame for frame in result["frames"] if frame["t_ms"] == 800
        )
        frame_850 = next(
            frame for frame in result["frames"] if frame["t_ms"] == 850
        )
        self.assertEqual(frame_800["target_event_index"], 0)
        self.assertEqual(frame_850["target_event_index"], 2)
        self.assertEqual(frame_850["target"], [2.0] * 8)

        # First frame: state = 0 + 0.18 * (target0 - 0).
        expected = [0.18 * value for value in targets[0]]
        self.assertEqual(len(result["frames"][0]["state"]), 8)
        for actual, wanted in zip(result["frames"][0]["state"], expected):
            self.assertAlmostEqual(actual, wanted, places=12)
        # Second frame continues smoothing from the first frame's state.
        for previous, current in zip(
            result["frames"], result["frames"][1:]
        ):
            for old_state, target, state in zip(
                previous["state"], current["target"], current["state"]
            ):
                self.assertAlmostEqual(
                    state,
                    old_state + 0.18 * (target - old_state),
                    places=12,
                )

    def test_build_frames_rejects_invalid_input(self):
        et = self.et
        with self.assertRaises(ValueError):
            et.build_frames([100, 50], [[0.0] * 8, [0.0] * 8])
        with self.assertRaises(ValueError):
            et.build_frames([0], [[0.0] * 7])
        with self.assertRaises(ValueError):
            et.build_frames([0], [[0.0] * 8], frame_ms=0)

    def test_exported_trace_schema_protocol_and_warning(self):
        trace = self.trace
        self.assertEqual(trace["schema"], "atmos-prediction-trace-v1")
        self.assertIn("failed synthetic smoke model", trace["model"]["status"])
        self.assertIn("not production-ready", trace["model"]["status"])
        self.assertFalse(trace["model"]["beats_zero_baseline_on_test"])
        self.assertGreater(
            trace["model"]["test_mae"], trace["model"]["recorded_zero_test_mae"]
        )
        verification = trace["model"]["retraining_verification"]
        self.assertTrue(verification["matched"])
        self.assertTrue(verification["best_epoch_match"])
        self.assertEqual(verification["max_abs_metric_diff"], 0.0)
        self.assertEqual(verification["reference"], "results/p2_smoke.json")

        provenance = trace["provenance"]
        self.assertFalse(provenance["real_agent_traces"])
        self.assertFalse(provenance["human_ratings"])
        self.assertFalse(provenance["semantic_or_emotion_claims"])
        self.assertFalse(provenance["modifies_index_html"])
        self.assertFalse(provenance["modifies_fixture_or_results"])

        self.assertEqual(
            trace["controls"]["names"], ["a", "b", "k", "e", "f", "m", "n", "z"]
        )
        self.assertFalse(trace["renderer"]["z_used_in_rendering"])
        self.assertFalse(trace["renderer"]["reset_clears_state"])
        self.assertEqual(trace["conversation"]["conversation_id"], "p2-c10")
        self.assertEqual(trace["conversation"]["split"], "test")
        self.assertEqual(len(trace["events"]), 6)
        self.assertEqual(len(trace["frames"]), 150)
        self.assertEqual(trace["frame_protocol"]["total_frames"], 150)
        self.assertEqual(trace["frame_protocol"]["zero_frame_event_indices"], [1])
        self.assertEqual(
            trace["frame_protocol"]["event_frame_counts"],
            [16, 0, 48, 32, 34, 20],
        )
        self.assertEqual(trace["frames"][0]["t_ms"], 50)
        self.assertEqual(trace["frames"][-1]["t_ms"], 7500)
        for index, frame in enumerate(trace["frames"]):
            self.assertEqual(frame["t_ms"], (index + 1) * 50)
            self.assertEqual(len(frame["target"]), 8)
            self.assertEqual(len(frame["state"]), 8)
            self.assertTrue(
                all(math.isfinite(value) for value in frame["target"])
            )
            self.assertTrue(
                all(math.isfinite(value) for value in frame["state"])
            )
            self.assertEqual(
                frame["target"],
                trace["events"][frame["target_event_index"]]["prediction"],
            )
        previous = [0.0] * 8
        for frame in trace["frames"]:
            for old_state, target, state in zip(
                previous, frame["target"], frame["state"]
            ):
                self.assertAlmostEqual(
                    state,
                    old_state + 0.18 * (target - old_state),
                    places=12,
                )
            previous = frame["state"]

        fixture_conv = next(
            item
            for item in self.fixture["conversations"]
            if item["conversation_id"] == "p2-c10"
        )
        for event, fixture_event in zip(
            trace["events"], fixture_conv["events"]
        ):
            self.assertEqual(event["t_ms"], fixture_event["t_ms"])
            self.assertEqual(event["kind"], fixture_event["kind"])
            self.assertEqual(event["text"], fixture_event["text"])
            self.assertEqual(
                event["fixture_target"], fixture_event["target"]
            )
            self.assertEqual(len(event["prediction"]), 8)
        self.assertEqual(
            trace["summary"]["final_state"], trace["frames"][-1]["state"]
        )
        self.assertEqual(
            trace["source"]["fixture_sha256"],
            self.et.sha256_file(self.fixture_path),
        )
        self.assertEqual(
            trace["source"]["smoke_results_sha256"],
            self.et.sha256_file(self.smoke_path),
        )

    def _assert_reproduces(self, regenerated, committed):
        comparison = self.et.compare_trace_documents(regenerated, committed)
        self.assertTrue(comparison["metadata_match"])
        self.assertTrue(comparison["numeric_trace_match"])
        self.assertTrue(comparison["matched"])
        if comparison["environment_match"]:
            self.assertTrue(comparison["exact_match"])
            self.assertEqual(
                json.dumps(regenerated, sort_keys=True),
                json.dumps(committed, sort_keys=True),
            )
        return comparison

    def test_retraining_reproduces_committed_trace(self):
        et = self.et
        regenerated = et.export_trace(
            conversation_id="p2-c10",
            fixture_path="fixtures/p2_teacher_synthetic.json",
            smoke_path="results/p2_smoke.json",
        )
        comparison = self._assert_reproduces(regenerated, self.trace)
        self.assertTrue(comparison["metadata_match"])
        # Recurrence: the accepted regenerated frames still satisfy the
        # smoothing rule and the event prediction contract on the 50 ms grid.
        previous = [0.0] * 8
        for frame in regenerated["frames"]:
            self.assertEqual(
                frame["target"],
                regenerated["events"][frame["target_event_index"]][
                    "prediction"
                ],
            )
            for old_state, target, state in zip(
                previous, frame["target"], frame["state"]
            ):
                self.assertAlmostEqual(
                    state,
                    old_state + 0.18 * (target - old_state),
                    places=12,
                )
            previous = frame["state"]

    def test_environment_change_does_not_obscure_numeric_trace(self):
        changed = copy.deepcopy(self.trace)
        changed["environment"]["platform"] = "Linux-test"
        changed["environment"]["python"] = "3.99.0"
        changed["environment"]["torch"] = "0.0.0"
        comparison = self._assert_reproduces(changed, self.trace)
        self.assertFalse(comparison["environment_match"])
        self.assertFalse(comparison["exact_match"])

    def test_metadata_change_is_detected_separately(self):
        et = self.et
        changed = copy.deepcopy(self.trace)
        changed["frame_protocol"]["smoothing_alpha"] = 0.2
        comparison = et.compare_trace_documents(changed, self.trace)
        self.assertFalse(comparison["metadata_match"])
        self.assertTrue(comparison["numeric_trace_match"])
        self.assertFalse(comparison["matched"])

    def test_real_numeric_drift_is_detected(self):
        et = self.et
        drifted = copy.deepcopy(self.trace)
        drifted["frames"][0]["state"][0] += 1e-4
        comparison = et.compare_trace_documents(drifted, self.trace)
        self.assertFalse(comparison["numeric_trace_match"])
        self.assertFalse(comparison["matched"])
        self.assertFalse(comparison["exact_match"])

        model_drift = copy.deepcopy(self.trace)
        model_drift["model"]["test_mae"] += 1e-6
        comparison = et.compare_trace_documents(model_drift, self.trace)
        self.assertFalse(comparison["numeric_trace_match"])
        self.assertFalse(comparison["matched"])

    def _other_environment(self, doc):
        changed = copy.deepcopy(doc)
        changed["environment"]["platform"] = "Linux-test"
        changed["environment"]["python"] = "3.99.0"
        changed["environment"]["torch"] = "0.0.0"
        return changed

    def _drifted(self, left_value, right_value, path=("frames", 0, "state", 0)):
        committed = copy.deepcopy(self.trace)
        node = committed
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = right_value
        regenerated = self._other_environment(committed)
        node = regenerated
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = left_value
        return regenerated, committed

    def test_cross_environment_tolerance_accepts_1_35e_7(self):
        regenerated, committed = self._drifted(0.100000135, 0.1)
        comparison = self.et.compare_trace_documents(regenerated, committed)
        self.assertTrue(comparison["metadata_match"])
        self.assertTrue(comparison["numeric_trace_match"])
        self.assertFalse(comparison["environment_match"])
        self.assertTrue(comparison["matched"])
        self.assertFalse(comparison["exact_match"])
        self.assertEqual(comparison["tolerance"], 1e-6)
        self.assertEqual(
            comparison["max_deviation_path"], "frames[0].state[0]"
        )
        self.assertEqual(comparison["max_abs_deviation"], 1.35e-7)
        self.assertEqual(comparison["nonzero_deviation_count"], 1)
        self.assertEqual(comparison["mismatch_paths"], [])

    def test_same_environment_micro_drift_is_rejected(self):
        committed = copy.deepcopy(self.trace)
        regenerated = copy.deepcopy(self.trace)
        committed["frames"][0]["state"][0] = 0.1
        regenerated["frames"][0]["state"][0] = 0.100000135
        comparison = self.et.compare_trace_documents(regenerated, committed)
        self.assertTrue(comparison["environment_match"])
        self.assertFalse(comparison["numeric_trace_match"])
        self.assertFalse(comparison["matched"])
        self.assertFalse(comparison["exact_match"])
        self.assertIn("frames[0].state[0]", comparison["mismatch_paths"])

    def test_cross_environment_tolerance_boundary_is_decimal_strict(self):
        regenerated, committed = self._drifted(0.001, 0.001001)
        # Binary float subtraction rounds 0.001001 - 0.001 below 1e-6; the
        # decimal difference is exactly 1e-6 and must be rejected.
        self.assertLess(0.001001 - 0.001, 1e-6)
        comparison = self.et.compare_trace_documents(regenerated, committed)
        self.assertFalse(comparison["numeric_trace_match"])
        self.assertFalse(comparison["matched"])
        self.assertIn("frames[0].state[0]", comparison["mismatch_paths"])
        regenerated, committed = self._drifted(0.001, 0.001000999)
        comparison = self.et.compare_trace_documents(regenerated, committed)
        self.assertTrue(comparison["numeric_trace_match"])
        self.assertTrue(comparison["matched"])
        regenerated, committed = self._drifted(0.001, 0.0011)
        comparison = self.et.compare_trace_documents(regenerated, committed)
        self.assertFalse(comparison["numeric_trace_match"])
        self.assertFalse(comparison["matched"])

    def test_cross_environment_strict_fields_reject_tampering(self):
        cases = [
            ("fixture_target", ("events", 0, "fixture_target", 0), lambda v: v + 1e-7),
            ("recorded_zero_mae", ("model", "recorded_zero_test_mae"), lambda v: v + 1e-7),
            ("verification_recorded_zero", ("model", "retraining_verification", "recorded_zero_test_mae"), lambda v: v + 1e-7),
            ("verification_tolerance", ("model", "retraining_verification", "tolerance"), lambda v: v + 1e-7),
            ("best_epoch", ("model", "best_epoch"), lambda v: v + 1),
            ("frame_time", ("frames", 0, "t_ms"), lambda v: v + 1),
            ("target_event_index", ("frames", 0, "target_event_index"), lambda v: v + 1),
            ("event_time", ("events", 1, "t_ms"), lambda v: v + 1),
            ("boolean", ("model", "beats_zero_baseline_on_test"), lambda v: not v),
            ("summary_time", ("summary", "first_frame_t_ms"), lambda v: v + 1),
        ]
        for name, path, mutate in cases:
            with self.subTest(field=name):
                regenerated = self._other_environment(self.trace)
                node = regenerated
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = mutate(node[path[-1]])
                comparison = self.et.compare_trace_documents(
                    regenerated, self.trace
                )
                self.assertTrue(comparison["metadata_match"], name)
                self.assertFalse(comparison["numeric_trace_match"], name)
                self.assertFalse(comparison["matched"], name)
                self.assertIn(
                    self.et._format_path(path),
                    comparison["mismatch_paths"],
                    name,
                )

    def test_cross_environment_structure_tampering_is_rejected(self):
        regenerated = self._other_environment(self.trace)
        del regenerated["model"]["seed"]
        comparison = self.et.compare_trace_documents(regenerated, self.trace)
        self.assertFalse(comparison["numeric_trace_match"])
        self.assertIn("model", comparison["mismatch_paths"])

        regenerated = self._other_environment(self.trace)
        regenerated["frames"][0]["extra"] = 1.0
        comparison = self.et.compare_trace_documents(regenerated, self.trace)
        self.assertFalse(comparison["numeric_trace_match"])
        self.assertIn("frames[0]", comparison["mismatch_paths"])

        regenerated = self._other_environment(self.trace)
        regenerated["frames"].pop()
        comparison = self.et.compare_trace_documents(regenerated, self.trace)
        self.assertFalse(comparison["numeric_trace_match"])
        self.assertIn("frames", comparison["mismatch_paths"])

        regenerated = self._other_environment(self.trace)
        regenerated["frames"][0]["state"][0] = 0
        comparison = self.et.compare_trace_documents(regenerated, self.trace)
        self.assertFalse(comparison["numeric_trace_match"])
        self.assertIn("frames[0].state[0]", comparison["mismatch_paths"])

        regenerated = self._other_environment(self.trace)
        del regenerated["frames"]
        comparison = self.et.compare_trace_documents(regenerated, self.trace)
        self.assertFalse(comparison["numeric_trace_match"])
        self.assertIn("frames", comparison["mismatch_paths"])

    def test_missing_environment_and_non_finite_are_rejected(self):
        regenerated, committed = self._drifted(0.100000135, 0.1)
        del regenerated["environment"]
        comparison = self.et.compare_trace_documents(regenerated, committed)
        self.assertFalse(comparison["environment_valid"])
        self.assertFalse(comparison["matched"])
        self.assertFalse(comparison["numeric_trace_match"])

        regenerated, committed = self._drifted(0.100000135, 0.1)
        del regenerated["environment"]
        del committed["environment"]
        comparison = self.et.compare_trace_documents(regenerated, committed)
        self.assertFalse(comparison["environment_valid"])
        self.assertFalse(comparison["matched"])

        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(non_finite=bad):
                regenerated, committed = self._drifted(0.100000135, 0.1)
                regenerated["frames"][0]["state"][0] = bad
                comparison = self.et.compare_trace_documents(
                    regenerated, committed
                )
                self.assertFalse(comparison["numeric_trace_match"])
                self.assertFalse(comparison["matched"])
                self.assertIn(
                    "frames[0].state[0]", comparison["mismatch_paths"]
                )

    def test_exact_match_retains_whole_document_meaning(self):
        comparison = self.et.compare_trace_documents(self.trace, self.trace)
        self.assertTrue(comparison["environment_valid"])
        self.assertTrue(comparison["environment_match"])
        self.assertTrue(comparison["matched"])
        self.assertTrue(comparison["exact_match"])
        self.assertEqual(comparison["max_abs_deviation"], 0.0)
        self.assertEqual(comparison["mismatch_paths"], [])
        changed = self._other_environment(self.trace)
        comparison = self.et.compare_trace_documents(changed, self.trace)
        self.assertTrue(comparison["matched"])
        self.assertFalse(comparison["environment_match"])
        self.assertFalse(comparison["exact_match"])

    def test_invalid_environment_never_enables_tolerance(self):
        invalid_environments = {
            "python_null": {"python": None},
            "python_blank": {"python": "   "},
            "platform_blank": {"platform": "   "},
            "torch_empty": {"torch": ""},
            "device_list": {"device": []},
            "threads_bool": {"torch_num_threads": True},
            "threads_zero": {"torch_num_threads": 0},
            "threads_negative": {"torch_num_threads": -1},
            "threads_float": {"torch_num_threads": 1.0},
            "threads_str": {"torch_num_threads": "1"},
            "threads_none": {"torch_num_threads": None},
            "missing_device": {"device": "<remove>"},
            "missing_threads": {"torch_num_threads": "<remove>"},
            "extra_key": {"extra": "x"},
        }
        for name, change in invalid_environments.items():
            with self.subTest(env=name):
                regenerated, committed = self._drifted(0.100000135, 0.1)
                for key, value in change.items():
                    if value == "<remove>":
                        regenerated["environment"].pop(key, None)
                    else:
                        regenerated["environment"][key] = value
                comparison = self.et.compare_trace_documents(
                    regenerated, committed
                )
                self.assertFalse(comparison["environment_valid"], name)
                self.assertFalse(comparison["matched"], name)
                # An invalid environment must never switch on the tolerance.
                self.assertFalse(comparison["numeric_trace_match"], name)
                self.assertIn(
                    "frames[0].state[0]", comparison["mismatch_paths"], name
                )
        regenerated = self._other_environment(self.trace)
        regenerated["environment"]["device"] = []
        comparison = self.et.compare_trace_documents(regenerated, self.trace)
        self.assertFalse(comparison["environment_valid"])
        self.assertFalse(comparison["matched"])

    def test_signed_zero_keeps_json_equal_semantics(self):
        committed = copy.deepcopy(self.trace)
        committed["frames"][0]["state"][0] = -0.0
        regenerated = copy.deepcopy(committed)
        # Both -0.0: the documents are exact.
        comparison = self.et.compare_trace_documents(regenerated, committed)
        self.assertTrue(comparison["environment_match"])
        self.assertTrue(comparison["matched"])
        self.assertTrue(comparison["exact_match"])
        # Same environment, +0.0 vs -0.0: original strict JSON semantics.
        regenerated_same_env = copy.deepcopy(committed)
        regenerated_same_env["frames"][0]["state"][0] = 0.0
        comparison = self.et.compare_trace_documents(
            regenerated_same_env, committed
        )
        self.assertTrue(comparison["environment_match"])
        self.assertFalse(comparison["numeric_trace_match"])
        self.assertFalse(comparison["matched"])
        self.assertFalse(comparison["exact_match"])
        self.assertIn("frames[0].state[0]", comparison["mismatch_paths"])
        # Cross environment: zero absolute difference is inside tolerance.
        regenerated_other_env = self._other_environment(
            regenerated_same_env
        )
        comparison = self.et.compare_trace_documents(
            regenerated_other_env, committed
        )
        self.assertFalse(comparison["environment_match"])
        self.assertTrue(comparison["numeric_trace_match"])
        self.assertTrue(comparison["matched"])
        self.assertFalse(comparison["exact_match"])


if __name__ == "__main__":
    unittest.main()
