"""Unit tests for the Atmos P1 harness (standard library only by default)."""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from encoders import DIM, hash_encode, tokenize, zero_encode  # noqa: E402
from p1_eval import main as p1_main  # noqa: E402
from replay import (  # noqa: E402
    is_degenerate,
    metrics,
    replay,
    replay_detailed,
)
from traces import (  # noqa: E402
    PROBES,
    PROTOCOL_PHENOMENA,
    STREAMS,
    TRACES,
)


class GoldenParityTest(unittest.TestCase):
    """Python hashing must match the browser encode() function bit-for-bit."""

    def test_golden_vectors(self):
        golden = json.loads(
            (ROOT / "tests" / "golden_vectors.json").read_text(encoding="utf-8")
        )
        self.assertGreaterEqual(len(golden["inputs"]), 5)
        for item in golden["inputs"]:
            with self.subTest(text=item["text"][:40]):
                got = hash_encode(item["text"])
                self.assertEqual(len(got), DIM)
                for a, b in zip(got, item["vector"]):
                    self.assertLess(abs(a - b), 1e-12)

    def test_tokenizer_matches_browser_regex(self):
        self.assertEqual(
            tokenize("Testing 123，中文！🙂"),
            ["testing", "123", "，", "中文", "！", "🙂"],
        )
        self.assertEqual(tokenize("didn't"), ["didn", "'", "t"])
        self.assertEqual(tokenize("   "), [])

    def test_window_is_last_64_tokens(self):
        tail = [f"w{i}" for i in range(64)]
        tail_text = " ".join(tail)
        self.assertEqual(
            hash_encode("head " + tail_text),
            hash_encode("other " + tail_text),
        )
        shorter = " ".join(tail[-63:])
        self.assertNotEqual(
            hash_encode("head " + tail_text),
            hash_encode("head " + shorter),
        )

    def test_bounds_and_finiteness(self):
        for text in ["", "Tests failed.", "正在检查缓存。测试失败。", "🙂" * 20]:
            vector = hash_encode(text)
            self.assertEqual(len(vector), DIM)
            self.assertTrue(all(math.isfinite(x) for x in vector))
            self.assertTrue(all(abs(x) <= 1.0 for x in vector))


class ReplayCausalityTest(unittest.TestCase):
    def test_encoder_receives_only_prefix(self):
        events = STREAMS[0]["events"]
        seen = []

        def spy(prefix):
            seen.append(prefix)
            return hash_encode(prefix)

        detailed = replay_detailed(events, spy)
        expected = [" ".join(events[: i + 1]) for i in range(len(events))]
        self.assertEqual(seen, expected)
        self.assertEqual(len(detailed["targets"]), len(events))

    def test_truncation_does_not_change_earlier_targets(self):
        events = STREAMS[5]["events"]
        full = replay_detailed(events, hash_encode)["targets"]
        truncated = replay_detailed(events[:-1], hash_encode)["targets"]
        self.assertEqual(len(truncated), len(events) - 1)
        for a, b in zip(full[:-1], truncated):
            for x, y in zip(a, b):
                self.assertLess(abs(x - y), 1e-12)

    def test_invalid_targets_are_rejected(self):
        with self.assertRaises(ValueError):
            replay_detailed(["a"], lambda prefix: [float("nan")] * DIM)
        with self.assertRaises(ValueError):
            replay_detailed(["a"], lambda prefix: [0.0] * (DIM - 1))
        with self.assertRaises(ValueError):
            replay_detailed(["a"], lambda prefix: [1.5] + [0.0] * (DIM - 1))

    def test_determinism(self):
        events = STREAMS[2]["events"]
        first, latency_a = replay(events)
        second, latency_b = replay(events)
        self.assertEqual(first, second)
        self.assertEqual(len(latency_a), len(events))
        self.assertEqual(len(latency_b), len(events))

    def test_idle_frames_continue_smoothly(self):
        detailed = replay_detailed(
            ["Waiting for the remote runner."], idle_frames_after=60
        )
        idle = detailed["idle_states"]
        self.assertEqual(len(idle), 60)
        tail = sum(abs(b - a) for a, b in zip(idle[-2], idle[-1]))
        self.assertLess(tail, 1e-6)
        # State converges to the final target, not beyond it.
        target = detailed["targets"][-1]
        for state, expected in zip(idle[-1], target):
            self.assertLess(abs(state - expected), 0.05)


class MetricsTest(unittest.TestCase):
    def test_constant_baseline_is_degenerate(self):
        history = [[0.0, 0.0] for _ in range(11)]
        values = metrics(history)
        self.assertEqual(values["variation"], 0.0)
        self.assertEqual(values["acceleration"], 0.0)
        self.assertEqual(values["range_mean"], 0.0)
        self.assertTrue(is_degenerate(values))

    def test_ramp_and_oscillation_are_distinguished(self):
        ramp = [[float(i), 0.0] for i in range(11)]
        oscillating = [[(-1.0) ** i, 0.0] for i in range(11)]
        m_ramp = metrics(ramp)
        m_osc = metrics(oscillating)
        self.assertAlmostEqual(m_ramp["variation"], 10.0)
        self.assertAlmostEqual(m_ramp["variation_per_frame"], 1.0)
        self.assertAlmostEqual(m_ramp["acceleration"], 0.0)
        self.assertAlmostEqual(m_osc["variation"], 20.0)
        self.assertAlmostEqual(m_osc["variation_per_frame"], 2.0)
        self.assertAlmostEqual(m_osc["acceleration"], 36.0)
        self.assertFalse(is_degenerate(m_ramp))
        self.assertFalse(is_degenerate(m_osc))

    def test_target_error_and_variation(self):
        history = [[0.5, 0.5]] * 4
        targets = [[0.0, 0.0], [1.0, 1.0]]
        values = metrics(history, targets)
        self.assertAlmostEqual(values["target_variation"], 2.0)
        self.assertAlmostEqual(values["final_target_error"], 0.5)


class CorpusIntegrityTest(unittest.TestCase):
    def test_protocol_phenomena_are_covered(self):
        tags = {tag for stream in STREAMS for tag in stream["tags"]}
        langs = {stream["lang"] for stream in STREAMS}
        phenomena = PROTOCOL_PHENOMENA - {"zh"}
        self.assertTrue(phenomena.issubset(tags), phenomena - tags)
        self.assertEqual(langs, {"en", "zh"})

    def test_splits_keep_conversations_whole(self):
        splits_by_conversation = {}
        for stream in STREAMS:
            splits_by_conversation.setdefault(
                stream["conversation_id"], set()
            ).add(stream["split"])
        for conversation, splits in splits_by_conversation.items():
            self.assertEqual(
                len(splits), 1, f"{conversation} crosses splits: {splits}"
            )
        self.assertEqual(
            {stream["split"] for stream in STREAMS}, {"train", "val", "test"}
        )

    def test_ids_unique_and_ids_match_traces(self):
        ids = [stream["id"] for stream in STREAMS]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(TRACES, [stream["events"] for stream in STREAMS])

    def test_probe_integrity(self):
        self.assertGreater(len(PROBES), 8)
        for probe in PROBES:
            self.assertIn(probe["expect"], {"similar", "different"})
            if probe["category"] == "identity":
                self.assertEqual(probe["a"], probe["b"])
            else:
                self.assertNotEqual(probe["a"], probe["b"])


class EvalHarnessTest(unittest.TestCase):
    def test_hash_and_constant_encoders_pass_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "p1_eval.json")
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = p1_main(
                    ["--encoders", "hash,constant", "--out", out]
                )
            self.assertEqual(code, 0)
            result = json.loads(Path(out).read_text(encoding="utf-8"))
            self.assertTrue(result["checks_passed"])

            hash_result = result["encoders"]["hash"]
            self.assertTrue(hash_result["checks_passed"])
            self.assertFalse(hash_result["non_degeneracy"]["degenerate"])
            self.assertGreater(
                hash_result["non_degeneracy"]["streams_with_range"], 0
            )
            identity = [
                p for p in hash_result["probes"] if p["category"] == "identity"
            ]
            for probe in identity:
                self.assertAlmostEqual(probe["cosine"], 1.0, places=6)

            const_result = result["encoders"]["constant"]
            self.assertTrue(const_result["non_degeneracy"]["degenerate"])
            self.assertEqual(const_result["probe_category_means"]["identity"], None)
            for stream in const_result["streams"]:
                self.assertTrue(stream["degenerate"])

            # Every probe pair must be present with a cosine or None.
            self.assertEqual(len(hash_result["probes"]), len(PROBES))
            self.assertEqual(
                len(hash_result["streams"]),
                len(STREAMS),
            )

    def test_embedded_encoder_optional(self):
        if os.environ.get("ATMOS_TEST_EMBEDDING") != "1":
            self.skipTest("set ATMOS_TEST_EMBEDDING=1 to exercise model path")
        from p1_eval import evaluate_encoder
        from encoders import EmbeddingEncoder

        encoder = EmbeddingEncoder()
        result = evaluate_encoder("embedding", encoder.encode)
        self.assertTrue(result["checks_passed"])
        self.assertFalse(result["non_degeneracy"]["degenerate"])
        identity = [
            p for p in result["probes"] if p["category"] == "identity"
        ]
        for probe in identity:
            self.assertGreater(probe["cosine"], 0.999)


if __name__ == "__main__":
    unittest.main()
