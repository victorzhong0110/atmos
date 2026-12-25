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
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import p1_eval  # noqa: E402
from encoders import (  # noqa: E402
    DIM,
    hash_context,
    hash_encode,
    tokenize,
    zero_encode,
)
from p1_eval import main as p1_main  # noqa: E402
from replay import (  # noqa: E402
    event_prefixes,
    frame_count,
    is_degenerate,
    metrics,
    normalize_events,
    replay,
    replay_detailed,
    settle_lag_frames,
)
from traces import (  # noqa: E402
    LONG_PREFIX_FILLER,
    LONG_PREFIX_PROBES,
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

    def test_long_prefix_keeps_newest_tokens(self):
        a = LONG_PREFIX_FILLER + " Tests failed."
        b = LONG_PREFIX_FILLER + " Tests passed."
        info = hash_context(a)
        self.assertTrue(info["truncated"])
        self.assertEqual(info["visible_tokens"], 64)
        self.assertGreater(info["token_count"], 64)
        va = hash_encode(a)
        vb = hash_encode(b)
        diff = max(abs(x - y) for x, y in zip(va, vb))
        self.assertGreater(diff, 1e-3)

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
        target = detailed["targets"][-1]
        for state, expected in zip(idle[-1], target):
            self.assertLess(abs(state - expected), 0.05)

    def test_normalize_events_legacy_and_timestamped(self):
        legacy = normalize_events(["a", "b", "c"])
        self.assertEqual([e["t_ms"] for e in legacy], [0, 1000, 2000])
        self.assertEqual([e["text"] for e in legacy], ["a", "b", "c"])

        timestamped = normalize_events(
            [
                {"t_ms": 0, "text": "a"},
                {"t_ms": 150, "text": None},
                {"t_ms": 150, "text": "b"},
            ]
        )
        self.assertEqual([e["t_ms"] for e in timestamped], [0, 150, 150])

        with self.assertRaises(ValueError):
            normalize_events(
                [{"t_ms": 100, "text": "a"}, {"t_ms": 50, "text": "b"}]
            )
        with self.assertRaises(ValueError):
            normalize_events([{"text": "missing timestamp"}])
        with self.assertRaises(ValueError):
            normalize_events([{"t_ms": -1, "text": "a"}])
        with self.assertRaises(ValueError):
            normalize_events([123])

    def test_timestamped_replay_gaps_idle_and_quantization(self):
        events = [
            {"t_ms": 0, "text": "A"},
            {"t_ms": 1500, "text": None},
            {"t_ms": 3000, "text": "B"},
        ]
        seen = []

        def spy(prefix):
            seen.append(prefix)
            return hash_encode(prefix)

        detailed = replay_detailed(events, spy)
        # Idle marker causes no encoder call and no new target.
        self.assertEqual(seen, ["A", "A B"])
        self.assertEqual(event_prefixes(events), seen)
        self.assertEqual(len(detailed["targets"]), 2)
        # A at t=0 (30 frames), idle marker at 1500 (30 frames), B at 3000.
        self.assertEqual(detailed["starts"], [0, 60])
        self.assertEqual(len(detailed["latency_ms"]), 2)
        # 1500ms gap -> 30 frames; 1500ms -> 30; tail 1000ms -> 20.
        self.assertEqual(len(detailed["history"]), 80)
        self.assertEqual(detailed["starts"][1], 60)
        self.assertEqual(len(detailed["events"]), 3)

        self.assertEqual(frame_count(1000, 50), 20)
        self.assertEqual(frame_count(150, 50), 3)
        self.assertEqual(frame_count(25, 50), 1)
        self.assertEqual(frame_count(10, 50), 0)
        self.assertEqual(frame_count(0, 50), 0)

        with self.assertRaises(ValueError):
            replay_detailed(events, hash_encode, frame_ms=0)

    def test_same_frame_events_and_absolute_grid(self):
        events = [
            {"t_ms": 0, "text": "A"},
            {"t_ms": 10, "text": "B"},
            {"t_ms": 100, "text": "C"},
        ]
        detailed = replay_detailed(events, hash_encode)
        # Every event is encoded causally with its own target.
        self.assertEqual(
            event_prefixes(events), ["A", "A B", "A B C"]
        )
        self.assertEqual(len(detailed["starts"]), 3)
        # Absolute grid: end = 100 + 1000 = 1100 ms -> 22 frames at 50 ms.
        self.assertEqual(len(detailed["history"]), 22)
        # A and B arrive before frame 1 (t=50); C sits on the t=100 boundary
        # and applies starting at frame 3 (t=150).
        self.assertEqual(detailed["starts"], [0, 0, 2])
        lags = settle_lag_frames(
            detailed["history"], detailed["starts"], detailed["targets"]
        )
        self.assertEqual(lags[0], 0)  # A superseded before any frame
        target_b = detailed["targets"][1]
        self.assertAlmostEqual(
            detailed["history"][0][0], 0.18 * target_b[0]
        )

    def test_short_intervals_follow_absolute_clock(self):
        events = [
            {"t_ms": t, "text": f"e{t}"} for t in (0, 30, 60, 90)
        ]
        detailed = replay_detailed(events, lambda prefix: [0.0] * DIM)
        # floor((90 + 1000) / 50) = 21 frames; no per-interval rounding drift.
        self.assertEqual(len(detailed["history"]), 21)
        self.assertEqual(detailed["starts"], [0, 0, 1, 1])

    def test_timestamped_truncation_invariance(self):
        stream = next(
            s for s in STREAMS if s["id"] == "en_timestamped_idle_gap"
        )
        events = stream["events"]
        full = replay_detailed(events, hash_encode)["targets"]
        short = replay_detailed(events[:-1], hash_encode)["targets"]
        self.assertEqual(len(short), len(full) - 1)
        for a, b in zip(full[: len(short)], short):
            for x, y in zip(a, b):
                self.assertLess(abs(x - y), 1e-12)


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
        self.assertTrue(PROTOCOL_PHENOMENA.issubset(tags), PROTOCOL_PHENOMENA - tags)
        self.assertEqual(langs, {"en", "zh"})

    def test_timestamped_streams_exist_and_normalize(self):
        timestamped = [
            s
            for s in STREAMS
            if any(isinstance(e, dict) for e in s["events"])
        ]
        self.assertGreaterEqual(len(timestamped), 2)
        for stream in STREAMS:
            normalized = normalize_events(stream["events"])
            self.assertEqual(len(normalized), len(stream["events"]))
            times = [e["t_ms"] for e in normalized]
            self.assertEqual(times, sorted(times))

    def test_long_prefix_fixture_exceeds_hash_window(self):
        stream = next(s for s in STREAMS if s["id"] == "en_long_prefix_window")
        final_prefix = event_prefixes(stream["events"])[-1]
        self.assertGreater(len(tokenize(final_prefix)), 64)
        self.assertGreater(len(tokenize(LONG_PREFIX_FILLER)), 64)
        self.assertEqual(len(LONG_PREFIX_PROBES), 2)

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
        for probe in LONG_PREFIX_PROBES:
            self.assertEqual(probe["expect"], "different")
            self.assertNotEqual(probe["a"], probe["b"])
            self.assertTrue(probe["a"].startswith(LONG_PREFIX_FILLER))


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
            self.assertEqual(result["failed_checks"], [])
            self.assertEqual(result["meta"]["encoders_optional"], [])
            self.assertEqual(
                result["meta"]["encoders_requested"], ["hash", "constant"]
            )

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

            context = hash_result["context"]
            self.assertEqual(context["policy"], "last_64_regex_tokens")
            self.assertEqual(context["limit"], 64)
            self.assertGreater(context["streams_with_truncation"], 0)
            self.assertGreater(context["events_truncated"], 0)
            for probe in hash_result["long_prefix_probes"]:
                self.assertGreater(probe["max_abs_diff"], 1e-3)

            const_result = result["encoders"]["constant"]
            self.assertTrue(const_result["non_degeneracy"]["degenerate"])
            self.assertEqual(
                const_result["probe_category_means"]["identity"], None
            )
            for stream in const_result["streams"]:
                self.assertTrue(stream["degenerate"])
            for probe in const_result["long_prefix_probes"]:
                self.assertEqual(probe["max_abs_diff"], 0.0)

            self.assertEqual(len(hash_result["probes"]), len(PROBES))
            self.assertEqual(len(hash_result["streams"]), len(STREAMS))
            idle_gap = next(
                s
                for s in hash_result["streams"]
                if s["stream"] == "en_timestamped_idle_gap"
            )
            self.assertEqual(idle_gap["frames"], 200)
            self.assertEqual(idle_gap["samples"], 4)
            self.assertEqual(idle_gap["event_count"], 5)

    def test_same_frame_stream_reports_zero_frame_events(self):
        stream = {
            "id": "same_frame_probe",
            "conversation_id": "same-frame-probe",
            "lang": "en",
            "split": "test",
            "tags": ["timestamped"],
            "events": [
                {"t_ms": 0, "text": "First event."},
                {"t_ms": 10, "text": "Second event."},
                {"t_ms": 100, "text": "Third event."},
            ],
        }
        result = p1_eval.check_stream(stream, hash_encode)
        self.assertEqual(result["zero_frame_events"], 1)
        self.assertEqual(result["frames"], 22)
        self.assertTrue(all(result["checks"].values()))

    def test_required_encoder_failure_is_strict(self):
        def broken(options):
            raise RuntimeError("simulated missing dependency")

        with mock.patch.dict(
            p1_eval.ENCODER_FACTORIES, {"broken": broken}, clear=False
        ):
            with tempfile.TemporaryDirectory() as tmp:
                out = os.path.join(tmp, "p1_eval.json")
                buffer = io.StringIO()
                with contextlib.redirect_stdout(buffer):
                    code = p1_main(["--encoders", "hash,broken", "--out", out])
                self.assertNotEqual(code, 0)
                result = json.loads(Path(out).read_text(encoding="utf-8"))
                self.assertFalse(result["checks_passed"])
                self.assertIn("encoder:broken", result["failed_checks"])
                info = result["meta"]["encoders_unavailable"]["broken"]
                self.assertTrue(info["required"])
                self.assertIn("RuntimeError", info["error"])
                self.assertIn("hash", result["encoders"])

    def test_optional_encoder_failure_is_skipped(self):
        def broken(options):
            raise RuntimeError("simulated missing dependency")

        with mock.patch.dict(
            p1_eval.ENCODER_FACTORIES, {"broken": broken}, clear=False
        ):
            with tempfile.TemporaryDirectory() as tmp:
                out = os.path.join(tmp, "p1_eval.json")
                buffer = io.StringIO()
                with contextlib.redirect_stdout(buffer):
                    code = p1_main(
                        [
                            "--encoders",
                            "hash",
                            "--optional-encoders",
                            "broken",
                            "--out",
                            out,
                        ]
                    )
                self.assertEqual(code, 0)
                result = json.loads(Path(out).read_text(encoding="utf-8"))
                self.assertTrue(result["checks_passed"])
                info = result["meta"]["encoders_unavailable"]["broken"]
                self.assertFalse(info["required"])

    def test_unknown_required_encoder_fails(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = p1_main(["--encoders", "hash,not-a-real-encoder"])
        self.assertNotEqual(code, 0)
        result = json.loads(buffer.getvalue())
        self.assertIn("encoder:not-a-real-encoder", result["failed_checks"])

    def test_embedded_encoder_optional(self):
        if os.environ.get("ATMOS_TEST_EMBEDDING") != "1":
            self.skipTest("set ATMOS_TEST_EMBEDDING=1 to exercise model path")
        from encoders import EmbeddingEncoder
        from p1_eval import across_seed_metrics, evaluate_encoder, raw_embedding_metrics

        encoder = EmbeddingEncoder(seeds=(42, 0, 1))
        # Long-prefix tail must remain visible after the context window fix.
        a = LONG_PREFIX_FILLER + " Tests failed."
        b = LONG_PREFIX_FILLER + " Tests passed."
        self.assertTrue(encoder.context_info(a)["truncated"])
        self.assertGreater(encoder.token_count(a), encoder.tail_keep)
        diff = max(
            abs(x - y)
            for x, y in zip(
                encoder.encode(a, 42), encoder.encode(b, 42)
            )
        )
        self.assertGreater(diff, 1e-4)

        result = evaluate_encoder(
            "embedding",
            encoder.encoder_for(42),
            context_policy=f"tail_{encoder.tail_keep}_model_tokens",
            context_limit=encoder.tail_keep,
            token_count=encoder.token_count,
        )
        self.assertTrue(result["checks_passed"])
        self.assertFalse(result["non_degeneracy"]["degenerate"])
        identity = [
            p for p in result["probes"] if p["category"] == "identity"
        ]
        for probe in identity:
            self.assertGreater(probe["cosine"], 0.999)
        self.assertGreater(result["context"]["events_truncated"], 0)
        for probe in result["long_prefix_probes"]:
            self.assertGreater(probe["max_abs_diff"], 1e-4)

        raw = raw_embedding_metrics(encoder)
        self.assertEqual(raw["dim"], encoder.embed_dim)
        self.assertEqual(len(raw["probes"]), len(PROBES))
        self.assertIsNotNone(raw["probe_category_means"]["identity"])

        sweep = across_seed_metrics(encoder, result)
        self.assertEqual(sweep["seeds"], [42, 0, 1])
        self.assertEqual(sweep["primary_seed"], 42)
        self.assertEqual(len(sweep["per_seed"]), 3)
        self.assertGreaterEqual(
            sweep["probe_category_means"]["identity"]["std"], 0.0
        )


if __name__ == "__main__":
    unittest.main()
