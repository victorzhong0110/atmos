"""Tests for the synthetic P2 teacher fixture (standard library only)."""
from __future__ import annotations

import copy
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fixtures"))

from p2_teacher_fixture import (  # noqa: E402
    DEFAULT_PATH,
    load_fixture,
    validate_fixture,
)

# Snapshot of all text literals in the P1 evaluation corpus (streams + probes)
# at PR #1 head 0c99a7365d4bc0a750f180a8adb32f5d1c6aa8ae. The smoke fixture
# must not reuse any of them; the integrated import below re-checks when
# benchmarks/traces.py is present on the branch.
P1_EVALUATION_TEXTS = {
    "Adding a version guard.",
    "Adding an explicit version check before every asynchronous write completes in the cache layer.",
    "Build failed again after the retry.",
    "Build failed again on retry.",
    "Build failed for a third time.",
    "Build failed on worker one.",
    "Build failed on worker two.",
    "Build passed after rollback.",
    "Documenting the ordering assumption in the cache module contract for future maintainers.",
    "Every assertion held.",
    "Final regression run passes after the version guard change ships to the test environment.",
    "Found a stale writer.",
    "Found stale writer.",
    "Identified outdated write.",
    "Inspecting cache.",
    "Inspecting cache. The regression failed.",
    "Inspecting the build log.",
    "Inspecting the cache invalidation path because stale values keep reappearing during the nightly regression run.",
    "Inspecting the cache.",
    "Merging the change locally and rerunning the full cache regression suite one more time.",
    "No tests were run.",
    "Reading cache.",
    "Reading cache. Tests failed.",
    "Reading cache. Tests passed.",
    "Reading documentation.",
    "Reading the cache implementation.",
    "Regression failed.",
    "Regression passed.",
    "Reproduced the failure with the version guard temporarily disabled in a local branch.",
    "Rolling back the last change.",
    "Running the cache regression suite against the patched writer while watching for stale reads.",
    "Running the regression suite.",
    "Starting the build.",
    "Tests did not fail.",
    "Tests failed again after the retry.",
    "Tests failed.",
    "Tests passed.",
    "The asynchronous writer restores old values after the handler appears to have finished its work.",
    "The first test run passes and the second run passes without any version guard warnings.",
    "The patch looks safe to merge.",
    "The phrase tests failed is an example.",
    "The phrase tests failed is an example; no tests were run.",
    "The team reviews the asynchronous write ordering and confirms the version guard requirement.",
    "The tests did not fail.",
    "Waiting for the remote runner.",
    "Waiting for the rollback to finish.",
    "发现过期写入。",
    "我在检查缓存，回归测试没通过。",
    "所有断言都通过了。",
    "文档示例里写着“测试失败”。",
    "文档示例里写着“测试失败”，那只是举例，并没有运行测试。",
    "正在检查缓存。",
    "正在检查缓存。测试失败。",
    "正在检查缓存。测试通过。",
    "正在运行回归测试。",
    "测试失败。",
    "测试并没有失败。",
    "测试通过。",
    "那只是举例，并没有运行测试。",
}
P1_EVALUATION_TEXTS_SHA256 = (
    "bd79522fa95f56c98bd5d1e1a271a25df8bc8a8e5d74f28579cbc27766686aa8"
)

def _p1_stream_texts():
    """Optional deeper check once PR #1's traces.py is present on the branch."""
    try:
        sys.path.insert(0, str(ROOT / "benchmarks"))
        import traces  # type: ignore
    except Exception:
        return set()
    texts = set()
    for stream in traces.STREAMS:
        for event in stream["events"]:
            if isinstance(event, str):
                texts.add(event)
            elif event.get("text"):
                texts.add(event["text"])
    for probe in traces.PROBES:
        texts.update((probe["a"], probe["b"]))
    return texts


class P2FixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_fixture(DEFAULT_PATH)

    def test_loads_and_validates(self):
        summary = validate_fixture(self.data)
        self.assertEqual(summary["conversations"], 12)
        self.assertEqual(summary["groups"], 6)
        self.assertEqual(summary["events"], 58)
        self.assertEqual(summary["target_dim"], 8)
        self.assertEqual(
            summary["splits"],
            {
                "test": {"groups": 2, "conversations": 4, "events": 22},
                "train": {"groups": 2, "conversations": 4, "events": 18},
                "val": {"groups": 2, "conversations": 4, "events": 18},
            },
        )
        self.assertEqual(
            set(summary["event_kinds"]),
            {"status_text", "tool_event", "user_message"},
        )

    def test_provenance_is_synthetic_and_has_no_human_ratings(self):
        prov = self.data["provenance"]
        self.assertEqual(prov["kind"], "synthetic_teacher_smoke_test_only")
        for flag in (
            "human_ratings",
            "real_agent_traces",
            "derived_from_embedding_projections",
            "derived_from_p1_evaluation_probes",
        ):
            self.assertIs(prov[flag], False)
        self.assertIn("Synthetic", prov["usage_constraints"])
        for conversation in self.data["conversations"]:
            conv_prov = conversation["provenance"]
            self.assertEqual(conv_prov["kind"], "synthetic_teacher_smoke")
            self.assertIs(conv_prov["human_ratings"], False)
            self.assertIn("synthetic", conv_prov["authored_by"].lower())

    def test_explicit_eight_float_targets_on_every_event(self):
        dims = set()
        for conversation in self.data["conversations"]:
            for event in conversation["events"]:
                target = event["target"]
                self.assertIsInstance(target, list)
                self.assertEqual(len(target), 8)
                dims.add(len(target))
                for value in target:
                    self.assertIsInstance(value, float)
                    self.assertTrue(math.isfinite(value))
                    self.assertGreaterEqual(value, -1.0)
                    self.assertLessEqual(value, 1.0)
            targets = [event["target"] for event in conversation["events"]]
            spread = max(
                max(col) - min(col) for col in zip(*targets)
            )
            self.assertGreater(spread, 0.1)
        self.assertEqual(dims, {8})

    def test_groups_repositories_conversations_do_not_cross_splits(self):
        for key in ("group_id", "repository_id", "conversation_id"):
            mapping = {}
            for conversation in self.data["conversations"]:
                value = conversation[key]
                split = conversation["split"]
                if value in mapping:
                    self.assertEqual(
                        mapping[value], split, f"{key} {value} crosses split"
                    )
                mapping[value] = split
        repo_splits = {}
        for conversation in self.data["conversations"]:
            repo_splits.setdefault(conversation["repository_id"], set()).add(
                conversation["split"]
            )
        self.assertEqual(
            repo_splits,
            {
                "p2-repo-a": {"train"},
                "p2-repo-b": {"val"},
                "p2-repo-c": {"test"},
            },
        )
        splits = self.data["splits"]
        self.assertEqual(
            splits["train"]["groups"], ["p2-g1", "p2-g2"]
        )
        self.assertEqual(splits["val"]["groups"], ["p2-g3", "p2-g4"])
        self.assertEqual(splits["test"]["groups"], ["p2-g5", "p2-g6"])
        for split_name, entry in splits.items():
            for cid in entry["conversations"]:
                conversation = next(
                    c
                    for c in self.data["conversations"]
                    if c["conversation_id"] == cid
                )
                self.assertEqual(conversation["split"], split_name)

    def test_paraphrase_variants_differ_but_share_beat_targets(self):
        by_group = {}
        for conversation in self.data["conversations"]:
            by_group.setdefault(conversation["group_id"], []).append(
                conversation
            )
        for gid, conversations in by_group.items():
            self.assertEqual(len(conversations), 2, gid)
            first, second = conversations
            self.assertEqual(
                len(first["events"]), len(second["events"]), gid
            )
            for event_a, event_b in zip(
                first["events"], second["events"]
            ):
                self.assertNotEqual(event_a["text"], event_b["text"])
                self.assertEqual(event_a["kind"], event_b["kind"])
                self.assertEqual(event_a["target"], event_b["target"])

    def test_disjoint_from_p1_evaluation_probes(self):
        import hashlib

        digest = hashlib.sha256(
            "\n".join(sorted(P1_EVALUATION_TEXTS)).encode()
        ).hexdigest()
        self.assertEqual(digest, P1_EVALUATION_TEXTS_SHA256)
        self.assertEqual(len(P1_EVALUATION_TEXTS), 59)
        fixture_texts = {
            event["text"]
            for conversation in self.data["conversations"]
            for event in conversation["events"]
        }
        overlap = fixture_texts & P1_EVALUATION_TEXTS
        self.assertEqual(overlap, set())
        p1_stream = _p1_stream_texts()
        if p1_stream:
            self.assertEqual(fixture_texts & p1_stream, set())
        self.assertEqual(
            len(fixture_texts),
            sum(len(c["events"]) for c in self.data["conversations"]),
        )

    def test_includes_same_frame_event_pair(self):
        conversation = next(
            c
            for c in self.data["conversations"]
            if c["conversation_id"] == "p2-c10"
        )
        times = [event["t_ms"] for event in conversation["events"]]
        close_pairs = [
            (a, b)
            for a, b in zip(times, times[1:])
            if 0 <= b - a < 50
        ]
        self.assertEqual(close_pairs, [(800, 830)])
        self.assertLess(times[2], times[3])

    def test_validator_rejects_corruptions(self):
        def corrupted(mutator):
            data = copy.deepcopy(self.data)
            mutator(data)
            return data

        cases = {
            "bad_dim": lambda d: d["conversations"][0]["events"][0][
                "target"
            ].pop(),
            "out_of_range": lambda d: d["conversations"][0]["events"][0][
                "target"
            ].__setitem__(0, 1.2),
            "nan": lambda d: d["conversations"][0]["events"][0]["target"].__setitem__(
                0, float("nan")
            ),
            "decreasing_time": lambda d: d["conversations"][0]["events"][1].__setitem__(
                "t_ms", d["conversations"][0]["events"][0]["t_ms"] - 1
            ),
            "first_time_not_zero": lambda d: d["conversations"][0]["events"][
                0
            ].__setitem__("t_ms", 5),
            "human_ratings": lambda d: d["provenance"].__setitem__(
                "human_ratings", True
            ),
            "wrong_provenance_kind": lambda d: d["conversations"][0][
                "provenance"
            ].__setitem__("kind", "human_teacher"),
            "bad_kind": lambda d: d["conversations"][0]["events"][0].__setitem__(
                "kind", "emotion_label"
            ),
            "empty_text": lambda d: d["conversations"][0]["events"][0].__setitem__(
                "text", "   "
            ),
            "cross_split_group": lambda d: d["conversations"][2].__setitem__(
                "group_id", "p2-g5"
            ),
            "cross_split_repo": lambda d: d["conversations"][2].__setitem__(
                "repository_id", "p2-repo-c"
            ),
            "repo_group_mismatch": lambda d: d["conversations"][0].__setitem__(
                "repository_id", "p2-repo-b"
            ),
            "bad_split": lambda d: d["conversations"][0].__setitem__(
                "split", "dev"
            ),
            "step_too_large": lambda d: d["conversations"][0]["events"][2][
                "target"
            ].__setitem__(0, -1.0),
            "degenerate_trajectory": lambda d: [
                event.__setitem__("target", [0.0] * 8)
                for event in d["conversations"][0]["events"]
            ],
        }
        for name, mutator in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    validate_fixture(corrupted(mutator))


if __name__ == "__main__":
    unittest.main()
