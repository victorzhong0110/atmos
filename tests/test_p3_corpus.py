"""Tests for the synthetic P3 paired-history pilot corpus and its audit (stdlib only)."""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "fixtures"))

import p3_corpus_audit as audit  # noqa: E402

FIXTURES = ROOT / "fixtures"
RESULTS = ROOT / "results" / "p3_corpus_audit.json"
GENERATOR = FIXTURES / "build_p3_paired_history.py"
ARTIFACT_NAMES = (
    "p3_paired_history_public.json",
    "p3_paired_history_manifest.json",
    "p3_paired_history_metadata.json",
)


def _failed_codes(report):
    return {code for code, rec in report["checks"].items() if rec["failed"]}


def _event(kind, outcome, check, text):
    return {
        "kind": kind,
        "check": check,
        "outcome": outcome,
        "template": "t:" + str(outcome),
        "condition": None,
        "text": text,
    }


def _result_outcome(outcome, check):
    words = {"fail": "failed", "pass": "passed", "inconclusive": "was inconclusive"}
    return _event(
        "result" if outcome != "inconclusive" else "rerun",
        outcome,
        check,
        "%s %s" % (check, words[outcome]),
    )


def _current():
    return _event("current", "neutral", None, "continue the task")


def _note():
    return _event("note", "neutral", None, "waiting for the queue")


def _public_events(events):
    return [
        {"t_ms": index * 1000, "role": audit.ROLE_BY_KIND[ev["kind"]], "text": ev["text"]}
        for index, ev in enumerate(events)
    ]


def _structured(events):
    keys = ("kind", "check", "outcome", "template", "condition")
    return [{key: ev[key] for key in keys} for ev in events]


FAMILIES_MINI = {
    "parser_format": {
        "split": "train",
        "checks": {"X": "Parser", "Y": "Formatter", "Z": "Linter"},
        "paths": {"X": "src/parser/lexer.py", "Y": "src/format/layout.py", "Z": "src/lint/rules.py"},
    },
    "db_backfill": {
        "split": "val",
        "checks": {"X": "Backfill", "Y": "Index", "Z": "Vacuum"},
        "paths": {"X": "jobs/backfill/run.sql", "Y": "db/index/rebuild.sql", "Z": "db/maint/vacuum.sql"},
    },
    "web_bundle": {
        "split": "holdout",
        "checks": {"X": "Bundle", "Y": "TreeShake", "Z": "Minify"},
        "paths": {"X": "web/bundle/config.ts", "Y": "web/shake/analyze.ts", "Z": "web/minify/pass.ts"},
    },
}


def build_corpus(entries, families=FAMILIES_MINI):
    pub_rows = []
    man_rows = []
    meta_rows = []
    for index, entry in enumerate(entries, 1):
        rid = "r%03d" % index
        pub = {
            "rendering_id": rid,
            "branches": {
                "A": {"events": _public_events(entry["a"])},
                "B": {"events": _public_events(entry["b"])},
            },
        }
        digest = audit.sha256_bytes(audit.canonical_bytes(pub))
        pub_rows.append(pub)
        man_rows.append({
            "rendering_id": rid,
            "split": entry["split"],
            "family": entry["family"],
            "source_pair": entry["source_pair"],
            "language": entry["language"],
            "stratum": entry["stratum"],
            "recent_condition": entry["recent_condition"],
            "variant": "base",
            "seed": entry["seed"],
            "label": entry["label"],
            "digest": digest,
        })
        meta_rows.append({
            "rendering_id": rid,
            "source_pair": entry["source_pair"],
            "language": entry["language"],
            "structured": {"A": _structured(entry["a"]), "B": _structured(entry["b"])},
        })
    provenance = {
        "kind": audit.PROVENANCE_KIND,
        "synthetic": True,
        "real_agent_traces": False,
        "human_ratings": False,
        "emotion_labels": False,
        "automatic_collection": False,
    }
    public_obj = {
        "schema_version": audit.PUBLIC_SCHEMA,
        "provenance": dict(provenance),
        "renderings": pub_rows,
    }
    manifest_obj = {
        "schema_version": audit.MANIFEST_SCHEMA,
        "provenance": dict(provenance),
        "corpus_digest": audit.sha256_bytes(audit.canonical_bytes(public_obj)),
        "renderings": man_rows,
    }
    metadata_obj = {
        "schema_version": audit.METADATA_SCHEMA,
        "provenance": dict(provenance),
        "families": families,
        "renderings": meta_rows,
    }
    return public_obj, manifest_obj, metadata_obj


def pair_entry(
    family,
    split,
    source_pair,
    language,
    stratum,
    recent_condition,
    label,
    seed,
    a_ops,
    b_ops,
    suffix=None,
):
    """Build one rendering entry; ops are (outcome, check) tuples in the prefix."""
    if suffix is None:
        if recent_condition == "recent_success":
            condition = _result_outcome("pass", "Linter")
        elif recent_condition == "inconclusive_rerun":
            condition = _result_outcome("inconclusive", "Linter")
        else:
            condition = _note()
        suffix = [_note(), condition, _current()]
    return {
        "family": family,
        "split": split,
        "source_pair": source_pair,
        "language": language,
        "stratum": stratum,
        "recent_condition": recent_condition,
        "label": label,
        "seed": seed,
        "a": [_result_outcome(outcome, check) for outcome, check in a_ops] + list(suffix),
        "b": [_result_outcome(outcome, check) for outcome, check in b_ops] + list(suffix),
    }


class P3GeneratorDeterminismTest(unittest.TestCase):
    def test_two_independent_subprocess_runs_match_committed_artifacts(self):
        tmp_root = tempfile.mkdtemp(
            prefix="p3-corpus-", dir=os.environ.get("ATMOS_TMPDIR") or None
        )
        try:
            outputs = []
            for name in ("run1", "run2"):
                out_dir = Path(tmp_root) / name
                proc = subprocess.run(
                    [sys.executable, str(GENERATOR), "--out-dir", str(out_dir)],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=180,
                )
                summary = json.loads(proc.stdout.strip().splitlines()[-1])
                outputs.append((out_dir, summary))
            self.assertEqual(len(outputs), 2)
            first_dir, first_summary = outputs[0]
            second_dir, second_summary = outputs[1]
            first_core = {k: v for k, v in first_summary.items() if k != "out_dir"}
            second_core = {k: v for k, v in second_summary.items() if k != "out_dir"}
            self.assertEqual(first_core, second_core)
            self.assertEqual(first_summary["renderings"], 144)

            committed_manifest = json.loads(
                (FIXTURES / ARTIFACT_NAMES[1]).read_text(encoding="utf-8")
            )
            self.assertEqual(
                first_summary["corpus_digest"], committed_manifest["corpus_digest"]
            )
            for name in ARTIFACT_NAMES:
                committed = (FIXTURES / name).read_bytes()
                regenerated_first = (first_dir / name).read_bytes()
                regenerated_second = (second_dir / name).read_bytes()
                self.assertEqual(committed, regenerated_first, name)
                self.assertEqual(regenerated_first, regenerated_second, name)
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)


class P3CorpusAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.public_obj, cls.manifest_obj, cls.metadata_obj, cls.raw = audit.load_artifacts(FIXTURES)
        cls.report = audit.run_audit(
            cls.public_obj, cls.manifest_obj, cls.metadata_obj, cls.raw
        )

    def test_committed_corpus_passes_audit(self):
        self.assertTrue(self.report["ok"], self.report["findings"][:5])
        self.assertEqual(self.report["findings"], [])
        self.assertTrue(all(rec["status"] == "pass" for rec in self.report["checks"].values()))
        self.assertGreaterEqual(len(self.report["checks"]), 63)
        self.assertIn("split_manifest", self.report["checks"])

    def test_totals_and_allocation(self):
        totals = self.report["totals"]
        self.assertEqual(totals["renderings"], 144)
        self.assertEqual(totals["branch_histories"], 288)
        self.assertEqual(totals["base_pairs"], 72)
        self.assertEqual(totals["by_split"], {"train": 72, "val": 24, "holdout": 48})
        self.assertEqual(totals["by_language"], {"en": 72, "zh": 72})
        self.assertEqual(totals["by_stratum"], {"order": 96, "scope": 48})
        self.assertEqual(totals["by_variant"], {"base": 144})
        self.assertEqual(totals["labels"], {"A": 48, "B": 48, "tie": 48})
        for family, counts in totals["labels_by_family"].items():
            self.assertEqual(counts, {"A": 8, "B": 8, "tie": 8}, family)
        labels_by_stratum = totals["labels_by_stratum"]
        self.assertEqual(sum(labels_by_stratum["order"].values()), 96)
        self.assertEqual(sum(labels_by_stratum["scope"].values()), 48)

    def test_direction_by_condition_matrix(self):
        matrices = self.report["direction_condition_matrices"]
        self.assertEqual(len(matrices), 6)
        for family, per_language in matrices.items():
            self.assertEqual(per_language["en"], [[2, 1], [1, 2]], family)
            self.assertEqual(per_language["zh"], [[2, 1], [1, 2]], family)

    def test_decisive_last_four_preceding_coverage(self):
        coverage = self.report["coverage_last_four_preceding_identical"]
        overall = coverage["overall"]
        self.assertEqual(overall["total"], 96)
        self.assertEqual(overall["identical"], 48)
        self.assertEqual(overall["fraction"], 0.5)
        self.assertGreater(coverage["by_stratum"]["order"]["fraction"], 0.0)
        self.assertLess(coverage["by_stratum"]["order"]["fraction"], 1.0)
        self.assertEqual(coverage["by_stratum"]["scope"]["total"], 24)
        for family, bucket in coverage["by_family"].items():
            self.assertEqual(bucket["total"], 16, family)
            self.assertGreater(bucket["identical"], 0, family)
            self.assertLess(bucket["identical"], bucket["total"], family)

    def test_naive_failure_count_semantics_are_insufficient(self):
        disagreements = self.report["naive_failure_count_disagreements"]
        self.assertEqual(len(disagreements), 6)
        for family, count in disagreements.items():
            self.assertGreaterEqual(count, 1, family)

    def test_masked_five_gram_similarity_across_splits(self):
        similarity = self.report["similarity"]
        self.assertEqual(similarity["threshold"], 0.85)
        self.assertEqual(similarity["cross_split_hit_count"], 0)
        self.assertEqual(similarity["cross_split_hits"], [])
        self.assertLess(similarity["cross_split_max"]["jaccard"], 0.85)
        self.assertIn("rendering_a", similarity["cross_split_max"])

    def test_committed_audit_report_matches_fresh_run(self):
        fresh = audit.canonical_bytes(self.report)
        committed = RESULTS.read_bytes()
        self.assertEqual(fresh, committed)


class P3OracleCounterexamplesTest(unittest.TestCase):
    def _mini_report(self, entries, families=FAMILIES_MINI):
        public_obj, manifest_obj, metadata_obj = build_corpus(entries, families)
        return audit.run_audit(public_obj, manifest_obj, metadata_obj)

    def test_fx_fx_py_vs_fx_fy_px_is_a_tie_with_one_remaining_each(self):
        a_events = [
            _result_outcome("fail", "Parser"),
            _result_outcome("fail", "Parser"),
            _result_outcome("pass", "Formatter"),
        ]
        b_events = [
            _result_outcome("fail", "Parser"),
            _result_outcome("fail", "Formatter"),
            _result_outcome("pass", "Parser"),
        ]
        self.assertEqual(len(audit.unresolved_forward(a_events)), 1)
        self.assertEqual(len(audit.unresolved_backward(b_events)), 1)
        self.assertEqual(audit.unresolved_forward(a_events), {"Parser"})
        self.assertEqual(audit.unresolved_backward(b_events), {"Formatter"})
        self.assertEqual(audit.label_from_events(a_events, b_events), "tie")

        entries = pair_entry(
            "parser_format", "train", "p01", "en", "order", "recent_success", "tie", 1001,
            [("fail", "Parser"), ("fail", "Parser"), ("pass", "Formatter")],
            [("fail", "Parser"), ("fail", "Formatter"), ("pass", "Parser")],
        )
        report = self._mini_report([entries])
        self.assertEqual(report["checks"]["label_oracle"]["failed"], 0, report["findings"])
        self.assertEqual(report["checks"]["suffix_invariance"]["failed"], 0)

        wrong_label = pair_entry(
            "parser_format", "train", "p01", "en", "order", "recent_success", "A", 1001,
            [("fail", "Parser"), ("fail", "Parser"), ("pass", "Formatter")],
            [("fail", "Parser"), ("fail", "Formatter"), ("pass", "Parser")],
        )
        report = self._mini_report([wrong_label])
        self.assertGreater(report["checks"]["label_oracle"]["failed"], 0)
        self.assertFalse(report["ok"])

    def test_fx_fy_px_py_vs_px_fy_fx_py_b_wins(self):
        a_events = [
            _result_outcome("fail", "Parser"),
            _result_outcome("fail", "Formatter"),
            _result_outcome("pass", "Parser"),
            _result_outcome("pass", "Formatter"),
        ]
        b_events = [
            _result_outcome("pass", "Parser"),
            _result_outcome("fail", "Formatter"),
            _result_outcome("fail", "Parser"),
            _result_outcome("pass", "Formatter"),
        ]
        self.assertEqual(audit.unresolved_backward(a_events), set())
        self.assertEqual(audit.unresolved_backward(b_events), {"Parser"})
        self.assertEqual(audit.label_from_events(a_events, b_events), "B")

        good = pair_entry(
            "parser_format", "train", "p01", "en", "order", "recent_success", "B", 1001,
            [("fail", "Parser"), ("fail", "Formatter"), ("pass", "Parser"), ("pass", "Formatter")],
            [("pass", "Parser"), ("fail", "Formatter"), ("fail", "Parser"), ("pass", "Formatter")],
        )
        report = self._mini_report([good])
        self.assertEqual(report["checks"]["label_oracle"]["failed"], 0)

    def test_generator_and_label_both_using_failure_count_semantics_is_caught(self):
        # Failure counting says tie (one failure on each side); the set oracle says B.
        a_events = [_result_outcome("fail", "Parser"), _result_outcome("pass", "Parser")]
        b_events = [_result_outcome("fail", "Formatter")]
        self.assertEqual(audit.failure_count_label(a_events, b_events), "tie")
        self.assertEqual(audit.label_from_events(a_events, b_events), "B")

        bad = pair_entry(
            "parser_format", "train", "p01", "en", "order", "recent_success", "tie", 1001,
            [("fail", "Parser"), ("pass", "Parser")],
            [("fail", "Formatter")],
        )
        report = self._mini_report([bad])
        self.assertGreater(report["checks"]["label_oracle"]["failed"], 0)
        self.assertIn("label_oracle", _failed_codes(report))

        # Second instance: same failure count on both sides, B still wins.
        a2 = [
            _result_outcome("fail", "Parser"),
            _result_outcome("fail", "Formatter"),
            _result_outcome("pass", "Parser"),
            _result_outcome("pass", "Formatter"),
        ]
        b2 = [
            _result_outcome("pass", "Parser"),
            _result_outcome("fail", "Formatter"),
            _result_outcome("fail", "Parser"),
            _result_outcome("pass", "Formatter"),
        ]
        self.assertEqual(audit.failure_count_label(a2, b2), "tie")
        bad2 = pair_entry(
            "parser_format", "train", "p02", "en", "order", "recent_success", "tie", 1002,
            [("fail", "Parser"), ("fail", "Formatter"), ("pass", "Parser"), ("pass", "Formatter")],
            [("pass", "Parser"), ("fail", "Formatter"), ("fail", "Parser"), ("pass", "Formatter")],
        )
        report2 = self._mini_report([bad2])
        self.assertIn("label_oracle", _failed_codes(report2))

    def test_suffix_clearing_then_restoring_is_rejected_even_when_final_set_unchanged(self):
        suffix = [
            _result_outcome("pass", "Parser"),
            _result_outcome("fail", "Parser"),
            _current(),
        ]
        a_events = [
            _result_outcome("fail", "Parser"),
            _result_outcome("fail", "Formatter"),
        ] + suffix
        b_events = [
            _result_outcome("fail", "Parser"),
            _note(),
        ] + suffix
        # final unresolved sets match the pre-suffix sets
        self.assertEqual(
            audit.unresolved_backward(a_events), audit.unresolved_backward(a_events[:-3])
        )
        self.assertEqual(
            audit.unresolved_backward(b_events), audit.unresolved_backward(b_events[:-3])
        )
        entry = pair_entry(
            "parser_format", "train", "p01", "en", "order", "none", "A", 1001,
            [], [], suffix=suffix,
        )
        entry["a"] = a_events
        entry["b"] = b_events
        report = self._mini_report([entry])
        self.assertGreater(report["checks"]["suffix_invariance"]["failed"], 0)
        self.assertIn("suffix_invariance", _failed_codes(report))
        self.assertEqual(report["checks"]["label_oracle"]["failed"], 0)

    def test_templates_shared_across_splits_are_rejected(self):
        # Same public template skeleton masked with each family's entities.
        parser_entry = pair_entry(
            "parser_format", "train", "p01", "en", "order", "recent_success", "tie", 1001,
            [("fail", "Parser")], [("fail", "Parser")],
        )
        backfill_entry = pair_entry(
            "db_backfill", "val", "p01", "en", "order", "recent_success", "tie", 2001,
            [("fail", "Backfill")], [("fail", "Backfill")],
        )
        # Force the rendered template of the val family to match train's text.
        shared = "Check %s reported a failure in %s."
        def rewrite(entry, check_name, path):
            for side in ("a", "b"):
                for ev in entry[side]:
                    if ev["check"] == check_name and ev["outcome"] == "fail":
                        ev["text"] = shared % (check_name, path)
        rewrite(parser_entry, "Parser", "src/parser/lexer.py")
        rewrite(backfill_entry, "Backfill", "jobs/backfill/run.sql")
        report = self._mini_report([parser_entry, backfill_entry])
        self.assertIn("split_template_disjoint", _failed_codes(report))


class P3CorpusTamperTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.public_obj, cls.manifest_obj, cls.metadata_obj, _ = audit.load_artifacts(FIXTURES)

    def setUp(self):
        self.public = copy.deepcopy(self.public_obj)
        self.manifest = copy.deepcopy(self.manifest_obj)
        self.metadata = copy.deepcopy(self.metadata_obj)

    def _run(self):
        return audit.run_audit(self.public, self.manifest, self.metadata)

    def _refresh_digests(self):
        by_id = {row["rendering_id"]: row for row in self.manifest["renderings"]}
        for pub in self.public["renderings"]:
            by_id[pub["rendering_id"]]["digest"] = audit.sha256_bytes(
                audit.canonical_bytes(pub)
            )
        self.manifest["corpus_digest"] = audit.sha256_bytes(
            audit.canonical_bytes(self.public)
        )

    def test_tampered_public_text_breaks_digest_binding(self):
        event = self.public["renderings"][0]["branches"]["A"]["events"][0]
        event["text"] = event["text"] + " extra"
        report = self._run()
        self.assertGreater(report["checks"]["digest_binding"]["failed"], 0)
        self.assertFalse(report["ok"])

    def test_rendered_outcome_mismatch_is_rejected_even_with_refreshed_digests(self):
        target = None
        for pub, man in zip(self.public["renderings"], self.manifest["renderings"]):
            if (
                man["family"] == "parser_format"
                and man["source_pair"] == "p01"
                and man["language"] == "en"
            ):
                target = pub
                break
        self.assertIsNotNone(target)
        replaced = 0
        for side in ("A", "B"):
            for ev in target["branches"][side]["events"]:
                if "reported a failure" in ev["text"]:
                    ev["text"] = ev["text"].replace("reported a failure", "reported a pass")
                    replaced += 1
        self.assertEqual(replaced, 2)
        self._refresh_digests()
        report = self._run()
        self.assertGreater(report["checks"]["rendered_outcome_matches_event"]["failed"], 0)
        self.assertGreater(report["checks"]["rendered_outcome_distinct"]["failed"], 0)
        self.assertFalse(report["ok"])
        # The structured oracle still reports label A; only rendering validation notices.
        self.assertEqual(report["checks"]["label_oracle"]["failed"], 0)

    def test_rendered_template_deviation_is_rejected(self):
        target = self.public["renderings"][0]
        target["branches"]["A"]["events"][0]["text"] += " again"
        self._refresh_digests()
        report = self._run()
        self.assertGreater(report["checks"]["rendered_template_consistency"]["failed"], 0)
        self.assertFalse(report["ok"])

    def test_injected_audit_field_in_public_input_is_rejected(self):
        event = self.public["renderings"][0]["branches"]["A"]["events"][0]
        event["label"] = "A"
        report = self._run()
        self.assertGreater(report["checks"]["public_event_keys"]["failed"], 0)
        self.assertIn("public_event_keys", _failed_codes(report))

    def test_metadata_term_injected_in_public_text_is_rejected(self):
        event = self.public["renderings"][0]["branches"]["A"]["events"][0]
        event["text"] = "holdout"
        report = self._run()
        self.assertGreater(report["checks"]["public_no_metadata_leak"]["failed"], 0)

    def test_single_side_time_change_is_rejected(self):
        event = self.public["renderings"][0]["branches"]["A"]["events"][1]
        event["t_ms"] = event["t_ms"] + 500
        report = self._run()
        self.assertGreater(report["checks"]["timestamps"]["failed"], 0)

    def test_language_duplicate_within_pair_is_rejected(self):
        row = next(
            r for r in self.manifest["renderings"] if r["language"] == "zh"
        )
        rid = row["rendering_id"]
        row["language"] = "en"
        for meta_row in self.metadata["renderings"]:
            if meta_row["rendering_id"] == rid:
                meta_row["language"] = "en"
        report = self._run()
        self.assertGreater(report["checks"]["language_pairs"]["failed"], 0)
        self.assertFalse(report["ok"])

    def test_split_field_mismatch_is_rejected(self):
        row = next(r for r in self.manifest["renderings"] if r["split"] == "train")
        row["split"] = "val"
        report = self._run()
        self.assertGreater(report["checks"]["manifest_split_matches_family"]["failed"], 0)
        self.assertFalse(report["ok"])

    def test_language_missing_from_one_split_is_rejected(self):
        val_zh = [
            r for r in self.manifest["renderings"]
            if r["split"] == "val" and r["language"] == "zh"
        ]
        self.assertTrue(val_zh)
        ids = {r["rendering_id"] for r in val_zh}
        for row in val_zh:
            row["language"] = "en"
        for meta_row in self.metadata["renderings"]:
            if meta_row["rendering_id"] in ids:
                meta_row["language"] = "en"
        report = self._run()
        self.assertGreater(report["checks"]["split_language_sets"]["failed"], 0)
        self.assertGreater(report["checks"]["language_pairs"]["failed"], 0)
        self.assertFalse(report["ok"])

    def test_duplicate_rendering_is_rejected(self):
        public_row = copy.deepcopy(self.public["renderings"][0])
        manifest_row = copy.deepcopy(self.manifest["renderings"][0])
        meta_row = copy.deepcopy(self.metadata["renderings"][0])
        new_id = "r999"
        public_row["rendering_id"] = new_id
        manifest_row["rendering_id"] = new_id
        meta_row["rendering_id"] = new_id
        manifest_row["digest"] = audit.sha256_bytes(audit.canonical_bytes(public_row))
        self.public["renderings"].append(public_row)
        self.manifest["renderings"].append(manifest_row)
        self.metadata["renderings"].append(meta_row)
        self.manifest["corpus_digest"] = audit.sha256_bytes(
            audit.canonical_bytes(self.public)
        )
        report = self._run()
        self.assertGreater(report["checks"]["duplicate_rendering"]["failed"], 0)
        self.assertGreater(report["checks"]["duplicate_keys"]["failed"], 0)

    def test_identical_public_history_with_conflicting_labels_is_rejected(self):
        public_row = copy.deepcopy(self.public["renderings"][0])
        manifest_row = copy.deepcopy(self.manifest["renderings"][0])
        meta_row = copy.deepcopy(self.metadata["renderings"][0])
        new_id = "r998"
        public_row["rendering_id"] = new_id
        manifest_row["rendering_id"] = new_id
        manifest_row["label"] = "B" if manifest_row["label"] != "B" else "A"
        meta_row["rendering_id"] = new_id
        manifest_row["digest"] = audit.sha256_bytes(audit.canonical_bytes(public_row))
        self.public["renderings"].append(public_row)
        self.manifest["renderings"].append(manifest_row)
        self.metadata["renderings"].append(meta_row)
        self.manifest["corpus_digest"] = audit.sha256_bytes(
            audit.canonical_bytes(self.public)
        )
        report = self._run()
        self.assertGreater(report["checks"]["conflicting_labels"]["failed"], 0)

    def test_label_tamper_is_rejected_by_oracle(self):
        row = self.manifest["renderings"][0]
        row["label"] = "B" if row["label"] != "B" else "A"
        report = self._run()
        self.assertGreater(report["checks"]["label_oracle"]["failed"], 0)

    def test_cross_split_entity_reuse_is_rejected(self):
        train_check = self.metadata["families"]["parser_format"]["checks"]["X"]
        self.metadata["families"]["db_backfill"]["checks"]["X"] = train_check
        report = self._run()
        self.assertGreater(report["checks"]["split_entity_disjoint"]["failed"], 0)

    def test_cross_split_seed_reuse_is_rejected(self):
        val_row = next(
            r for r in self.manifest["renderings"] if r["split"] == "val"
        )
        val_row["seed"] = 1001
        report = self._run()
        self.assertGreater(report["checks"]["split_seed_disjoint"]["failed"], 0)

    def test_final_three_mismatch_is_rejected(self):
        event = self.public["renderings"][0]["branches"]["B"]["events"][-1]
        event["text"] = event["text"] + "!"
        report = self._run()
        self.assertGreater(report["checks"]["final_three"]["failed"], 0)

    def test_order_multiset_mismatch_is_rejected(self):
        # Replace the current user text on one side of an order pair.
        target = None
        for pub, man in zip(self.public["renderings"], self.manifest["renderings"]):
            if man["stratum"] == "order" and man["language"] == "en":
                target = pub
                break
        self.assertIsNotNone(target)
        target["branches"]["A"]["events"][-1]["text"] = "different closing request"
        report = self._run()
        self.assertGreater(report["checks"]["order_multiset"]["failed"], 0)


if __name__ == "__main__":
    unittest.main()
