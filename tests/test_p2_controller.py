"""Opt-in tests for controllers/train.py (requires torch + cached model)."""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@unittest.skipUnless(
    os.environ.get("ATMOS_TEST_CONTROLLER") == "1",
    "set ATMOS_TEST_CONTROLLER=1 to run controller tests",
)
class P2ControllerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sentence_transformers import SentenceTransformer
        import controllers.train as train

        cls.train = train
        cls.encoder = SentenceTransformer(train.MODEL_NAME, device="cpu")
        cls.tokenizer = cls.encoder.tokenizer
        cls.keep = int(
            cls.encoder.max_seq_length
        ) - cls.tokenizer.num_special_tokens_to_add(pair=False)
        cls.doc = json.loads(
            (ROOT / "fixtures" / "p2_teacher_synthetic.json").read_text()
        )
        cls.rows_true, cls.context_true = train.prepare(
            cls.doc, cls.encoder, True
        )
        cls.rows_false, cls.context_false = train.prepare(
            cls.doc, cls.encoder, False
        )

    def test_controller_forward_and_streaming_match(self):
        import torch

        torch.manual_seed(0)
        for recurrent in (False, True):
            with self.subTest(recurrent=recurrent):
                model = self.train.Controller(recurrent).eval()
                x = torch.randn(2, 4, 388) * 2.0
                with torch.no_grad():
                    out = model(x)
                self.assertEqual(tuple(out.shape), (2, 4, 8))
                self.assertTrue(torch.isfinite(out).all())
                self.assertLessEqual(out.abs().max().item(), 1.0)
                with torch.no_grad():
                    full = model(x[:1])
                    hidden = None
                    steps = []
                    for index in range(4):
                        pred, hidden = model.step(
                            x[:1, index, :], hidden
                        )
                        steps.append(pred)
                    streamed = torch.stack(steps, dim=1)
                self.assertTrue(
                    torch.allclose(full, streamed, atol=1e-5),
                    (full - streamed).abs().max().item(),
                )

    def test_gru_hidden_resets_between_conversations(self):
        import torch

        torch.manual_seed(1)
        model = self.train.Controller(True).eval()
        x_a = torch.randn(1, 3, 388)
        x_b = torch.randn(1, 3, 388)
        with torch.no_grad():
            fresh_b = model(x_b)
            hidden = None
            for index in range(3):
                _pred, hidden = model.step(x_a[:, index, :], hidden)
            carried = []
            for index in range(3):
                pred, hidden = model.step(x_b[:, index, :], hidden)
                carried.append(pred)
            carried = torch.stack(carried, dim=1)
            hidden = None
            reset = []
            for index in range(3):
                pred, hidden = model.step(x_b[:, index, :], hidden)
                reset.append(pred)
            reset = torch.stack(reset, dim=1)
        self.assertFalse(
            torch.allclose(carried, fresh_b, atol=1e-5),
            "GRU hidden state from a prior conversation did not change output",
        )
        self.assertTrue(
            torch.allclose(reset, fresh_b, atol=1e-5),
            "hidden=None did not reset the GRU state",
        )

    def test_prepare_is_causal_no_future_leak(self):
        import torch

        truncated = copy.deepcopy(self.doc)
        for conversation in truncated["conversations"]:
            conversation["events"] = conversation["events"][:2]
        rows_trunc, _ = self.train.prepare(truncated, self.encoder, True)
        for full_row, trunc_row in zip(self.rows_true, rows_trunc):
            self.assertEqual(trunc_row["x"].shape[1], 2)
            self.assertTrue(
                torch.allclose(
                    full_row["x"][:, :2, :], trunc_row["x"], atol=1e-6
                )
            )
            self.assertTrue(
                torch.allclose(
                    full_row["y"][:, :2, :], trunc_row["y"], atol=0
                )
            )

        perturbed = copy.deepcopy(self.doc)
        for conversation in perturbed["conversations"]:
            events = conversation["events"]
            if len(events) >= 2:
                events[-1]["text"] = "FUTURE PERTURBATION NOT SEEN EARLIER"
                events[-1]["kind"] = "tool_event"
                events[-1]["t_ms"] = events[-1]["t_ms"] + 5000
        rows_pert, _ = self.train.prepare(perturbed, self.encoder, True)
        for full_row, pert_row in zip(self.rows_true, rows_pert):
            self.assertTrue(
                torch.allclose(
                    full_row["x"][:, :-1, :],
                    pert_row["x"][:, :-1, :],
                    atol=1e-6,
                )
            )

    def test_tail_window_matches_p1_policy(self):
        short = "line one\nline two with spaces  and punctuation."
        text, raw_count, truncated = self.train.tail_text(
            short, self.tokenizer, self.keep
        )
        self.assertEqual(text, short)
        self.assertFalse(truncated)
        self.assertEqual(
            raw_count,
            len(
                self.tokenizer(
                    short,
                    add_special_tokens=False,
                    truncation=False,
                )["input_ids"]
            ),
        )

        filler = "shared head status sentence with several words. " * 30
        p1 = filler + "first tail words fail."
        p2 = filler + "second tail words pass."
        t1, raw1, trunc1 = self.train.tail_text(
            p1, self.tokenizer, self.keep
        )
        t2, raw2, trunc2 = self.train.tail_text(
            p2, self.tokenizer, self.keep
        )
        self.assertTrue(trunc1 and trunc2)
        self.assertGreater(raw1, self.keep)
        self.assertGreater(raw2, self.keep)
        for value in (t1, t2):
            length = len(
                self.tokenizer(
                    value,
                    add_special_tokens=False,
                    truncation=False,
                )["input_ids"]
            )
            self.assertLessEqual(length, self.keep)
        self.assertNotEqual(t1, t2)

        older_a = "alpha " + filler + " common tail ending here."
        older_b = "beta " + filler + " common tail ending here."
        ta, _, _ = self.train.tail_text(older_a, self.tokenizer, self.keep)
        tb, _, _ = self.train.tail_text(older_b, self.tokenizer, self.keep)
        self.assertEqual(ta, tb)

    def test_elapsed_feature_and_ablation(self):
        import torch

        self.assertEqual(
            self.train.elapsed_feature(800, 0, True),
            math.log1p(0.8),
        )
        self.assertAlmostEqual(
            self.train.elapsed_feature(830, 800, True),
            math.log1p(0.03),
        )
        self.assertEqual(self.train.elapsed_feature(1000, 0, False), 0.0)
        row = next(
            row
            for row in self.rows_true
            if row["conversation_id"] == "p2-c10"
        )
        elapsed_col = row["x"][0, :, 384].tolist()
        self.assertAlmostEqual(elapsed_col[1], math.log1p(0.8), places=6)
        self.assertAlmostEqual(
            elapsed_col[2], math.log1p(0.03), places=6
        )
        for row_false in self.rows_false:
            self.assertTrue(
                torch.all(row_false["x"][0, :, 384] == 0.0)
            )
        self.assertEqual(self.context_true["keep_tokens"], self.keep)
        self.assertEqual(self.context_true["events"], 58)

    def test_probe_inputs_match_and_affine_readout(self):
        import torch

        probe_doc = self.train.build_probe_doc(
            self.encoder, self.keep
        )
        probe_rows, _ = self.train.prepare(
            probe_doc, self.encoder, True
        )
        self.assertEqual(
            len(probe_rows), len(self.train.PROBE_PAIRS) * 2
        )
        for index in range(len(self.train.PROBE_PAIRS)):
            row_a = next(
                row
                for row in probe_rows
                if row["conversation_id"] == f"probe-{index}-a"
            )
            row_b = next(
                row
                for row in probe_rows
                if row["conversation_id"] == f"probe-{index}-b"
            )
            self.assertTrue(
                torch.allclose(
                    row_a["x"][:, -1, :],
                    row_b["x"][:, -1, :],
                    atol=1e-6,
                )
            )
            self.assertTrue(
                torch.allclose(
                    row_a["hash"][:, -1, :],
                    row_b["hash"][:, -1, :],
                    atol=1e-6,
                )
            )

        torch.manual_seed(2)
        xs = torch.randn(12, 8)
        true_w = torch.randn(8, 8)
        true_b = torch.randn(8)
        targets = xs @ true_w + true_b
        calibration = self.train.fit_affine(
            [xs[i : i + 1].unsqueeze(0) for i in range(len(xs))],
            [targets[i : i + 1].unsqueeze(0) for i in range(len(xs))],
            ridge=1e-8,
        )
        predictions = self.train.apply_readout(xs.unsqueeze(0), calibration)
        self.assertTrue(
            torch.allclose(predictions[0], targets, atol=1e-3)
        )


if __name__ == "__main__":
    unittest.main()
