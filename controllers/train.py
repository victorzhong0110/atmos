"""Synthetic smoke experiment only. Run from repository root."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
import time
from pathlib import Path

# On the owner's macOS Python environment, importing torch before
# sentence_transformers aborts with OMP Error #15 (duplicate libomp).
# Import sentence_transformers first; do not mask it with KMP_DUPLICATE_LIB_OK.
from sentence_transformers import SentenceTransformer
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from encoders import hash_encode  # noqa: E402

KINDS = ("status_text", "tool_event", "user_message")
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SPLITS = ("train", "val", "test")
RIDGE = 1e-3

PROBE_FILLER_SENTENCE = (
    "Queue status note: the worker pool reports steady progress while the batch "
    "continues through the normal pipeline."
)
PROBE_PAIRS = (
    {
        "name": "status-probe",
        "kinds": ("user_message", "status_text", "status_text"),
        "times": (0, 1000, 2000),
        "histories": (
            "The deploy failed on worker one and the queue paused.",
            "The cache warmed on worker two and the queue stayed smooth.",
        ),
        "current": "The rollout finished and the latency dashboard looks steady.",
    },
    {
        "name": "user-probe",
        "kinds": ("status_text", "status_text", "user_message"),
        "times": (0, 1500, 3200),
        "histories": (
            "An alert mentioned slow indexing during the morning batch.",
            "A status note mentioned normal indexing during the morning batch.",
        ),
        "current": "Please summarize the current dashboard state.",
    },
)


class Controller(nn.Module):
    def __init__(self, recurrent):
        super().__init__()
        self.recurrent = recurrent
        self.core = (
            nn.GRU(388, 64, batch_first=True)
            if recurrent
            else nn.Sequential(nn.Linear(388, 64), nn.Tanh())
        )
        self.head = nn.Sequential(nn.Linear(64, 8), nn.Tanh())

    def forward(self, x):
        if self.recurrent:
            h, _ = self.core(x)
        else:
            h = self.core(x)
        return self.head(h)

    def step(self, x, hidden=None):
        """Single-event step. x is [B, 388]; hidden resets when None."""
        if self.recurrent:
            out, next_hidden = self.core(x.unsqueeze(1), hidden)
            return self.head(out[:, -1, :]), next_hidden
        return self.head(self.core(x)), None


def tail_text(prefix, tokenizer, keep):
    """Keep the newest model tokens, matching PR #1 tail policy.

    Returns (text_for_model, raw_token_count, truncated). Short prefixes are
    returned unchanged (no decode/re-encode rewriting).
    """
    ids = tokenizer(
        prefix,
        add_special_tokens=False,
        truncation=False,
        verbose=False,
    )["input_ids"]
    raw_count = len(ids)
    if raw_count <= keep:
        return prefix, raw_count, False
    kept = list(ids[-keep:])
    text = tokenizer.decode(kept, skip_special_tokens=True)

    def token_count(value):
        return len(
            tokenizer(
                value,
                add_special_tokens=False,
                truncation=False,
                verbose=False,
            )["input_ids"]
        )

    while len(kept) > 1 and token_count(text) > keep:
        kept = kept[1:]
        text = tokenizer.decode(kept, skip_special_tokens=True)
    return text, raw_count, True


def elapsed_feature(t_ms, prev_ms, enabled):
    if not enabled:
        return 0.0
    return math.log1p(max(0.0, float(t_ms - prev_ms)) / 1000.0)


def prepare(doc, encoder, elapsed):
    rows = []
    tokenizer = encoder.tokenizer
    keep = int(encoder.max_seq_length) - tokenizer.num_special_tokens_to_add(
        pair=False
    )
    truncated_events = 0
    max_raw_tokens = 0
    total_events = 0
    for conversation in doc["conversations"]:
        prefix = ""
        xs, ys, embs, hashes = [], [], [], []
        prev = 0
        for event in conversation["events"]:
            total_events += 1
            prefix += ("\n" if prefix else "") + event["text"]
            model_text, raw_count, truncated = tail_text(
                prefix, tokenizer, keep
            )
            max_raw_tokens = max(max_raw_tokens, raw_count)
            if truncated:
                truncated_events += 1
            vector = encoder.encode(
                model_text,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vector = (
                vector.tolist()
                if hasattr(vector, "tolist")
                else list(vector)
            )
            dt = elapsed_feature(event["t_ms"], prev, elapsed)
            prev = event["t_ms"]
            xs.append(
                list(vector)
                + [dt]
                + [float(event["kind"] == kind) for kind in KINDS]
            )
            embs.append(list(vector))
            hashes.append(hash_encode(prefix))
            ys.append(event["target"])
        rows.append(
            {
                "split": conversation["split"],
                "conversation_id": conversation.get("conversation_id"),
                "x": torch.tensor(xs, dtype=torch.float32).unsqueeze(0),
                "y": torch.tensor(ys, dtype=torch.float32).unsqueeze(0),
                "emb": torch.tensor(embs, dtype=torch.float32).unsqueeze(0),
                "hash": torch.tensor(hashes, dtype=torch.float32).unsqueeze(0),
            }
        )
    context = {
        "keep_tokens": keep,
        "events": total_events,
        "truncated_events": truncated_events,
        "max_raw_tokens": max_raw_tokens,
    }
    return rows, context


def split_rows(rows, split):
    return [row for row in rows if row["split"] == split]


def _percentile(sorted_values, q):
    if not sorted_values:
        return 0.0
    rank = (len(sorted_values) - 1) * q / 100.0
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (
        sorted_values[high] - sorted_values[low]
    ) * (rank - low)


def compute_metrics(preds, targets):
    errors, squares, adjacent = [], [], []
    target_adjacent = []
    target_values, pred_values = [], []
    for pred, target in zip(preds, targets):
        if pred.shape != target.shape:
            raise ValueError(f"shape mismatch: {pred.shape} vs {target.shape}")
        diff = pred - target
        errors.extend(diff.abs().flatten().tolist())
        squares.extend(diff.square().flatten().tolist())
        if pred.shape[1] > 1:
            adjacent.extend(
                (pred[:, 1:, :] - pred[:, :-1, :]).abs().flatten().tolist()
            )
            target_adjacent.extend(
                (target[:, 1:, :] - target[:, :-1, :])
                .abs()
                .flatten()
                .tolist()
            )
        target_values.extend(target.flatten().tolist())
        pred_values.extend(pred.flatten().tolist())

    def mean_abs(values):
        return sum(abs(v) for v in values) / max(1, len(values))

    def std(values):
        if not values:
            return 0.0
        mean = sum(values) / len(values)
        return math.sqrt(
            sum((v - mean) ** 2 for v in values) / len(values)
        )

    target_mean_abs = mean_abs(target_values)
    pred_mean_abs = mean_abs(pred_values)
    pred_adjacent = sum(adjacent) / max(1, len(adjacent))
    target_adjacent_mean = sum(target_adjacent) / max(1, len(target_adjacent))
    return {
        "mae": sum(errors) / max(1, len(errors)),
        "rmse": math.sqrt(sum(squares) / max(1, len(squares))),
        "mean_adjacent_abs_change": pred_adjacent,
        "target_mean_adjacent_abs_change": target_adjacent_mean,
        "prediction_variation_ratio": (
            pred_adjacent / target_adjacent_mean
            if target_adjacent_mean
            else 0.0
        ),
        "target_mean_abs": target_mean_abs,
        "target_std": std(target_values),
        "prediction_mean_abs": pred_mean_abs,
        "prediction_std": std(pred_values),
        "prediction_min": min(pred_values) if pred_values else 0.0,
        "prediction_max": max(pred_values) if pred_values else 0.0,
        "prediction_target_scale_ratio": (
            pred_mean_abs / target_mean_abs if target_mean_abs else 0.0
        ),
    }


@torch.no_grad()
def measure_sequence_forward_ms_per_event(model, subset, repeats=10):
    model.eval()
    for row in subset:
        model(row["x"])
    times = []
    for _ in range(repeats):
        for row in subset:
            start = time.perf_counter_ns()
            model(row["x"])
            elapsed_ms = (time.perf_counter_ns() - start) / 1e6
            times.append(elapsed_ms / row["x"].shape[1])
    return sum(times) / max(1, len(times))


@torch.no_grad()
def measure_streaming_latency(model, subset, repeats=50):
    """Single-event step latency with per-conversation hidden reset."""
    model.eval()
    for _ in range(3):
        for row in subset:
            hidden = None
            for index in range(row["x"].shape[1]):
                _pred, hidden = model.step(row["x"][:, index, :], hidden)
    samples = []
    for _ in range(repeats):
        for row in subset:
            hidden = None
            for index in range(row["x"].shape[1]):
                x_t = row["x"][:, index, :]
                start = time.perf_counter_ns()
                _pred, hidden = model.step(x_t, hidden)
                samples.append((time.perf_counter_ns() - start) / 1e6)
    samples.sort()
    return {
        "split": "test",
        "events_per_pass": sum(row["x"].shape[1] for row in subset),
        "repeats": repeats,
        "n_samples": len(samples),
        "p50_ms": _percentile(samples, 50),
        "p95_ms": _percentile(samples, 95),
        "mean_ms": sum(samples) / max(1, len(samples)),
        "max_ms": samples[-1] if samples else 0.0,
    }


def fit_affine(features, targets, ridge=RIDGE):
    """Ridge affine readout fitted on train-split features/targets only."""
    x = torch.cat(
        [feature.reshape(-1, feature.shape[-1]) for feature in features],
        dim=0,
    ).double()
    y = torch.cat(
        [target.reshape(-1, target.shape[-1]) for target in targets],
        dim=0,
    ).double()
    xb = torch.cat(
        [x, torch.ones(x.shape[0], 1, dtype=torch.float64)], dim=1
    )
    reg = torch.eye(xb.shape[1], dtype=torch.float64) * ridge
    reg[-1, -1] = 0.0
    weights = torch.linalg.solve(xb.T @ xb + reg, xb.T @ y)
    return {
        "W": weights[:-1].float(),
        "b": weights[-1].float(),
        "ridge": ridge,
    }


@torch.no_grad()
def apply_readout(features, calibration):
    return features @ calibration["W"] + calibration["b"]


def evaluate_comparator(rows, feature_fn):
    train_rows = split_rows(rows, "train")
    calibration = fit_affine(
        [feature_fn(row) for row in train_rows],
        [row["y"] for row in train_rows],
    )
    splits = {}
    with torch.no_grad():
        for split in SPLITS:
            subset = split_rows(rows, split)
            preds = [
                apply_readout(feature_fn(row), calibration)
                for row in subset
            ]
            splits[split] = compute_metrics(
                preds, [row["y"] for row in subset]
            )
    return splits, calibration


def projection_matrix(seed):
    import numpy as np

    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(384, 8))
    matrix /= np.linalg.norm(matrix, axis=0)
    return torch.tensor(matrix, dtype=torch.float32)


def build_probe_doc(encoder, keep):
    def token_count(text):
        return len(
            encoder.tokenizer(
                text,
                add_special_tokens=False,
                truncation=False,
                verbose=False,
            )["input_ids"]
        )

    filler = PROBE_FILLER_SENTENCE
    while token_count(filler) <= keep + 16:
        filler = filler + " " + PROBE_FILLER_SENTENCE
    conversations = []
    for index, pair in enumerate(PROBE_PAIRS):
        for variant, history in zip(("a", "b"), pair["histories"]):
            events = [
                {
                    "t_ms": pair["times"][0],
                    "kind": pair["kinds"][0],
                    "text": history,
                    "target": [0.0] * 8,
                },
                {
                    "t_ms": pair["times"][1],
                    "kind": pair["kinds"][1],
                    "text": filler,
                    "target": [0.0] * 8,
                },
                {
                    "t_ms": pair["times"][2],
                    "kind": pair["kinds"][2],
                    "text": pair["current"],
                    "target": [0.0] * 8,
                },
            ]
            conversations.append(
                {
                    "conversation_id": f"probe-{index}-{variant}",
                    "split": "probe",
                    "events": events,
                }
            )
    return {"conversations": conversations}


@torch.no_grad()
def probe_summary(pred_fn, probe_rows):
    """Prediction difference under matched current input / different history."""
    feature_diffs = []
    pred_max = []
    pred_mean = []
    for index in range(len(PROBE_PAIRS)):
        pair_rows = [
            row
            for row in probe_rows
            if row["conversation_id"].startswith(f"probe-{index}-")
        ]
        if len(pair_rows) != 2:
            raise RuntimeError(f"probe pair {index} has {len(pair_rows)} rows")
        row_a, row_b = pair_rows
        feature_diff = (
            (row_a["x"][:, -1, :] - row_b["x"][:, -1, :])
            .abs()
            .max()
            .item()
        )
        feature_diffs.append(feature_diff)
        if feature_diff > 1e-6:
            raise RuntimeError(
                f"probe pair {index} current inputs differ: {feature_diff}"
            )
        pred_a = pred_fn(row_a)
        pred_b = pred_fn(row_b)
        diff = (pred_a[:, -1, :] - pred_b[:, -1, :]).abs()
        pred_max.append(diff.max().item())
        pred_mean.append(diff.mean().item())
    return {
        "pairs": len(PROBE_PAIRS),
        "feature_max_abs_diff": max(feature_diffs),
        "mean_abs_prediction_diff": sum(pred_mean) / len(pred_mean),
        "max_abs_prediction_diff": max(pred_max),
        "per_pair_max_abs_prediction_diff": pred_max,
    }


def calibration_meta(calibration, feature):
    return {
        "fit_split": "train",
        "method": "affine_ridge",
        "ridge": calibration["ridge"],
        "feature": feature,
    }


def target_scale_summary(rows):
    summary = {}
    for split in SPLITS:
        values = [
            value
            for row in split_rows(rows, split)
            for value in row["y"].flatten().tolist()
        ]
        mean = sum(values) / max(1, len(values))
        summary[split] = {
            "mean_abs": sum(abs(v) for v in values) / max(1, len(values)),
            "std": math.sqrt(
                sum((v - mean) ** 2 for v in values) / max(1, len(values))
            ),
            "min": min(values) if values else 0.0,
            "max": max(values) if values else 0.0,
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fixture", default="fixtures/p2_teacher_synthetic.json"
    )
    parser.add_argument("--out", default="results/p2_smoke.json")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--stream-repeats", type=int, default=50)
    parser.add_argument("--sequence-repeats", type=int, default=10)
    args = parser.parse_args()

    torch.set_num_threads(1)
    doc = json.loads(Path(args.fixture).read_text())
    encoder = SentenceTransformer(MODEL_NAME, device="cpu")
    keep = int(
        encoder.max_seq_length
    ) - encoder.tokenizer.num_special_tokens_to_add(pair=False)
    probe_doc = build_probe_doc(encoder, keep)

    rows_by_elapsed = {}
    contexts_by_elapsed = {}
    probe_rows_by_elapsed = {}
    for elapsed in (True, False):
        rows_by_elapsed[elapsed], contexts_by_elapsed[elapsed] = prepare(
            doc, encoder, elapsed
        )
        probe_rows_by_elapsed[elapsed], _ = prepare(
            probe_doc, encoder, elapsed
        )
    rows = rows_by_elapsed[True]

    runs = []
    for elapsed in (True, False):
        elapsed_rows = rows_by_elapsed[elapsed]
        probe_rows = probe_rows_by_elapsed[elapsed]
        train_rows = split_rows(elapsed_rows, "train")
        val_rows = split_rows(elapsed_rows, "val")
        for seed in (0, 1, 2):
            for recurrent in (False, True):
                name = "gru" if recurrent else "mlp"
                torch.manual_seed(seed)
                model = Controller(recurrent)
                opt = torch.optim.Adam(model.parameters(), lr=.003)
                best_val, best_state, best_epoch = float("inf"), None, None
                for epoch in range(1, args.epochs + 1):
                    model.train()
                    opt.zero_grad()
                    loss = torch.stack(
                        [
                            (model(row["x"]) - row["y"]).square().mean()
                            for row in train_rows
                        ]
                    ).mean()
                    loss.backward()
                    opt.step()
                    model.eval()
                    with torch.no_grad():
                        val_preds = [
                            model(row["x"]) for row in val_rows
                        ]
                        val_mae = compute_metrics(
                            val_preds, [row["y"] for row in val_rows]
                        )["mae"]
                    if val_mae < best_val:
                        best_val = val_mae
                        best_epoch = epoch
                        best_state = {
                            key: value.detach().clone()
                            for key, value in model.state_dict().items()
                        }
                model.load_state_dict(best_state)
                model.eval()
                splits = {}
                with torch.no_grad():
                    for split in SPLITS:
                        subset = split_rows(elapsed_rows, split)
                        preds = [model(row["x"]) for row in subset]
                        metrics = compute_metrics(
                            preds, [row["y"] for row in subset]
                        )
                        splits[split] = metrics
                splits["test"]["sequence_forward_ms_per_event"] = (
                    measure_sequence_forward_ms_per_event(
                        model,
                        split_rows(elapsed_rows, "test"),
                        args.sequence_repeats,
                    )
                )
                streaming = measure_streaming_latency(
                    model,
                    split_rows(elapsed_rows, "test"),
                    args.stream_repeats,
                )
                probe = probe_summary(
                    lambda row, m=model: m(row["x"]), probe_rows
                )
                run = {
                    "model": name,
                    "seed": seed,
                    "elapsed": elapsed,
                    "best_epoch": best_epoch,
                    "best_val_mae": best_val,
                    "splits": splits,
                    "streaming_latency_ms": streaming,
                    "history_probe": probe,
                }
                runs.append(run)
                print(
                    f"[controller] {name} seed={seed} elapsed={elapsed} "
                    f"best_epoch={best_epoch} val_mae={best_val:.4f} "
                    f"test_mae={splits['test']['mae']:.4f}",
                    flush=True,
                )

    comparators = []
    probe_rows = probe_rows_by_elapsed[True]

    with torch.no_grad():
        zero_splits = {}
        for split in SPLITS:
            subset = split_rows(rows, split)
            zero_splits[split] = compute_metrics(
                [torch.zeros_like(row["y"]) for row in subset],
                [row["y"] for row in subset],
            )
    zero_probe = probe_summary(
        lambda row: torch.zeros_like(row["y"]), probe_rows
    )
    comparators.append(
        {
            "model": "zero",
            "calibration": None,
            "splits": zero_splits,
            "history_probe": zero_probe,
            "note": "constant zero prediction; degenerate scale reference",
        }
    )

    hash_splits, hash_calib = evaluate_comparator(
        rows, lambda row: row["hash"]
    )
    hash_probe = probe_summary(
        lambda row, c=hash_calib: apply_readout(row["hash"], c),
        probe_rows,
    )
    comparators.append(
        {
            "model": "hash",
            "calibration": calibration_meta(
                hash_calib,
                "browser_parity_hash_8d_fit_to_train_targets",
            ),
            "splits": hash_splits,
            "history_probe": hash_probe,
            "note": "browser-parity hash features; affine ridge readout fit on train",
        }
    )

    for projection_seed in (0, 1, 2):
        matrix = projection_matrix(projection_seed)

        def projection_feature(row, matrix=matrix):
            return torch.tanh(
                row["emb"] @ matrix * math.sqrt(matrix.shape[0])
            )

        proj_splits, proj_calib = evaluate_comparator(
            rows, projection_feature
        )
        proj_probe = probe_summary(
            lambda row, fn=projection_feature, c=proj_calib: apply_readout(
                fn(row), c
            ),
            probe_rows,
        )
        comparators.append(
            {
                "model": "projection",
                "projection_seed": projection_seed,
                "calibration": calibration_meta(
                    proj_calib,
                    "tanh_random_projection_384_to_8_sqrt384_fit_to_train_targets",
                ),
                "splits": proj_splits,
                "history_probe": proj_probe,
                "note": "random fixed projection of frozen embedding; readout fitted on train",
            }
        )

    result = {
        "scope": "synthetic smoke only",
        "fixture": str(args.fixture),
        "fixture_sha256": hashlib.sha256(
            Path(args.fixture).read_bytes()
        ).hexdigest(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "sentence_transformers": importlib.metadata.version(
                "sentence-transformers"
            ),
            "transformers": importlib.metadata.version("transformers"),
            "model": MODEL_NAME,
            "device": "cpu",
            "torch_num_threads": torch.get_num_threads(),
        },
        "protocol": {
            "seeds": [0, 1, 2],
            "epochs": args.epochs,
            "optimizer": "Adam lr=0.003",
            "loss": "mean over train conversations of per-conversation MSE",
            "model_selection": "lowest validation MAE checkpoint; test held out",
            "features": (
                "384 normalized tail embedding + log1p elapsed seconds "
                "(0 when elapsed ablation disabled) + 3 event-kind one-hot "
                "= 388"
            ),
            "tail_window": (
                "newest model tokens fitting max_seq_length minus special "
                "tokens; short prefixes unchanged; decoded tail re-checked"
            ),
            "comparators": (
                "zero/hash/random projection; hash and projection use a "
                "ridge affine readout fitted on train targets only so "
                "predictions are on the train target scale"
            ),
            "latency": (
                "streaming_latency_ms is one-event step() latency with "
                "per-conversation reset; sequence_forward_ms_per_event is a "
                "batched full-sequence reference, not streaming"
            ),
            "history_probe": (
                "two pairs of synthetic sequences sharing identical final "
                "input features (a >keep-token common filler separates the "
                "differing histories) to test whether history changes the "
                "final prediction"
            ),
        },
        "context_window": contexts_by_elapsed[True],
        "target_scale_by_split": target_scale_summary(rows),
        "probe_design": {
            "pairs": len(PROBE_PAIRS),
            "filler_sentence_repeated_until_tokens_gt_keep_plus_16": True,
            "probe_texts_not_used_for_training": True,
        },
        "runs": runs,
        "comparators": comparators,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
