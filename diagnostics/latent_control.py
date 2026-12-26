#!/usr/bin/env python3
"""Procedural latent control diagnostic (separate from semantic evaluation).

This script isolates controller capacity from language features and from the
hand-authored P2 teacher fixture:

* direct bounded continuous latent inputs ``x_t in [-1, 1]^4`` (no MiniLM);
* deterministic causal latent dynamics with a known answer:
  ``z_t = tanh(W z_{t-1} + U x_t + b)``, ``z_0 = 0``,
  ``y_t = tanh(V z_t)``;
* a current-only negative-control task where the same ``U, b, V`` are used
  but ``W = 0``, so recurrence is unnecessary and current input suffices;
* group-held-out train/val/test splits and fixed matched-current probes.

It is a diagnostic of optimization, sample size, and memory capacity only.
Nothing here is a semantic, affective, preference, or real-user claim, and
existing fixtures/results are not modified.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path

# Import numpy before torch on the owner's macOS setup: importing torch first
# aborts with OMP Error #15 (duplicate libomp). Do not mask it with
# KMP_DUPLICATE_LIB_OK.
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = "p2-latent-diagnostic-v2"
INPUT_DIM = 4
LATENT_DIM = 6
TARGET_DIM = 8
SEQ_LEN = 10
CONVS_PER_GROUP = 8
N_GROUPS = 36
VAL_GROUPS = (0, 1)
TEST_GROUPS = (2, 3)
TRAIN_GROUPS = tuple(range(4, 36))  # 32 groups * 8 = 256 conversations
SAMPLE_SIZES = (16, 64, 256)
SEEDS = (0, 1, 2)
TASKS = ("history_dependent", "current_only")
MODELS = ("zero", "train_mean", "linear", "mlp", "gru")
DYNAMICS_SEED = 20261226
DATA_SEED = 26012026
SUBSET_SEED = 20261226
PROBE_SEED = 999
PROBE_PAIRS = 12
HIDDEN_DIM = 64
EPOCHS = 150
LR = 0.003
RIDGE = 1e-3
W_RADIUS = 0.9
U_SCALE = 0.9
B_SCALE = 0.15
V_SCALE = 0.3


def target_stats(values):
    """Population statistics over all scalar target/error elements."""
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "mean_abs": float(np.abs(array).mean()),
        "variance": float(array.var()),
        "std": float(array.std()),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def compute_metrics(preds, targets):
    """Metrics on arrays shaped (N, T, D) or (N, D).

    ``normalized_mae`` divides MAE by the population target standard
    deviation of the same split.
    """
    pred = np.asarray(preds, dtype=np.float64)
    target = np.asarray(targets, dtype=np.float64)
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {target.shape}")
    if pred.ndim == 2:
        pred = pred[:, None, :]
        target = target[:, None, :]
    if pred.ndim != 3:
        raise ValueError(f"expected 2D or 3D arrays, got {pred.shape}")
    diff = pred - target
    stats = target_stats(target)
    mae = float(np.abs(diff).mean())
    rmse = float(math.sqrt(float(np.mean(diff ** 2))))
    pred_stats = target_stats(pred)
    if pred.shape[1] > 1:
        adjacent = float(
            np.abs(pred[:, 1:, :] - pred[:, :-1, :]).mean()
        )
        target_adjacent = float(
            np.abs(target[:, 1:, :] - target[:, :-1, :]).mean()
        )
    else:
        adjacent = 0.0
        target_adjacent = 0.0
    return {
        "mae": mae,
        "rmse": rmse,
        "normalized_mae": mae / stats["std"] if stats["std"] > 0 else 0.0,
        "target_variance": stats["variance"],
        "target_std": stats["std"],
        "target_mean": stats["mean"],
        "target_mean_abs": stats["mean_abs"],
        "target_min": stats["min"],
        "target_max": stats["max"],
        "prediction_mean_abs": pred_stats["mean_abs"],
        "prediction_std": pred_stats["std"],
        "prediction_min": pred_stats["min"],
        "prediction_max": pred_stats["max"],
        "prediction_target_scale_ratio": (
            pred_stats["mean_abs"] / stats["mean_abs"]
            if stats["mean_abs"]
            else 0.0
        ),
        "prediction_variation_ratio": (
            adjacent / target_adjacent if target_adjacent else 0.0
        ),
        "mean_adjacent_abs_change": adjacent,
        "target_mean_adjacent_abs_change": target_adjacent,
    }


def generate_dynamics(seed=DYNAMICS_SEED):
    """Known shared dynamics: orthogonal W (radius 0.9), bounded outputs."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(LATENT_DIM, LATENT_DIM)))
    # Canonicalize orthogonal factor signs for cross-LAPACK reproducibility.
    for col in range(LATENT_DIM):
        pivot = next(
            (row for row in range(LATENT_DIM) if abs(q[row, col]) > 1e-12),
            0,
        )
        if q[pivot, col] < 0:
            q[:, col] *= -1.0
    radius = float(np.max(np.abs(np.linalg.eigvals(q))))
    weights = q * (W_RADIUS / radius)
    return {
        "W": weights,
        "U": rng.normal(size=(LATENT_DIM, INPUT_DIM)) * U_SCALE,
        "b": rng.normal(size=LATENT_DIM) * B_SCALE,
        "V": rng.normal(size=(TARGET_DIM, LATENT_DIM)) * V_SCALE,
    }


def simulate(dynamics, inputs, recurrent):
    """Return targets y (T, 8) and latent states z (T, 6)."""
    x = np.asarray(inputs, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != INPUT_DIM:
        raise ValueError(f"inputs must be (T, {INPUT_DIM}), got {x.shape}")
    z = np.zeros(LATENT_DIM, dtype=np.float64)
    ys = []
    zs = []
    for row in x:
        if recurrent:
            z = np.tanh(dynamics["W"] @ z + dynamics["U"] @ row + dynamics["b"])
        else:
            z = np.tanh(dynamics["U"] @ row + dynamics["b"])
        ys.append(np.tanh(dynamics["V"] @ z))
        zs.append(z)
    return np.asarray(ys), np.asarray(zs)


def generate_conversations(dynamics, data_seed=DATA_SEED):
    conversations = []
    conv_index = 0
    for group in range(N_GROUPS):
        if group in VAL_GROUPS:
            split = "val"
        elif group in TEST_GROUPS:
            split = "test"
        else:
            split = "train"
        for member in range(CONVS_PER_GROUP):
            rng = np.random.default_rng(data_seed + conv_index)
            x = rng.uniform(-1.0, 1.0, size=(SEQ_LEN, INPUT_DIM))
            y_history, _ = simulate(dynamics, x, True)
            y_current, _ = simulate(dynamics, x, False)
            conversations.append(
                {
                    "conversation_id": f"g{group:02d}-c{member}",
                    "group_id": group,
                    "split": split,
                    "x": x,
                    "targets": {
                        "history_dependent": y_history,
                        "current_only": y_current,
                    },
                }
            )
            conv_index += 1
    return conversations


def select_train_groups(seed, sample_size):
    """Nested group subsets within the same seed; no val/test groups.

    Each seed draws its own permutation of the 32 train-pool groups, and
    smaller sample sizes are prefixes of the same seed's permutation.
    """
    if sample_size % CONVS_PER_GROUP:
        raise ValueError("sample_size must be a multiple of 8 conversations")
    count = sample_size // CONVS_PER_GROUP
    if count < 1 or count > len(TRAIN_GROUPS):
        raise ValueError(f"unsupported sample_size: {sample_size}")
    rng = np.random.default_rng(SUBSET_SEED + seed)
    order = rng.permutation(len(TRAIN_GROUPS))
    chosen = sorted(TRAIN_GROUPS[int(index)] for index in order[:count])
    return chosen


def generate_probe_inputs(seed=PROBE_SEED, pairs=PROBE_PAIRS):
    """Matched final input x* with different length-(T-1) histories."""
    rng = np.random.default_rng(seed)
    probes = []
    for index in range(pairs):
        history_a = rng.uniform(-1.0, 1.0, size=(SEQ_LEN - 1, INPUT_DIM))
        history_b = rng.uniform(-1.0, 1.0, size=(SEQ_LEN - 1, INPUT_DIM))
        current = rng.uniform(-1.0, 1.0, size=(INPUT_DIM,))
        x_a = np.vstack([history_a, current])
        x_b = np.vstack([history_b, current])
        if not np.array_equal(x_a[-1], x_b[-1]):
            raise RuntimeError("matched-current probe construction failed")
        probes.append({"index": index, "xa": x_a, "xb": x_b})
    return probes


def build_probe_targets(probes, dynamics, recurrent):
    rows = []
    pairs = []
    for probe in probes:
        y_a, _ = simulate(dynamics, probe["xa"], recurrent)
        y_b, _ = simulate(dynamics, probe["xb"], recurrent)
        target_a = y_a[-1]
        target_b = y_b[-1]
        rows.append({"x": probe["xa"], "y": target_a})
        rows.append({"x": probe["xb"], "y": target_b})
        diff = np.abs(target_a - target_b)
        pairs.append(
            {
                "index": probe["index"],
                "target_mean_abs_diff": float(diff.mean()),
                "target_max_abs_diff": float(diff.max()),
            }
        )
    target_gap = {
        "pairs": len(pairs),
        "mean_abs_across_pairs": float(
            np.mean([pair["target_mean_abs_diff"] for pair in pairs])
        ),
        "max_abs_across_pairs": float(
            np.max([pair["target_max_abs_diff"] for pair in pairs])
        ),
        "min_pair_max_abs": float(
            np.min([pair["target_max_abs_diff"] for pair in pairs])
        ),
        "per_pair": pairs,
    }
    return rows, target_gap


def make_tensors(conversations, task):
    x = np.stack([conv["x"] for conv in conversations], axis=0)
    y = np.stack([conv["targets"][task] for conv in conversations], axis=0)
    return (
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )


def to_numpy(tensor):
    return tensor.detach().cpu().double().numpy()


class MLPController(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden=HIDDEN_DIM, target_dim=TARGET_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, target_dim),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


class GRUController(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden=HIDDEN_DIM, target_dim=TARGET_DIM):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, target_dim), nn.Tanh())

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out)


class RidgeLinear:
    """Ridge affine readout on current input only, fitted on train targets."""

    def __init__(self, ridge=RIDGE):
        self.ridge = ridge
        self.weights = None

    def fit(self, x, y):
        x_flat = np.asarray(x, dtype=np.float64).reshape(-1, INPUT_DIM)
        y_flat = np.asarray(y, dtype=np.float64).reshape(-1, TARGET_DIM)
        design = np.concatenate(
            [x_flat, np.ones((x_flat.shape[0], 1))], axis=1
        )
        reg = np.eye(design.shape[1], dtype=np.float64) * self.ridge
        reg[-1, -1] = 0.0
        self.weights = np.linalg.solve(
            design.T @ design + reg, design.T @ y_flat
        )
        return self

    def predict(self, x):
        array = np.asarray(x, dtype=np.float64)
        design = np.concatenate(
            [array, np.ones(array.shape[:-1] + (1,))], axis=-1
        )
        return design @ self.weights


def train_neural(model, x_train, y_train, x_val, y_val, seed, epochs, curve_epochs):
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    curve_set = set(curve_epochs)
    curve = {"epochs": [], "train_mae": [], "val_mae": []}
    best_val = float("inf")
    best_epoch = None
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred = model(x_train)
        loss = (pred - y_train).square().mean()
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(x_val)
            val_mae = float((val_pred - y_val).abs().mean().item())
            if epoch in curve_set:
                train_pred = model(x_train)
                train_mae = float((train_pred - y_train).abs().mean().item())
                curve["epochs"].append(epoch)
                curve["train_mae"].append(train_mae)
                curve["val_mae"].append(val_mae)
        if val_mae < best_val:
            best_val = val_mae
            best_epoch = epoch
            best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }
    model.load_state_dict(best_state)
    model.eval()
    return best_epoch, best_val, curve


def curve_epoch_list(epochs):
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    return sorted(set([1, epochs]) | set(range(5, epochs + 1, 5)))


def summarize_metric_values(values):
    values = [float(value) for value in values]
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def build_identity_lower_bound(task, splits, probe_rows):
    """Identity lower bound: targets compared with themselves (preds == y).

    This is not an analytic oracle and does not independently verify the
    simulator or a learned predictor; it only records 0.0 error by identity.
    """
    identity_lower_bound = {}
    for split_name, arrays in splits.items():
        preds = arrays["y"]
        identity_lower_bound[split_name] = compute_metrics(preds, preds)
    probe_y = np.stack([row["y"] for row in probe_rows], axis=0)
    identity_lower_bound["probe"] = compute_metrics(probe_y, probe_y)
    identity_lower_bound["note"] = (
        "identity lower bound: simulator targets compared with themselves "
        "(preds == targets); MAE is 0.0 by construction, not an analytic "
        "oracle, not an independent verification of the generator, and not "
        "a learned model"
    )
    identity_lower_bound["task"] = task
    return identity_lower_bound


def probe_evaluation(rows, predictions):
    """Endpoint probe error against known targets, plus output difference."""
    targets = np.stack([row["y"] for row in rows], axis=0)
    metrics = compute_metrics(predictions, targets)
    if len(rows) % 2:
        raise RuntimeError("probe rows must be paired")
    pred_a = predictions[0::2]
    pred_b = predictions[1::2]
    diff = np.abs(pred_a - pred_b)
    metrics["prediction_diff_mean_abs"] = float(diff.mean())
    metrics["prediction_diff_max_abs"] = float(diff.max())
    metrics["prediction_diff_per_pair_max_abs"] = [
        float(value) for value in diff.reshape(diff.shape[0], -1).max(axis=1)
    ]
    return metrics


def run_diagnostic(
    epochs=EPOCHS,
    sample_sizes=SAMPLE_SIZES,
    seeds=SEEDS,
    tasks=TASKS,
    torch_threads=1,
):
    torch.set_num_threads(torch_threads)
    dynamics = generate_dynamics()
    conversations = generate_conversations(dynamics)
    by_split = {"train": [], "val": [], "test": []}
    for conv in conversations:
        by_split[conv["split"]].append(conv)
    probe_inputs = generate_probe_inputs()

    task_bundle = {}
    for task in tasks:
        recurrent = task == "history_dependent"
        probe_rows, target_gap = build_probe_targets(
            probe_inputs, dynamics, recurrent
        )
        if recurrent:
            if target_gap["max_abs_across_pairs"] <= 0.0:
                raise RuntimeError("history-dependent probes have zero target gap")
        else:
            if target_gap["max_abs_across_pairs"] > 1e-12:
                raise RuntimeError("current-only probes must have identical targets")
            if any(
                not np.array_equal(probe_row_a["y"], probe_row_b["y"])
                for probe_row_a, probe_row_b in zip(
                    probe_rows[0::2], probe_rows[1::2]
                )
            ):
                raise RuntimeError("current-only probe targets differ")
        task_bundle[task] = {
            "recurrent": recurrent,
            "probe_rows": probe_rows,
            "target_gap": target_gap,
            "splits": {},
        }
        for split in ("train", "val", "test"):
            rows = by_split[split]
            x = np.stack([conv["x"] for conv in rows], axis=0)
            y = np.stack(
                [conv["targets"][task] for conv in rows], axis=0
            )
            task_bundle[task]["splits"][split] = {"x": x, "y": y}

    runs = []
    for task in tasks:
        recurrent = task == "history_dependent"
        bundle = task_bundle[task]
        probe_rows = bundle["probe_rows"]
        # Probe rows are ordered a, b for each pair; x arrays are (T, 4).
        probe_x_tensor = torch.tensor(
            np.stack([row["x"] for row in probe_rows], axis=0),
            dtype=torch.float32,
        )
        for sample_size in sample_sizes:
            if sample_size % CONVS_PER_GROUP:
                raise ValueError("sample_size must be a multiple of 8")
            for seed in seeds:
                groups = select_train_groups(seed, sample_size)
                train_convs = [
                    conv
                    for conv in by_split["train"]
                    if conv["group_id"] in set(groups)
                ]
                if len(train_convs) != sample_size:
                    raise RuntimeError(
                        f"expected {sample_size} train conversations, got {len(train_convs)}"
                    )
                x_train_np = np.stack([conv["x"] for conv in train_convs], axis=0)
                y_train_np = np.stack(
                    [conv["targets"][task] for conv in train_convs], axis=0
                )
                x_train = torch.tensor(x_train_np, dtype=torch.float32)
                y_train = torch.tensor(y_train_np, dtype=torch.float32)
                val_np = bundle["splits"]["val"]
                test_np = bundle["splits"]["test"]
                x_val = torch.tensor(val_np["x"], dtype=torch.float32)
                y_val = torch.tensor(val_np["y"], dtype=torch.float32)
                x_test = torch.tensor(test_np["x"], dtype=torch.float32)
                y_test = torch.tensor(test_np["y"], dtype=torch.float32)
                split_arrays = {
                    "train": {"x": x_train_np, "y": y_train_np},
                    "val": {"x": val_np["x"], "y": val_np["y"]},
                    "test": {"x": test_np["x"], "y": test_np["y"]},
                }
                curves = []
                for model_name in MODELS:
                    if model_name == "zero":
                        def predict_fn(x_np, y_np):
                            return np.zeros_like(y_np)
                        learning_curve = None
                        best_epoch = None
                        best_val_mae = None
                    elif model_name == "train_mean":
                        mean_vector = y_train_np.reshape(-1, TARGET_DIM).mean(
                            axis=0
                        )

                        def predict_fn(x_np, y_np, mean_vector=mean_vector):
                            return np.broadcast_to(
                                mean_vector, y_np.shape
                            ).copy()
                        learning_curve = None
                        best_epoch = None
                        best_val_mae = None
                    elif model_name == "linear":
                        ridge_model = RidgeLinear(RIDGE).fit(
                            x_train_np, y_train_np
                        )

                        def predict_fn(x_np, y_np, ridge_model=ridge_model):
                            return ridge_model.predict(x_np)
                        learning_curve = None
                        best_epoch = None
                        best_val_mae = None
                    elif model_name in ("mlp", "gru"):
                        torch.manual_seed(seed)
                        model = (
                            MLPController()
                            if model_name == "mlp"
                            else GRUController()
                        )
                        best_epoch, best_val_mae, learning_curve = (
                            train_neural(
                                model,
                                x_train,
                                y_train,
                                x_val,
                                y_val,
                                seed,
                                epochs,
                                curve_epoch_list(epochs),
                            )
                        )
                        curves.append(learning_curve)

                        def predict_fn(x_np, y_np, model=model):
                            with torch.no_grad():
                                pred = model(
                                    torch.tensor(x_np, dtype=torch.float32)
                                )
                            return to_numpy(pred)
                    else:
                        raise ValueError(f"unknown model {model_name}")

                    splits_metrics = {}
                    if model_name in ("mlp", "gru"):
                        with torch.no_grad():
                            preds_by_split = {
                                "train": to_numpy(model(x_train)),
                                "val": to_numpy(model(x_val)),
                                "test": to_numpy(model(x_test)),
                            }
                    else:
                        preds_by_split = {
                            "train": predict_fn(
                                split_arrays["train"]["x"],
                                split_arrays["train"]["y"],
                            ),
                            "val": predict_fn(
                                split_arrays["val"]["x"],
                                split_arrays["val"]["y"],
                            ),
                            "test": predict_fn(
                                split_arrays["test"]["x"],
                                split_arrays["test"]["y"],
                            ),
                        }
                    for split_name in ("train", "val", "test"):
                        splits_metrics[split_name] = compute_metrics(
                            preds_by_split[split_name],
                            split_arrays[split_name]["y"],
                        )
                    # Probe endpoint predictions: models see only final input
                    # plus (for MLP/GRU) the causal history prefix.
                    if model_name in ("mlp", "gru"):
                        with torch.no_grad():
                            probe_pred_full = to_numpy(
                                model(probe_x_tensor)
                            )
                        probe_pred = probe_pred_full[:, -1, :]
                    elif model_name == "linear":
                        probe_pred = predict_fn(
                            np.stack([row["x"] for row in probe_rows], axis=0),
                            np.stack([row["y"] for row in probe_rows], axis=0),
                        )[:, -1, :]
                    else:
                        probe_y = np.stack(
                            [row["y"] for row in probe_rows], axis=0
                        )
                        probe_pred = predict_fn(
                            np.stack([row["x"] for row in probe_rows], axis=0),
                            probe_y,
                        )
                    probe_metrics = probe_evaluation(probe_rows, probe_pred)
                    run = {
                        "task": task,
                        "sample_size": sample_size,
                        "seed": seed,
                        "model": model_name,
                        "selected_train_groups": groups,
                        "n_train_conversations": sample_size,
                        "n_val_conversations": len(val_np["y"]),
                        "n_test_conversations": len(test_np["y"]),
                        "best_epoch": best_epoch,
                        "best_val_mae": best_val_mae,
                        "splits": splits_metrics,
                        "learning_curve": learning_curve,
                        "probe": probe_metrics,
                    }
                    runs.append(run)
                    print(
                        f"[latent] task={task} n={sample_size} seed={seed} "
                        f"model={model_name} "
                        f"val_mae={splits_metrics['val']['mae']:.4f} "
                        f"test_mae={splits_metrics['test']['mae']:.4f} "
                        f"test_nmae={splits_metrics['test']['normalized_mae']:.4f}",
                        flush=True,
                    )

    # Aggregates over seeds for each (task, model, sample_size).
    aggregates = []
    for task in tasks:
        for model_name in MODELS:
            for sample_size in sample_sizes:
                subset = [
                    run
                    for run in runs
                    if run["task"] == task
                    and run["model"] == model_name
                    and run["sample_size"] == sample_size
                ]
                if not subset:
                    continue
                agg = {
                    "task": task,
                    "model": model_name,
                    "sample_size": sample_size,
                    "n_runs": len(subset),
                    "seeds": [run["seed"] for run in subset],
                    "splits": {},
                    "probe": {},
                }
                if any(run["best_epoch"] is not None for run in subset):
                    agg["best_epoch"] = summarize_metric_values(
                        [
                            run["best_epoch"]
                            for run in subset
                            if run["best_epoch"] is not None
                        ]
                    )
                    agg["best_val_mae"] = summarize_metric_values(
                        [
                            run["best_val_mae"]
                            for run in subset
                            if run["best_val_mae"] is not None
                        ]
                    )
                for split_name in ("train", "val", "test"):
                    metric_names = subset[0]["splits"][split_name].keys()
                    agg["splits"][split_name] = {
                        metric: summarize_metric_values(
                            [run["splits"][split_name][metric] for run in subset]
                        )
                        for metric in metric_names
                    }
                probe_metric_names = [
                    key
                    for key, value in subset[0]["probe"].items()
                    if isinstance(value, (int, float))
                ]
                agg["probe"] = {
                    metric: summarize_metric_values(
                        [run["probe"][metric] for run in subset]
                    )
                    for metric in probe_metric_names
                }
                aggregates.append(agg)

    learning_curves = []
    for task in tasks:
        for model_name in ("mlp", "gru"):
            for sample_size in sample_sizes:
                subset = [
                    run
                    for run in runs
                    if run["task"] == task
                    and run["model"] == model_name
                    and run["sample_size"] == sample_size
                ]
                if not subset:
                    continue
                epochs_axis = subset[0]["learning_curve"]["epochs"]
                for run in subset[1:]:
                    if run["learning_curve"]["epochs"] != epochs_axis:
                        raise RuntimeError("learning curve epochs differ across seeds")
                train_values = np.array(
                    [run["learning_curve"]["train_mae"] for run in subset]
                )
                val_values = np.array(
                    [run["learning_curve"]["val_mae"] for run in subset]
                )
                learning_curves.append(
                    {
                        "task": task,
                        "model": model_name,
                        "sample_size": sample_size,
                        "seeds": [run["seed"] for run in subset],
                        "epochs": epochs_axis,
                        "train_mae_mean": train_values.mean(axis=0).tolist(),
                        "train_mae_std": train_values.std(axis=0).tolist(),
                        "val_mae_mean": val_values.mean(axis=0).tolist(),
                        "val_mae_std": val_values.std(axis=0).tolist(),
                    }
                )

    target_statistics = {}
    probes = {}
    identity_lower_bounds = {}
    for task in tasks:
        bundle = task_bundle[task]
        target_statistics[task] = {
            "train_pool": target_stats(bundle["splits"]["train"]["y"]),
            "val": target_stats(bundle["splits"]["val"]["y"]),
            "test": target_stats(bundle["splits"]["test"]["y"]),
        }
        probe_rows = bundle["probe_rows"]
        probe_targets = np.stack([row["y"] for row in probe_rows], axis=0)
        probe_identity_lower_bound = compute_metrics(
            probe_targets, probe_targets
        )
        probe_identity_lower_bound["note"] = (
            "identity lower bound on probe endpoints: targets compared "
            "with themselves (preds == targets); 0.0 by construction, not "
            "an analytic oracle or independent verification"
        )
        probes[task] = {
            "pairs": len(probe_rows) // 2,
            "target_gap": bundle["target_gap"],
            "target_stats": target_stats(probe_targets),
            "identity_lower_bound": probe_identity_lower_bound,
            "model_aggregates": [
                {
                    "model": agg["model"],
                    "sample_size": agg["sample_size"],
                    "probe": agg["probe"],
                }
                for agg in aggregates
                if agg["task"] == task
            ],
        }
        identity_lower_bounds[task] = build_identity_lower_bound(
            task, bundle["splits"], probe_rows
        )

    result = {
        "schema": SCHEMA,
        "scope": (
            "procedural latent diagnostic; isolates controller optimization, "
            "sample size, and memory capacity; explicitly separate from "
            "semantic evaluation and existing P2 fixture/results"
        ),
        "provenance": {
            "kind": "procedural_synthetic_latent_diagnostic",
            "real_agent_traces": False,
            "human_ratings": False,
            "semantic_claims": False,
            "uses_p1_evaluation_probes": False,
            "modifies_existing_fixture_or_results": False,
            "uses_direct_latent_inputs": True,
            "uses_minilm": False,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": "cpu",
            "torch_num_threads": torch.get_num_threads(),
        },
        "protocol": {
            "dynamics_seed": DYNAMICS_SEED,
            "data_seed": DATA_SEED,
            "subset_seed": SUBSET_SEED,
            "probe_seed": PROBE_SEED,
            "dimensions": {
                "input_dim": INPUT_DIM,
                "latent_dim": LATENT_DIM,
                "target_dim": TARGET_DIM,
                "seq_len": SEQ_LEN,
            },
            "conversations_per_group": CONVS_PER_GROUP,
            "n_groups": N_GROUPS,
            "group_split": {
                "val_groups": list(VAL_GROUPS),
                "test_groups": list(TEST_GROUPS),
                "train_pool_groups": list(TRAIN_GROUPS),
            },
            "sample_sizes": list(sample_sizes),
            "seeds": list(seeds),
            "subset_selection": (
                "per-seed permutation of the 32 train-pool groups; first "
                "2/8/32 groups give 16/64/256 conversations, nested per seed; "
                "val/test groups never enter training"
            ),
            "input_distribution": (
                "independent direct latent inputs x_t ~ Uniform[-1, 1]^4; "
                "no MiniLM or language features"
            ),
            "history_dependent_dynamics": (
                "z_t = tanh(W z_{t-1} + U x_t + b), z_0 = 0, "
                "y_t = tanh(V z_t); W orthogonal scaled to spectral radius "
                f"{W_RADIUS}; U scale {U_SCALE}, b scale {B_SCALE}, "
                f"V scale {V_SCALE}"
            ),
            "current_only_control": (
                "same U, b, V with W = 0: y_t = tanh(V tanh(U x_t + b)); "
                "recurrence is unnecessary, so a current-only model should "
                "suffice and history adds no target information"
            ),
            "identity_lower_bound": (
                "targets compared with themselves (preds == targets); MAE is "
                "0.0 by construction (not an analytic oracle, not an "
                "independent verification of the generator, not a learned model)"
            ),
            "models": {
                "zero": "constant zero prediction",
                "train_mean": "constant per-dimension mean of selected train targets",
                "linear": (
                    "ridge affine readout on current input only; fitted on "
                    f"selected train events; ridge={RIDGE}"
                ),
                "mlp": "4 -> 64 -> 8 with tanh activations, current input only",
                "gru": (
                    "GRU input_dim=4 hidden_dim=64 batch_first, linear 64 -> 8 "
                    "+ tanh; hidden state resets per conversation"
                ),
            },
            "training": {
                "optimizer": f"Adam lr={LR}",
                "epochs": epochs,
                "loss": "full-batch MSE over all selected train events",
                "model_selection": (
                    "lowest validation MAE checkpoint; test evaluated once "
                    "after selection"
                ),
                "curve_epochs": curve_epoch_list(epochs),
                "curve_metrics": "train/val MAE evaluated after each listed epoch",
            },
            "metrics": (
                "all elementwise MAE; normalized_mae = MAE / population "
                "target standard deviation of the same split"
            ),
            "probe_design": (
                f"{len(probe_inputs)} fixed pairs of length {SEQ_LEN - 1} "
                "random histories with identical final input x*; targets "
                "computed by the simulator; probe target gap reports known "
                "target difference, and each model reports probe target "
                "error (MAE/nMAE vs known target) plus prediction difference"
            ),
        },
        "target_stats": target_statistics,
        "identity_lower_bound": identity_lower_bounds,
        "probes": probes,
        "runs": runs,
        "aggregates": aggregates,
        "learning_curves": learning_curves,
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", default="results/p2_latent_diagnostic.json"
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    result = run_diagnostic(epochs=args.epochs, torch_threads=args.threads)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"[latent] wrote {out}")


if __name__ == "__main__":
    main()
