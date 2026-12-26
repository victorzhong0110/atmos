#!/usr/bin/env python3
"""Export a small deterministic prediction trace from the P2 smoke model.

Retrains the deterministic MLP (seed 0, elapsed feature disabled) with the
existing ``controllers/train.py`` protocol on the synthetic teacher fixture,
verifies its recorded metrics against ``results/p2_smoke.json``, and exports
one held-out test conversation's event predictions plus 20 Hz smoothed
renderer states.

The model is a failed synthetic smoke model (zero baseline is better on the
held-out test split). This trace is for visual integration only: it is not
production-ready, not semantic or emotion output, and not real data.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import controllers.train first: it imports sentence_transformers before
# torch, avoiding the owner's macOS OMP Error #15. Do not mask it with
# KMP_DUPLICATE_LIB_OK.
from controllers import train  # noqa: E402
import torch  # noqa: E402

SCHEMA = "atmos-prediction-trace-v1"
CONTROL_NAMES = ("a", "b", "k", "e", "f", "m", "n", "z")
FRAME_MS = 50
TAIL_MS = 1000
ALPHA = 0.18
SOURCE_BRANCH = "research/p2-controller"
SOURCE_COMMIT = "664486efbb492a2422f98838f4fa0e48a83fed3e"
TOLERANCE = 1e-6


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_frames(event_times, event_targets, frame_ms=FRAME_MS, tail_ms=TAIL_MS, alpha=ALPHA):
    """Mirror the P1 replay frame protocol and renderer smoothing.

    Frames occur at n * frame_ms for n = 1..floor((last_event_t + tail_ms) /
    frame_ms). An event applies before the first frame strictly later than
    its timestamp; multiple events inside one frame interval all update the
    target, but only the newest is rendered (earlier ones serve zero frames).
    """
    if frame_ms <= 0:
        raise ValueError("frame_ms must be positive")
    if not event_times:
        raise ValueError("event_times must be non-empty")
    if len(event_times) != len(event_targets):
        raise ValueError("event_times and event_targets length mismatch")
    previous = None
    clean_times = []
    clean_targets = []
    for time_value, target in zip(event_times, event_targets):
        if not isinstance(time_value, (int, float)) or isinstance(time_value, bool):
            raise ValueError(f"event t_ms must be numeric: {time_value!r}")
        if time_value < 0:
            raise ValueError(f"event t_ms must be non-negative: {time_value!r}")
        if previous is not None and time_value < previous:
            raise ValueError("event timestamps must be non-decreasing")
        previous = time_value
        if len(target) != len(CONTROL_NAMES):
            raise ValueError("event target must have 8 controls")
        values = [float(value) for value in target]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("event target must be finite")
        clean_times.append(float(time_value))
        clean_targets.append(values)

    end_time = clean_times[-1] + tail_ms
    total_frames = max(0, int(end_time // frame_ms))
    state = [0.0] * len(CONTROL_NAMES)
    current_target = [0.0] * len(CONTROL_NAMES)
    current_event_index = None
    event_index = 0
    event_frame_counts = [0] * len(clean_times)
    frames = []
    for frame_number in range(1, total_frames + 1):
        frame_time = frame_number * frame_ms
        while (
            event_index < len(clean_times)
            and clean_times[event_index] < frame_time
        ):
            current_target = list(clean_targets[event_index])
            current_event_index = event_index
            event_index += 1
        state = [
            previous_state + alpha * (target - previous_state)
            for previous_state, target in zip(state, current_target)
        ]
        if current_event_index is not None:
            event_frame_counts[current_event_index] += 1
        frames.append(
            {
                "t_ms": frame_time,
                "target_event_index": current_event_index,
                "target": list(current_target),
                "state": list(state),
            }
        )
    return {
        "frame_ms": frame_ms,
        "tail_ms": tail_ms,
        "smoothing_alpha": alpha,
        "total_frames": total_frames,
        "frames": frames,
        "event_frame_counts": event_frame_counts,
        "zero_frame_event_indices": [
            index
            for index, count in enumerate(event_frame_counts)
            if count == 0
        ],
    }


NUMERIC_TRACE_FIELDS = ("model", "events", "frames", "summary")

# Cross-environment tolerance: absolute error strictly below 1e-6, relative
# tolerance 0. Only the explicit retrain-derived floating paths below may use
# it, and only when both documents carry a complete, valid environment that
# differs (for example a different torch/Python/host). Same environment keeps
# exact equality; every other numeric value, structure element, index,
# timestamp, epoch, count, boolean and metadata field stays strict.
TRACE_TOLERANCE = Decimal("0.000001")
TOLERANCE_FLOAT_PATHS = (
    ("model", "best_val_mae"),
    ("model", "val_mae"),
    ("model", "test_mae"),
    ("model", "retraining_verification", "max_abs_metric_diff"),
    ("events", "*", "prediction", "*"),
    ("frames", "*", "target", "*"),
    ("frames", "*", "state", "*"),
    ("summary", "final_state", "*"),
    ("summary", "max_abs_state"),
)
ENVIRONMENT_KEYS = ("python", "platform", "torch", "torch_num_threads", "device")
ENVIRONMENT_STRING_KEYS = ("python", "platform", "torch", "device")


def _json_equal(left, right):
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _format_path(path):
    out = ""
    for part in path:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += ("." if out else "") + str(part)
    return out or "<root>"


def _is_tolerance_path(path):
    for pattern in TOLERANCE_FLOAT_PATHS:
        if len(pattern) != len(path):
            continue
        if all(
            expected == "*" or expected == actual
            for expected, actual in zip(pattern, path)
        ):
            return True
    return False


def _non_finite_paths(value, path=()):
    if isinstance(value, bool):
        return []
    if isinstance(value, float):
        return [] if math.isfinite(value) else [_format_path(path)]
    if isinstance(value, dict):
        paths = []
        for key, item in value.items():
            paths.extend(_non_finite_paths(item, path + (key,)))
        return paths
    if isinstance(value, list):
        paths = []
        for index, item in enumerate(value):
            paths.extend(_non_finite_paths(item, path + (index,)))
        return paths
    return []


def _valid_environment(environment):
    """Require all five environment fields with strict types.

    The four text fields must be non-empty, non-whitespace strings; the
    thread count must be a positive int (bool is rejected because
    type(True) is not int). Anything else makes the environment invalid,
    which rejects the comparison and never activates the tolerance.
    """
    if not isinstance(environment, dict) or set(environment) != set(
        ENVIRONMENT_KEYS
    ):
        return False
    for key in ENVIRONMENT_STRING_KEYS:
        value = environment[key]
        if not isinstance(value, str) or not value.strip():
            return False
    threads = environment["torch_num_threads"]
    return type(threads) is int and threads > 0


class _NumericTraceComparison:
    """Walk the four numeric trace fields.

    At an explicitly listed tolerance path the absolute difference is
    computed in decimal (Decimal(str(value))) so a decimal difference of
    exactly 1e-6 is not rounded below the threshold by binary subtraction.
    Everywhere else values, structure and types must match exactly.
    """

    def __init__(self, tolerance_active):
        self.tolerance_active = tolerance_active
        self.mismatch_paths = []
        self.nonzero_deviation_count = 0
        self.max_deviation = Decimal(0)
        self.max_deviation_path = None

    def _record_deviation(self, path, difference):
        if difference == 0:
            return
        self.nonzero_deviation_count += 1
        if difference > self.max_deviation:
            self.max_deviation = difference
            self.max_deviation_path = _format_path(path)

    def compare(self, left, right, path):
        if _is_tolerance_path(path):
            self._compare_tolerance_leaf(left, right, path)
            return
        if isinstance(left, dict) and isinstance(right, dict):
            if set(left) != set(right):
                self.mismatch_paths.append(_format_path(path))
            for key in sorted(set(left) & set(right), key=str):
                self.compare(left[key], right[key], path + (key,))
            return
        if isinstance(left, list) and isinstance(right, list):
            if len(left) != len(right):
                self.mismatch_paths.append(_format_path(path))
            for index in range(min(len(left), len(right))):
                self.compare(left[index], right[index], path + (index,))
            return
        if _is_number(left) and _is_number(right):
            if type(left) is not type(right):
                self.mismatch_paths.append(_format_path(path))
                return
            if not (math.isfinite(left) and math.isfinite(right)):
                self.mismatch_paths.append(_format_path(path))
                return
            difference = abs(Decimal(str(left)) - Decimal(str(right)))
            self._record_deviation(path, difference)
            # Strict JSON equality keeps the original semantics, including
            # signed zero (0.0 vs -0.0) and int/float distinctions.
            if not _json_equal(left, right):
                self.mismatch_paths.append(_format_path(path))
            return
        if not _json_equal(left, right):
            self.mismatch_paths.append(_format_path(path))

    def _compare_tolerance_leaf(self, left, right, path):
        label = _format_path(path)
        if (
            not _is_number(left)
            or not _is_number(right)
            or type(left) is not type(right)
        ):
            self.mismatch_paths.append(label)
            return
        if not (math.isfinite(left) and math.isfinite(right)):
            self.mismatch_paths.append(label)
            return
        difference = abs(Decimal(str(left)) - Decimal(str(right)))
        self._record_deviation(path, difference)
        if self.tolerance_active:
            if difference >= TRACE_TOLERANCE:
                self.mismatch_paths.append(label)
        elif not _json_equal(left, right):
            # Same environment (or invalid environment): exact JSON
            # semantics, so 0.0 vs -0.0 is still a mismatch.
            self.mismatch_paths.append(label)


def compare_trace_documents(regenerated, committed):
    """Compare a regenerated trace with a committed trace.

    Environment metadata (environment: platform, Python, torch, thread
    count, device) is compared separately. Both documents must contain a
    complete environment; a missing or malformed environment is rejected.

    In the same environment (environment_match) the complete document must
    match exactly and exact_match keeps that meaning. In a different
    environment, only the explicit retrain-derived floating paths in
    TOLERANCE_FLOAT_PATHS may differ by an absolute error strictly below
    TRACE_TOLERANCE (1e-6, relative tolerance 0, compared as
    Decimal(str(value))). Everything else -- fixture targets, recorded
    reference values, epochs, indices, timestamps, counts, booleans,
    structure and non-environment metadata -- stays exact. Non-finite
    numbers are rejected. The result reports the maximum absolute deviation
    and its path, plus all numeric mismatch paths.
    """
    if not isinstance(regenerated, dict) or not isinstance(committed, dict):
        raise TypeError("trace documents must be dicts")
    regenerated_environment = regenerated.get("environment")
    committed_environment = committed.get("environment")
    environment_valid = _valid_environment(
        regenerated_environment
    ) and _valid_environment(committed_environment)
    environment_match = bool(
        environment_valid
        and _json_equal(regenerated_environment, committed_environment)
    )
    tolerance_active = environment_valid and not environment_match

    regenerated_metadata = {
        key: value
        for key, value in regenerated.items()
        if key != "environment" and key not in NUMERIC_TRACE_FIELDS
    }
    committed_metadata = {
        key: value
        for key, value in committed.items()
        if key != "environment" and key not in NUMERIC_TRACE_FIELDS
    }
    metadata_match = bool(
        _json_equal(regenerated_metadata, committed_metadata)
        and not _non_finite_paths(regenerated_metadata)
        and not _non_finite_paths(committed_metadata)
    )

    numeric_comparison = _NumericTraceComparison(tolerance_active)
    for key in NUMERIC_TRACE_FIELDS:
        in_regenerated = key in regenerated
        in_committed = key in committed
        if in_regenerated != in_committed:
            numeric_comparison.mismatch_paths.append(key)
        elif in_regenerated:
            numeric_comparison.compare(
                regenerated[key], committed[key], (key,)
            )
    numeric_trace_match = not numeric_comparison.mismatch_paths
    matched = bool(
        metadata_match and numeric_trace_match and environment_valid
    )
    return {
        "metadata_match": metadata_match,
        "numeric_trace_match": numeric_trace_match,
        "environment_match": environment_match,
        "environment_valid": environment_valid,
        "matched": matched,
        "exact_match": bool(matched and environment_match),
        "tolerance": float(TRACE_TOLERANCE),
        "max_abs_deviation": float(numeric_comparison.max_deviation),
        "max_deviation_path": numeric_comparison.max_deviation_path,
        "mismatch_paths": numeric_comparison.mismatch_paths,
        "nonzero_deviation_count": numeric_comparison.nonzero_deviation_count,
        "regenerated_environment": regenerated_environment,
        "committed_environment": committed_environment,
    }


def retrain_mlp(doc, encoder, epochs=150, seed=0, elapsed=False):
    """Retrain one MLP with the exact controllers/train.py protocol."""
    torch.set_num_threads(1)
    rows, context = train.prepare(doc, encoder, elapsed)
    train_rows = train.split_rows(rows, "train")
    val_rows = train.split_rows(rows, "val")
    test_rows = train.split_rows(rows, "test")

    torch.manual_seed(seed)
    model = train.Controller(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    best_val = float("inf")
    best_state = None
    best_epoch = None
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = torch.stack(
            [
                (model(row["x"]) - row["y"]).square().mean()
                for row in train_rows
            ]
        ).mean()
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_preds = [model(row["x"]) for row in val_rows]
            val_mae = train.compute_metrics(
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
        for split_name, subset in (
            ("train", train_rows),
            ("val", val_rows),
            ("test", test_rows),
        ):
            preds = [model(row["x"]) for row in subset]
            splits[split_name] = train.compute_metrics(
                preds, [row["y"] for row in subset]
            )
    return {
        "model": model,
        "rows": rows,
        "context": context,
        "splits": splits,
        "best_epoch": best_epoch,
        "best_val_mae": best_val,
    }


def display_path(path):
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def verify_against_smoke(smoke_path, result, seed=0, elapsed=False):
    """Compare retrained metrics with the recorded smoke run (strict)."""
    smoke_path = Path(smoke_path)
    smoke = json.loads(smoke_path.read_text())
    matches = [
        run
        for run in smoke["runs"]
        if run["model"] == "mlp"
        and run["seed"] == seed
        and run["elapsed"] is elapsed
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"expected one recorded mlp seed={seed} elapsed={elapsed} run"
        )
    recorded = matches[0]
    differences = {}
    for split_name in ("val", "test"):
        for metric, recorded_value in recorded["splits"][split_name].items():
            if not isinstance(recorded_value, (int, float)):
                continue
            if metric not in result["splits"][split_name]:
                # e.g. sequence_forward_ms_per_event: a CPU timing reference,
                # not a deterministic quality metric.
                continue
            actual = result["splits"][split_name][metric]
            diff = abs(float(actual) - float(recorded_value))
            differences[f"{split_name}.{metric}"] = diff
    best_epoch_match = recorded["best_epoch"] == result["best_epoch"]
    max_diff = max(differences.values()) if differences else 0.0
    if not best_epoch_match or max_diff > TOLERANCE:
        raise RuntimeError(
            "retrained model does not match recorded results/p2_smoke.json: "
            f"best_epoch {recorded['best_epoch']} vs {result['best_epoch']}, "
            f"max metric diff {max_diff}"
        )
    zero = [
        comp for comp in smoke["comparators"] if comp["model"] == "zero"
    ]
    if len(zero) != 1:
        raise RuntimeError("recorded results have no unique zero baseline")
    return {
        "reference": display_path(smoke_path),
        "reference_sha256": sha256_file(smoke_path),
        "recorded_run": {
            "model": "mlp",
            "seed": seed,
            "elapsed": elapsed,
            "best_epoch": recorded["best_epoch"],
        },
        "best_epoch_match": best_epoch_match,
        "max_abs_metric_diff": max_diff,
        "tolerance": TOLERANCE,
        "matched": True,
        "recorded_zero_test_mae": zero[0]["splits"]["test"]["mae"],
    }


def export_trace(
    conversation_id="p2-c10",
    fixture_path="fixtures/p2_teacher_synthetic.json",
    smoke_path="results/p2_smoke.json",
    epochs=150,
    seed=0,
    elapsed=False,
):
    fixture_path = Path(fixture_path)
    if not fixture_path.is_absolute():
        fixture_path = ROOT / fixture_path
    smoke_path = Path(smoke_path)
    if not smoke_path.is_absolute():
        smoke_path = ROOT / smoke_path
    doc = json.loads(fixture_path.read_text())
    conversation = next(
        (
            item
            for item in doc["conversations"]
            if item.get("conversation_id") == conversation_id
        ),
        None,
    )
    if conversation is None:
        raise ValueError(f"conversation not found: {conversation_id}")
    if conversation.get("split") != "test":
        raise ValueError(
            f"trace conversation {conversation_id} must be held-out test, "
            f"got split={conversation.get('split')!r}"
        )
    events = conversation["events"]
    if any(not isinstance(event.get("text"), str) or not event["text"] for event in events):
        raise ValueError("trace conversation events must all have text")

    encoder = train.SentenceTransformer(train.MODEL_NAME, device="cpu")
    result = retrain_mlp(
        doc, encoder, epochs=epochs, seed=seed, elapsed=elapsed
    )
    verification = verify_against_smoke(smoke_path, result, seed, elapsed)

    conversation_row = next(
        row
        for row in result["rows"]
        if row["conversation_id"] == conversation_id
    )
    model = result["model"]
    with torch.no_grad():
        prediction_tensor = model(conversation_row["x"])
    predictions = prediction_tensor[0].detach().cpu().tolist()
    # Keep the fixture's supervision labels exactly as authored (the training
    # tensor uses float32, which would introduce visible 0.009999999... noise).
    fixture_targets = [event["target"] for event in events]
    if len(predictions) != len(events):
        raise RuntimeError("prediction/event length mismatch")

    trace_events = []
    for index, (event, prediction, target) in enumerate(
        zip(events, predictions, fixture_targets)
    ):
        trace_events.append(
            {
                "index": index,
                "t_ms": event["t_ms"],
                "kind": event["kind"],
                "text": event["text"],
                "prediction": prediction,
                "fixture_target": target,
            }
        )

    frames_bundle = build_frames(
        [event["t_ms"] for event in events],
        predictions,
    )
    learned_test_mae = result["splits"]["test"]["mae"]
    zero_test_mae = verification["recorded_zero_test_mae"]
    beats_zero = bool(learned_test_mae < zero_test_mae)

    return {
        "schema": SCHEMA,
        "scope": (
            "small deterministic prediction trace from a failed synthetic "
            "smoke model for renderer playback/interface design; not "
            "production-ready, not semantic/emotion output, not real data"
        ),
        "provenance": {
            "kind": "synthetic_smoke_prediction_trace",
            "real_agent_traces": False,
            "human_ratings": False,
            "semantic_or_emotion_claims": False,
            "modifies_index_html": False,
            "modifies_fixture_or_results": False,
        },
        "source": {
            "branch": SOURCE_BRANCH,
            "commit": SOURCE_COMMIT,
            "controller_script": "controllers/train.py",
            "export_script": "controllers/export_trace.py",
            "fixture": str(fixture_path.relative_to(ROOT)),
            "fixture_sha256": sha256_file(fixture_path),
            "smoke_results": str(smoke_path.relative_to(ROOT)),
            "smoke_results_sha256": verification["reference_sha256"],
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "device": "cpu",
        },
        "model": {
            "name": "mlp",
            "recurrent": False,
            "seed": seed,
            "elapsed": elapsed,
            "best_epoch": result["best_epoch"],
            "best_val_mae": result["best_val_mae"],
            "val_mae": result["splits"]["val"]["mae"],
            "test_mae": learned_test_mae,
            "recorded_zero_test_mae": zero_test_mae,
            "beats_zero_baseline_on_test": beats_zero,
            "status": (
                "failed synthetic smoke model; not production-ready; "
                "opaque 8-d controls, not emotion or semantic output"
                if not beats_zero
                else "synthetic smoke model; not production-ready; "
                "opaque 8-d controls, not emotion or semantic output"
            ),
            "retraining_verification": verification,
        },
        "conversation": {
            "conversation_id": conversation_id,
            "group_id": conversation.get("group_id"),
            "repository_id": conversation.get("repository_id"),
            "split": conversation["split"],
            "event_count": len(events),
            "duration_ms": events[-1]["t_ms"],
        },
        "controls": {
            "dimension": len(CONTROL_NAMES),
            "names": list(CONTROL_NAMES),
            "meaning": (
                "opaque control coordinates; no emotion labels; renderer "
                "mapping documented in research/renderer-control-semantics.md"
            ),
        },
        "frame_protocol": {
            "frame_ms": FRAME_MS,
            "tail_ms": TAIL_MS,
            "smoothing_alpha": ALPHA,
            "frame_grid": "absolute n * 50 ms, n = 1..floor((last_event_t + 1000) / 50)",
            "event_application": (
                "event applies before the first frame strictly later than "
                "its timestamp; multiple events inside one frame interval "
                "all update the target but only the newest is rendered and "
                "earlier ones serve zero frames"
            ),
            "target_source": (
                "model prediction per event (raw 8-d controller output); "
                "fixture_target is the synthetic supervision label and is "
                "not rendered"
            ),
            "state_update": "state[j] += (target[j] - state[j]) * 0.18 per frame; initial state zeros",
            "zero_frame_event_indices": frames_bundle["zero_frame_event_indices"],
            "event_frame_counts": frames_bundle["event_frame_counts"],
            "total_frames": frames_bundle["total_frames"],
        },
        "events": trace_events,
        "frames": frames_bundle["frames"],
        "summary": {
            "first_frame_t_ms": (
                frames_bundle["frames"][0]["t_ms"]
                if frames_bundle["frames"]
                else None
            ),
            "last_frame_t_ms": (
                frames_bundle["frames"][-1]["t_ms"]
                if frames_bundle["frames"]
                else None
            ),
            "final_state": (
                frames_bundle["frames"][-1]["state"]
                if frames_bundle["frames"]
                else None
            ),
            "max_abs_state": max(
                (
                    abs(value)
                    for frame in frames_bundle["frames"]
                    for value in frame["state"]
                ),
                default=0.0,
            ),
        },
        "renderer": {
            "prototype": "index.html",
            "semantics_doc": "research/renderer-control-semantics.md",
            "control_order": list(CONTROL_NAMES),
            "z_used_in_rendering": False,
            "reset_clears_state": False,
            "note": (
                "a,b move the field center; k tangential force; f radial "
                "force; e noise amplitude; m hue; n lightness; z unused in "
                "drawing (status text only). See semantics doc for exact "
                "coefficients and limits."
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conversation-id", default="p2-c10")
    parser.add_argument(
        "--fixture", default="fixtures/p2_teacher_synthetic.json"
    )
    parser.add_argument("--smoke-results", default="results/p2_smoke.json")
    parser.add_argument(
        "--out", default="results/p2_prediction_trace.json"
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    trace = export_trace(
        conversation_id=args.conversation_id,
        fixture_path=args.fixture,
        smoke_path=args.smoke_results,
        epochs=args.epochs,
        seed=args.seed,
    )
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(trace, indent=2) + "\n")
    verification = trace["model"]["retraining_verification"]
    print(
        f"[trace] wrote {out}; events={len(trace['events'])} "
        f"frames={len(trace['frames'])} "
        f"best_epoch={trace['model']['best_epoch']} "
        f"test_mae={trace['model']['test_mae']:.6f} "
        f"zero_test_mae={trace['model']['recorded_zero_test_mae']:.6f} "
        f"retrain_match={verification['matched']} "
        f"max_metric_diff={verification['max_abs_metric_diff']:.3e}"
    )


if __name__ == "__main__":
    main()
