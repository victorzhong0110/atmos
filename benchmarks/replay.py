"""Deterministic causal replay baseline. Python 3.10+, standard library.

The encoder is imported from ``encoders.py`` and is bit-exact with the
browser prototype's signed feature hashing. Stream material lives in
``traces.py``.
"""
from __future__ import annotations

import json
import math
import statistics
import time

from encoders import ALPHA, DIM, STEPS_PER_EVENT, hash_encode
from traces import STREAMS, TRACES

# Backwards-compatible exports for ``embedding.py`` and external scripts.
encode = hash_encode


def replay_detailed(
    events,
    encoder=hash_encode,
    alpha=ALPHA,
    steps=STEPS_PER_EVENT,
    idle_frames_after=0,
):
    """Replay one stream causally.

    The encoder is called once per event with exactly the prefix seen so far;
    the caller-controlled prefix is the only channel through which future
    events could leak. Returns a dict with per-frame history, per-event
    targets/starts, latencies, and post-stream idle frames.
    """
    state = [0.0] * DIM
    history: list[list[float]] = []
    latency_ms: list[float] = []
    starts: list[int] = []
    targets: list[list[float]] = []
    events = list(events)
    for i in range(len(events)):
        prefix = " ".join(events[: i + 1])
        start = time.perf_counter_ns()
        target = list(encoder(prefix))
        latency_ms.append((time.perf_counter_ns() - start) / 1e6)
        if len(target) != DIM or not all(
            math.isfinite(x) and abs(x) <= 1.0 for x in target
        ):
            raise ValueError(f"encoder returned invalid target: {target!r}")
        starts.append(len(history))
        targets.append(target)
        for _ in range(steps):
            state = [x + alpha * (y - x) for x, y in zip(state, target)]
            history.append(list(state))

    idle_states: list[list[float]] = []
    if idle_frames_after:
        target = targets[-1] if targets else [0.0] * DIM
        for _ in range(idle_frames_after):
            state = [x + alpha * (y - x) for x, y in zip(state, target)]
            history.append(list(state))
            idle_states.append(list(state))

    return {
        "history": history,
        "latency_ms": latency_ms,
        "starts": starts,
        "targets": targets,
        "idle_states": idle_states,
    }


def replay(events, encoder=hash_encode):
    """Backwards-compatible two-value return: (history, latency_ms)."""
    detailed = replay_detailed(events, encoder)
    return detailed["history"], detailed["latency_ms"]


def settle_lag_frames(history, starts, targets, tolerance=0.05):
    """Frames after each event until state is within tolerance of its target."""
    lags = []
    for i, (start, target) in enumerate(zip(starts, targets)):
        end = starts[i + 1] if i + 1 < len(starts) else len(history)
        lag = None
        for frame in range(start, end):
            if max(abs(a - b) for a, b in zip(history[frame], target)) <= tolerance:
                lag = frame - start + 1
                break
        lags.append(lag if lag is not None else end - start)
    return lags


def metrics(history, targets=None):
    """Temporal control metrics.

    Total variation and second differences are reported both in absolute
    terms and per frame. A constant control trivially minimizes both, so they
    must always be read next to a non-degeneracy measure such as range.
    """
    frames = len(history)
    if frames == 0:
        out = {
            "frames": 0,
            "variation": 0.0,
            "variation_per_frame": 0.0,
            "acceleration": 0.0,
            "acceleration_per_frame": 0.0,
            "range_mean": 0.0,
        }
        if targets is not None:
            out["target_variation"] = 0.0
            out["final_target_error"] = 0.0
        return out

    delta = [
        [b - a for a, b in zip(x, y)]
        for x, y in zip(history, history[1:])
    ]
    second = [
        [b - a for a, b in zip(x, y)]
        for x, y in zip(delta, delta[1:])
    ]
    variation = sum(abs(v) for row in delta for v in row)
    acceleration = sum(abs(v) for row in second for v in row)
    dims = len(history[0])
    ranges = [max(col) - min(col) for col in zip(*history)]
    out = {
        "frames": frames,
        "variation": variation,
        "variation_per_frame": variation / max(1, frames - 1),
        "acceleration": acceleration,
        "acceleration_per_frame": acceleration / max(1, frames - 2),
        "range_mean": sum(ranges) / dims,
    }
    if targets:
        out["target_variation"] = sum(
            abs(b - a)
            for x, y in zip(targets, targets[1:])
            for a, b in zip(x, y)
        )
        last = targets[-1]
        out["final_target_error"] = sum(
            abs(a - b) for a, b in zip(history[-1], last)
        ) / len(last)
    return out


def is_degenerate(stream_metrics):
    """True when control never leaves a constant (smoothness-null)."""
    return stream_metrics["range_mean"] < 1e-12


if __name__ == "__main__":
    results = []
    for stream in STREAMS:
        detailed = replay_detailed(
            stream["events"], idle_frames_after=stream.get("idle_frames_after", 0)
        )
        history = detailed["history"]
        results.append(
            {
                "stream": stream["id"],
                **metrics(history, detailed["targets"]),
                "settle_lag_frames_median": statistics.median(
                    settle_lag_frames(
                        history, detailed["starts"], detailed["targets"]
                    )
                ),
                "median_encode_ms": statistics.median(detailed["latency_ms"]),
            }
        )
    print(json.dumps(results, indent=2))
