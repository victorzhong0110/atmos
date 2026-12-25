"""Deterministic causal replay baseline. Python 3.10+, standard library.

The encoder is imported from ``encoders.py`` and is bit-exact with the
browser prototype's signed feature hashing. Stream material lives in
``traces.py``.

Events may be legacy strings (uniform 1000 ms steps) or timestamped dicts
``{"t_ms": int, "text": str | None}``. A ``None``/empty text is an idle or
missing-event marker: the target is held and no encoder call is made.
"""
from __future__ import annotations

import json
import math
import statistics
import time

from encoders import ALPHA, DIM, hash_encode
from traces import STREAMS

# Backwards-compatible exports for ``embedding.py`` and external scripts.
encode = hash_encode

FRAME_MS = 50
EVENT_STEP_MS = 1000
TAIL_MS = 1000


def normalize_events(events) -> list[dict]:
    """Normalize legacy strings and timestamped dicts to sorted event dicts."""
    normalized = []
    previous_t = None
    for index, event in enumerate(events):
        if isinstance(event, str):
            t_ms = 0 if previous_t is None else previous_t + EVENT_STEP_MS
            text = event
        elif isinstance(event, dict):
            if "t_ms" not in event:
                raise ValueError(f"timestamped event missing t_ms: {event!r}")
            t_ms = event["t_ms"]
            if not isinstance(t_ms, (int, float)) or isinstance(t_ms, bool):
                raise ValueError(f"event t_ms must be numeric: {event!r}")
            if t_ms < 0:
                raise ValueError(f"event t_ms must be non-negative: {event!r}")
            text = event.get("text")
            if text is not None and not isinstance(text, str):
                raise ValueError(f"event text must be str or None: {event!r}")
        else:
            raise ValueError(f"unsupported event type: {type(event).__name__}")
        if previous_t is not None and t_ms < previous_t:
            raise ValueError(
                f"event timestamps must be non-decreasing: {previous_t} -> {t_ms}"
            )
        normalized.append({"t_ms": t_ms, "text": text})
        previous_t = t_ms
    return normalized


def event_prefixes(events) -> list[str]:
    """Causal prefixes for text-bearing events (no call for idle markers)."""
    prefixes = []
    parts: list[str] = []
    for event in normalize_events(events):
        text = event["text"]
        if text is not None and text != "":
            parts.append(text)
            prefixes.append(" ".join(parts))
    return prefixes


def frame_count(elapsed_ms, frame_ms: float) -> int:
    if elapsed_ms <= 0:
        return 0
    # Round half up to the nearest frame.
    return max(0, int((elapsed_ms + frame_ms / 2.0) // frame_ms))


def replay_detailed(
    events,
    encoder=hash_encode,
    alpha=ALPHA,
    idle_frames_after=0,
    frame_ms: float = FRAME_MS,
    tail_ms: float = TAIL_MS,
):
    """Replay one stream causally on an absolute timestamped frame grid.

    Frames occur at ``n * frame_ms`` for n = 1..floor((last_event_t +
    tail_ms) / frame_ms). An event is applied before the first frame strictly
    later than its timestamp. Therefore:

    * an event exactly on a frame boundary takes effect at the next frame
      (which preserves the legacy 1000 ms-event / 20-frame behavior);
    * multiple events inside one frame interval are all encoded causally and
      recorded, but only the newest one is rendered in the next frame; earlier
      targets in that interval receive zero frames and their settle lag is 0
      (meaning superseded before any frame, not instantaneous convergence);
    * frame counts follow absolute timestamps, so per-interval rounding cannot
      accumulate drift.

    The encoder is called once per text-bearing event with exactly the prefix
    seen so far; the caller-controlled prefix is the only channel through which
    future events could leak. Returns per-frame history, per-encoded-event
    targets and starts, latencies, normalized events, and post-stream idle
    frames.
    """
    if frame_ms <= 0:
        raise ValueError("frame_ms must be positive")
    normalized = normalize_events(events)
    state = [0.0] * DIM
    history: list[list[float]] = []
    latency_ms: list[float] = []
    starts: list[int] = []
    targets: list[list[float]] = []
    parts: list[str] = []
    current_target = [0.0] * DIM

    def encode_event(event) -> None:
        nonlocal current_target
        text = event["text"]
        if text is None or text == "":
            return
        parts.append(text)
        prefix = " ".join(parts)
        start = time.perf_counter_ns()
        target = list(encoder(prefix))
        latency_ms.append((time.perf_counter_ns() - start) / 1e6)
        if len(target) != DIM or not all(
            math.isfinite(x) and abs(x) <= 1.0 for x in target
        ):
            raise ValueError(f"encoder returned invalid target: {target!r}")
        starts.append(len(history))
        targets.append(target)
        current_target = target

    if normalized:
        end_time = normalized[-1]["t_ms"] + tail_ms
        total_frames = max(0, int(end_time // frame_ms))
    else:
        total_frames = 0

    event_index = 0
    for frame_number in range(1, total_frames + 1):
        frame_time = frame_number * frame_ms
        while (
            event_index < len(normalized)
            and normalized[event_index]["t_ms"] < frame_time
        ):
            encode_event(normalized[event_index])
            event_index += 1
        state = [x + alpha * (y - x) for x, y in zip(state, current_target)]
        history.append(list(state))

    # Events at or after the last frame time (for example tail_ms = 0) still
    # receive their causal encoder call and target record.
    while event_index < len(normalized):
        encode_event(normalized[event_index])
        event_index += 1

    idle_states: list[list[float]] = []
    if idle_frames_after:
        for _ in range(idle_frames_after):
            state = [
                x + alpha * (y - x) for x, y in zip(state, current_target)
            ]
            history.append(list(state))
            idle_states.append(list(state))

    return {
        "history": history,
        "latency_ms": latency_ms,
        "starts": starts,
        "targets": targets,
        "events": normalized,
        "frame_ms": frame_ms,
        "tail_ms": tail_ms,
        "total_frames": total_frames,
        "idle_states": idle_states,
    }


def replay(events, encoder=hash_encode, **kwargs):
    """Backwards-compatible two-value return: (history, latency_ms)."""
    detailed = replay_detailed(events, encoder, **kwargs)
    return detailed["history"], detailed["latency_ms"]


def settle_lag_frames(history, starts, targets, tolerance=0.05):
    """Frames after each encoded event until state is near its target."""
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
            stream["events"],
            idle_frames_after=stream.get("idle_frames_after", 0),
            frame_ms=stream.get("frame_ms", FRAME_MS),
            tail_ms=stream.get("tail_ms", TAIL_MS),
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
