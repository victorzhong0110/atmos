"""P1 evaluation harness: causal checks, control metrics, latency, probes.

Run from the repository root or from benchmarks:

    python3 benchmarks/p1_eval.py --out results/p1_eval.json

Encoders: ``hash`` (browser-parity feature hashing), ``constant`` (degenerate
zero control), ``embedding`` (frozen multilingual MiniLM + random projection,
optional and skipped with a reason when unavailable).

All results are measurements on hand-authored synthetic streams and probe
pairs. They are not human preference ratings and not evidence about hidden
emotions or real agent traces.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import statistics
import sys

from encoders import (
    DIM,
    EmbeddingEncoder,
    hash_encode,
    zero_encode,
)
from replay import (
    is_degenerate,
    metrics,
    replay_detailed,
    settle_lag_frames,
)
from traces import PROBES, STREAMS


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return values[low]
    return values[low] * (high - pos) + values[high] * (pos - low)


def cosine(a, b):
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na < 1e-12 or nb < 1e-12:
        return None
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def close(a, b, tol=1e-9):
    return max(abs(x - y) for x, y in zip(a, b)) <= tol


def rounded(value, digits=6):
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, list):
        return [rounded(v, digits) for v in value]
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    return value


def check_stream(stream, encoder):
    """Replay one stream and verify causality/interface invariants."""
    events = stream["events"]
    seen = []

    def recorder(prefix):
        seen.append(prefix)
        return encoder(prefix)

    detailed = replay_detailed(
        events,
        recorder,
        idle_frames_after=stream.get("idle_frames_after", 0),
    )
    expected_prefixes = [" ".join(events[: i + 1]) for i in range(len(events))]
    prefix_only = seen == expected_prefixes

    # Determinism: the final target must reproduce on a second call.
    deterministic = True
    if expected_prefixes:
        again = list(encoder(expected_prefixes[-1]))
        deterministic = close(again, detailed["targets"][-1])

    # Truncation invariance: dropping the future must not change earlier
    # targets. This is what catches encoders that normalise over full streams.
    truncation_ok = True
    if len(events) > 1:
        short = replay_detailed(events[:-1], encoder)["targets"]
        truncation_ok = all(
            close(a, b) for a, b in zip(short, detailed["targets"][:-1])
        )

    history = detailed["history"]
    stream_metrics = metrics(history, detailed["targets"])
    stream_metrics["settle_lag_frames_median"] = statistics.median(
        settle_lag_frames(history, detailed["starts"], detailed["targets"])
    )
    stream_metrics["median_encode_ms"] = statistics.median(
        detailed["latency_ms"]
    )
    stream_metrics["p95_encode_ms"] = percentile(detailed["latency_ms"], 0.95)
    stream_metrics["samples"] = len(detailed["latency_ms"])
    stream_metrics["degenerate"] = is_degenerate(stream_metrics)

    if detailed["idle_states"]:
        idle_states = detailed["idle_states"]
        stream_metrics["idle_frames"] = len(idle_states)
        tail = idle_states[-2:] if len(idle_states) >= 2 else idle_states
        if len(tail) == 2:
            stream_metrics["idle_tail_drift"] = sum(
                abs(b - a) for a, b in zip(tail[0], tail[1])
            )

    bounds_ok = all(
        len(target) == DIM
        and all(math.isfinite(x) and abs(x) <= 1.0 for x in target)
        for target in detailed["targets"]
    )

    return {
        "stream": stream["id"],
        "lang": stream["lang"],
        "split": stream["split"],
        "tags": stream["tags"],
        **stream_metrics,
        "checks": {
            "prefix_only": prefix_only,
            "deterministic": deterministic,
            "truncation_invariant": truncation_ok,
            "valid_bounds": bounds_ok,
        },
    }


def evaluate_encoder(name, encoder):
    streams = [check_stream(stream, encoder) for stream in STREAMS]
    latencies = []
    for stream in STREAMS:
        # Re-measure latency for pooling without relying on check_stream.
        latencies.extend(
            replay_detailed(stream["events"], encoder)["latency_ms"]
        )
    pooled = {
        "n": len(latencies),
        "p50_ms": percentile(latencies, 0.50),
        "p95_ms": percentile(latencies, 0.95),
        "max_ms": max(latencies) if latencies else None,
        "mean_ms": statistics.fmean(latencies) if latencies else None,
    }

    def valid_target(vector):
        return len(vector) == DIM and all(
            math.isfinite(x) and abs(x) <= 1.0 for x in vector
        )

    probes = []
    probes_bounds_ok = True
    for probe in PROBES:
        a = list(encoder(probe["a"]))
        b = list(encoder(probe["b"]))
        probes_bounds_ok = (
            probes_bounds_ok and valid_target(a) and valid_target(b)
        )
        probes.append(
            {
                "id": probe["id"],
                "category": probe["category"],
                "expect": probe["expect"],
                "cosine": cosine(a, b),
            }
        )

    by_category = {}
    for probe in probes:
        by_category.setdefault(probe["category"], []).append(probe["cosine"])
    category_means = {}
    for category, values in by_category.items():
        valid = [v for v in values if v is not None]
        category_means[category] = (
            statistics.fmean(valid) if valid else None
        )
    similar = [
        v for p in probes if p["expect"] == "similar" and (v := p["cosine"]) is not None
    ]
    different = [
        v for p in probes if p["expect"] == "different" and (v := p["cosine"]) is not None
    ]

    non_degenerate = {
        "streams_total": len(streams),
        "streams_with_range": sum(
            1 for s in streams if s["range_mean"] > 1e-9
        ),
        "mean_range": statistics.fmean(
            s["range_mean"] for s in streams
        ),
        "degenerate": all(s["degenerate"] for s in streams),
    }

    checks = {
        "prefix_only": all(s["checks"]["prefix_only"] for s in streams),
        "deterministic": all(s["checks"]["deterministic"] for s in streams),
        "truncation_invariant": all(
            s["checks"]["truncation_invariant"] for s in streams
        ),
        "valid_bounds": all(
            s["checks"]["valid_bounds"] for s in streams
        )
        and probes_bounds_ok,
    }
    return {
        "streams": streams,
        "latency_pooled": pooled,
        "probes": probes,
        "probe_category_means": category_means,
        "probe_expect_similar_mean": (
            statistics.fmean(similar) if similar else None
        ),
        "probe_expect_different_mean": (
            statistics.fmean(different) if different else None
        ),
        "non_degeneracy": non_degenerate,
        "checks": checks,
        "checks_passed": all(checks.values()),
    }


def build_encoders(names):
    available = {}
    unavailable = {}
    for name in names:
        if name == "hash":
            available["hash"] = hash_encode
        elif name in ("constant", "zero"):
            available["constant"] = zero_encode
        elif name == "embedding":
            try:
                available["embedding"] = EmbeddingEncoder().encode
            except Exception as exc:  # optional dependency/cache
                unavailable["embedding"] = f"{type(exc).__name__}: {exc}"
        else:
            raise SystemExit(f"unknown encoder: {name}")
    return available, unavailable


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--encoders",
        default="hash,constant,embedding",
        help="comma-separated subset of hash,constant,embedding",
    )
    parser.add_argument(
        "--out",
        default="",
        help="optional path to write the JSON result",
    )
    args = parser.parse_args(argv)

    names = [n.strip() for n in args.encoders.split(",") if n.strip()]
    available, unavailable = build_encoders(names)
    results = {}
    failures = []
    for name, encoder in available.items():
        result = evaluate_encoder(name, encoder)
        results[name] = result
        if not result["checks_passed"]:
            failures.append(name)

    output = {
        "meta": {
            "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "python": platform.python_version(),
            "system": platform.system(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "control_dim": DIM,
            "streams": len(STREAMS),
            "events": sum(len(s["events"]) for s in STREAMS),
            "probes": len(PROBES),
            "encoders_requested": names,
            "encoders_run": sorted(results),
            "encoders_unavailable": unavailable,
            "note": (
                "Hand-authored synthetic streams and probe pairs; no human "
                "ratings, no real agent traces, no trained mapping."
            ),
        },
        "encoders": results,
        "checks_passed": not failures,
        "failed_checks": failures,
    }
    text = json.dumps(rounded(output), indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
