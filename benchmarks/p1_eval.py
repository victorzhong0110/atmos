"""P1 evaluation harness: causal checks, control metrics, latency, probes.

Run from the repository root or from benchmarks:

    python3 benchmarks/p1_eval.py --out results/p1_eval.json

Encoders: ``hash`` (browser-parity feature hashing), ``constant`` (degenerate
zero control), ``embedding`` (frozen multilingual MiniLM + random projection).

All requested encoders are required by default: if one fails to load, the run
records the failure in ``encoders_unavailable`` / ``failed_checks`` and exits
non-zero. Pass ``--optional-encoders embedding`` to allow a missing encoder to
be skipped. ``--embedding-seeds`` sweeps random projection seeds and reports
raw (unprojected) embedding probe metrics alongside projected ones.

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
    WINDOW,
    EmbeddingEncoder,
    hash_encode,
    tokenize,
    zero_encode,
)
from replay import (
    FRAME_MS,
    TAIL_MS,
    event_prefixes,
    is_degenerate,
    metrics,
    replay_detailed,
    settle_lag_frames,
)
from traces import (
    LONG_PREFIX_PROBES,
    PROBES,
    STREAMS,
)

DEFAULT_EMBEDDING_SEEDS = "42,0,1,2,3,4,5,6,7,8"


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


def l2_distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def max_abs_diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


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


def valid_target(vector):
    return len(vector) == DIM and all(
        math.isfinite(x) and abs(x) <= 1.0 for x in vector
    )


def spread(values):
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return {
        "n": len(valid),
        "mean": statistics.fmean(valid),
        "std": statistics.pstdev(valid) if len(valid) > 1 else 0.0,
        "min": min(valid),
        "max": max(valid),
    }


def summarize_probe_cosines(cosines):
    """Category means and expected-similar/different means for PROBES order."""
    by_category = {}
    similar = []
    different = []
    for probe, value in zip(PROBES, cosines):
        by_category.setdefault(probe["category"], []).append(value)
        if value is not None:
            if probe["expect"] == "similar":
                similar.append(value)
            else:
                different.append(value)
    category_means = {}
    for category, values in by_category.items():
        valid = [v for v in values if v is not None]
        category_means[category] = statistics.fmean(valid) if valid else None
    return (
        category_means,
        statistics.fmean(similar) if similar else None,
        statistics.fmean(different) if different else None,
    )


def stream_replay_kwargs(stream):
    return {
        "frame_ms": stream.get("frame_ms", FRAME_MS),
        "tail_ms": stream.get("tail_ms", TAIL_MS),
        "idle_frames_after": stream.get("idle_frames_after", 0),
    }


def check_stream(stream, encoder, token_count=None, context_limit=None):
    """Replay one stream and verify causality/interface invariants."""
    events = stream["events"]
    kwargs = stream_replay_kwargs(stream)
    seen = []

    def recorder(prefix):
        seen.append(prefix)
        return encoder(prefix)

    detailed = replay_detailed(events, recorder, **kwargs)
    expected_prefixes = event_prefixes(events)
    prefix_only = seen == expected_prefixes

    deterministic = True
    if expected_prefixes:
        again = list(encoder(expected_prefixes[-1]))
        deterministic = close(again, detailed["targets"][-1])

    # Dropping the future must not change earlier targets. Handles streams
    # whose final event is an idle marker (no new target).
    short_targets = replay_detailed(events[:-1], encoder, **kwargs)["targets"]
    truncation_ok = len(short_targets) <= len(detailed["targets"]) and all(
        close(a, b)
        for a, b in zip(short_targets, detailed["targets"][: len(short_targets)])
    )

    history = detailed["history"]
    stream_metrics = metrics(history, detailed["targets"])
    if detailed["latency_ms"]:
        stream_metrics["settle_lag_frames_median"] = statistics.median(
            settle_lag_frames(history, detailed["starts"], detailed["targets"])
        )
        stream_metrics["median_encode_ms"] = statistics.median(
            detailed["latency_ms"]
        )
        stream_metrics["p95_encode_ms"] = percentile(
            detailed["latency_ms"], 0.95
        )
    else:
        stream_metrics["settle_lag_frames_median"] = None
        stream_metrics["median_encode_ms"] = None
        stream_metrics["p95_encode_ms"] = None
    stream_metrics["samples"] = len(detailed["latency_ms"])
    stream_metrics["degenerate"] = is_degenerate(stream_metrics)
    stream_metrics["event_count"] = len(detailed["events"])

    frames_per_event = [
        (
            (detailed["starts"][i + 1] if i + 1 < len(detailed["starts"]) else len(history))
            - start
        )
        for i, start in enumerate(detailed["starts"])
    ]
    stream_metrics["zero_frame_events"] = sum(
        1 for count in frames_per_event if count == 0
    )

    if detailed["idle_states"]:
        idle_states = detailed["idle_states"]
        stream_metrics["idle_frames"] = len(idle_states)
        tail = idle_states[-2:] if len(idle_states) >= 2 else idle_states
        if len(tail) == 2:
            stream_metrics["idle_tail_drift"] = sum(
                abs(b - a) for a, b in zip(tail[0], tail[1])
            )

    bounds_ok = all(valid_target(t) for t in detailed["targets"])

    if token_count is not None:
        counts = [token_count(prefix) for prefix in expected_prefixes]
        stream_metrics["prefix_tokens_max"] = max(counts) if counts else 0
        stream_metrics["truncated_events"] = (
            sum(1 for c in counts if c > context_limit)
            if context_limit is not None
            else 0
        )
    else:
        stream_metrics["prefix_tokens_max"] = None
        stream_metrics["truncated_events"] = 0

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


def evaluate_encoder(
    name,
    encoder,
    *,
    context_policy=None,
    context_limit=None,
    context_extra=None,
    token_count=None,
):
    streams = [
        check_stream(
            stream,
            encoder,
            token_count=token_count,
            context_limit=context_limit,
        )
        for stream in STREAMS
    ]
    latencies = []
    for stream in STREAMS:
        detailed = replay_detailed(
            stream["events"], encoder, **stream_replay_kwargs(stream)
        )
        latencies.extend(detailed["latency_ms"])
    pooled = {
        "n": len(latencies),
        "p50_ms": percentile(latencies, 0.50),
        "p95_ms": percentile(latencies, 0.95),
        "max_ms": max(latencies) if latencies else None,
        "mean_ms": statistics.fmean(latencies) if latencies else None,
    }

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
    category_means, similar_mean, different_mean = summarize_probe_cosines(
        [probe["cosine"] for probe in probes]
    )

    long_prefix_probes = []
    long_prefix_bounds_ok = True
    for probe in LONG_PREFIX_PROBES:
        a = list(encoder(probe["a"]))
        b = list(encoder(probe["b"]))
        long_prefix_bounds_ok = (
            long_prefix_bounds_ok and valid_target(a) and valid_target(b)
        )
        long_prefix_probes.append(
            {
                "id": probe["id"],
                "expect": probe["expect"],
                "cosine": cosine(a, b),
                "l2": l2_distance(a, b),
                "max_abs_diff": max_abs_diff(a, b),
            }
        )

    non_degenerate = {
        "streams_total": len(streams),
        "streams_with_range": sum(
            1 for s in streams if s["range_mean"] > 1e-9
        ),
        "mean_range": statistics.fmean(s["range_mean"] for s in streams),
        "degenerate": all(s["degenerate"] for s in streams),
    }

    checks = {
        "prefix_only": all(s["checks"]["prefix_only"] for s in streams),
        "deterministic": all(s["checks"]["deterministic"] for s in streams),
        "truncation_invariant": all(
            s["checks"]["truncation_invariant"] for s in streams
        ),
        "valid_bounds": all(s["checks"]["valid_bounds"] for s in streams)
        and probes_bounds_ok
        and long_prefix_bounds_ok,
    }

    context = None
    if context_policy is not None or token_count is not None:
        context = {
            "policy": context_policy,
            "limit": context_limit,
            "max_prefix_tokens": max(
                (s["prefix_tokens_max"] or 0) for s in streams
            ),
            "streams_with_truncation": sum(
                1 for s in streams if s["truncated_events"] > 0
            ),
            "events_truncated": sum(s["truncated_events"] for s in streams),
        }
        if context_extra:
            context.update(context_extra)

    return {
        "streams": streams,
        "latency_pooled": pooled,
        "probes": probes,
        "probe_category_means": category_means,
        "probe_expect_similar_mean": similar_mean,
        "probe_expect_different_mean": different_mean,
        "long_prefix_probes": long_prefix_probes,
        "long_prefix_min_max_abs_diff": min(
            (p["max_abs_diff"] for p in long_prefix_probes), default=None
        ),
        "non_degeneracy": non_degenerate,
        "context": context,
        "checks": checks,
        "checks_passed": all(checks.values()),
    }


def raw_embedding_metrics(embedding):
    """Raw (unprojected) embedding probe cosines, before the 8-d projection."""
    raw_probes = []
    for probe in PROBES:
        a = embedding.raw_encode(probe["a"])
        b = embedding.raw_encode(probe["b"])
        raw_probes.append(
            {
                "id": probe["id"],
                "category": probe["category"],
                "expect": probe["expect"],
                "cosine": cosine(a, b),
            }
        )
    category_means, similar_mean, different_mean = summarize_probe_cosines(
        [probe["cosine"] for probe in raw_probes]
    )
    raw_long = []
    for probe in LONG_PREFIX_PROBES:
        a = embedding.raw_encode(probe["a"])
        b = embedding.raw_encode(probe["b"])
        raw_long.append(
            {
                "id": probe["id"],
                "expect": probe["expect"],
                "cosine": cosine(a, b),
                "l2": l2_distance(a, b),
                "max_abs_diff": max_abs_diff(a, b),
            }
        )
    return {
        "dim": embedding.embed_dim,
        "normalized": True,
        "probes": raw_probes,
        "probe_category_means": category_means,
        "probe_expect_similar_mean": similar_mean,
        "probe_expect_different_mean": different_mean,
        "long_prefix_probes": raw_long,
        "long_prefix_min_max_abs_diff": min(
            (p["max_abs_diff"] for p in raw_long), default=None
        ),
    }


def across_seed_metrics(embedding, primary_result):
    """Projection seed sweep: same frozen embeddings, different 8-d maps."""
    embedding.cache_enabled = True
    per_seed = {}
    category_values = {}
    variation_values = []
    range_values = []
    long_prefix_values = []

    for seed in embedding.seeds:
        encoder = embedding.encoder_for(seed)
        if seed == embedding.primary_seed:
            mean_variation = statistics.fmean(
                s["variation_per_frame"] for s in primary_result["streams"]
            )
            mean_range = statistics.fmean(
                s["range_mean"] for s in primary_result["streams"]
            )
            cat_means, similar_mean, different_mean = (
                primary_result["probe_category_means"],
                primary_result["probe_expect_similar_mean"],
                primary_result["probe_expect_different_mean"],
            )
            long_prefix_min = primary_result[
                "long_prefix_min_max_abs_diff"
            ]
        else:
            variations = []
            ranges = []
            for stream in STREAMS:
                detailed = replay_detailed(
                    stream["events"], encoder, **stream_replay_kwargs(stream)
                )
                values = metrics(detailed["history"], detailed["targets"])
                variations.append(values["variation_per_frame"])
                ranges.append(values["range_mean"])
            mean_variation = statistics.fmean(variations)
            mean_range = statistics.fmean(ranges)

            cosines = []
            for probe in PROBES:
                cosines.append(
                    cosine(encoder(probe["a"]), encoder(probe["b"]))
                )
            cat_means, similar_mean, different_mean = summarize_probe_cosines(
                cosines
            )
            long_prefix_min = min(
                max_abs_diff(encoder(p["a"]), encoder(p["b"]))
                for p in LONG_PREFIX_PROBES
            )

        key = str(seed)
        per_seed[key] = {
            "mean_variation_per_frame": mean_variation,
            "mean_range_mean": mean_range,
            "probe_category_means": cat_means,
            "probe_expect_similar_mean": similar_mean,
            "probe_expect_different_mean": different_mean,
            "long_prefix_min_max_abs_diff": long_prefix_min,
        }
        for category, value in cat_means.items():
            category_values.setdefault(category, []).append(value)
        variation_values.append(mean_variation)
        range_values.append(mean_range)
        long_prefix_values.append(long_prefix_min)

    return {
        "seeds": embedding.seeds,
        "primary_seed": embedding.primary_seed,
        "probe_category_means": {
            category: spread(values)
            for category, values in category_values.items()
        },
        "dynamics": {
            "mean_variation_per_frame": spread(variation_values),
            "mean_range_mean": spread(range_values),
            "long_prefix_min_max_abs_diff": spread(long_prefix_values),
        },
        "per_seed": per_seed,
    }


def _hash_runtime(options):
    return {
        "encode": hash_encode,
        "token_count": lambda prefix: len(tokenize(prefix)),
        "context_policy": "last_64_regex_tokens",
        "context_limit": WINDOW,
        "context_extra": {},
    }


def _constant_runtime(options):
    return {
        "encode": zero_encode,
        "token_count": lambda prefix: len(tokenize(prefix)),
        "context_policy": "constant_ignores_input",
        "context_limit": None,
        "context_extra": {"note": "control output is always zero"},
    }


def _embedding_runtime(options):
    embedding = EmbeddingEncoder(
        seeds=options.get("embedding_seeds", (42,)),
        max_model_tokens=options.get("embedding_max_tokens"),
    )
    return {
        "encode": embedding.encoder_for(embedding.primary_seed),
        "token_count": embedding.token_count,
        "context_policy": f"tail_{embedding.tail_keep}_model_tokens",
        "context_limit": embedding.tail_keep,
        "context_extra": {
            "model": embedding.model_name,
            "model_max_seq_length": embedding.max_seq_length,
            "tail_keep_model_tokens": embedding.tail_keep,
            "primary_seed": embedding.primary_seed,
            "projection_seeds": embedding.seeds,
            "truncation_direction": "keep_newest_tail",
        },
        "embedding": embedding,
    }


ENCODER_FACTORIES = {
    "hash": _hash_runtime,
    "constant": _constant_runtime,
    "embedding": _embedding_runtime,
}

ALIASES = {"zero": "constant"}


def parse_csv(value):
    return [part.strip() for part in value.split(",") if part.strip()]


def build_runtimes(names, optional_names, options, factories=None):
    factories = ENCODER_FACTORIES if factories is None else factories
    requested = []
    for name in list(names) + list(optional_names):
        if name and name not in requested:
            requested.append(name)
    optional = set(optional_names)
    runtimes = {}
    unavailable = {}
    for name in requested:
        key = ALIASES.get(name, name)
        required = name not in optional
        if key not in factories:
            unavailable[name] = {
                "error": f"unknown encoder: {name}",
                "required": required,
            }
            continue
        try:
            runtimes[name] = factories[key](options)
        except Exception as exc:  # load/import/cache failures are recorded
            unavailable[name] = {
                "error": f"{type(exc).__name__}: {exc}",
                "required": required,
            }
    return requested, runtimes, unavailable


def evaluate_all(
    names,
    optional_names,
    options,
    factories=None,
):
    requested, runtimes, unavailable = build_runtimes(
        names, optional_names, options, factories
    )
    results = {}
    check_failures = []
    for name, runtime in runtimes.items():
        try:
            result = evaluate_encoder(
                name,
                runtime["encode"],
                context_policy=runtime.get("context_policy"),
                context_limit=runtime.get("context_limit"),
                context_extra=runtime.get("context_extra"),
                token_count=runtime.get("token_count"),
            )
            if "embedding" in runtime:
                embedding = runtime["embedding"]
                result["raw_embedding"] = raw_embedding_metrics(embedding)
                result["across_seeds"] = across_seed_metrics(
                    embedding, result
                )
        except Exception as exc:
            unavailable[name] = {
                "error": f"{type(exc).__name__}: {exc}",
                "required": name not in set(optional_names),
            }
            continue
        results[name] = result
        if not result["checks_passed"]:
            check_failures.append(name)

    failed_checks = [
        f"encoder:{name}"
        for name, info in unavailable.items()
        if info.get("required")
    ] + [f"checks:{name}" for name in check_failures]
    return {
        "meta": {
            "encoders_requested": requested,
            "encoders_optional": sorted(set(optional_names)),
            "encoders_run": sorted(results),
            "encoders_unavailable": unavailable,
        },
        "encoders": results,
        "checks_passed": not failed_checks,
        "failed_checks": failed_checks,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--encoders",
        default="hash,constant,embedding",
        help="comma-separated required encoders: hash,constant,embedding",
    )
    parser.add_argument(
        "--optional-encoders",
        default="",
        help="comma-separated encoders that may be skipped if unavailable",
    )
    parser.add_argument(
        "--embedding-seeds",
        default=DEFAULT_EMBEDDING_SEEDS,
        help="comma-separated projection seeds for the embedding encoder",
    )
    parser.add_argument(
        "--embedding-max-tokens",
        type=int,
        default=None,
        help="override embedding model token budget (<= model max_seq_length)",
    )
    parser.add_argument(
        "--out",
        default="",
        help="optional path to write the JSON result",
    )
    args = parser.parse_args(argv)

    names = parse_csv(args.encoders)
    optional_names = parse_csv(args.optional_encoders)
    try:
        seeds = tuple(int(s) for s in parse_csv(args.embedding_seeds))
    except ValueError:
        parser.error("--embedding-seeds must be comma-separated integers")
    if not seeds:
        parser.error("--embedding-seeds must contain at least one seed")
    options = {
        "embedding_seeds": seeds,
        "embedding_max_tokens": args.embedding_max_tokens,
    }

    outcome = evaluate_all(names, optional_names, options)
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
            "text_events": sum(
                len(event_prefixes(s["events"])) for s in STREAMS
            ),
            "timestamped_streams": [
                s["id"]
                for s in STREAMS
                if any(isinstance(e, dict) for e in s["events"])
            ],
            "long_prefix_probes": len(LONG_PREFIX_PROBES),
            "probes": len(PROBES),
            "embedding_seeds": list(seeds),
            **outcome["meta"],
            "note": (
                "Hand-authored synthetic streams and probe pairs; no human "
                "ratings, no real agent traces, no trained mapping."
            ),
        },
        "encoders": outcome["encoders"],
        "checks_passed": outcome["checks_passed"],
        "failed_checks": outcome["failed_checks"],
    }
    text = json.dumps(rounded(output), indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    return 0 if output["checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
