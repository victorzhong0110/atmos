"""Optional frozen multilingual embedding baseline.

Run from benchmarks: ``python embedding.py``.
Install sentence-transformers and numpy first; the model must be cached
offline (or network access must be available) once.
Projection is random and fixed, not a learned semantic-to-motion mapping.
Long prefixes keep the newest model tokens that fit the model window.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from encoders import EmbeddingEncoder
from replay import FRAME_MS, TAIL_MS, metrics, replay
from traces import STREAMS


def main() -> int:
    try:
        encoder = EmbeddingEncoder()
    except Exception as exc:  # optional dependency or missing model cache
        print(
            "Embedding baseline unavailable: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 2

    results = []
    for stream in STREAMS:
        history, latency = replay(
            stream["events"],
            encoder.encode,
            frame_ms=stream.get("frame_ms", FRAME_MS),
            tail_ms=stream.get("tail_ms", TAIL_MS),
            idle_frames_after=stream.get("idle_frames_after", 0),
        )
        results.append(
            {
                "stream": stream["id"],
                **metrics(history),
                "median_encode_ms": float(np.median(latency)),
                "p95_encode_ms": float(np.percentile(latency, 95)),
                "samples": len(latency),
            }
        )
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
