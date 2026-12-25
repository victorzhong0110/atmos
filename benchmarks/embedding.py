"""Optional frozen multilingual embedding baseline.

Run from benchmarks: ``python embedding.py``.
Install sentence-transformers and numpy first; the model must be cached
offline (or network access must be available) once.
Projection is random and fixed, not a learned semantic-to-motion mapping.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from encoders import EmbeddingEncoder
from replay import metrics, replay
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
        history, latency = replay(stream["events"], encoder.encode)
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
