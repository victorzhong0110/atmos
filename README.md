# Atmos (working title)
Research prototype for continuous, nonverbal agent expression.

Open index.html locally. No network, dependencies or model downloads. Type or replay a sample. This is an untrained feature-hashing baseline, NOT emotion recognition or semantic inference. The renderer preserves particle state while a bounded controller changes continuously. The replay is illustrative, not a real agent trace.

## Status (2026-12-25)

P0 prototype is committed and its control encoder (signed feature hashing) now
has a bit-exact Python port verified against Node-generated golden vectors.
P1 has a deterministic causal evaluation harness over 10 hand-authored
synthetic streams (35 events) and 13 probe pairs, comparing feature hashing,
a constant-zero null baseline, and frozen multilingual embeddings with a fixed
random projection. It measures causal interface invariants, temporal control
metrics, latency, and semantic-probe cosines. No trained MLP/GRU, no real
agent traces, no human preference study, and no activation probes yet.

See `research/findings-p1.md` for measured numbers and the explicit list of
non-claims, `research/protocol.md` for the experimental protocol, and
`results/p1_eval.json` for the machine-readable run.

## Reproducing

```bash
# Standard library only
python3 -m unittest discover -s tests -v
python3 benchmarks/replay.py
python3 benchmarks/p1_eval.py --encoders hash,constant --out results/p1_eval.json

# Optional frozen-embedding baseline (needs sentence-transformers + numpy;
# model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 cached once)
HF_HUB_OFFLINE=1 python3 benchmarks/p1_eval.py --out results/p1_eval.json
ATMOS_TEST_EMBEDDING=1 HF_HUB_OFFLINE=1 python3 -m unittest discover -s tests
```

## Files

- `index.html` — zero-dependency browser prototype (P0 renderer + hashing controller).
- `benchmarks/encoders.py` — browser-parity feature hashing, zero baseline, optional embedding encoder.
- `benchmarks/traces.py` — hand-authored synthetic streams, splits, probe pairs.
- `benchmarks/replay.py` — deterministic causal replay and control metrics.
- `benchmarks/p1_eval.py` — P1 harness (checks, metrics, latency, probes).
- `benchmarks/embedding.py` — frozen embedding baseline CLI.
- `tests/` — unit tests and Node-generated golden vectors.
- `results/p1_eval.json` — recorded P1 evaluation output.
- `research/` — protocol and findings.

Next experiments: compare stateless MLP and recurrent GRU against the deterministic baselines; test activation probes on open-weight models; collect consented timestamped agent events and human-rated control trajectories. Keep progress summaries and input prediction separate until shared representations demonstrate value. Measure latency, CPU/GPU usage, temporal continuity, semantic alignment, and preference after a short tutorial. Never infer hidden emotions as fact. No license selected yet.
