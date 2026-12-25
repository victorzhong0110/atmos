# Atmos (working title)
Research prototype for continuous, nonverbal agent expression.

Open index.html locally. No network, dependencies or model downloads. Type or replay a sample. This is an untrained feature-hashing baseline, NOT emotion recognition or semantic inference. The renderer preserves particle state while a bounded controller changes continuously. The replay is illustrative, not a real agent trace.

## Status (2026-12-26)

P0 prototype is committed; its control encoder (signed feature hashing) has a
bit-exact Python port verified against Node-generated golden vectors, and an
opt-in headless-Chrome interaction test now exercises loading, typing, reset,
incremental replay, canvas animation, DPR-aware resize, absence of external
requests, and live `encode()` parity (see `research/findings-browser.md`).
P1 has
a deterministic causal evaluation harness over 13 hand-authored synthetic
streams (55 raw events, 54 text events, including 2 timestamped streams and a
long-prefix stream), 13 semantic probe pairs, and 2 long-prefix probes. It
compares feature hashing, a constant-zero null baseline, and frozen
multilingual embeddings (tail-preserving context window; raw 384-d probe
cosines plus projected 8-d results across 10 projection seeds). It measures
causal interface invariants, temporal control metrics, latency, context-window
truncation, and semantic-probe cosines.

All requested encoders are required by default: a requested encoder that fails
to load fails the run unless passed via `--optional-encoders`. No trained
MLP/GRU, no real agent traces, no human preference study, and no activation
probes yet.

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

# Optional browser DOM/canvas interaction test (Node 22+ and Chrome/Chromium;
# zero npm dependencies; skipped by default to keep the suite stdlib-only):
ATMOS_TEST_BROWSER=1 python3 -m unittest tests.test_dom_interaction -v
# or directly:
node tests/dom_canvas_interaction.mjs

# If a machine lacks the model cache, mark embedding optional explicitly:
python3 benchmarks/p1_eval.py --optional-encoders embedding --out results/p1_eval.json
```

## Files

- `index.html` — zero-dependency browser prototype (P0 renderer + hashing controller).
- `benchmarks/encoders.py` — browser-parity feature hashing, zero baseline, optional embedding encoder (tail-window truncation, multi-seed projections).
- `benchmarks/traces.py` — hand-authored synthetic streams (legacy and timestamped), splits, probe pairs, long-prefix probes.
- `benchmarks/replay.py` — deterministic causal replay on a 50 ms frame grid and control metrics.
- `benchmarks/p1_eval.py` — P1 harness (checks, metrics, latency, context accounting, probes, seed sweep).
- `benchmarks/embedding.py` — frozen embedding baseline CLI.
- `tests/` — unit tests, Node-generated golden vectors, and the opt-in DOM/canvas interaction test (`dom_canvas_interaction.mjs` + `test_dom_interaction.py`).
- `results/p1_eval.json` — recorded P1 evaluation output.
- `research/` — protocol, P1 findings, and P0 browser interaction findings.
- `collaboration/` — append-only agent coordination notes.

Next experiments: compare stateless MLP and recurrent GRU against the deterministic baselines; test activation probes on open-weight models; collect consented timestamped agent events and human-rated control trajectories. Keep progress summaries and input prediction separate until shared representations demonstrate value. Measure latency, CPU/GPU usage, temporal continuity, semantic alignment, and preference after a short tutorial. Never infer hidden emotions as fact. No license selected yet.
