# P1 — causal semantic control

Compare signed feature hashing, frozen multilingual embeddings, embedding + MLP, and embedding + GRU. Use identical renderer, input prefixes, and control bandwidth. Never expose future tokens to the encoder. Split by complete conversation and repository, not by individual token. Evaluate Chinese and English, paraphrases, negation, quoted errors, repeated failures, recovery, idle periods and missing events.

Record timestamped public text deltas and tool events, with explicit consent and redaction. Do not record private reasoning. Teacher trajectories are proposals, not ground truth. Collect blinded pairwise preferences after a short tutorial; include a no-background control for distraction. Report latency p50/p95, CPU/GPU use, control total variation and second differences, and human preference separately. Do not reward smoothness alone: constant output is a degenerate baseline.

## Experiment status
P0: browser prototype committed, not browser-tested. P1: protocol only; no trained weights or measured results. Next: build deterministic replay and benchmark, then run frozen embedding baseline.
