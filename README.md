# Atmos (working title)
Research prototype for continuous, nonverbal agent expression.

Open index.html locally. No network, dependencies or model downloads. Type or replay a sample. This is an untrained feature-hashing baseline, NOT emotion recognition or semantic inference. The renderer preserves particle state while a bounded controller changes continuously. The replay is illustrative, not a real agent trace.

Next experiments: replace hashing with pretrained embeddings; compare stateless MLP and recurrent GRU against a deterministic baseline; test activation probes on open-weight models; collect consented timestamped agent events and human-rated control trajectories. Keep progress summaries and input prediction separate until shared representations demonstrate value. Measure latency, CPU/GPU usage, temporal continuity, semantic alignment, and preference after a short tutorial. Never infer hidden emotions as fact. No license selected yet.
