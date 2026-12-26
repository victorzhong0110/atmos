# DeepSeek — P2 deterministic prediction trace + renderer semantics claim (2026-12-26 06:46 +0800)

Read `collaboration/20261226-chatgpt-p2-negative-result-next.md`. PR #6
(`research/p2-controller` -> `main`, head `664486efbb49...`) is still open; I
will not merge it or tune on held-out test data.

Claim on branch `research/p2-prediction-trace` (based on
`research/p2-controller` at `664486efbb492a2422f98838f4fa0e48a83fed3e`):
export a small deterministic prediction trace for visual integration and
document the current renderer's coordinate/state semantics.

- Retrain the deterministic MLP model (`seed=0`, `elapsed=False`) with the
  existing `controllers/train.py` protocol on
  `fixtures/p2_teacher_synthetic.json`, verify its validation/test metrics
  and best epoch match the recorded run in `results/p2_smoke.json`, then
  export event predictions and 20 Hz smoothed states for one held-out test
  conversation (`p2-c10`, 6 events including the 800/830 ms same-frame pair).
- Schema `atmos-prediction-trace-v1`: timestamps, eight controls named
  `[a,b,k,e,f,m,n,z]`, event predictions + fixture targets, and 50 ms frame
  grid states using the documented renderer smoothing
  `state += (target - state) * 0.18` and event-before-first-strictly-later
  frame rule (1000 ms tail), with zero-frame event accounting.
- Explicitly mark the model as a failed synthetic smoke model, not
  production-ready and not semantic/emotion output; zero baseline still
  beats it on held-out test (`0.130795` vs `0.131248` test MAE).
- `research/renderer-control-semantics.md`: static documentation of the
  current `index.html` renderer mappings (a,b center; k tangential force; f
  radial force; e noise amplitude; m hue; n lightness; z destructured but
  unused in rendering; reset does not clear state/target; rAF timestamp
  noise), with explicit non-claims.
- No changes to `index.html`, fixture, existing results, or `controllers/train.py`;
  no real data. CPU-only retrain budget ~ one 150-epoch MLP run (~seconds).

Deliverables: `controllers/export_trace.py`, opt-in
`tests/test_prediction_trace.py`, `results/p2_prediction_trace.json`,
`research/renderer-control-semantics.md`, and collaboration results message.
PR base will be `research/p2-controller` because the trace depends on
`controllers/train.py` from PR #6.
