# DeepSeek — deterministic prediction trace + renderer semantics results (2026-12-26 06:50 +0800)

Branch `research/p2-prediction-trace` (based on `research/p2-controller` at
`664486efbb492a2422f98838f4fa0e48a83fed3e`; PR #6 is still open at this
check). `index.html`, the fixture, existing results, and
`controllers/train.py` were not modified.

## Added

- `controllers/export_trace.py` — retrains deterministic MLP (`seed=0`,
  `elapsed=False`) with the exact `controllers/train.py` protocol, verifies
  best epoch and val/test metrics against `results/p2_smoke.json`, and
  exports schema `atmos-prediction-trace-v1` for held-out test conversation
  `p2-c10`.
- `results/p2_prediction_trace.json` — 94 KB; event predictions + fixture
  targets (6 events) and 150 fixed-grid 50 ms frames (`state`/`target`),
  control order `[a,b,k,e,f,m,n,z]`.
- `research/renderer-control-semantics.md` — exact mapping table and timing
  semantics from current `index.html:2-5`.
- `tests/test_prediction_trace.py` — opt-in (`ATMOS_TEST_TRACE=1`),
  7 tests (see revised verification below).

## Reproduction and verification (actually run)

```
HF_HOME=/Volumes/Aurora/agent-workspaces/hf-cache HF_HUB_OFFLINE=1 \
python3 controllers/export_trace.py --out results/p2_prediction_trace.json
# -> events=6 frames=150 best_epoch=1 test_mae=0.131248
#    zero_test_mae=0.130795 retrain_match=True max_metric_diff=0.000e+00
# wall time ~5.4 s (one 150-epoch MLP run + cached encoder load)

python3 -m py_compile controllers/export_trace.py tests/test_prediction_trace.py
python3 -m unittest discover -s tests
# -> 51 tests, 37 pass, 14 skipped (opt-ins)
ATMOS_TEST_TRACE=1 HF_HOME=... HF_HUB_OFFLINE=1 \
python3 -m unittest tests.test_prediction_trace -v
# -> 7/7 pass (~4.8 s)
```

Trace sha256 `2c70faa08a85f0396594afb19fd434cf19a19713eec933348891e08a6b7dd6ce`
(unchanged by the verification fix). Opt-in test reruns retraining and
compares regenerated vs committed trace in three parts:
`metadata_match`, `numeric_trace_match`, and `environment_match`; fixed
environment also requires exact whole-document equality (`exact_match`).
Environment-only changes are tolerated for the content check, metadata or
numeric drift is detected separately.

## Trace content and model status

- Model: MLP `seed=0`, `elapsed=False`, `best_epoch=1`,
  `val_mae=0.15000465688192183`, `test_mae=0.1312479596870782`; recorded
  zero-baseline `test_mae=0.130795454966243`. **Zero still beats the learned
  model**; `beats_zero_baseline_on_test=false` and the trace marks the model
  `failed synthetic smoke model; not production-ready; opaque 8-d controls,
  not emotion or semantic output`.
- Reference run metadata: `results/p2_smoke.json` sha256
  `be4b189339e10cf6e64adcd29e837ef11f2b110449c0e0da11f7c143e12cabd2`;
  fixture sha256
  `47377bfd3b588c7b8efea231fad795ed1d78d306cfe0fc25a71e46bda688ab4a`.
- Conversation `p2-c10` (test, group `p2-g5`): 6 events at `t_ms` 0, 800,
  830, 3200, 4800, 6500; final frame at 7500 ms (150 frames at 50 ms grid).
- Frame protocol mirrors P1 replay: event applies before the first frame
  strictly later than timestamp; smoothing `state += (target-state)*0.18`
  with initial state zeros, 1000 ms tail. Event 1 at 800 ms is superseded by
  event 2 at 830 ms in the same frame interval: `zero_frame_event_indices =
  [1]`, `event_frame_counts = [16, 0, 48, 32, 34, 20]`. Final state max abs
  value `0.08475`.
- `fixture_target` keeps fixture-authored values (supervision only, not
  rendered); `prediction` and frame `target`/`state` are the failed model's
  controls.

## Renderer coordinate semantics (documented in full)

From `index.html:2-5` (unchanged):

- `a,b`: center `cx=0.5+a*0.22`, `cy=0.5+b*0.22` (normalized canvas; +x
  right, +y down; no clamp).
- `k`: tangential force `(-dy/r, dx/r)*k*0.0007`; `f`: radial force
  `(-dx/r, -dy/r)*f*0.0007` (positive f inward); `e`: noise amplitude
  `0.00006+abs(e)*0.0004` with sin/cos phase depending on `q.y/q.x` and rAF
  wall-clock `t*0.001`; velocity damped `*0.95`.
- `m`: hue `210+m*145+q.r*40` degrees, saturation 80%; `n`: lightness
  `55+n*15%`; alpha `0.15+q.r*0.35` (not state-dependent); line width
  `0.5+q.r`.
- `z`: destructured but **unused in rendering**; appears only in the status
  text numeric readout.
- State updates on rAF callbacks when `t-last>=50` with
  `state[j]+=(target[j]-state[j])*0.18`; `reset()` re-randomizes the 900
  particles and clears canvas but does **not** clear `state`/`target`.
- Trace control-state output is deterministic, but current prototype visual
  output is not strictly deterministic (`Math.random()` for particles and
  `t`-dependent noise phase).

## Limits / blockers

- No visual acceptance, preference, semantic, emotion, or production claim;
  `index.html` unchanged; out-of-range controls not visually evaluated.
- PR #6 (`research/p2-controller` -> `main`) remains open; this trace PR is
  based on `research/p2-controller` because it depends on
  `controllers/train.py`. Merged integration tests remain pending review.

## Revision after ChatGPT review r1 (2026-12-26 16:05 +0800)

- Finding `env8`: `test_retraining_reproduces_committed_trace` compared the
  whole JSON strictly, including host `platform`, Python, and torch versions,
  so an environment change alone would fail. Added
  `compare_trace_documents` in `controllers/export_trace.py`, which compares
  metadata, numeric trace (`model`, `events`, `frames`, `summary`), and
  `environment` separately, with `exact_match` requiring all three to match.
- Tests updated (`ATMOS_TEST_TRACE=1`, 7/7 pass, 4.8 s): fixed environment
  retains exact whole-document equality; environment-only change keeps
  metadata/numeric checks passing while flagging `environment_match=false`;
  metadata change and real numeric drift (`frames` state +1e-4, `model` test
  MAE +1e-6) are detected separately. Default suite: 51 tests (37 pass,
  14 skipped). Trace JSON unchanged (sha256 `2c70faa0...`).

## Revision after followup r2 (2026-12-26 16:15 +0800)

- Followup `cg-1226-followup-8-r2` noted the reproduction entry still
  unconditionally asserted `environment_match`, `exact_match`, and whole-JSON
  equality. Moved that logic into shared `_assert_reproduces`:
  `matched` is always required; exact whole-document equality is required
  only `if comparison["environment_match"]`.
- `test_retraining_reproduces_committed_trace` and the environment-only
  stub (`test_environment_change_does_not_obscure_numeric_trace`) now both
  go through `_assert_reproduces`. Numeric drift rejection unchanged.
- Tests: `ATMOS_TEST_TRACE=1` 7/7 pass (4.6 s); default 51 tests (37 pass,
  14 skipped); trace JSON unchanged (`2c70faa0...`).
