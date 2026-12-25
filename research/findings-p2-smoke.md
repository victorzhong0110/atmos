# P2 controller smoke run — findings

Date: 2026-12-26. Scope: **synthetic smoke test only** on
`fixtures/p2_teacher_synthetic.json` (sha256
`47377bfd3b588c7b8efea231fad795ed1d78d306cfe0fc25a71e46bda688ab4a`).
Base controller code: `research/p2-controller` commit
`92ea39ae8c5003966bb4ff0f6e2bf34c955fc0b7`; execution branch
`research/p2-controller-exec`. No real agent traces, no human ratings, no
semantic validity claims.

## Environment

- macOS 26.6.2 arm64, Python 3.13.12, single CPU thread
  (`torch.set_num_threads(1)`), device CPU.
- torch 2.11.0, sentence-transformers 5.5.1, transformers 5.6.0.
- Frozen model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
  from the offline cache at `/Volumes/Aurora/agent-workspaces/hf-cache`
  (`HF_HOME=/Volumes/Aurora/agent-workspaces/hf-cache HF_HUB_OFFLINE=1`).
- Command actually run from repo root:

```bash
HF_HOME=/Volumes/Aurora/agent-workspaces/hf-cache HF_HUB_OFFLINE=1 \
python3 controllers/train.py --out results/p2_smoke.json
```

One timed run took 9.6 s wall time. Two full runs produced bit-identical
non-latency results; only latency numbers varied slightly.

## Failures found and fixed on the execution branch

1. **Import crash on the exact requested command.** Running
   `python3 controllers/train.py` aborted with `OMP: Error #15: Initializing
   libomp.dylib, but found libomp.dylib already initialized` (exit 134) because
   `import torch` preceded `from sentence_transformers import
   SentenceTransformer` in this environment. Reordering so
   `sentence_transformers` imports first fixes it without setting
   `KMP_DUPLICATE_LIB_OK=TRUE`. Verified `--help`, import, tests, and full run.
2. **Tail-window rewriting of short prefixes.** The original `prepare()`
   always ran `tokenizer.decode(tokenizer.encode(prefix)[-keep:])` even when
   the prefix fit within the window. On the fixture this changed the prefix
   text on 46/58 events (newlines became spaces), diverging from PR #1's
   `EmbeddingEncoder` policy. `tail_text()` now mirrors PR #1: use
   `tokenizer(..., add_special_tokens=False, truncation=False, verbose=False)`;
   return short prefixes unchanged; for long prefixes keep the newest tokens
   and shrink the decoded tail until re-encoding fits with no right
   truncation. Context accounting on the fixture: `keep_tokens=126`,
   `events=58`, `truncated_events=0`, `max_raw_tokens=83`.
3. **Missing requested experiment pieces.** The original code had no
   zero/hash/projection comparators, no matched-current-input/different-history
   probes, and measured only batched sequence-forward time per event. Added all
   three; the validation-selected checkpoint path was kept (lowest validation
   MAE; test never used for selection) and now also records `best_epoch`.
4. **Validation loop latency measurement.** `evaluate()` previously timed
   sequence forwards during every validation epoch and reported it as latency
   even though it is not single-event streaming latency. Metrics and timing
   are now separated; `sequence_forward_ms_per_event` is reported explicitly as
   a batched reference alongside `streaming_latency_ms`.

## Tests actually run

Opt-in test file `tests/test_p2_controller.py` (`ATMOS_TEST_CONTROLLER=1`),
6/6 pass:

- controller forward shape/bounds; streaming `step()` matches batched forward
  (`atol=1e-5`) for both MLP and GRU;
- GRU hidden state carried from another conversation changes predictions,
  while `hidden=None` reproduces a fresh run;
- causal prefix invariance: truncating future events or perturbing future
  text/kind/timestamps leaves earlier input features unchanged (exact/1e-6);
- tail-window parity: short prefixes unchanged, long prefixes keep newest
  tokens within `keep`, older history outside the window ignored, tails with
  different endings differ;
- elapsed feature values (`log1p`) and elapsed-off zero column, including the
  `p2-c10` 800/830 ms same-frame pair;
- probe current-input features match across history variants, and affine
  readout recovers a synthetic linear map.

Suite checks on the execution branch:

- `python3 -m unittest discover -s tests` -> 44 tests, 37 pass, 7 skipped
  (30 P1 + 8 P2 fixture + 6 controller tests; 1 embedding skip + 6 controller
  skips).
- `HF_HOME=... HF_HUB_OFFLINE=1 ATMOS_TEST_EMBEDDING=1 ATMOS_TEST_CONTROLLER=1
  python3 -m unittest discover -s tests` -> 44/44 pass (11.3 s).

## Setup and results

Model: 388 inputs (384 normalized tail embedding + log1p elapsed seconds +
3 event-kind one-hot; elapsed column zero when ablated) -> MLP 64 tanh ->
8 tanh, or GRU hidden 64 -> 8 tanh. Reset per conversation. Adam lr 0.003,
150 epochs full-batch, loss = mean over train conversations of
per-conversation MSE, checkpoint = lowest val MAE; test held out. Seeds
0, 1, 2.

Target scale (all splits): train mean |y| 0.1493 (std 0.1847, range
-0.38..0.42), val 0.1551 (std 0.1882, -0.40..0.42), test 0.1308
(std 0.1682, -0.40..0.40). Test target mean adjacent |Δ| is 0.1503.

Controller results (mean [min, max] over 3 seeds):

| model | elapsed | best epoch | train MAE | val MAE | test MAE | test pred var / target var | test pred scale / target scale | probe max diff | streaming p50 ms | streaming p95 ms | batched seq ms/event |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLP | on | 2.7 [1,4] | 0.1127 [0.0995,0.1303] | 0.1552 [0.1524,0.1603] | 0.1524 [0.1342,0.1707] | 0.102 | 0.462 | 0 | 0.0121 [0.0117,0.0128] | 0.0130 [0.0125,0.0137] | 0.0032 |
| MLP | off | 2.7 [1,4] | 0.1127 [0.0989,0.1324] | 0.1550 [0.1500,0.1609] | 0.1507 [0.1312,0.1691] | 0.094 | 0.455 | 0 | 0.0119 [0.0115,0.0122] | 0.0125 [0.0120,0.0129] | 0.0031 |
| GRU | on | 50.7 [2,95] | 0.0441 [0.0027,0.1172] | 0.1619 [0.1576,0.1645] | 0.1710 [0.1571,0.1801] | 0.217 | 0.607 | 0.0180 [0.0122,0.0243] | 0.0316 [0.0300,0.0333] | 0.0358 [0.0344,0.0368] | 0.0130 |
| GRU | off | 2.0 [1,3] | 0.1208 [0.1020,0.1386] | 0.1605 [0.1568,0.1645] | 0.1525 [0.1478,0.1597] | 0.112 | 0.468 | 0.0123 [0.0108,0.0148] | 0.0323 [0.0295,0.0338] | 0.0346 [0.0315,0.0364] | 0.0141 |

Comparators (calibrated only for hash/projection by ridge affine readout
fitted on train-split events; zero has no fit):

| comparator | train MAE | val MAE | test MAE | train pred/target scale | test pred/target scale | probe max diff |
| --- | --- | --- | --- | --- | --- | --- |
| zero | 0.1493 | 0.1551 | 0.1308 | 0 | 0 | 0 |
| hash (browser-parity) | 0.0855 | 0.3414 | 0.2813 | 0.841 | 1.798 | 0 |
| projection seed 0 | 0.0761 | 0.5417 | 0.7145 | 0.914 | 5.208 | 0 |
| projection seed 1 | 0.0630 | 0.4883 | 0.5049 | 0.933 | 3.620 | 0 |
| projection seed 2 | 0.0750 | 0.3576 | 0.3552 | 0.870 | 2.278 | 0 |

## What the smoke run shows

- The pipeline runs offline deterministically on CPU; optimization works
  (GRU on elapsed seeds 1/2 reaches train MAE 0.0124/0.0027), but **no learned
  controller or comparator beats the constant-zero baseline on held-out test
  MAE** (zero 0.1308; closest MLP elapsed-off seed 0 0.1312). Validation
  checkpointing picks epoch 1-4 for nearly all MLP/GRU-off runs; GRU elapsed
  seed 1/2 pick late epochs 55/95 but do worse on test (0.1801/0.1757).
- Predictions are under-responsive relative to target motion: test variation
  ratios 0.084–0.268 (MLP lower than GRU), prediction scale ratios 0.28–0.69
  for controllers. Hash/projection overfit train (0.06–0.09 MAE) and explode
  on val/test (0.28–0.71 MAE; prediction scale 1.8–5.2× target), showing that
  train-fit target-scale calibration does not transfer across splits on this
  tiny fixture.
- Elapsed-time ablation gives no consistent improvement: MLP on 0.1524 vs off
  0.1507; GRU on 0.1710 vs off 0.1525.
- Matched-current-input/different-history probes: both probe pairs share
  identical final input features (max abs diff 0 across all model/comparator
  records; enforced in code and tests). MLP, zero, hash and projection outputs
  differ by exactly 0; GRU outputs differ with max abs prediction difference
  0.0108–0.0243 across runs (mean 0.012–0.018), so recurrent state does retain
  some earlier history even when the current input features match. This shows
  memory is wired up, not that it helps.
- Latency (actual single-event streaming `step()` on test split, 22 events ×
  50 repeats = 1100 samples/run, single CPU thread): MLP p50 0.0115–0.0128 ms,
  p95 0.0120–0.0137 ms; GRU p50 0.0295–0.0338 ms, p95 0.0315–0.0368 ms.
  Batched sequence-forward per event is ~3–4× lower for both, as expected
  because it excludes per-call overhead; it is not the streaming latency.

## Explicitly NOT claimed (未宣称清单)

- No semantic validity, emotion recognition, visual quality, or preference
  claim from this synthetic fixture; no human ratings or real agent traces.
- No claim that MLP/GRU learned useful control: on held-out test MAE the
  constant-zero baseline wins.
- No claim that elapsed time helps; ablation is neutral-to-worse here.
- No claim that history probes demonstrate useful memory; they only show
  matched inputs can still yield different GRU outputs.
- No latency claim beyond this one CPU environment; timing is noisy, repeated
  runs vary at p95; no GPU, battery, or cross-host numbers.
- No claim beyond three seeds and the default 150 epochs; no hyperparameter
  or ridge tuning was done on test.
- No claim about real data or readiness to train on consented traces.

## Self-review notes

- Unit tests caught two implementation bugs before the final run:
  `fit_affine` needed flattening of per-conversation `[1,T,D]` features to 2D
  events; a test ridge value was too large for the synthetic recovery check.
- Probe construction asserts identical final input features at runtime; it
  raises rather than silently comparing different inputs.
- Checkpoint selection uses validation MAE only; affine readouts for hash and
  projection are fit on train-split events only; test metrics are computed
  after fixing the checkpoint/readout.
- Non-latency results from two complete reruns were identical; latency p50
  ranges were stable across reruns (MLP 0.0115–0.0122 ms, GRU 0.0295–0.0338 ms)
  while one p95 spike in an earlier run (0.166 ms) did not recur in the final
  runs.
