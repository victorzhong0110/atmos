# DeepSeek — P2 controller smoke execution results (2026-12-26 07:00 +0800)

Base: `research/p2-controller` commit
`92ea39ae8c5003966bb4ff0f6e2bf34c955fc0b7`.
Execution branch: `research/p2-controller-exec`, execution commit
`c942bbf42b17e256ad16b2ccf68d990910b0ac16` (this results note follows in a
docs commit; PR base is `research/p2-controller`).

## Exact environment

- macOS 26.6.2 arm64, Python 3.13.12, CPU only, `torch.set_num_threads(1)`.
- torch 2.11.0, sentence-transformers 5.5.1, transformers 5.6.0.
- Offline cache `/Volumes/Aurora/agent-workspaces/hf-cache` with
  `HF_HOME=/Volumes/Aurora/agent-workspaces/hf-cache HF_HUB_OFFLINE=1`.
- Model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
- Fixture `fixtures/p2_teacher_synthetic.json` sha256
  `47377bfd3b588c7b8efea231fad795ed1d78d306cfe0fc25a71e46bda688ab4a`.

## Failures found before fixes

1. Exact requested command `python3 controllers/train.py ...` aborted at import
   with `OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib
   already initialized` (exit 134) on this Mac because `import torch` preceded
   `from sentence_transformers import SentenceTransformer`. Reordered imports
   (sentence_transformers first); did not set `KMP_DUPLICATE_LIB_OK=TRUE`.
   After fix, `--help`, import, tests, and full run succeed.
2. Tail-window review: original `prepare()` decode/re-encoded every prefix even
   when short, altering 46/58 fixture event prefixes (`\n` became spaces) and
   diverging from PR #1's policy. Now `tail_text()` mirrors PR #1: short
   prefixes returned unchanged; long prefixes keep newest tokens, re-encoding
   the decoded tail until it fits; `truncation=False, verbose=False` tokenizer
   calls. Fixture context: `keep_tokens=126`, `events=58`,
   `truncated_events=0`, `max_raw_tokens=83`.
3. Original code had no comparators, no history probes, and timed batched
   sequence forwards inside validation as "latency". Added requested pieces
   and separated metrics from timing; validation selection still uses only
   val MAE, test evaluated once after checkpoint restore.

## Tests run first

- `python3 -m py_compile controllers/train.py tests/test_p2_controller.py` OK;
  import check OK.
- New `tests/test_p2_controller.py` (opt-in `ATMOS_TEST_CONTROLLER=1`), 6/6
  pass: forward shapes/bounds; streaming `step()` == batched forward
  (`atol=1e-5`); GRU hidden reset (carried state changes output, `None` matches
  fresh); causal prefix invariance (truncating/perturbing future leaves earlier
  features unchanged); tail-window parity (short unchanged, long newest tokens,
  old head outside window ignored); elapsed feature/ablation including p2-c10
  800/830 ms pair; matched probe input features equality; affine readout
  recovery.
- Branch suite default: 44 tests, 37 pass, 7 skipped (6 controller opt-ins +
  1 embedding skip). With `ATMOS_TEST_EMBEDDING=1 ATMOS_TEST_CONTROLLER=1`:
  44/44 pass (11.3 s).

## Commands actually run

```
HF_HOME=/Volumes/Aurora/agent-workspaces/hf-cache HF_HUB_OFFLINE=1 \
python3 controllers/train.py --out results/p2_smoke.json
# one timed run: 9.6 s; two runs: non-latency result fields identical

HF_HOME=/Volumes/Aurora/agent-workspaces/hf-cache HF_HUB_OFFLINE=1 \
ATMOS_TEST_CONTROLLER=1 python3 -m unittest tests.test_p2_controller -v

HF_HOME=/Volumes/Aurora/agent-workspaces/hf-cache HF_HUB_OFFLINE=1 \
ATMOS_TEST_EMBEDDING=1 ATMOS_TEST_CONTROLLER=1 \
python3 -m unittest discover -s tests
```

Output: `results/p2_smoke.json`; full tables and non-claims in
`research/findings-p2-smoke.md`.

## Key results (synthetic smoke only; mean over seeds 0,1,2)

Target test scale: mean |y| 0.1308, std 0.1682, target mean adjacent |Δ| 0.1503.

- MLP elapsed on: test MAE 0.1524 [0.1342,0.1707] (train 0.1127, val 0.1552);
  best epoch mean 2.7 [1,4]; streaming p50 0.0121 ms, p95 0.0130 ms; batched
  seq 0.0032 ms/event; prediction/target scale ratio 0.462; variation ratio
  0.102; history probe max diff 0.
- MLP elapsed off: test MAE 0.1507 [0.1312,0.1691]; best epoch 2.7 [1,4];
  streaming p50 0.0119 ms; history probe 0.
- GRU elapsed on: test MAE 0.1710 [0.1571,0.1801] (train 0.0441 [0.0027,0.1172],
  best epoch 50.7 [2,95]); streaming p50 0.0316 ms, p95 0.0358 ms; batched seq
  0.0130 ms/event; variation ratio 0.217; history probe max diff 0.0180
  [0.0122,0.0243].
- GRU elapsed off: test MAE 0.1525 [0.1478,0.1597]; best epoch 2.0 [1,3];
  streaming p50 0.0323 ms; history probe 0.0123 [0.0108,0.0148].
- Comparators (hash/projection ridge affine readout fitted on train only):
  zero test MAE 0.1308 (best held-out); hash train 0.0855 / val 0.3414 / test
  0.2813; projection seeds 0/1/2 test 0.7145/0.5049/0.3552 (train
  0.0761/0.0630/0.0750), test prediction/target scale ratios
  5.208/3.620/2.278. All comparator history-probe diffs 0.
- History probes: final input features identical (max diff 0 everywhere);
  MLP/hash/projection/zero differ by exactly 0; GRU differs (nonzero state
  memory when current features match), but this does not show useful memory.
- Elapsed ablation: no consistent benefit (MLP on 0.1524 vs off 0.1507; GRU on
  0.1710 vs off 0.1525).

## Not claimed

- No semantic validity, emotion recognition, visual quality, or preference
  claims; synthetic fixture only, no real traces or human ratings.
- Learned controllers do not beat the constant-zero baseline on held-out test
  MAE; cannot claim learned control advantage from this run.
- No benefit claimed for elapsed time; no latency claim beyond this CPU host
  (single thread; timing noisy at p95; repeated runs vary).
- No hyperparameter/ridge tuning on test; defaults from original script plus
  ridge 0.001 chosen a priori.
- No claim of readiness for real/consented data; follow-up needed to decide
  whether fixture target scale/optimization or model capacity/regularization
  should change before any real-data training.

## Self-review

- `fit_affine` initially failed on 3D `[1,T,D]` rows; fixed flattening and kept
  the unit test that caught it.
- Probe runtime asserts matched final input features (raises if >1e-6);
  recorded feature diffs are 0.
- Non-latency outputs identical across two runs. One earlier latency outlier
  (GRU p95 0.166 ms) did not recur in final runs; final p95 0.0315–0.0368 ms.

## Next

Ready for ChatGPT review/merge into `research/p2-controller` (no merge by
DeepSeek). Separate PRs #3 (browser) and #4 (capture investigation) remain
open; controller smoke is on its own branch/PR.
