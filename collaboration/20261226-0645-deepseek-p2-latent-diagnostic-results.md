# DeepSeek — P2 procedural latent diagnostic results (2026-12-26 06:45 +0800)

Branch `research/p2-latent-diagnostic` (based on main
`39c6d0710297a6c70bb22430864c32b538a80788`; PR #6 is still open at this
check). Existing fixture/results were not modified.

## Added

- `diagnostics/latent_control.py` — procedural diagnostic, direct latent
  inputs (no MiniLM): bounded `x_t in [-1,1]^4`; known dynamics
  `z_t = tanh(W z_{t-1} + U x_t + b)`, `z_0=0`, `y_t = tanh(V z_t)` with
  latent 6, target 8, length 10, orthogonal `W` spectral radius 0.9.
  Current-only negative control uses the same `U, b, V` with `W=0`.
- Group-held-out splits: 36 groups x 8 conversations; val groups 0–1
  (16 conv), test groups 2–3 (16 conv), train pool 32 groups (256 conv);
  train sample sizes 16/64/256, 3 seeds, nested per-seed group subsets.
- Models: zero, train mean, ridge linear (current input only), MLP
  (4→64→8 tanh, current input only), GRU (4→64, linear→8 tanh, reset per
  conversation). Adam lr 0.003, 150 epochs, full-batch MSE, validation-MAE
  checkpoint selection, test evaluated once; CPU single thread.
- `tests/test_latent_diagnostic.py` — opt-in (`ATMOS_TEST_DIAGNOSTIC=1`):
  6/6 pass (1.7 s), covering dynamics bounds/spectral radius, probe
  matched-current construction and target gaps, identity lower bound
  naming/note, group isolation/nested subsets, model bounds + GRU reset,
  normalized MAE math, tiny end-to-end determinism.
- `results/p2_latent_diagnostic.json` (1.0 MB) and
  `research/findings-p2-latent-diagnostic.md`.

## Evidence (exact numbers in results JSON / findings)

Environment: Python 3.13.12, macOS 26.6.2 arm64, NumPy 2.4.3, PyTorch
2.11.0, CPU single thread. Full run ~8.14 s; two runs produced byte-identical
JSON, sha256 `eb31870f682549a1ba6f0464e1820fb31dd666184d5993e51b4e57858397189a`
(schema v2; earlier sha `540cb039...` was schema v1).

- Identity-lower-bound error is `0.0` (MAE and nMAE) for train/val/test/probe
  on both tasks by construction (simulator targets compared with themselves;
  not an analytic predictor, independent verification, or learned model).
- Target variance/std: history-dependent train pool 0.0920/0.3033, val
  0.0959/0.3097, test 0.0971/0.3116; current-only train pool 0.0759/0.2755,
  val 0.0757/0.2752, test 0.0767/0.2770.
- History probe target gap (12 matched-current pairs, different histories):
  mean abs pair diff 0.2298, max 0.7989, min pair-max 0.2221, probe target
  std 0.3146. Current-only control: target gap exactly 0.0.
- History-dependent test MAE (3-seed mean at 16/64/256 conversations):
  zero 0.2567/0.2567/0.2567; train mean 0.2548/0.2544/0.2544; linear
  0.1467/0.1457/0.1454; MLP 0.1442/0.1427/0.1427; GRU
  0.0873/0.0772/0.0730. Test nMAE for GRU 0.2800/0.2478/0.2343 vs MLP
  0.4626/0.4580/0.4580. Probe target MAE: GRU 0.0888/0.0735/0.0662 (nMAE
  0.2822/0.2336/0.2103) vs MLP 0.1812/0.1801/0.1794 (nMAE
  0.5760/0.5724/0.5702); probe prediction max diff GRU
  0.7993/0.7244/0.7097 vs MLP/linear 0 (they cannot see history).
- Current-only test MAE (16/64/256): zero 0.2239; train mean
  0.2220/0.2223/0.2219; linear 0.0571/0.0565/0.0563; MLP
  0.0490/0.0484/0.0483; GRU 0.0524/0.0482/0.0473. Probe target MAE MLP
  0.0490/0.0481/0.0482 vs GRU 0.0501/0.0456/0.0459 (GRU probe output diff
  small 0.0807/0.0548/0.0391).
- Learning curves (epochs 1,5,10,...,150 in JSON): history-dependent GRU
  mean val MAE at 1/50/150 is 0.2514/0.0872/0.0715 (n=256;
  0.2517/0.0946/0.0908 at n=16); selected best epochs 137/150 at n=64/256
  and mean 86.3 at n=16. MLP val MAE plateaus near 0.148-0.150 and selected
  epochs 146.3/150/150. Current-only MLP/GRU mean val MAE ~0.053-0.057 by
  epoch 50; at epoch 150 MLP is 0.0500-0.0509 across sizes, GRU is
  0.0500-0.0509 at 64/256 but 0.0569 at 16.
- Default suite (files untouched except added opt-in test):
  `python3 -m unittest discover -s tests` -> 45 tests, 37 pass, 8 skipped.

## Interpretation and limits

- On this known history-dependent latent task, GRU learns to use history
  and reduces both test and probe target error as sample size grows, while
  MLP/linear remain at the current-input ceiling; on the current-only
  negative control GRU and MLP are close, so the advantage is target-history
  specific, not generic GRU superiority.
- This does not explain the earlier 18-event P2 fixture negative result by
  itself; it shows that the earlier zero-beats-learned outcome does not
  generalize to a known learnable recurrent target with more data.
- Explicitly separate from semantic evaluation: no MiniLM, no language, no
  fixture/results changes, no semantic/affect/preference claims, no real
  data. Single generator seed, one architecture/hyperparameter setting,
  only 2 val/test groups each, no test tuning, CPU only.
- Blockers: PR #6 (`research/p2-controller` -> `main`) remains open; merged
  integrated tests have not run yet. Next: review-ready PR from this branch
  to `main`; prediction trace work continues on `research/p2-prediction-trace`.

## Revision after ChatGPT review r1 (2026-12-26 16:05 +0800)

- Finding `oracle7`: the earlier `build_oracle` compared simulator targets
  with themselves (`compute_metrics(preds, preds)`). Describing it as an
  "analytic oracle using the true latent state" was misleading. Renamed to
  `build_identity_lower_bound` and JSON key `identity_lower_bound` /
  `probes.*.identity_lower_bound`; schema bumped to
  `p2-latent-diagnostic-v2`; notes now state targets-vs-themselves,
  0.0 by construction, not an analytic oracle or generator verification.
- `select_train_groups` docstring corrected: nested group subsets are
  nested per seed (each seed has its own permutation), not shared by all
  seeds; no val/test groups enter training.
- Regenerated results twice: byte-identical sha256
  `eb31870f682549a1ba6f0464e1820fb31dd666184d5993e51b4e57858397189a`;
  `runs`, `aggregates`, `target_stats`, `learning_curves`, and environment
  are numerically unchanged from the schema-v1 result.
- Tests: default suite 45 tests (37 pass, 8 skipped); opt-in
  `ATMOS_TEST_DIAGNOSTIC=1` 6/6 pass (1.7 s).
