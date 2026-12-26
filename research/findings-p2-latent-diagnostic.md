# P2 — procedural latent control diagnostic (2026-12-26)

This is a separate procedural diagnostic of controller optimization, sample
size, and memory capacity. It does **not** use MiniLM, the hand-authored P2
teacher fixture, P1 evaluation probes, language, or real user data, and it
makes no semantic, affective, preference, or production claims. Existing
fixture and results are untouched.

## Protocol

- Direct bounded continuous latent inputs `x_t in [-1, 1]^4`, no text.
- Known deterministic dynamics:
  `z_t = tanh(W z_{t-1} + U x_t + b)`, `z_0 = 0`, `y_t = tanh(V z_t)`,
  with latent dimension 6, target dimension 8, sequence length 10, target
  range bounded by tanh. `W` is orthogonal scaled to spectral radius 0.9;
  `U` scale 0.9, `b` scale 0.15, `V` scale 0.3.
- Current-only negative control: the same `U, b, V` with `W = 0`, so
  `y_t = tanh(V tanh(U x_t + b))`; recurrence is unnecessary for this task.
- 36 groups x 8 conversations = 288 conversations. Fixed group split:
  val groups 0–1 (16 conversations), test groups 2–3 (16 conversations),
  train pool groups 4–35 (32 groups, 256 conversations). Group-held-out
  isolation is checked; val/test groups never enter training.
- Sample sizes 16/64/256 train conversations; 3 seeds (0, 1, 2). Each seed
  draws a permutation of the 32 train-pool groups, and the first 2/8/32
  groups give nested 16/64/256 subsets for that seed; seeds also initialize
  neural models. Deterministic baselines (zero, train mean, linear) are
  fitted per selected subset and reported per seed.
- Models:
  - `zero`: constant zero;
  - `train_mean`: constant per-dimension mean of selected train targets;
  - `linear`: ridge affine readout on the current input only
    (`ridge = 1e-3`), fitted on selected train events;
  - `mlp`: current input only, `4 -> 64 -> 8` with tanh activations;
  - `gru`: `GRU(input_dim=4, hidden_dim=64, batch_first=True)` followed by
    linear `64 -> 8` and tanh; hidden state resets per conversation.
- Training for MLP/GRU: Adam `lr = 0.003`, 150 epochs, full-batch MSE over
  selected train events, single CPU thread. Checkpoint selected by lowest
  validation MAE only; test evaluated once after selection. Learning curves
  record train/val MAE after epochs 1, 5, 10, ..., 150 (mean and std over
  seeds in `learning_curves`, plus per-run curves in `runs`).
- Metrics are elementwise MAE over all targets; `normalized_mae = MAE /
  population target std` of the same split. Target variance, MAE, normalized
  MAE, and learning curves are reported for both tasks.
- History probes: 12 fixed pairs of length-9 random histories with an
  identical final input `x*` (asserted equal). Targets are known from the
  simulator. We report the known target gap between paired endpoints **and**
  each model's error against those known probe targets (MAE/nMAE), not only
  output differences.
- Identity lower bound (previously mislabelled "oracle"): simulator targets
  compared with themselves (`preds == y`). Its error is `0.0` in every split
  and probe by construction. It is **not** an analytic predictor, **not** an
  independent verification of the generator, and **not** a learned model.
- Environment and reproducibility: Python 3.13.12, macOS 26.6.2 arm64,
  NumPy 2.4.3, PyTorch 2.11.0, CPU, one thread. Full run takes about 8.14 s.
  Two runs produced byte-identical JSON (sha256
  `eb31870f682549a1ba6f0464e1820fb31dd666184d5993e51b4e57858397189a`);
  schema is `p2-latent-diagnostic-v2` (`oracle` key renamed to
  `identity_lower_bound`). All numeric results (`runs`, `aggregates`,
  `target_stats`, `learning_curves`) are unchanged from the earlier run.

Reproduce:

```bash
ATMOS_TEST_DIAGNOSTIC=1 python3 -m unittest tests.test_latent_diagnostic -v
python3 diagnostics/latent_control.py --out results/p2_latent_diagnostic.json
```

## Target scale and identity lower bound

| Task | Split | Mean abs | Variance | Std | Min | Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| history_dependent | train pool | 0.2479 | 0.0920 | 0.3033 | -0.7971 | 0.7714 |
| history_dependent | val | 0.2527 | 0.0959 | 0.3097 | -0.7331 | 0.7011 |
| history_dependent | test | 0.2567 | 0.0971 | 0.3116 | -0.7698 | 0.7121 |
| current_only | train pool | 0.2227 | 0.0759 | 0.2755 | -0.7539 | 0.6768 |
| current_only | val | 0.2224 | 0.0757 | 0.2752 | -0.7306 | 0.6534 |
| current_only | test | 0.2239 | 0.0767 | 0.2770 | -0.7390 | 0.6111 |

Identity-lower-bound MAE and normalized MAE are `0.0` for
train/val/test/probe on both tasks (targets compared with themselves; not an
independent predictor).

## Test results (3-seed mean [min, max])

### History-dependent targets

| Train conv. | Model | Test MAE | Test nMAE | Probe target MAE | Probe nMAE | Probe pred. max diff |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | zero | 0.2567 [0.2567, 0.2567] | 0.8238 | 0.2671 | 0.8491 | 0.0000 |
| 16 | train_mean | 0.2548 [0.2541, 0.2555] | 0.8178 | 0.2697 | 0.8575 | 0.0000 |
| 16 | linear | 0.1467 [0.1461, 0.1472] | 0.4708 | 0.1826 | 0.5803 | 0.0000 |
| 16 | mlp | 0.1442 [0.1434, 0.1453] | 0.4626 | 0.1812 | 0.5760 | 0.0000 |
| 16 | gru | 0.0873 [0.0845, 0.0907] | 0.2800 | 0.0888 | 0.2822 | 0.7993 |
| 64 | zero | 0.2567 [0.2567, 0.2567] | 0.8238 | 0.2671 | 0.8491 | 0.0000 |
| 64 | train_mean | 0.2544 [0.2541, 0.2548] | 0.8165 | 0.2709 | 0.8611 | 0.0000 |
| 64 | linear | 0.1457 [0.1452, 0.1465] | 0.4677 | 0.1813 | 0.5763 | 0.0000 |
| 64 | mlp | 0.1427 [0.1424, 0.1432] | 0.4580 | 0.1801 | 0.5724 | 0.0000 |
| 64 | gru | 0.0772 [0.0753, 0.0784] | 0.2478 | 0.0735 | 0.2336 | 0.7244 |
| 256 | zero | 0.2567 [0.2567, 0.2567] | 0.8238 | 0.2671 | 0.8491 | 0.0000 |
| 256 | train_mean | 0.2544 [0.2544, 0.2544] | 0.8163 | 0.2697 | 0.8572 | 0.0000 |
| 256 | linear | 0.1454 [0.1454, 0.1454] | 0.4666 | 0.1806 | 0.5742 | 0.0000 |
| 256 | mlp | 0.1427 [0.1426, 0.1428] | 0.4580 | 0.1794 | 0.5702 | 0.0000 |
| 256 | gru | 0.0730 [0.0725, 0.0736] | 0.2343 | 0.0662 | 0.2103 | 0.7097 |

Probe target gap for history-dependent pairs: mean abs pair difference
`0.2298`, max `0.7989`, minimum pair-max `0.2221`; probe endpoint target std
`0.3146`. MLP and linear produce zero output difference on matched-current
pairs because they cannot see the history; their probe target errors stay at
the current-input ceiling. GRU uses the history (output difference ~0.71–0.80)
and its probe target error drops from `0.0888` to `0.0662` as train
conversations grow from 16 to 256.

### Current-only negative control

| Train conv. | Model | Test MAE | Test nMAE | Probe target MAE | Probe nMAE | Probe pred. max diff |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | zero | 0.2239 [0.2239, 0.2239] | 0.8083 | 0.2395 | 0.8400 | 0.0000 |
| 16 | train_mean | 0.2220 [0.2213, 0.2231] | 0.8014 | 0.2350 | 0.8243 | 0.0000 |
| 16 | linear | 0.0571 [0.0566, 0.0578] | 0.2060 | 0.0558 | 0.1958 | 0.0000 |
| 16 | mlp | 0.0490 [0.0483, 0.0502] | 0.1769 | 0.0490 | 0.1720 | 0.0000 |
| 16 | gru | 0.0524 [0.0512, 0.0532] | 0.1891 | 0.0501 | 0.1759 | 0.0807 |
| 64 | zero | 0.2239 [0.2239, 0.2239] | 0.8083 | 0.2395 | 0.8400 | 0.0000 |
| 64 | train_mean | 0.2223 [0.2221, 0.2225] | 0.8024 | 0.2346 | 0.8230 | 0.0000 |
| 64 | linear | 0.0565 [0.0563, 0.0568] | 0.2040 | 0.0546 | 0.1914 | 0.0000 |
| 64 | mlp | 0.0484 [0.0477, 0.0491] | 0.1746 | 0.0481 | 0.1686 | 0.0000 |
| 64 | gru | 0.0482 [0.0478, 0.0485] | 0.1738 | 0.0456 | 0.1601 | 0.0548 |
| 256 | zero | 0.2239 [0.2239, 0.2239] | 0.8083 | 0.2395 | 0.8400 | 0.0000 |
| 256 | train_mean | 0.2219 [0.2219, 0.2219] | 0.8010 | 0.2343 | 0.8218 | 0.0000 |
| 256 | linear | 0.0563 [0.0563, 0.0563] | 0.2033 | 0.0546 | 0.1916 | 0.0000 |
| 256 | mlp | 0.0483 [0.0476, 0.0491] | 0.1744 | 0.0482 | 0.1690 | 0.0000 |
| 256 | gru | 0.0473 [0.0471, 0.0475] | 0.1707 | 0.0459 | 0.1610 | 0.0391 |

Current-only probe target gap is `0.0` (matched current input gives identical
known targets). MLP and linear have zero output difference; GRU has a small
history-dependent perturbation (max diff `0.0391`–`0.0807`) but reaches
similar accuracy to MLP (`0.0473` vs `0.0483` at 256 conversations), as
expected when recurrence is unnecessary. At 16 conversations GRU is slightly
worse than MLP (`0.0524` vs `0.0490`).

## Learning curves

Curves are stored per seed and aggregated in `results/p2_latent_diagnostic.json`
(`learning_curves`, epochs 1, 5, 10, ..., 150).

- History-dependent MLP: mean train/val MAE at epoch 1 is `0.2936/0.2980`
  (256 conversations) and at epoch 150 is `0.1444/0.1478`; validation
  selection lands at epoch 146.3/150.0/150.0 for 16/64/256 conversations.
  It converges near the current-input ceiling (~0.143 test MAE) and does not
  recover the history-dependent component.
- History-dependent GRU: mean val MAE at epoch 1/50/150 is
  `0.2514/0.0872/0.0715` at 256 conversations (`0.2517/0.0946/0.0908` at 16;
  `0.2514/0.0873/0.0757` at 64), with mean selected epochs
  86.3/137.0/150.0. Train MAE at epoch 150 is `0.0415` (16), `0.0609` (64),
  `0.0670` (256); validation still improves slightly at the end for 256, so
  this run does not establish full convergence.
- Current-only MLP/GRU: mean val MAE reaches ~`0.053–0.057` by epoch 50.
  At epoch 150, MLP is `0.0500–0.0509` across sample sizes, and GRU is
  `0.0500–0.0509` at 64/256 conversations but remains ~`0.0569` at 16
  conversations. Both are near the linear baseline (`0.0563–0.0571` test
  MAE) and clearly below zero (`0.2239`). Sample size affects early speed
  more than final error here.

## What this diagnostic separates

- **Optimization vs memory**: with identical budgets and current features,
  MLP cannot beat the linear/current-only ceiling on history-dependent
  targets, while GRU learns to use history (test nMAE `0.234` vs `0.458` at
  256 conversations; probe target MAE `0.066` vs `0.179`). This is not a
  generic GRU advantage: on the current-only control GRU and MLP are close.
- **Sample scarcity**: GRU error improves monotonically with 16 -> 64 -> 256
  conversations on both test and probe targets; MLP gains almost nothing
  beyond 16 conversations because its limit is information, not sample count.
- **Arbitrary / semantic teacher targets are a separate issue**: the earlier
  P2 synthetic smoke result (zero test MAE 0.1308 beating learned MLP/GRU on
  the 18-event fixture) is not reproduced as an inherent controller failure
  on this known history-dependent latent task. This diagnostic does not
  explain that fixture result by itself; it shows that the neural GRU can
  learn a known causal history-dependent target when such history exists and
  sample count increases.
- **History-probe target error**: because matched-current pairs have known
  targets with a large gap (mean `0.2298`, max `0.7989`), a model that ignores
  history must incur target error; GRU reduces this error with sample size,
  while MLP/linear cannot (probe target MAE `0.1794` vs GRU `0.0662` at 256).

## Non-claims and limits

- Not semantic, affective, preference, or production evidence; direct
  latent inputs, not language or MiniLM.
- Not numerically comparable to the P2 teacher fixture; different inputs,
  target generator, and split sizes. The fixture and existing results were
  not modified.
- Only one synthetic generator seed (`20261226`), dimensions `4/6/8`,
  sequence length 10, tanh dynamics, 3 model seeds, 150 epochs, one
  architecture/hyperparameter setting, and 2 held-out groups per split
  (16 val and 16 test conversations). No test-set tuning was done.
- Identity-lower-bound errors are `0.0` by construction (targets compared
  with themselves) and are not empirical baselines or independent
  verification.
- Only CPU single-thread measurements; no GPU, latency, or human preference
  claims.
- PR #6 (`research/p2-controller` -> `main`) is still open at the time of
  this run; integrated tests after its merge have not run yet.
