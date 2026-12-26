# P1 findings — causal control baselines (updated 2026-12-26)

Scope: second P1 baseline pass on hand-authored synthetic material, extending
the 2026-12-25 harness with long-prefix truncation handling, raw vs projected
embedding metrics across projection seeds, strict required-encoder failures,
and timestamped event replay.
Machine-readable output: `results/p1_eval.json`. Protocol: `research/protocol.md`.

## 1. Defects found and fixed

### 1.1 Initial scaffold (2026-12-25 pass)

1. **Python replay encoder was not the browser encoder.** `benchmarks/replay.py`
   hashed whitespace-split tokens with SHA-256, while `index.html` uses FNV-1a
   over code points with the regex tokenizer `[\p{L}\p{N}]+|[^\s]`. Replaced
   with a bit-exact port; Node-generated golden vectors (7 inputs including
   CJK, emoji, and a 70-token prefix) match to `1.11e-16` (1 ULP).
2. **Smoothness alone rewarded the degenerate control.** Added per-frame
   variation/acceleration, `range_mean`, `target_variation`,
   `final_target_error`, settle lag, idle tail drift, and a constant-zero
   baseline run in the same harness.
3. **Coverage lagged behind the protocol.** Added structured streams and
   semantic probes with conversation-level splits; updated protocol status.

### 1.2 Embedding long-prefix truncation (2026-12-26 pass)

Pre-fix check on the cached model: `max_seq_length = 128`. For a 206-token
prefix, `model.encode(filler + " The tests failed badly.")` and
`model.encode(filler + " The tests passed completely.")` returned **cosine
1.0**: the model right-truncated at 128 tokens and silently dropped the newest
events at the end of a long prefix. That makes control blind to recent input
exactly when a conversation is long.

Fix in `benchmarks/encoders.py:EmbeddingEncoder`: tokenize without truncation,
keep the newest `max_seq_length - 2` model tokens (126 by default), decode that
tail, and verify the decoded tail still fits before calling the model. Window
policy is now explicit and recorded (`tail_126_model_tokens`,
`truncation_direction = keep_newest_tail`). Hashing retains its original
newest-64 regex-token window; the two windows differ in tokenizer and size and
are reported, not hidden.

Post-fix long-prefix probes (same long head, differing newest tails):

| probe | encoder | cosine | L2 | max abs diff |
|---|---|---:|---:|---:|
| tail_outcome_visible | hash | 0.999796 | 0.053947 | 0.036971 |
| tail_outcome_visible | embedding raw (384-d) | 0.994588 | 0.104040 | 0.015688 |
| tail_outcome_visible | embedding projected seed 42 | 0.997839 | 0.121667 | 0.064572 |
| tail_action_visible | hash | 0.998155 | 0.152649 | 0.141765 |
| tail_action_visible | embedding raw (384-d) | 0.992884 | 0.119299 | 0.021218 |
| tail_action_visible | embedding projected seed 42 | 0.989178 | 0.268736 | 0.167117 |

Cosine alone is diluted by the long shared head (hash ~0.9998 while the tail
difference is still nonzero); `max_abs_diff` / `l2` are the discriminating
numbers for these probes.

Context accounting on the 13-stream fixture:

| encoder | window policy | limit | max prefix tokens | streams with truncation | truncated events |
|---|---|---:|---:|---:|---:|
| hash | last 64 regex tokens | 64 | 149 | 1/13 | 6/54 |
| embedding | tail 126 model tokens | 126 | 194 | 1/13 | 4/54 |
| constant | ignores input | — | 149 (counted) | 0/13 | 0/54 |

The truncation counts are on `en_long_prefix_window` (10 events, 200 frames).
Max-prefix counts use each encoder's own tokenizer, so 149 regex tokens and
194 model tokens describe the same stream under different tokenizations.

### 1.3 Strict required-encoder failures

`p1_eval.py` previously treated a missing embedding encoder as an optional
skip while still returning success. Now all requested encoders are required by
default: a load/evaluation failure is recorded in
`meta.encoders_unavailable` (with `required: true`) and in a
`failed_checks` entry `encoder:<name>`, and the CLI exits non-zero. Only names
passed to `--optional-encoders` may be skipped. Tests inject a failing factory
and verify both required (exit non-zero, `failed_checks` populated, other
encoders still run) and optional (exit zero, skip recorded).
An unknown requested encoder is also a required failure.

### 1.4 Timestamped event replay and same-frame quantization

Events accept legacy strings (uniform 1000 ms spacing) and timestamped dicts
`{"t_ms": int, "text": str | None}`. `replay_detailed` renders on an absolute
frame grid at `n * frame_ms` for `n = 1..floor((last_event_t + tail_ms) /
frame_ms)` (default 50 ms frames, 1000 ms tail). An event applies before the
first frame strictly later than its timestamp. Consequently:

- an event exactly on a frame boundary (e.g. t=1000 ms) takes effect at the
  next frame, preserving legacy 20-frame/event counts;
- events arriving within the same frame interval are all encoded causally and
  keep distinct targets, latencies, and prefix records, but only the newest
  target is rendered in the next frame. Earlier targets receive zero frames;
  `zero_frame_events` counts them per stream and their settle lag is 0
  ("superseded before any frame", not "converged instantly");
- frame counts follow absolute timestamps, so short intervals cannot
  accumulate per-interval rounding drift.

Audit finding: the earlier implementation rounded each inter-event interval
independently. With events at t = 0, 30, 60, 90 ms it produced 23 frames and
starts `[0, 1, 2, 3]`, whereas the absolute grid gives 21 frames and starts
`[0, 0, 1, 1]`. For t = 0, 10, 100 ms it gives 22 frames and starts
`[0, 0, 2]`; the t=0 target is never rendered and its settle lag is 0. All 13
fixture streams have timestamps on 50 ms multiples, so the switch to the
absolute grid changed zero non-latency metrics in the recorded evaluation
(verified by diffing the recorded results JSON; only latency and the new
`zero_frame_events` field differ). `text: None` (or empty) remains an
idle/missing-event marker: no encoder call and no new target. Non-decreasing
timestamps are validated.

Two timestamped streams: `en_timestamped_idle_gap` (200 frames, 4 encoder
calls, one `None` idle marker between t=1500 ms and t=7500 ms) and
`en_timestamped_burst` (140 frames, 5 calls, 100 ms / 150 ms early bursts then
a long gap). Both have `zero_frame_events = 0`; all causal, determinism,
truncation-invariance, and bounds checks pass.

## 2. Raw embedding vs projected metrics across seeds

Embedding probes are now reported three ways: raw normalized 384-d cosine,
projected 8-d cosine for the primary seed (42), and projected 8-d cosine across
10 random-projection seeds (`42,0,1,2,3,4,5,6,7,8`). The same frozen embedding
vectors are reused; only the random 384→8 projection changes.

| probe category | raw 384-d | projected seed 42 | projected 10-seed mean ± std (min–max) |
|---|---:|---:|---|
| identity | 1.000 | 1.000 | 1.000 ± 0.000 (1.000–1.000) |
| paraphrase_en | 0.765 | 0.676 | 0.744 ± 0.194 (0.263–0.958) |
| paraphrase_zh | 0.873 | 0.956 | 0.905 ± 0.060 (0.765–0.961) |
| crosslingual | 0.780 | 0.620 | 0.713 ± 0.169 (0.285–0.901) |
| repeated_failure | 0.786 | 0.575 | 0.687 ± 0.219 (0.215–0.922) |
| negation | 0.688 | 0.783 | 0.713 ± 0.125 (0.469–0.885) |
| antonym | 0.599 | 0.446 | 0.658 ± 0.137 (0.435–0.904) |
| quoted_error | 0.814 | 0.833 | 0.740 ± 0.122 (0.485–0.935) |

Expected-similar mean: raw 0.817611, seed-42 projected 0.779049, 10-seed
projected 0.798746 ± 0.044443 (0.723078–0.865241).
Expected-different mean: raw 0.706722, seed-42 projected 0.639053, 10-seed
projected 0.698830 ± 0.100376 (0.538254–0.847116).

Dynamics across seeds: mean variation/frame 0.098663 ± 0.003902 (0.093018–
0.103534); mean range 0.725292 ± 0.028786 (0.674096–0.776311); long-prefix
minimum max-abs-difference 0.096205 ± 0.026079 (0.064572–0.151573). Latency is
reported for the primary seed only; secondary seeds reuse cached raw
embeddings and their projection cost is not separately timed. Raw embeddings
are probe-only because the current renderer consumes 8-d controls.

Read: the projection seed materially changes category-level probe cosines
(e.g. `paraphrase_en` spans 0.263–0.958; `repeated_failure` 0.215–0.922).
Single-seed projected numbers are not stable enough to rank semantic
alignment. Raw and projected means also disagree in places (`paraphrase_zh`,
`negation`, `antonym`), and both still give high similarity to
quoted-error pairs.

## 3. Control dynamics (13 streams, 54 text events, CPU)

| encoder | mean variation/frame | mean acceleration/frame | mean range | median settle lag (frames) | p50 encode (ms) | p95 encode (ms) |
|---|---:|---:|---:|---:|---:|---:|
| hash | 0.0753 | 0.0221 | 0.6083 | 11.5 | 0.026187 | 0.168930 |
| constant-zero | 0.0000 | 0.0000 | 0.0000 | 1.0* | 0.000167 | 0.000209 |
| embedding | 0.1033 | 0.0287 | 0.7373 | 13.5 | 10.892646 | 16.765091 |

Latency n = 54 text events per encoder; p95 is sample-limited and varies
between runs. `*` Constant-zero starts at its target, so its 1-frame settle
lag is trivial, not better. Hash and embedding are non-degenerate on 13/13
streams; constant-zero on 0/13. Idle stream (`en_idle_hold`, 60 post-stream
idle frames): hash `target_variation = 0`, `final_target_error = 0`,
`idle_tail_drift = 0.0` at 6-decimal rounding. Burst stream intervals shorter
than settle time censor their settle lag (reported as available frames); the
median is computed over all encoded events.

## 4. What this does and does not establish

Established:

- Python hashing matches the browser `encode()`; embedding long prefixes now
  keep the newest tokens instead of silently dropping them, demonstrated by
  nonzero long-prefix max-abs differences and token accounting.
- The harness enforces causal-prefix feeding, determinism, truncation
  invariance, and bounds; a degenerate constant control is measured alongside.
- Timestamped events, idle/missing markers, and timestamp-driven frame counts
  replay deterministically; required encoder failures are loud.
- Across 10 projection seeds, projected probe numbers vary substantially, so
  seed spread is reported next to raw embedding scores and single-seed values.
- On this fixture, hash p50 is ~416× faster than embedding p50 (0.026187 ms vs
  10.892646 ms); both are bounded and non-constant.

Explicitly NOT claimed (未宣称清单):

- No semantic understanding, emotion recognition, or hidden-state inference;
  the 8-d control comes from untrained hashing or fixed random projections.
- No claim that synthetic streams/probes/time points represent real agent
  behavior, real conversations, or human judgment.
- No trained embedding + MLP / GRU results, no activation probes, no
  open-weight model experiments.
- No human preference, usability, or attention-control results.
- No cross-language generality beyond the probe pairs; punctuation/hash
  artifacts are not semantic evidence.
- No claim that 10 seeds estimate a population distribution; spread is
  descriptive for these specific seeds.
- Raw embeddings are not rendered; only probe cosines are reported for them.
- No latency claim beyond this single CPU environment; p95 is coarse at
  n = 54 and varies between runs; no GPU numbers.
- Browser parity is verified at the `encode()` function level via Node, and
  DOM/canvas interaction is now covered separately by
  `research/findings-browser.md`; the P1 metrics here do not depend on that
  browser run.

## 5. Next steps

1. Replace hand-authored fixtures with consented, timestamped public text and
   tool-event streams (redacted; no private reasoning), preserving whole
   conversations per split.
2. Train and evaluate embedding + MLP (stateless) and embedding + GRU
   (recurrent) on those splits against hash and constant baselines, reporting
   the same checks/metrics, seed spread, and human blinded pairwise preference.
3. Keep the embedding tail window and raw-token accounting when comparing
   trained controllers; decide whether a shared token budget is needed for a
   specific comparison.
4. Browser DOM/canvas interaction test for `index.html` added on branch
   `research/browser-interaction-test` (see `research/findings-browser.md`);
   keep its encoder in parity with `hash_encode`. (The P2 synthetic teacher
   fixture has been merged from `research/p2-teacher-fixture`.)
5. Evaluate whether CJK word segmentation should replace the contiguous-Han
   token rule; that changes the hashing baseline and needs new golden vectors.
6. Test activation probes on open-weight models only after the shared
   representation shows value above.

## 6. Self-review notes

- Earlier round: removed dead conditional in `metrics()`; corrected a wrong
  `target_variation` test expectation (2.0, not 4.0); replaced hardcoded
  `valid_bounds: true` with computed stream/probe/long-prefix bounds checks and
  invalid-target rejection tests.
- This round: checking same-frame events exposed per-interval rounding drift
  (three 30 ms intervals produced 23 frames instead of 21); replaced with an
  absolute timestamp grid, verified zero non-latency metric changes on the
  existing fixture, and added same-frame/short-interval/zero-frame tests.
  `frame_count` helper uses explicit round-half-up; timestamped test
  expectation corrected (second target starts at frame 60, not 30, because
  the idle interval renders frames before it).
- Pre-fix embedding truncation was reproduced before changing code (cosine 1.0
  for differing tails on a 206-token prefix); post-fix probes and context
  counts are from the recorded run in `results/p1_eval.json`.
- Long-prefix cosines are diluted by the shared head; L2 and max-abs-diff are
  reported and used in tests instead of cosine thresholds.
- Secondary projection seeds share cached raw embeddings; only primary-seed
  latency is reported, and this is stated in the output metadata/findings.
- Bounds checks now cover probe and long-prefix outputs in addition to stream
  targets; invalid-target rejection has explicit tests.
- Required/optional encoder behavior is tested with an injected failing
  factory, not by uninstalling the real model.
