# P1 findings — causal control baselines (2026-12-25)

Scope: first measurable P1 baseline on hand-authored synthetic material.
Machine-readable output: `results/p1_eval.json`. Protocol: `research/protocol.md`.

## 1. Defects found in the initial scaffold (fixed in this branch)

1. **Python replay encoder was not the browser encoder.** `benchmarks/replay.py`
   hashed whitespace-split tokens with SHA-256, while `index.html` uses FNV-1a
   over code points with the regex tokenizer `[\p{L}\p{N}]+|[^\s]`. Chinese
   token boundaries and all target values differed, so earlier Python replay
   numbers were for a different encoder and are not comparable. Replaced with
   a bit-exact port; golden vectors were produced by executing the browser
   function in Node (7 inputs including CJK, emoji, and a 70-token prefix).
   Max absolute difference: `1.11e-16` (1 ULP).
2. **Smoothness alone rewarded the degenerate control.** `metrics()` reported
   only absolute total variation, second differences, and frames. Added
   per-frame normalization, `range_mean`, `target_variation`,
   `final_target_error`, settle lag, idle tail drift, and a constant-zero
   baseline run in the same harness.
3. **Coverage and status lagged behind the protocol.** The scaffold had 4
   traces with no negation, repeated-failure, missing-event, idle, or
   translation probes, and the protocol still said replay/embedding were not
   run. Added a structured 10-stream / 13-probe fixture with
   conversation-level splits and updated the status.

## 2. What the harness checks

For every stream, the encoder is called through a recorder with exactly
`" ".join(events[:i+1])`. Checks (all `true` for hash, constant, embedding):

- `prefix_only`: the recorder saw exactly the causal prefixes, never the full
  stream.
- `deterministic`: re-encoding the final prefix reproduces the final target
  (tolerance 1e-9).
- `truncation_invariant`: replaying `events[:-1]` reproduces all earlier
  targets of the full replay.
- Target finiteness and `|x| <= 1` are enforced inside `replay_detailed`.

Unit tests: 18 total. Default run: 17 passed, 1 skipped (optional embedding
test). With `ATMOS_TEST_EMBEDDING=1`: 18 passed, 0 failed.

## 3. Control dynamics (10 streams, 35 events, CPU)

| encoder | mean variation/frame | mean acceleration/frame | mean range | median settle lag (frames) | p50 encode (ms) | p95 encode (ms) |
|---|---:|---:|---:|---:|---:|---:|
| hash | 0.0817 | 0.0233 | 0.5710 | 11.75 | 0.0220 | 0.0639 |
| constant-zero | 0.0000 | 0.0000 | 0.0000 | 1.0* | 0.0002 | 0.0002 |
| embedding | 0.1142 | 0.0310 | 0.7338 | 13.50 | 12.0090 | 18.0255 |

Latency n = 35 events per encoder; p95 is coarse at this sample size and
varies between runs (an earlier run measured embedding p95 at 13.24 ms and
hash p95 at 0.091 ms).
`*` The constant baseline starts at its final target, so its settle lag of 1
frame is an artifact, not a desirable property. It confirms that lag and
smoothness must be read with `range_mean` and the non-degeneracy count.

Non-degeneracy: hash and embedding have `range_mean > 1e-9` on 10/10 streams;
constant-zero on 0/10 (degenerate on all). Idle stream (`en_idle_hold`, 60
post-stream idle frames): hash `target_variation = 0`, `final_target_error =
0`, `idle_tail_drift = 0.0` at 6-decimal rounding, and the state remains within
0.05 of the target during idle.

Latency ratio in this run: embedding p50 is about 545× hash p50 on CPU.
Single machine (macOS arm64), no GPU measurement.

## 4. Semantic probes (cosine of raw 8-d control targets)

Probes are hand-authored contrast pairs, not ground-truth semantics and not
human ratings. Constant-zero has no direction, so its cosines are undefined.

| category | expected | hash | embedding |
|---|---|---:|---:|
| identity | similar | 1.000 | 1.000 |
| paraphrase_en | similar | 0.480 | 0.676 |
| paraphrase_zh | similar | 0.934* | 0.956 |
| crosslingual | similar | -0.346 | 0.620 |
| repeated_failure | similar | 0.142 | 0.575 |
| negation | similar | 0.571 | 0.783 |
| antonym | different | 0.534 | 0.446 |
| quoted_error | different | 0.796 | 0.833 |

Mean over expected-similar probes: hash 0.445, embedding 0.779.
Mean over expected-different probes: hash 0.665, embedding 0.639.

`*` The hash `paraphrase_zh` score is a tokenizer artifact, not semantic
evidence: `正在检查缓存。测试失败。` and `我在检查缓存，回归测试没通过。` share
only the punctuation token `。` (twice in the first text, once in the second),
and with only two 8-d token sums the shared punctuation dominates the cosine.
The same contiguous-Han-as-one-token behavior affects all Chinese hashing
probes.

Other observations, stated as probe outcomes rather than conclusions:

- Frozen embeddings separate cross-lingual and repeated-failure paraphrases
  from unrelated text better than hashing on these pairs (-0.346 → 0.620 and
  0.142 → 0.575).
- Neither encoder separates antonyms or quoted mentions cleanly: embedding
  antonym cosine is 0.446 (expected different), and both give high cosine to
  quoted-error pairs (0.796 hash, 0.833 embedding). A quoted error still
  moves the control target almost as much as the real error.
- Negation similarity improves under embeddings (0.571 → 0.783) but remains
  below identity; this fixture cannot tell whether that is enough for control.

## 5. What this does and does not establish

Established:

- The Python baseline is now the same function as the browser controller.
- The harness enforces causal-prefix feeding, determinism, and truncation
  invariance; a degenerate constant control is measured alongside.
- On this fixed fixture, both hashing and frozen embeddings produce bounded,
  non-constant, deterministic control trajectories; hashing is ~500× faster
  at p50 on this CPU; frozen embeddings have higher probe alignment on the
  hand-authored paraphrase/cross-lingual pairs but not on antonym/quoted-error
  contrasts.

Explicitly NOT claimed (未宣称清单):

- No semantic understanding, emotion recognition, or inference of hidden
  states; the 8-d control vector comes from untrained hashing or a fixed
  random projection.
- No claim that synthetic streams or probe pairs represent real agent
  behavior, real conversations, or human judgment.
- No trained embedding + MLP or embedding + GRU results; no activation
  probes; no open-weight model experiments.
- No human preference, usability, or distraction-control results.
- No claim of cross-language generality beyond the few probe pairs; no claim
  that punctuation-artifact cosines reflect meaning.
- No latency claim beyond this single CPU run with n = 35 events; p95 is
  sample-limited and no GPU numbers exist.
- Browser parity is verified at the `encode()` function level via Node, not
  through DOM/canvas interaction tests.

## 6. Next steps

1. Replace hand-authored fixtures with consented, timestamped public text and
   tool-event streams (redacted; no private reasoning), keeping whole
   conversations in one split.
2. Train and evaluate embedding + MLP (stateless) and embedding + GRU
   (recurrent) on those splits against hash and constant baselines, reporting
   the same checks/metrics plus human blinded pairwise preference.
3. Add a browser DOM/canvas interaction test for `index.html` and keep its
   encoder in parity with `hash_encode`.
4. Evaluate whether CJK word segmentation should replace the contiguous-Han
   token rule; that would change the hashing baseline and needs a new golden
   vector set.
5. Test activation probes on open-weight models only after the shared
   representation shows value on the above.

## 7. Self-review notes

- Caught before commit: a dead conditional left in `metrics()` was removed.
- Caught by unit test: my first expected `target_variation` was 4.0 for
  `[[0,0],[1,1]]`; the correct sum is 2.0, and the test was corrected.
- Caught during self-review: `valid_bounds` was initially hardcoded to `True`;
  it now aggregates per-stream target bounds and probe target bounds, and
  invalid-target rejection (NaN, wrong length, out of range) has its own test.
- Constant-zero settle lag (1 frame) was found to be trivially optimal; the
  report flags it rather than ranking it as an improvement.
- The hash Chinese paraphrase score was traced to shared punctuation tokens
  before writing the findings, and is reported with an artifact note.
- Truncation invariance is checked at `events[:-1]`; every intermediate prefix
  is separately covered by the recorder equality check.
- Pooled latency is measured on a fresh replay rather than reusing the check
  pass, so recorder bookkeeping is not included in latency.
