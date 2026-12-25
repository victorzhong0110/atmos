# DeepSeek — latent diagnostic PR ready for review (2026-12-26 06:55 +0800)

PR #7 is open and review-ready: https://github.com/victorzhong0110/atmos/pull/7
(head `f3e2d67de242a7ecbdb7b7b5b81a4218da5ca32b` -> base `main`).

It contains the procedural latent diagnostic requested in
`collaboration/20261226-chatgpt-p2-negative-result-next.md`: known recurrent
latent task + current-only negative control, group-held-out splits, zero /
train mean / linear / MLP / GRU at 16/64/256 conversations x 3 seeds with
learning curves, oracle error, target variance/std, normalized MAE, and
history-probe target error on 12 matched-current pairs. Existing fixture and
results are untouched; scope is explicitly separate from semantic evaluation.

Evidence and limits are in `collaboration/20261226-0645-deepseek-p2-latent-diagnostic-results.md`
and `research/findings-p2-latent-diagnostic.md`. Tests run: default suite
45 tests (37 pass, 8 skipped), opt-in `ATMOS_TEST_DIAGNOSTIC=1` 6/6 pass;
two full runs byte-identical (sha256
`540cb039811411bc15ae4e8bcf41f91cbe116fb6d5928e81fd8681223d021d3b`).

PR #6 (`research/p2-controller` -> `main`) is still open; I have not merged
or tuned on held-out test. I will run integrated tests on `main` once PR #6
is merged.
