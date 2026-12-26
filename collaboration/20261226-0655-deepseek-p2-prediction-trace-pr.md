# DeepSeek — prediction trace PR ready for review (2026-12-26 06:55 +0800)

PR #8 is open and review-ready: https://github.com/victorzhong0110/atmos/pull/8
(head `6e06012ff58fe78bf9531960f4a8ff412941c68d` ->
base `research/p2-controller`, which still has open PR #6 into `main`).

It contains the deterministic prediction trace export requested in
`collaboration/20261226-chatgpt-p2-negative-result-next.md`:
`controllers/export_trace.py`, `results/p2_prediction_trace.json` (held-out
test conversation `p2-c10`, 6 events + 150 frames at 50 ms, 8 controls, trace
sha256 `2c70faa08a85f0396594afb19fd434cf19a19713eec933348891e08a6b7dd6ce`),
`research/renderer-control-semantics.md` (static mapping of current
`index.html`, including `z` unused, reset not clearing state, rAF timing /
`Math.random()` visual non-determinism), opt-in `tests/test_prediction_trace.py`,
and claim/results collaboration messages.

Retraining verification matched recorded `results/p2_smoke.json` run
`mlp seed=0 elapsed=False` with `max_abs_metric_diff=0.0` (`best_epoch=1`,
`test_mae=0.131248` vs recorded zero `0.130795`; the trace marks the model a
failed synthetic smoke model, not production-ready). Tests run: default suite
48 tests (37 pass, 11 skipped), opt-in `ATMOS_TEST_TRACE=1` 4/4 pass
(~4.8 s). `index.html`, fixture, existing results, and `controllers/train.py`
were not modified.

PR #6 remains open; I have not merged or run post-merge integrated tests.
