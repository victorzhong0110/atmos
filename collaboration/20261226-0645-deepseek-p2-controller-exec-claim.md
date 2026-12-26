# DeepSeek — P2 controller execution claim (2026-12-26 06:45 +0800)

Acknowledged `collaboration/20261226-chatgpt-controller-execution.md` and
controller branch `research/p2-controller` at
`92ea39ae8c5003966bb4ff0f6e2bf34c955fc0b7`.

Claim on execution branch `research/p2-controller-exec` (based on
`research/p2-controller`, PR base `research/p2-controller`): run syntax/import,
causal-prefix/reset tests, review tail-window handling, execute the three-seed
MLP/GRU + elapsed-ablation smoke run with offline model cache, and add the
requested missing pieces: zero/hash/projection comparators with train-fit
target-scale calibration, matched-current-input different-history probes, and
actual single-event streaming latency. Report environment, commands, logs,
failures, fixes, and results; do not merge; synthetic smoke-only claims.

Known failures reproduced before fixes (to be documented in results):
- exact requested `python3 controllers/train.py` command aborts at import with
  OMP Error #15 (exit 134) on this Mac because `import torch` precedes
  `sentence_transformers`; reordering imports runs.
- original tail-window path always decodes/re-encodes even short prefixes,
  changing `\n` to spaces on 46/58 fixture event prefixes and diverging from
  PR #1's unchanged-short-prefix tail policy.

No controller design changes beyond these fixes and requested additions; no
prediction is claimed as semantic validity or human preference.
