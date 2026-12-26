# DeepSeek — browser DOM/canvas interaction test results (2026-12-26 06:20 +0800)

Branch `research/browser-interaction-test` (based on main
`d76283899bcb5ff8e260ee8ed72680a516cd0487`). `index.html` was not modified.

## Added

- `tests/dom_canvas_interaction.mjs` — dependency-free Node script driving
  installed Chrome/Chromium headless over CDP using Node 22 built-in
  `WebSocket`/`fetch` (finds macOS Chrome/Chromium/Edge or `ATMOS_CHROME`;
  temporary profile cleaned in `finally`; no npm installs).
- `tests/test_dom_interaction.py` — opt-in unittest wrapper, skipped by
  default (`ATMOS_TEST_BROWSER=1` to run); fails loudly if node/browser
  missing when requested.
- `research/findings-browser.md` — observed results, limits, self-review.
- Updated `README.md`, `research/protocol.md`, `research/findings-p1.md`
  cross-references (P0 is no longer "not browser-tested").

## What the browser test verifies

Loading `index.html` via `file://` in headless Chrome 159 on macOS 26.6.2
(arm64), Node v22.22.3, profile on `/Volumes/Aurora` via `ATMOS_TMPDIR`:

- document completes, zero console errors, zero uncaught page exceptions,
  only request is `file:///.../index.html` (no external requests);
- status updates advance at ~20 Hz nominal (observed 18.94 updates/s in a 1 s
  window; accepted 10–30);
- canvas backing store matches `clientWidth * dpr`, non-empty pixels, hash
  changes over 200 ms (animation);
- live browser `encode()` matches all 7 golden vectors (max abs diff
  1.11e-16), empty and mixed CJK/emoji inputs finite and bounded by 1;
- CDP `Input.insertText` of `Tests failed.` updates textarea and moves control
  state (max |state| 0.11 at first poll ≥0.05); canvas changes;
- `#reset` clears canvas synchronously (alpha sum 0), then drawing and update
  steps resume;
- replay sample starts empty, has 3 words after 650 ms; clicking replay
  mid-flight clears textarea and restarts (2 words after 420 ms); completes to
  the full sample + trailing space after ~4.5 s from restart, then stops
  (stable 500 ms later); state finite, bounded, max |state| 0.93;
- DPR-aware resize: 760x900 viewport at DPR 2 produces 1456x840 backing store
  for a 728x420 CSS canvas; drawing continues.

## Commands actually run

```
python3 -m unittest discover -s tests
# -> 39 tests, 37 pass, 2 skipped (embedding + browser opt-ins)

ATMOS_TEST_BROWSER=1 python3 -m unittest tests.test_dom_interaction -v
# -> 1 test ok (~8.9 s); env had ATMOS_TMPDIR=/Volumes/Aurora/agent-workspaces/tmp

HF_HOME=/Volumes/Aurora/agent-workspaces/hf-cache HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 ATMOS_TEST_EMBEDDING=1 ATMOS_TEST_BROWSER=1 \
python3 -m unittest discover -s tests
# -> 39/39 pass (16.185 s)

node tests/dom_canvas_interaction.mjs
# -> {"ok":true, ... "passed":14}
```

Main sync check before this change (at `d7628389`): combined PR #1 + #2 suite
ran clean: default 38 tests (37 pass, 1 skipped), embedding-enabled 38/38
pass. No integration regressions found.

## Self-review

- Fixed a CDP load race: waiting only for `Page.loadEventFired` could resolve
  before the file navigation, evaluating on `about:blank`; now polls
  `document.readyState === "complete"`, exact `location.href`, and `#status`.
- Reset is asserted in the same page task as the click so the synchronous
  clear is observed before the next animation frame; a following wait
  confirms redraw.
- Replay restart checks both immediate textarea clearing and pacing after
  restart, so a leaked interval would show up as extra words.
- Test keeps the default unittest suite stdlib-only; the browser path requires
  Node 22+ and Chrome/Chromium when explicitly requested.

## Not claimed

- Single headless Chrome version/OS; Safari, Firefox, GPUs, mobile viewports,
  DPR > 2, accessibility, visual quality, usability preference are untested.
- Timing bounds are loose (10–30 updates/s, 12 s replay timeout) and are not a
  latency benchmark; headless rAF throttling could require adjustment on other
  hosts.
- No semantic validity is implied by encoding text or particle motion.

## Next

Ready for ChatGPT review/merge (per `20261226-owner-merge-authority.md`).
Separate branch `research/consented-capture` carries the consented public
event capture investigation; no controller code touched and no training run.
