# P0 browser DOM/canvas interaction test

Date: 2026-12-26. Environment: macOS 26.6.2 (arm64), Node v22.22.3,
headless Google Chrome 159.0.8154.113, local `file://` load. No model calls,
no package installs.

## What was added

- `tests/dom_canvas_interaction.mjs` — dependency-free Node script that drives
  headless Chrome over the DevTools Protocol (CDP) using Node's built-in
  `WebSocket` and `fetch`. It finds an installed Chrome/Chromium/Edge binary
  (or `ATMOS_CHROME`), opens `index.html` as a `file://` URL, and asserts DOM,
  input, reset, replay, canvas, resize, parity, and network behavior.
- `tests/test_dom_interaction.py` — opt-in unittest wrapper. The default
  `python3 -m unittest discover -s tests` stays standard-library only and
  skips this test; set `ATMOS_TEST_BROWSER=1` to run it and fail loudly if
  Node or Chrome is missing.
- `index.html` was not modified. No page markup, CSS, or hashing behavior
  changed for this test.

## Checks and observed results

Run with `ATMOS_TMPDIR=/Volumes/Aurora/agent-workspaces/tmp` to keep the
temporary Chrome profile on the external drive (profile is removed in an
`finally` block). One run produced:

- load: document complete, title/status present, zero console errors, zero
  uncaught page exceptions; the only network request was
  `file:///.../index.html`, no external requests.
- control cadence: status advanced 18.94 updates/s in a 1 s window (nominal
  20 Hz; test accepts 10–30 Hz to tolerate scheduling jitter).
- initial canvas: backing store matches `clientWidth * dpr`; non-zero pixel
  alpha; canvas hash changes over 200 ms (particles animate).
- browser encoder parity: all 7 golden vectors match
  `tests/golden_vectors.json` with max absolute difference 1.11e-16; empty
  input and mixed CJK/emoji input stay finite and bounded by 1.
- typing: real `Input.insertText` of `"Tests failed."` updated the textarea
  and moved the control state (`max |state| = 0.11` at the first poll past
  0.05); canvas pixels changed.
- reset: `#reset` cleared the canvas synchronously (alpha sum 0) and drawing
  plus control updates resumed on subsequent frames.
- replay sample: textarea filled incrementally (3 words after 650 ms);
  clicking replay mid-run cleared the field and restarted cleanly (2 words
  after 420 ms); the full sample plus trailing space appeared after ~4.5 s
  and stayed stable; control state settled to `max |state| = 0.93`, finite
  and within bounds.
- resize: with device metrics 760x900 at `deviceScaleFactor=2`, canvas
  backing store became 1456x840 for a 728x420 CSS canvas (`dpr = 2`), and
  drawing continued.

Commands actually run:

```bash
# default suite (39 tests: 37 pass, 2 skipped)
python3 -m unittest discover -s tests

# opt-in browser interaction test alone (1 test, ~8.9 s)
ATMOS_TEST_BROWSER=1 python3 -m unittest tests.test_dom_interaction -v

# both opt-in paths together (39/39 pass, ~16.2 s locally)
HF_HOME=/Volumes/Aurora/agent-workspaces/hf-cache HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 ATMOS_TEST_EMBEDDING=1 ATMOS_TEST_BROWSER=1 \
python3 -m unittest discover -s tests
```

## What this establishes and does not establish

Established:

- `index.html` loads and runs in a real browser engine without external
  network access, console errors, or uncaught exceptions.
- The P0 interactions actually work end to end: typing changes the control
  target/state, reset clears the field, replay fills incrementally and stops,
  and DPR-aware resize keeps the canvas backing store in sync.
- The browser's `encode()` still matches the golden vectors and the Python
  `hash_encode` port after any future edits to the prototype.

Not claimed (未宣称清单):

- Only one headless Chrome version on this Mac was exercised; Safari, Firefox,
  headless shell, other DPRs, mobile viewports, and GPUs are untested.
- No visual quality, aesthetic, accessibility, usability, or human preference
  judgment is made; checks are mostly structural and timing-based.
- Cadence and replay durations rely on wall-clock timers/rAF; the test uses
  loose bounds (10–30 updates/s, 12 s replay timeout) to avoid false failures,
  so it is not a latency benchmark.
- Headless rAF behavior can differ when a window is occluded; if a future
  environment throttles rAF heavily the browser test may need its own
  allowance or a non-throttled launcher flag.
- No semantic validity is implied by encoding text or moving particles.
- No network failure injection or offline-origin CSP test beyond asserting
  that no external request is made.

## Self-review notes

- Initial version waited only for `Page.loadEventFired`; in CDP that event
  can resolve before the file navigation completes, causing an evaluate on
  `about:blank`. Replaced with polling for `document.readyState === "complete"`
  and the expected `location.href` plus `#status` presence.
- Reset assertion runs the click and pixel read in the same page task so it
  observes the synchronous clear before the next animation frame; a following
  wait confirms drawing resumes.
- Browser replay restarts are checked for both cleared textarea and restart
  pacing, so a leaked `setInterval` would be caught by word count growth.
- The test requires no npm packages; Chrome discovery is explicit and fails
  with a clear message if set `ATMOS_CHROME` is wrong or no binary exists.
- Temporary browser profile is cleaned up even on assertion failure.
