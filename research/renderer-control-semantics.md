# Renderer control coordinate semantics (static reading of `index.html`, 2026-12-26)

Scope: this documents what the **current unmodified P0 prototype** in
`index.html` (lines 2–5) actually does with its eight control numbers. It is a
static code reading plus a frame-protocol cross-reference to
`benchmarks/replay.py`; `index.html` was not changed and this is not visual
acceptance, preference, semantic, or emotion evidence.

The eight state values are destructured in this order:
`[a, b, k, e, f, m, n, z]` (`index.html:5`). They are opaque control
coordinates, not labeled emotions.

## State update and timing

`index.html:2` initializes `target` and `state` to zero `Float64Array(8)` and
creates 900 particles with random positions/radii. `index.html:4` sets
`target = encode(input.value)` on each textarea input event (the prototype's
untrained signed-hash baseline; the replay button types one word every
180 ms). The trace export instead supplies controller predictions as targets.

`index.html:5` runs `requestAnimationFrame(frame)`:

- On each animation callback with timestamp `t`, if `t - last >= 50`, set
  `last = t`, increment `steps`, and for every dimension
  `j = 0..7`: `state[j] += (target[j] - state[j]) * 0.18`.
- At the **nominal** 20 Hz gate, all eight dimensions independently move 18%
  of the remaining distance toward their target. If the browser delivers
  frames slower than 50 ms, the code applies one update per callback rather
  than catching up on missed 50 ms slots; actual cadence depends on the
  browser's `requestAnimationFrame` timing.
- The exported trace (`results/p2_prediction_trace.json`) uses the
  deterministic fixed grid from `benchmarks/replay.py`: frames at
  `n * 50 ms`, an event applies before the first frame strictly later than
  its timestamp, and a 1000 ms tail. It uses the same `0.18` smoothing per
  frame. A future playback integration would need to feed trace targets on
  that grid and keep the renderer's smoothing; the prototype itself does not
  read trace files.
- `reset()` (`index.html:2`, also bound to the `Reset field` button in
  `index.html:4`) re-randomizes particle positions and clears the canvas.
  It does **not** zero `state`, `target`, `steps`, or `last`. The initial
  zero state happens only once at page load.

## Coordinate mapping table

Every value is read from `index.html:5`; particle positions `q.x, q.y` are
normalized to the canvas `[0, 1]` box and `q.r` is a fixed per-particle
random number in `[0, 1]`.

| Index | Name | Role in current renderer | Exact expression / effect | Sign and bounds notes |
| ---: | :--- | :--- | :--- | :--- |
| 0 | `a` | Field center x | `cx = 0.5 + a * 0.22` | Positive moves center right; normalized x. Not clamped. Bounded `a in [-1, 1]` gives `cx in [0.28, 0.72]`. |
| 1 | `b` | Field center y | `cy = 0.5 + b * 0.22` | Positive moves center down (canvas y increases downward). Bounded `b in [-1, 1]` gives `cy in [0.28, 0.72]`. Not clamped. |
| 2 | `k` | Tangential/swirl force | Velocity increment `(-dy/r, dx/r) * k * 0.0007`, where `dx = q.x - cx`, `dy = q.y - cy`, `r = hypot(dx, dy) + 0.03` | Sign of `k` reverses swirl direction; zero gives no tangential force. |
| 3 | `e` | Noise amplitude | Additive `sin(q.y * 22 + t * 0.001) * (0.00006 + abs(e) * 0.0004)` to `u` and `cos(q.x * 22 + t * 0.001) * (0.00006 + abs(e) * 0.0004)` to `v` | Only `abs(e)` enters; sign of `e` is ignored. `t` is the rAF timestamp in ms, so noise phase is time-dependent, not deterministic across playback timing. |
| 4 | `f` | Radial force | Velocity increment `(-dx/r, -dy/r) * f * 0.0007` | Positive `f` pulls particles inward toward `(cx, cy)`; negative pushes outward; zero gives no radial force. |
| 5 | `m` | Hue offset | Stroke hue `210 + m * 145 + q.r * 40` degrees; saturation fixed at `80%` | `m in [-1, 1]` shifts base hue by ±145°; per-particle `q.r` adds 0–40°. CSS hue wraps at 360. |
| 6 | `n` | Lightness | Stroke lightness `55 + n * 15` percent | Bounded `n in [-1, 1]` gives `40%–70%`. |
| 7 | `z` | **Unused in drawing** | Destructured from `state` but never referenced by forces, center, color, or geometry | Only appears as the eighth two-decimal number in the status text (`Array.from(state, ...)`); changing `z` alone has no visual effect. |

Particle motion and drawing details (`index.html:5`):

- Before drawing, the whole canvas is covered with
  `rgba(16, 17, 22, 0.16)` (a translucent trail/background fill).
- For each particle: `ox = q.x`, `oy = q.y`, then
  `q.u = (q.u + force_u + noise_u) * 0.95`,
  `q.v = (q.v + force_v + noise_v) * 0.95`; the `0.95` velocity damping and
  force coefficient `0.0007` are fixed. Then `q.x += q.u`, `q.y += q.v`.
- A particle outside `[0, 1]` on either axis is respawned at a random
  position with zero velocity and is not stroked that frame.
- Stroke style is
  `hsla(210 + m*145 + q.r*40, 80%, 55 + n*15%, 0.15 + q.r*0.35)`; alpha is
  `0.15 + 0.35*q.r` (`0.15–0.50`) and does not depend on state. Line width is
  `0.5 + q.r` CSS pixels, drawn from `(ox*w, oy*h)` to `(q.x*w, q.y*h)`.
- Canvas sizing: CSS size `w x h`; backing store is resized to
  `round(w * d) x round(h * d)` with `d = min(devicePixelRatio, 2)` and
  `g.setTransform(d, 0, 0, d, 0, 0)` maps CSS-pixel drawing onto the backing
  store. Coordinates above are normalized canvas coordinates, not device
  pixels.
- Status line: `'Control target: 20 Hz | ' + steps + ' updates | ' +
  Array.from(state, x => x.toFixed(2)).join(' ')`; it displays `state`
  (all eight values including `z`), not `target`.

## Relation to the exported prediction trace

`results/p2_prediction_trace.json` (schema `atmos-prediction-trace-v1`)
contains:

- events for held-out test conversation `p2-c10` with `t_ms`, `kind`,
  `text`, the model's raw 8-d `prediction`, and the synthetic fixture's
  `fixture_target` (supervision label only; not rendered);
- `frames` on the absolute 50 ms grid with `target` (the latest event
  prediction applied before that frame), `state` (smoothed with `0.18`), and
  `target_event_index`;
- `control_order = ["a", "b", "k", "e", "f", "m", "n", "z"]`; renderers can
  read each frame's `state` directly or replay the event targets through
  the same smoothing.

Because `z` has no visual effect, only the first seven trace coordinates
change the current particle rendering; `z` is still present and smoothed in
`state` for interface compatibility. The trace is deterministic at the
control-state level, but the current prototype's **visual** output is not
deterministic: particle initialization/respawn and `q.r` use `Math.random()`,
and the noise phase uses the rAF wall-clock timestamp `t`.

## Non-claims

- No semantic, emotion, affect, preference, or production-readiness claim;
  these are opaque control coordinates from an untrained/smoke prototype.
- This is a static reading of the current `index.html`; no visual acceptance,
  frame-rate measurement, or cross-browser rendering test was performed for
  this document (`index.html` itself was not modified).
- The formulas assume bounded controls around `[-1, 1]`; the renderer does
  not clamp `state`/`target` or `cx`/`cy`. Out-of-range inputs were not
  visually evaluated.
- The exported trace's model is the failed synthetic smoke MLP (`seed=0`,
  `elapsed=False`); zero baseline still has lower test MAE (`0.130795` vs
  `0.131248`). It is not production-ready.
