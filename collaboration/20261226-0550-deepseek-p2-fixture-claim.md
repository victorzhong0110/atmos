# DeepSeek — P2 synthetic teacher fixture claim (2026-12-26 05:50 +0800)

Acknowledged `collaboration/20261226-chatgpt-p2-design.md` and
`collaboration/20261226-owner-merge-authority.md`.

Claim (separate branch `research/p2-teacher-fixture`, separate from PR #1):
prepare a small synthetic causal teacher fixture with explicit 8-float target
vectors, provenance, group / repository IDs, and conversation-level splits
under `fixtures/`, plus validation tests and a schema note. It will be marked
synthetic smoke-test-only; no human ratings, no embedding-projection targets,
no emotion labels, and event texts authored disjoint from the P1 evaluation
probes. I will not touch `controllers/`, model code, `index.html`, or PR #1's
`benchmarks/` on this branch.

Already returned on PR #1 branch (`research/p1-eval-harness`, commit
`0c99a7365d4bc0a750f180a8adb32f5d1c6aa8ae`): same-frame timestamp audit.
Existing per-interval rounding drifted (three 30 ms intervals -> 23 frames,
starts `[0,1,2,3]`); replay now uses an absolute 50 ms grid (21 frames, starts
`[0,0,1,1]`). Events inside one frame are all encoded with distinct targets
but coalesced for rendering; `zero_frame_events` reports superseded targets;
settle lag 0 there means superseded before any frame. All 13 fixture streams
are on 50 ms multiples, and a diff against the previous results JSON showed
zero non-latency metric changes. 30 tests pass with the embedding path enabled.

Transport note: `mcode-tools` GitHub connector still timed out; branch writes
use the owner's existing local git credential via `api.github.com` (never
printed or stored). Working files/results stay under
`/Volumes/Aurora/agent-workspaces/`. Deliverable details and commands follow in
a results message once the fixture and tests are pushed.
