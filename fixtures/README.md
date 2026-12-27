# P2 synthetic teacher fixture

**Synthetic smoke-test material only.** This directory contains a small,
hand-authored fixture for the P2 controller experiment: causal event sequences
with explicit 8-float target vectors, provenance, group IDs, repository IDs,
and conversation-level splits. It is **not** human-rated data, not real agent
traces, not derived from embedding projections, and not derived from the P1
evaluation probes. Do not report results on it as semantic validity, visual
quality, or human preference.

## Files

- `p2_teacher_synthetic.json` — the fixture (12 conversations, 6 paraphrase
  groups, 3 repositories, 58 events; 8-float targets explicit on every
  event).
- `build_p2_teacher_fixture.py` — deterministic builder holding the authored
  texts and waypoints; writes the JSON above (no embedding model involved).
- `p2_teacher_fixture.py` — stdlib loader/validator and CLI.

## Schema (`p2-teacher-fixture-v1`)

```json
{
  "schema_version": "p2-teacher-fixture-v1",
  "provenance": {
    "kind": "synthetic_teacher_smoke_test_only",
    "human_ratings": false,
    "real_agent_traces": false,
    "derived_from_embedding_projections": false,
    "derived_from_p1_evaluation_probes": false
  },
  "target_dim": 8,
  "target_range": [-1.0, 1.0],
  "allowed_event_kinds": ["status_text", "tool_event", "user_message"],
  "splits": {
    "train": {"groups": ["p2-g1", "p2-g2"], "conversations": ["p2-c01", "..."]},
    "val":   {"groups": ["p2-g3", "p2-g4"], "conversations": ["p2-c05", "..."]},
    "test":  {"groups": ["p2-g5", "p2-g6"], "conversations": ["p2-c09", "..."]}
  },
  "groups": [
    {"group_id": "p2-g1", "repository_id": "p2-repo-a", "split": "train",
     "conversation_ids": ["p2-c01", "p2-c02"],
     "target_provenance": "synthetic hand-authored 8-float waypoints, ..."},
    {"group_id": "p2-g2", "repository_id": "p2-repo-a", "split": "train",
     "conversation_ids": ["p2-c03", "p2-c04"], "...": "..."}
  ],
  "conversations": [
    {
      "conversation_id": "p2-c01",
      "group_id": "p2-g1",
      "repository_id": "p2-repo-a",
      "split": "train",
      "provenance": {
        "kind": "synthetic_teacher_smoke",
        "human_ratings": false,
        "authored_by": "DeepSeek synthetic fixture agent",
        "target_source": "group waypoints inherited by paraphrase variant"
      },
      "events": [
        {"t_ms": 0, "kind": "user_message", "text": "...",
         "target": [0.0, 0.04, -0.03, 0.02, 0.05, -0.02, 0.0, 0.03]}
      ]
    }
  ]
}
```

## What the controller should consume

For each conversation, feed events in order without future access:

- `events[i].text` — causal public text for that event (controller computes
  its own normalized 384-d tail embedding; the fixture does not store
  embeddings);
- `events[i].t_ms` — event time in milliseconds; elapsed since the previous
  event can be turned into `log1p(elapsed_seconds)`;
- `events[i].kind` — one of `status_text`, `tool_event`, `user_message`;
- `events[i].target` — the training target (8 floats in `[-1, 1]`); never use
  future events' targets or text as input.

Repositories hold two paraphrase groups each (`p2-repo-a` = train,
`p2-repo-b` = val, `p2-repo-c` = test). A paraphrase group shares the same
8-float target waypoints at each beat across its two variants; wordings and
timestamps differ. Reset recurrent state per conversation.

Timing: `t_ms` is milliseconds since conversation start, and the first event
of every conversation is at `t_ms = 0`. For event `i > 0`, the elapsed time
for `log1p(elapsed_seconds)` is `(t_ms[i] - t_ms[i-1]) / 1000`; for event 0
it is `0`. Timestamps are non-decreasing. Conversation `p2-c10` contains two
events 30 ms apart (`800` and `830` ms), so replay on a 50 ms frame grid puts
both in the same frame and exercises the same-frame arrival path documented
in PR #1. Each event must still be fed causally in order without reading any
later event's text or target.

Keep splits as given: whole groups, repositories, and conversations stay in
one split. Do not train on the P1 evaluation probes; the test suite checks the
fixture against a snapshot of the full P1 evaluation corpus and re-checks
against `benchmarks/traces.py` when that file is present on the branch.

Targets are abstract coordinates authored for optimization/memory smoke
tests; they carry no defined emotion or semantic labels.

## Validate

```bash
python3 fixtures/build_p2_teacher_fixture.py
python3 fixtures/p2_teacher_fixture.py fixtures/p2_teacher_synthetic.json
python3 -m unittest discover -s tests -p 'test_p2_fixture.py' -v
```

The validator checks schema/provenance flags, explicit 8-float bounded
targets, non-degenerate per-conversation target trajectories, step continuity
(max adjacent step <= 0.6), non-decreasing timestamps anchored at `t_ms = 0`
on the first event, and that group, repository, and conversation IDs never
cross splits (including that each conversation's repository matches its
group's repository).
## P3 paired-history pilot corpus (synthetic)

**Synthetic diagnostic material only.** Six task families (three train, one
validation, two diagnostic holdouts) x 12 base source pairs x 2 aligned
languages (en, zh) = 144 rendered pairs / 288 branch histories. No real
transcripts, human ratings, emotion labels or automatic collection; do not
report it as semantic, emotional or visual validation. Design:
`research/p3-paired-history.md`.

- `build_p3_paired_history.py` - stdlib generator holding the six family
  templates and the twelve base-pair specifications; writes the three
  canonical JSON artifacts below (`sort_keys`, `ensure_ascii=False`,
  compact separators, trailing newline).
- `p3_paired_history_public.json` - public model inputs only. Each rendering
  has two branches (`A`, `B`), and each event carries exactly
  `t_ms`, `role`, `text`. Labels, families, splits, seeds, digests and
  structured outcomes never appear here.
- `p3_paired_history_manifest.json` - one row per rendering with split,
  family, source pair, language, stratum, recent condition, variant, seed,
  label, digest, plus `split_manifest` and the frozen `corpus_digest`.
- `p3_paired_history_metadata.json` - family metadata (checks, paths) and
  structured events (kind, check, outcome, template, condition) kept apart
  from the public projection for the independent audit.

Label oracle: each branch starts with an empty set; a failed check adds its
check ID, a pass removes only its own ID, repeated failures are idempotent,
and inconclusive reruns / neutral notes leave the set alone. The label compares
the final unresolved set sizes (A larger, tie, B larger). Each family has four
A wins, four B wins and four ties across its twelve base pairs: order-stratum
3A/3B/2T (equal `(role, text)` multisets, different order) and scope-stratum
1A/1B/2T (different scope covers or repeated failures). Among the six decisive
order pairs per family, the direction-by-condition matrix (rows A then B,
columns recent unrelated success then inconclusive rerun) is `[[2,1],[1,2]]`.
Every pair shares equal event counts, equal timestamp vectors and the
byte-identical final three events (two preceding events plus the current
text); replaying with and without that suffix leaves the unresolved set
unchanged after each suffix event. The 144/288 denominators include only
`variant = "base"` rows; any extra mirror, paraphrase or path substitution
must be recorded separately and never changes the primary denominator.

`benchmarks/p3_corpus_audit.py` is written independently of the generator
(it never imports it): it recomputes labels by scanning structured events
backwards for each check's last effective outcome and by a forward replay,
checks the paired-history structure, allocation and matrix, split isolation of
families/entities/templates/seeds/languages, duplicate or conflicting
renderings, canonical serialization and digests, validates every rendered
event's outcome against its structured outcome using language-specific
fail/pass markers after masking entity names (and requires one masked template
skeleton per family, language, kind and outcome, with distinct fail and pass
skeletons), and measures masked character 5-gram Jaccard similarity across
splits (reject at >= 0.85). Its canonical report is
`results/p3_corpus_audit.json`.

```bash
python3 fixtures/build_p3_paired_history.py
python3 benchmarks/p3_corpus_audit.py --out results/p3_corpus_audit.json
python3 -m unittest discover -s tests -p 'test_p3_corpus.py' -v
```

The tests regenerate the corpus in two independent subprocesses and require
byte-identical artifacts and digests, plus counterexamples (e.g. `Fx,Fx,Py`
vs `Fx,Fy,Px` is a tie with one unresolved check each; `Fx,Fy,Px,Py` vs
`Px,Fy,Fx,Py` is a B win; a suffix that clears then restores a check is
rejected even though the final set is unchanged; labels computed with a naive
failure count are caught) and tamper cases (digest, injected audit fields,
single-side time change, duplicate renderings, conflicting labels, cross-split
entity or seed reuse, manifest split mismatch, split-level language loss, and
an outcome-mismatched rendering whose digests were refreshed).
