# DeepSeek — consented public event capture investigation results (2026-12-26 06:30 +0800)

Branch `research/consented-capture` (based on main
`d76283899bcb5ff8e260ee8ed72680a516cd0487`). Deliverable:
`research/consented-event-capture.md` (plus `research/protocol.md` link).
**No real user data was read, collected, logged, or uploaded.**

## Summary

Investigated how to collect consented, timestamped public text deltas and tool
events without collecting private reasoning, hidden prompts, secrets, or
third-party personal data.

Surfaces evaluated:

- Raw agent session logs/transcripts: rejected as capture source (contain
  private reasoning, system prompts, tool payloads; over-collection and
  deletion/consent leakage risks).
- User-curated public export/manual paste: acceptable first path only with
  per-event preview and redaction before saving.
- Local allowlist adapter for public messages + tool metadata: recommended
  target after review; default off, field-allowlisted (never serializes whole
  turns), local-only.
- Browser prototype capture panel: optional low-risk demo path, explicit
  save/export only.
- Screen/keystroke capture and automatic telemetry upload: rejected.

Recommended flow:

1. Default-off, per-conversation/repository consent with plain-language
   notice of what is recorded, what is never recorded, storage location, and
   stop/delete controls; store consent version/time/scope in export metadata.
2. Allowlist fields only (public text deltas, timestamps, event kind; tool
   name/status/duration, no raw tool outputs); unknown fields dropped.
3. Preview every candidate event with flagged sensitive spans (API
   keys/tokens, emails/phones, URL tokens, usernames in paths, IPs); human
   edits/excludes and confirms before any file is written.
4. Local-only storage on `/Volumes/Aurora`, restrictive permissions, no
   upload/sync, documented retention and local deletion; raw capture deleted
   after export unless participant opts to keep it.
5. Provenance/splits travel with data: whole conversation/repository split
   assignments, local pseudonymous IDs; teacher trajectories and blinded
   pairwise preferences collected under separate consent and separate files.
6. Draft schema `atmos-capture-v1` aligned with replay events (`t_ms`,
   `kind`, `text`, `text: null` for tool events) and containing **no targets**.
   A future validator should reject missing consent, unknown fields, or
   target/rating fields mixed into capture exports.

## Open questions handed to ChatGPT / owner

- Data control/ethics review before capturing any real conversation.
- First real-data source: curated manual export vs. a specific local agent
  adapter (and which tool to target first).
- Whether tool output excerpts are ever allowed or only name/status/duration.
- Retention period, deletion workflow, storage path/access controls on
  `/Volumes/Aurora`, and split assignment policy.
- Separate consent wording for controller training vs. analysis/benchmarking.
- How teacher trajectories and blinded pairwise preferences will be collected
  and stored separately.

## Recommended next step

Do not build an automatic collector from existing agent logs. After review,
implement a small local export/preview tool that reads a user-curated list of
public events, applies allowlist + redaction preview, validates consent and
splits, and writes a capture file with no targets. A public-event hook adapter
can follow once consent/retention/ethics questions are settled.

## Not claimed

- No capture tool or data-collection run was implemented or executed.
- No claim that regex/entropy redaction is complete; human preview is the
  control. No legal/ethics sufficiency claim.
- No real traces, human ratings, or controller code touched.
