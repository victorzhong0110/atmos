# Consented public event capture — investigation note

Date: 2026-12-26. Status: design investigation only. **No real user data was
collected, read, logged, or uploaded during this task.**

## Question

How can Atmos collect timestamped public text deltas and tool events with
explicit consent and redaction, without collecting private reasoning, hidden
system prompts, secrets, or third-party personal data? The output must feed
the existing replay fixture format and preserve repository/conversation splits
for later controller evaluation.

## Constraints already in the repository

- `research/protocol.md`: "Record timestamped public text deltas and tool
  events, with explicit consent and redaction. Do not record private
  reasoning. Teacher trajectories are proposals, not ground truth. Collect
  blinded pairwise preferences after a short tutorial; include a
  no-background control for distraction."
- Split by complete conversation and repository, not individual tokens.
- Replay events are causal: `t_ms` plus public text (`None` allowed for
  idle/missing markers), or tool events; stored fixtures must not contain
  future access, private chain-of-thought, or hidden prompts.
- Local artifacts stay on `/Volumes/Aurora`; no default network/telemetry.

## Capture surfaces considered

| Surface | What it could capture | Main risks | Verdict |
| --- | --- | --- | --- |
| Agent raw session logs / transcripts | Everything by default, including private reasoning, system prompts, tool payloads | Over-collection; private reasoning and secrets are mixed in; hard to prove deletion; consent for one purpose leaks into another | **Reject as a capture source.** Do not copy, scrape, or parse raw logs into datasets. |
| User-visible export/curated paste (agent UI copy, manually selected messages) | Public assistant/user messages the person explicitly selects | Manual effort; easy to accidentally include private text; timestamps need reconstruction | **Acceptable first path** only with preview + redaction before saving. |
| Local allowlist adapter attached to an event stream (e.g., public-message + tool-status hooks) | Public text deltas, event timestamps, tool name/status/duration | Adapter bugs could leak extra fields; must be default-off and field-allowlisted | **Recommended target** for future implementation after review. |
| Browser prototype capture panel | Typed/pasted public text and replay interactions | Only covers manual use, not real agent runs; could still contain secrets if pasted | **Optional low-risk demonstration path**, explicit Save/Export only. |
| Screen/keystroke/audio recording | Raw everything | Massive over-collection, bystanders, private reasoning | **Reject.** |
| Auto analytics/telemetry upload | Usage events | No meaningful consent, network dependency, re-identification | **Reject.** |

## Recommended shape (local-first, opt-in, human-reviewed)

1. **Default off, per-conversation consent.** A capture session starts only
   when the person explicitly enables it for a named conversation/repository.
   Show a plain-language banner/checkbox: what is recorded (public text
   deltas, timestamps, tool metadata), what is never recorded (private
   reasoning, system prompts, hidden fields, credentials), where it is stored
   (local `/Volumes/Aurora` path), how to stop/delete. Record consent text
   version, timestamp, scope, and confirmation in the export metadata.
2. **Allowlist fields only.** The capture layer constructs new event objects
   from named public fields; it never serializes an agent turn/object
   wholesale. Unknown fields are dropped, not logged. Private reasoning,
   drafts, internal monologue, system/developer prompts, and tool raw payloads
   are not captured.
3. **Public text deltas + tool metadata.** Text events record only what the
   person could already see in the public conversation. Tool events record
   tool name, start/end timestamps, success/failure, and duration; tool
   output text is omitted by default. If a study later needs redacted tool
   output excerpts, require explicit per-event selection in the preview.
4. **Preview and redaction before persistence.** After a session stops (or at
   an explicit Export step), show every candidate event with timestamps and
   flagged spans (API keys/tokens/password-like strings, emails, phone
   numbers, URLs with query tokens, file paths containing usernames, IP
   addresses). The person edits or excludes events and must confirm before a
   file is written. Redaction is assistive, not a guarantee; the preview is
   the control.
5. **Local-only storage and deletion.** Keep exports on `/Volumes/Aurora` in
   a user-owned directory with restrictive permissions; no upload, sync, or
   background capture. Provide an obvious "stop capture" and a delete action
   that removes the session file and any temporary preview. Document retention
   (recommended default: delete raw capture after export/redaction unless
   the participant opts to keep it).
6. **Provenance and splits travel with the data.** Each export records
   `consent`, capture adapter/version, redaction actions (counts/categories,
   not secret values), source surface, and for each conversation its
   `conversation_id`, `repository_id`, and planned `split`. Splits are
   assigned by whole conversation/repository; paraphrases/groups cannot cross
   splits.
7. **Teacher trajectories and ratings stay separate.** If an artist/teacher
   authors control trajectories or a participant gives blinded pairwise
   preferences, collect those under a separate consent item and separate file.
   They are proposals/ratings, not ground truth, and must not be inferred
   automatically from the captured text.

## Proposed capture export schema (draft, not implemented)

Aligned with the replay/P2 schema but containing **no targets** (targets come
from a separately consented teacher or from the synthetic fixture):

```json
{
  "schema_version": "atmos-capture-v1",
  "capture": {
    "source": "public_text_export | adapter_hook | manual_paste",
    "adapter_version": "0.x",
    "consent": {
      "granted": true,
      "granted_at": "2026-12-26T06:00:00+08:00",
      "consent_text_version": "capture-consent-v1",
      "scope": "this conversation and repository only",
      "withdrawal": "stop capture; delete local file"
    },
    "collected_private_reasoning": false,
    "collected_system_prompts": false,
    "collected_tool_outputs": false,
    "redaction": {"reviewed_by_human": true, "categories_removed": ["api_key", "email"]}
  },
  "conversations": [
    {
      "conversation_id": "real-0001",
      "repository_id": "repo-pseudonym-a",
      "split": "train",
      "events": [
        {"t_ms": 0, "kind": "user_message", "text": "..."},
        {"t_ms": 12000, "kind": "status_text", "text": "..."},
        {"t_ms": 18500, "kind": "tool_event", "text": null,
         "tool": {"name": "search", "status": "ok", "duration_ms": 6500}}
      ]
    }
  ]
}
```

Notes on the draft:

- `t_ms` is relative to conversation start and non-decreasing, matching replay
  expectations. Tool events may use `text: null` (idle/missing marker in
  replay) and carry only public metadata.
- `repository_id` should be a local stable pseudonym unless the participant
  explicitly consents to the real name.
- A future validator should reject exports missing consent, containing unknown
  fields, or carrying target/rating fields in the same file.

## Privacy and security risks / mitigations

- **Accidental private reasoning capture:** strongest mitigation is the
  field allowlist (never serialize raw turn objects/log files) plus preview.
  Human reviewers must not paste system prompts or thinking blocks into text.
- **Secrets in public text:** tokens, passwords, connection strings, keys can
  appear in logs/status text. Redact assistively, require human confirmation;
  never log the matched secret value in reports.
- **Third-party data / bystanders:** conversations may include other people's
  messages or personal data. Require consent and minimization; prefer public
  repositories and pseudonymized IDs; exclude unrelated personal data.
- **Re-identification via repository/timing:** split IDs and quote fragments
  can identify authors; use local pseudonyms, avoid publishing raw captures,
  report aggregate metrics only unless explicit consent.
- **Tool metadata inference:** tool names and timings can reveal private
  workflow; keep minimal and reviewable.
- **Withdrawal:** deletion is local and immediate for session files; any
  already-exported training dataset needs a documented path to remove that
  conversation/repo and retrain or document non-use.
- **Model/memory leakage:** do not use capture data for training until a
  separate, explicit consent item covers that use; evaluation and training
  consent are not interchangeable.

## Open questions for ChatGPT / owner before implementation

1. Who owns/controls the collected data for this study, and is ethics/IRB or
   internal review needed before capturing any real conversation?
2. Is the first real-data target manual curated exports (slow but low risk),
   or a specific local agent integration with public-event hooks? Which
   tool/agent should the adapter target first?
3. Should tool output excerpts ever be captured, or only name/status/duration?
4. Acceptable retention period and deletion workflow for raw vs redacted
   captures?
5. Exact consent wording and whether separate consent is required for
   controller training vs. analysis/benchmarking.
6. Where should local capture files live on `/Volumes/Aurora` and which
   access controls/backups apply?
7. How will repository/conversation splits be assigned (by repo, time, or
   participant) to avoid leakage across train/val/test?
8. How will teacher trajectories and blinded pairwise preferences be collected
   and stored separately from public event captures?

## Recommended next step

Do not build an automatic collector from existing agent logs. First review
this note and the draft schema; then, if approved, implement a small local
export/preview tool that only reads a user-curated JSON/JSONL list of public
events, applies the allowlist + redaction preview, validates consent metadata
and splits, and writes a capture file with no targets. A hook-based adapter
can follow once the consent wording, storage location, retention, and ethics
review are settled.
