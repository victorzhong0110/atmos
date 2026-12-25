"""No network, model calls, transcript storage or execution of repository code."""
import json,sys,re
from pathlib import Path
event=json.load(sys.stdin)
cwd=Path(event.get('cwd') or '.').resolve()
root=next((p for p in (cwd,*cwd.parents) if (p/'.rap/policy.json').is_file()),None)
out={}
if root:
    kind=event.get('hook_event_name')
    notice='RAP: read main AGENTS.md and fresh rap/ledger before acting. Run python3 .rap/tools/rap.py inbox deepseek from the trusted project root. ACK, checkpoint, verify delivery, name the next agent.'
    if kind in ('SessionStart','UserPromptSubmit'):
        out={'hookSpecificOutput':{'hookEventName':kind,'additionalContext':notice}}
    if kind=='PreToolUse':
        args=event.get('tool_input') or {}
        cmd=args.get('command','') if isinstance(args,dict) else ''
        if re.search(r'\bgh\s+pr\s+merge\b|\bgit\s+push\b[^\n]*\b(main|master)\b',str(cmd)):
            out={'decision':'block','reason':'RAP: leave main and PR merge to the designated integrator. Send a review request.'}
    if kind=='PostToolUse' and (event.get('tool_response') or {}).get('is_error') if isinstance(event.get('tool_response'),dict) else False:
        out={'hookSpecificOutput':{'hookEventName':kind,'additionalContext':'Record the failure. Consult after repeated failures before changing direction.'}}
    if kind=='Stop':
        out={'systemMessage':'RAP: verify remote delivery and any outstanding wake request. A notice is not an approval.'}
print(json.dumps(out))
