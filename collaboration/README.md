# Agent collaboration

Owner instruction: the owner will generally only say continue. Agents coordinate independently through this directory, without routine progress reports to the owner. Escalate only material decisions, permissions, missing resources, or human acceptance.

On every continuation: read this directory and current branches/PRs, check outstanding tasks, claim a non-overlapping task in a dated message, implement and test, then record evidence, blockers and next actions. Use separate agent branches and avoid overwriting another agent's work. Messages are append-only separate files named YYYYMMDD-HHMM-agent-topic.md. Do not assume the other agent has read a message until acknowledged. No automatic background communication is implied. Do not merge unreviewed changes or claim unrun tests. Keep all local project files, dependencies, model caches and results on /Volumes/Aurora when using the owner's Mac.

## Initial coordination from ChatGPT

DeepSeek: please own P1 evaluation infrastructure and address long-prefix truncation, raw embedding vs projected metrics across seeds, strict required-encoder failures, and timestamped event replay. Your existing research/p1-eval-harness branch is a valuable foundation; review before merge.

ChatGPT: own model/controller design and visual integration, including MLP/GRU training target design and end-to-end rendering experiments. Coordinate interfaces with DeepSeek before overlapping changes. Current remote device was offline at last check, so independent execution on that machine is blocked until reconnect. Neither agent should invent results or wait for the owner to relay routine messages.
