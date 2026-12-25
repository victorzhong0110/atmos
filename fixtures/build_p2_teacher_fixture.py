#!/usr/bin/env python3
"""Build the synthetic P2 teacher fixture (smoke-test-only data).

All event texts and 8-float target waypoints are hand-authored here. The
script writes explicit JSON so downstream controller code consumes static
values; no embedding model, projection, or emotion label is used.

Run from the repository root:
    python3 fixtures/build_p2_teacher_fixture.py
"""
from __future__ import annotations

import json
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent / "p2_teacher_synthetic.json"

# Six paraphrase groups, each with two reworded conversations. Splits keep
# every group, repository, and conversation whole. Targets are abstract 8-d
# control coordinates, shared by the two variants of a group at each beat.
GROUPS = [
    {
        "group_id": "p2-g1",
        "repository_id": "p2-repo-a",
        "split": "train",
        "kinds": [
            "user_message",
            "status_text",
            "tool_event",
            "status_text",
            "status_text",
        ],
        "waypoints": [
            [0.00, 0.04, -0.03, 0.02, 0.05, -0.02, 0.00, 0.03],
            [0.18, -0.12, 0.10, -0.15, 0.22, 0.08, -0.18, 0.14],
            [0.42, -0.30, 0.28, -0.34, 0.12, -0.16, -0.32, 0.36],
            [0.26, -0.08, 0.12, -0.12, -0.06, 0.12, -0.14, 0.20],
            [0.06, 0.10, -0.08, 0.04, -0.18, 0.22, 0.08, 0.02],
        ],
        "variants": [
            {
                "conversation_id": "p2-c01",
                "times": [0, 900, 2300, 4100, 6200],
                "texts": [
                    "Opening the latency dashboard for the payments service.",
                    "The p99 curve climbs sharply after the connection pool change.",
                    "Collecting traces from the gateway to find where sockets queue.",
                    "Adding a short warmup probe before live traffic reaches the pool.",
                    "The latest rollout shows the latency curve back near its baseline.",
                ],
            },
            {
                "conversation_id": "p2-c02",
                "times": [0, 1100, 2600, 4500, 6800],
                "texts": [
                    "Pulling up the payments service latency charts now.",
                    "After the pool rollout, the p99 line jumps much higher.",
                    "Reading gateway span logs to locate the socket waiting point.",
                    "Introducing a warmup check ahead of production requests.",
                    "With the new rollout, response times settle near the earlier level.",
                ],
            },
        ],
    },
    {
        "group_id": "p2-g2",
        "repository_id": "p2-repo-a",
        "split": "train",
        "kinds": [
            "user_message",
            "status_text",
            "tool_event",
            "status_text",
        ],
        "waypoints": [
            [-0.04, 0.06, 0.02, -0.05, 0.03, 0.04, -0.04, 0.01],
            [-0.20, 0.24, -0.12, 0.18, -0.16, 0.20, 0.10, -0.18],
            [-0.38, 0.42, -0.26, 0.36, -0.30, 0.34, 0.22, -0.32],
            [-0.16, 0.18, -0.08, 0.14, -0.10, 0.12, 0.06, -0.10],
        ],
        "variants": [
            {
                "conversation_id": "p2-c03",
                "times": [0, 800, 2100, 3600],
                "texts": [
                    "Planning the billing table migration onto a fresh read replica.",
                    "The backfill query is taking far longer than the rehearsal predicted.",
                    "Checking replica lag and index build progress in the console.",
                    "Switching the reporting reads to the replica after lag drops.",
                ],
            },
            {
                "conversation_id": "p2-c04",
                "times": [0, 1000, 2500, 4200],
                "texts": [
                    "Preparing to move the billing records to a second read replica.",
                    "Our timed rehearsal underestimated how long the copy step needs.",
                    "Inspecting replication delay and index completion metrics.",
                    "Pointing report queries at the replica once the delay clears.",
                ],
            },
        ],
    },
    {
        "group_id": "p2-g3",
        "repository_id": "p2-repo-b",
        "split": "val",
        "kinds": [
            "user_message",
            "status_text",
            "tool_event",
            "status_text",
            "status_text",
        ],
        "waypoints": [
            [0.02, -0.03, 0.04, 0.00, -0.02, 0.05, 0.01, -0.04],
            [0.14, 0.16, -0.10, 0.12, 0.18, -0.12, 0.20, -0.16],
            [0.30, 0.34, -0.24, 0.28, 0.36, -0.26, 0.40, -0.30],
            [0.18, 0.20, -0.12, 0.16, 0.22, -0.14, 0.24, -0.18],
            [0.04, 0.06, -0.02, 0.05, 0.08, -0.03, 0.07, -0.05],
        ],
        "variants": [
            {
                "conversation_id": "p2-c05",
                "times": [0, 700, 1900, 3300, 5200],
                "texts": [
                    "Reviewing the retry policy for the email delivery queue.",
                    "A burst of provider timeouts filled the retry lane with stale jobs.",
                    "Inspecting queue depth and the oldest messages in the dead-letter list.",
                    "Adding jittered backoff and capping attempts per recipient.",
                    "The latest send round cleared the queue with no leftover backlog.",
                ],
            },
            {
                "conversation_id": "p2-c06",
                "times": [0, 1200, 2400, 3900, 6000],
                "texts": [
                    "Looking over how the message queue handles delivery retries.",
                    "Provider timeouts piled stale tasks into the retry lane.",
                    "Reading queue length metrics and listing dead-letter entries.",
                    "Introducing randomized delays and a hard limit on retries.",
                    "Today's dispatch drained the backlog completely.",
                ],
            },
        ],
    },
    {
        "group_id": "p2-g4",
        "repository_id": "p2-repo-b",
        "split": "val",
        "kinds": [
            "user_message",
            "status_text",
            "tool_event",
            "status_text",
        ],
        "waypoints": [
            [-0.02, -0.04, 0.03, 0.05, -0.03, 0.01, 0.04, -0.02],
            [-0.12, -0.22, 0.18, 0.24, -0.16, 0.10, 0.22, -0.14],
            [-0.30, -0.40, 0.34, 0.42, -0.30, 0.20, 0.38, -0.26],
            [-0.16, -0.20, 0.16, 0.20, -0.14, 0.08, 0.18, -0.12],
        ],
        "variants": [
            {
                "conversation_id": "p2-c07",
                "times": [0, 600, 1700, 3000],
                "texts": [
                    "Checking the image upload pipeline after the weekend traffic dip.",
                    "Thumbnail workers are starving while full-size transcodes hog the pool.",
                    "Sampling worker queues and measuring per-stage wait times.",
                    "Splitting thumbnails and full-size jobs into separate worker pools.",
                ],
            },
            {
                "conversation_id": "p2-c08",
                "times": [0, 900, 2200, 3800],
                "texts": [
                    "Taking a look at the upload pipeline following a quiet weekend.",
                    "Full-resolution jobs crowd out thumbnail workers in the shared pool.",
                    "Gathering queue samples to see where stages stall.",
                    "Giving thumbnails their own worker pool away from large files.",
                ],
            },
        ],
    },
    {
        "group_id": "p2-g5",
        "repository_id": "p2-repo-c",
        "split": "test",
        "kinds": [
            "user_message",
            "status_text",
            "tool_event",
            "status_text",
            "status_text",
            "status_text",
        ],
        "waypoints": [
            [0.01, 0.02, -0.01, 0.03, 0.00, -0.02, 0.02, -0.01],
            [-0.15, -0.10, 0.12, 0.08, -0.14, 0.16, -0.10, 0.12],
            [-0.32, -0.24, 0.28, 0.20, -0.30, 0.34, -0.22, 0.28],
            [-0.18, -0.06, 0.14, 0.10, -0.16, 0.20, -0.08, 0.16],
            [0.08, 0.14, -0.12, -0.06, 0.10, -0.08, 0.12, -0.10],
            [0.04, 0.06, -0.05, -0.02, 0.05, -0.03, 0.06, -0.04],
        ],
        "variants": [
            {
                "conversation_id": "p2-c09",
                "times": [0, 500, 1500, 2800, 4300, 6100],
                "texts": [
                    "Beginning a full rebuild of the product search index.",
                    "Indexing throughput drops once the shard merge phase begins.",
                    "Profiling merge threads and checking disk read throughput.",
                    "Splitting the merge step into smaller background batches.",
                    "The partial index shows posting lists filling evenly across shards.",
                    "The rebuilt index serves fresh queries without lookup errors.",
                ],
            },
            {
                "conversation_id": "p2-c10",
                # 800 ms and 830 ms fall into the same 50 ms frame.
                "times": [0, 800, 830, 3200, 4800, 6500],
                "texts": [
                    "Starting to regenerate the search index from scratch.",
                    "Shard merging slows document indexing right after it starts.",
                    "Measuring merge worker load and storage read speed.",
                    "Breaking the merge into smaller batch jobs that run in background.",
                    "Across shards, the draft index fills its posting lists at a steady rate.",
                    "Queries against the new index return matches cleanly.",
                ],
            },
        ],
    },
    {
        "group_id": "p2-g6",
        "repository_id": "p2-repo-c",
        "split": "test",
        "kinds": [
            "user_message",
            "status_text",
            "tool_event",
            "status_text",
            "status_text",
        ],
        "waypoints": [
            [-0.01, 0.01, 0.02, -0.02, 0.03, -0.01, 0.00, 0.02],
            [0.12, -0.18, 0.20, -0.14, 0.16, -0.20, 0.18, -0.12],
            [0.28, -0.36, 0.40, -0.32, 0.34, -0.40, 0.38, -0.28],
            [0.16, -0.20, 0.22, -0.18, 0.18, -0.22, 0.20, -0.14],
            [0.03, -0.04, 0.05, -0.04, 0.04, -0.05, 0.05, -0.03],
        ],
        "variants": [
            {
                "conversation_id": "p2-c11",
                "times": [0, 400, 1300, 2500, 4200],
                "texts": [
                    "Mapping the scheduling logic for outbound notification jobs.",
                    "Digest sends bunch up at the top of every hour across all tenants.",
                    "Checking cron offsets and per-tenant send rates.",
                    "Spreading digest dispatch across the hour with jittered offsets.",
                    "Per-minute send volume now stays flat through the whole hour.",
                ],
            },
            {
                "conversation_id": "p2-c12",
                "times": [0, 700, 1600, 2900, 4700],
                "texts": [
                    "Looking at how outbound notification tasks get scheduled.",
                    "Hourly digest batches collide at the start of each hour for every tenant.",
                    "Inspecting schedule offsets and tenant throughput counters.",
                    "Distributing hourly digests with randomized start offsets.",
                    "Send traffic holds a steady pace minute by minute now.",
                ],
            },
        ],
    },
]


def build():
    splits = {"train": {"groups": [], "conversations": []},
              "val": {"groups": [], "conversations": []},
              "test": {"groups": [], "conversations": []}}
    groups = []
    conversations = []
    for group in GROUPS:
        gid = group["group_id"]
        split = group["split"]
        repo = group["repository_id"]
        waypoints = group["waypoints"]
        kinds = group["kinds"]
        splits[split]["groups"].append(gid)
        conv_ids = []
        for variant in group["variants"]:
            cid = variant["conversation_id"]
            conv_ids.append(cid)
            splits[split]["conversations"].append(cid)
            texts = variant["texts"]
            times = variant["times"]
            if not (len(texts) == len(times) == len(kinds) == len(waypoints)):
                raise SystemExit(f"length mismatch in {cid}")
            events = [
                {
                    "t_ms": int(times[i]),
                    "kind": kinds[i],
                    "text": texts[i],
                    "target": [float(value) for value in waypoints[i]],
                }
                for i in range(len(texts))
            ]
            conversations.append(
                {
                    "conversation_id": cid,
                    "group_id": gid,
                    "repository_id": repo,
                    "split": split,
                    "provenance": {
                        "kind": "synthetic_teacher_smoke",
                        "human_ratings": False,
                        "authored_by": "DeepSeek synthetic fixture agent",
                        "target_source": (
                            "group waypoints inherited by paraphrase variant"
                        ),
                    },
                    "events": events,
                }
            )
        groups.append(
            {
                "group_id": gid,
                "repository_id": repo,
                "split": split,
                "conversation_ids": conv_ids,
                "target_provenance": (
                    "synthetic hand-authored 8-float waypoints, one per beat, "
                    "shared by the paraphrase variants"
                ),
            }
        )
    return {
        "schema_version": "p2-teacher-fixture-v1",
        "created": "2026-12-26",
        "provenance": {
            "kind": "synthetic_teacher_smoke_test_only",
            "authored_by": ["DeepSeek synthetic fixture agent"],
            "human_ratings": False,
            "real_agent_traces": False,
            "derived_from_embedding_projections": False,
            "derived_from_p1_evaluation_probes": False,
            "target_semantics": (
                "Abstract 8-float control coordinates for optimization and "
                "memory smoke tests; no emotion labels or emotion-to-effect "
                "table."
            ),
            "target_generation": (
                "Each group has hand-authored 8-float target waypoints at "
                "consecutive beats; both paraphrase variants in the group "
                "inherit those beat targets. No embedding model or projection "
                "is used."
            ),
            "usage_constraints": (
                "Synthetic smoke test only. Do not report as human-rated, "
                "semantically validated, real agent data, or visual-quality "
                "evidence. Do not train on the P1 evaluation probes."
            ),
            "split_policy": (
                "Whole paraphrase groups, repositories, and conversations "
                "stay within one split; no group crosses splits."
            ),
        },
        "target_dim": 8,
        "target_range": [-1.0, 1.0],
        "allowed_event_kinds": sorted({k for g in GROUPS for k in g["kinds"]}),
        "splits": splits,
        "groups": groups,
        "conversations": conversations,
    }


def main() -> int:
    data = build()
    OUTPUT.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "wrote": str(OUTPUT),
                "conversations": len(data["conversations"]),
                "events": sum(
                    len(c["events"]) for c in data["conversations"]
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
