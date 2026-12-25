#!/usr/bin/env python3
"""Loader and validator for the synthetic P2 teacher fixture (stdlib only)."""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent / "p2_teacher_synthetic.json"
REQUIRED_SPLITS = {"train", "val", "test"}
MAX_TARGET_STEP = 0.6


def load_fixture(path=DEFAULT_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _is_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def validate_fixture(data: dict) -> dict:
    """Validate schema, provenance, splits, and explicit 8-float targets.

    Raises ``ValueError`` with a specific message on the first violation.
    Returns a summary dictionary for logs and tests.
    """
    if data.get("schema_version") != "p2-teacher-fixture-v1":
        raise ValueError("schema_version must be p2-teacher-fixture-v1")

    provenance = data.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("top-level provenance is required")
    if provenance.get("kind") != "synthetic_teacher_smoke_test_only":
        raise ValueError("provenance.kind must mark synthetic smoke test")
    for flag in (
        "human_ratings",
        "real_agent_traces",
        "derived_from_embedding_projections",
        "derived_from_p1_evaluation_probes",
    ):
        if provenance.get(flag) is not False:
            raise ValueError(f"provenance.{flag} must be false")

    dim = data.get("target_dim")
    if dim != 8:
        raise ValueError("target_dim must be 8")
    target_range = data.get("target_range")
    if target_range != [-1.0, 1.0]:
        raise ValueError("target_range must be [-1.0, 1.0]")
    low, high = target_range
    allowed_kinds = set(data.get("allowed_event_kinds") or [])
    if not allowed_kinds:
        raise ValueError("allowed_event_kinds must be non-empty")

    splits = data.get("splits")
    if not isinstance(splits, dict) or set(splits) != REQUIRED_SPLITS:
        raise ValueError("splits must contain exactly train, val, test")
    for split_name, split_entry in splits.items():
        if not isinstance(split_entry, dict):
            raise ValueError(f"splits.{split_name} must be an object")
        for key in ("groups", "conversations"):
            if not split_entry.get(key):
                raise ValueError(f"splits.{split_name}.{key} must be non-empty")

    conversations = data.get("conversations")
    if not isinstance(conversations, list) or not conversations:
        raise ValueError("conversations must be a non-empty list")

    group_split = {}
    group_repo = {}
    repo_split = {}
    conv_split = {}
    group_variants = {}
    split_groups = {s: set() for s in REQUIRED_SPLITS}
    split_convs = {s: set() for s in REQUIRED_SPLITS}
    kind_counts = Counter()
    event_count = 0
    max_step = 0.0
    max_abs = 0.0

    seen_ids = set()
    for conversation in conversations:
        cid = conversation.get("conversation_id")
        if not cid or cid in seen_ids:
            raise ValueError(f"missing or duplicate conversation_id: {cid!r}")
        seen_ids.add(cid)
        gid = conversation.get("group_id")
        repo = conversation.get("repository_id")
        split = conversation.get("split")
        if not gid or not repo:
            raise ValueError(f"{cid}: group_id and repository_id are required")
        if split not in REQUIRED_SPLITS:
            raise ValueError(f"{cid}: invalid split {split!r}")

        # Whole-group / repo / conversation split isolation.
        for mapping, key, label in (
            (group_split, gid, "group"),
            (repo_split, repo, "repository"),
            (conv_split, cid, "conversation"),
        ):
            if key in mapping and mapping[key] != split:
                raise ValueError(
                    f"{label} {key!r} crosses splits: "
                    f"{mapping[key]} and {split}"
                )
            mapping[key] = split
        split_groups[split].add(gid)
        split_convs[split].add(cid)
        group_variants.setdefault(gid, []).append(cid)

        conv_prov = conversation.get("provenance")
        if not isinstance(conv_prov, dict) or conv_prov.get(
            "kind"
        ) != "synthetic_teacher_smoke":
            raise ValueError(f"{cid}: conversation provenance must be synthetic")
        if conv_prov.get("human_ratings") is not False:
            raise ValueError(f"{cid}: human_ratings must be false")

        events = conversation.get("events")
        if not isinstance(events, list) or not events:
            raise ValueError(f"{cid}: events must be a non-empty list")
        previous_t = None
        for index, event in enumerate(events):
            event_count += 1
            if not isinstance(event, dict):
                raise ValueError(f"{cid}[{index}]: event must be an object")
            t_ms = event.get("t_ms")
            if (
                not isinstance(t_ms, (int, float))
                or isinstance(t_ms, bool)
                or not math.isfinite(t_ms)
                or t_ms < 0
            ):
                raise ValueError(f"{cid}[{index}]: invalid t_ms {t_ms!r}")
            if index == 0 and t_ms != 0:
                raise ValueError(f"{cid}[0]: first event t_ms must be 0")
            if previous_t is not None and t_ms < previous_t:
                raise ValueError(f"{cid}[{index}]: timestamps decrease")
            previous_t = t_ms
            kind = event.get("kind")
            if kind not in allowed_kinds:
                raise ValueError(f"{cid}[{index}]: unknown kind {kind!r}")
            kind_counts[kind] += 1
            text = event.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{cid}[{index}]: text must be non-empty")
            target = event.get("target")
            if not isinstance(target, list) or len(target) != 8:
                raise ValueError(
                    f"{cid}[{index}]: target must be an explicit 8-float list"
                )
            for value in target:
                if not _is_number(value):
                    raise ValueError(
                        f"{cid}[{index}]: target contains non-finite value"
                    )
                if value < low or value > high:
                    raise ValueError(
                        f"{cid}[{index}]: target {value} outside [{low}, {high}]"
                    )
                max_abs = max(max_abs, abs(float(value)))
            if index > 0:
                previous = events[index - 1]["target"]
                step = max(abs(a - b) for a, b in zip(target, previous))
                max_step = max(max_step, step)
                if step > MAX_TARGET_STEP:
                    raise ValueError(
                        f"{cid}[{index}]: target step {step:.3f} exceeds "
                        f"{MAX_TARGET_STEP}"
                    )
        targets = [event["target"] for event in events]
        trajectory_range = max(
            max(col) - min(col) for col in zip(*targets)
        )
        if trajectory_range < 0.1:
            raise ValueError(f"{cid}: target trajectory is degenerate")

    groups = data.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("groups must be a non-empty list")
    group_ids = set()
    for group in groups:
        gid = group.get("group_id")
        if not gid or gid in group_ids:
            raise ValueError(f"missing or duplicate group_id: {gid!r}")
        group_ids.add(gid)
        if group.get("split") != group_split.get(gid):
            raise ValueError(f"group {gid}: split mismatch")
        group_repo[gid] = group.get("repository_id")
        if group.get("repository_id") not in repo_split or (
            repo_split[group["repository_id"]] != group_split[gid]
        ):
            raise ValueError(f"group {gid}: repository split mismatch")
        listed = group.get("conversation_ids") or []
        if listed != group_variants.get(gid):
            raise ValueError(f"group {gid}: conversation_ids mismatch")
        if len(listed) < 2:
            raise ValueError(f"group {gid}: needs at least two paraphrase variants")

    if set(group_split) != group_ids:
        raise ValueError("conversations reference unknown groups")
    # Each conversation must belong to its group's repository (and split).
    for conversation in conversations:
        cid = conversation["conversation_id"]
        gid = conversation["group_id"]
        if conversation["repository_id"] != group_repo.get(gid):
            raise ValueError(
                f"{cid}: repository {conversation['repository_id']!r} "
                f"does not match group {gid!r} repository"
            )
    for split_name in REQUIRED_SPLITS:
        if split_groups[split_name] != set(splits[split_name]["groups"]):
            raise ValueError(f"splits.{split_name}.groups mismatch")
        if split_convs[split_name] != set(
            splits[split_name]["conversations"]
        ):
            raise ValueError(f"splits.{split_name}.conversations mismatch")

    # No overlapping paraphrase groups across splits (explicit check).
    for gid, variants in group_variants.items():
        splits_seen = {conv_split[cid] for cid in variants}
        if len(splits_seen) != 1:
            raise ValueError(f"paraphrase group {gid} crosses splits")

    return {
        "conversations": len(conversations),
        "groups": len(groups),
        "repositories": len(repo_split),
        "events": event_count,
        "splits": {
            s: {
                "groups": len(splits[s]["groups"]),
                "conversations": len(splits[s]["conversations"]),
                "events": sum(
                    len(c["events"])
                    for c in conversations
                    if c["split"] == s
                ),
            }
            for s in sorted(REQUIRED_SPLITS)
        },
        "event_kinds": dict(sorted(kind_counts.items())),
        "max_abs_target": max_abs,
        "max_target_step": max_step,
        "target_dim": dim,
    }


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    path = Path(argv[0]) if argv else DEFAULT_PATH
    try:
        summary = validate_fixture(load_fixture(path))
    except (OSError, ValueError) as exc:
        print(f"INVALID: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
