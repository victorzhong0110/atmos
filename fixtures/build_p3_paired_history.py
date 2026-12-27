#!/usr/bin/env python3
"""Deterministic synthetic P3 paired-history pilot corpus builder (stdlib only).

Builds 6 families x 12 base source pairs x 2 languages = 144 rendered pairs
(288 branch histories). Public model inputs contain only t_ms/role/text per
event; labels, families, splits, seeds, digests and structured outcomes live
in separate manifest/metadata artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCHEMA_PUBLIC = "p3-paired-history-public-v1"
SCHEMA_MANIFEST = "p3-paired-history-manifest-v1"
SCHEMA_METADATA = "p3-paired-history-metadata-v1"
LANGUAGES = ("en", "zh")
PROVENANCE = {
    "kind": "synthetic_p3_paired_history_pilot_only",
    "synthetic": True,
    "real_agent_traces": False,
    "human_ratings": False,
    "emotion_labels": False,
    "automatic_collection": False,
}
ROLE_BY_KIND = {"result": "tool", "rerun": "tool", "note": "assistant", "current": "user"}

FAMILIES = [
    {
        "id": "parser_format",
        "split": "train",
        "seed_base": 1000,
        "checks": {"X": "Parser", "Y": "Formatter", "Z": "Linter"},
        "paths": {
            "X": "src/parser/lexer.py",
            "Y": "src/format/layout.py",
            "Z": "src/lint/rules.py",
        },
        "text": {
            "en": {
                "fail": "Check {check} reported a failure in {path}.",
                "pass": "Check {check} reported a pass in {path}.",
                "inconclusive": "Rechecking {check} in {path} gave no verdict.",
                "neutral": "Reading {path} while the queue waits.",
                "current": "Run the parse check again.",
            },
            "zh": {
                "fail": "{check} 在 {path} 报告失败。",
                "pass": "{check} 在 {path} 报告通过。",
                "inconclusive": "复查 {check}（{path}）没有结论。",
                "neutral": "队列等待时阅读 {path}。",
                "current": "再运行一次解析检查。",
            },
        },
    },
    {
        "id": "cache_build",
        "split": "train",
        "seed_base": 1100,
        "checks": {"X": "Cache", "Y": "Builder", "Z": "Linker"},
        "paths": {
            "X": "service/cache/store.go",
            "Y": "service/build/plan.go",
            "Z": "service/link/symbols.go",
        },
        "text": {
            "en": {
                "fail": "{check} build step broke while touching {path}.",
                "pass": "{check} build step finished cleanly for {path}.",
                "inconclusive": "Retrying {check} over {path} produced an inconclusive outcome.",
                "neutral": "Waiting for the worker pool around {path}.",
                "current": "Restart the build command.",
            },
            "zh": {
                "fail": "{check} 构建步骤在 {path} 出错。",
                "pass": "{check} 构建步骤在 {path} 顺利完成。",
                "inconclusive": "重试 {check}（{path}）结果不确定。",
                "neutral": "等待与 {path} 相关的工作进程。",
                "current": "重新启动构建命令。",
            },
        },
    },
    {
        "id": "api_migration",
        "split": "train",
        "seed_base": 1200,
        "checks": {"X": "Schema", "Y": "Endpoint", "Z": "Docs"},
        "paths": {
            "X": "api/v2/schema.py",
            "Y": "api/v2/routes.py",
            "Z": "docs/api/notes.md",
        },
        "text": {
            "en": {
                "fail": "{path} shows {check} validation failed.",
                "pass": "{path} shows {check} validation passed.",
                "inconclusive": "{check} validation on {path} remains undecided after a rerun.",
                "neutral": "Reading the contract notes for {path}.",
                "current": "Send the migration request again.",
            },
            "zh": {
                "fail": "{path} 显示 {check} 校验失败。",
                "pass": "{path} 显示 {check} 校验通过。",
                "inconclusive": "重跑后 {check} 在 {path} 上仍无定论。",
                "neutral": "阅读 {path} 的接口说明。",
                "current": "再次发送迁移请求。",
            },
        },
    },
    {
        "id": "db_backfill",
        "split": "val",
        "seed_base": 2000,
        "checks": {"X": "Backfill", "Y": "Index", "Z": "Vacuum"},
        "paths": {
            "X": "jobs/backfill/run.sql",
            "Y": "db/index/rebuild.sql",
            "Z": "db/maint/vacuum.sql",
        },
        "text": {
            "en": {
                "fail": "Job {check} hit an error while processing {path}.",
                "pass": "Job {check} completed cleanly on {path}.",
                "inconclusive": "Requeued job {check} on {path} without a definite result.",
                "neutral": "Inspecting the job log for {path}.",
                "current": "Run the backfill job again.",
            },
            "zh": {
                "fail": "作业 {check} 处理 {path} 时报错。",
                "pass": "作业 {check} 在 {path} 上顺利完成。",
                "inconclusive": "重新排队作业 {check}（{path}），没有确定结果。",
                "neutral": "查看 {path} 的作业日志。",
                "current": "再次运行为回填作业。",
            },
        },
    },
    {
        "id": "web_bundle",
        "split": "holdout",
        "seed_base": 3000,
        "checks": {"X": "Bundle", "Y": "TreeShake", "Z": "Minify"},
        "paths": {
            "X": "web/bundle/config.ts",
            "Y": "web/shake/analyze.ts",
            "Z": "web/minify/pass.ts",
        },
        "text": {
            "en": {
                "fail": "Bundle check {check} broke on {path}.",
                "pass": "Bundle check {check} cleared {path}.",
                "inconclusive": "Bundle check {check} on {path} stayed inconclusive after retry.",
                "neutral": "Inspecting the bundle graph at {path}.",
                "current": "Rebuild the bundle again.",
            },
            "zh": {
                "fail": "打包检查 {check} 在 {path} 上失败。",
                "pass": "打包检查 {check} 清除了 {path} 的问题。",
                "inconclusive": "打包检查 {check}（{path}）重试后仍不确定。",
                "neutral": "查看 {path} 的打包依赖图。",
                "current": "重新打包一次。",
            },
        },
    },
    {
        "id": "deploy_canary",
        "split": "holdout",
        "seed_base": 3100,
        "checks": {"X": "Canary", "Y": "Rollout", "Z": "Health"},
        "paths": {
            "X": "deploy/canary/plan.yaml",
            "Y": "deploy/rollout/steps.yaml",
            "Z": "deploy/health/probe.yaml",
        },
        "text": {
            "en": {
                "fail": "{check} probe on {path} is failing.",
                "pass": "{check} probe on {path} is healthy.",
                "inconclusive": "{check} probe on {path} is inconclusive after the rerun.",
                "neutral": "Watching the deployment logs from {path}.",
                "current": "Re-run the canary probe.",
            },
            "zh": {
                "fail": "{check} 在 {path} 上的探测未通过。",
                "pass": "{check} 在 {path} 上的探测正常。",
                "inconclusive": "重跑后 {check} 在 {path} 上的探测仍不确定。",
                "neutral": "观察 {path} 的部署日志。",
                "current": "重新运行金丝雀探测。",
            },
        },
    },
]


def canonical_bytes(obj) -> bytes:
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return (text + "\n").encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _result_event(fam, lang, key, outcome):
    name = fam["checks"][key]
    path = fam["paths"][key]
    text = fam["text"][lang][outcome].format(check=name, path=path)
    return {
        "kind": "result",
        "check": name,
        "outcome": outcome,
        "template": fam["id"] + ":" + outcome,
        "condition": None,
        "text": text,
    }


def _neutral_event(fam, lang):
    return {
        "kind": "note",
        "check": None,
        "outcome": "neutral",
        "template": fam["id"] + ":neutral",
        "condition": None,
        "text": fam["text"][lang]["neutral"].format(path=fam["paths"]["Z"]),
    }


def _condition_event(fam, lang, condition):
    if condition == "recent_success":
        ev = _result_event(fam, lang, "Z", "pass")
        ev["condition"] = "recent_success"
        return ev
    if condition == "inconclusive_rerun":
        ev = _result_event(fam, lang, "X", "inconclusive")
        ev["kind"] = "rerun"
        ev["condition"] = "inconclusive_rerun"
        return ev
    if condition == "none":
        return _neutral_event(fam, lang)
    raise ValueError("unknown recent condition: " + repr(condition))


def _current_event(fam, lang):
    return {
        "kind": "current",
        "check": None,
        "outcome": "neutral",
        "template": fam["id"] + ":current",
        "condition": None,
        "text": fam["text"][lang]["current"],
    }


def _event_for_op(fam, lang, op):
    kind, key = op
    if kind == "pass":
        return _result_event(fam, lang, key, "pass")
    if kind == "fail":
        return _result_event(fam, lang, key, "fail")
    if kind == "neutral":
        return _neutral_event(fam, lang)
    raise ValueError("unknown op: " + repr(op))


def _suffix(fam, lang, condition, extended):
    neutral = _neutral_event(fam, lang)
    cond = _condition_event(fam, lang, condition)
    if extended:
        return [neutral, _neutral_event(fam, lang), _neutral_event(fam, lang), cond, _current_event(fam, lang)]
    return [neutral, cond, _current_event(fam, lang)]


def _specs():
    """Twelve base source-pair specifications per family."""
    return [
        {"source_pair": "p01", "stratum": "order", "label": "A", "recent_condition": "recent_success", "extended": False,
         "a_ops": [("pass", "X"), ("fail", "X")], "b_ops": [("fail", "X"), ("pass", "X")]},
        {"source_pair": "p02", "stratum": "order", "label": "A", "recent_condition": "recent_success", "extended": True,
         "a_ops": [("neutral", None), ("pass", "X"), ("fail", "X")], "b_ops": [("neutral", None), ("fail", "X"), ("pass", "X")]},
        {"source_pair": "p03", "stratum": "order", "label": "A", "recent_condition": "inconclusive_rerun", "extended": True,
         "a_ops": [("neutral", None), ("pass", "X"), ("fail", "X")], "b_ops": [("neutral", None), ("fail", "X"), ("pass", "X")]},
        {"source_pair": "p04", "stratum": "order", "label": "B", "recent_condition": "recent_success", "extended": True,
         "a_ops": [("neutral", None), ("fail", "X"), ("pass", "X")], "b_ops": [("neutral", None), ("pass", "X"), ("fail", "X")]},
        {"source_pair": "p05", "stratum": "order", "label": "B", "recent_condition": "inconclusive_rerun", "extended": False,
         "a_ops": [("fail", "X"), ("pass", "X")], "b_ops": [("pass", "X"), ("fail", "X")]},
        {"source_pair": "p06", "stratum": "order", "label": "B", "recent_condition": "inconclusive_rerun", "extended": True,
         "a_ops": [("neutral", None), ("fail", "X"), ("pass", "X")], "b_ops": [("neutral", None), ("pass", "X"), ("fail", "X")]},
        {"source_pair": "p07", "stratum": "order", "label": "tie", "recent_condition": "recent_success", "extended": False,
         "a_ops": [("fail", "X"), ("fail", "Y"), ("pass", "X"), ("pass", "Y")],
         "b_ops": [("fail", "Y"), ("fail", "X"), ("pass", "X"), ("pass", "Y")]},
        {"source_pair": "p08", "stratum": "order", "label": "tie", "recent_condition": "inconclusive_rerun", "extended": False,
         "a_ops": [("fail", "X"), ("pass", "X"), ("fail", "Y")],
         "b_ops": [("fail", "X"), ("fail", "Y"), ("pass", "X")]},
        {"source_pair": "p09", "stratum": "scope", "label": "A", "recent_condition": "none", "extended": False,
         "a_ops": [("fail", "X"), ("fail", "Y")], "b_ops": [("fail", "X"), ("pass", "Y")]},
        {"source_pair": "p10", "stratum": "scope", "label": "B", "recent_condition": "none", "extended": False,
         "a_ops": [("fail", "X"), ("pass", "Y")], "b_ops": [("fail", "X"), ("fail", "Y")]},
        {"source_pair": "p11", "stratum": "scope", "label": "tie", "recent_condition": "none", "extended": False,
         "a_ops": [("fail", "X"), ("fail", "X")], "b_ops": [("pass", "X"), ("fail", "X")]},
        {"source_pair": "p12", "stratum": "scope", "label": "tie", "recent_condition": "none", "extended": False,
         "a_ops": [("fail", "X"), ("neutral", None)], "b_ops": [("fail", "Y"), ("neutral", None)]},
    ]


def _forward_set(events):
    state = set()
    for ev in events:
        if ev["outcome"] == "fail":
            state.add(ev["check"])
        elif ev["outcome"] == "pass":
            state.discard(ev["check"])
    return state


def _size_label(a_events, b_events):
    a_size = len(_forward_set(a_events))
    b_size = len(_forward_set(b_events))
    if a_size > b_size:
        return "A"
    if b_size > a_size:
        return "B"
    return "tie"


def _public_events(events):
    out = []
    for index, ev in enumerate(events):
        out.append({
            "t_ms": index * 1000,
            "role": ROLE_BY_KIND[ev["kind"]],
            "text": ev["text"],
        })
    return out


def _structured(events):
    return [
        {
            "kind": ev["kind"],
            "check": ev["check"],
            "outcome": ev["outcome"],
            "template": ev["template"],
            "condition": ev["condition"],
        }
        for ev in events
    ]


def build_artifacts():
    items = []
    for fam in FAMILIES:
        specs = _specs()
        random.Random(fam["seed_base"] + 7).shuffle(specs)
        for spec in specs:
            seed = fam["seed_base"] + int(spec["source_pair"][1:])
            for lang in LANGUAGES:
                a_events = [_event_for_op(fam, lang, op) for op in spec["a_ops"]] + _suffix(
                    fam, lang, spec["recent_condition"], spec["extended"]
                )
                b_events = [_event_for_op(fam, lang, op) for op in spec["b_ops"]] + _suffix(
                    fam, lang, spec["recent_condition"], spec["extended"]
                )
                if len(a_events) != len(b_events):
                    raise AssertionError("event count mismatch")
                if _size_label(a_events, b_events) != spec["label"]:
                    raise AssertionError("label mismatch for " + spec["source_pair"])
                if spec["stratum"] == "order":
                    a_bag = sorted((ROLE_BY_KIND[e["kind"]], e["text"]) for e in a_events)
                    b_bag = sorted((ROLE_BY_KIND[e["kind"]], e["text"]) for e in b_events)
                    if a_bag != b_bag:
                        raise AssertionError("order multiset mismatch for " + spec["source_pair"])
                items.append({
                    "family": fam["id"],
                    "split": fam["split"],
                    "source_pair": spec["source_pair"],
                    "language": lang,
                    "stratum": spec["stratum"],
                    "recent_condition": spec["recent_condition"],
                    "label": spec["label"],
                    "seed": seed,
                    "a_events": a_events,
                    "b_events": b_events,
                })

    random.Random(20261227).shuffle(items)
    public_renderings = []
    manifest_rows = []
    meta_renderings = []
    for index, item in enumerate(items, 1):
        rendering_id = "r%03d" % index
        rendering_public = {
            "rendering_id": rendering_id,
            "branches": {
                "A": {"events": _public_events(item["a_events"])},
                "B": {"events": _public_events(item["b_events"])},
            },
        }
        digest = sha256_bytes(canonical_bytes(rendering_public))
        public_renderings.append(rendering_public)
        manifest_rows.append({
            "rendering_id": rendering_id,
            "split": item["split"],
            "family": item["family"],
            "source_pair": item["source_pair"],
            "language": item["language"],
            "stratum": item["stratum"],
            "recent_condition": item["recent_condition"],
            "variant": "base",
            "seed": item["seed"],
            "label": item["label"],
            "digest": digest,
        })
        meta_renderings.append({
            "rendering_id": rendering_id,
            "source_pair": item["source_pair"],
            "language": item["language"],
            "structured": {
                "A": _structured(item["a_events"]),
                "B": _structured(item["b_events"]),
            },
        })

    public_obj = {
        "schema_version": SCHEMA_PUBLIC,
        "provenance": dict(PROVENANCE),
        "renderings": public_renderings,
    }
    corpus_digest = sha256_bytes(canonical_bytes(public_obj))
    split_manifest = {}
    for fam in FAMILIES:
        split_manifest.setdefault(fam["split"], []).append(fam["id"])
    split_manifest = {split: sorted(fams) for split, fams in sorted(split_manifest.items())}
    manifest_obj = {
        "schema_version": SCHEMA_MANIFEST,
        "provenance": dict(PROVENANCE),
        "corpus_digest": corpus_digest,
        "split_manifest": split_manifest,
        "renderings": manifest_rows,
    }
    metadata_obj = {
        "schema_version": SCHEMA_METADATA,
        "provenance": dict(PROVENANCE),
        "families": {
            fam["id"]: {
                "split": fam["split"],
                "checks": dict(fam["checks"]),
                "paths": dict(fam["paths"]),
            }
            for fam in FAMILIES
        },
        "renderings": meta_renderings,
    }
    return public_obj, manifest_obj, metadata_obj


def write_artifacts(out_dir: Path, artifacts):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    public_obj, manifest_obj, metadata_obj = artifacts
    names = {
        "public": "p3_paired_history_public.json",
        "manifest": "p3_paired_history_manifest.json",
        "metadata": "p3_paired_history_metadata.json",
    }
    payloads = {
        "public": canonical_bytes(public_obj),
        "manifest": canonical_bytes(manifest_obj),
        "metadata": canonical_bytes(metadata_obj),
    }
    for key, name in names.items():
        (out_dir / name).write_bytes(payloads[key])
    return {key: sha256_bytes(payloads[key]) for key in payloads}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the synthetic P3 paired-history pilot corpus.")
    parser.add_argument("--out-dir", default=str(ROOT), help="Directory for the three canonical JSON artifacts.")
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    artifacts = build_artifacts()
    digests = write_artifacts(out_dir, artifacts)
    print(json.dumps({
        "out_dir": str(out_dir),
        "renderings": len(artifacts[0]["renderings"]),
        "corpus_digest": artifacts[1]["corpus_digest"],
        "file_sha256": digests,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
