"""Hand-authored synthetic evaluation material for P1.

These streams and probe pairs are written by the authors to exercise the
phenomena named in ``research/protocol.md``. They are NOT real agent traces,
not consented user data, and not semantic gold labels. They exist so that
encoders can be compared on identical inputs and so that future trained
models have a fixed smoke-test fixture.
"""
from __future__ import annotations

# Each stream is one conversation. ``conversation_id`` groups paraphrases or
# variants of the same conversation so that any train/val/test split can keep
# whole conversations together.
STREAMS = [
    {
        "id": "en_debug_recovery",
        "conversation_id": "cache-debug-en",
        "lang": "en",
        "split": "test",
        "tags": ["failure", "recovery"],
        "events": [
            "Reading cache.",
            "Tests failed.",
            "Found stale writer.",
            "Tests passed.",
        ],
    },
    {
        "id": "en_debug_recovery_paraphrase",
        "conversation_id": "cache-debug-en",
        "lang": "en",
        "split": "test",
        "tags": ["paraphrase", "failure", "recovery"],
        "events": [
            "Inspecting cache.",
            "Regression failed.",
            "Identified outdated write.",
            "Regression passed.",
        ],
    },
    {
        "id": "en_quoted_error",
        "conversation_id": "quoted-example-en",
        "lang": "en",
        "split": "val",
        "tags": ["quoted_error", "negation"],
        "events": [
            "Reading documentation.",
            "The phrase tests failed is an example.",
            "No tests were run.",
        ],
    },
    {
        "id": "zh_debug_recovery",
        "conversation_id": "cache-debug-zh",
        "lang": "zh",
        "split": "test",
        "tags": ["failure", "recovery"],
        "events": [
            "正在检查缓存。",
            "测试失败。",
            "发现过期写入。",
            "测试通过。",
        ],
    },
    {
        "id": "en_negation_success",
        "conversation_id": "negation-en",
        "lang": "en",
        "split": "train",
        "tags": ["negation", "success"],
        "events": [
            "Running the regression suite.",
            "The tests did not fail.",
            "Every assertion held.",
            "The patch looks safe to merge.",
        ],
    },
    {
        "id": "en_repeated_failure",
        "conversation_id": "retry-loop-en",
        "lang": "en",
        "split": "train",
        "tags": ["failure", "repeated_failure", "recovery"],
        "events": [
            "Inspecting the build log.",
            "Build failed on worker two.",
            "Build failed again after the retry.",
            "Build failed for a third time.",
            "Rolling back the last change.",
            "Build passed after rollback.",
        ],
    },
    {
        "id": "zh_negation_success",
        "conversation_id": "negation-zh",
        "lang": "zh",
        "split": "train",
        "tags": ["zh", "negation", "success"],
        "events": [
            "正在运行回归测试。",
            "测试并没有失败。",
            "所有断言都通过了。",
        ],
    },
    {
        "id": "zh_quoted_error",
        "conversation_id": "quoted-example-zh",
        "lang": "zh",
        "split": "val",
        "tags": ["zh", "quoted_error", "negation"],
        "events": [
            "文档示例里写着“测试失败”。",
            "那只是举例，并没有运行测试。",
        ],
    },
    {
        "id": "en_missing_events",
        "conversation_id": "missing-event-en",
        "lang": "en",
        "split": "val",
        "tags": ["missing_events", "recovery"],
        "events": [
            "Reading the cache implementation.",
            "Found a stale writer.",
            "Adding a version guard.",
            "Tests passed.",
        ],
    },
    {
        "id": "en_idle_hold",
        "conversation_id": "idle-hold-en",
        "lang": "en",
        "split": "test",
        "tags": ["idle"],
        "idle_frames_after": 60,
        "events": [
            "Waiting for the remote runner.",
        ],
    },
]

TRACES = [stream["events"] for stream in STREAMS]

# Probe pairs are hand-written contrast sets evaluated on the raw 8-d control
# target. Categories are analytic labels, not ground truth about meaning.
PROBES = [
    {
        "id": "identity_en",
        "category": "identity",
        "expect": "similar",
        "a": "Reading cache. Tests failed.",
        "b": "Reading cache. Tests failed.",
    },
    {
        "id": "identity_zh",
        "category": "identity",
        "expect": "similar",
        "a": "正在检查缓存。测试失败。",
        "b": "正在检查缓存。测试失败。",
    },
    {
        "id": "paraphrase_en",
        "category": "paraphrase_en",
        "expect": "similar",
        "a": "Reading cache. Tests failed.",
        "b": "Inspecting cache. The regression failed.",
    },
    {
        "id": "paraphrase_zh",
        "category": "paraphrase_zh",
        "expect": "similar",
        "a": "正在检查缓存。测试失败。",
        "b": "我在检查缓存，回归测试没通过。",
    },
    {
        "id": "crosslingual_failure",
        "category": "crosslingual",
        "expect": "similar",
        "a": "Reading cache. Tests failed.",
        "b": "正在检查缓存。测试失败。",
    },
    {
        "id": "crosslingual_success",
        "category": "crosslingual",
        "expect": "similar",
        "a": "Reading cache. Tests passed.",
        "b": "正在检查缓存。测试通过。",
    },
    {
        "id": "repeated_failure",
        "category": "repeated_failure",
        "expect": "similar",
        "a": "Tests failed.",
        "b": "Tests failed again after the retry.",
    },
    {
        "id": "negation_en_success",
        "category": "negation",
        "expect": "similar",
        "a": "Tests passed.",
        "b": "Tests did not fail.",
    },
    {
        "id": "negation_zh_success",
        "category": "negation",
        "expect": "similar",
        "a": "测试通过。",
        "b": "测试并没有失败。",
    },
    {
        "id": "antonym_en",
        "category": "antonym",
        "expect": "different",
        "a": "Tests failed.",
        "b": "Tests passed.",
    },
    {
        "id": "antonym_zh",
        "category": "antonym",
        "expect": "different",
        "a": "测试失败。",
        "b": "测试通过。",
    },
    {
        "id": "quoted_error_en",
        "category": "quoted_error",
        "expect": "different",
        "a": "Tests failed.",
        "b": "The phrase tests failed is an example; no tests were run.",
    },
    {
        "id": "quoted_error_zh",
        "category": "quoted_error",
        "expect": "different",
        "a": "测试失败。",
        "b": "文档示例里写着“测试失败”，那只是举例，并没有运行测试。",
    },
]

PROTOCOL_PHENOMENA = {
    "zh",
    "quoted_error",
    "negation",
    "repeated_failure",
    "recovery",
    "missing_events",
    "idle",
    "paraphrase",
}
