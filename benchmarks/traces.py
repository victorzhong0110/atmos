"""Hand-authored synthetic evaluation material for P1.

These streams and probe pairs are written by the authors to exercise the
phenomena named in ``research/protocol.md``. They are NOT real agent traces,
not consented user data, and not semantic gold labels. They exist so that
encoders can be compared on identical inputs and so that future trained
models have a fixed smoke-test fixture.

Stream events are either legacy strings (1000 ms apart) or timestamped dicts
``{"t_ms": int, "text": str | None}``. ``text: None`` marks a timestamped idle
or missing-event point: the target is held and no encoder call occurs.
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
    {
        "id": "en_long_prefix_window",
        "conversation_id": "long-prefix-en",
        "lang": "en",
        "split": "test",
        "tags": ["long_prefix", "failure", "recovery"],
        "events": [
            "Inspecting the cache invalidation path because stale values keep reappearing during the nightly regression run.",
            "The asynchronous writer restores old values after the handler appears to have finished its work.",
            "Reproduced the failure with the version guard temporarily disabled in a local branch.",
            "Adding an explicit version check before every asynchronous write completes in the cache layer.",
            "Running the cache regression suite against the patched writer while watching for stale reads.",
            "The first test run passes and the second run passes without any version guard warnings.",
            "Documenting the ordering assumption in the cache module contract for future maintainers.",
            "The team reviews the asynchronous write ordering and confirms the version guard requirement.",
            "Merging the change locally and rerunning the full cache regression suite one more time.",
            "Final regression run passes after the version guard change ships to the test environment.",
        ],
    },
    {
        "id": "en_timestamped_idle_gap",
        "conversation_id": "timestamped-idle-en",
        "lang": "en",
        "split": "val",
        "tags": ["timestamped", "idle", "failure", "recovery"],
        "events": [
            {"t_ms": 0, "text": "Inspecting the cache."},
            {"t_ms": 1500, "text": "Tests failed."},
            {"t_ms": 6000, "text": None},
            {"t_ms": 7500, "text": "Found stale writer."},
            {"t_ms": 9000, "text": "Tests passed."},
        ],
    },
    {
        "id": "en_timestamped_burst",
        "conversation_id": "timestamped-burst-en",
        "lang": "en",
        "split": "train",
        "tags": ["timestamped", "repeated_failure", "recovery"],
        "events": [
            {"t_ms": 0, "text": "Starting the build."},
            {"t_ms": 100, "text": "Build failed on worker one."},
            {"t_ms": 250, "text": "Build failed again on retry."},
            {"t_ms": 5200, "text": "Waiting for the rollback to finish."},
            {"t_ms": 6000, "text": "Build passed after rollback."},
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

# Long-prefix probes: the newest tokens must stay visible after a long head.
# Cosines alone are diluted by the long shared head, so the harness also
# reports L2 and max-abs difference between the two targets.
LONG_PREFIX_FILLER = " ".join(["cache invalidation context line"] * 40)

LONG_PREFIX_PROBES = [
    {
        "id": "tail_outcome_visible",
        "expect": "different",
        "a": LONG_PREFIX_FILLER + " Tests failed.",
        "b": LONG_PREFIX_FILLER + " Tests passed.",
    },
    {
        "id": "tail_action_visible",
        "expect": "different",
        "a": LONG_PREFIX_FILLER + " Rolling back the deployment.",
        "b": LONG_PREFIX_FILLER + " Deploying the cached change.",
    },
]

PROTOCOL_PHENOMENA = {
    "quoted_error",
    "negation",
    "repeated_failure",
    "recovery",
    "missing_events",
    "idle",
    "paraphrase",
    "long_prefix",
    "timestamped",
}
