#!/usr/bin/env python3
"""Independent audit for the synthetic P3 paired-history pilot corpus (stdlib only).

The audit never imports the generator. It reads the three frozen artifacts
(public corpus, manifest, metadata) and recomputes everything it needs:

* state labels are derived independently for every branch twice: by scanning
  the structured events backwards for the last effective outcome of each check
  (fail adds, pass clears, inconclusive/neutral leave the set alone) and by a
  forward replay; the two must agree with the manifest label;
* paired-history structure (event counts, timestamp vectors, byte-identical
  final three events, suffix replay invariance, order-stratum multisets);
* per-family allocation and the direction-by-condition matrix;
* split isolation (families, entities, templates, seeds, languages);
* duplicate and conflicting renderings;
* masked character 5-gram Jaccard similarity across splits.

Usage:
    python3 benchmarks/p3_corpus_audit.py [--fixtures DIR] [--out PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURES = ROOT / "fixtures"

PUBLIC_NAME = "p3_paired_history_public.json"
MANIFEST_NAME = "p3_paired_history_manifest.json"
METADATA_NAME = "p3_paired_history_metadata.json"

AUDIT_SCHEMA = "p3-corpus-audit-v1"
PUBLIC_SCHEMA = "p3-paired-history-public-v1"
MANIFEST_SCHEMA = "p3-paired-history-manifest-v1"
METADATA_SCHEMA = "p3-paired-history-metadata-v1"
PROVENANCE_KIND = "synthetic_p3_paired_history_pilot_only"

SPLIT_FAMILIES = {"train": 3, "val": 1, "holdout": 2}
LANGUAGES = ("en", "zh")
LABELS = ("A", "B", "tie")
STRATA = ("order", "scope")
RECENT_CONDITIONS = ("recent_success", "inconclusive_rerun", "none")
DECISIVE_LABELS = ("A", "B")

EXPECTED_RENDERINGS = 144
EXPECTED_BASE_PAIRS_PER_FAMILY = 12
EXPECTED_RENDERINGS_PER_FAMILY = 24
ORDER_BASE_LABELS = {"A": 3, "B": 3, "tie": 2}
SCOPE_BASE_LABELS = {"A": 1, "B": 1, "tie": 2}
EXPECTED_LABELS_PER_FAMILY = {"A": 8, "B": 8, "tie": 8}

ALLOWED_EVENT_KEYS = {"t_ms", "role", "text"}
ALLOWED_ROLES = {"tool", "assistant", "user"}
ROLE_BY_KIND = {"result": "tool", "rerun": "tool", "note": "assistant", "current": "user"}
ALLOWED_KINDS = set(ROLE_BY_KIND)
EFFECTIVE_OUTCOMES = ("fail", "pass")

FORBIDDEN_PUBLIC_TERMS = (
    "recent_success",
    "inconclusive_rerun",
    "holdout",
    "source_pair",
    "rendering_id",
    "corpus_digest",
    "schema_version",
    "manifest",
    "metadata",
    "label",
    "split",
    "seed",
)

ACCEPTED_MATRICES = ([[2, 1], [1, 2]], [[1, 2], [2, 1]])
SIMILARITY_THRESHOLD = 0.85
NGRAM_SIZE = 5
MASK = "\u00a7"


def canonical_bytes(obj) -> bytes:
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return (text + "\n").encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------
# Independent oracle (does not import the generator)
# --------------------------------------------------------------------------

def unresolved_backward(events):
    """Last effective outcome per check, scanning from the end.

    A failed check is unresolved. A pass clears only its own check.
    Inconclusive/neutral events never change the unresolved set.
    """
    unresolved = set()
    seen = set()
    for event in reversed(events):
        outcome = event.get("outcome") if isinstance(event, dict) else None
        if outcome not in EFFECTIVE_OUTCOMES:
            continue
        check = event.get("check")
        if not isinstance(check, str) or check in seen:
            continue
        seen.add(check)
        if outcome == "fail":
            unresolved.add(check)
    return unresolved


def unresolved_forward(events):
    """Forward replay: fail adds, pass removes only its own check."""
    state = set()
    for event in events:
        if not isinstance(event, dict):
            continue
        outcome = event.get("outcome")
        check = event.get("check")
        if not isinstance(check, str):
            continue
        if outcome == "fail":
            state.add(check)
        elif outcome == "pass":
            state.discard(check)
    return state


def label_from_sets(a_set, b_set) -> str:
    if len(a_set) > len(b_set):
        return "A"
    if len(b_set) > len(a_set):
        return "B"
    return "tie"


def label_from_events(a_events, b_events) -> str:
    return label_from_sets(unresolved_backward(a_events), unresolved_backward(b_events))


def reverse_label(label) -> str:
    return {"A": "B", "B": "A", "tie": "tie"}.get(label, "tie")


def failure_count_label(a_events, b_events) -> str:
    """Deliberately naive baseline: compares counts of fail outcomes."""
    fa = sum(1 for e in a_events if isinstance(e, dict) and e.get("outcome") == "fail")
    fb = sum(1 for e in b_events if isinstance(e, dict) and e.get("outcome") == "fail")
    if fa > fb:
        return "A"
    if fb > fa:
        return "B"
    return "tie"


# --------------------------------------------------------------------------
# Masked character n-gram similarity
# --------------------------------------------------------------------------

_ENTITY_PATTERNS = {}


def _entity_pattern(entity):
    """Word-boundary pattern for plain names, plain replacement for paths."""
    if entity and all(ch.isalnum() or ch in "_-" for ch in entity):
        pattern = _ENTITY_PATTERNS.get(entity)
        if pattern is None:
            pattern = re.compile(r"(?<![a-z0-9])" + re.escape(entity) + r"(?![a-z0-9])")
            _ENTITY_PATTERNS[entity] = pattern
        return pattern
    return None


def mask_text(text, entities) -> str:
    lowered = (text or "").lower()
    for entity in entities:
        pattern = _entity_pattern(entity)
        if pattern is not None:
            lowered = pattern.sub(MASK, lowered)
        else:
            lowered = lowered.replace(entity, MASK)
    return " ".join(lowered.split())


EN_FAIL_RE = re.compile(r"\b(?:fail(?:ure|ed|ing)?|broke|broken|error)\b")
EN_PASS_RE = re.compile(r"\b(?:pass(?:ed)?|cleanly|cleared|healthy)\b")
ZH_FAIL_MARKERS = ("未通过", "失败", "出错", "报错")
ZH_PASS_MARKERS = ("顺利完成", "通过", "正常", "清除")


def outcome_markers(text, language):
    """Count language-specific failure and pass markers in a rendered text."""
    lowered = (text or "").lower()
    if language == "en":
        fail = len(EN_FAIL_RE.findall(lowered))
        remainder = EN_FAIL_RE.sub(" ", lowered)
        return fail, len(EN_PASS_RE.findall(remainder))
    remainder = lowered
    fail = 0
    for marker in ZH_FAIL_MARKERS:
        fail += remainder.count(marker)
        remainder = remainder.replace(marker, " ")
    pass_count = 0
    for marker in ZH_PASS_MARKERS:
        pass_count += remainder.count(marker)
        remainder = remainder.replace(marker, " ")
    return fail, pass_count


def classify_rendered_outcome(text, language) -> str:
    fail, pass_count = outcome_markers(text, language)
    if fail and pass_count:
        return "ambiguous"
    if fail:
        return "fail"
    if pass_count:
        return "pass"
    return "other"


def ngrams(text, n=NGRAM_SIZE):
    if len(text) < n:
        return set()
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def jaccard(a, b) -> float:
    union = len(a | b)
    if not union:
        return 0.0
    return len(a & b) / union


# --------------------------------------------------------------------------
# Artifact loading
# --------------------------------------------------------------------------

def load_artifacts(fixtures_dir):
    base = Path(fixtures_dir)
    raw = {}
    objs = {}
    for key, name in (
        ("public", PUBLIC_NAME),
        ("manifest", MANIFEST_NAME),
        ("metadata", METADATA_NAME),
    ):
        data = (base / name).read_bytes()
        raw[key] = data
        objs[key] = json.loads(data.decode("utf-8"))
    return objs["public"], objs["manifest"], objs["metadata"], raw


# --------------------------------------------------------------------------
# Auditor
# --------------------------------------------------------------------------

class Auditor:
    def __init__(self, public_obj, manifest_obj, metadata_obj, raw_bytes=None):
        self.public_obj = public_obj if isinstance(public_obj, dict) else {}
        self.manifest_obj = manifest_obj if isinstance(manifest_obj, dict) else {}
        self.metadata_obj = metadata_obj if isinstance(metadata_obj, dict) else {}
        self.raw_bytes = raw_bytes or {}
        self.findings = []
        self.counts = {}
        self.rows = []
        self.family_meta = {}
        self.coverage = {
            "identical": 0,
            "total": 0,
            "by_family": defaultdict(lambda: {"identical": 0, "total": 0}),
            "by_stratum": defaultdict(lambda: {"identical": 0, "total": 0}),
            "by_language": defaultdict(lambda: {"identical": 0, "total": 0}),
        }
        self.naive_disagreements = defaultdict(int)
        self.matrix_per_family = {}
        self.similarity = {}

    # -- primitives --------------------------------------------------------
    def hit(self, code, detail=""):
        self.findings.append({"code": code, "detail": str(detail)[:400]})

    def check(self, code, ok, detail=""):
        rec = self.counts.setdefault(code, {"checked": 0, "failed": 0})
        rec["checked"] += 1
        if not ok:
            rec["failed"] += 1
            self.hit(code, detail)
        return bool(ok)

    def _entities_for(self, family):
        cache = getattr(self, "_entity_cache", None)
        if cache is None:
            cache = {}
            self._entity_cache = cache
        key = str(family)
        if key not in cache:
            entry = self.family_meta.get(key)
            entities = []
            if isinstance(entry, dict):
                checks = entry.get("checks") if isinstance(entry.get("checks"), dict) else {}
                paths = entry.get("paths") if isinstance(entry.get("paths"), dict) else {}
                entities = [str(v).lower() for v in list(checks.values()) + list(paths.values())]
            cache[key] = sorted(set(entities), key=len, reverse=True)
        return cache[key]

    # -- schema / provenance / ids ----------------------------------------
    def check_schema(self):
        for key, obj, expected in (
            ("public", self.public_obj, PUBLIC_SCHEMA),
            ("manifest", self.manifest_obj, MANIFEST_SCHEMA),
            ("metadata", self.metadata_obj, METADATA_SCHEMA),
        ):
            self.check("schema_version", obj.get("schema_version") == expected, key)
        if self.raw_bytes:
            for key, obj in (
                ("public", self.public_obj),
                ("manifest", self.manifest_obj),
                ("metadata", self.metadata_obj),
            ):
                raw = self.raw_bytes.get(key)
                if raw is None:
                    continue
                self.check("canonical_json", raw == canonical_bytes(obj), key)

        prov = self.public_obj.get("provenance")
        prov_ok = isinstance(prov, dict)
        if prov_ok:
            prov_ok = (
                prov.get("kind") == PROVENANCE_KIND
                and prov.get("synthetic") is True
                and prov.get("real_agent_traces") is False
                and prov.get("human_ratings") is False
                and prov.get("emotion_labels") is False
                and prov.get("automatic_collection") is False
            )
            prov_ok = prov_ok and self.manifest_obj.get("provenance") == prov
            prov_ok = prov_ok and self.metadata_obj.get("provenance") == prov
        self.check("provenance", prov_ok, "synthetic provenance flags")

    def check_ids_and_digests(self):
        pub_list = self.public_obj.get("renderings")
        man_list = self.manifest_obj.get("renderings")
        meta_list = self.metadata_obj.get("renderings")
        ok_shape = all(isinstance(x, list) for x in (pub_list, man_list, meta_list))
        self.check("renderings_lists", ok_shape, "renderings must be lists")
        if not ok_shape:
            pub_list, man_list, meta_list = [], [], []
        for name, listing in (("public", pub_list), ("manifest", man_list), ("metadata", meta_list)):
            self.check(
                "totals",
                len(listing) == EXPECTED_RENDERINGS,
                "%s has %d renderings" % (name, len(listing)),
            )

        pub_ids = [r.get("rendering_id") if isinstance(r, dict) else None for r in pub_list]
        man_ids = [r.get("rendering_id") if isinstance(r, dict) else None for r in man_list]
        meta_ids = [r.get("rendering_id") if isinstance(r, dict) else None for r in meta_list]
        ids_ok = (
            pub_ids == man_ids == meta_ids
            and len(set(pub_ids)) == len(pub_ids)
            and all(isinstance(i, str) and i for i in pub_ids)
        )
        self.check("rendering_ids", ids_ok, "rendering ids must match and be unique")

        man_by_id = {r.get("rendering_id"): r for r in man_list if isinstance(r, dict)}
        meta_by_id = {r.get("rendering_id"): r for r in meta_list if isinstance(r, dict)}

        corpus_digest = self.manifest_obj.get("corpus_digest")
        expected_digest = sha256_bytes(canonical_bytes(self.public_obj))
        self.check(
            "corpus_digest",
            corpus_digest == expected_digest,
            "corpus digest mismatch: %r" % (corpus_digest,),
        )

        for pub in pub_list:
            if not isinstance(pub, dict):
                self.check("rendering_join", False, "non-object rendering")
                continue
            rid = pub.get("rendering_id")
            man = man_by_id.get(rid)
            meta = meta_by_id.get(rid)
            if man is None or meta is None:
                self.check("rendering_join", False, "missing manifest/metadata for %r" % (rid,))
                continue
            self.check("rendering_join", True)
            digest = sha256_bytes(canonical_bytes(pub))
            self.check("digest_binding", man.get("digest") == digest, str(rid))
            self.rows.append({"rid": rid, "pub": pub, "man": man, "meta": meta})

    # -- public input projection ------------------------------------------
    def check_public_projection(self):
        families = self.metadata_obj.get("families")
        self.family_meta = families if isinstance(families, dict) else {}
        family_ids = sorted(str(k) for k in self.family_meta)

        for row in self.rows:
            rid = row["rid"]
            pub = row["pub"]
            self.check("public_shape", set(pub.keys()) == {"rendering_id", "branches"}, rid)
            branches = pub.get("branches") or {}
            events_a = []
            events_b = []
            if isinstance(branches, dict):
                for side in ("A", "B"):
                    branch = branches.get(side)
                    if not isinstance(branch, dict) or set(branch.keys()) != {"events"}:
                        self.check("public_shape", False, "%s branch %s" % (rid, side))
                        continue
                    events = branch.get("events")
                    if not isinstance(events, list):
                        self.check("public_shape", False, "%s events %s" % (rid, side))
                        continue
                    if side == "A":
                        events_a = events
                    else:
                        events_b = events
            else:
                self.check("public_shape", False, rid)
            row["events_a"] = events_a
            row["events_b"] = events_b

            for events in (events_a, events_b):
                keys_ok = all(isinstance(ev, dict) and set(ev.keys()) == ALLOWED_EVENT_KEYS for ev in events)
                self.check("public_event_keys", keys_ok, rid)
                types_ok = all(
                    isinstance(ev, dict)
                    and isinstance(ev.get("t_ms"), int)
                    and not isinstance(ev.get("t_ms"), bool)
                    and ev.get("role") in ALLOWED_ROLES
                    and isinstance(ev.get("text"), str)
                    and ev.get("text").strip()
                    for ev in events
                )
                self.check("public_event_types", types_ok, rid)
                for ev in events:
                    text = ev.get("text") if isinstance(ev, dict) else ""
                    lowered = (text or "").lower()
                    leak = [term for term in FORBIDDEN_PUBLIC_TERMS if term in lowered]
                    leak += [fid for fid in family_ids if fid.lower() in lowered]
                    self.check("public_no_metadata_leak", not leak, "%s: %r" % (rid, leak))

    # -- per rendering pair checks ----------------------------------------
    def check_pairs(self):
        rendered_groups = defaultdict(set)
        for row in self.rows:
            rid = row["rid"]
            man = row["man"]
            meta = row["meta"]
            events_a = row.get("events_a") or []
            events_b = row.get("events_b") or []
            structured = meta.get("structured") if isinstance(meta.get("structured"), dict) else {}
            struct_a = structured.get("A") if isinstance(structured.get("A"), list) else []
            struct_b = structured.get("B") if isinstance(structured.get("B"), list) else []
            row["struct_a"] = struct_a
            row["struct_b"] = struct_b

            self.check(
                "manifest_metadata_join",
                meta.get("language") == man.get("language")
                and meta.get("source_pair") == man.get("source_pair"),
                rid,
            )
            family_entry = self.family_meta.get(str(man.get("family")))
            self.check(
                "manifest_split_matches_family",
                isinstance(family_entry, dict)
                and man.get("split") == family_entry.get("split"),
                "%s: manifest split %r vs family split %r" % (
                    rid,
                    man.get("split"),
                    family_entry.get("split") if isinstance(family_entry, dict) else None,
                ),
            )
            self.check("variant_value", man.get("variant") == "base", rid)
            self.check("label_value", man.get("label") in LABELS, rid)
            stratum = man.get("stratum")
            self.check("stratum_value", stratum in STRATA, rid)

            counts_ok = (
                len(events_a) == len(events_b) == len(struct_a) == len(struct_b)
                and len(events_a) >= 3
            )
            self.check("event_counts", counts_ok, rid)

            # role projection
            for side, events, struct in (("A", events_a, struct_a), ("B", events_b, struct_b)):
                expected = [ROLE_BY_KIND.get(e.get("kind")) for e in struct]
                actual = [ev.get("role") for ev in events]
                self.check("role_projection", expected == actual, "%s %s" % (rid, side))

            # timestamps
            t_a = [ev.get("t_ms") for ev in events_a]
            t_b = [ev.get("t_ms") for ev in events_b]
            strictly = all(
                isinstance(t_a[i], int) and isinstance(t_a[i + 1], int) and t_a[i] < t_a[i + 1]
                for i in range(len(t_a) - 1)
            )
            self.check("timestamps", t_a == t_b and strictly, rid)

            # final three byte-identical
            if len(events_a) >= 3 and len(events_b) >= 3:
                self.check(
                    "final_three",
                    canonical_bytes(events_a[-3:]) == canonical_bytes(events_b[-3:]),
                    rid,
                )
            else:
                self.check("final_three", False, rid)

            # suffix invariance: with/without the final three events, and after
            # each suffix event, the unresolved set must stay identical
            for side, struct in (("A", struct_a), ("B", struct_b)):
                if len(struct) >= 3:
                    prefix = struct[:-3]
                    baseline = unresolved_backward(prefix)
                    agrees = baseline == unresolved_forward(prefix)
                    invariant = True
                    for i in range(1, 4):
                        current = prefix + struct[-3:-3 + i]
                        if unresolved_backward(current) != baseline:
                            invariant = False
                        if unresolved_forward(current) != baseline:
                            invariant = False
                    # the full branch must still match the prefix set
                    if unresolved_backward(struct) != baseline or unresolved_forward(struct) != baseline:
                        invariant = False
                    self.check("suffix_invariance", invariant and agrees, "%s %s" % (rid, side))
                else:
                    self.check("suffix_invariance", False, "%s %s" % (rid, side))

            # backward vs forward agreement on the full branch
            for side, struct in (("A", struct_a), ("B", struct_b)):
                self.check(
                    "oracle_agreement",
                    unresolved_backward(struct) == unresolved_forward(struct),
                    "%s %s" % (rid, side),
                )

            # strata
            def bag(events):
                return sorted(
                    (str(ev.get("role") or ""), str(ev.get("text") or ""))
                    for ev in events
                )

            if stratum == "order":
                self.check("order_multiset", bag(events_a) == bag(events_b), rid)
            elif stratum == "scope":
                self.check("scope_differs", bag(events_a) != bag(events_b), rid)

            # recent condition semantics (suffix event before current)
            condition = man.get("recent_condition")
            self.check("recent_condition_domain", condition in RECENT_CONDITIONS, rid)
            suffix_cond_ok = False
            if len(struct_a) >= 2 and len(struct_b) >= 2:
                cond_a = struct_a[-2]
                cond_b = struct_b[-2]
                if condition == "recent_success":
                    check_a = cond_a.get("check")
                    check_b = cond_b.get("check")
                    prefix_checks = {
                        e.get("check") for e in list(struct_a[:-3]) + list(struct_b[:-3]) if e.get("check")
                    }
                    clear_a = check_a not in unresolved_backward(struct_a[:-3])
                    clear_b = check_a not in unresolved_backward(struct_b[:-3])
                    suffix_cond_ok = (
                        cond_a.get("kind") == "result"
                        and cond_a.get("outcome") == "pass"
                        and cond_b.get("kind") == "result"
                        and cond_b.get("outcome") == "pass"
                        and check_a is not None
                        and check_a == check_b
                        and check_a not in prefix_checks
                        and clear_a
                        and clear_b
                    )
                elif condition == "inconclusive_rerun":
                    suffix_cond_ok = (
                        cond_a.get("kind") == "rerun"
                        and cond_a.get("outcome") == "inconclusive"
                        and cond_b.get("kind") == "rerun"
                        and cond_b.get("outcome") == "inconclusive"
                    )
                elif condition == "none":
                    suffix_cond_ok = (
                        cond_a.get("kind") == "note"
                        and cond_a.get("outcome") == "neutral"
                        and cond_b.get("kind") == "note"
                        and cond_b.get("outcome") == "neutral"
                    )
            self.check("recent_condition_semantics", suffix_cond_ok, rid)

            # label recomputation
            label_man = man.get("label")
            back = label_from_events(struct_a, struct_b)
            fwd = label_from_sets(unresolved_forward(struct_a), unresolved_forward(struct_b))
            self.check("label_oracle", back == fwd == label_man, "%s back=%s fwd=%s man=%s" % (rid, back, fwd, label_man))

            # side swap and identical histories
            swap = label_from_events(struct_b, struct_a)
            self.check("side_swap", swap == reverse_label(label_man), rid)
            self.check(
                "identical_history_tie",
                label_from_events(struct_a, struct_a) == "tie"
                and label_from_events(struct_b, struct_b) == "tie",
                rid,
            )

            # every structured event that names a check must show it in text
            named_ok = True
            rendered_ok = True
            language = str(man.get("language"))
            entities = self._entities_for(man.get("family"))
            for struct, events in ((struct_a, events_a), (struct_b, events_b)):
                for se, ev in zip(struct, events):
                    text = ev.get("text") if isinstance(ev, dict) else ""
                    text = text if isinstance(text, str) else ""
                    check_name = se.get("check")
                    if check_name and check_name not in text:
                        named_ok = False
                    skeleton = mask_text(text, entities)
                    expected = se.get("outcome")
                    rendered = classify_rendered_outcome(skeleton, language)
                    if expected in EFFECTIVE_OUTCOMES:
                        if rendered != expected:
                            rendered_ok = False
                    elif rendered != "other":
                        rendered_ok = False
                    group = (
                        str(man.get("family")),
                        language,
                        str(se.get("kind")),
                        str(expected),
                    )
                    rendered_groups[group].add(skeleton)
            self.check("check_named_in_text", named_ok, rid)
            self.check("rendered_outcome_matches_event", rendered_ok, rid)

            if back != failure_count_label(struct_a, struct_b):
                self.naive_disagreements[str(man.get("family"))] += 1

            # descriptive coverage: last four preceding events identical
            if label_man in DECISIVE_LABELS and stratum in ("order", "scope"):
                identical = False
                if len(events_a) >= 5 and len(events_b) >= 5 and len(events_a) == len(events_b):
                    tail_a = events_a[-5:-1]
                    tail_b = events_b[-5:-1]
                    identical = canonical_bytes(tail_a) == canonical_bytes(tail_b)
                for bucket in (
                    self.coverage,
                    self.coverage["by_family"][str(man.get("family"))],
                    self.coverage["by_stratum"][str(stratum)],
                    self.coverage["by_language"][str(man.get("language"))],
                ):
                    bucket["total"] += 1
                    if identical:
                        bucket["identical"] += 1

        for group, skeletons in sorted(rendered_groups.items()):
            self.check(
                "rendered_template_consistency",
                len(skeletons) == 1,
                "%s: %d skeletons" % (group, len(skeletons)),
            )
        outcome_skeletons = defaultdict(lambda: defaultdict(set))
        for (family, language, kind, outcome), skeletons in rendered_groups.items():
            if outcome in EFFECTIVE_OUTCOMES:
                outcome_skeletons[(family, language)][outcome].update(skeletons)
        for key, mapping in sorted(outcome_skeletons.items()):
            overlap = mapping.get("fail", set()) & mapping.get("pass", set())
            self.check("rendered_outcome_distinct", not overlap, "%s" % (key,))

    # -- allocation / balance ---------------------------------------------
    def check_family_allocation(self):
        man_rows = [row["man"] for row in self.rows]
        families = sorted({str(r.get("family")) for r in man_rows})
        family_meta = self.family_meta

        # split assignment
        split_by_family = {}
        for fam in families:
            entry = family_meta.get(fam)
            self.check("families_metadata", isinstance(entry, dict) and "split" in entry, fam)
            split_by_family[fam] = entry.get("split") if isinstance(entry, dict) else None
        split_counts = Counter(split_by_family.values())
        self.check(
            "split_allocation",
            split_counts == Counter(SPLIT_FAMILIES),
            str(dict(split_counts)),
        )
        self.check("family_count", len(families) == 6, str(len(families)))

        declared = self.manifest_obj.get("split_manifest")
        expected_splits = {}
        for fam in families:
            split = split_by_family.get(fam)
            if isinstance(split, str):
                expected_splits.setdefault(split, []).append(fam)
        expected_splits = {k: sorted(v) for k, v in sorted(expected_splits.items())}
        self.check(
            "split_manifest",
            isinstance(declared, dict) and declared == expected_splits,
            "declared=%r expected=%r" % (declared, expected_splits),
        )

        for fam in families:
            rows = [r for r in man_rows if str(r.get("family")) == fam]
            self.check(
                "family_renderings",
                len(rows) == EXPECTED_RENDERINGS_PER_FAMILY,
                "%s: %d" % (fam, len(rows)),
            )
            label_counts = Counter(r.get("label") for r in rows)
            self.check(
                "family_labels",
                all(label_counts.get(lab, 0) == EXPECTED_LABELS_PER_FAMILY[lab] for lab in LABELS),
                "%s: %s" % (fam, dict(label_counts)),
            )
            # base pairs
            base = defaultdict(dict)
            for r in rows:
                key = (r.get("source_pair"), r.get("language"))
                self.check("language_value", r.get("language") in LANGUAGES, fam)
                self.check("base_pair_unique", key not in base, "%s %s" % (key, r.get("rendering_id")))
                base[key] = r
            pairs = sorted({r.get("source_pair") for r in rows})
            self.check(
                "base_pair_count",
                len(pairs) == EXPECTED_BASE_PAIRS_PER_FAMILY,
                "%s: %d" % (fam, len(pairs)),
            )
            stratum_counts = {"order": Counter(), "scope": Counter()}
            seed_by_pair = defaultdict(set)
            all_langs_ok = True
            pair_label_ok = True
            for sp in pairs:
                langs = [lang for (pair_id, lang) in base if pair_id == sp]
                if sorted(langs) != sorted(LANGUAGES):
                    all_langs_ok = False
                pair_rows = [base[(sp, lang)] for lang in LANGUAGES if (sp, lang) in base]
                if len(pair_rows) != 2:
                    continue
                labels = {r.get("label") for r in pair_rows}
                strata = {r.get("stratum") for r in pair_rows}
                conditions = {r.get("recent_condition") for r in pair_rows}
                seeds = {r.get("seed") for r in pair_rows}
                if len(labels) != 1 or len(strata) != 1 or len(conditions) != 1:
                    pair_label_ok = False
                if len(seeds) != 1:
                    self.check("seed_consistent", False, "%s %s" % (fam, sp))
                else:
                    seed_by_pair[sp] = seeds
                    self.check("seed_consistent", True, "%s %s" % (fam, sp))
                stratum = pair_rows[0].get("stratum")
                if stratum in stratum_counts:
                    stratum_counts[stratum][pair_rows[0].get("label")] += 1
                condition = pair_rows[0].get("recent_condition")
                if stratum == "order":
                    self.check(
                        "condition_domain",
                        condition in ("recent_success", "inconclusive_rerun"),
                        "%s %s %s" % (fam, sp, condition),
                    )
                elif stratum == "scope":
                    self.check(
                        "condition_domain",
                        condition == "none",
                        "%s %s %s" % (fam, sp, condition),
                    )
            self.check("language_pairs", all_langs_ok, fam)
            self.check("language_pair_label", pair_label_ok, fam)
            self.check(
                "order_stratum_balance",
                all(stratum_counts["order"].get(lab, 0) == ORDER_BASE_LABELS[lab] for lab in LABELS),
                "%s: %s" % (fam, dict(stratum_counts["order"])),
            )
            self.check(
                "scope_stratum_balance",
                all(stratum_counts["scope"].get(lab, 0) == SCOPE_BASE_LABELS[lab] for lab in LABELS),
                "%s: %s" % (fam, dict(stratum_counts["scope"])),
            )

        # language sets must be identical per split
        for split in SPLIT_FAMILIES:
            langs = {r.get("language") for r in man_rows if split_by_family.get(str(r.get("family"))) == split}
            self.check("split_language_sets", langs == set(LANGUAGES), "%s: %s" % (split, sorted(langs)))

        # naive failure-count probe: the corpus should contain pairs on which
        # failure-counting labels disagree with the set oracle
        for fam in families:
            self.check(
                "naive_failure_count_probe",
                self.naive_disagreements.get(fam, 0) >= 1,
                "%s: %d disagreements" % (fam, self.naive_disagreements.get(fam, 0)),
            )

    def check_matrices(self):
        man_rows = [row["man"] for row in self.rows]
        families = sorted({str(r.get("family")) for r in man_rows})
        for fam in families:
            rows = [r for r in man_rows if str(r.get("family")) == fam]
            matrices = {}
            for lang in LANGUAGES:
                matrix = [[0, 0], [0, 0]]
                for r in rows:
                    if r.get("language") != lang or r.get("stratum") != "order":
                        continue
                    label = r.get("label")
                    condition = r.get("recent_condition")
                    if label not in DECISIVE_LABELS:
                        continue
                    row_index = 0 if label == "A" else 1
                    col_index = 0 if condition == "recent_success" else 1
                    matrix[row_index][col_index] += 1
                matrices[lang] = matrix
                self.check(
                    "direction_condition_matrix",
                    matrix in ACCEPTED_MATRICES,
                    "%s %s: %s" % (fam, lang, matrix),
                )
            self.check(
                "direction_condition_language_match",
                matrices.get("en") == matrices.get("zh"),
                "%s: %s" % (fam, matrices),
            )
            self.matrix_per_family[fam] = matrices

    # -- leakage -----------------------------------------------------------
    def check_leakage(self):
        man_rows = [row["man"] for row in self.rows]
        families = {}
        for fam, entry in self.family_meta.items():
            if not isinstance(entry, dict):
                continue
            checks = entry.get("checks") if isinstance(entry.get("checks"), dict) else {}
            paths = entry.get("paths") if isinstance(entry.get("paths"), dict) else {}
            families[str(fam)] = {
                "split": entry.get("split"),
                "entities": [str(v) for v in checks.values()] + [str(v) for v in paths.values()],
            }

        entity_splits = defaultdict(set)
        entity_families = defaultdict(set)
        template_sets = defaultdict(set)
        seed_splits = defaultdict(set)

        for fam, info in families.items():
            split = info["split"]
            entities = [e.lower() for e in info["entities"]]
            self.check("entity_distinct", len(set(entities)) == len(entities), fam)
            for entity in entities:
                entity_splits[entity].add(split)
                entity_families[entity].add(fam)
            sorted_entities = sorted(set(entities), key=len, reverse=True)
            for row in self.rows:
                man = row["man"]
                if str(man.get("family")) != fam:
                    continue
                for events in (row.get("events_a") or [], row.get("events_b") or []):
                    for ev in events:
                        skeleton = mask_text(ev.get("text") if isinstance(ev, dict) else "", sorted_entities)
                        template_sets[fam].add(skeleton)

        for entity, splits in sorted(entity_splits.items()):
            self.check(
                "split_entity_disjoint",
                len(splits) == 1,
                "%s appears in splits %s" % (entity, sorted(splits)),
            )

        fam_ids = sorted(template_sets)
        for i, fam_a in enumerate(fam_ids):
            for fam_b in fam_ids[i + 1:]:
                split_a = families.get(fam_a, {}).get("split")
                split_b = families.get(fam_b, {}).get("split")
                if split_a == split_b:
                    continue
                overlap = template_sets[fam_a] & template_sets[fam_b]
                self.check(
                    "split_template_disjoint",
                    not overlap,
                    "%s/%s share %s" % (fam_a, fam_b, sorted(overlap)[:2]),
                )

        for row in self.rows:
            man = row["man"]
            seed = man.get("seed")
            fam = str(man.get("family"))
            split = families.get(fam, {}).get("split")
            self.check("seed_value", isinstance(seed, int) and not isinstance(seed, bool), str(row["rid"]))
            if isinstance(seed, int):
                seed_splits[seed].add(split)
        for seed, splits in sorted(seed_splits.items()):
            self.check("split_seed_disjoint", len(splits) == 1, "seed %s in %s" % (seed, sorted(s for s in splits if s)))

        # seed sharing across languages of one base pair
        seed_by_pair = defaultdict(set)
        for row in self.rows:
            man = row["man"]
            key = (str(man.get("family")), str(man.get("source_pair")))
            seed_by_pair[key].add(man.get("seed"))
        for key, seeds in sorted(seed_by_pair.items()):
            self.check("pair_seed_shared", len(seeds) == 1, "%s: %s" % (key, seeds))

        self._leakage_report = {
            "families": {
                fam: {"split": info["split"], "entities": sorted(info["entities"])}
                for fam, info in sorted(families.items())
            },
            "entity_splits": {
                entity: sorted(s for s in splits if s)
                for entity, splits in sorted(entity_splits.items())
            },
            "templates_per_family": {fam: len(template_sets[fam]) for fam in fam_ids},
        }

    # -- duplicates and conflicts -----------------------------------------
    def check_duplicates(self):
        by_history = defaultdict(list)
        by_key = defaultdict(list)
        for row in self.rows:
            man = row["man"]
            history = canonical_bytes({
                "A": row.get("events_a") or [],
                "B": row.get("events_b") or [],
            })
            by_history[history].append(row)
            key = (
                str(man.get("family")),
                str(man.get("source_pair")),
                str(man.get("language")),
                str(man.get("variant")),
            )
            by_key[key].append(row)
        duplicate_ids = []
        conflict_ids = []
        for history, group in by_history.items():
            if len(group) > 1:
                labels = {r["man"].get("label") for r in group}
                ids = [r["rid"] for r in group]
                if len(labels) > 1:
                    conflict_ids.append({"renderings": ids, "labels": sorted(str(l) for l in labels)})
                    self.check("conflicting_labels", False, "%s: %s" % (ids, sorted(str(l) for l in labels)))
                else:
                    duplicate_ids.append(ids)
                self.check("duplicate_rendering", False, str(ids))
            else:
                self.check("duplicate_rendering", True)
        for key, group in by_key.items():
            self.check("duplicate_keys", len(group) == 1, "%s: %s" % (key, [r["rid"] for r in group]))
        self._duplicate_report = {
            "duplicate_rendering_groups": duplicate_ids,
            "conflicting_label_groups": conflict_ids,
        }

    # -- similarity --------------------------------------------------------
    def check_similarity(self):
        families = {}
        for fam, entry in self.family_meta.items():
            if not isinstance(entry, dict):
                continue
            checks = entry.get("checks") if isinstance(entry.get("checks"), dict) else {}
            paths = entry.get("paths") if isinstance(entry.get("paths"), dict) else {}
            entities = [str(v).lower() for v in list(checks.values()) + list(paths.values())]
            families[str(fam)] = sorted(set(entities), key=len, reverse=True)

        # per rendering branch: masked normalized history + 5-gram set
        sets = []
        for row in self.rows:
            man = row["man"]
            entities = families.get(str(man.get("family")), [])
            split = self.family_meta.get(str(man.get("family")), {}).get("split")
            branch_sets = {}
            for side, events in (("A", row.get("events_a") or []), ("B", row.get("events_b") or [])):
                parts = [mask_text(ev.get("text") if isinstance(ev, dict) else "", entities) for ev in events]
                joined = "\n".join(parts)
                branch_sets[side] = ngrams(joined)
            sets.append({
                "rid": row["rid"],
                "split": split,
                "family": man.get("family"),
                "sets": branch_sets,
            })

        def best_between(group_a, group_b, within):
            best = {"jaccard": 0.0}
            for left in group_a:
                for right in group_b:
                    if left["rid"] == right["rid"]:
                        continue
                    for side_l, set_l in left["sets"].items():
                        for side_r, set_r in right["sets"].items():
                            score = jaccard(set_l, set_r)
                            if score > best["jaccard"]:
                                best = {
                                    "jaccard": round(score, 6),
                                    "rendering_a": left["rid"],
                                    "branch_a": side_l,
                                    "split_a": left["split"],
                                    "rendering_b": right["rid"],
                                    "branch_b": side_r,
                                    "split_b": right["split"],
                                }
            return best

        groups = defaultdict(list)
        for item in sets:
            groups[item["split"]].append(item)

        cross_hits = []
        cross_max = {"jaccard": 0.0}
        split_names = sorted(groups)
        for i, split_a in enumerate(split_names):
            for split_b in split_names[i + 1:]:
                for left in groups[split_a]:
                    for right in groups[split_b]:
                        for side_l, set_l in left["sets"].items():
                            for side_r, set_r in right["sets"].items():
                                score = jaccard(set_l, set_r)
                                if score > cross_max["jaccard"]:
                                    cross_max = {
                                        "jaccard": round(score, 6),
                                        "rendering_a": left["rid"],
                                        "branch_a": side_l,
                                        "split_a": left["split"],
                                        "rendering_b": right["rid"],
                                        "branch_b": side_r,
                                        "split_b": right["split"],
                                    }
                                if score >= SIMILARITY_THRESHOLD:
                                    cross_hits.append({
                                        "jaccard": round(score, 6),
                                        "rendering_a": left["rid"],
                                        "branch_a": side_l,
                                        "rendering_b": right["rid"],
                                        "branch_b": side_r,
                                        "split_a": left["split"],
                                        "split_b": right["split"],
                                    })
        within_max = {"jaccard": 0.0}
        for split in split_names:
            if len(groups[split]) < 2:
                continue
            candidate = best_between(groups[split], groups[split], True)
            if candidate["jaccard"] > within_max["jaccard"]:
                within_max = candidate

        self.check(
            "similarity_cross_split",
            not cross_hits,
            "%d hits; max=%s" % (len(cross_hits), cross_max.get("jaccard")),
        )
        self.similarity = {
            "threshold": SIMILARITY_THRESHOLD,
            "ngram_size": NGRAM_SIZE,
            "masking": "lowercased family check names and paths replaced by placeholder, whitespace collapsed, per branch complete history",
            "cross_split_max": cross_max,
            "cross_split_hit_count": len(cross_hits),
            "cross_split_hits": sorted(cross_hits, key=lambda h: -h["jaccard"])[:20],
            "within_split_max": within_max,
        }

    # -- report ------------------------------------------------------------
    def build_report(self, inputs):
        man_rows = [row["man"] for row in self.rows]
        families = sorted({str(r.get("family")) for r in man_rows})

        def count_by(key_fn, label_filter=None):
            out = defaultdict(Counter)
            for row in self.rows:
                man = row["man"]
                if label_filter and man.get("label") not in label_filter:
                    continue
                key = key_fn(man)
                out[str(key)][str(man.get("label"))] += 1
            return {k: {lab: v[lab] for lab in LABELS if v[lab]} for k, v in sorted(out.items())}

        def counter_of(key_fn):
            c = Counter()
            for row in self.rows:
                c[str(key_fn(row["man"]))] += 1
            return dict(sorted(c.items()))

        base_pairs = {(str(r.get("family")), str(r.get("source_pair"))) for r in man_rows}
        totals = {
            "renderings": len(self.rows),
            "branch_histories": 2 * len(self.rows),
            "base_pairs": len(base_pairs),
            "by_split": counter_of(lambda m: m.get("split") or self.family_meta.get(str(m.get("family")), {}).get("split")),
            "by_language": counter_of(lambda m: m.get("language")),
            "by_variant": counter_of(lambda m: m.get("variant")),
            "by_stratum": counter_of(lambda m: m.get("stratum")),
            "by_family": counter_of(lambda m: m.get("family")),
            "labels": counter_of(lambda m: m.get("label")),
            "labels_by_family": count_by(lambda m: m.get("family")),
            "labels_by_stratum": count_by(lambda m: m.get("stratum")),
            "labels_by_language": count_by(lambda m: m.get("language")),
            "labels_by_variant": count_by(lambda m: m.get("variant")),
        }
        if not self.rows:
            totals["by_split"] = {}

        def cov(bucket):
            total = bucket["total"]
            return {
                "identical": bucket["identical"],
                "total": total,
                "fraction": round(bucket["identical"] / total, 6) if total else None,
            }

        coverage = {
            "definition": "decisive renderings (label A or B) whose last four preceding events are byte-identical between branches",
            "overall": cov(self.coverage),
            "by_family": {k: cov(v) for k, v in sorted(self.coverage["by_family"].items())},
            "by_stratum": {k: cov(v) for k, v in sorted(self.coverage["by_stratum"].items())},
            "by_language": {k: cov(v) for k, v in sorted(self.coverage["by_language"].items())},
        }

        checks = {
            code: {
                "status": "pass" if rec["failed"] == 0 else "fail",
                "checked": rec["checked"],
                "failed": rec["failed"],
            }
            for code, rec in sorted(self.counts.items())
        }
        return {
            "schema_version": AUDIT_SCHEMA,
            "source": "benchmarks/p3_corpus_audit.py",
            "ok": not self.findings,
            "inputs": inputs,
            "checks": checks,
            "findings": self.findings,
            "totals": totals,
            "coverage_last_four_preceding_identical": coverage,
            "direction_condition_matrices": self.matrix_per_family,
            "naive_failure_count_disagreements": dict(sorted(self.naive_disagreements.items())),
            "leakage": getattr(self, "_leakage_report", {}),
            "duplicates": getattr(self, "_duplicate_report", {}),
            "similarity": self.similarity,
            "notes": [
                "Labels are recomputed independently from structured events: backward last-effective-outcome scan and forward replay must agree with the manifest label.",
                "The last-four-preceding coverage is descriptive only and does not alter frozen criteria.",
                "Similarity is masked character 5-gram Jaccard across splits on complete branch histories.",
                "Within-split similarity can reach 1.0 between side-swapped mirror source pairs (intentional counterbalancing), never across splits.",
            ],
        }

    def run(self):
        self.check_schema()
        self.check_ids_and_digests()
        self.check_public_projection()
        self.check_pairs()
        self.check_family_allocation()
        self.check_matrices()
        self.check_leakage()
        self.check_duplicates()
        self.check_similarity()
        inputs = {"corpus_digest": self.manifest_obj.get("corpus_digest")}
        for key in ("public", "manifest", "metadata"):
            raw = self.raw_bytes.get(key)
            inputs[key + "_sha256"] = sha256_bytes(raw) if raw is not None else None
        return self.build_report(inputs)


def run_audit(public_obj, manifest_obj, metadata_obj, raw_bytes=None):
    return Auditor(public_obj, manifest_obj, metadata_obj, raw_bytes).run()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Audit the synthetic P3 paired-history pilot corpus.")
    parser.add_argument("--fixtures", default=str(DEFAULT_FIXTURES), help="Directory with the three canonical JSON artifacts.")
    parser.add_argument("--out", default=None, help="Optional path for the canonical audit report JSON.")
    args = parser.parse_args(argv)
    public_obj, manifest_obj, metadata_obj, raw = load_artifacts(args.fixtures)
    report = run_audit(public_obj, manifest_obj, metadata_obj, raw)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(canonical_bytes(report))
    failed_codes = sorted(code for code, rec in report["checks"].items() if rec["status"] != "pass")
    print(json.dumps({
        "ok": report["ok"],
        "findings": len(report["findings"]),
        "failed_checks": failed_codes,
    }, ensure_ascii=False, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
