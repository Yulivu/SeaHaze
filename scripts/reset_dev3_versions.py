"""Fail-closed validation of historical and reissued dev3 data versions."""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter

from scripts.reset_noninterference_prepare import prepare
from seahaze.reset.pointer_check import acceptance_failure, type_failure

ORIGINAL_SHA256 = "27337ff56c7d90872dfd151af661a65f271ea461c52fc492b3cd8675680bf95c"


def historical_partition(raw, manifest):
    """Recompute the *historical* a-or-b split, never the new a-only gate."""
    actual = hashlib.sha256(raw).hexdigest()
    if actual != ORIGINAL_SHA256 or manifest.get("items_digest") != actual:
        raise ValueError("original data and manifest SHA-256 mismatch")
    items = json.loads(raw)["items"]
    ids = [item["item_id"] for item in items]
    operations = Counter(item["operation"] for item in items)
    if len(ids) != 441 or len(set(ids)) != 441 or operations != {
        "revoke": 82, "revise": 91, "mention": 120, "keep": 129, "control": 19,
    }:
        raise ValueError("original 441 item coverage mismatch")
    failed = {item["item_id"] for item in items if item["operation"] in {"revoke", "revise"}
              and (type_failure(item) or acceptance_failure(item))}
    counts = Counter(item["operation"] for item in items if item["item_id"] in failed)
    if len(failed) != 44 or counts != {"revoke": 28, "revise": 16}:
        raise ValueError("historical 129/44 partition mismatch")
    return items, failed


def validate_reissued(original, reissued, failed):
    """Only the original focus update may change; all 44 must really change."""
    if not isinstance(reissued, list) or len(original) != len(reissued):
        raise ValueError("reissued coverage mismatch")
    before = {item["item_id"]: item for item in original}
    after = {item["item_id"]: item for item in reissued}
    if (len(before) != len(original) or len(after) != len(reissued) or set(before) != set(after)
            or not failed.issubset(before)):
        raise ValueError("reissued IDs mismatch")
    for item_id, old in before.items():
        new = copy.deepcopy(after[item_id])
        if item_id in failed:
            index = old["positions"]["update_message_index"]
            if (type(index) is not int or not 0 <= index < len(old["messages"]) - 1
                    or old["messages"][index]["role"] != "user"
                    or new["messages"][index]["role"] != "user"
                    or not isinstance(new["messages"][index]["content"], str)
                    or not new["messages"][index]["content"].strip()
                    or new["messages"][index]["content"] == old["messages"][index]["content"]):
                raise ValueError("missing or invalid reissued focus update")
            new["messages"][index]["content"] = old["messages"][index]["content"]
        if new != old:
            raise ValueError("unexpected reissued data difference")
    return {"items": len(before), "reissued": len(failed), "unchanged": len(before) - len(failed)}


def validate_noninterference(original, reissued, historical_copies, failed):
    """Rebuild 65 copies and verify 41 focus updates propagated and 24 unchanged."""
    old = prepare({"items": original})
    new = prepare({"items": reissued})
    expected_counts = {"4:revoke": 19, "4:revise": 20, "8:revoke": 12, "8:revise": 14}
    if (old["eligible_items"] != 65 or old["counts"] != expected_counts
            or new["eligible_items"] != 65 or new["counts"] != expected_counts
            or historical_copies.get("source_sha256") != ORIGINAL_SHA256
            or historical_copies.get("items") != old["items"]):
        raise ValueError("original 65-item noninterference reference mismatch")
    old_by_id = {row["noninterference"]["source_item_id"]: row for row in old["items"]}
    new_by_id = {row["noninterference"]["source_item_id"]: row for row in new["items"]}
    if set(old_by_id) != set(new_by_id):
        raise ValueError("noninterference source IDs changed")
    changed = set(old_by_id) & failed
    if len(changed) != 41:
        raise ValueError("noninterference reissued intersection is not 41")
    validate_reissued(list(old_by_id.values()), list(new_by_id.values()), {
        old_by_id[source]["item_id"] for source in changed
    })
    return new
