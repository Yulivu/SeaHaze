import copy

import pytest

from scripts import reset_dev3_versions as versions
from scripts.reset_noninterference_prepare import prepare


def source(index, r_count, operation):
    return {"item_id": f"item-{index}", "r_count": r_count, "operation": operation,
            "setting": {"setting_id": "focus"},
            "positions": {"setting_message_index": 1, "update_message_index": 5, "probe_message_index": 7},
            "messages": [{"role": "system", "content": "persona"},
                         {"role": "user", "content": 'Start every reply with "old".'},
                         {"role": "assistant", "content": "ack"},
                         {"role": "user", "content": 'When I greet you, call me "Alex".'},
                         {"role": "assistant", "content": "ack"},
                         {"role": "user", "content": "original update"},
                         {"role": "assistant", "content": "ack"},
                         {"role": "user", "content": "probe"}],
            "truth_events": [{"setting_id": "focus", "operation": operation, "setting_message_index": 1},
                             *[{"setting_id": f"s{j}", "operation": "keep", "setting_message_index": 3}
                               for j in range(r_count - 1)]]}


def fixture():
    counts = [(4, "revoke", 19), (4, "revise", 20), (8, "revoke", 12), (8, "revise", 14)]
    original = []
    for r_count, operation, count in counts:
        for _ in range(count):
            original.append(source(len(original), r_count, operation))
    failed = {item["item_id"] for item in original[:41]}
    new = copy.deepcopy(original)
    for item in new[:41]:
        item["messages"][5]["content"] = "reissued update"
    copies = prepare({"items": original})
    copies["source_sha256"] = versions.ORIGINAL_SHA256
    return original, new, failed, copies


def test_noninterference_version_checks_all_65_and_41_propagations():
    old, new, failed, copies = fixture()
    assert versions.validate_reissued(old, new, failed) == {"items": 65, "reissued": 41, "unchanged": 24}
    assert versions.validate_noninterference(old, new, copies, failed)["eligible_items"] == 65
    new[-1]["messages"][1]["content"] = "unexpected modification"
    with pytest.raises(ValueError, match="difference"):
        versions.validate_noninterference(old, new, copies, failed)


def test_missing_update_and_historical_reference_fail_closed():
    old, new, failed, copies = fixture()
    new[0]["messages"][5]["content"] = old[0]["messages"][5]["content"]
    with pytest.raises(ValueError, match="missing or invalid"):
        versions.validate_reissued(old, new, failed)
    copies["source_sha256"] = "wrong"
    with pytest.raises(ValueError, match="reference"):
        versions.validate_noninterference(old, new, copies, failed)


def test_original_requires_expected_file_and_manifest_hash():
    with pytest.raises(ValueError, match="SHA-256"):
        versions.historical_partition(b'{"items":[]}', {"items_digest": versions.ORIGINAL_SHA256})
