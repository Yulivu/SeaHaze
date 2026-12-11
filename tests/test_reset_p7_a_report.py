import hashlib
import json

import pytest

from scripts.reset_p7_a_report import build_report, read_p12_masks, score_rows, select_for_report


def test_same_run_pair_and_invalid_exclusion(monkeypatch):
    items = [
        {"item_id": "a", "base_id": "a", "reset_type": "T1", "operation": "keep"},
        {"item_id": "b", "base_id": "b", "reset_type": "T6", "operation": "revise"},
    ]
    pairs = {i: {"rows": [{"condition": c, "item_id": item["item_id"]} for c in ("none", "latest")]}
             for i, item in enumerate(items)}

    def fake_score(item, row, _clues):
        return {**item, "condition": row["condition"], "ambiguity": "L0", "r_count": 1,
                "history_tokens": 8000, "valid": True, "gated_correct": row["condition"] == "latest",
                "raw_correct": row["condition"] == "latest", "old_match": False, "cross_use": False}

    monkeypatch.setattr("scripts.reset_p7_a_report._score", fake_score)
    scored = score_rows(items, pairs, [])
    assert [row["design_valid"] for row in scored] == [1, 1, 0, 0]
    report = build_report(scored, draws=10)
    assert report["all"]["conditions"]["none"]["n"] == 1
    assert report["all"]["latest_minus_none"]["mean"] == 1
    assert "reset_type=T6" not in report
    assert build_report(scored, draws=10, include_invalid=True)["all"]["conditions"]["none"]["n"] == 2


def test_distinct_p12_filters_preserve_keep_and_control():
    items = [
        {"item_id": "keep", "reset_type": "T1", "operation": "keep"},
        {"item_id": "control", "reset_type": "T1", "operation": "control"},
        {"item_id": "revoke", "reset_type": "T1", "operation": "revoke"},
        {"item_id": "same", "reset_type": "T1", "operation": "revise",
         "setting": {"old_value": "same", "new_value": "same"}},
        {"item_id": "distinct", "reset_type": "T1", "operation": "revise",
         "setting": {"old_value": "old", "new_value": "new"}},
        {"item_id": "invalid", "reset_type": "T6", "operation": "revise"},
    ]
    rows = [{"item_id": item["item_id"], "condition": condition}
            for item in items for condition in ("none", "latest")]
    masks = {item["item_id"]: {"design_valid": 1, "target_unique": 1} for item in items}
    masks["revoke"]["target_unique"] = 0
    selected, info = select_for_report(items, rows, distinct_revisions_only=True, masks=masks)
    assert info == {"reported_items": 3, "exclusions": {"design_invalid": 1, "not_unique": 1,
                                                        "revision_not_distinct": 1}}
    assert {row["item_id"] for row in selected} == {"keep", "control", "distinct"}
    masks["keep"]["target_unique"] = 0
    with pytest.raises(ValueError, match="not applicable"):
        select_for_report(items, rows, distinct_revisions_only=True, masks=masks)
    masks["keep"]["target_unique"] = 1
    with pytest.raises(ValueError, match="response coverage"):
        select_for_report(items, rows[:-3], distinct_revisions_only=True, masks=masks)


def test_p12_mask_requires_matching_input_and_mask_provenance(tmp_path):
    raw = b'{"item_id":"x"}\n'
    items = [{"item_id": "x"}]
    mask_raw = json.dumps({"items": [{"dataset": "dev", "item_id": "x", "design_valid": 1,
                                      "target_unique": 1}]}).encode()
    (tmp_path / "masks_private.json").write_bytes(mask_raw)
    info = {"stage": "p12_uniqueness", "complete": True,
            "selfcheck": {"judges": {family: {"judged": 100, "correct": 95}
                                      for family in ("qwen", "gemma", "llama")}},
            "input_digests_private": {"dev": hashlib.sha256(raw).hexdigest()},
            "masks_digest_private": hashlib.sha256(mask_raw).hexdigest()}
    (tmp_path / "report_private.json").write_text(json.dumps(info))
    assert set(read_p12_masks(tmp_path, raw, items)) == {"x"}
    with pytest.raises(ValueError, match="provenance"):
        read_p12_masks(tmp_path, raw + b" ", items)
    info["selfcheck"]["judges"]["llama"]["judged"] = 15
    (tmp_path / "report_private.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="self-check gate"):
        read_p12_masks(tmp_path, raw, items)
