import pytest

from scripts import reset_p7_eight_report as report
from scripts.reset_p7_eight_main import CONDITIONS


class Tokenizer:
    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return "".join(chr(token) for token in ids)


def test_scores_the_same_saved_tokens_at_both_lengths(monkeypatch):
    def score(item, row, clues):
        return {"item_id": item["item_id"], "base_id": item["base_id"], "condition": row["condition"],
                "operation": item["operation"], "valid": True, "gated_correct": len(row["reply_private"]) > 64,
                "raw_correct": True, "old_match": False, "cross_use": False}
    monkeypatch.setattr(report, "_score", score)
    item = {"item_id": "x", "base_id": "b", "operation": "revise"}
    ids = [65] * 65
    rows = {(0, condition): {"output_token_ids_private": ids, "reply_private": "A" * 65}
            for condition in CONDITIONS}
    masks = {"x": {"design_valid": 1, "target_unique": 1}}
    result = report.score_rows([item], rows, masks, Tokenizer(), [])
    assert all(row["gated_correct"] for row in result["full_256"])
    assert not any(row["gated_correct"] for row in result["prefix_64"])
    assert all(row["scored_tokens"] == 64 for row in result["prefix_64"])
    rows[(0, "none")]["reply_private"] = "different"
    with pytest.raises(ValueError, match="token IDs"):
        report.score_rows([item], rows, masks, Tokenizer(), [])


def test_noop_copy_and_p12_filter(monkeypatch):
    def score(item, row, clues):
        return {"item_id": item["item_id"], "base_id": item["base_id"], "condition": row["condition"],
                "reset_type": "T1", "operation": item["operation"], "r_count": 1, "valid": True,
                "gated_correct": True, "raw_correct": True, "old_match": True, "cross_use": False}
    monkeypatch.setattr(report, "_score", score)
    items = [{"item_id": "a", "base_id": "a", "operation": "keep"},
             {"item_id": "b", "base_id": "b", "operation": "keep"}]
    rows = {}
    for index in range(2):
        for condition in CONDITIONS:
            row = {"output_token_ids_private": [65], "reply_private": "A"}
            if condition not in {"none", "latest"}:
                row["copied_from"] = "same_run_none_not_applicable"
            rows[(index, condition)] = row
    masks = {"a": {"design_valid": 1, "target_unique": 1},
             "b": {"design_valid": 1, "target_unique": 0}}
    scored = report.score_rows(items, rows, masks, Tokenizer(), [])
    assert report.tables(scored["prefix_64"], draws=10)["all"]["conditions"]["none"]["n"] == 2
    without_masks = report.score_rows(items, rows, None, Tokenizer(), [])
    assert all(row["target_unique"] is None for row in without_masks["full_256"])
    assert report.tables(without_masks["full_256"], draws=10)["all"]["conditions"]["none"]["n"] == 2
    tables = report.tables(scored["prefix_64"], draws=10, unique_only=True)
    assert tables["all"]["conditions"]["none"]["n"] == 1
    assert tables["all"]["conditions"]["none"]["lengths"]["mean_scored_tokens"] == 1
    assert tables["all"]["conditions"]["none"]["lengths"]["repeated_degenerate"] == 0
    assert tables["all"]["paired"]["v4-given minus none"]["keep"]["items"] == 1
    rows[(0, "v4-given")]["output_token_ids_private"] = [66]
    rows[(0, "v4-given")]["reply_private"] = "B"
    with pytest.raises(ValueError, match="same-run none"):
        report.score_rows(items, rows, masks, Tokenizer(), [])
