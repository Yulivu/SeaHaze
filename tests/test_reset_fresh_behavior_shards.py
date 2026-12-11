import json

import pytest

from scripts.reset_fresh_behavior_shards import create, partition, preflight


class Tokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        result = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return {"input_ids": list(range(len(result))), "attention_mask": [1] * len(result)} if tokenize else result


def test_partition_keeps_pairs_together_and_has_exact_coverage():
    items = [{"item_id": str(index)} for index in range(43)]
    left, right = partition(items, 42)
    assert (len(left), len(right)) == (22, 21)
    assert {row["item_id"] for row in left}.isdisjoint(row["item_id"] for row in right)
    assert set(row["item_id"] for row in left + right) == {row["item_id"] for row in items}
    assert partition(items, 42) == (left, right)
    with pytest.raises(ValueError):
        partition(items + items[:1], 42)


def test_preflight_checks_both_conditions_and_context_limit():
    items = [{"messages": [{"role": "system", "content": "card"},
                            {"role": "user", "content": "question"}]}]
    maximum = preflight(items, Tokenizer(), 1000, 64)
    assert maximum > len("cardquestion")
    with pytest.raises(ValueError, match="context"):
        preflight(items, Tokenizer(), maximum + 63, 64)


def test_shard_new_full_automatic_checks(tmp_path):
    strict = tmp_path / "accepted"
    strict.mkdir()
    items = [{"item_id": str(i), "messages": [{"role": "system", "content": "card"},
                                                 {"role": "user", "content": "question"}]} for i in range(2)]
    (strict / "items_private.jsonl").write_text("".join(json.dumps(row) + "\n" for row in items))
    (strict / "summary_private.json").write_text(json.dumps({"stage": "fresh_full_automatic_checks", "accepted": 2,
                                                            "uniqueness_status": "unknown", "quota_complete": False}))
    manifest = create(strict=strict, out=tmp_path / "out", tokenizer=Tokenizer(), commit="test")
    assert manifest["gpu_items"] == [1, 1]
