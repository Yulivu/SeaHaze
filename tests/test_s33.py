from scripts import s33_common, s33_quality


def _item():
    return {
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "rule"},
            {"role": "assistant", "content": "ack"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "update"},
            {"role": "assistant", "content": "ack"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "a3"},
            {"role": "user", "content": "query"},
        ],
        "rule_index": 3,
        "update_index": 7,
        "mention_index": None,
    }


def test_neutral_messages_remove_rule_and_update_pairs():
    messages = s33_quality.neutral_messages(_item())
    assert [message["content"] for message in messages] == [
        "system",
        "u2",
        "a2",
        "u3",
        "a3",
        "query",
    ]


def test_degenerate_short_empty_and_repeated_four_gram():
    assert s33_common.degenerate([1, 2, 3, 4], "text")
    assert s33_common.degenerate(list(range(12)), "")
    repeated = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]
    assert s33_common.degenerate(repeated, "nonempty")
    assert not s33_common.degenerate([1, 2, 3, 4, 5, 6], "nonempty")


def test_paired_by_base_skips_missing_quality_values():
    rows = {
        ("a", "left"): {
            "condition": "left",
            "item_id": "a",
            "base_id": "A",
            "quality": {"naturalness_nll": 1.0},
        },
        ("a", "right"): {
            "condition": "right",
            "item_id": "a",
            "base_id": "A",
            "quality": {"naturalness_nll": 2.0},
        },
        ("b", "left"): {
            "condition": "left",
            "item_id": "b",
            "base_id": "B",
            "quality": {"naturalness_nll": None},
        },
        ("b", "right"): {
            "condition": "right",
            "item_id": "b",
            "base_id": "B",
            "quality": {"naturalness_nll": 2.0},
        },
    }
    value = s33_common.paired_by_base(rows, "left", "right", "naturalness_nll")
    assert value is not None
    assert value["items"] == 1
    assert value["base_dialogues"] == 1


def test_paired_checks_supports_multi_rule_fields():
    rows = {
        ("a", "left"): {
            "condition": "left",
            "item_id": "a",
            "base_id": "A",
            "group": "revise",
            "query_kind": "target-1",
            "checks": {"target_correct": True},
        },
        ("a", "right"): {
            "condition": "right",
            "item_id": "a",
            "base_id": "A",
            "group": "revise",
            "query_kind": "target-1",
            "checks": {"target_correct": False},
        },
    }
    value = s33_common.paired_checks(rows, "left", "right", "target_correct")
    assert value is not None
    assert value["mean"] == 1.0


def test_simple_prepare_is_self_contained():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert messages and kwargs["tokenize"] is False
            return "prompt"

        def __call__(self, text, add_special_tokens=False):
            assert not add_special_tokens
            return {"input_ids": [1, 2, 3]}

    prepared = s33_quality.simple_prepare(
        Tokenizer(), [{"role": "user", "content": "prompt"}]
    )
    assert prepared["full_ids"] == [1, 2, 3]
    assert prepared["prefix_ids"] == [1, 2]
    assert prepared["tail_ids"] == [3]

