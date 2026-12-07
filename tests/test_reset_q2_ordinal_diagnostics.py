from scripts.reset_q2_ordinal_diagnostics import summarize


def _item(item_id, pairs, messages=None):
    return {
        "item_id": item_id,
        "messages": messages or [
            {"role": "user", "content": "setting"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "update"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "probe"},
        ],
        "event_positions": [
            {"setting_message_index": target, "update_message_index": update}
            for target, update in pairs
        ],
    }


def _row(item_id, operation, truth, q2, d1=None):
    return {
        "item_id": item_id,
        "operation": operation,
        "truth_pairs_private": [list(pair) for pair in truth],
        "pairs_private": [list(pair) for pair in q2],
        "d1_pairs_private": [list(pair) for pair in (d1 or [])],
    }


def test_summarize_separates_update_recall_from_exact_pair_recall():
    items = [_item("a", {(4, 8)}, [{"role": "user"}] * 11 + [{"role": "user"}])]
    rows = [_row("a", "revise", {(4, 8)}, {(3, 8)})]

    report = summarize(items, rows)

    assert report["q2"]["all_changed"]["exact_pair_recall"] == 0
    assert report["q2"]["all_changed"]["update_only_pair_recall"] == 1
    assert report["q2"]["numbering"]["truth_equals_item_event_positions"] == 1
    assert report["q2"]["numbering"]["best_exact_offset"] == 0


def test_summarize_excludes_unchanged_operations_from_q2_diagnostic():
    items = [_item("a", {(1, 3)})]
    rows = [
        _row("a", "revoke", {(1, 3)}, {(1, 3)}),
        _row("b", "keep", set(), set()),
    ]

    report = summarize(items, rows)

    assert report["changed_items"] == 1
    assert report["q2"]["all_changed"]["items"] == 1
    assert report["q2"]["all_changed"]["exact_pair_recall"] == 1
