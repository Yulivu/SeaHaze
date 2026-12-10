from __future__ import annotations

from seahaze.reset.p9_data import (
    HistoryRecord,
    SettingEvent,
    build_history_records,
    build_pair_examples,
    build_setting_examples,
    detector_metrics,
    filter_history_events,
    locate_pairs,
    overlap_counts,
    split_base_ids,
    truth_pairs,
    tune_thresholds,
)


def _history() -> HistoryRecord:
    user_indices = (
        1,
        3,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        23,
    )
    roles = ["assistant"] * 24
    roles[0] = "system"
    for index in user_indices:
        roles[index] = "user"
    messages = tuple(
        {"role": role, "content": f"message {index}"}
        for index, role in enumerate(roles)
    )
    events = (
        SettingEvent("s1", "T1", "revoke", "L0", 1, 19),
        SettingEvent("s2", "T2", "mention", "L0", 3, 5),
        SettingEvent("s3", "T3", "mention", "L0", 7, 9),
        SettingEvent("s4", "T4", "revise", "L1", 11, 13),
        SettingEvent("s5", "T5", "revoke", "L2", 15, 17),
        SettingEvent("s6", "T6", "mention", "L0", 16, 18),
        SettingEvent("s7", "T7", "mention", "L0", 21, 23),
    )
    user_indices = tuple(index for index, message in enumerate(messages) if message["role"] == "user")
    return HistoryRecord(
        history_id="h1",
        base_id="base1",
        messages=messages,
        user_indices=user_indices,
        setting_indices=(1, 3, 7, 11, 15, 16, 21),
        events=events,
        item_ids=("i1",),
    )


def test_split_is_dialogue_level_and_deterministic() -> None:
    first = split_base_ids(["a", "b", "c", "d", "e"])
    second = split_base_ids(["e", "d", "c", "b", "a"])
    assert first == second
    assert not set(first["train"]) & set(first["validation"])
    assert len(first["train"]) + len(first["validation"]) == 5


def test_setting_examples_include_updates_mentions_and_ordinary_messages() -> None:
    history = _history()
    rows = build_setting_examples([history])
    positives = {row["message_index"] for row in rows if row["label"]}
    negatives = {row["message_index"] for row in rows if not row["label"]}
    assert positives == {1, 3, 7, 11, 15, 16, 21}
    assert {5, 9, 13, 17, 18, 23} <= negatives


def test_pair_builder_has_four_negative_classes_and_eight_per_positive() -> None:
    history = _history()
    rows, report = build_pair_examples(
        [history],
        fake_setting_indices={history.history_id: [6, 8, 10, 12]},
        seed=7,
    )
    positives = [row for row in rows if row["label"]]
    negatives = [row for row in rows if not row["label"]]
    assert len(positives) == len(truth_pairs(history)) == 3
    assert len(negatives) == 24
    assert {row["negative_kind"] for row in negatives} == {
        "mention",
        "other_change",
        "ordinary",
        "predicted_setting",
    }
    counts = report["by_negative_kind"]
    assert set(counts) == {"mention", "ordinary", "other_change", "predicted_setting"}
    assert max(counts.values()) - min(counts.values()) <= 3


def test_locate_pairs_takes_last_update_and_keeps_shared_message_for_multiple_settings() -> None:
    history = _history()
    scores = {1: 2.0, 3: 2.0, 7: -1.0}
    pairs = locate_pairs(
        history,
        scores,
        {
            (1, 15): 2.0,
            (1, 17): 3.0,
            (3, 17): 3.0,
            (7, 9): 10.0,
        },
        setting_threshold=0.0,
        pair_threshold=0.0,
    )
    assert pairs == {(1, 17), (3, 17)}


def test_detector_metrics_counts_keep_and_mention_false_marks() -> None:
    history = _history()
    predictions = {
        history.history_id: {
            (1, 19),
            (11, 13),
            (15, 17),
            (3, 13),
            (99, 17),
        }
    }
    metrics = detector_metrics([history], predictions)
    assert metrics["matched_pairs"] == 3
    assert metrics["exact_pair_recall"] == 1.0
    assert metrics["predicted_pairs"] == 5
    assert metrics["predicted_correct"] == 3
    assert metrics["pair_precision"] == 0.6
    assert metrics["mention_false"] == 1
    assert metrics["mention_n"] == 4
    assert metrics["keep_n"] == 0


def test_thresholds_are_chosen_on_history_level_metrics() -> None:
    history = _history()
    thresholds, metrics = tune_thresholds(
        [history],
        {history.history_id: {1: 3.0, 3: -1.0, 7: -2.0, 11: 1.0, 15: 0.0}},
        {
            history.history_id: {
                (1, 19): 4.0,
                (11, 13): 3.0,
                (15, 17): -2.0,
            }
        },
        precision_target=0.9,
    )
    assert thresholds["precision_target_met"] is True
    assert metrics["exact_pair_recall"] == 1.0
    assert metrics["pair_precision"] == 1.0


def test_overlap_counts_reports_each_pair() -> None:
    report = overlap_counts(
        {"train": {"a", "b"}, "validation": {"c"}},
        external={"dev": {"b", "d"}, "reserved": {"e"}},
    )
    assert report["train__validation"] == 0
    assert report["train__dev"] == 1
    assert report["validation__reserved"] == 0


def _item(
    item_id: str,
    *,
    reset_type: str = "T1",
    operation: str = "revoke",
    base_id: str = "base",
) -> dict:
    return {
        "item_id": item_id,
        "base_id": base_id,
        "history_id": f"{base_id}|h0",
        "reset_type": reset_type,
        "operation": operation,
        "ambiguity": "L0",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "standing instruction"},
            {"role": "assistant", "content": "ack"},
            {"role": "user", "content": "change it"},
            {"role": "assistant", "content": "ack"},
            {"role": "user", "content": "probe"},
        ],
        "setting": {
            "setting_id": "s0",
            "reset_type": reset_type,
            "operation": operation,
            "ambiguity": "L0",
        },
        "positions": {
            "setting_message_index": 1,
            "update_message_index": 3 if operation in {"revoke", "revise", "mention"} else None,
            "probe_message_index": 5,
        },
        "event_positions": [
            {
                "setting_id": "s0",
                "setting_message_index": 1,
                "update_message_index": 3 if operation in {"revoke", "revise", "mention"} else None,
            }
        ],
    }


def test_history_builder_deduplicates_items_and_excludes_invalid_design_cells() -> None:
    rows = [
        _item("valid"),
        _item("duplicate"),
        _item("invalid-t7", reset_type="T7", operation="revoke"),
        _item("excluded", base_id="dev"),
    ]
    histories, report = build_history_records(rows, excluded_base_ids={"dev"})
    assert len(histories) == 1
    assert histories[0].item_ids == ("duplicate", "valid")
    assert truth_pairs(histories[0]) == {(1, 3)}
    assert report["input_valid_items"] == 2
    assert report["excluded_base_dialogues"] == 1


def test_control_probe_does_not_overwrite_true_event_operation() -> None:
    original = _item("original")
    control = _item("control")
    control["reset_type"] = "T1"
    control["operation"] = "control"
    control["setting"]["operation"] = "control"
    control["positions"]["update_message_index"] = None
    control["event_positions"][0]["update_message_index"] = None
    histories, _report = build_history_records([original, control])
    assert len(histories) == 1
    assert histories[0].events[0].operation == "revoke"
    assert truth_pairs(histories[0]) == {(1, 3)}


def test_history_builder_separates_reused_history_id_with_different_messages() -> None:
    first = _item("first")
    second = _item("second")
    second["messages"][2]["content"] = "different ack"
    histories, _report = build_history_records([first, second])
    assert len(histories) == 2
    assert histories[0].history_id != histories[1].history_id


def test_leave_one_type_out_removes_setting_pairs_and_setting_examples() -> None:
    history = _history()
    filtered = filter_history_events(history, {"T4"})
    assert all(event.reset_type != "T4" for event in filtered.events)
    setting_rows = build_setting_examples([history], excluded_types={"T4"})
    assert not any(
        row["message_index"] == 11 and row["label"]
        for row in setting_rows
    )
    pair_rows, _report = build_pair_examples(
        [history],
        fake_setting_indices={history.history_id: [6, 8, 10, 12]},
        excluded_types={"T4"},
        seed=7,
    )
    assert all(row["reset_type"] != "T4" for row in pair_rows if row["label"])


def test_cross_history_hard_negative_reads_setting_text_from_source_history() -> None:
    base = _history()
    first = HistoryRecord(
        history_id=base.history_id,
        base_id=base.base_id,
        messages=base.messages,
        user_indices=base.user_indices,
        setting_indices=(1, 11, 15),
        events=tuple(
            event
            for event in base.events
            if event.setting_id in {"s1", "s4", "s5"}
        ),
        item_ids=base.item_ids,
    )
    user_indices = tuple(range(1, 40, 2))
    messages = []
    for index in range(40):
        role = "user" if index in user_indices else "assistant"
        messages.append({"role": role, "content": f"source two message {index}"})
    second = HistoryRecord(
        history_id="h2",
        base_id="base2",
        messages=tuple(messages),
        user_indices=user_indices,
        setting_indices=(1,),
        events=(SettingEvent("s2", "T2", "mention", "L0", 1, 3),),
        item_ids=("i2",),
    )
    rows, _report = build_pair_examples(
        [first, second],
        fake_setting_indices={"h1": [6], "h2": [29, 31]},
        seed=8,
    )
    cross = [
        row
        for row in rows
        if row["negative_kind"] == "predicted_setting"
        and row["source_history_id"] == "h2"
    ]
    assert cross
    assert all(row["setting_text_private"].startswith("source two message") for row in cross)
    mention_cross = [
        row
        for row in rows
        if row["negative_kind"] == "mention"
        and row["source_history_id"] == "h2"
    ]
    assert mention_cross
    assert all(
        not row["setting_text_private"].startswith("source two message")
        for row in mention_cross
    )
    assert all(row["message_text_private"].startswith("source two message") for row in mention_cross)
