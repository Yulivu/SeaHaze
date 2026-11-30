from __future__ import annotations

from types import SimpleNamespace

from scripts import s21_section7_run as run


def _prepared():
    spans = {
        1: (10, 15),
        3: (30, 35),
        5: (40, 45),
        6: (70, 75),
        7: (50, 55),
    }
    return {"message_token_spans": spans}


def _item(scenario="C", demo=None):
    return {
        "scenario": scenario,
        "question": SimpleNamespace(notes={"trigger": "trigger", "phrase_p1": "old"}),
        "demo_assistant_indices": list(demo or []),
    }


def test_c3_forward_routes_all_old_spans_to_final_update(monkeypatch):
    monkeypatch.setattr(run, "_action_span", lambda prepared, item, meta: (10, 12))
    meta = {
        "rule_index": 1,
        "update_indices": [3, 5, 7],
        "final_update_index": 7,
        "demo_assistant_indices": [],
    }

    routes = run._forward_routes(_prepared(), _item(), meta, "FWD-b")

    assert routes == [
        ((10, 12), (50, 55)),
        ((30, 35), (50, 55)),
        ((40, 45), (50, 55)),
    ]


def test_demonstration_extended_route_includes_assistant_span(monkeypatch):
    monkeypatch.setattr(run, "_action_span", lambda prepared, item, meta: (10, 12))
    meta = {
        "rule_index": 1,
        "update_indices": [7],
        "final_update_index": 7,
        "demo_assistant_indices": [6],
    }

    routes = run._forward_routes(
        _prepared(),
        _item(scenario="D", demo=[6]),
        meta,
        "FWD-b-E",
    )

    assert routes == [
        ((10, 12), (50, 55)),
        ((70, 75), (50, 55)),
    ]


def test_deleted_rule_skips_marker_mapping(monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("deleted rule must not be mapped")

    monkeypatch.setattr(run, "_action_span", fail)
    result = run._intervention(
        _prepared(),
        _item(scenario="A"),
        {
            "rule_index": None,
            "update_indices": [7],
            "final_update_index": 7,
            "demo_assistant_indices": [],
        },
        "del",
    )

    assert result["bias"] is None
    assert result["routes"] == []
    assert result["adapt"] is None
    assert result["action_marker_found"] is False


def test_merge_report_requires_p2_without_any_stale_phrase():
    chains = [{"chain_id": "C|seg|c3", "updates": ["u1", "u2", "u3"]}]
    items = [
        {
            "merge_chain_id": "C|seg|c3",
            "scenario": "C",
            "group": "revise",
            "p1": "blue lantern",
            "p2": "red lantern",
            "inserted_phrases": ["green lantern", "yellow lantern"],
        }
    ]
    rows = [
        {
            "chain_id": "C|seg|c3",
            "scenario": "C",
            "group": "revise",
            "step": index,
            "cancelled": False,
            "output_private": output,
        }
        for index, output in enumerate(("u1", "u2", "red lantern"))
    ]

    report = run._merge_report(rows, chains, items)

    assert report["results"]["c3"]["revise"]["revise_final_correct"] == 1
