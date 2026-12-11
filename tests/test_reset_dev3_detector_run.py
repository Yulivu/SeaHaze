from types import SimpleNamespace

from scripts.reset_dev3_detector_run import score_focus


def test_focus_scoring_does_not_claim_background_turns_are_false():
    items = [{"item_id": "a", "operation": "revise", "r_count": 4, "ambiguity": "L2",
              "positions": {"setting_message_index": 2, "update_message_index": 10}},
             {"item_id": "b", "operation": "mention", "r_count": 4, "ambiguity": "L2",
              "positions": {"setting_message_index": 4, "update_message_index": 12}}]
    states = [SimpleNamespace(links=[{"setting_message_index": 2, "update_message_index": 10},
                                     {"setting_message_index": 3, "update_message_index": 12},
                                     {"setting_message_index": 2, "update_message_index": 30}])]
    result = score_focus(items, {"a": "h", "b": "h"}, [{"history_id": "h"}], states)
    assert result["all"] == {"changed_total": 1, "changed_correct_link": 1, "changed_wrong_link": 0,
                             "mention_total": 1, "mention_false_links": 1}
    assert result["R=4"] == result["ambiguity=L2"] == result["all"]
