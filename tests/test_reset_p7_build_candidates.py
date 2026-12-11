from pathlib import Path

import pytest

from scripts.reset_p7_build_candidates import build_candidates
from seahaze.reset.core_p7_updates import collect_requests
from seahaze.reset.design import is_valid_p7_type_operation
from seahaze.reset.phrases import load_phrase_table
from tests.test_reset_p7_core_source import synthetic_candidate


def test_synthetic_candidate_build_is_legal_and_has_at_most_five_histories():
    source, _ = synthetic_candidate()
    options = {"dev_base_ids": {"dev"}, "reserved_base_ids": {f"reserved-{i}" for i in range(300)},
               "phrase_table": load_phrase_table(Path("data/reset/phrase_table_draft_v1.json")),
               "histories_per_dialogue": 3, "twin_fraction": 1}
    items, summary = build_candidates([source], **options)
    assert summary["source_dialogues"] == 1 and summary["candidate_items"] == len(items)
    assert len({item["history_id"] for item in items}) <= 5
    assert all(is_valid_p7_type_operation(item["reset_type"], item["operation"]) for item in items)
    assert items == build_candidates([source], **options)[0]
    collect_requests(items)
    with pytest.raises(ValueError, match="overlap"):
        build_candidates([source], **{**options, "dev_base_ids": {"used"}})
