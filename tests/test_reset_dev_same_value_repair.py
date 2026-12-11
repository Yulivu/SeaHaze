import copy
import hashlib
import json

import pytest

from scripts import reset_dev_same_value_prepare as runner
from seahaze.reset.dev_repair_preparation import prepare_dev_repair
from seahaze.reset.dev_same_value_repair import prepare_same_value_requests
from seahaze.reset.history_v2 import build_dev_v2
from tests.test_reset_dev_repair_preparation import inputs


def case():
    original, _, _, _ = inputs(old="same", new="same")
    original[0]["reset_type"] = original[0]["setting"]["reset_type"] = "T2"
    v1 = [copy.deepcopy(original[0])]
    v2, _ = build_dev_v2(v1)
    selected = copy.deepcopy(v2)
    prepared = prepare_dev_repair(original, v1, v2, selected, expected_keys=1, expected_same=1)
    return prepared, original


def test_prepares_deterministic_distinct_unmerged_requests_without_changing_source():
    prepared, original = case()
    before = copy.deepcopy(original)
    table = {"T1": [], "T2": [], "T3": [], "T5": [], "T7": [], "T8": []}
    kind = original[0]["reset_type"]
    assert kind in {"T2", "T3", "T5", "T7"}
    table[kind] = ["same", "same again", "different"]
    result = prepare_same_value_requests(prepared, original, table, expected=1)
    assert result == prepare_same_value_requests(prepared, original, table, expected=1)
    assert result["requests_private"][0]["item_private"]["setting"]["new_value"] == "different"
    assert result["eligible_for_merge"] is False and result["judges_complete"] is False
    assert original == before


def test_missing_alternative_or_duplicate_key_fails_closed():
    prepared, original = case()
    kind = original[0]["reset_type"]
    with pytest.raises(ValueError, match="no non-overlapping"):
        prepare_same_value_requests(prepared, original, {kind: ["same", "same extra"]}, expected=1)
    prepared["same_value_keys_private"] *= 2
    with pytest.raises(ValueError, match="coverage"):
        prepare_same_value_requests(prepared, original, {kind: ["different"]}, expected=2)


def test_t8_uses_only_values_for_the_same_question():
    from seahaze.reset.dev_same_value_repair import _alternatives

    setting = {"reset_type": "T8", "old_value": "same", "probe": "Question?"}
    table = {"T8": [{"question": "Question", "value": "same"},
                    {"question": "Question", "value": "new"},
                    {"question": "Other", "value": "other"}]}
    assert _alternatives(setting, table) == ["new"]


def test_preparation_requires_phrase_and_dev_source_provenance(tmp_path, monkeypatch):
    paths = {name: tmp_path / name for name in ("prepared", "original", "v1", "v2", "phrase", "manifest")}
    paths["prepared"].write_text("{}")
    paths["original"].write_text('{}\n')
    paths["v1"].write_text("v1")
    paths["v2"].write_text("v2")
    paths["phrase"].write_text("{}")
    manifest = {"stage": "t3_replacement_prepared", "input_digests_private": [
        hashlib.sha256(paths[name].read_bytes()).hexdigest() for name in ("v1", "v2", "phrase")]}
    paths["manifest"].write_text(json.dumps(manifest))
    monkeypatch.setattr(runner, "replay_preparation", lambda *args: None)
    monkeypatch.setattr(runner, "prepare_same_value_requests", lambda *args, **kwargs:
                        {"requests_private": [], "eligible_for_merge": False})
    args = [paths[name] for name in ("prepared", "original", "v1", "v2", "phrase", "manifest")]
    assert runner.prepare(*args, code_commit="synthetic")["eligible_for_merge"] is False
    paths["phrase"].write_text('{"different": true}')
    with pytest.raises(ValueError, match="provenance"):
        runner.prepare(*args, code_commit="synthetic")
