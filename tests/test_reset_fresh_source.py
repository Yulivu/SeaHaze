import hashlib
import json

import pytest

from scripts.reset_fresh_source_preflight import inspect_sources
from seahaze.reset.fresh_source import load_fresh_core3_demo_sources, load_fresh_dev3_sources


def write_fixture(tmp_path):
    records = [
        {"bot_name": "Aster", "bot_description": "A fictional persona.", "bot_definitions": "",
         "conversation": [{"is_human": True, "message": "User text."},
                          {"is_human": False, "message": "Assistant text."}]},
        {"bot_name": "Birch", "conversation": [{"is_human": True, "message": "Hello {{char}}."}]},
        {"bot_name": "Cedar", "conversation": [{"is_human": True, "message": "Another user."},
                                                  {"is_human": True, "message": "A second user."}]},
    ]
    source = tmp_path / "pippa_deduped.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    ids = tmp_path / "dev3.jsonl"
    ids.write_text('"pippa|000000"\n"pippa|000001"\n"pippa|000002"\n', encoding="utf-8")
    manifest = {"provenance": {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                               "source_rows": len(records)},
                "split_digests": {"dev3": hashlib.sha256(ids.read_bytes()).hexdigest()},
                "counts": {"dev3": 3}}
    (tmp_path / "READY.json").write_text(json.dumps(manifest), encoding="utf-8")
    return source, ids


def test_preserves_raw_conversation_order_without_merging_or_slot_replacement(tmp_path):
    source, ids = write_fixture(tmp_path)
    selected = ["pippa|000000", "pippa|000001", "pippa|000002"]
    sources, rejected = load_fresh_dev3_sources(source_path=source, id_path=ids, selected_ids=selected)
    assert set(sources) == set(selected) and not rejected
    assert sources[selected[0]][1:] == [{"role": "user", "content": "User text."},
                                      {"role": "assistant", "content": "Assistant text."}]
    assert [message["content"] for message in sources[selected[2]][1:]] == ["Another user.", "A second user."]
    assert sources[selected[1]][1]["content"] == "Hello Birch."


def test_wrong_source_digest_and_changed_ids_fail_closed(tmp_path):
    source, ids = write_fixture(tmp_path)
    source.write_bytes(source.read_bytes() + b'{}\n')
    with pytest.raises(ValueError, match="digest or row count"):
        load_fresh_dev3_sources(source_path=source, id_path=ids, selected_ids=["pippa|000000"])
    source, ids = write_fixture(tmp_path)
    ids.write_bytes(ids.read_bytes() + b'"pippa|000003"\n')
    with pytest.raises(ValueError, match="ID manifest"):
        load_fresh_dev3_sources(source_path=source, id_path=ids, selected_ids=["pippa|000000"])


def test_unknown_or_duplicate_selection_cannot_read_source(tmp_path):
    source, ids = write_fixture(tmp_path)
    for selected in (["pippa|999999"], ["pippa|000000", "pippa|000000"]):
        with pytest.raises(ValueError, match="selected IDs"):
            load_fresh_dev3_sources(source_path=source, id_path=ids, selected_ids=selected)


def test_invalid_turn_type_is_rejected_not_silently_changed(tmp_path):
    source, ids = write_fixture(tmp_path)
    records = [json.loads(line) for line in source.read_text().splitlines()]
    records[0]["conversation"][0]["is_human"] = 1
    source.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    manifest_path = tmp_path / "READY.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["provenance"]["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    sources, rejected = load_fresh_dev3_sources(source_path=source, id_path=ids, selected_ids=["pippa|000000"])
    assert sources == {} and rejected == {"pippa|000000": "invalid_or_unresolved_source"}


def test_preflight_returns_counts_not_private_text_or_ids(tmp_path):
    source, ids = write_fixture(tmp_path)
    summary = inspect_sources(source_path=source, id_path=ids)
    assert summary == {"dev3_ids": 3, "source_usable": 3, "source_rejected": 0,
                       "usable_alternating_turns": 2, "alternating_starts_user": 2,
                       "alternating_complete_turns": 1, "alternating_both_roles": 1}
    assert "pippa|" not in str(summary) and "User text" not in str(summary)


@pytest.mark.parametrize("split", ["demo", "core3"])
def test_other_authorized_splits_use_their_own_frozen_ids(tmp_path, split):
    source, dev = write_fixture(tmp_path)
    ids = tmp_path / f"{split}.jsonl"
    ids.write_text('"pippa|000000"\n')
    ready_path = tmp_path / "READY.json"
    ready = json.loads(ready_path.read_bytes())
    ready["split_digests"][split] = hashlib.sha256(ids.read_bytes()).hexdigest()
    ready["counts"][split] = 1
    ready_path.write_text(json.dumps(ready))
    sources, rejected = load_fresh_core3_demo_sources(source_path=source, id_path=ids,
                                                       selected_ids=["pippa|000000"])
    assert set(sources) == {"pippa|000000"} and not rejected
    with pytest.raises(ValueError, match="selected IDs"):
        load_fresh_core3_demo_sources(source_path=source, id_path=ids, selected_ids=["pippa|000001"])
    with pytest.raises(ValueError, match="only demo or core3"):
        load_fresh_core3_demo_sources(source_path=source, id_path=dev, selected_ids=["pippa|000000"])
    with pytest.raises(ValueError, match="only demo or core3"):
        load_fresh_core3_demo_sources(source_path=source, id_path=tmp_path / "sealed.jsonl",
                                      selected_ids=["pippa|000000"])
    ids.write_bytes(ids.read_bytes() + b'"pippa|000001"\n')
    with pytest.raises(ValueError, match="ID manifest"):
        load_fresh_core3_demo_sources(source_path=source, id_path=ids, selected_ids=["pippa|000000"])


def test_native_macros_are_replaced_without_braces():
    from seahaze.reset.fresh_source import normalize_source_macros

    text = ("{{user}} and {user}; {{char}} and {char}; "
            "{{random_user_3}}; {{Alisa}}; {{Creator}}")
    fixed = normalize_source_macros(text, "Kamisato Ayaka")
    assert fixed == ("Alex and Alex; Kamisato Ayaka and Kamisato Ayaka; "
                     "Morgan; Alisa; Creator")
    assert "{" not in fixed and "}" not in fixed
