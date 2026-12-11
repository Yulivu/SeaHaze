import json
import random

import pytest

from seahaze.reset.core_p7_ids import read_id_manifest, verify_f2_split


def test_identifier_manifests_never_accept_dialogue_records(tmp_path):
    path = tmp_path / "ids.jsonl"
    path.write_text('"a"\n"b"\n', encoding="utf-8")
    assert read_id_manifest(path) == ["a", "b"]
    path.write_text(json.dumps({"base_id": "a", "record_private": {"text": "synthetic"}}) + "\n")
    with pytest.raises(ValueError, match="strings only"):
        read_id_manifest(path)
    path.write_text('"a"\n"a"\n')
    with pytest.raises(ValueError, match="duplicates"):
        read_id_manifest(path)
    path.write_text('"' + 'x' * 300 + '"\n')
    with pytest.raises(ValueError, match="short"):
        read_id_manifest(path)


def test_independent_reserved_ids_must_match_the_f2_shuffle():
    sealed = [f"source-{i}" for i in range(8)]
    ordered = sorted(sealed)
    random.Random(17).shuffle(ordered)
    active, reserved = verify_f2_split(sealed, ordered[:3], ["dev"], seed=17, expected_sealed=8, reserve_count=3)
    assert active == set(ordered[3:]) and reserved == set(ordered[:3])
    with pytest.raises(ValueError, match="disagree"):
        verify_f2_split(sealed, [*ordered[:2], ordered[3]], ["dev"], seed=17, expected_sealed=8, reserve_count=3)
    with pytest.raises(ValueError, match="overlap"):
        verify_f2_split(sealed, ordered[:3], [ordered[3]], seed=17, expected_sealed=8, reserve_count=3)
