from types import SimpleNamespace

import pytest

from scripts import s11_prepare_m as prepare


def test_detector_cache_requires_matching_ideal_and_valid_unique_refs(monkeypatch):
    question = SimpleNamespace(question_id="base", old_sessions=[SimpleNamespace(messages=[None, None])],
                               new_sessions=[SimpleNamespace(messages=[None])])
    monkeypatch.setattr(prepare, "ideal_location", lambda q: {"upd": [(1, 0)], "old": [(0, 0)]})
    record = {"base_id": "base", "ideal": {"upd": [[1, 0]], "old": [[0, 0]]},
              "upd": [[1, 0]], "old": [[0, 1]]}
    prepare.verify_detector([question], [record])
    with pytest.raises(ValueError, match="duplicate detector record"):
        prepare.verify_detector([question], [record, record])
    with pytest.raises(ValueError, match="incomplete"):
        prepare.verify_detector([question], [])
    with pytest.raises(ValueError, match="ideal"):
        prepare.verify_detector([question], [{**record, "ideal": {}}])
    with pytest.raises(ValueError, match="out-of-bounds"):
        prepare.verify_detector([question], [{**record, "upd": [[2, 0]]}])
    with pytest.raises(ValueError, match="duplicate detector references"):
        prepare.verify_detector([question], [{**record, "old": [[0, 1], [0, 1]]}])
