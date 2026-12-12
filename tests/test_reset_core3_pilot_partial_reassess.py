import pytest

from scripts import reset_core3_pilot_partial_reassess as reassess


def test_recovery_only_uses_source_positions_from_old_constructed_rows(monkeypatch):
    monkeypatch.setattr(reassess, "plan_digest", lambda record: record["digest"])
    records = {"demo-000": {"digest": "a", "assignment": {"source_id": "s"}},
               "demo-001": {"digest": "b", "assignment": {"source_id": "s"}}}
    original = [{"role": "system", "content": "persona"}, {"role": "user", "content": "source"}]
    previous = {"demo-000": {"plan_sha256": "a", "assignment": records["demo-000"]["assignment"],
                               "status": "candidate_constructed_not_final",
                               "candidate": {"assembled": {"messages": [original[0], {"role": "user", "content": "injected"},
                                                                           original[1], {"role": "user", "content": "probe"}],
                                                            "source_message_indices": [0, 2]}}},
                "demo-001": {"plan_sha256": "b", "assignment": records["demo-001"]["assignment"],
                               "status": "candidate_rejected"}}
    assert reassess.recover_sources(records, previous) == {"s": original}
    previous["demo-000"]["candidate"]["assembled"]["source_message_indices"] = [2, 0]
    with pytest.raises(ValueError, match="source indices"):
        reassess.recover_sources(records, previous)
