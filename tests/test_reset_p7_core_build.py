import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.reset_p7_build_candidates import build_source_candidates
from scripts.reset_p7_core_build import build_checkpoints, load_checkpoints, run, validate_candidate_pool
from seahaze.reset.phrases import load_phrase_table
from tests.test_reset_p7_core_source import synthetic_candidate


def sources():
    _, messages = synthetic_candidate()
    return [{"base_id": f"used-{i}", "history_tokens": 8000, "messages": messages} for i in range(3)]


def options():
    return {"phrase_table": load_phrase_table(Path("data/reset/phrase_table_draft_v1.json")), "seed": 11,
            "histories_per_dialogue": 3, "probes_per_setting": 3, "twin_fraction": 0.3, "per_cell": 2}


def test_resume_preserves_partial_files_and_matches_uninterrupted_build(tmp_path):
    source_list = sources()
    interrupted = tmp_path / "interrupted"
    interrupted.mkdir()
    partial = interrupted / "000000.0000.json"
    partial.write_text("{")
    calls = []

    def build(source, counts, **kwargs):
        calls.append(source["base_id"])
        if len(calls) == 2:
            raise RuntimeError("synthetic interruption")
        return build_source_candidates(source, counts, **kwargs)

    with pytest.raises(RuntimeError, match="interruption"):
        build_checkpoints(source_list, interrupted, build_one=build, **options())
    assert partial.read_text() == "{" and len(load_checkpoints(interrupted, source_list)) == 1
    resumed, resume_summary = build_checkpoints(source_list, interrupted, **options())
    fresh, fresh_summary = build_checkpoints(source_list, tmp_path / "fresh", **options())
    assert resumed == fresh and resume_summary == fresh_summary
    assert partial.read_text() == "{"


def test_candidate_validation_rejects_bad_sources_and_duplicate_probes(tmp_path):
    source_list = sources()
    records, _ = build_checkpoints(source_list, tmp_path, **options())
    items = [item for record in records.values() for item in record["items_private"]]
    active = {source["base_id"] for source in source_list}
    reserved = {f"reserved-{i}" for i in range(300)}
    report = validate_candidate_pool(items, active, reserved, {"dev"}, per_cell=2)
    assert not report["pass"] and report["candidate_shortfalls"]
    bad = copy.deepcopy(items)
    bad[0]["base_id"] = "dev"
    with pytest.raises(ValueError, match="source"):
        validate_candidate_pool(bad, active, reserved, {"dev"}, per_cell=2)
    duplicate = copy.deepcopy(items[0])
    duplicate["item_id"] += "-duplicate"
    with pytest.raises(ValueError, match="duplicate probe"):
        validate_candidate_pool([*items, duplicate], active, reserved, {"dev"}, per_cell=2)


def test_multi_source_pool_passes_structural_validation_even_when_quotas_are_short(tmp_path):
    _, messages = synthetic_candidate()
    source_list = [{"base_id": f"synthetic-{i:03d}", "history_tokens": 8000, "messages": messages}
                   for i in range(30)]
    records, _ = build_checkpoints(source_list, tmp_path, **options())
    items = [item for record in records.values() for item in record["items_private"]]
    result = validate_candidate_pool(items, {source["base_id"] for source in source_list},
                                     {f"reserved-{i}" for i in range(300)}, {"dev"}, per_cell=2)
    assert result["distinct_histories"] <= 5 * len(source_list)


def test_no_uniqueness_mode_never_skips_independent_id_files(tmp_path):
    same = tmp_path / "synthetic-ids"
    same.write_text('"synthetic"\n')
    args = SimpleNamespace(per_cell=250, p12_report=None, without_uniqueness=True,
                           sealed_ids=same, reserved_ids=same, dev_ids=same)
    with pytest.raises(ValueError, match="independent identifier"):
        run(args)
