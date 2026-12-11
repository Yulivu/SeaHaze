import hashlib
import json

import pytest

from scripts.reset_fresh_generate_stage import prepare
from scripts.reset_fresh_pilot_plan import write_private
from scripts.reset_fresh_replacement_plan import create, replacement_plan
from seahaze.reset.fresh_pilot import plan_pilot


def fixture(tmp_path):
    ids = [f"pippa|{index:06d}" for index in range(100)]
    ids_path = tmp_path / "dev3.jsonl"
    ids_path.write_text("".join(json.dumps(value) + "\n" for value in ids))
    assignments, reserve = plan_pilot(ids, seed="original")
    plan = {"assignments": assignments, "reserve": reserve}
    merged = {"stage": "semantic_merge_only", "entries_private": [
        {"assignment": row, "category": "generation_rejected" if index < 19 else "semantic_pass_only"}
        for index, row in enumerate(assignments)]}
    root = tmp_path / "original"
    root.mkdir()
    write_private(root / "plan_private.json", plan)
    write_private(root / "READY_private.json", {"stage": "fresh_pilot_plan_only",
        "dev3_id_digest_private": hashlib.sha256(ids_path.read_bytes()).hexdigest()})
    merged_path = tmp_path / "merge.json"
    write_private(merged_path, merged)
    return plan, merged, root, merged_path, ids_path


def test_replacement_uses_new_sources_and_seeds_preserving_target_cells(tmp_path):
    plan, merged, root, path, ids = fixture(tmp_path)
    replacement = replacement_plan(plan, merged, seed="new")
    rows = replacement["assignments"]
    assert len(rows) == 19 and len(replacement["reserve"]) == 21
    assert not {row["source_id"] for row in rows} & {row["source_id"] for row in plan["assignments"]}
    assert not {row["event_seed"] for row in rows} & {row["event_seed"] for row in plan["assignments"]}
    assert [(row["pilot_index"], row["reset_type"], row["operation"], row["r_count"]) for row in rows] == [
        (row["pilot_index"], row["reset_type"], row["operation"], row["r_count"]) for row in plan["assignments"][:19]]
    out = tmp_path / "new"
    assert create(plan_dir=root, merge_path=path, out=out, seed="new", code_commit="a" * 40) == {
        "replacement_items": 19, "reserve_sources": 21}
    assert out.stat().st_mode & 0o777 == 0o700
    with pytest.raises(FileExistsError):
        create(plan_dir=root, merge_path=path, out=out, seed="new", code_commit="a" * 40)


def test_altered_merge_cannot_allocate_replacement(tmp_path):
    plan, merged, *_ = fixture(tmp_path)
    merged["entries_private"][0]["assignment"] = {**merged["entries_private"][0]["assignment"], "r_count": 99}
    with pytest.raises(ValueError, match="mismatch"):
        replacement_plan(plan, merged, seed="new")


def test_replacement_plan_is_accepted_by_generation_stage(tmp_path):
    from pathlib import Path

    _, _, root, path, ids = fixture(tmp_path)
    out = tmp_path / "new"
    create(plan_dir=root, merge_path=path, out=out, seed="new", code_commit="a" * 40)
    table = Path(__file__).resolve().parents[1] / "data/reset/phrase_table_draft_v1.json"
    audit = tmp_path / "audit.json"
    write_private(audit, {"passed": True, "issue_count": 0})
    candidates, rejected = prepare(out, ids, table, table, audit)
    assert len(candidates) + len(rejected) == 19
