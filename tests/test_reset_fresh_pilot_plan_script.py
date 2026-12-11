import hashlib
import json

import pytest

from scripts.reset_fresh_pilot_plan import create_plan


def fixture(tmp_path):
    source = tmp_path / "pippa_deduped.jsonl"
    rows = [{"bot_name": "Persona", "conversation": (
        [{"is_human": True, "message": f"User {i}"}, {"is_human": False, "message": f"Assistant {i}"}]
        if i % 2 == 0 else
        [{"is_human": False, "message": f"Assistant {i}"}, {"is_human": True, "message": f"User {i}"}])}
        for i in range(70)]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    ids = tmp_path / "dev3.jsonl"
    ids.write_text("".join(json.dumps(f"pippa|{i:06d}") + "\n" for i in range(70)), encoding="utf-8")
    manifest = {"provenance": {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                               "source_rows": len(rows)},
                "split_digests": {"dev3": hashlib.sha256(ids.read_bytes()).hexdigest()},
                "counts": {"dev3": 70}}
    (tmp_path / "READY.json").write_text(json.dumps(manifest), encoding="utf-8")
    return source, ids


def test_plan_is_private_and_does_not_create_histories(tmp_path):
    source, ids = fixture(tmp_path)
    out = tmp_path / "new-plan"
    summary = create_plan(source_path=source, id_path=ids, out=out, seed="pilot-test", code_commit="a" * 40)
    assert summary == {"dev3_ids": 70, "source_rejected": 0, "source_usable": 70,
                       "alternating_both_roles": 70, "primary_items": 60, "reserve_sources": 10}
    assert out.stat().st_mode & 0o777 == 0o700
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in out.iterdir())
    plan = json.loads((out / "plan_private.json").read_text())
    assert len(plan["assignments"]) == 60 and len(plan["reserve"]) == 10
    assert "messages" not in str(plan) and "Assistant" not in str(plan)
    assert "pippa|" not in str(summary)
    with pytest.raises(FileExistsError):
        create_plan(source_path=source, id_path=ids, out=out, seed="pilot-test", code_commit="a" * 40)


def test_invalid_commit_does_not_create_output(tmp_path):
    source, ids = fixture(tmp_path)
    out = tmp_path / "new-plan"
    with pytest.raises(ValueError, match="commit"):
        create_plan(source_path=source, id_path=ids, out=out, seed="pilot-test", code_commit="bad")
    assert not out.exists()
