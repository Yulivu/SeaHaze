import json

import pytest

from scripts.reset_p7_core_build import file_digest
from scripts.reset_p7_core_finalize import finalize_core, verify_generated
from scripts.reset_p7_generate_updates import generate_checkpoints
from seahaze.reset.design import P7_ALLOWED_OPERATIONS
from tests.test_reset_p7_core_helpers import item
from tests.test_reset_p7_core_updates import candidate
from tests.test_reset_p7_generate_updates import Provider


def test_generated_file_is_reconstructed_and_compared_with_checkpoints(tmp_path):
    items = [candidate()]
    item_path = tmp_path / "candidates.jsonl"
    item_path.write_text("".join(json.dumps(row) + "\n" for row in items))
    update_dir = tmp_path / "update"
    update_dir.mkdir()
    resolved, summary = generate_checkpoints(items, Provider(), update_dir / "updates_private", max_attempts=2,
                                             seed=7, check_gpu=lambda: None)
    output = update_dir / "generated_private.0000.jsonl"
    output.write_text("".join(json.dumps(row) + "\n" for row in resolved))
    manifest = {"items_digest_private": file_digest(item_path), "items": 1, "updates": 1,
                "max_new_tokens": 64, "thinking": False, "temperature": 0, "backend": "vllm", "batch_items": 1}
    (update_dir / "manifest_private.json").write_text(json.dumps(manifest))
    (update_dir / "summary_private.json").write_text(json.dumps({**summary, "output_file": output.name}))
    checked, report, calls = verify_generated(item_path, items, update_dir)
    assert checked == resolved and report == summary and len(calls) == 1
    output.write_text('{}\n')
    with pytest.raises(ValueError, match="checkpoints"):
        verify_generated(item_path, items, update_dir)
    manifest["thinking"] = True
    (update_dir / "manifest_private.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="protocol"):
        verify_generated(item_path, items, update_dir)


def test_quota_gate_and_no_thinking_gate_stop_before_prejudge_output(monkeypatch):
    from scripts import reset_p7_core_finalize as module

    rewrites = []
    monkeypatch.setattr(module, "rewrite_p7_history", lambda row: (rewrites.append(row["item_id"]) or row))
    rows = [item(kind, operation) for kind, operations in P7_ALLOWED_OPERATIONS.items() for operation in operations]
    kwargs = {"dev_ids": {"dev"}, "reserved_ids": {f"reserved-{i}" for i in range(300)},
              "generation_required": True, "per_cell": 1, "seed": 7}
    selected, gate = finalize_core(rows, calls=[{"thinking_disabled": True}], **kwargs)
    assert gate["pass"] and len(selected) == 27 and len(rewrites) == 27
    selected, gate = finalize_core(rows[:-1], calls=[{"thinking_disabled": True}], **kwargs)
    assert selected == [] and not gate["pass"] and gate["precheck_shortfalls"]
    selected, gate = finalize_core(rows, calls=[{"thinking_disabled": False}], **kwargs)
    assert selected == [] and not gate["pass"] and gate["invalid_generation_calls"] == 1
