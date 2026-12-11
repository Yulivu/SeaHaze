import json
from pathlib import Path
from types import SimpleNamespace

from scripts.reset_p4_report import CONDITIONS
from scripts.reset_p12_report import run as report
from scripts.reset_p12_unique import load_run, prepare, selfcheck


def synthetic_item(index):
    positions = [{"setting_id": f"s{i}", "setting_message_index": 1 + i,
                  "update_message_index": 5 if i == 0 else None} for i in range(4)]
    return {"item_id": f"item-{index}", "base_id": f"base-{index}", "r_count": 4,
            "reset_type": "T1", "operation": "revise", "ambiguity": "L0",
            "setting": {"setting_id": "s0"},
            "messages": [{"role": "system", "content": "role"},
                         *[{"role": "user", "content": f"setting-{i}"} for i in range(4)],
                         {"role": "user", "content": "update"}, {"role": "user", "content": "probe"}],
            "positions": {"setting_message_index": 1, "update_message_index": 5}, "event_positions": positions}


def test_existing_item_pipeline_requires_all_three_complete_judges(tmp_path):
    dev, core = tmp_path / "dev.jsonl", tmp_path / "core.jsonl"
    dev.write_text("".join(json.dumps(synthetic_item(i)) + "\n" for i in range(100)))
    core.write_text(json.dumps(synthetic_item(100)) + "\n")
    run = tmp_path / "run"
    prepare(SimpleNamespace(dev_items=dev, core_items=core, out=run, code_commit="test"))
    manifest, jobs = load_run(run)
    for family in ("qwen", "gemma", "mistral"):
        rows = run / family / "rows_private"
        rows.mkdir(parents=True)
        (rows.parent / "manifest_private.json").write_text(json.dumps({
            "family": family, "backend": "vllm", "thinking": False, "temperature": 0,
            "max_new_tokens": 64, "template_input": "native_token_ids",
            "jobs_digest_private": manifest["jobs_digest_private"],
        }))
        for index, job in enumerate(jobs):
            (rows / f"{index:06}.0000.json").write_text(json.dumps({
                "item_id": job["item_id"], "family": family, "response_private": str(job["target"]),
                "output_tokens": 1, "vote": job["target"],
            }))
    selfcheck(SimpleNamespace(out=run, reviewed=True))
    scored = tmp_path / "dev-scored.jsonl"
    scored.write_text("".join(json.dumps({"item_id": f"item-{i}", "condition": condition,
                                          "operation": "revise", "valid": True, "gated_correct": True}) + "\n"
                              for i in range(100) for condition in CONDITIONS))
    result = tmp_path / "report"
    report(SimpleNamespace(run_dir=run, dev_items=dev, core_items=core, out=result, code_commit="test",
                           scored=[f"dev:main={scored}"]))
    data = json.loads((result / "report_private.json").read_text())
    assert data["complete"] and data["events"] == 101
    assert data["filter_counts"]["dev"]["design_and_unique"] == 100
    assert data["filter_counts"]["core"]["design_and_unique"] == 1
    assert Path(result / "masks_private.json").is_file()
