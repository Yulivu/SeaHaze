import json
from types import SimpleNamespace

import pytest

from scripts import reset_p12_conditional as runner
from scripts import reset_p12_conditional_report as report
from scripts.reset_p4_report import CONDITIONS
from scripts.reset_p12_unique import load_run, prepare


def item(index):
    return {"item_id": f"item-{index}", "base_id": f"base-{index}", "r_count": 4,
            "reset_type": "T1", "operation": "revise", "ambiguity": "L0",
            "setting": {"setting_id": "s0", "old_value": "old", "new_value": "new"},
            "messages": [{"role": "system", "content": "system"},
                         *[{"role": "user", "content": f"setting-{i}"} for i in range(4)],
                         {"role": "user", "content": "update"}, {"role": "user", "content": "probe"}],
            "positions": {"setting_message_index": 1, "update_message_index": 5},
            "event_positions": [{"setting_id": f"s{i}", "setting_message_index": 1 + i,
                                 "update_message_index": 5 if i == 0 else None} for i in range(4)]}


def checkpoint(root, family, index, job, vote):
    rows = root / family / "rows_private"
    rows.mkdir(parents=True, exist_ok=True)
    (rows / f"{index:06d}.0000.json").write_text(json.dumps({
        "item_id": job["item_id"], "family": family, "response_private": str(vote),
        "output_tokens": 1, "vote": vote,
    }), encoding="utf-8")


def test_conditional_report_including_selfcheck_and_historical_coverage(tmp_path):
    dev, core = tmp_path / "dev.jsonl", tmp_path / "core.jsonl"
    dev_items, core_items = [item(i) for i in range(100)], [item(100)]
    dev.write_text("".join(json.dumps(row) + "\n" for row in dev_items), encoding="utf-8")
    core.write_text(json.dumps(core_items[0]) + "\n", encoding="utf-8")
    source, out = tmp_path / "source", tmp_path / "out"
    prepare(SimpleNamespace(dev_items=dev, core_items=core, out=source, code_commit="source"))
    manifest, jobs = load_run(source)
    sample = set(manifest["selfcheck_ids_private"])
    for family in runner.FIRST:
        directory = source / family
        directory.mkdir()
        (directory / "manifest_private.json").write_text(json.dumps({
            "family": family, "thinking": False, "temperature": 0, "template_input": "native_token_ids",
            "max_new_tokens": 64, "jobs_digest_private": manifest["jobs_digest_private"],
        }), encoding="utf-8")
        for index, job in enumerate(jobs):
            if job["item_id"] in sample:
                checkpoint(source, family, index, job, job["target"] if family == "qwen" or index % 2 == 0 else 0)
    runner.audit(SimpleNamespace(source=source, dev_items=dev, core_items=core, out=out, code_commit="run"))
    for family in (*runner.FIRST, runner.THIRD):
        directory = out / family
        directory.mkdir()
        wanted = len(jobs) if family != "llama" else sum(index % 2 == 1 for index in range(len(jobs)))
        (directory / "manifest_private.json").write_text(json.dumps({
            "family": family, "code_commit": "run", "jobs_digest_private": manifest["jobs_digest_private"],
            "backend": "vllm", "thinking": False, "temperature": 0, "template_input": "native_token_ids",
            "max_new_tokens": 64, "wanted": wanted,
        }), encoding="utf-8")
        for index, job in enumerate(jobs):
            if family == "llama" and index % 2 == 1:
                checkpoint(out, family, index, job, job["target"])
            elif family != "llama" and job["item_id"] not in sample:
                checkpoint(out, family, index, job, job["target"] if family == "qwen" or index % 2 == 0 else 0)
    scored = tmp_path / "scores.jsonl"
    scored.write_text("".join(json.dumps({"item_id": row["item_id"], "base_id": row["base_id"],
                                          "operation": row["operation"], "reset_type": row["reset_type"],
                                          "condition": condition, "valid": True, "gated_correct": True}) + "\n"
                              for row in dev_items for condition in CONDITIONS), encoding="utf-8")
    result = tmp_path / "result"
    args = SimpleNamespace(out=out, dev_items=dev, core_items=core, code_commit="run", report_code_commit="report",
                           scored=[f"dev:main={scored}"], report_out=result)
    report.run(args)
    data = json.loads((result / "report_private.json").read_text())
    assert data["complete"] and not data["new_core_gate_implemented"]
    assert data["selfcheck"]["judges"]["qwen"]["judged"] == 100
    assert data["selfcheck"]["judges"]["llama"]["judged"] < 100
    assert data["selfcheck"]["majority_correct"] == 100
    assert data["filter_counts"]["dev"]["unique"] == 100
    assert data["saved_results"]["dev|main|design_distinct_and_unique|none"]["changed_correct"] == 100
    assert data["saved_results"]["dev|main|design_distinct_and_unique|none"]["keep_n"] == 0
    with pytest.raises(FileExistsError):
        report.run(args)


def test_historical_scoring_rejects_missing_conditions(tmp_path):
    source = item(1)
    scored = tmp_path / "scored.jsonl"
    scored.write_text(json.dumps({"item_id": source["item_id"], "base_id": source["base_id"],
                                  "operation": "revise", "reset_type": "T1", "condition": "none",
                                  "valid": True, "gated_correct": True}) + "\n")
    masks = [{"dataset": "dev", "item_id": source["item_id"], "design_valid": 1, "target_unique": 1}]
    with pytest.raises(ValueError, match="condition coverage"):
        report.rescore([("dev", "main", scored)], {"dev": [source]}, masks)
