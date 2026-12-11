import hashlib
import json
from types import SimpleNamespace

import pytest

from scripts import reset_t3_replacement_report as report


def make_judge(path, family, jobs, scores):
    path.mkdir()
    (path / "rows_private").mkdir()
    payload = json.dumps(jobs, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    manifest = {"stage": "t3_replacement_judge", "family": family, "model_revision": "snapshot",
                "jobs": len(jobs), "jobs_digest_private": hashlib.sha256(payload).hexdigest(),
                "template_input": "native_token_ids", "thinking": False, "temperature": 0,
                "max_new_tokens": 1, "threshold": -2.0}
    summary = {"stage": "t3_judge_complete", "family": family, "items": len(jobs),
               "yes": sum(score > -2 for score in scores)}
    (path / "manifest_private.json").write_text(json.dumps(manifest))
    (path / "summary_private.json").write_text(json.dumps(summary))
    for i, (job, score) in enumerate(zip(jobs, scores, strict=True)):
        (path / "rows_private" / f"{i:06d}.0000.json").write_text(json.dumps({"item_id": job["item_id"],
                                                                              "score": score}))


def test_disagreement_retained_without_merging(tmp_path, monkeypatch):
    items = [{"item_id": "a", "replacement_external_twin": False},
             {"item_id": "b", "replacement_external_twin": True}]
    jobs = [{"item_id": item["item_id"], "messages": []} for item in items]
    qwen, gemma = tmp_path / "qwen", tmp_path / "gemma"
    make_judge(qwen, "qwen", jobs, [0.0, 0.0])
    make_judge(gemma, "gemma", jobs, [0.0, -3.0])
    monkeypatch.setattr(report, "judge_jobs", lambda *args: (items, jobs))
    args = SimpleNamespace(prepared=None, generation=None, v1=None, v2=None, phrase_table=None,
                           qwen=qwen, gemma=gemma, out=tmp_path / "out", code_commit="test")
    report.run(args)
    summary = json.loads((args.out / "summary_private.json").read_text())
    assert summary["both_yes"] == 1 and summary["disagreements"] == 1
    assert summary["all_two_judge_pass"] is False and summary["merged"] is False
    (gemma / "rows_private" / "000001.0000.json").write_text(json.dumps({"item_id": "b", "score": 0}))
    with pytest.raises(ValueError, match="coverage mismatch"):
        report.audited_judgments(gemma, "gemma", jobs)
