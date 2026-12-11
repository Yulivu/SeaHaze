import json

import pytest

from scripts.reset_p7_checks_report import read_judge
from seahaze.reset.core_p7_checks import JUDGE_PROMPT_FORMAT


def test_judge_report_rechecks_model_protocol_and_complete_rows(tmp_path):
    jobs = [{"item_id": "event-0"}]
    expected = ["private-test-identity"]
    manifest = {"family": "qwen", "model_revision": "Qwen-test", "input_digests_private": expected,
                "judge_prompt_format": JUDGE_PROMPT_FORMAT,
                "events": 1, "thinking": False, "temperature": 0, "max_new_tokens": 1,
                "backend": "vllm", "batch_items": 1}
    summary = {"stage": "p7_judge", "family": "qwen", "events": 1, "complete": True}
    (tmp_path / "manifest_private.json").write_text(json.dumps(manifest))
    (tmp_path / "summary_private.json").write_text(json.dumps(summary))
    directory = tmp_path / "rows_private"
    directory.mkdir()
    (directory / "000000.0000.json").write_text(json.dumps({"item_id": "event-0", "score": 0.4}))
    assert len(read_judge(tmp_path, "qwen", jobs, expected)) == 1
    with pytest.raises(ValueError, match="protocol"):
        read_judge(tmp_path, "gemma", jobs, expected)
    manifest["thinking"] = True
    (tmp_path / "manifest_private.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="protocol"):
        read_judge(tmp_path, "qwen", jobs, expected)
    manifest["thinking"] = False
    manifest.pop("judge_prompt_format")
    (tmp_path / "manifest_private.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="protocol"):
        read_judge(tmp_path, "qwen", jobs, expected)
