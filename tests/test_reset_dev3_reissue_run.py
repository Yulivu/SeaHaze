import json
import subprocess
import sys

import pytest

from scripts.reset_dev3_reissue_run import check_templates


def test_reissue_plan_reports_missing_inputs_without_loading_model(tmp_path):
    command = [sys.executable, "-m", "scripts.reset_dev3_reissue_run"]
    for name in ("original", "manifest", "events", "qwen-model", "gemma-model", "qwen-selfcheck",
                 "gemma-selfcheck", "thresholds", "run"):
        command += [f"--{name}", str(tmp_path / name)]
    command += ["--family", "qwen", "--qwen-revision", "0" * 40,
                "--gemma-revision", "1" * 40, "--gpu", "0"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    assert report["loads_model"] is False
    assert set(report["missing"]) == {"original", "manifest", "events", "thresholds"}
    assert not (tmp_path / "run").exists()


def test_release_template_check_uses_full_behavior_decode_budget():
    items = [{"messages": [{"role": "user", "content": "question"}]}]
    calls = []

    def prepare(tokenizer, messages, *, target_index, preserve_thinking):
        calls.append(tokenizer)
        return {"full_ids": [1] * tokenizer}

    check_templates(items, [100, 144], [prepare, prepare], max_model_len=400, max_new_tokens=256)
    assert calls == [100, 144]
    with pytest.raises(ValueError, match="generation context"):
        check_templates(items, [145], [prepare], max_model_len=400, max_new_tokens=256)
