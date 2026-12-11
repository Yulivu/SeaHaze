import json
from types import SimpleNamespace

import pytest

from scripts.reset_p7_base_rate_run import base_rate_checkpoints, completed_base_rates


class Provider:
    def __init__(self, fail_on=None):
        self.calls = 0
        self.fail_on = fail_on

    def generate(self, jobs, *, max_new_tokens, seed):
        self.calls += 1
        if self.calls == self.fail_on:
            raise RuntimeError("synthetic interruption")
        assert len(jobs) == 1 and max_new_tokens == 64
        return [SimpleNamespace(text="synthetic response", input_tokens=20, output_tokens=2)]


def test_base_rate_resumes_without_repeating_or_overwriting(tmp_path):
    jobs = [{"item_id": f"base-{i}"} for i in range(3)]
    partial = tmp_path / "000000.0000.json"
    partial.write_text("{")
    with pytest.raises(RuntimeError, match="interruption"):
        base_rate_checkpoints(jobs, Provider(fail_on=2), tmp_path, seed=9, check_gpu=lambda: None)
    assert partial.read_text() == "{" and len(completed_base_rates(tmp_path, jobs)) == 1
    provider = Provider()
    rows = base_rate_checkpoints(jobs, provider, tmp_path, seed=9, check_gpu=lambda: None)
    assert len(rows) == 3 and provider.calls == 2 and partial.read_text() == "{"
    (tmp_path / "000000.0002.json").write_text(json.dumps({"item_id": "wrong"}))
    with pytest.raises(ValueError, match="identity"):
        completed_base_rates(tmp_path, jobs)
