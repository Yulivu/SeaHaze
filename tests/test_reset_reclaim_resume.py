import json

import pytest

from scripts.reset_reclaim_resume import pending_requests, request_paths


def test_pending_requests_ignore_completed_and_result_files(tmp_path):
    for name in ("publish_request_a.json", "publish_request_a.result.json", "publish_request_b.json"):
        (tmp_path / name).write_text("{}")
    assert [p.name for p in pending_requests(tmp_path)] == ["publish_request_b.json"]


def test_requests_cannot_escape_run_root(tmp_path):
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"paths": [str(tmp_path / "output")]}))
    assert request_paths(tmp_path, request) == [(tmp_path / "output").resolve()]
    request.write_text(json.dumps({"paths": [str(tmp_path.parent)]}))
    with pytest.raises(ValueError):
        request_paths(tmp_path, request)
