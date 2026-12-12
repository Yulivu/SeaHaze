from scripts.reset_core3_pilot_finish_queue import ready


def test_finish_queue_requires_both_valid_completion_markers(tmp_path):
    assert not ready(tmp_path)
    (tmp_path / "qwen_complete.json").write_text('{"complete":true}')
    assert not ready(tmp_path)
    (tmp_path / "gemma_complete.json").write_text('{"complete":false}')
    assert not ready(tmp_path)
    (tmp_path / "gemma_complete.json").write_text('{"complete":true}')
    assert ready(tmp_path)
