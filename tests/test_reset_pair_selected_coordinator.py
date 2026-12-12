import pytest

from scripts.reset_pair_selected_coordinator import ready, retiring


def test_requires_both_complete_shards_and_report(tmp_path):
    assert not ready(tmp_path)
    for gpu in (0, 1):
        state = tmp_path / f"behavior_worker_gpu{gpu}"
        state.mkdir()
        for name in ("generation_complete.json", "judge_complete.json"):
            (state / name).touch()
    (tmp_path / "behavior_result").mkdir()
    (tmp_path / "behavior_result/RESULT_BEHAVIOR.md").touch()
    assert not ready(tmp_path)
    (tmp_path / "publish_request_behavior_report.json").touch()
    assert ready(tmp_path)


def test_retire_only_own_synthetic_and_refuse_active_formal(tmp_path):
    worker = {"module": "scripts.reset_behavior_queue", "pid": 123}
    load = {"module": "scripts.reset_gpu_bounded_load", "pid": 124}
    other = {"module": "scripts.reset_gpu_bounded_load", "pid": 125}
    entries = [(worker, ["--root", str(tmp_path), "--gpu", "0"]),
               (load, ["--handoff-file", str(tmp_path / "behavior_worker_gpu0/a.handoff")]),
               (other, ["--handoff-file", str(tmp_path / "other/a.handoff")])]
    assert retiring(entries, tmp_path) == ([worker], [load])
    formal = {"module": "scripts.reset_behavior_v4", "pid": 126}
    with pytest.raises(RuntimeError, match="formal work"):
        retiring(entries + [(formal, ["--out", str(tmp_path / "behavior_v4")])], tmp_path)
