from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.reset_gpu_followup_load import wait_and_run


@pytest.mark.parametrize("gpu", ["0", "1"])
def test_fills_only_after_real_task_finishes(tmp_path, gpu):
    states = iter([True, True, False])
    calls, sleeps = [], []
    def fake_run(command, check):
        calls.append(command)
        return SimpleNamespace(returncode=0)
    status = wait_and_run(pid=12, script=Path("worker.py"), load_script=Path("load.py"), out=tmp_path, gpu=gpu,
                          alive=lambda pid, script: next(states), sleep=lambda sec: sleeps.append(sec), run=fake_run)
    assert status == "load_handoff" and len(sleeps) == 2 and len(calls) == 1
    assert calls[0][calls[0].index("--physical-gpu") + 1] == gpu
    assert "--allow-shared-compute" in calls[0] and str(tmp_path / "handoff") in calls[0]


def test_real_task_handoff_prevents_new_synthetic_load(tmp_path):
    (tmp_path / "handoff").touch()
    status = wait_and_run(pid=12, script=Path("worker.py"), load_script=Path("load.py"), out=tmp_path, gpu="0",
                          alive=lambda pid, script: True,
                          run=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError()))
    assert status == "handoff_before_load"
