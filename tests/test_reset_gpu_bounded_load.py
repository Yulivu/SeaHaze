from types import SimpleNamespace

import pytest

from scripts import reset_gpu_bounded_load as load


def test_capacity_requires_headroom_and_no_other_process():
    assert load.safe_capacity(15, 100, 0)
    assert not load.safe_capacity(14, 100, 0)
    assert not load.safe_capacity(80, 100, 1)
    assert not load.safe_capacity(0, 0, 0)
    assert not load.safe_capacity(19, 100, 0, min_free=0.20)
    assert load.capacity_for_mode(20, 100, 1, allow_shared=True, min_free=0.20)
    assert not load.capacity_for_mode(14, 100, 1, allow_shared=True)
    assert not load.capacity_for_mode(90, 100, 1)


def test_until_handoff_has_no_deadline():
    assert load.load_should_continue(None, False, 10**12)
    assert not load.load_should_continue(None, True, 0)
    assert load.load_should_continue(100, False, 99)
    assert not load.load_should_continue(100, False, 100)


def test_gpu_status_detects_other_compute_process(monkeypatch):
    monkeypatch.setattr(load.os, "getpid", lambda: 42)
    monkeypatch.setattr(load.subprocess, "check_output", lambda cmd, text: (
        "0, GPU-test0, 80, 100\n1, GPU-test1, 70, 100\n"
        if "--query-gpu=index,uuid,memory.free,memory.total" in cmd
        else "GPU-test0, 42\nGPU-test0, 43\nGPU-test1, 44\n"))
    assert load.gpu_status(0) == (80, 100, 1)
    assert load.gpu_status(1) == (70, 100, 1)
    with pytest.raises(RuntimeError, match="not found"):
        load.gpu_status(2)


def test_shared_idle_guard_yields_to_other_process(monkeypatch):
    monkeypatch.setattr(load.os, "getpid", lambda: 42)

    class Missing(Exception):
        pass

    class NVML:
        NVMLError_NotFound = Missing
        active = False
        extra = False

        def nvmlInit(self):
            pass

        def nvmlDeviceGetHandleByIndex(self, index):
            return index

        def nvmlDeviceGetComputeRunningProcesses(self, device):
            return [SimpleNamespace(pid=44)] + ([SimpleNamespace(pid=45)] if self.extra else [])

        def nvmlDeviceGetMemoryInfo(self, device):
            return SimpleNamespace(free=70, total=100)

        def nvmlDeviceGetProcessUtilization(self, device, stamp):
            if not self.active:
                raise Missing()
            return [SimpleNamespace(pid=44, smUtil=1)]

    nvml = NVML()
    guard = load.SharedIdleGuard(1, nvml)
    assert guard.safe()
    nvml.active = True
    assert not guard.safe()
    nvml.active = False
    nvml.extra = True
    assert not guard.safe()


def test_shared_compute_guard_checks_memory_and_fails_closed():
    class NVML:
        free = 15
        fail = False

        def nvmlInit(self):
            pass

        def nvmlDeviceGetHandleByIndex(self, index):
            return index

        def nvmlDeviceGetMemoryInfo(self, device):
            if self.fail:
                raise RuntimeError("NVML unavailable")
            return SimpleNamespace(free=self.free, total=100)

    nvml = NVML()
    guard = load.SharedComputeGuard(1, nvml)
    assert guard.safe()
    nvml.free = 14
    assert not guard.safe()
    nvml.free = 50
    nvml.fail = True
    guard.thread.start()
    assert guard.stopped.wait(1)
    guard.done.set()
    guard.thread.join()
