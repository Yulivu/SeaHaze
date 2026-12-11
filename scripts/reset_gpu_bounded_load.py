#!/usr/bin/env python3
"""Run synthetic GPU load until its time limit or explicit handoff."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time


def gpu_status(index):
    gpu_lines = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free,memory.total",
         "--format=csv,noheader,nounits"], text=True).splitlines()
    devices = {}
    for line in gpu_lines:
        i, uuid, free, total = (part.strip() for part in line.split(","))
        devices[int(i)] = (uuid, int(free), int(total))
    if index not in devices:
        raise RuntimeError("GPU not found")
    uuid, free, total = devices[index]
    lines = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True).splitlines()
    other = 0
    for line in lines:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 2:
            raise RuntimeError("unexpected GPU process response")
        if parts[0] == uuid and int(parts[1]) != os.getpid():
            other += 1
    return free, total, other


def safe_capacity(free, total, other, min_free=0.15):
    return total > 0 and free / total >= min_free and other == 0


def capacity_for_mode(free, total, other, *, allow_shared=False, min_free=0.15):
    return safe_capacity(free, total, 0 if allow_shared else other, min_free=min_free)


def load_should_continue(deadline, handoff_requested, now):
    return not handoff_requested and (deadline is None or now < deadline)


class SharedIdleGuard:
    """Best-effort yield when an existing GPU process starts using compute."""

    def __init__(self, index, nvml):
        self.nvml = nvml
        nvml.nvmlInit()
        self.device = nvml.nvmlDeviceGetHandleByIndex(index)
        self.existing = self.processes() - {os.getpid()}
        self.stopped = threading.Event()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def processes(self):
        return {row.pid for row in self.nvml.nvmlDeviceGetComputeRunningProcesses(self.device)}

    def safe(self):
        memory = self.nvml.nvmlDeviceGetMemoryInfo(self.device)
        if memory.total <= 0 or memory.free / memory.total < 0.15:
            return False
        if self.processes() - self.existing - {os.getpid()}:
            return False
        try:
            samples = self.nvml.nvmlDeviceGetProcessUtilization(self.device, 0)
        except self.nvml.NVMLError_NotFound:
            samples = []
        return not any(row.pid != os.getpid() and row.smUtil > 0 for row in samples)

    def watch(self):
        while not self.done.wait(0.25):
            try:
                if not self.safe():
                    self.stopped.set()
                    return
            except Exception:
                self.stopped.set()
                return


class SharedComputeGuard:
    """Monitor free memory without synchronously spawning nvidia-smi per block."""

    def __init__(self, index, nvml):
        self.nvml = nvml
        nvml.nvmlInit()
        self.device = nvml.nvmlDeviceGetHandleByIndex(index)
        self.stopped = threading.Event()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def safe(self):
        memory = self.nvml.nvmlDeviceGetMemoryInfo(self.device)
        return memory.total > 0 and memory.free / memory.total >= 0.15

    def watch(self):
        while not self.done.wait(0.25):
            try:
                if not self.safe():
                    self.stopped.set()
                    return
            except Exception:
                self.stopped.set()
                return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--physical-gpu", type=int, required=True, choices=(0, 1))
    parser.add_argument("--seconds", type=int, default=600, choices=range(1, 601))
    parser.add_argument("--allow-shared-idle", action="store_true")
    parser.add_argument("--allow-shared-compute", action="store_true")
    parser.add_argument("--until-handoff", action="store_true")
    parser.add_argument("--handoff-file")
    args = parser.parse_args()
    if args.until_handoff != bool(args.handoff_file):
        raise RuntimeError("until-handoff requires exactly one handoff file")
    if args.allow_shared_idle and args.allow_shared_compute:
        raise RuntimeError("shared modes are mutually exclusive")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu):
        raise RuntimeError("GPU visibility mismatch")
    if args.allow_shared_idle and args.physical_gpu != 1:
        raise RuntimeError("shared idle mode is only authorized for GPU1")
    if args.allow_shared_compute and args.physical_gpu != 1:
        raise RuntimeError("shared compute mode is only authorized for GPU1")
    free, total, other = gpu_status(args.physical_gpu)
    if not capacity_for_mode(free, total, other, allow_shared=args.allow_shared_idle or args.allow_shared_compute,
                             min_free=0.20):
        raise RuntimeError("GPU capacity or sharing gate failed")
    guard = None
    if args.allow_shared_idle or args.allow_shared_compute:
        import pynvml

        guard_type = SharedIdleGuard if args.allow_shared_idle else SharedComputeGuard
        guard = guard_type(args.physical_gpu, pynvml)
        if not guard.safe():
            raise RuntimeError("GPU sharing or memory gate failed")
        guard.thread.start()
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA device unavailable")
    with torch.inference_mode():
        a = torch.randn((8192, 8192), device="cuda", dtype=torch.float16)
        b = torch.randn_like(a)
        result = torch.empty_like(a)
        torch.cuda.synchronize()
        if guard is not None and (guard.stopped.is_set() or not guard.safe()):
            raise RuntimeError("GPU shared service not idle")
        if guard is None:
            free, total, other = gpu_status(args.physical_gpu)
            if not capacity_for_mode(free, total, other, allow_shared=args.allow_shared_compute):
                raise RuntimeError("GPU capacity or sharing gate failed")
        deadline = None if args.until_handoff else time.monotonic() + args.seconds
        blocks = 0
        while load_should_continue(deadline, bool(args.handoff_file and os.path.exists(args.handoff_file)),
                                   time.monotonic()):
            for _ in range(64 if args.allow_shared_compute else 1024):
                torch.mm(a, b, out=result)
            torch.cuda.synchronize()
            blocks += 1
            free, total, other = gpu_status(args.physical_gpu) if guard is None else (0, 0, 0)
            if ((guard is not None and guard.stopped.is_set()) or
                    (guard is None and not capacity_for_mode(
                        free, total, other, allow_shared=args.allow_shared_compute))):
                print(json.dumps({"blocks": blocks, "stopped_for_capacity_or_sharing": 1}), flush=True)
                return 1
        print(json.dumps({"blocks": blocks, "handoff_complete" if args.until_handoff
                          else "bounded_run_complete": 1}), flush=True)
        del result
    if guard is not None:
        guard.done.set()
        guard.thread.join()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
