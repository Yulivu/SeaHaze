#!/usr/bin/env python3
"""Run a time-bounded synthetic GPU load, stopping for shared use or low memory."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--physical-gpu", type=int, required=True, choices=(0, 1))
    parser.add_argument("--seconds", type=int, default=600, choices=range(1, 601))
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu):
        raise RuntimeError("GPU visibility mismatch")
    if not safe_capacity(*gpu_status(args.physical_gpu), min_free=0.20):
        raise RuntimeError("GPU capacity or sharing gate failed")
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA device unavailable")
    with torch.inference_mode():
        a = torch.randn((8192, 8192), device="cuda", dtype=torch.float16)
        b = torch.randn_like(a)
        result = torch.empty_like(a)
        torch.cuda.synchronize()
        if not safe_capacity(*gpu_status(args.physical_gpu)):
            raise RuntimeError("GPU capacity or sharing gate failed")
        deadline = time.monotonic() + args.seconds
        blocks = 0
        while time.monotonic() < deadline:
            for _ in range(1024):
                torch.mm(a, b, out=result)
            torch.cuda.synchronize()
            blocks += 1
            if not safe_capacity(*gpu_status(args.physical_gpu)):
                print(json.dumps({"blocks": blocks, "stopped_for_capacity_or_sharing": 1}), flush=True)
                return 1
        print(json.dumps({"blocks": blocks, "bounded_run_complete": 1}), flush=True)
        del result
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
