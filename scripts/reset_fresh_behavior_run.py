#!/usr/bin/env python3
"""Run a fresh none/latest shard using the paired runner and a live memory guard."""

from __future__ import annotations

import os
import sys

from scripts import reset_p11_a_dev
from scripts.reset_fresh_generate_stage import MemoryGuard


def main():
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if gpu not in {"0", "1"} or os.getpid() != os.getpgrp() or os.getpid() != os.getsid(0):
        raise RuntimeError("fresh behavior must run in its own GPU-visible session")
    guard = MemoryGuard(gpu)
    free, total = guard.memory()
    if total <= 0 or free / total < 0.20:
        raise RuntimeError("fresh behavior lacks preload safety margin")
    guard.thread.start()
    try:
        return reset_p11_a_dev.main()
    finally:
        guard.stop.set()


if __name__ == "__main__":
    sys.exit(main())
