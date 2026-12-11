#!/usr/bin/env python3
"""Run the existing dual-judge relevance pipeline for the dev3 eight conditions."""

from __future__ import annotations

import os
import sys

from scripts import reset_dev3_given_backend as given
from scripts import reset_p13_changed_main as changed
from scripts import reset_p13_relevance_run as relevance
from scripts.reset_fresh_generate_stage import MemoryGuard


def main():
    changed.CONDITIONS = given.CONDITIONS
    relevance.CONDITIONS = given.CONDITIONS
    if len(sys.argv) > 1 and sys.argv[1] == "judge":
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
        if gpu not in {"0", "1"} or os.getpid() != os.getpgrp() or os.getpid() != os.getsid(0):
            raise RuntimeError("relevance judge needs its own GPU session")
        guard = MemoryGuard(gpu)
        guard.thread.start()
        try:
            return relevance.main()
        finally:
            guard.stop.set()
    return relevance.main()


if __name__ == "__main__":
    main()
