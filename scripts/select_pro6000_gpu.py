#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from seahaze.gpu_scheduler import query_gpus, select_allowed_gpu


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shell", action="store_true")
    parser.add_argument("--exclusive", action="store_true")
    parser.add_argument("--min-free-mib", type=int, default=24_000)
    args = parser.parse_args()
    statuses = query_gpus()
    try:
        selected = select_allowed_gpu(
            statuses,
            min_free_mib=args.min_free_mib,
            allow_shared=not args.exclusive,
        )
    except RuntimeError as exc:
        print(str(exc))
        return 3
    payload = {
        "index": selected.index,
        "uuid": selected.uuid,
        "memory_used_mib": selected.memory_used_mib,
        "memory_total_mib": selected.memory_total_mib,
        "utilization_percent": selected.utilization_percent,
    }
    if args.shell:
        print(f"export CUDA_VISIBLE_DEVICES={selected.uuid}")
        print(f"export PRO6000_GPU_INDEX={selected.index}")
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
