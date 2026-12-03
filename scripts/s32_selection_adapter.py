#!/usr/bin/env python3
"""Shape the Supplement 32 g-push metrics for the Supplement 31 report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def run(args) -> int:
    g = json.loads(args.g_metrics.read_text(encoding="utf-8"))
    settings = {
        name: counts
        for name, counts in g["settings"].items()
        if name.startswith("VS-")
    }
    payload = {
        "phase": "S32_selection_v3",
        "none": g["none"],
        "detection": {
            "method": "D-1",
            "threshold": -2.0,
            "detections": None,
        },
        "round1": {"settings": settings},
        "round2_r_star": None,
        "round2": {},
        "selection": {"selected": g["selected"]},
        "attention": g.get("attention", {}),
    }
    args.out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"selected": g["selected"], "settings": list(settings)}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--g-metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
