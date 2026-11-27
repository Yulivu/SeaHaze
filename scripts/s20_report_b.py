#!/usr/bin/env python3
"""Rebuild Supplement 20 Part B metrics from frozen private outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s20_common as s20
from scripts import s20_run as run


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generation-commit", required=True)
    parser.add_argument("--report-code-commit", required=True)
    args = parser.parse_args()

    questions = s16._ordered_questions(args.questions)
    natural = s20.read_jsonl(args.natural_raw)
    hard = s20.read_jsonl(args.detect_dir / "hard_negatives_private.jsonl")
    items = s20.build_ab_items(questions, natural, hard)
    raw = s20.read_jsonl(args.out / "s20_b_private_raw.jsonl")
    quality = s20.read_jsonl(args.out / "s20_b_quality_private.jsonl")
    enriched = {
        row["item_id"]: row["detections_private"]
        for row in s20.read_jsonl(args.out / "s20_b_detection_spans_private.jsonl")
    }
    if len(raw) != 1846:
        raise ValueError(f"expected 1846 B rows, found {len(raw)}")
    if len({(row["item_id"], row["condition"]) for row in raw}) != len(raw):
        raise ValueError("B raw rows are not unique")
    if len(quality) != 312:
        raise ValueError(f"expected 312 quality rows, found {len(quality)}")
    if len(enriched) != 294:
        raise ValueError(f"expected 294 enriched items, found {len(enriched)}")
    report = run._report_b(items, raw, enriched, quality)
    detection_metadata = json.loads(
        (args.detect_dir / "s20_detection_metrics.json").read_text(encoding="utf-8")
    )["metadata"]
    report["metadata"] = {
        "code_commit": args.generation_commit,
        "report_code_commit": args.report_code_commit,
        "model": "/data/yuli/models/qwen3.5-27b/81a287ca484a5e71148f5beb7f367bb5286d70f9",
        "gpu_name": "NVIDIA B300 SXM6 AC",
        "cuda_visible_devices": "GPU-95f7bed8-be93-501d-b266-59504ed186d8",
        "dtype": "bfloat16",
        "attention_implementation": "sdpa_bias_capture",
        "batch_size": 1,
        "active_rows": len(raw),
        "conditions_all_groups": list(run.BASE_CONDITIONS),
        "conditions_natural_only": list(run.NATURAL_CONDITIONS),
        "structure": detection_metadata.get("structure"),
        "report_rebuilt_offline_after_rate_key_fix": True,
        "deviations": [
            "B generation reached all 1846 rows; metrics were rebuilt offline from immutable raw/spans/quality "
            "after a report-only rate-key error.",
            "PASTA is +log(16) on the annotated update span.",
            "CAD uses dual 20K caches, alpha=1, and removes U plus its assistant acknowledgement.",
        ],
    }
    s20.write_private_json(args.out / "s20_b_metrics.json", report)
    print(
        json.dumps(
            {
                "AU3": report["AU3"],
                "AU4": report["AU4"],
                "AU5": report["AU5"],
                "BL": report["BL"],
                "overlap": report["automatic_span_overlap"],
                "quality": report["quality"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
