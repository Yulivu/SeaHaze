#!/usr/bin/env python3
"""Supplement 31 Section 3 addendum: OURS versus none on development set one."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s20_common as s20
from scripts import s20_lookback_run as old
from scripts import s22_f_run as f
from scripts import s26_auto38 as auto
from scripts import (
    s29_local_runs,
    s29_methods,
    s30_final,
    s31_final,
    s31_version,
)


def _save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S31 dev1 addendum requires CUDA_VISIBLE_DEVICES=1")
    items, _heads = old._load_items(args)
    detections = s29_local_runs._load_detections(
        args.detections, args.auto_spans
    )
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    try:
        for index, item in enumerate(items, start=1):
            entries = detections.get(item["item_id"], [])
            base = s30_final._prepared(tokenizer, item)
            base_cache = s29_methods._build_normal_prefix_cache(
                model, base["prefix_ids"]
            )
            try:
                for condition in ("none", "OURS-auto"):
                    path = rows_dir / f"{index - 1:03d}_{auto._safe(condition)}.json"
                    if path.exists():
                        continue
                    if condition == "none" or not entries:
                        ids, reply = s30_final._run_link(
                            model, tokenizer, base, base_cache, eos, None, []
                        )
                        row = s30_final._row(item, condition, ids, reply)
                        if condition != "none":
                            row = s30_final._fallback(
                                json.loads(
                                    (
                                        rows_dir
                                        / f"{index - 1:03d}_{auto._safe('none')}.json"
                                    ).read_text(encoding="utf-8")
                                ),
                                condition,
                            )
                    else:
                        rules = auto._rules(base, entries)
                        ratios, _g = s31_final._ratio_plan(
                            str(freeze["ours"]),
                            rules,
                            entries,
                            float(freeze["s_hi"]),
                        )
                        links = s31_version.substitution_links(rules, ratios)
                        ids, reply = s31_version.generate_with_version(
                            model,
                            tokenizer,
                            base_cache,
                            base,
                            links,
                            g=int(freeze.get("g", 1)),
                            max_new=auto.MAX_NEW,
                            eos=eos,
                        )
                        row = s30_final._row(item, condition, ids, reply)
                    _save(path, row)
            finally:
                del base_cache, base
            if index % 25 == 0 or index == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "S31_dev1",
                            "completed_items": index,
                            "total_items": len(items),
                        }
                    ),
                    flush=True,
                )
        rows = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(rows_dir.glob("*.json"))
        ]
        report = {
            "phase": "S31_dev1_ours",
            "rows": len(rows),
            "none": s29_local_runs._summary(rows, items, "none"),
            "ours": s29_local_runs._summary(rows, items, "OURS-auto"),
            "ours_setting": freeze["ours"],
            "ours_g": int(freeze.get("g", 1)),
            "metadata": {
                "code_commit": s20.code_commit(),
                "elapsed_seconds": time.monotonic() - started,
                "structure": structure,
                "processes": 1,
            },
        }
        _save(args.out / "s31_dev1_metrics.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return 0
    finally:
        s31_final.s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--auto-spans", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
