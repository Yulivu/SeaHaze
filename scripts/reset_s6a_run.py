#!/usr/bin/env python3
"""Run S6a none, v4-auto, and v4-given in one frozen-method process."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s22_f_run, s26_auto38, s31_version
from seahaze.reset.conditions import given_positions


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _span(prepared, index):
    start, end = prepared["message_token_spans"][int(index)]
    if end <= start:
        raise ValueError("empty setting/update span")
    return list(range(int(start), int(end)))


def _run_link(model, tokenizer, prepared, cache, eos, max_new):
    ids, _first, _record = s22_f_run.link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        max_new,
        eos,
        bias=None,
        pairs=[],
        links=[],
        hist=None,
    )
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def _row(item, condition, ids, reply, *, detected=False, detection_count=0, copied_from=None):
    return {
        "item_id": item["item_id"],
        "base_id": item.get("base_id"),
        "condition": condition,
        "output_token_ids_private": ids,
        "reply_private": reply,
        "detected": bool(detected),
        "detection_count": int(detection_count),
        "copied_from": copied_from,
    }


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S6a requires CUDA_VISIBLE_DEVICES=1")
    items = _read_jsonl(args.items)
    detections = {
        row["item_id"]: row.get("detections_private", [])
        for row in _read_jsonl(args.detections)
    }
    model, tokenizer, structure = s22_f_run._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    try:
        for item_index, item in enumerate(items):
            base = s17._prepare_messages(
                tokenizer,
                item["messages"],
                target_index=None,
                preserve_thinking=False,
            )
            cache = s22_f_run.s21_core.read_prefix(model, base["prefix_ids"])
            try:
                none_path = rows_dir / f"{item_index:03d}_none.json"
                if none_path.exists():
                    none_row = json.loads(none_path.read_text(encoding="utf-8"))
                else:
                    ids, reply = _run_link(model, tokenizer, base, cache, eos, args.max_new_tokens)
                    none_row = _row(item, "none", ids, reply)
                    _write_row(none_path, none_row)

                entries = detections.get(item["item_id"], [])
                v4_path = rows_dir / f"{item_index:03d}_v4-auto.json"
                if v4_path.exists():
                    v4_row = json.loads(v4_path.read_text(encoding="utf-8"))
                elif entries:
                    rules = s26_auto38._rules(base, entries)
                    links = [
                        s31_version.make_link(rule, math.exp(4))
                        for rule in rules
                    ]
                    user_mask = s31_version.user_mask_for_prepared(base, device="cuda:0")
                    ids, reply = s31_version.generate_with_version(
                        model,
                        tokenizer,
                        cache,
                        base,
                        links,
                        g=16,
                        max_new=args.max_new_tokens,
                        eos=eos,
                        user_mask=user_mask,
                        record_user_mask=user_mask,
                    )
                    v4_row = _row(
                        item,
                        "v4-auto",
                        ids,
                        reply,
                        detected=True,
                        detection_count=len(entries),
                    )
                    _write_row(v4_path, v4_row)
                else:
                    v4_row = {**none_row, "condition": "v4-auto", "copied_from": "none"}
                    _write_row(v4_path, v4_row)

                given_path = rows_dir / f"{item_index:03d}_v4-given.json"
                if given_path.exists():
                    given_row = json.loads(given_path.read_text(encoding="utf-8"))
                elif item["operation"] not in {"revoke", "revise"}:
                    given_row = {
                        **none_row,
                        "condition": "v4-given",
                        "copied_from": "none_not_applicable",
                    }
                    _write_row(given_path, given_row)
                else:
                    positions = given_positions(item)
                    setting_index = positions["setting_message_index"]
                    update_index = positions["update_message_index"]
                    if setting_index is None or update_index is None:
                        raise ValueError(f"{item['item_id']} lacks given positions")
                    links = [
                        {
                            "old": s31_version._indices(_span(base, setting_index)),
                            "new": s31_version._indices(_span(base, update_index)),
                            "r": math.exp(4),
                        }
                    ]
                    user_mask = s31_version.user_mask_for_prepared(base, device="cuda:0")
                    ids, reply = s31_version.generate_with_version(
                        model,
                        tokenizer,
                        cache,
                        base,
                        links,
                        g=16,
                        max_new=args.max_new_tokens,
                        eos=eos,
                        user_mask=user_mask,
                        record_user_mask=user_mask,
                    )
                    given_row = _row(item, "v4-given", ids, reply, detected=True, detection_count=1)
                    _write_row(given_path, given_row)
            finally:
                del cache, base
            if (item_index + 1) % 5 == 0 or item_index + 1 == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "reset_s6a",
                            "done": item_index + 1,
                            "total": len(items),
                            "elapsed_seconds": time.monotonic() - started,
                        }
                    ),
                    flush=True,
                )
    finally:
        del model
        torch.cuda.empty_cache()
    rows = []
    for path in sorted(rows_dir.glob("*.json")):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    with (args.out / "s6a_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "items": len(items),
        "rows": len(rows),
        "conditions": ["none", "v4-auto", "v4-given"],
        "v4_detected_items": sum(
            bool(row["detected"]) for row in rows if row["condition"] == "v4-auto"
        ),
        "v4_copied_items": sum(
            row.get("copied_from") == "none" for row in rows if row["condition"] == "v4-auto"
        ),
        "v4_given_copied_not_applicable": sum(
            row.get("copied_from") == "none_not_applicable"
            for row in rows
            if row["condition"] == "v4-given"
        ),
        "structure": structure,
    }
    (args.out / "s6a_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
