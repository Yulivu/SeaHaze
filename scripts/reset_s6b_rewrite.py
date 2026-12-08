#!/usr/bin/env python3
"""Run S6b none and rewrite-auto with the frozen rewrite generator."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import torch

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s19_m1r, s22_f_run, s27_rerun


def _batched_rewrites(model, tokenizer, jobs, path: Path, batch_size: int):
    existing = {
        row.get("rewrite_id") or row.get("task_id"): row
        for row in _read_jsonl(path)
    } if path.exists() else {}
    pending = [job for job in jobs if job["rewrite_id"] not in existing]
    prompts = [
        s16._render_chat(
            tokenizer,
            [
                {
                    "role": "user",
                    "content": s19_m1r.REWRITE_PROMPT.format(
                        target=job["target_text_private"],
                        update=job["update_text_private"],
                    ),
                }
            ],
            add_generation_prompt=True,
            preserve_thinking=False,
        )
        for job in pending
    ]
    old_padding = tokenizer.padding_side
    tokenizer.padding_side = "left"
    eos = list(s16._eos_ids(model, tokenizer))
    rows = []
    try:
        for start in range(0, len(pending), batch_size):
            batch_jobs = pending[start : start + batch_size]
            batch_prompts = prompts[start : start + batch_size]
            encoded = tokenizer(
                batch_prompts,
                padding=True,
                return_tensors="pt",
                add_special_tokens=False,
            )
            input_len = encoded["input_ids"].shape[1]
            encoded = {key: value.to("cuda:0") for key, value in encoded.items()}
            s16._reset_ctx()
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=64,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=eos,
                )
            for job, token_ids in zip(batch_jobs, generated[:, input_len:], strict=True):
                text = tokenizer.decode(token_ids.tolist(), skip_special_tokens=True).strip()
                rows.append(
                    {
                        **job,
                        "task_id": job["rewrite_id"],
                        "rewritten_update_private": (
                            text if s19_m1r._rewrite_valid(text) else job["update_text_private"]
                        ),
                        "rewrite_failed": not s19_m1r._rewrite_valid(text),
                        "attempts_private": [
                            {
                                "text_private": text,
                                "mode": "batched_greedy",
                                "valid": s19_m1r._rewrite_valid(text),
                            }
                        ],
                    }
                )
    finally:
        tokenizer.padding_side = old_padding
        s16._reset_ctx()
    def append_row(row):
        with path.open("a", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    for row in rows:
        existing[row["rewrite_id"]] = row
        append_row(row)
    # Sampled retries remain the original single-item path for the small failure set.
    for job in pending:
        if not existing[job["rewrite_id"]]["rewrite_failed"]:
            continue
        retry = s27_rerun._rewrite_one_counted(
            model,
            tokenizer,
            task_id=job["rewrite_id"],
            target=job["target_text_private"],
            update=job["update_text_private"],
            seed_index=20261227 + jobs.index(job),
        )
        existing[job["rewrite_id"]] = retry
        append_row(retry)
    return existing


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _run_link(model, tokenizer, prepared, cache, eos, max_new):
    ids, _first, _record = s22_f_run.link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        max_new,
        eos,
    )
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def _row(item, condition, ids, reply, *, entries, copied_from=None):
    return {
        "item_id": item["item_id"],
        "base_id": item.get("base_id"),
        "condition": condition,
        "output_token_ids_private": ids,
        "reply_private": reply,
        "detected": bool(entries),
        "detection_count": len(entries),
        "copied_from": copied_from,
    }


def _write(path: Path, row: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S6b rewrite requires CUDA_VISIBLE_DEVICES=1")
    items = _read_jsonl(args.items)
    detections = {
        row["item_id"]: row.get("detections_private", [])
        for row in _read_jsonl(args.detections)
    }
    model, tokenizer, structure = s22_f_run._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    rewrite_jobs = []
    for item in items:
        entries = detections.get(item["item_id"], [])
        by_update = {}
        for entry in entries:
            update = int(entry["update_index"])
            rank = int(entry.get("rank", 999))
            if update not in by_update or rank < int(by_update[update].get("rank", 999)):
                by_update[update] = entry
        for update, entry in sorted(by_update.items()):
            target = int(entry["target_index"])
            rewrite_jobs.append(
                {
                    "rewrite_id": f"{item['item_id']}|update={update}",
                    "item_id": item["item_id"],
                    "base_id": item["base_id"],
                    "group": item["operation"],
                    "update_index": update,
                    "target_index": target,
                    "target_text_private": str(item["messages"][target]["content"]),
                    "update_text_private": str(item["messages"][update]["content"]),
                }
            )
    rewrites = _batched_rewrites(
        model,
        tokenizer,
        rewrite_jobs,
        args.out / "rewrites_private.jsonl",
        args.batch_size,
    )
    started = time.monotonic()
    try:
        for index, item in enumerate(items, start=1):
            entries = detections.get(item["item_id"], [])
            base = s17._prepare_messages(
                tokenizer,
                item["messages"],
                target_index=None,
                preserve_thinking=False,
            )
            cache = s22_f_run.s21_core.read_prefix(model, base["prefix_ids"])
            try:
                none_path = rows_dir / f"{index - 1:03d}_none.json"
                if none_path.exists():
                    none_row = json.loads(none_path.read_text(encoding="utf-8"))
                else:
                    ids, reply = _run_link(model, tokenizer, base, cache, eos, 48)
                    none_row = _row(item, "none", ids, reply, entries=[])
                    _write(none_path, none_row)

                rewrite_path = rows_dir / f"{index - 1:03d}_rewrite-auto.json"
                if rewrite_path.exists():
                    continue
                by_update = {}
                for entry in entries:
                    update = int(entry["update_index"])
                    rank = int(entry.get("rank", 999))
                    if update not in by_update or rank < int(by_update[update].get("rank", 999)):
                        by_update[update] = entry
                if not by_update:
                    _write(
                        rewrite_path,
                        {**none_row, "condition": "rewrite-auto", "copied_from": "none"},
                    )
                    continue
                messages = copy.deepcopy(item["messages"])
                for update in by_update:
                    rewritten = rewrites[
                        next(
                            row["rewrite_id"]
                            for row in rewrite_jobs
                            if row["item_id"] == item["item_id"]
                            and int(row["update_index"]) == update
                        )
                    ]
                    if not rewritten["rewrite_failed"]:
                        messages[int(update)]["content"] = rewritten["rewritten_update_private"]
                prepared = s17._prepare_messages(
                    tokenizer,
                    messages,
                    target_index=None,
                    preserve_thinking=False,
                )
                cache_rewrite = s22_f_run.s21_core.read_prefix(model, prepared["prefix_ids"])
                try:
                    ids, reply = _run_link(
                        model,
                        tokenizer,
                        prepared,
                        cache_rewrite,
                        eos,
                        48,
                    )
                finally:
                    del cache_rewrite, prepared
                _write(
                    rewrite_path,
                    _row(item, "rewrite-auto", ids, reply, entries=entries),
                )
            finally:
                del cache, base
            if index % 10 == 0 or index == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "S6b_rewrite",
                            "done": index,
                            "total": len(items),
                            "rows": len(list(rows_dir.glob("*.json"))),
                            "elapsed_seconds": time.monotonic() - started,
                        }
                    ),
                    flush=True,
                )
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(rows_dir.glob("*.json"))]
    with (args.out / "s6b_rewrite_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "items": len(items),
        "rows": len(rows),
        "conditions": ["none", "rewrite-auto"],
        "rewrite_jobs": len(rewrite_jobs),
        "rewrite_failed": sum(bool(row["rewrite_failed"]) for row in rewrites.values()),
        "structure": structure,
        "elapsed_seconds": time.monotonic() - started,
    }
    (args.out / "s6b_rewrite_metrics.json").write_text(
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
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
