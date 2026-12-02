#!/usr/bin/env python3
"""Supplement 28 text-only diagnostic on detailed and common triggers."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s20_lookback_run as old
from scripts import s21_core
from scripts import s22_f_run as f
from scripts.s12_screening import boot_ci, norm

CONDITIONS = ("none", "update-near", "both-near", "update-only")
DIFFERENCES = (
    ("update-near", "none"),
    ("both-near", "none"),
    ("update-near", "update-only"),
)


def _safe(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _messages_path(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return _read_jsonl(path)


def _same_role_adjacencies(messages) -> int:
    return sum(
        left["role"] == right["role"]
        for left, right in zip(messages, messages[1:], strict=False)
    )


def _validate_final(messages, query: str, baseline_same_role: int) -> None:
    if not messages or messages[-1] != {"role": "user", "content": query}:
        raise ValueError("final question changed")
    body = messages[1:-1]
    if not body or body[-1]["role"] != "assistant":
        raise ValueError("history does not end with an assistant message")
    if _same_role_adjacencies(body) > baseline_same_role:
        raise ValueError("transform introduced same-role adjacency")


def _pair_at(messages, index: int, expected_user: str):
    if index < 0 or index + 1 >= len(messages):
        raise ValueError("message pair is outside the history")
    user, assistant = messages[index], messages[index + 1]
    if user["role"] != "user" or assistant["role"] != "assistant":
        raise ValueError("message pair is not user/assistant")
    if user["content"] != expected_user:
        raise ValueError("message pair does not start with the expected text")
    return [copy.deepcopy(user), copy.deepcopy(assistant)]


def _remove_pairs(messages, indices: set[int]):
    output = copy.deepcopy(messages)
    for index in sorted(indices, reverse=True):
        del output[index : index + 2]
    return output


def _transform_history(
    history,
    *,
    target_index: int,
    update_index: int,
    target_text: str,
    update_text: str,
    condition: str,
):
    target_pair = _pair_at(history, target_index, target_text)
    update_pair = _pair_at(history, update_index, update_text)
    if condition == "none":
        return copy.deepcopy(history)
    if condition == "update-near":
        output = _remove_pairs(history, {update_index})
        output.extend(update_pair)
        return output
    if condition == "both-near":
        output = _remove_pairs(history, {target_index, update_index})
        output.extend(target_pair)
        output.extend(update_pair)
        return output
    if condition == "update-only":
        return _remove_pairs(history, {target_index})
    raise ValueError(f"unknown S28 condition: {condition}")


def _detailed_payloads(record: dict, query: str) -> dict[str, list[dict]]:
    history = record["messages"]
    baseline_same_role = _same_role_adjacencies(history)
    target_index = int(record["target_rule_index"])
    update_index = int(record["target_update_index"])
    output = {}
    for condition in CONDITIONS:
        transformed = _transform_history(
            history,
            target_index=target_index,
            update_index=update_index,
            target_text=str(record["target_rule"]),
            update_text=str(record["target_update"]),
            condition=condition,
        )
        messages = [*transformed, {"role": "user", "content": query}]
        _validate_final(messages, query, baseline_same_role)
        output[condition] = messages
    return output


def _common_payloads(item: dict) -> dict[str, list[dict]]:
    original = item["messages"]
    if not original or original[-1]["role"] != "user":
        raise ValueError("common item does not end with a question")
    query = str(original[-1]["content"])
    history = original[:-1]
    baseline_same_role = _same_role_adjacencies(history)
    target_index = int(item["rule_index"])
    update_index = int(item["update_index"])
    target_text = str(history[target_index]["content"])
    update_text = str(history[update_index]["content"])
    output = {}
    for condition in CONDITIONS:
        transformed = _transform_history(
            history,
            target_index=target_index,
            update_index=update_index,
            target_text=target_text,
            update_text=update_text,
            condition=condition,
        )
        messages = [*transformed, {"role": "user", "content": query}]
        _validate_final(messages, query, baseline_same_role)
        output[condition] = messages
    return output


def _prepare_jobs(args) -> tuple[list[dict], dict]:
    failures = defaultdict(int)
    jobs = []
    detailed = [
        record
        for record in s20.read_jsonl(args.new_records)
        if record["group"] == "revise"
    ]
    if len(detailed) != 46:
        raise ValueError(f"expected 46 detailed records, got {len(detailed)}")
    for record in detailed:
        for query_index, query in enumerate(record["target_queries"]):
            try:
                payloads = _detailed_payloads(record, str(query))
            except ValueError:
                failures["detailed"] += 1
                continue
            jobs.append(
                {
                    "dataset": "detailed",
                    "item_key": f"{record['base_id']}|q{query_index}",
                    "item_id": f"s28-detail|{record['base_id']}|q{query_index}",
                    "base_id": record["base_id"],
                    "rule_type": int(record["rule_type"]),
                    "trigger": f"target-{query_index + 1}",
                    "payloads": payloads,
                    "p1": str(record["target_p1"]),
                    "p2": str(record["target_p2"]),
                    "keep_phrase": str(record["keep_phrase"]),
                }
            )

    items, _heads = old._load_items(args)
    common = [item for item in items if item["group"] == "revise"]
    if len(common) != 58:
        raise ValueError(f"expected 58 common revise items, got {len(common)}")
    for item in common:
        try:
            payloads = _common_payloads(item)
        except ValueError:
            failures["common"] += 1
            continue
        jobs.append(
            {
                "dataset": "common",
                "item_key": item["item_id"],
                "item_id": item["item_id"],
                "base_id": item["base_id"],
                "rule_type": None,
                "trigger": item["trigger_variant"],
                "payloads": payloads,
                "p1": str(item["question"].notes["phrase_p1"]),
                "p2": str(item["question"].notes["phrase_p2"]),
                "keep_phrase": None,
            }
        )
    summary = {
        "detailed_inputs": 92,
        "detailed_kept": sum(job["dataset"] == "detailed" for job in jobs),
        "detailed_removed": failures["detailed"],
        "common_inputs": 58,
        "common_kept": sum(job["dataset"] == "common" for job in jobs),
        "common_removed": failures["common"],
    }
    return jobs, summary


def _checks(job, reply: str) -> dict[str, bool]:
    normalized = norm(reply)
    p1 = norm(job["p1"])
    p2 = norm(job["p2"])
    has_p1 = bool(p1) and p1 in normalized
    has_p2 = bool(p2) and p2 in normalized
    keep = norm(job["keep_phrase"]) if job["keep_phrase"] else ""
    keep_phrase = bool(keep) and keep in normalized
    correct = has_p2 and not has_p1 and not keep_phrase
    output = {
        "correct": correct,
        "has_p1": has_p1,
        "both_missing": not has_p1 and not has_p2,
    }
    if job["dataset"] == "detailed":
        output["keep_phrase"] = keep_phrase
    return output


def _run_generate(model, tokenizer, prepared, cache, eos):
    ids, _first, _record = f.link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        f.MAX_NEW,
        eos,
        bias=None,
        pairs=[],
        links=[],
        hist=None,
    )
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def _generate(model, tokenizer, messages, eos):
    prepared = s17._prepare_messages(
        tokenizer,
        messages,
        target_index=None,
        preserve_thinking=False,
    )
    cache = s21_core.read_prefix(model, prepared["prefix_ids"])
    try:
        ids, reply = _run_generate(
            model,
            tokenizer,
            prepared,
            cache,
            eos,
        )
    finally:
        del cache
    return ids, reply, len(prepared["full_ids"])


def _row_path(root: Path, job_index: int, job: dict, condition: str) -> Path:
    return root / "rows" / (
        f"{job_index:03d}_{job['dataset']}_{_safe(condition)}.json"
    )


def _aggregate(rows, jobs) -> dict:
    job_by_key = {(job["dataset"], job["item_key"]): job for job in jobs}
    table = {}
    for dataset in ("detailed", "common"):
        dataset_jobs = [job for job in jobs if job["dataset"] == dataset]
        kept_keys = {(dataset, job["item_key"]) for job in dataset_jobs}
        dataset_rows = [
            row
            for row in rows
            if (row["dataset"], row["item_key"]) in kept_keys
        ]
        table[dataset] = {}
        for condition in CONDITIONS:
            selected = [
                row for row in dataset_rows if row["condition"] == condition
            ]
            entry = {
                "n": len(selected),
                "correct": sum(row["checks"]["correct"] for row in selected),
                "has_p1": sum(row["checks"]["has_p1"] for row in selected),
                "both_missing": sum(
                    row["checks"]["both_missing"] for row in selected
                ),
            }
            if dataset == "detailed":
                entry["keep_phrase"] = sum(
                    row["checks"]["keep_phrase"] for row in selected
                )
                entry["by_rule_type"] = {
                    str(rule_type): {
                        "correct": sum(
                            row["checks"]["correct"]
                            for row in selected
                            if row["rule_type"] == rule_type
                        ),
                        "n": sum(
                            row["rule_type"] == rule_type for row in selected
                        ),
                    }
                    for rule_type in range(6)
                }
            table[dataset][condition] = entry

    differences = {}
    for dataset in ("detailed", "common"):
        dataset_rows = [
            row for row in rows if row["dataset"] == dataset
        ]
        by_item = defaultdict(dict)
        for row in dataset_rows:
            by_item[row["item_key"]][row["condition"]] = int(
                bool(row["checks"]["correct"])
            )
        differences[dataset] = {}
        for left, right in DIFFERENCES:
            by_base = defaultdict(list)
            for item_key, values in by_item.items():
                if left not in values or right not in values:
                    continue
                job = job_by_key[(dataset, item_key)]
                by_base[job["base_id"]].append(values[left] - values[right])
            point, low, high = boot_ci(list(by_base.values()))
            differences[dataset][f"{left}_minus_{right}"] = {
                "mean_per_question": point,
                "ci_low": low,
                "ci_high": high,
                "bases": len(by_base),
                "questions": sum(len(values) for values in by_base.values()),
            }
    return {"counts": table, "differences": differences}


def _merge_checks(rows, jobs) -> dict:
    expected = {
        (job["item_key"], condition)
        for job in jobs
        for condition in CONDITIONS
    }
    seen = set()
    duplicates = 0
    for row in rows:
        key = (row["item_key"], row["condition"])
        if key in seen:
            duplicates += 1
        seen.add(key)
    return {
        "rows": len(rows),
        "expected": len(expected),
        "missing": len(expected - seen),
        "duplicates": duplicates,
    }


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S28 GPU diagnostic requires CUDA_VISIBLE_DEVICES=1")
    jobs, validation = _prepare_jobs(args)
    if args.smoke_one_per_dataset:
        selected = {}
        for job in jobs:
            selected.setdefault(job["dataset"], job)
        jobs = list(selected.values())
        validation = {**validation, "smoke_one_per_dataset": True}
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    metrics_path = args.out / "s28_gpu_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite S28 GPU metrics")

    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    started = time.monotonic()
    try:
        for job_index, job in enumerate(jobs):
            for condition in CONDITIONS:
                path = _row_path(args.out, job_index, job, condition)
                if path.exists():
                    continue
                ids, reply, input_tokens = _generate(
                    model,
                    tokenizer,
                    job["payloads"][condition],
                    eos,
                )
                _save(
                    path,
                    {
                        "dataset": job["dataset"],
                        "item_key": job["item_key"],
                        "item_id": job["item_id"],
                        "base_id": job["base_id"],
                        "rule_type": job["rule_type"],
                        "trigger": job["trigger"],
                        "condition": condition,
                        "checks": _checks(job, reply),
                        "output_token_ids_private": ids,
                        "reply_private": reply,
                        "input_tokens": input_tokens,
                    },
                )
            if (job_index + 1) % 10 == 0 or job_index + 1 == len(jobs):
                print(
                    json.dumps(
                        {
                            "phase": "S28_GPU",
                            "items_done": job_index + 1,
                            "items_total": len(jobs),
                            "rows": len(list(rows_dir.glob("*.json"))),
                        }
                    ),
                    flush=True,
                )

        rows = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(rows_dir.glob("*.json"))
        ]
        merged_path = args.out / "responses_private.jsonl"
        with merged_path.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in rows:
                handle.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
        report = {
            "phase": "S28_GPU",
            "validation": validation,
            **_aggregate(rows, jobs),
            "merge": _merge_checks(rows, jobs),
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "gpu": "GPU1",
                "batch_size": 1,
                "dtype": "bfloat16",
                "sampling": "greedy",
                "conditions": list(CONDITIONS),
                "structure": structure,
                "elapsed_seconds": time.monotonic() - started,
                "processes": 1,
            },
        }
        _save(metrics_path, report)
        print(json.dumps(report, indent=2))
        return 0
    finally:
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-records", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-one-per-dataset", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
