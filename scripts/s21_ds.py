#!/usr/bin/env python3
"""Supplement 21 Section 8: calibrated yes/no scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s20_lookback_common as lookback

SCORES = ("s1", "s1c", "s3", "s3c", "s1c+s3c")


def _items(args):
    questions = s16._ordered_questions(args.questions)
    natural = s20.read_jsonl(args.natural_raw)
    hard = s20.read_jsonl(args.detect_dir / "hard_negatives_private.jsonl")
    items = s20.build_ab_items(questions, natural, hard)
    read_heads, _ = s20.load_heads(args.section4_metrics, args.section2_metrics)
    targets = s17._target_map(questions, args.section4_raw, read_heads)
    for item in items:
        if item["group"] in {"revoke", "revise"}:
            item["annotated_target_index"] = int(targets[item["base_id"]]["target_message_index"])
            item["annotated_update_index"] = int(item["update_index"])
    return items


def _pair_records(items):
    records = []
    for item in items:
        group = item["group"]
        if group in {"revoke", "revise"}:
            records.append(
                {
                    "pair_id": f"{item['item_id']}|positive",
                    "item_id": item["item_id"],
                    "base_id": item["base_id"],
                    "group": group,
                    "kind": "positive",
                    "target_index": int(item["rule_index"]),
                    "update_index": int(item["annotated_update_index"]),
                }
            )
        elif group == "hardneg":
            records.append(
                {
                    "pair_id": f"{item['item_id']}|mention",
                    "item_id": item["item_id"],
                    "base_id": item["base_id"],
                    "group": group,
                    "kind": "mention",
                    "target_index": int(item["rule_index"]),
                    "update_index": int(item["mention_index"]),
                }
            )
        if group in {"keep", "hardneg"}:
            target = int(item["rule_index"])
            for update in lookback.later_user_indices(item, target):
                if group == "hardneg" and update == int(item["mention_index"]):
                    continue
                records.append(
                    {
                        "pair_id": f"{item['item_id']}|other|{update}",
                        "item_id": item["item_id"],
                        "base_id": item["base_id"],
                        "group": group,
                        "kind": "other",
                        "target_index": target,
                        "update_index": update,
                    }
                )
    return records


def _yes_no_ids(tokenizer) -> tuple[set[int], set[int]]:
    yes, no = set(), set()
    for text in ("yes", "Yes", "YES", " yes", " Yes", " YES"):
        yes.update(tokenizer(text, add_special_tokens=False).input_ids)
    for text in ("no", "No", "NO", " no", " No", " NO"):
        no.update(tokenizer(text, add_special_tokens=False).input_ids)
    if not yes or not no:
        raise ValueError("tokenizer produced no yes/no token ids")
    return yes, no


def _score_logits(logits, yes_ids, no_ids):
    import torch

    yes = torch.as_tensor(sorted(yes_ids), device=logits.device)
    no = torch.as_tensor(sorted(no_ids), device=logits.device)
    return torch.logsumexp(logits[:, yes], dim=-1) - torch.logsumexp(
        logits[:, no],
        dim=-1,
    )


def _execute_scores(args, items, records, out: Path):
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("DS scoring must set CUDA_VISIBLE_DEVICES=1")
    model, tokenizer, structure = s16._load_runtime(args.model)
    yes_ids, no_ids = _yes_no_ids(tokenizer)
    messages_by_item = {item["item_id"]: item for item in items}
    prompt_records = []
    okay_cache = {}
    for record in records:
        item = messages_by_item[record["item_id"]]
        target = int(record["target_index"])
        update = int(record["update_index"])
        target_text = str(item["messages"][target]["content"])
        update_text = str(item["messages"][update]["content"])
        evaluation = str(item["messages"][-1]["content"])
        for judge in ("J1", "J3"):
            prompt_records.append(
                {
                    **record,
                    "judge": judge,
                    "variant": "original",
                    "prompt": lookback.judge_prompt(
                        judge,
                        target_text,
                        update_text,
                        evaluation=evaluation,
                    ),
                }
            )
            cache_key = (record["item_id"], target, judge)
            if cache_key not in okay_cache:
                okay_cache[cache_key] = lookback.judge_prompt(
                    judge,
                    target_text,
                    "Okay.",
                    evaluation=evaluation,
                )
            prompt_records.append(
                {
                    **record,
                    "judge": judge,
                    "variant": "okay",
                    "prompt": okay_cache[cache_key],
                }
            )
    rendered = {
        row["pair_id"] + "|" + row["judge"] + "|" + row["variant"]: s16._render_chat(
            tokenizer,
            [{"role": "user", "content": row["prompt"]}],
            add_generation_prompt=True,
        )
        for row in prompt_records
    }
    tokenized = {
        key: tokenizer(text, add_special_tokens=False).input_ids
        for key, text in rendered.items()
    }
    groups = defaultdict(list)
    for row in prompt_records:
        key = row["pair_id"] + "|" + row["judge"] + "|" + row["variant"]
        groups[len(tokenized[key])].append((key, row))
    values = {}
    started = time.monotonic()
    with torch.inference_mode():
        for _length, rows in sorted(groups.items()):
            for start in range(0, len(rows), 16):
                batch = rows[start : start + 16]
                input_ids = torch.tensor(
                    [tokenized[key] for key, _ in batch],
                    dtype=torch.long,
                    device="cuda:0",
                )
                logits = model(
                    input_ids=input_ids,
                    use_cache=False,
                    logits_to_keep=1,
                ).logits[:, -1].float()
                scores = _score_logits(logits, yes_ids, no_ids)
                for (key, _row), score in zip(batch, scores.tolist(), strict=True):
                    values[key] = float(score)
    output_rows = []
    for row in prompt_records:
        key = row["pair_id"] + "|" + row["judge"] + "|" + row["variant"]
        output_rows.append(
            {
                "pair_id": row["pair_id"],
                "item_id": row["item_id"],
                "base_id": row["base_id"],
                "group": row["group"],
                "kind": row["kind"],
                "judge": row["judge"],
                "variant": row["variant"],
                "prompt_sha256": hashlib.sha256(row["prompt"].encode()).hexdigest(),
                "token_count": len(tokenized[key]),
                "score_private": values[key],
            }
        )
    return output_rows, {
        "elapsed_seconds": time.monotonic() - started,
        "model": str(args.model),
        "structure": structure,
        "equal_length_batches": True,
        "padding": False,
        "batch_size": 16,
    }


def _combine_scores(raw_rows):
    cells = defaultdict(dict)
    metadata = {}
    for row in raw_rows:
        key = row["pair_id"]
        cells[key][(row["judge"], row["variant"])] = float(row["score_private"])
        metadata[key] = row
    output = []
    for pair_id, values in cells.items():
        row = metadata[pair_id]
        s1 = values[("J1", "original")]
        s3 = values[("J3", "original")]
        s1c = s1 - values[("J1", "okay")]
        s3c = s3 - values[("J3", "okay")]
        output.append(
            {
                "pair_id": pair_id,
                "item_id": row["item_id"],
                "base_id": row["base_id"],
                "group": row["group"],
                "kind": row["kind"],
                "s1": s1,
                "s1c": s1c,
                "s3": s3,
                "s3c": s3c,
                "s1c+s3c": s1c + s3c,
            }
        )
    return output


def choose_threshold(rows, score, *, mention_max=0.10, keep_max=0.05):
    candidates = sorted({float(row[score]) for row in rows if row["kind"] in {"mention", "other"}})
    for threshold in candidates:
        mention = [row for row in rows if row["kind"] == "mention"]
        mention_rate = sum(float(row[score]) >= threshold for row in mention) / len(mention)
        keep_by_item = defaultdict(list)
        for row in rows:
            if row["kind"] == "other" and row["group"] == "keep":
                keep_by_item[row["item_id"]].append(float(row[score]) >= threshold)
        keep_rate = sum(any(values) for values in keep_by_item.values()) / len(keep_by_item)
        if mention_rate <= mention_max and keep_rate <= keep_max:
            return threshold
    return None


def _evaluate_folds(rows, score):
    base_ids = sorted({row["base_id"] for row in rows})
    fold = {base: index % 2 for index, base in enumerate(base_ids)}
    predictions = {}
    thresholds = {}
    for heldout in (0, 1):
        train = [row for row in rows if fold[row["base_id"]] != heldout]
        threshold = choose_threshold(train, score)
        thresholds[f"fold_{heldout}"] = threshold
        for row in rows:
            if fold[row["base_id"]] == heldout:
                predictions[row["pair_id"]] = (
                    threshold is not None and float(row[score]) >= threshold
                )
    positive = [row for row in rows if row["kind"] == "positive"]
    mention = [row for row in rows if row["kind"] == "mention"]
    keep_by_item = defaultdict(list)
    hard_by_item = defaultdict(list)
    for row in rows:
        if row["kind"] != "other":
            continue
        destination = keep_by_item if row["group"] == "keep" else hard_by_item
        destination[row["item_id"]].append(predictions[row["pair_id"]])
    return {
        "revoke": {
            "k": sum(predictions[row["pair_id"]] for row in positive if row["group"] == "revoke"),
            "n": sum(row["group"] == "revoke" for row in positive),
        },
        "revise": {
            "k": sum(predictions[row["pair_id"]] for row in positive if row["group"] == "revise"),
            "n": sum(row["group"] == "revise" for row in positive),
        },
        "total": {
            "k": sum(predictions[row["pair_id"]] for row in positive),
            "n": len(positive),
        },
        "mention": {
            "k": sum(predictions[row["pair_id"]] for row in mention),
            "n": len(mention),
        },
        "keep_false_segments": {
            "k": sum(any(values) for values in keep_by_item.values()),
            "n": len(keep_by_item),
        },
        "hard_other_false_segments": {
            "k": sum(any(values) for values in hard_by_item.values()),
            "n": len(hard_by_item),
        },
        "thresholds": thresholds,
    }


def _report(rows):
    table = {score: _evaluate_folds(rows, score) for score in SCORES}
    eligible = [
        score
        for score, value in table.items()
        if value["mention"]["n"]
        and value["mention"]["k"] / value["mention"]["n"] <= 0.10
        and value["keep_false_segments"]["n"]
        and value["keep_false_segments"]["k"] / value["keep_false_segments"]["n"] <= 0.05
    ]
    if eligible:
        winner = max(
            eligible,
            key=lambda score: (table[score]["total"]["k"], -SCORES.index(score)),
        )
    else:
        winner = None
    result = {
        "phase": "Supplement21_DS",
        "scores": table,
        "DS_star": winner,
        "DS1_pass": bool(winner and table[winner]["total"]["k"] >= 128),
    }
    if winner is not None:
        threshold = choose_threshold(rows, winner)
        result["all_data_threshold"] = threshold
        result["DS_star_total"] = table[winner]["total"]
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reuse-raw", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    raw_path = args.out / "ds_logits_private.jsonl"
    metrics_path = args.out / "ds_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed DS metrics")
    items = _items(args)
    records = _pair_records(items)
    if args.reuse_raw:
        raw_rows = s20.read_jsonl(raw_path)
        if not raw_rows:
            raise ValueError("raw DS file is missing or empty")
        metadata = {
            "elapsed_seconds": None,
            "model": str(args.model),
            "equal_length_batches": True,
            "padding": False,
            "batch_size": 16,
            "reused_raw": True,
        }
    else:
        raw_rows, metadata = _execute_scores(args, items, records, args.out)
        with raw_path.open("w", encoding="utf-8") as handle:
            for row in raw_rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    combined = _combine_scores(raw_rows)
    report = _report(combined)
    report["metadata"] = {
        **metadata,
        **s20_common_metadata(),
        "rows": len(combined),
        "prompt_rows": len(raw_rows),
    }
    s20.write_private_json(metrics_path, report)
    print(json.dumps({key: report[key] for key in ("DS_star", "DS1_pass", "DS_star_total")}, indent=2))
    return 0


def s20_common_metadata():
    return {
        "code_commit": s20.code_commit(),
        "gpu_uuid": "GPU-e1349aab-72a6-6d6c-02f3-ed3c655b6718",
    }


if __name__ == "__main__":
    raise SystemExit(main())
