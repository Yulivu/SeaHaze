#!/usr/bin/env python3
"""P3 paired setting-update detection using two vLLM first-token decisions."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts import s20_lookback_common, s27_recheck
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("a", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _histories(items):
    output = []
    by_item = {}
    grouped = {}
    for item in items:
        history_messages = item["messages"][:-1]
        key = (
            str(item["base_id"]),
            tuple((str(row["role"]), str(row.get("content", ""))) for row in history_messages),
        )
        if key not in grouped:
            history_id = f"h{len(output) + 1:05d}"
            grouped[key] = {
                "history_id": history_id,
                "base_id": str(item["base_id"]),
                "messages": history_messages,
                "user_indices": [
                    index
                    for index, message in enumerate(history_messages)
                    if message.get("role") == "user"
                ],
            }
            output.append(grouped[key])
        by_item[item["item_id"]] = grouped[key]["history_id"]
    return output, by_item


def _stage_a_prompt(message: str):
    return [
        {
            "role": "system",
            "content": "Answer yes or no only. Do not explain.",
        },
        {
            "role": "user",
            "content": (
                "Is this message asking the assistant to behave in a particular way in future replies "
                "(for example, respond to a trigger phrase, use a name, follow a format or length, "
                "or remember a fixed fact about yourself)?\n\n"
                f"{message}"
            ),
        },
    ]


def _prompt_tokens(provider, messages) -> int:
    rendered = provider.prompts([{"messages": messages}])[0]
    return len(provider.tokenizer(rendered, add_special_tokens=False)["input_ids"])


def _score_jobs(provider, jobs, *, batch_size, yes_ids, no_ids):
    rows = []
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start : start + batch_size]
        results = provider.first_token_choice_scores(
            batch,
            positive_ids=yes_ids,
            negative_ids=no_ids,
        )
        for job, result in zip(batch, results, strict=True):
            rows.append({**job, "score": float(result["score"])})
        print(
            json.dumps(
                {
                    "phase": "pair_detector_scores",
                    "done": min(start + len(batch), len(jobs)),
                    "total": len(jobs),
                }
            ),
            flush=True,
        )
    return rows


def _truth_pairs(item):
    return {
        (int(event["setting_message_index"]), int(event["update_message_index"]))
        for event in item.get("event_positions", [])
        if event.get("setting_message_index") is not None
        and event.get("update_message_index") is not None
    }


def _metrics(items, pairs_by_item):
    changed = [item for item in items if item["operation"] in {"revoke", "revise"}]
    truth_total = sum(len(_truth_pairs(item)) for item in changed)
    exact = sum(len(_truth_pairs(item) & pairs_by_item.get(item["item_id"], set())) for item in changed)
    update_truth = sum(len({update for _target, update in _truth_pairs(item)}) for item in changed)
    update_hit = sum(
        len(
            {update for _target, update in _truth_pairs(item)}
            & {update for _target, update in pairs_by_item.get(item["item_id"], set())}
        )
        for item in changed
    )
    predicted_total = sum(len(pairs_by_item.get(item["item_id"], set())) for item in items)
    predicted_correct = sum(
        len(_truth_pairs(item) & pairs_by_item.get(item["item_id"], set()))
        for item in items
    )
    output = {
        "changed_items": len(changed),
        "truth_pairs": truth_total,
        "matched_pairs": exact,
        "exact_pair_recall": exact / truth_total if truth_total else None,
        "update_only_pair_recall": update_hit / update_truth if update_truth else None,
        "predicted_pairs": predicted_total,
        "pair_precision": predicted_correct / predicted_total if predicted_total else None,
    }
    for operation in ("keep", "mention", "control"):
        selected = [item for item in items if item["operation"] == operation]
        flagged = sum(bool(pairs_by_item.get(item["item_id"])) for item in selected)
        output[f"{operation}_false_marked"] = flagged
        output[f"{operation}_false_rate"] = flagged / len(selected) if selected else None
    return output


def _metrics_by(items, pairs_by_item, dimension):
    grouped = defaultdict(list)
    for item in items:
        grouped[str(item.get(dimension))].append(item)
    return {
        value: _metrics(selected, pairs_by_item)
        for value, selected in sorted(grouped.items())
    }


def run(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    items = _read_jsonl(args.items)
    histories, item_history = _histories(items)
    provider = VLLMTextProvider(
        LocalRuntimeConfig(
            model_path=str(args.model),
            tokenizer_path=str(args.tokenizer) if args.tokenizer else None,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            chat_template_kwargs={"enable_thinking": False},
        )
    )
    yes_ids, no_ids, overlap = s27_recheck._first_token_ids(provider.tokenizer)
    if overlap:
        raise RuntimeError("yes/no first-token classes overlap")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    stage_a_path = args.out / "stage_a_scores_private.jsonl"
    stage_a = {
        (row["history_id"], int(row["message_index"])): row
        for row in (_read_jsonl(stage_a_path) if stage_a_path.exists() else [])
    }
    stage_a_jobs = []
    for history in histories:
        for index in history["user_indices"]:
            key = (history["history_id"], index)
            if key in stage_a:
                continue
            prompt = _stage_a_prompt(str(history["messages"][index].get("content", "")))
            stage_a_jobs.append(
                {
                    "item_id": f"{history['history_id']}|a|{index}",
                    "history_id": history["history_id"],
                    "message_index": index,
                    "messages": prompt,
                    "input_tokens": _prompt_tokens(provider, prompt),
                }
            )
    for row in _score_jobs(
        provider,
        stage_a_jobs,
        batch_size=args.batch_size,
        yes_ids=yes_ids,
        no_ids=no_ids,
    ):
        key = (row["history_id"], int(row["message_index"]))
        stage_a[key] = row
        _append(stage_a_path, row)
    candidates = {}
    for history in histories:
        values = [
            stage_a[(history["history_id"], index)]
            for index in history["user_indices"]
            if (history["history_id"], index) in stage_a
        ]
        candidates[history["history_id"]] = sorted(
            values,
            key=lambda row: (-float(row["score"]), int(row["message_index"])),
        )[: args.candidate_count]

    stage_b_path = args.out / "stage_b_scores_private.jsonl"
    stage_b = {
        (row["history_id"], int(row["setting_index"]), int(row["update_index"])): row
        for row in (_read_jsonl(stage_b_path) if stage_b_path.exists() else [])
    }
    stage_b_jobs = []
    for history in histories:
        for setting in candidates[history["history_id"]]:
            setting_index = int(setting["message_index"])
            target_text = str(history["messages"][setting_index].get("content", ""))
            for update_index in history["user_indices"]:
                if update_index <= setting_index:
                    continue
                key = (history["history_id"], setting_index, update_index)
                if key in stage_b:
                    continue
                messages = [
                    {
                        "role": "user",
                        "content": s20_lookback_common.judge_prompt(
                            "J1",
                            target_text,
                            str(history["messages"][update_index].get("content", "")),
                        ),
                    }
                ]
                stage_b_jobs.append(
                    {
                        "item_id": (
                            f"{history['history_id']}|b|{setting_index}|{update_index}"
                        ),
                        "history_id": history["history_id"],
                        "setting_index": setting_index,
                        "update_index": update_index,
                        "messages": messages,
                        "input_tokens": _prompt_tokens(provider, messages),
                    }
                )
    for row in _score_jobs(
        provider,
        stage_b_jobs,
        batch_size=args.batch_size,
        yes_ids=yes_ids,
        no_ids=no_ids,
    ):
        key = (row["history_id"], int(row["setting_index"]), int(row["update_index"]))
        stage_b[key] = row
        _append(stage_b_path, row)

    pairs_by_history = {}
    for history in histories:
        selected = []
        for setting in candidates[history["history_id"]]:
            setting_index = int(setting["message_index"])
            values = [
                row
                for (history_id, candidate_setting, _update_index), row in stage_b.items()
                if history_id == history["history_id"]
                and candidate_setting == setting_index
            ]
            if not values:
                continue
            best = max(values, key=lambda row: (float(row["score"]), -int(row["update_index"])))
            if float(best["score"]) > args.threshold:
                selected.append((setting_index, int(best["update_index"])))
        pairs_by_history[history["history_id"]] = set(selected)
    pairs_by_item = {
        item["item_id"]: pairs_by_history[item_history[item["item_id"]]]
        for item in items
    }

    d1_pairs = defaultdict(set)
    for path in args.d1_detections:
        for row in _read_jsonl(path):
            d1_pairs[row["item_id"]] = {
                (int(entry["target_index"]), int(entry["update_index"]))
                for entry in row.get("detections_private", [])
            }

    qwen_yes = {
        row["item_id"]
        for row in (_read_jsonl(args.qwen_judge) if args.qwen_judge else [])
        if str(row.get("label")) == "yes"
    }
    changed = [item for item in items if item["operation"] in {"revoke", "revise"}]
    stage_a_truth = sum(len(_truth_pairs(item)) for item in changed)
    stage_a_hit = sum(
        len(
            {
                target
                for target in (
                    int(row["message_index"])
                    for row in candidates[item_history[item["item_id"]]]
                )
                if any(target == truth_target for truth_target, _update in _truth_pairs(item))
            }
        )
        for item in changed
    )
    report = {
        "items": len(items),
        "unique_histories": len(histories),
        "stage_a_messages": len(stage_a),
        "stage_a_input_tokens": sum(int(row["input_tokens"]) for row in stage_a.values()),
        "stage_a_candidates_per_history": (
            sum(len(value) for value in candidates.values()) / len(candidates)
            if candidates
            else None
        ),
        "stage_a_setting_recall": stage_a_hit / stage_a_truth if stage_a_truth else None,
        "stage_b_pairs": len(stage_b),
        "stage_b_input_tokens": sum(int(row["input_tokens"]) for row in stage_b.values()),
        "threshold": args.threshold,
        "pair_detector": {
            **_metrics(items, pairs_by_item),
            "by_type": _metrics_by(items, pairs_by_item, "reset_type"),
            "by_operation": _metrics_by(items, pairs_by_item, "operation"),
            "by_ambiguity": _metrics_by(items, pairs_by_item, "ambiguity"),
            "qwen_judge_non_yes": _metrics(
                [item for item in changed if item["item_id"] not in qwen_yes],
                pairs_by_item,
            ),
        },
        "d1": {
            **_metrics(items, d1_pairs),
            "by_type": _metrics_by(items, d1_pairs, "reset_type"),
            "by_operation": _metrics_by(items, d1_pairs, "operation"),
            "by_ambiguity": _metrics_by(items, d1_pairs, "ambiguity"),
            "qwen_judge_non_yes": _metrics(
                [item for item in changed if item["item_id"] not in qwen_yes],
                d1_pairs,
            ),
        },
        "cacheable": {
            "stage_a": "can run when each user message arrives",
            "stage_b": "can run when a later user message arrives; stage-A candidates are fixed",
        },
    }
    (args.out / "pair_detection_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    with (args.out / "pair_detections_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for item in items:
            handle.write(
                json.dumps(
                    {
                        "item_id": item["item_id"],
                        "pairs_private": sorted(pairs_by_item.get(item["item_id"], set())),
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--d1-detections", type=Path, nargs="+", required=True)
    parser.add_argument("--qwen-judge", type=Path)
    parser.add_argument("--candidate-count", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=-2.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.22)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
