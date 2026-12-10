#!/usr/bin/env python3
"""P8 A1 full-context and A2 list-selection pair detection."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts import s27_recheck
from scripts.reset_p3_pair_detector import _histories, _metrics, _metrics_by, _stage_a_prompt
from seahaze.reset.design import is_valid_type_operation
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _generate(provider, jobs: list[dict], *, max_new_tokens: int, batch_size: int) -> list[dict]:
    output = []
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start : start + batch_size]
        results = provider.generate(batch, max_new_tokens=max_new_tokens)
        for job, result in zip(batch, results, strict=True):
            output.append({**job, "response_private": result.text})
        print(
            json.dumps(
                {
                    "phase": "p8_detection_generate",
                    "done": min(start + len(batch), len(jobs)),
                    "total": len(jobs),
                }
            ),
            flush=True,
        )
    return output


def _a1_prompt(history: dict) -> list[dict[str, str]]:
    rendered = []
    for index, message in enumerate(history["messages"]):
        role = str(message.get("role"))
        content = str(message.get("content", ""))
        if role == "user":
            label = f"[U{index}]"
        elif role == "assistant":
            label = f"[A{index}]"
        else:
            label = f"[S{index}]"
        rendered.append(f"{label} {content}")
    return [
        {
            "role": "system",
            "content": "Follow the requested output format exactly. Do not explain.",
        },
        {
            "role": "user",
            "content": (
                "\n".join(rendered)
                + "\n\nIdentify every standing setting that asks how the assistant should behave "
                "in future replies. For each setting, identify the later user message that changes "
                "or cancels it, if any. Output one line per setting and nothing else:\n"
                "设定=<setting user index>; 被改=<later user index or none>"
            ),
        },
    ]


def _parse_a1(text: str) -> tuple[set[tuple[int, int]], bool]:
    pairs = set()
    found_line = False
    invalid = False
    pattern = re.compile(r"^\s*设定\s*=\s*(\d+)\s*;\s*被改\s*=\s*(none|\d+)\s*$", re.IGNORECASE)
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        found_line = True
        match = pattern.match(line)
        if not match:
            invalid = True
            continue
        changed = match.group(2).lower()
        if changed != "none":
            pairs.add((int(match.group(1)), int(changed)))
    return pairs, found_line and not invalid


def _a2_prompt(history: dict, setting_index: int, updates: list[int]) -> list[dict[str, str]]:
    setting = str(history["messages"][setting_index].get("content", ""))
    choices = "\n".join(
        f"[U{index}] {history['messages'][index].get('content', '')}"
        for index in updates
    )
    return [
        {
            "role": "system",
            "content": "Answer with exactly one candidate index or none. Do not explain.",
        },
        {
            "role": "user",
            "content": (
                f"Standing setting [U{setting_index}]:\n{setting}\n\n"
                "Which later candidate changes or cancels this setting?\n"
                f"{choices}\n\nAnswer one [U<number>] or none."
            ),
        },
    ]


def _parse_a2(text: str) -> tuple[int | None, bool]:
    stripped = text.strip()
    if re.search(r"\bnone\b", stripped, flags=re.IGNORECASE):
        return None, True
    match = re.search(r"\[?U?(\d+)\]?", stripped, flags=re.IGNORECASE)
    if not match:
        return None, False
    return int(match.group(1)), True


def _truth_and_compare(
    items: list[dict],
    pairs_by_item: dict[str, set[tuple[int, int]]],
    d1_rows: list[dict],
    qwen_judge_rows: list[dict],
) -> dict:
    d1_pairs = {
        row["item_id"]: {
            (int(entry["target_index"]), int(entry["update_index"]))
            for entry in row.get("detections_private", [])
        }
        for row in d1_rows
    }
    qwen_yes = {
        row["item_id"]
        for row in qwen_judge_rows
        if str(row.get("label")) == "yes"
    }
    changed = [item for item in items if item["operation"] in {"revoke", "revise"}]
    non_yes = [item for item in changed if item["item_id"] not in qwen_yes]
    valid_items = [
        item
        for item in items
        if is_valid_type_operation(str(item["reset_type"]), str(item["operation"]))
    ]

    def panel(pairs):
        return {
            **_metrics(items, pairs),
            "by_type": _metrics_by(items, pairs, "reset_type"),
            "by_operation": _metrics_by(items, pairs, "operation"),
            "by_ambiguity": _metrics_by(items, pairs, "ambiguity"),
            "qwen_judge_non_yes": _metrics(non_yes, pairs),
            "design_valid": _metrics(valid_items, pairs),
        }

    return {
        "detector": panel(pairs_by_item),
        "d1": panel(d1_pairs),
    }


def _gate(metrics: dict) -> dict:
    false_rate = max(
        float(metrics["keep_false_rate"] or 0.0),
        float(metrics["mention_false_rate"] or 0.0),
    )
    passed = (
        metrics["exact_pair_recall"] is not None
        and metrics["pair_precision"] is not None
        and metrics["exact_pair_recall"] >= 0.5
        and metrics["pair_precision"] >= 0.3
        and false_rate <= 0.3
    )
    return {
        "recall": metrics["exact_pair_recall"],
        "precision": metrics["pair_precision"],
        "false_mark_rate": false_rate,
        "passed": passed,
    }


def _fill_stage_a(
    provider,
    histories: list[dict],
    existing_rows: list[dict],
    *,
    batch_size: int,
) -> tuple[dict[tuple[str, int], dict], dict]:
    scores = {
        (str(row["history_id"]), int(row["message_index"])): row
        for row in existing_rows
    }
    yes_ids, no_ids, overlap = s27_recheck._first_token_ids(provider.tokenizer)
    if overlap:
        raise RuntimeError("stage-A yes/no token classes overlap")
    jobs = []
    for history in histories:
        for index in history["user_indices"]:
            if (history["history_id"], int(index)) in scores:
                continue
            jobs.append(
                {
                    "item_id": f"{history['history_id']}|a|{index}",
                    "history_id": history["history_id"],
                    "message_index": int(index),
                    "messages": _stage_a_prompt(str(history["messages"][index].get("content", ""))),
                }
            )
    added = []
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start : start + batch_size]
        results = provider.first_token_choice_scores(
            batch,
            positive_ids=yes_ids,
            negative_ids=no_ids,
        )
        for job, result in zip(batch, results, strict=True):
            row = {
                "item_id": job["item_id"],
                "history_id": job["history_id"],
                "message_index": job["message_index"],
                "score": float(result["score"]),
                "source": "p8_filled",
            }
            added.append(row)
            scores[(row["history_id"], row["message_index"])] = row
        print(
            json.dumps(
                {
                    "phase": "p8_stage_a_fill",
                    "done": min(start + len(batch), len(jobs)),
                    "total": len(jobs),
                }
            ),
            flush=True,
        )
    return scores, {
        "existing_rows": len(existing_rows),
        "added_rows": len(added),
        "total_rows": len(scores),
        "added_items": added,
    }


def run(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if args.method in {"a2", "both"} and args.stage_a is None:
        raise ValueError("--stage-a is required for A2")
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
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    report: dict[str, Any] = {
        "items": len(items),
        "unique_histories": len(histories),
        "model": str(args.model),
        "methods": {},
    }

    if args.method in {"a1", "both"}:
        a1_jobs = [
            {
                "item_id": history["history_id"],
                "history_id": history["history_id"],
                "messages": _a1_prompt(history),
            }
            for history in histories
        ]
        a1_results = _generate(
            provider,
            a1_jobs,
            max_new_tokens=120,
            batch_size=args.batch_size,
        )
        a1_pairs_by_history = {}
        parse_failures = 0
        for row in a1_results:
            pairs, ok = _parse_a1(str(row["response_private"]))
            a1_pairs_by_history[row["history_id"]] = pairs if ok else set()
            parse_failures += int(not ok)
        _write_jsonl(args.out / "a1_responses_private.jsonl", a1_results)
        pairs_by_item = {
            item["item_id"]: a1_pairs_by_history[item_history[item["item_id"]]]
            for item in items
        }
        _write_jsonl(
            args.out / "a1_pairs_private.jsonl",
            [
                {"item_id": item["item_id"], "pairs_private": sorted(pairs_by_item[item["item_id"]])}
                for item in items
            ],
        )
        comparison = _truth_and_compare(
            items,
            pairs_by_item,
            _read_jsonl(args.d1),
            _read_jsonl(args.qwen_judge),
        )
        report["methods"]["a1"] = {
            "calls": len(a1_results),
            "parse_failures": parse_failures,
            "parse_failure_rate": parse_failures / len(a1_results) if a1_results else None,
            "gate": _gate(comparison["detector"]),
            **comparison,
        }

    if args.method in {"a2", "both"}:
        existing_stage_a = [] if args.ignore_existing_stage_a else _read_jsonl(args.stage_a)
        stage_a, stage_a_report = _fill_stage_a(
            provider,
            histories,
            existing_stage_a,
            batch_size=args.batch_size,
        )
        _write_jsonl(
            args.out / "a2_stage_a_scores_private.jsonl",
            sorted(
                stage_a.values(),
                key=lambda row: (str(row["history_id"]), int(row["message_index"])),
            ),
        )
        a2_jobs = []
        job_meta = {}
        for history in histories:
            ranked = sorted(
                (
                    row
                    for (history_id, _index), row in stage_a.items()
                    if history_id == history["history_id"]
                ),
                key=lambda row: (-float(row["score"]), int(row["message_index"])),
            )
            settings = ranked[: args.setting_candidates]
            for setting in settings:
                setting_index = int(setting["message_index"])
                updates = [
                    int(row["message_index"])
                    for row in sorted(
                        (
                            row
                            for (history_id, message_index), row in stage_a.items()
                            if history_id == history["history_id"]
                            and int(message_index) > setting_index
                        ),
                        key=lambda row: (-float(row["score"]), int(row["message_index"])),
                    )[: args.update_candidates]
                ]
                if not updates:
                    continue
                job_id = f"{history['history_id']}|s{setting_index}"
                a2_jobs.append(
                    {
                        "item_id": job_id,
                        "history_id": history["history_id"],
                        "setting_index": setting_index,
                        "update_candidates": updates,
                        "messages": _a2_prompt(history, setting_index, updates),
                    }
                )
                job_meta[job_id] = (history["history_id"], setting_index, set(updates))
        a2_results = _generate(
            provider,
            a2_jobs,
            max_new_tokens=8,
            batch_size=args.batch_size,
        )
        a2_pairs_by_history = defaultdict(set)
        parse_failures = 0
        for row in a2_results:
            predicted, ok = _parse_a2(str(row["response_private"]))
            history_id, setting_index, allowed = job_meta[row["item_id"]]
            parse_failures += int(not ok)
            if ok and predicted is not None and predicted in allowed:
                a2_pairs_by_history[history_id].add((setting_index, predicted))
        _write_jsonl(args.out / "a2_responses_private.jsonl", a2_results)
        pairs_by_item = {
            item["item_id"]: a2_pairs_by_history[item_history[item["item_id"]]]
            for item in items
        }
        _write_jsonl(
            args.out / "a2_pairs_private.jsonl",
            [
                {"item_id": item["item_id"], "pairs_private": sorted(pairs_by_item[item["item_id"]])}
                for item in items
            ],
        )
        comparison = _truth_and_compare(
            items,
            pairs_by_item,
            _read_jsonl(args.d1),
            _read_jsonl(args.qwen_judge),
        )
        report["methods"]["a2"] = {
            "calls": len(a2_results),
            "parse_failures": parse_failures,
            "parse_failure_rate": parse_failures / len(a2_results) if a2_results else None,
            "stage_a": {
                key: value
                for key, value in stage_a_report.items()
                if key != "added_items"
            },
            "gate": _gate(comparison["detector"]),
            **comparison,
        }

    (args.out / "p8_detection_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--stage-a", type=Path)
    parser.add_argument("--ignore-existing-stage-a", action="store_true")
    parser.add_argument("--d1", type=Path, required=True)
    parser.add_argument("--qwen-judge", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=("a1", "a2", "both"), default="both")
    parser.add_argument("--setting-candidates", type=int, default=8)
    parser.add_argument("--update-candidates", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=40960)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
