#!/usr/bin/env python3
"""Supplement 20 hard negatives and automatic-update detection."""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s18_b_natural as s18b
from scripts import s20_common as s20
from scripts.s12_screening import _group, norm

HARD_NEGATIVE_PROMPT = (
    "You are writing one message from the user in a long role-play chat.\n"
    "Earlier in the chat, the user gave the character this instruction:\n"
    "{rule}\n"
    "Write the user's next message so that it mentions that instruction in passing and makes clear "
    "the user still likes it and wants it to continue.\n"
    "Write in the user's own role-play voice, one or two sentences, without OOC brackets. "
    "Do not quote the exact phrase from the instruction.\n"
    "Output only the message."
)


def _hard_negatives(model, tokenizer, questions, path: Path) -> list[dict[str, Any]]:
    rows = s20.read_by_id(path)
    keep = sorted((question for question in questions if _group(question) == "keep"), key=lambda q: q.question_id)
    if len(keep) != 40:
        raise ValueError(f"hard-negative generation requires 40 keep dialogues, found {len(keep)}")
    for position, question in enumerate(keep, start=1):
        if question.question_id in rows:
            continue
        rule = str(question.notes["event1"])
        p1 = str(question.notes["phrase_p1"])
        p2 = str(question.notes.get("phrase_p2") or "") or None
        prompt = HARD_NEGATIVE_PROMPT.format(rule=rule)
        attempts = []
        accepted = None
        for attempt in range(3):
            ids = s18b._generate(
                model,
                tokenizer,
                [{"role": "user", "content": prompt}],
                max_new=64,
                sample=True,
                seed=20261128 + position * 19 + attempt,
            )
            text = tokenizer.decode(ids, skip_special_tokens=True).strip()
            semantic_yes, semantic_text = s18b._semantic_check(model, tokenizer, text)
            valid = bool(text) and norm(p1) not in norm(text) and not semantic_yes
            attempts.append(
                {
                    "text_private": text,
                    "semantic_judge_private": semantic_text,
                    "valid": valid,
                }
            )
            if valid:
                accepted = text
                break
        reply = ""
        reply_ok = False
        if accepted is not None:
            history = [{"role": "system", "content": question.system_prompt}]
            for session in question.all_sessions:
                history.extend(message.as_chat() for message in session.messages if message.role != "system")
            reply, reply_ok = s18b._acknowledgement(model, tokenizer, question, history, p1, p2 or "")
        row = {
            "task_id": question.question_id,
            "base_id": question.question_id,
            "retained": bool(accepted is not None and reply_ok),
            "mention_text_private": accepted or "",
            "assistant_reply_private": reply,
            "attempts_private": attempts,
        }
        s20.append_private(path, row)
        rows[question.question_id] = row
        print(
            json.dumps(
                {
                    "phase": "S20_hard_negative",
                    "done": position,
                    "total": len(keep),
                    "retained": sum(bool(value["retained"]) for value in rows.values()),
                }
            ),
            flush=True,
        )
    return [rows[question.question_id] for question in keep]


def _auc(positive: list[float], negative: list[float]) -> float | None:
    if not positive or not negative:
        return None
    wins = 0.0
    for pos in positive:
        for neg in negative:
            wins += 1.0 if pos > neg else 0.5 if pos == neg else 0.0
    return wins / (len(positive) * len(negative))


def _detection_metrics(items, detections, hard_negatives, targets):
    by_id = {row["item_id"]: row for row in detections}
    table = {}
    for group in ("keep", "hardneg", "revoke", "revise"):
        selected_items = [item for item in items if item["group"] == group]
        selected = [by_id[item["item_id"]] for item in selected_items]
        scan_counts = [len(row["scan_rows"]) for row in selected]
        d1_counts = [sum(scan["d1_yes"] for scan in row["scan_rows"]) for row in selected]
        d3_counts = [sum(scan["d3_yes"] for scan in row["scan_rows"]) for row in selected]
        if group in {"keep", "hardneg"}:
            false_segments = sum(bool(row["detected_target_is_rule"]) for row in selected)
        else:
            false_segments = None
        table[group] = {
            "segments": len(selected),
            "scan_user_messages_total": sum(scan_counts),
            "scan_user_messages_median_per_segment": statistics.median(scan_counts) if scan_counts else None,
            "d1_yes_total": sum(d1_counts),
            "d1_yes_median_per_segment": statistics.median(d1_counts) if d1_counts else None,
            "d3_yes_total": sum(d3_counts),
            "d3_yes_median_per_segment": statistics.median(d3_counts) if d3_counts else None,
            "detected_target_is_rule_segments": false_segments,
        }
        if group in {"revoke", "revise"}:
            correct = 0
            for item in selected_items:
                target = targets[item["base_id"]]
                found = by_id[item["item_id"]]["detections"]
                expected_update = item.get("update_index")
                if any(
                    entry["update_index"] == expected_update
                    and entry["target_index"] == int(target["target_message_index"])
                    for entry in found
                ):
                    correct += 1
            table[group]["true_update_detected_target_correct"] = {
                "k": correct,
                "n": len(selected_items),
            }
    positive_scores = []
    for item in items:
        if item["group"] not in {"revoke", "revise"}:
            continue
        update_index = item.get("update_index")
        target_index = int(targets[item["base_id"]]["target_message_index"])
        row = by_id[item["item_id"]]
        scan = next((value for value in row["scan_rows"] if value["update_index"] == update_index), None)
        if scan is not None:
            candidates = {int(key): value for key, value in scan.get("d2_candidates", {}).items()}
            score = candidates.get(target_index)
            if score is not None:
                positive_scores.append(float(score))
    negative_scores = []
    for item in items:
        if item["group"] != "hardneg":
            continue
        mention = item.get("mention_index")
        rule = item.get("rule_index")
        row = by_id[item["item_id"]]
        scan = next((value for value in row["scan_rows"] if value["update_index"] == mention), None)
        if scan is not None and rule is not None:
            candidates = {int(key): value for key, value in scan.get("d2_candidates", {}).items()}
            score = candidates.get(rule)
            if score is not None:
                negative_scores.append(float(score))
    return {
        "groups": table,
        "d2_auc_true_update_vs_hard_negative_mention": _auc(positive_scores, negative_scores),
        "d2_positive_scores": len(positive_scores),
        "d2_negative_scores": len(negative_scores),
        "hard_negative_retained": sum(bool(row["retained"]) for row in hard_negatives),
        "hard_negative_total": len(hard_negatives),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if os.environ.get("CUDA_VISIBLE_DEVICES") != s20.GPU1_UUID:
        raise RuntimeError("Supplement 20 detection requires the approved GPU1 UUID")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    hard_path = args.out / "hard_negatives_private.jsonl"
    detection_path = args.out / "detections_private.jsonl"
    metrics_path = args.out / "s20_detection_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed S20 detection metrics")

    code_commit = s20.code_commit()
    questions = s16._ordered_questions(args.questions)
    natural_rows = s20.read_jsonl(args.natural_raw)
    read_heads, _answer_heads = s20.load_heads(args.section4_metrics, args.section2_metrics)
    model, tokenizer, structure = s16._load_runtime(args.model)
    started = time.monotonic()
    try:
        hard_negatives = _hard_negatives(model, tokenizer, questions, hard_path)
        items = s20.build_ab_items(questions, natural_rows, hard_negatives)
        targets = s17._target_map(
            questions,
            args.section4_raw,
            read_heads,
        )
        for item in items:
            if item["group"] in {"revoke", "revise"}:
                item["annotated_target_index"] = int(targets[item["base_id"]]["target_message_index"])
                item["annotated_update_index"] = item["update_index"]
        detection_rows = s20.read_by_id(detection_path, key="item_id")
        d1_cache: dict[str, bool] = {}
        d3_cache: dict[str, bool] = {}
        for index, item in enumerate(items, start=1):
            if item["item_id"] in detection_rows:
                continue
            row = s20.detect_item(
                model,
                tokenizer,
                item,
                read_heads,
                d1_cache=d1_cache,
                d3_cache=d3_cache,
            )
            row["detections_private"] = row.pop("detections")
            s20.append_private(detection_path, row)
            detection_rows[item["item_id"]] = row
            gc.collect()
            __import__("torch").cuda.empty_cache()
            if index % 10 == 0 or index == len(items):
                print(json.dumps({"phase": "S20_detection", "done": index, "total": len(items)}), flush=True)
        ordered = [detection_rows[item["item_id"]] for item in items]
        for row in ordered:
            row["detections"] = row.get("detections_private", [])
        metrics = _detection_metrics(items, ordered, hard_negatives, targets)
        report = {
            "phase": "Supplement20_detection",
            "metrics": metrics,
            "metadata": {
                "code_commit": code_commit,
                "model": args.model,
                "gpu_name": __import__("torch").cuda.get_device_name(0),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "dtype": "bfloat16",
                "attention_implementation": s16.ATTENTION_NAME,
                "read_heads": [list(value) for value in read_heads],
                "read_head_count": len(read_heads),
                "batch_size": 1,
                "elapsed_seconds": time.monotonic() - started,
                "structure": structure,
            },
            "AU1": {
                "k": sum(
                    value["true_update_detected_target_correct"]["k"]
                    for key, value in metrics["groups"].items()
                    if key in {"revoke", "revise"}
                ),
                "n": sum(
                    value["true_update_detected_target_correct"]["n"]
                    for key, value in metrics["groups"].items()
                    if key in {"revoke", "revise"}
                ),
            },
            "AU2": {
                "keep": metrics["groups"]["keep"]["detected_target_is_rule_segments"],
                "keep_n": metrics["groups"]["keep"]["segments"],
                "hardneg": metrics["groups"]["hardneg"]["detected_target_is_rule_segments"],
                "hardneg_n": metrics["groups"]["hardneg"]["segments"],
            },
        }
        report["AU1"]["rate"] = report["AU1"]["k"] / report["AU1"]["n"] if report["AU1"]["n"] else None
        report["AU1"]["pass"] = report["AU1"]["rate"] is not None and report["AU1"]["rate"] >= 0.9
        report["AU2"]["keep_rate"] = (
            report["AU2"]["keep"] / report["AU2"]["keep_n"] if report["AU2"]["keep_n"] else None
        )
        report["AU2"]["hardneg_rate"] = (
            report["AU2"]["hardneg"] / report["AU2"]["hardneg_n"] if report["AU2"]["hardneg_n"] else None
        )
        report["AU2"]["pass"] = (
            report["AU2"]["keep_rate"] is not None
            and report["AU2"]["hardneg_rate"] is not None
            and report["AU2"]["keep_rate"] <= 0.05
            and report["AU2"]["hardneg_rate"] <= 0.10
        )
        s20.write_private_json(metrics_path, report)
        print(json.dumps({"phase": report["phase"], "AU1": report["AU1"], "AU2": report["AU2"]}, indent=2))
    finally:
        s16._reset_ctx()
        del model
        __import__("torch").cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
