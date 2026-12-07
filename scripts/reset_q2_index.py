#!/usr/bin/env python3
"""Q2 incremental setting-index construction with a local vLLM model."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _parse(text: str):
    stripped = text.strip()
    stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
    stripped = re.sub(r"\s*```$", "", stripped)
    start, end = stripped.find("{"), stripped.rfind("}")
    if start < 0 or end < start:
        raise ValueError("index output has no JSON object")
    value = json.loads(stripped[start : end + 1])
    action = str(value.get("action", ""))
    if action not in {"add", "update", "delete", "none"}:
        raise ValueError("invalid index action")
    target_id = value.get("target_id")
    if target_id is not None:
        target_id = int(target_id)
    entry = value.get("entry")
    if action in {"add", "update"} and not isinstance(entry, str):
        raise ValueError("add/update requires entry text")
    return action, target_id, entry


def _index_prompt(item, state, message_index, message):
    ledger = [
        {
            "id": row["id"],
            "source_message_index": row["source_message_index"],
            "entry": row["entry"],
        }
        for row in state["ledger"]
    ]
    return [
        {
            "role": "system",
            "content": (
                "Maintain a numbered standing-setting index. Return one JSON object only: "
                '{"action":"add|update|delete|none","target_id":null_or_integer,'
                '"entry":"short setting text for add/update"}. '
                "update/delete must point to an existing id. Ignore plot directions and one-turn requests."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Current index:\n{json.dumps(ledger, ensure_ascii=False)}\n\n"
                f"New user message (source message index {message_index}):\n{message}"
            ),
        },
    ]


def _truth_pairs(item):
    pairs = set()
    for event in item.get("event_positions", []):
        setting = event.get("setting_message_index")
        update = event.get("update_message_index")
        if setting is not None and update is not None:
            pairs.add((int(setting), int(update)))
    return pairs


def _d1_pairs(item, detections):
    return {
        (int(row["target_index"]), int(row["update_index"]))
        for row in detections.get(item["item_id"], [])
    }


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    items = _read_jsonl(args.items)
    detections = {
        row["item_id"]: row.get("detections_private", [])
        for row in _read_jsonl(args.detections)
    }
    histories = {}
    for item in items:
        messages = [
            (index, str(message.get("content", "")))
            for index, message in enumerate(item["messages"][:-1])
            if message.get("role") == "user"
        ]
        histories[item["item_id"]] = messages
    states = {
        item["item_id"]: {
            "ledger": [],
            "next_id": 0,
            "next_message": 0,
            "calls": 0,
            "failures": 0,
            "pairs": [],
        }
        for item in items
    }
    provider = VLLMTextProvider(
        LocalRuntimeConfig(
            model_path=str(args.model),
            tokenizer_path=str(args.tokenizer) if args.tokenizer else None,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            chat_template_kwargs={"enable_thinking": False} if args.disable_thinking else None,
        )
    )
    by_id = {item["item_id"]: item for item in items}
    while True:
        active = [
            item_id
            for item_id, state in states.items()
            if state["next_message"] < len(histories[item_id])
        ]
        if not active:
            break
        jobs = []
        for item_id in active:
            state = states[item_id]
            message_index, message = histories[item_id][state["next_message"]]
            jobs.append(
                {
                    "item_id": item_id,
                    "message_index": message_index,
                    "messages": _index_prompt(by_id[item_id], state, message_index, message),
                }
            )
        results = provider.generate(jobs, max_new_tokens=160)
        for job, result in zip(jobs, results, strict=True):
            item_id = job["item_id"]
            state = states[item_id]
            message_index = int(job["message_index"])
            state["calls"] += 1
            try:
                action, target_id, entry = _parse(result.text)
            except (ValueError, TypeError, json.JSONDecodeError):
                state["failures"] += 1
                state["next_message"] += 1
                continue
            if action == "add":
                row = {
                    "id": state["next_id"],
                    "source_message_index": message_index,
                    "entry": entry,
                }
                state["ledger"].append(row)
                state["next_id"] += 1
            elif action in {"update", "delete"}:
                target = next((row for row in state["ledger"] if row["id"] == target_id), None)
                if target is None:
                    state["failures"] += 1
                else:
                    state["pairs"].append((int(target["source_message_index"]), message_index))
                    if action == "update":
                        target["entry"] = entry
                    else:
                        state["ledger"].remove(target)
            state["next_message"] += 1
        if args.progress and sum(state["calls"] for state in states.values()) % 1000 < len(active):
            print(
                json.dumps(
                    {
                        "phase": "Q2_index",
                        "calls": sum(state["calls"] for state in states.values()),
                        "total_messages": sum(len(value) for value in histories.values()),
                    }
                ),
                flush=True,
            )
    rows = []
    for item in items:
        state = states[item["item_id"]]
        truth = _truth_pairs(item)
        q2 = set(state["pairs"])
        d1 = _d1_pairs(item, detections)
        rows.append(
            {
                "item_id": item["item_id"],
                "base_id": item["base_id"],
                "operation": item["operation"],
                "ambiguity": item["ambiguity"],
                "reset_type": item["reset_type"],
                "pairs_private": sorted(q2),
                "truth_pairs_private": sorted(truth),
                "d1_pairs_private": sorted(d1),
                "final_ledger_private": state["ledger"],
                "calls": state["calls"],
                "failures": state["failures"],
            }
        )
    changed = [row for row in rows if row["operation"] in {"revoke", "revise"}]
    d1_rows = [row for row in rows if row["item_id"] in detections]
    d1_changed = [row for row in d1_rows if row["operation"] in {"revoke", "revise"}]

    def recall(pairs, selected):
        correct = sum(
            len(set(row["truth_pairs_private"]) & set(row[pairs]))
            for row in selected
        )
        total = sum(len(row["truth_pairs_private"]) for row in selected)
        return correct / total if total else None

    def precision(pairs, selected):
        correct = 0
        total = 0
        for row in selected:
            predicted = set(row[pairs])
            truth = set(row["truth_pairs_private"])
            correct += len(predicted & truth)
            total += len(predicted)
        return correct / total if total else None

    report = {
        "items": len(items),
        "changed_items": len(changed),
        "calls": sum(row["calls"] for row in rows),
        "failures": sum(row["failures"] for row in rows),
        "setting_index": {
            "changed_exact_recall": recall("pairs_private", changed),
            "pair_precision": precision("pairs_private", rows),
            "items_with_any_pair": sum(bool(row["pairs_private"]) for row in rows),
            "mention_false_items": sum(
                bool(row["pairs_private"]) for row in rows if row["operation"] == "mention"
            ),
            "mention_false_rate": (
                sum(bool(row["pairs_private"]) for row in rows if row["operation"] == "mention")
                / max(1, sum(row["operation"] == "mention" for row in rows))
            ),
            "keep_false_items": sum(
                bool(row["pairs_private"]) for row in rows if row["operation"] == "keep"
            ),
            "keep_false_rate": (
                sum(bool(row["pairs_private"]) for row in rows if row["operation"] == "keep")
                / max(1, sum(row["operation"] == "keep" for row in rows))
            ),
        },
        "d1": {
            "available_items": len(d1_rows),
            "available_changed_items": len(d1_changed),
            "changed_exact_recall": recall("d1_pairs_private", d1_changed),
            "pair_precision": precision("d1_pairs_private", d1_rows),
            "items_with_any_pair": sum(bool(row["d1_pairs_private"]) for row in d1_rows),
            "mention_false_items": sum(
                bool(row["d1_pairs_private"]) for row in d1_rows if row["operation"] == "mention"
            ),
            "mention_false_rate": (
                sum(bool(row["d1_pairs_private"]) for row in d1_rows if row["operation"] == "mention")
                / max(1, sum(row["operation"] == "mention" for row in d1_rows))
            ),
            "keep_false_items": sum(
                bool(row["d1_pairs_private"]) for row in d1_rows if row["operation"] == "keep"
            ),
            "keep_false_rate": (
                sum(bool(row["d1_pairs_private"]) for row in d1_rows if row["operation"] == "keep")
                / max(1, sum(row["operation"] == "keep" for row in d1_rows))
            ),
        },
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "index_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    (args.out / "q2_index_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.35)
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
