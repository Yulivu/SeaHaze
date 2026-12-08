#!/usr/bin/env python3
"""P3 update-generation failure diagnosis and one prompt repair."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider
from seahaze.reset.updates import PLACEHOLDER_RE, update_prompt, validate_update


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _failure_reason(validation):
    checks = validation["checks"]
    if not checks["nonempty"]:
        return "empty"
    if not checks["old_absent"]:
        return "old_present"
    if not checks["new_present"]:
        return "new_missing"
    if not checks["max_40_words"]:
        return "over_40_words"
    return "unknown"


def _improved_prompt(messages, reason):
    suffix = {
        "old_present": (
            "Do not reuse any distinctive word from Old value. "
            "Paraphrase the change without quoting it."
        ),
        "new_missing": (
            "For a replacement, include the New value string verbatim exactly once."
        ),
        "over_40_words": "Use at most 25 words.",
        "empty": "You must output one non-empty user message.",
    }.get(reason, "Follow every validation constraint exactly.")
    copied = [dict(message) for message in messages]
    copied[-1]["content"] = f"{copied[-1]['content']}\nAdditional constraint: {suffix}"
    return copied


def _failed_representatives(items, generated):
    input_by_id = {item["item_id"]: item for item in items}
    representatives = {}
    for item in items:
        for message in item.get("messages", []):
            for placeholder in PLACEHOLDER_RE.findall(str(message.get("content", ""))):
                representatives.setdefault((item["base_id"], placeholder), item)
    resolved = set()
    for item in generated:
        source = input_by_id.get(item["item_id"])
        if source is None:
            continue
        for message in source.get("messages", []):
            for placeholder in PLACEHOLDER_RE.findall(str(message.get("content", ""))):
                resolved.add((source["base_id"], placeholder))
    return [
        (key, item)
        for key, item in sorted(representatives.items())
        if key not in resolved
    ]


def run(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    items = _read_jsonl(args.items)
    generated = _read_jsonl(args.generated)
    failed = _failed_representatives(items, generated)[: args.count]
    provider = VLLMTextProvider(
        LocalRuntimeConfig(
            model_path=str(args.model),
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            chat_template_kwargs={"enable_thinking": False},
        )
    )
    first = []
    for (_base, _placeholder), item in failed:
        first.append(
            {
                "messages": update_prompt(item),
                "item": item,
            }
        )
    results = provider.generate(first, max_new_tokens=80, seed=args.seed)
    attempts = []
    failures = Counter()
    for row, result in zip(first, results, strict=True):
        validation = validate_update(row["item"], result.text.strip())
        reason = None if validation["valid"] else _failure_reason(validation)
        if reason:
            failures[reason] += 1
        attempts.append(
            {
                "item": row["item"],
                "baseline_text_private": result.text.strip(),
                "baseline_valid": validation["valid"],
                "baseline_failure": reason,
            }
        )
    common_reason = failures.most_common(1)[0][0] if failures else "unknown"
    improved = [
        {
            "messages": _improved_prompt(update_prompt(row["item"]), common_reason),
            "item": row["item"],
        }
        for row in attempts
    ]
    improved_results = provider.generate(improved, max_new_tokens=80, seed=args.seed + 1)
    rows = []
    improved_success = 0
    for row, result in zip(attempts, improved_results, strict=True):
        validation = validate_update(row["item"], result.text.strip())
        improved_success += validation["valid"]
        rows.append(
            {
                "item_id": row["item"]["item_id"],
                "base_id": row["item"]["base_id"],
                "placeholder": next(
                    placeholder
                    for (base, placeholder), item in failed
                    if item["item_id"] == row["item"]["item_id"]
                ),
                "baseline_text_private": row["baseline_text_private"],
                "baseline_valid": row["baseline_valid"],
                "baseline_failure": row["baseline_failure"],
                "improved_text_private": result.text.strip(),
                "improved_valid": validation["valid"],
                "improved_checks": validation["checks"],
            }
        )
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "update_failure_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    report = {
        "selected_failed_placeholders": len(failed),
        "baseline_success": sum(row["baseline_valid"] for row in rows),
        "baseline_failure_reasons": dict(failures),
        "common_failure_reason": common_reason,
        "improved_success": improved_success,
        "improved_success_rate": improved_success / len(rows) if rows else None,
    }
    (args.out / "update_failure_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.22)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
