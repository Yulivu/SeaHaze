#!/usr/bin/env python3
"""Generate and validate ambiguous update placeholders with local vLLM."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider
from seahaze.reset.updates import (
    PLACEHOLDER_RE,
    replace_placeholder,
    retry_update_prompt,
    update_failure_reason,
    update_prompt,
    validate_update,
)


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _generation_key(item: dict) -> str:
    return str(item.get("history_id") or item["base_id"])


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    items = _read_jsonl(args.items)
    representatives = {}
    for item in items:
        for message in item.get("messages", []):
            for placeholder in PLACEHOLDER_RE.findall(str(message.get("content", ""))):
                representatives.setdefault((_generation_key(item), placeholder), item)
    resolved = {}
    failures = Counter()
    failure_reasons = Counter()
    last_reason = {}
    provider = None
    for round_index in range(args.max_attempts):
        pending = [key for key in representatives if key not in resolved]
        if not pending:
            break
        if provider is None:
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
        jobs = []
        for key in pending:
            prompt = update_prompt(representatives[key])
            if key in last_reason:
                prompt = retry_update_prompt(prompt, last_reason[key])
            jobs.append(
                {
                    "base_id": representatives[key]["base_id"],
                    "generation_key": key[0],
                    "placeholder": key[1],
                    "messages": prompt,
                }
            )
        results = provider.generate(jobs, max_new_tokens=80, seed=args.seed + round_index)
        for job, result in zip(jobs, results, strict=True):
            key = (job["generation_key"], job["placeholder"])
            validation = validate_update(representatives[key], result.text.strip())
            if validation["valid"]:
                resolved[key] = result.text.strip()
                last_reason.pop(key, None)
            else:
                failures[f"round_{round_index + 1}"] += 1
                last_reason[key] = update_failure_reason(validation)
                failure_reasons[last_reason[key]] += 1
    output = []
    dropped = Counter()
    for item in items:
        copied = dict(item)
        messages = [dict(message) for message in item["messages"]]
        missing = False
        for placeholder in sorted(
            {
                placeholder
                for message in messages
                for placeholder in PLACEHOLDER_RE.findall(str(message.get("content", "")))
            }
        ):
            text = resolved.get((_generation_key(item), placeholder))
            if text is None:
                missing = True
                break
            messages = replace_placeholder(messages, placeholder, text)
        if missing:
            dropped[item.get("operation", "unknown")] += 1
            continue
        copied["messages"] = messages
        copied.setdefault("generation", {})["needed"] = False
        output.append(copied)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = args.out / "reset_items_generated_private.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for item in output:
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "input_items": len(items),
        "output_items": len(output),
        "placeholders": len(representatives),
        "resolved_placeholders": len(resolved),
        "failed_validation_attempts": dict(failures),
        "failed_validation_reasons": dict(failure_reasons),
        "dropped_items": dict(dropped),
        "max_attempts": args.max_attempts,
    }
    (args.out / "s4_update_generation_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--max-attempts", type=int, default=10)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
