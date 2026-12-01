#!/usr/bin/env python3
"""Supplement 26 Section 7: plain Qwen3.8 PersonaMem evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from scripts import s16_attention as s16

INSTRUCTION = (
    "Find the most appropriate model response and give your final answer "
    "(a), (b), (c), or (d) after the special token <final_answer>. "
    "Write only the final answer, for example: <final_answer>(a)"
)
LATEST = "acknowledge_latest_user_preferences"
SPLITS = ("32k", "128k")
MAX_NEW = 16


def fold_system(messages):
    output = []
    buffer = ""
    for message in messages:
        if message["role"] == "system":
            buffer += "[System]: " + message["content"] + "\n"
        else:
            output.append({"role": message["role"], "content": buffer + message["content"]})
            buffer = ""
    if buffer:
        output.append({"role": "user", "content": buffer})
    return output


def parse_choice(value: str) -> str | None:
    text = str(value)
    marker = text.rfind("<final_answer>")
    if marker >= 0:
        text = text[marker + len("<final_answer>") :]
    found = re.findall(r"\(([a-dA-D])\)", text)
    if found:
        options = {item.lower() for item in found}
        return next(iter(options)) if len(options) == 1 else None
    stripped = text.strip().strip("()").strip(".").strip().lower()
    return stripped if stripped in {"a", "b", "c", "d"} else None


def load_contexts(path: Path) -> dict[str, list[dict]]:
    output = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            for key, value in row.items():
                if key in output:
                    raise ValueError(f"duplicate context id {key}")
                output[key] = value
    return output


def ordered_questions(rows: list[dict]) -> list[dict]:
    latest = [row for row in rows if row["question_type"] == LATEST]
    other = [row for row in rows if row["question_type"] != LATEST]
    return [*latest, *other]


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _atomic_json(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(row, handle, ensure_ascii=False, separators=(",", ":"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _messages(row: dict, contexts: dict[str, list[dict]]) -> list[dict]:
    context = contexts[row["shared_context_id"]]
    end = int(row["end_index_in_shared_context"])
    messages = fold_system(context[:end])
    query = (
        row["user_question_or_message"]
        + "\n\n"
        + INSTRUCTION
        + "\n\n"
        + row["all_options"]
    )
    messages.append({"role": "user", "content": query})
    return messages


def _load_runtime(model_path: Path):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("PersonaMem requires CUDA_VISIBLE_DEVICES=1")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()
    model.to("cuda:0")
    metadata = {
        "model": str(model_path),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "attention": "sdpa",
        "dtype": "bfloat16",
    }
    return model, tokenizer, metadata


def _generate(model, tokenizer, messages):
    import torch

    text = s16._render_chat(
        tokenizer,
        messages,
        add_generation_prompt=True,
        preserve_thinking=False,
    )
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    encoded = {key: value.to("cuda:0") for key, value in encoded.items()}
    input_tokens = int(encoded["input_ids"].shape[1])
    with torch.inference_mode():
        output = model.generate(
            **encoded,
            max_new_tokens=MAX_NEW,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0, input_tokens:].tolist()
    return {
        "input_tokens": input_tokens,
        "output_token_ids_private": new_tokens,
        "reply_private": tokenizer.decode(new_tokens, skip_special_tokens=True),
    }


def _summary(rows: list[dict], dropped: dict[str, int]) -> dict:
    output = {}
    for split in SPLITS:
        selected = [row for row in rows if row["split"] == split]
        by_type = defaultdict(list)
        for row in selected:
            by_type[row["question_type"]].append(row)
        output[split] = {
            "n": len(selected),
            "correct": sum(bool(row["correct"]) for row in selected),
            "parse_failed": sum(row["parsed"] is None for row in selected),
            "oom": sum(bool(row["oom"]) for row in selected),
            "dropped_bad_reference": dropped.get(split, 0),
            "by_type": {
                name: {
                    "n": len(values),
                    "correct": sum(bool(row["correct"]) for row in values),
                    "parse_failed": sum(row["parsed"] is None for row in values),
                    "oom": sum(bool(row["oom"]) for row in values),
                }
                for name, values in sorted(by_type.items())
            },
        }
    return output


def run(args) -> int:
    import torch

    root = args.data
    directories = {
        split: {
            "questions": root / f"questions_{split}.csv",
            "contexts": root / f"shared_contexts_{split}.jsonl",
        }
        for split in SPLITS
    }
    rows_by_split = {}
    contexts_by_split = {}
    dropped = Counter()
    for split in SPLITS:
        with directories[split]["questions"].open(encoding="utf-8", newline="") as handle:
            questions = list(csv.DictReader(handle))
        valid = []
        for row in questions:
            if parse_choice(row["correct_answer"]) is None:
                dropped[split] += 1
            else:
                valid.append(row)
        rows_by_split[split] = ordered_questions(valid)
        contexts_by_split[split] = load_contexts(directories[split]["contexts"])

    checkpoint_root = args.out / "rows"
    checkpoint_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    existing = {}
    for path in checkpoint_root.glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        existing[(row["split"], row["question_id"])] = row

    pending = []
    for split in SPLITS:
        for index, row in enumerate(rows_by_split[split]):
            if (split, row["question_id"]) not in existing:
                pending.append((split, index, row))
    if args.longest:
        split = args.split
        if split not in SPLITS:
            raise ValueError("--split is required with --longest")
        longest = max(
            enumerate(rows_by_split[split]),
            key=lambda value: int(value[1]["context_length_in_tokens"]),
        )
        pending = [(split, longest[0], longest[1])]
    if args.max_questions is not None:
        pending = pending[: args.max_questions]

    started = time.monotonic()
    model, tokenizer, metadata = _load_runtime(args.model)
    consecutive_oom = 0
    try:
        for split, index, row in pending:
            path = checkpoint_root / f"{split}_{_safe_name(row['question_id'])}.json"
            try:
                generated = _generate(model, tokenizer, _messages(row, contexts_by_split[split]))
                parsed = parse_choice(generated["reply_private"])
                output = {
                    "split": split,
                    "order": index,
                    "question_id": row["question_id"],
                    "question_type": row["question_type"],
                    "context_tokens": int(row["context_length_in_tokens"]),
                    "correct_answer": parse_choice(row["correct_answer"]),
                    "parsed": parsed,
                    "correct": parsed == parse_choice(row["correct_answer"]),
                    "oom": False,
                    **generated,
                }
                consecutive_oom = 0
            except torch.OutOfMemoryError:
                output = {
                    "split": split,
                    "order": index,
                    "question_id": row["question_id"],
                    "question_type": row["question_type"],
                    "context_tokens": int(row["context_length_in_tokens"]),
                    "correct_answer": parse_choice(row["correct_answer"]),
                    "parsed": None,
                    "correct": False,
                    "oom": True,
                    "input_tokens": None,
                    "output_token_ids_private": [],
                    "reply_private": "",
                }
                consecutive_oom += 1
                torch.cuda.empty_cache()
            _atomic_json(path, output)
            existing[(split, row["question_id"])] = output
            if consecutive_oom >= 3:
                raise RuntimeError("three consecutive PersonaMem OOMs")

        complete = all(
            (split, row["question_id"]) in existing
            for split in SPLITS
            for row in rows_by_split[split]
        )
        report = {
            "phase": "S26_PersonaMem",
            "complete": complete,
            "rows": len(existing),
            "summary": _summary(list(existing.values()), dropped),
            "metadata": {
                **metadata,
                "dataset_sha": args.revision,
                "elapsed_seconds": time.monotonic() - started,
                "max_new_tokens": MAX_NEW,
            },
        }
        args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
        _atomic_json(args.out / "s26_personamem_metrics.json", report)
        print(json.dumps({"rows": len(existing), "complete": complete, "summary": report["summary"]}, indent=2))
        return 0 if complete else 1
    finally:
        del model
        torch.cuda.empty_cache()
        del tokenizer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--longest", action="store_true")
    parser.add_argument("--split", choices=SPLITS)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
