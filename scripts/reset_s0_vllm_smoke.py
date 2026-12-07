#!/usr/bin/env python3
"""Run ten real vLLM generations for one S0 model smoke."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

PROMPTS = (
    "Say hello in one short sentence.",
    "Name one color.",
    "Give a one-line weather observation.",
    "Count from one to three.",
    "Describe a quiet room briefly.",
    "Suggest a simple breakfast.",
    "Name one musical instrument.",
    "Write a short friendly greeting.",
    "Describe the sea in one sentence.",
    "Give one short writing tip.",
)


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S0 smoke requires CUDA_VISIBLE_DEVICES=1")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    kwargs = {
        "model": str(args.model),
        "dtype": "bfloat16",
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": args.gpu_memory_utilization,
    }
    if args.max_model_len is not None:
        kwargs["max_model_len"] = args.max_model_len
    llm = LLM(**kwargs)
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in PROMPTS
    ]
    outputs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=32))
    lengths = [len(output.outputs[0].token_ids) for output in outputs]
    nonempty = sum(bool(output.outputs[0].text.strip()) for output in outputs)
    report = {
        "model": str(args.model),
        "prompts": len(outputs),
        "nonempty": nonempty,
        "total_output_tokens": sum(lengths),
        "median_output_tokens": statistics.median(lengths),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if nonempty == len(outputs) else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
