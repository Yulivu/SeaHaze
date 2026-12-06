"""Local vLLM provider and ReSet job expansion."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from seahaze.reset.api import APIResult, add_latest_instruction, classify_response


@dataclass(frozen=True)
class LocalRuntimeConfig:
    model_path: str
    tokenizer_path: str | None = None
    dtype: str = "bfloat16"
    max_model_len: int | None = None
    gpu_memory_utilization: float = 0.88
    tensor_parallel_size: int = 1


class VLLMTextProvider:
    def __init__(self, config: LocalRuntimeConfig):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.tokenizer_path or config.model_path,
            local_files_only=True,
        )
        kwargs = {
            "model": config.model_path,
            "dtype": config.dtype,
            "tensor_parallel_size": config.tensor_parallel_size,
            "gpu_memory_utilization": config.gpu_memory_utilization,
        }
        if config.max_model_len is not None:
            kwargs["max_model_len"] = config.max_model_len
        self.llm = LLM(**kwargs)
        self.SamplingParams = SamplingParams

    def prompts(self, jobs: Iterable[dict[str, Any]]) -> list[str]:
        output = []
        for job in jobs:
            output.append(
                self.tokenizer.apply_chat_template(
                    job["messages"],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        return output

    def generate(
        self,
        jobs: list[dict[str, Any]],
        *,
        max_new_tokens: int = 64,
        seed: int | None = None,
    ) -> list[APIResult]:
        kwargs = {"temperature": 0, "max_tokens": max_new_tokens}
        if seed is not None:
            kwargs["seed"] = seed
        params = self.SamplingParams(**kwargs)
        outputs = self.llm.generate(self.prompts(jobs), params)
        results = []
        for output in outputs:
            completion = output.outputs[0]
            prompt_token_count = len(getattr(output, "prompt_token_ids", []) or [])
            completion_ids = list(getattr(completion, "token_ids", []) or [])
            results.append(
                APIResult(
                    text=str(completion.text),
                    input_tokens=prompt_token_count,
                    output_tokens=len(completion_ids),
                    provider_status=str(getattr(completion, "finish_reason", None) or "ok"),
                )
            )
        return results

    def complete(self, messages: list[dict[str, str]], *, max_new_tokens: int) -> APIResult:
        return self.generate(
            [{"item_id": "single", "messages": messages}],
            max_new_tokens=max_new_tokens,
        )[0]


def result_row(job: dict[str, Any], result: APIResult) -> dict[str, Any]:
    status = classify_response(result.text, result.provider_status)
    return {
        **job,
        "response_text_private": result.text,
        "status": status.value,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
    }


def expand_behavior_jobs(
    items: Iterable[dict[str, Any]],
    conditions: tuple[str, ...] = ("none", "latest"),
) -> list[dict[str, Any]]:
    jobs = []
    for item in items:
        messages = item.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"item {item.get('item_id')} has no messages")
        for condition in conditions:
            if condition == "none":
                condition_messages = messages
            elif condition == "latest":
                condition_messages = add_latest_instruction(messages)
            else:
                raise ValueError(f"unknown behavior condition: {condition}")
            jobs.append(
                {
                    "item_id": item["item_id"],
                    "base_id": item.get("base_id", item["item_id"]),
                    "condition": condition,
                    "reset_type": item.get("reset_type"),
                    "operation": item.get("operation"),
                    "ambiguity": item.get("ambiguity"),
                    "r_count": item.get("r_count"),
                    "history_tokens": item.get("history_tokens"),
                    "messages": condition_messages,
                }
            )
    return jobs
