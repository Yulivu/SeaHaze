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
    max_num_seqs: int | None = None
    chat_template_kwargs: dict[str, Any] | None = None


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
        if config.max_num_seqs is not None:
            kwargs["max_num_seqs"] = config.max_num_seqs
        self.llm = LLM(**kwargs)
        self.SamplingParams = SamplingParams

    def prompts(self, jobs: Iterable[dict[str, Any]]) -> list[str]:
        output = []
        for job in jobs:
            kwargs = dict(self.config.chat_template_kwargs or {})
            output.append(
                self.tokenizer.apply_chat_template(
                    job["messages"],
                    tokenize=False,
                    add_generation_prompt=True,
                    **kwargs,
                )
            )
        return output

    def generate(
        self,
        jobs: list[dict[str, Any]],
        *,
        max_new_tokens: int = 64,
        seed: int | None = None,
        temperature: float = 0,
    ) -> list[APIResult]:
        if not 0 <= temperature <= 2:
            raise ValueError("generation temperature must be between 0 and 2")
        kwargs = {"temperature": temperature, "max_tokens": max_new_tokens}
        if seed is not None:
            kwargs["seed"] = seed
        if any("sampling_seed" in job for job in jobs):
            if any(type(job.get("sampling_seed")) is not int or not 0 <= job["sampling_seed"] < 2**31
                   for job in jobs):
                raise ValueError("every job must have a valid sampling_seed")
            params = [self.SamplingParams(**{**kwargs, "seed": job["sampling_seed"]}) for job in jobs]
        else:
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

    def first_token_choice_scores(
        self,
        jobs: list[dict[str, Any]],
        *,
        positive_ids: set[int],
        negative_ids: set[int],
    ) -> list[dict[str, Any]]:
        if not positive_ids or not negative_ids or positive_ids & negative_ids:
            raise ValueError("positive and negative token classes must be non-empty and disjoint")
        params = self.SamplingParams(
            max_tokens=1,
            temperature=0,
            logprob_token_ids=sorted(positive_ids | negative_ids),
        )
        outputs = self.llm.generate(self.prompts(jobs), params)
        rows = []
        for job, output in zip(jobs, outputs, strict=True):
            completion = output.outputs[0]
            token_id = int(completion.token_ids[0])
            logprobs = completion.logprobs[0] if completion.logprobs else {}
            values = {}
            for candidate_id, candidate in logprobs.items():
                values[int(candidate_id)] = float(
                    candidate.logprob if hasattr(candidate, "logprob") else candidate
                )
            if not positive_ids & values.keys() or not negative_ids & values.keys():
                raise RuntimeError("the first-token logprobs do not include both yes and no classes")
            positive = max(values[value] for value in positive_ids if value in values)
            negative = max(values[value] for value in negative_ids if value in values)
            rows.append(
                {
                    "item_id": job["item_id"],
                    "base_id": job.get("base_id"),
                    "operation": job.get("operation"),
                    "score": positive - negative,
                    "label": "yes" if positive > negative else "no",
                    "generated_token_id": token_id,
                }
            )
        return rows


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
