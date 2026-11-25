from __future__ import annotations

from collections.abc import Sequence

import torch
from transformers import DynamicCache

from seahaze.schema import CandidateScore, Message, PreferenceScore


def _chat_prefix(tokenizer, messages: Sequence[Message]) -> str:
    return tokenizer.apply_chat_template(
        [message.as_chat() for message in messages],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def score_candidates(
    model,
    tokenizer,
    messages: Sequence[Message],
    candidates: Sequence[str],
    frame: str = "{c}",
) -> list[CandidateScore]:
    if not candidates:
        raise ValueError("At least one candidate is required")
    prefix = _chat_prefix(tokenizer, messages)
    scores: list[CandidateScore] = []
    for candidate in candidates:
        full = frame.format(c=candidate)
        marker = full.find(candidate)
        if marker < 0:
            raise ValueError("Candidate must occur in its scoring frame")
        head = full[:marker]
        prefix_ids = tokenizer(prefix + head, add_special_tokens=False).input_ids
        candidate_ids = tokenizer(candidate, add_special_tokens=False).input_ids
        if not candidate_ids:
            raise ValueError("Candidate tokenized to an empty sequence")
        ids = torch.tensor([prefix_ids + candidate_ids], device=model.device)
        with torch.inference_mode():
            output = model(ids, logits_to_keep=len(candidate_ids) + 1)
            logits = output.logits[0].float().log_softmax(dim=-1)
        targets = ids[0, len(prefix_ids) :]
        token_logprobs = logits[: len(candidate_ids)].gather(-1, targets[:, None])
        total = float(token_logprobs.sum().item())
        count = int(token_logprobs.numel())
        scores.append(CandidateScore(total, total / count, count))
    return scores


def score_preference(
    model,
    tokenizer,
    messages: Sequence[Message],
    current_answer: str,
    stale_answer: str,
    frame: str | None = None,
) -> PreferenceScore:
    scoring_frame = frame or "{c}"
    scores = score_candidates(
        model,
        tokenizer,
        messages,
        [current_answer, stale_answer],
        scoring_frame,
    )
    current, stale = scores
    return PreferenceScore(current=current, stale=stale, margin=current.sum_logprob - stale.sum_logprob)


def _generation_kwargs(
    tokenizer,
    *,
    max_new_tokens: int,
    temperature: float,
    do_sample: bool | None,
) -> dict[str, object]:
    sampling = (temperature > 0) if do_sample is None else do_sample
    kwargs: dict[str, object] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": sampling,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
    }
    if sampling:
        kwargs["temperature"] = temperature
    return kwargs


def _render_prompt(tokenizer, messages: Sequence[Message]) -> str:
    return tokenizer.apply_chat_template(
        [message.as_chat() for message in messages],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def generate_text(
    model,
    tokenizer,
    messages: Sequence[Message],
    *,
    max_new_tokens: int,
    temperature: float = 0.0,
    do_sample: bool | None = None,
) -> str:
    prompt = _render_prompt(tokenizer, messages)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    kwargs = _generation_kwargs(
        tokenizer,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=do_sample,
    )
    with torch.inference_mode():
        output = model.generate(**inputs, **kwargs)
    new_ids = output[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def generate_texts_shared_prefix(
    model,
    tokenizer,
    prompt_messages: Sequence[Sequence[Message]],
    *,
    max_new_tokens: int | Sequence[int],
    temperature: float = 0.0,
    do_sample: bool | None = None,
) -> list[str]:
    """Generate several prompts while prefilling their common chat prefix once."""
    if not prompt_messages:
        return []
    if isinstance(max_new_tokens, int):
        token_limits = [max_new_tokens] * len(prompt_messages)
    else:
        token_limits = list(max_new_tokens)
        if len(token_limits) != len(prompt_messages):
            raise ValueError("One max_new_tokens value is required per prompt")

    token_rows = [
        tokenizer(_render_prompt(tokenizer, messages), add_special_tokens=False).input_ids
        for messages in prompt_messages
    ]
    common_length = min(len(row) for row in token_rows)
    prefix_length = 0
    while prefix_length < common_length and all(
        row[prefix_length] == token_rows[0][prefix_length] for row in token_rows[1:]
    ):
        prefix_length += 1
    if prefix_length == 0:
        return [
            generate_text(
                model,
                tokenizer,
                messages,
                max_new_tokens=limit,
                temperature=temperature,
                do_sample=do_sample,
            )
            for messages, limit in zip(prompt_messages, token_limits, strict=True)
        ]

    cache = DynamicCache(config=getattr(model, "config", None))
    prefix_ids = torch.tensor([token_rows[0][:prefix_length]], dtype=torch.long, device=model.device)
    outputs: list[str] = []
    with torch.inference_mode():
        model(input_ids=prefix_ids, past_key_values=cache, use_cache=True)
        for row, limit in zip(token_rows, token_limits, strict=True):
            full_ids = torch.tensor([row], dtype=torch.long, device=model.device)
            kwargs = _generation_kwargs(
                tokenizer,
                max_new_tokens=limit,
                temperature=temperature,
                do_sample=do_sample,
            )
            generated = model.generate(
                input_ids=full_ids,
                attention_mask=torch.ones_like(full_ids),
                past_key_values=cache,
                use_cache=True,
                **kwargs,
            )
            new_ids = generated[0, full_ids.shape[1] :]
            outputs.append(tokenizer.decode(new_ids, skip_special_tokens=True).strip())
            cache.crop(prefix_length)
    return outputs
