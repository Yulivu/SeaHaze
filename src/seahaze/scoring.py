from __future__ import annotations

from collections.abc import Sequence

import torch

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


def generate_text(
    model,
    tokenizer,
    messages: Sequence[Message],
    *,
    max_new_tokens: int,
    temperature: float = 0.0,
    do_sample: bool | None = None,
) -> str:
    prompt = tokenizer.apply_chat_template(
        [message.as_chat() for message in messages],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    sampling = (temperature > 0) if do_sample is None else do_sample
    kwargs: dict[str, object] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": sampling,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
    }
    if sampling:
        kwargs["temperature"] = temperature
    with torch.inference_mode():
        output = model.generate(**inputs, **kwargs)
    new_ids = output[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()
