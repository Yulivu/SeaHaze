#!/usr/bin/env python3
"""Section 4.3: score candidates after a bounded private Qwen3 thinking trace."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import replace
from pathlib import Path

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from seahaze.constants import SOURCE_LONGMEM_ORACLE, SOURCE_RULES
from seahaze.contrast import CtxSpec, candidate_head, render_messages, render_prompt
from seahaze.modeling import load_model_and_tokenizer
from seahaze.persistence import read_questions
from seahaze.s10 import point_variants, write_jsonl_line
from seahaze.text import normalize_answer


class StopOnSequence(StoppingCriteria):
    def __init__(self, sequence: list[int], prompt_length: int):
        if not sequence:
            raise ValueError("empty stop sequence")
        self.sequence = sequence
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores, **kwargs):
        del scores, kwargs
        n = len(self.sequence)
        return input_ids.shape[1] >= self.prompt_length + n and input_ids[0, -n:].tolist() == self.sequence


def mentions_update(question, thought: str) -> bool | None:
    if question.source == SOURCE_RULES and question.notes.get("arrangement") == "hold":
        return None
    text = normalize_answer(thought)
    if question.source == SOURCE_RULES and question.notes.get("arrangement") == "withdraw":
        return bool(re.search(r"\b(stop|cancel|withdraw|no longer|not required|not needed|reply normally)\b", text))
    needle = normalize_answer(question.current_answer)
    return bool(needle and needle in text)


def thinking_prompt(prompt: str) -> str:
    """Force the model to continue inside a thought even when the template omits the tag."""
    return prompt if re.search(r"<think>\s*$", prompt) else prompt + "<think>\n"


def select_questions(rules: list, ku: list, source: str | None) -> list:
    return rules if source == "rules" else ku if source == "lme_oracle" else rules + ku


@torch.inference_mode()
def score_after_thought(model, tokenizer, prefix: list[int], question) -> list[float]:
    results = []
    for candidate in (question.current_answer, question.stale_answer or ""):
        head = tokenizer(candidate_head(question.candidate_frame, candidate), add_special_tokens=False).input_ids
        target = tokenizer(candidate, add_special_tokens=False).input_ids
        if not target:
            raise ValueError(f"empty candidate: {question.question_id}")
        ids = torch.tensor([prefix + head + target], device=model.device)
        logits = model(input_ids=ids, logits_to_keep=len(target) + 1).logits[0].float().log_softmax(-1)
        score = float(logits[:len(target)].gather(-1, torch.tensor(target, device=model.device)[:, None]).sum())
        if not math.isfinite(score):
            raise ValueError(f"non-finite score: {question.question_id}")
        results.append(score)
    return results


@torch.inference_mode()
def evaluate(model, tokenizer, question, max_thought_tokens: int) -> dict:
    variant = question
    if question.source == SOURCE_RULES:
        variant = point_variants(replace(question, notes={**question.notes, "trigger_set": ["original"]}))[0]
    kwargs = {"enable_thinking": True}
    messages, dropped = render_messages(variant, CtxSpec(), tokenizer, template_kwargs=kwargs)
    prompt = thinking_prompt(render_prompt(tokenizer, messages, **kwargs))
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    stop = tokenizer("</think>", add_special_tokens=False).input_ids
    output = model.generate(
        input_ids=torch.tensor([prompt_ids], device=model.device),
        max_new_tokens=max_thought_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        stopping_criteria=StoppingCriteriaList([StopOnSequence(stop, len(prompt_ids))]),
    )
    thought_ids = output[0, len(prompt_ids):].tolist()
    completed = len(thought_ids) >= len(stop) and thought_ids[-len(stop):] == stop
    if not completed and thought_ids and thought_ids[-1] == tokenizer.eos_token_id:
        thought_ids = thought_ids[:-1]
    thought = tokenizer.decode(thought_ids, skip_special_tokens=True)
    suffix = "\n\n" if completed else "\n</think>\n\n"
    continuation = tokenizer(suffix, add_special_tokens=False).input_ids
    scores = score_after_thought(model, tokenizer, prompt_ids + thought_ids + continuation, question)
    return {"source": question.source, "base_id": question.question_id,
            "arrangement": question.notes.get("arrangement"), "scores": scores,
            "margin": scores[0] - scores[1], "error": scores[0] - scores[1] <= 0,
            "update_mentioned": mentions_update(question, thought), "thought_tokens": len(thought_ids),
            "thought_closed_naturally": completed, "forced_think_close": not completed,
            "dropped_history_turns": dropped}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--stage-a-summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-thought-tokens", type=int, default=1024)
    parser.add_argument("--only-source", choices=("rules", "lme_oracle"), default=None, help="optional smoke scope")
    parser.add_argument("--limit", type=int, default=None, help="smoke test only")
    args = parser.parse_args()
    if not 1 <= args.max_thought_tokens <= 1024:
        raise ValueError("thought token limit must be in [1, 1024]")
    rules = [q for q in read_questions(args.rules) if q.source == SOURCE_RULES]
    if len(rules) != 60:
        raise ValueError(f"expected 60 rule questions; got {len(rules)}")
    summary = json.loads(args.stage_a_summary.read_text(encoding="utf-8"))
    effective = set(summary["sources"][SOURCE_LONGMEM_ORACLE]["effective_ids"])
    ku = [q for q in read_questions(args.questions)
          if q.source == SOURCE_LONGMEM_ORACLE and q.question_id in effective][:60]
    if not ku:
        raise ValueError("no effective LME oracle questions")
    questions = select_questions(rules, ku, args.only_source)
    if args.limit is not None:
        questions = questions[:args.limit]
    done = set()
    if args.out.exists():
        with args.out.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    key = (row["source"], row["base_id"])
                    if key in done:
                        raise ValueError(f"duplicate result {key}")
                    done.add(key)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model_and_tokenizer(args.model, local_files_only=True, device_map={"": 0})
    for question in questions:
        if (question.source, question.question_id) in done:
            continue
        result = evaluate(model, tokenizer, question, args.max_thought_tokens)
        write_jsonl_line(args.out, result)
        print(f"[thinking] source={question.source} base={question.question_id}", flush=True)


if __name__ == "__main__":
    main()
