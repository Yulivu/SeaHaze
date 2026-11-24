#!/usr/bin/env python3
"""Supplement 8 section 1: re-check the two suspicious alpha-table columns at alpha=1.

(1) side effect: independent implementation (full-sequence forward with labels, not score_candidates)
    on the same Alpaca items, patched minus unpatched, nat/token.
(2) Rec(b): the C-2 definition on the same patches, with recall replies sampled two ways:
      unpatched : model without patch, full context (task-book definition; what s6_alpha_check used)
      patched   : model WITH the patch installed, full context (what stage_c.run_stage_c did)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from seahaze.modeling import load_model_and_tokenizer, seed_everything
from seahaze.patching import Patcher
from seahaze.persistence import load_tensors, read_questions
from seahaze.scoring import _chat_prefix
from seahaze.stage_bc import _generate_recall_answer, _messages_for_recall, _old_recall_messages
from seahaze.text import write_json


def side_effect_nat_per_token(model, tokenizer, items) -> tuple[float, int]:
    total = 0.0
    count = 0
    for item in items:
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": item["instruction"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        p = tokenizer(prefix, add_special_tokens=False).input_ids
        o = tokenizer(item["output"], add_special_tokens=False).input_ids
        ids = torch.tensor([p + o], device=model.device)
        labels = ids.clone()
        labels[0, : len(p)] = -100
        with torch.inference_mode():
            out = model(ids, labels=labels)
        total += -float(out.loss) * len(o)
        count += len(o)
    return total, count


def seq_sum(model, tokenizer, messages, text) -> tuple[float, int]:
    p = tokenizer(_chat_prefix(tokenizer, messages), add_special_tokens=False).input_ids
    o = tokenizer(text, add_special_tokens=False).input_ids
    ids = torch.tensor([p + o], device=model.device)
    labels = ids.clone()
    labels[0, : len(p)] = -100
    with torch.inference_mode():
        out = model(ids, labels=labels)
    return -float(out.loss) * len(o), len(o)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--patch-dir", type=Path, required=True)
    parser.add_argument("--alpha-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segments", nargs="+", default=["ritual-0010", "ritual-0011", "ritual-0020", "ritual-0021"])
    args = parser.parse_args()
    seed_everything(20261122)
    model, tokenizer = load_model_and_tokenizer(args.model, attention="sdpa")
    questions = {q.question_id: q for q in read_questions(args.questions) if q.source == "ritual_rules"}
    items = json.loads((args.alpha_dir / "s6_side_effect_baseline.json").read_text())["items"]
    result = {"segments": {}}
    base_total, base_count = side_effect_nat_per_token(model, tokenizer, items)
    with Patcher(model) as patcher:
        for seg in args.segments:
            question = questions[seg]
            for layer, tensor in load_tensors(args.patch_dir / f"{seg}-demonstration.pt").items():
                patcher.set_patch(int(layer), tensor)
            patched_total, count = side_effect_nat_per_token(model, tokenizer, items)
            entry = {"side_effect_nat_per_token_independent": (patched_total - base_total) / count}
            recalls = _old_recall_messages(question)
            replies = {"patched": [], "unpatched": []}
            for index, recall in enumerate(recalls):
                torch.manual_seed(1000 + index)
                replies["patched"].append(_generate_recall_answer(model, tokenizer, question, recall))
            saved = dict(patcher.patches)
            patcher.clear()
            for index, recall in enumerate(recalls):
                torch.manual_seed(1000 + index)
                replies["unpatched"].append(_generate_recall_answer(model, tokenizer, question, recall))
            for name, reply_list in replies.items():
                sums = {"a": 0.0, "c": 0.0, "b": 0.0, "d": 0.0}
                tokens = 0
                for recall, reply in zip(recalls, reply_list, strict=True):
                    if not reply:
                        continue
                    patcher.clear()
                    a, n = seq_sum(model, tokenizer, _messages_for_recall(question, "full", recall, tokenizer), reply)
                    c, _ = seq_sum(model, tokenizer, _messages_for_recall(question, "new", recall, tokenizer), reply)
                    for layer, tensor in saved.items():
                        patcher.set_patch(layer, tensor)
                    b, _ = seq_sum(model, tokenizer, _messages_for_recall(question, "new", recall, tokenizer), reply)
                    d, _ = seq_sum(model, tokenizer, _messages_for_recall(question, "none", recall, tokenizer), reply)
                    sums["a"] += a
                    sums["b"] += b
                    sums["c"] += c
                    sums["d"] += d
                    tokens += n
                    patcher.clear()
                entry[f"recall_{name}"] = {
                    "sum_b_minus_c": sums["b"] - sums["c"],
                    "sum_a_minus_c": sums["a"] - sums["c"],
                    "sum_d_minus_c": sums["d"] - sums["c"],
                    "tokens": tokens,
                    "rec_b": (sums["b"] - sums["c"]) / (sums["a"] - sums["c"]) if sums["a"] != sums["c"] else None,
                }
                entry[f"replies_{name}"] = reply_list[:2]
            patcher.clear()
            for layer, tensor in saved.items():
                patcher.set_patch(layer, tensor)
            result["segments"][seg] = entry
            patcher.clear()
            print(seg, json.dumps({k: v for k, v in entry.items() if not k.startswith("replies")}), flush=True)
    stored = {}
    with (args.alpha_dir / "s6_alpha_side_effect.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["alpha"] == "1" and row["base_question_id"] in args.segments:
                stored[row["base_question_id"]] = float(row["side_effect_nat_per_token"])
    result["stored_side_effect_alpha1"] = stored
    write_json(args.output, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
