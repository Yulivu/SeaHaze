#!/usr/bin/env python3
"""Supplement 7 section 2.2/2.3: Pro6000 vs B300 margin consistency on 30 Stage A questions.

2.2  recompute m for every Stage A variant of 30 effective questions (15 rules, 15 knowledge update) on this
     machine and compare with the stored Pro6000 values: correlation, mean abs diff, error-flag agreement.
2.3  tokenizer and input-length comparison, plus a per-token look at the worst question (bf16 vs fp32 here).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from seahaze.inputs import build_state_messages
from seahaze.modeling import load_model_and_tokenizer, seed_everything
from seahaze.persistence import read_questions
from seahaze.rules import ritual_context_system
from seahaze.scoring import score_candidates
from seahaze.stages import _preference_row, _rules_stage_a_rows, _temporary_question
from seahaze.text import write_json


def _rows(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _pick(summary: dict, source: str, count: int, questions: dict, by_arrangement: bool) -> list[str]:
    ids = list(summary["sources"][source]["effective_ids"])
    if not by_arrangement:
        return ids[:count]
    groups: dict[str, list[str]] = {}
    for qid in ids:
        groups.setdefault(str(questions[(source, qid)].notes["arrangement"]), []).append(qid)
    picked: list[str] = []
    per = count // len(groups)
    for key in sorted(groups):
        picked.extend(groups[key][:per])
    return picked


def _token_logprobs(model, tokenizer, messages, candidate: str) -> list[float]:
    prefix = tokenizer.apply_chat_template(
        [m.as_chat() for m in messages], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prefix_ids = tokenizer(prefix, add_special_tokens=False).input_ids
    cand_ids = tokenizer(candidate, add_special_tokens=False).input_ids
    ids = torch.tensor([prefix_ids + cand_ids], device=model.device)
    with torch.inference_mode():
        logits = model(ids, logits_to_keep=len(cand_ids) + 1).logits[0].float().log_softmax(-1)
    targets = ids[0, len(prefix_ids) :]
    return logits[: len(cand_ids)].gather(-1, targets[:, None])[:, 0].tolist()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--stage-a-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attention", default="sdpa")
    args = parser.parse_args()
    seed_everything(20261122)
    questions = {(q.source, q.question_id): q for q in read_questions(args.prepared)}
    summary = json.loads((args.stage_a_dir / "stage_a_summary.json").read_text())
    old = _rows(args.stage_a_dir / "stage_a_scores.csv")
    old_by = {(r["source"], r["question_id"], r["variant"]): r for r in old}
    picks = [("ritual_rules", q) for q in _pick(summary, "ritual_rules", 15, questions, True)]
    picks += [("knowledge_update_oracle", q) for q in _pick(summary, "knowledge_update_oracle", 8, questions, False)]
    picks += [
        ("knowledge_update_distractor", q) for q in _pick(summary, "knowledge_update_distractor", 7, questions, False)
    ]
    model, tokenizer = load_model_and_tokenizer(args.model, attention=args.attention)
    rows = []
    for source, qid in picks:
        question = questions[(source, qid)]
        if source == "ritual_rules":
            new_rows = _rules_stage_a_rows(model, tokenizer, question, commit="check")
        else:
            new_rows = [_preference_row(model, tokenizer, question, v) for v in ("none", "old", "new", "full")]
        for row in new_rows:
            ref = old_by[(source, qid, row["variant"])]
            rows.append(
                {
                    "source": source,
                    "question_id": qid,
                    "variant": row["variant"],
                    "margin_pro6000": float(ref["margin"]),
                    "margin_b300": float(row["margin"]),
                    "diff": float(row["margin"]) - float(ref["margin"]),
                    "tokens_pro6000": int(ref["input_tokens"]),
                    "tokens_b300": int(row["input_tokens"]),
                    "err_pro6000": float(ref["margin"]) <= 0,
                    "err_b300": float(row["margin"]) <= 0,
                }
            )
    a = np.array([r["margin_pro6000"] for r in rows])
    b = np.array([r["margin_b300"] for r in rows])
    agree = [r["err_pro6000"] == r["err_b300"] for r in rows]
    full = [r for r in rows if r["variant"] == "full"]
    disagreements = [r for r in rows if r["err_pro6000"] != r["err_b300"]]
    report = {
        "n_questions": len(picks),
        "n_rows": len(rows),
        "correlation": float(np.corrcoef(a, b)[0, 1]),
        "mean_abs_diff": float(np.mean(np.abs(a - b))),
        "median_abs_diff": float(np.median(np.abs(a - b))),
        "max_abs_diff": float(np.max(np.abs(a - b))),
        "agreement_all_variants": sum(agree) / len(agree),
        "agreement_full_variant": sum(r["err_pro6000"] == r["err_b300"] for r in full) / len(full),
        "disagreements": disagreements,
        "disagreements_all_small_pro6000_margin": all(abs(r["margin_pro6000"]) < 1.5 for r in disagreements),
        "token_counts_identical": all(r["tokens_pro6000"] == r["tokens_b300"] for r in rows),
        "token_count_mismatches": [r for r in rows if r["tokens_pro6000"] != r["tokens_b300"]],
    }
    report["passes"] = bool(
        report["agreement_all_variants"] >= 0.95 and report["disagreements_all_small_pro6000_margin"]
    )
    tokenizer_dir = Path(args.model)
    report["tokenizer_config_sha256"] = hashlib.sha256(
        (tokenizer_dir / "tokenizer_config.json").read_bytes()
    ).hexdigest()
    report["tokenizer_json_sha256"] = hashlib.sha256((tokenizer_dir / "tokenizer.json").read_bytes()).hexdigest()
    report["chat_template_sha256"] = hashlib.sha256((tokenizer.chat_template or "").encode()).hexdigest()
    import transformers

    report["versions_b300"] = {"torch": torch.__version__, "transformers": transformers.__version__}

    # 2.3 worst question: per-token bf16 vs fp32 on the scored candidate tokens
    worst = max(rows, key=lambda r: abs(r["diff"]))
    question = questions[(worst["source"], worst["question_id"])]
    if worst["source"] == "ritual_rules":
        sessions = {"none": [], "full": question.all_sessions, "first": [question.old_sessions[0]]}
        system = None
        if worst["variant"] in {"ideal", "append"}:
            sessions[worst["variant"]] = question.all_sessions
            system = ritual_context_system(question, worst["variant"])
        elif worst["variant"] == "third":
            sessions["third"] = [question.new_sessions[0]]
        temporary = _temporary_question(question, sessions[worst["variant"]], system_prompt=system)
        messages = build_state_messages(temporary, "none" if worst["variant"] == "none" else "full", tokenizer)[0]
    else:
        messages = build_state_messages(question, worst["variant"], tokenizer)[0]
    per_token = {}
    for name, text in (("current", question.current_answer), ("stale", question.stale_answer or "")):
        per_token[name] = {"bf16": _token_logprobs(model, tokenizer, messages, text)}
    del model
    torch.cuda.empty_cache()
    model32, _ = load_model_and_tokenizer(args.model, dtype=torch.float32, attention=args.attention)
    for name, text in (("current", question.current_answer), ("stale", question.stale_answer or "")):
        per_token[name]["fp32"] = _token_logprobs(model32, tokenizer, messages, text)
        per_token[name]["diff"] = [x - y for x, y in zip(per_token[name]["bf16"], per_token[name]["fp32"], strict=True)]
    report["worst_question"] = {**worst, "per_token": per_token}
    diffs = [abs(d) for v in per_token.values() for d in v["diff"]]
    report["worst_question"]["bf16_vs_fp32_abs_diff_mean"] = statistics.fmean(diffs)
    report["worst_question"]["bf16_vs_fp32_abs_diff_max"] = max(diffs)
    score32 = score_candidates(model32, tokenizer, messages, [question.current_answer, question.stale_answer or ""])
    report["worst_question"]["margin_fp32_b300"] = score32[0].sum_logprob - score32[1].sum_logprob
    report["rows"] = rows
    write_json(args.output, report)
    print(
        json.dumps({k: v for k, v in report.items() if k not in {"rows", "worst_question", "disagreements"}}, indent=1)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
