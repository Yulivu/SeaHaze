#!/usr/bin/env python3
"""Supplement 6 section 3: why is C-2 0.85 for rules but 0.12 for PIPPA state?

Three numbers per source (rules modify, rules withdraw, PIPPA state):
  1. token count of the old part (sessions 1-2 for rules; the old sessions for PIPPA);
  2. mean over reply tokens of sum(l_a - l_c)  (total denominator / total reply tokens);
  3. fraction of C-2 test replies that are "basically identical" (normalised token overlap >= 50%) to the original
     assistant reply that followed that user message in the history.

The Stage C CSVs store only per-question sums (numerator, denominator); the sampled replies, their token counts
and reply counts were NOT persisted, and the replies were sampled (T=1.0) in an unseeded-per-question order, so
items 2 and 3 are not recoverable from stored artifacts. Modes:

  --mode cpu       tokenizer only: old-part tokens, reply counts the C procedure would use, stored denominators.
  --mode generate  GPU, forward + generation only, no patch: regenerates the C-2 test replies with the same
                   procedure (full context, sampled T=1.0, 48 tokens, last 5 non-answer user messages), once per
                   C question (rules: once per trigger variant, as the original run did) and scores l_a (full
                   context) and l_c (new part only). Resumable per question. Needs GPU scheduling by the main agent.
  --mode report    combines the two CSVs into the summary tables (CPU).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from seahaze.persistence import read_questions
from seahaze.rules import rule_trigger_variants
from seahaze.text import normalize_answer

SEED = 20261122
GEN_FIELDS = [
    "unit_id",
    "base_id",
    "source",
    "arrangement",
    "recall_index",
    "reply_tokens",
    "l_a",
    "l_c",
    "l_a_minus_l_c",
    "unigram_precision",
    "fourgram_precision",
    "identical_50",
    "orig_reply_found",
    "generated",
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _base_id(question_id: str) -> str:
    return question_id.rsplit("-paraphrase-", 1)[0]


def _content_tokens(tokenizer, sessions) -> int:
    return sum(
        len(tokenizer(message.content, add_special_tokens=False).input_ids)
        for session in sessions
        for message in session.messages
        if message.role != "system"
    )


def _original_reply(old_sessions, recall_text: str) -> str | None:
    """The assistant message that followed this user message in the history."""
    flat = [message for session in old_sessions for message in session.messages]
    for index, message in enumerate(flat[:-1]):
        if message.role == "user" and message.content == recall_text and flat[index + 1].role == "assistant":
            return flat[index + 1].content
    return None


def _overlap(generated: str, original: str | None) -> tuple[float, float]:
    if not original:
        return float("nan"), float("nan")
    gen = normalize_answer(generated).split()
    ref = normalize_answer(original).split()
    if not gen:
        return 0.0, 0.0
    unigram = sum((Counter(gen) & Counter(ref)).values()) / len(gen)

    def grams(words: list[str], n: int) -> list[tuple[str, ...]]:
        return [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]

    gen4, ref4 = grams(gen, 4), set(grams(ref, 4))
    fourgram = sum(g in ref4 for g in gen4) / len(gen4) if gen4 else 0.0
    return unigram, fourgram


def _c2_segments(questions_path: Path, rules_recall: Path, pippa_recall: Path):
    questions = {(q.source, q.question_id): q for q in read_questions(questions_path)}
    rows = [(row, "ritual_rules") for row in _read_csv(rules_recall)]
    rows += [(row, "pippa_state") for row in _read_csv(pippa_recall)]
    segments: dict[str, dict] = {}
    for row, source in rows:
        base = _base_id(row["question_id"]) if source == "ritual_rules" else row["question_id"]
        item = segments.setdefault(
            base,
            {"question": questions[(source, base)], "source": source, "variants": [], "denominators": []},
        )
        item["variants"].append(row["question_id"])
        item["denominators"].append(float(row["full_minus_window_sum"]))
    return segments


def _group_name(item: dict) -> str:
    if item["source"] == "pippa_state":
        return "pippa_state"
    return f"rules_{item['question'].notes['arrangement']}"


def mode_cpu(args) -> int:
    from transformers import AutoTokenizer

    from seahaze.stage_bc import _old_recall_messages

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    segments = _c2_segments(args.questions, args.rules_recall, args.pippa_recall)
    out = []
    for base, item in sorted(segments.items()):
        question = item["question"]
        recalls = _old_recall_messages(question)
        out.append(
            {
                "base_id": base,
                "group": _group_name(item),
                "old_part_tokens": _content_tokens(tokenizer, question.old_sessions),
                "new_part_tokens": _content_tokens(tokenizer, question.new_sessions),
                "n_variants": len(item["variants"]),
                "recall_candidates": len(recalls),
                "recalls_with_original_reply": sum(
                    _original_reply(question.old_sessions, r) is not None for r in recalls
                ),
                "stored_denominator_mean_per_variant": statistics.fmean(item["denominators"]),
                "stored_denominator_sum": sum(item["denominators"]),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    print(f"wrote {len(out)} segments -> {args.output}")
    return 0


def mode_generate(args) -> int:
    import torch

    from seahaze.modeling import load_model_and_tokenizer, seed_everything
    from seahaze.scoring import score_candidates
    from seahaze.stage_bc import _generate_recall_answer, _messages_for_recall, _old_recall_messages

    segments = _c2_segments(args.questions, args.rules_recall, args.pippa_recall)
    done = set()
    if args.output.exists():
        done = {row["unit_id"] for row in _read_csv(args.output)}
    # The original C run sampled replies separately for each trigger variant (T=1.0), so units are variants.
    units = []
    for base, item in sorted(segments.items()):
        by_id = {v.question_id: v for v in rule_trigger_variants(item["question"], include_original=False)}
        for unit_id in sorted(item["variants"]):
            question = by_id[unit_id] if item["source"] == "ritual_rules" else item["question"]
            units.append((unit_id, base, item["source"], question))
    todo = [unit for unit in units if unit[0] not in done]
    if args.limit:
        todo = todo[: args.limit]
    seed_everything(SEED)
    model, tokenizer = load_model_and_tokenizer(args.model, attention=args.attention)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    new_file = not args.output.exists()
    for index, (unit_id, base, source, question) in enumerate(todo):
        started = time.monotonic()
        torch.manual_seed(SEED + index)
        rows = []
        for recall_index, recall in enumerate(_old_recall_messages(question)):
            generated = _generate_recall_answer(model, tokenizer, question, recall)
            if not generated:
                continue
            full = _messages_for_recall(question, "full", recall, tokenizer)
            new = _messages_for_recall(question, "new", recall, tokenizer)
            score_a = score_candidates(model, tokenizer, full, [generated], "{c}")[0]
            score_c = score_candidates(model, tokenizer, new, [generated], "{c}")[0]
            original = _original_reply(question.old_sessions, recall)
            unigram, fourgram = _overlap(generated, original)
            rows.append(
                {
                    "unit_id": unit_id,
                    "base_id": base,
                    "source": source,
                    "arrangement": question.notes.get("arrangement", ""),
                    "recall_index": recall_index,
                    "reply_tokens": score_a.num_tokens,
                    "l_a": score_a.sum_logprob,
                    "l_c": score_c.sum_logprob,
                    "l_a_minus_l_c": score_a.sum_logprob - score_c.sum_logprob,
                    "unigram_precision": unigram,
                    "fourgram_precision": fourgram,
                    "identical_50": int(unigram >= 0.5) if original else "",
                    "orig_reply_found": int(original is not None),
                    "generated": generated.replace("\n", " ")[:400],
                }
            )
        if not rows:  # still mark the unit as done
            rows.append({"unit_id": unit_id, "base_id": base, "source": source, "recall_index": -1})
        with args.output.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=GEN_FIELDS, extrasaction="ignore")
            if new_file:
                writer.writeheader()
                new_file = False
            writer.writerows(rows)
        print(f"[{index + 1}/{len(todo)}] {unit_id} {len(rows)} replies {time.monotonic() - started:.1f}s", flush=True)
    return 0


def mode_report(args) -> int:
    cpu = _read_csv(args.cpu_csv)
    by_group: dict[str, list[dict]] = defaultdict(list)
    for row in cpu:
        by_group[row["group"]].append(row)
        if row["group"].startswith("rules_"):
            by_group["rules_all"].append(row)
    generated = _read_csv(args.output) if args.output.exists() else []
    gen_by_group: dict[str, list[dict]] = defaultdict(list)
    group_of = {row["base_id"]: row["group"] for row in cpu}
    for row in generated:
        if row["recall_index"] == "-1":
            continue
        group = group_of.get(row["base_id"], "?")
        gen_by_group[group].append(row)
        if group.startswith("rules_"):
            gen_by_group["rules_all"].append(row)
    result = {}
    lines = [
        "| Group | segments | old-part tokens (mean / median) | stored sum(l_a-l_c) per C-2 question (mean) "
        "| replies | mean reply tokens | sum(l_a-l_c) per reply token | identical>=50% (unigram) "
        "| 4-gram precision mean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in ("rules_modify", "rules_withdraw", "rules_all", "pippa_state"):
        segs = by_group.get(group, [])
        if not segs:
            continue
        tokens = [float(r["old_part_tokens"]) for r in segs]
        stored = [float(r["stored_denominator_mean_per_variant"]) for r in segs]
        reps = gen_by_group.get(group, [])
        total_tokens = sum(float(r["reply_tokens"]) for r in reps)
        total_den = sum(float(r["l_a_minus_l_c"]) for r in reps)
        found = [r for r in reps if r["orig_reply_found"] == "1"]
        identical = sum(r["identical_50"] == "1" for r in found)
        four = [float(r["fourgram_precision"]) for r in found]
        result[group] = {
            "segments": len(segs),
            "old_tokens_mean": statistics.fmean(tokens),
            "old_tokens_median": statistics.median(tokens),
            "stored_denominator_mean": statistics.fmean(stored),
            "replies": len(reps),
            "reply_tokens_mean": total_tokens / len(reps) if reps else None,
            "denominator_per_reply_token": total_den / total_tokens if total_tokens else None,
            "identical_fraction": identical / len(found) if found else None,
            "identical_k_over_n": f"{identical}/{len(found)}",
            "fourgram_mean": statistics.fmean(four) if four else None,
        }
        r = result[group]

        def fmt(value, spec):
            return "" if value is None else format(value, spec)

        identical_text = r["identical_k_over_n"]
        if r["identical_fraction"] is not None:
            identical_text += f" ({r['identical_fraction']:.2f})"
        lines.append(
            f"| {group} | {r['segments']} | {r['old_tokens_mean']:.0f} / {r['old_tokens_median']:.0f} | "
            f"{r['stored_denominator_mean']:.2f} | {r['replies']} | {fmt(r['reply_tokens_mean'], '.1f')} | "
            f"{fmt(r['denominator_per_reply_token'], '.3f')} | {identical_text} | {fmt(r['fourgram_mean'], '.3f')} |"
        )
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "s6_c2_diagnostic.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (args.report_dir / "S6_C2_DIAGNOSTIC.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cpu", "generate", "report"), required=True)
    parser.add_argument("--model", default=None, help="Qwen3-8B directory")
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--rules-recall", type=Path, default=None, help="Pro6000 C rules stage_c_recall.csv")
    parser.add_argument("--pippa-recall", type=Path, default=None, help="Pro6000 C pippa stage_c_recall.csv")
    parser.add_argument("--output", type=Path, required=True, help="cpu: stats CSV; generate: replies CSV")
    parser.add_argument("--cpu-csv", type=Path, default=None)
    parser.add_argument("--report-dir", type=Path, default=None)
    parser.add_argument("--attention", default="sdpa")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "cpu":
        return mode_cpu(args)
    if args.mode == "generate":
        return mode_generate(args)
    return mode_report(args)


if __name__ == "__main__":
    raise SystemExit(main())
