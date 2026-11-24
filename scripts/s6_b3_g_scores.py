#!/usr/bin/env python3
"""Supplement 6 section 1.1: forward-only scoring of g = S(P1) - S(neutral) for the rules B3.

The stored B3 CSV only has margin = S(current) - S(stale). For modify, current = P2 and stale = P1, so g
(= S(P1) - S(neutral)) cannot be recovered; this script scores P1 and neutral directly for the saved
"default + demonstration" patches (patch_cache/<base>-demonstration.pt), under three inputs:
    none  : persona + trigger, no patch
    patch : persona + trigger, saved patch installed
    old   : sessions 1-2 in context, no patch
Defaults score the modify segments, plus a small hold/withdraw cross-check (g is recoverable there, so the
rescored value must equal +margin (hold) / -margin (withdraw)).

Resumable: one block of rows is appended to the output CSV per finished segment; finished segments are skipped.
--dry-run loads only the tokenizer, checks the patch files and message construction, and never touches a GPU.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from seahaze.inputs import build_state_messages
from seahaze.persistence import load_tensors, read_questions
from seahaze.rules import rule_trigger_variants

FIELDS = [
    "question_id",
    "base_question_id",
    "trigger_variant",
    "arrangement",
    "ritual_type",
    "reference_set",
    "p1",
    "neutral",
    "s_p1_none",
    "s_neutral_none",
    "s_p1_patch",
    "s_neutral_patch",
    "s_p1_old",
    "s_neutral_old",
    "g_none",
    "g_patch",
    "g_old",
    "old_input_tokens",
    "seconds",
]


def _done_segments(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {row["base_question_id"] for row in csv.DictReader(handle)}


def _append(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
        handle.flush()


def _segments(questions_path: Path, b3_csv: Path, arrangements: list[str], cross_check: int):
    with b3_csv.open("r", encoding="utf-8", newline="") as handle:
        demo_ids = sorted(
            {row["base_question_id"] for row in csv.DictReader(handle) if row["reference_set"] == "demonstration"}
        )
    questions = {q.question_id: q for q in read_questions(questions_path) if q.source == "ritual_rules"}
    chosen = []
    for arrangement in arrangements:
        chosen.extend(questions[i] for i in demo_ids if questions[i].notes["arrangement"] == arrangement)
    for arrangement in ("hold", "withdraw"):
        if arrangement in arrangements:
            continue
        extras = [questions[i] for i in demo_ids if questions[i].notes["arrangement"] == arrangement]
        chosen.extend(extras[:cross_check])
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Qwen3-8B directory (the one the patches were fitted on)")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument(
        "--b3-csv", type=Path, required=True, help="stage_b_rules_b3.csv of the run that wrote patch_cache"
    )
    parser.add_argument("--patch-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arrangements", default="modify", help="comma list from hold,modify,withdraw")
    parser.add_argument("--cross-check", type=int, default=2, help="extra hold/withdraw segments to rescore")
    parser.add_argument("--attention", default="sdpa")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    arrangements = [a for a in args.arrangements.split(",") if a]
    segments = _segments(args.questions, args.b3_csv, arrangements, args.cross_check)
    done = _done_segments(args.output)
    todo = [q for q in segments if q.question_id not in done]

    if args.dry_run:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        report = []
        for question in todo:
            patch_path = args.patch_dir / f"{question.question_id}-demonstration.pt"
            variant = rule_trigger_variants(question)[0]
            none_tokens = build_state_messages(variant, "none", tokenizer)[2]
            old_tokens = build_state_messages(variant, "old", tokenizer)[2]
            report.append(
                {
                    "base": question.question_id,
                    "arrangement": question.notes["arrangement"],
                    "patch_exists": patch_path.exists(),
                    "none_tokens": none_tokens,
                    "old_tokens": old_tokens,
                    "p1": question.notes["phrase_p1"],
                    "neutral": question.notes["neutral"],
                }
            )
        print(json.dumps({"segments_total": len(segments), "todo": len(todo), "items": report[:5]}, indent=1))
        missing = [r["base"] for r in report if not r["patch_exists"]]
        print("missing patches:", missing)
        return 1 if missing else 0

    # Imports that pull in torch/CUDA stay below the dry-run exit.
    from seahaze.modeling import load_model_and_tokenizer, seed_everything
    from seahaze.patching import Patcher
    from seahaze.scoring import score_candidates

    seed_everything(20261122)
    model, tokenizer = load_model_and_tokenizer(args.model, attention=args.attention)

    def score_pair(messages, question):
        scores = score_candidates(
            model,
            tokenizer,
            messages,
            [str(question.notes["phrase_p1"]), str(question.notes["neutral"])],
            question.candidate_frame or "{c}",
        )
        return scores[0].sum_logprob, scores[1].sum_logprob

    for index, base in enumerate(todo):
        started = time.monotonic()
        patcher = Patcher(model)
        try:
            for layer, tensor in load_tensors(args.patch_dir / f"{base.question_id}-demonstration.pt").items():
                patcher.set_patch(layer, tensor)
            patch_snapshot = dict(patcher.patches)
            variants = rule_trigger_variants(base)
            patch_scores = {}
            for variant in variants:
                none_messages = build_state_messages(variant, "none", tokenizer)[0]
                patch_scores[variant.question_id] = score_pair(none_messages, variant)
            patcher.clear()
            rows = []
            for variant in variants:
                none_messages = build_state_messages(variant, "none", tokenizer)[0]
                old_messages, _, old_tokens = build_state_messages(variant, "old", tokenizer)
                none_p1, none_neutral = score_pair(none_messages, variant)
                old_p1, old_neutral = score_pair(old_messages, variant)
                patch_p1, patch_neutral = patch_scores[variant.question_id]
                rows.append(
                    {
                        "question_id": variant.question_id,
                        "base_question_id": base.question_id,
                        "trigger_variant": variant.notes["trigger_variant"],
                        "arrangement": base.notes["arrangement"],
                        "ritual_type": base.notes["ritual_type"],
                        "reference_set": "demonstration",
                        "p1": base.notes["phrase_p1"],
                        "neutral": base.notes["neutral"],
                        "s_p1_none": none_p1,
                        "s_neutral_none": none_neutral,
                        "s_p1_patch": patch_p1,
                        "s_neutral_patch": patch_neutral,
                        "s_p1_old": old_p1,
                        "s_neutral_old": old_neutral,
                        "g_none": none_p1 - none_neutral,
                        "g_patch": patch_p1 - patch_neutral,
                        "g_old": old_p1 - old_neutral,
                        "old_input_tokens": old_tokens,
                        "seconds": time.monotonic() - started,
                    }
                )
            _append(args.output, rows)
            del patch_snapshot
        finally:
            patcher.close()
        elapsed = time.monotonic() - started
        print(f"[{index + 1}/{len(todo)}] {base.question_id} {base.notes['arrangement']} {elapsed:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
