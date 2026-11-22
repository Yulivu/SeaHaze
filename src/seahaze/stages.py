from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from seahaze.constants import BOOTSTRAP_SAMPLES, CONTEXT_BUDGETS, SEED
from seahaze.decisions import stage_a_decision
from seahaze.inputs import build_state_messages
from seahaze.metrics import bootstrap_proportion, quartiles
from seahaze.provenance import run_metadata, write_stage_note
from seahaze.schema import Question
from seahaze.scoring import score_preference
from seahaze.text import write_json


def _preference_row(
    model,
    tokenizer,
    question: Question,
    variant: str,
    *,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    kwargs = {"max_tokens": max_tokens} if max_tokens is not None else {}
    messages, dropped, token_count = build_state_messages(
        question,
        variant,
        tokenizer,
        **kwargs,
    )
    score = score_preference(
        model,
        tokenizer,
        messages,
        question.current_answer,
        question.stale_answer or "",
        question.candidate_frame,
    )
    return {
        "question_id": question.question_id,
        "source": question.source,
        "variant": variant,
        "dropped_sessions": dropped,
        "input_tokens": token_count,
        "current_sum": score.current.sum_logprob,
        "stale_sum": score.stale.sum_logprob,
        "current_tokens": score.current.num_tokens,
        "stale_tokens": score.stale.num_tokens,
        "margin": score.margin,
        "stale_biased": score.stale_biased,
    }


def run_stage_a(
    model,
    tokenizer,
    questions: list[Question],
    output_dir: Path,
    *,
    refusal_check: dict[str, Any] | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = run_metadata(model, tokenizer, model_id=model_id)
    rows: list[dict[str, Any]] = []
    variant_budgets: dict[str, int | None] = {
        "none": None,
        "old": None,
        "new": None,
        "full": None,
        **{f"full_{budget // 1000}k": budget for budget in CONTEXT_BUDGETS},
    }
    for question in questions:
        if not question.stale_answer:
            continue
        for variant, max_tokens in variant_budgets.items():
            row = _preference_row(
                model,
                tokenizer,
                question,
                variant,
                max_tokens=max_tokens,
            )
            row["run_commit"] = metadata["commit"]
            rows.append(row)
    csv_path = output_dir / "stage_a_scores.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["question_id"])
        writer.writeheader()
        writer.writerows(rows)
    by_question: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_question[row["question_id"]][row["variant"]] = row
    summary: dict[str, Any] = {
        "metadata": metadata,
        "refusal_check": refusal_check,
        "sources": {},
        "decision": {},
        "report_only_context_budgets": [f"{budget // 1000}K" for budget in CONTEXT_BUDGETS],
    }
    for source in sorted({question.source for question in questions}):
        source_questions = [question for question in questions if question.source == source and question.stale_answer]
        effective_ids: list[str] = []
        all_full_margins: list[float] = []
        effective_full_margins: list[float] = []
        for question in source_questions:
            variants = by_question.get(question.question_id, {})
            if not all(name in variants for name in ("old", "new", "full")):
                continue
            effective = variants["old"]["margin"] < 0 < variants["new"]["margin"]
            all_full_margins.append(float(variants["full"]["margin"]))
            if effective:
                effective_ids.append(question.question_id)
                effective_full_margins.append(float(variants["full"]["margin"]))
        stale_flags = [margin <= 0 for margin in effective_full_margins]
        interval = bootstrap_proportion(stale_flags, samples=BOOTSTRAP_SAMPLES, seed=SEED)
        decision = stage_a_decision(
            effective_n=len(effective_ids),
            stale_rate=float(interval["mean"]),
            stale_low=float(interval["low"]),
        )
        summary["sources"][source] = {
            "prepared_n": len(source_questions),
            "effective_n": len(effective_ids),
            "effective_ids": effective_ids,
            "full_stale_rate": interval,
            "effective_margin_quartiles": quartiles(effective_full_margins),
            "all_full_stale_rate": bootstrap_proportion(
                [margin <= 0 for margin in all_full_margins],
                samples=BOOTSTRAP_SAMPLES,
                seed=SEED,
            ),
            "all_margin_quartiles": quartiles(all_full_margins),
            "context_budget_report_only": {
                f"{budget // 1000}k": bootstrap_proportion(
                    [
                        float(by_question[question_id][f"full_{budget // 1000}k"]["margin"]) <= 0
                        for question_id in effective_ids
                    ],
                    samples=BOOTSTRAP_SAMPLES,
                    seed=SEED,
                )
                for budget in CONTEXT_BUDGETS
            },
            "decision": decision,
        }
        summary["decision"][source] = decision
    write_json(output_dir / "stage_a_summary.json", summary)
    write_stage_note(output_dir, "a", summary, metadata)
    return summary


def summarize_generic(rows: list[dict[str, Any]], group_key: str) -> dict[str, Any]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row[group_key])].append(float(row.get("margin", row.get("difference", 0.0))))
    return {
        key: {
            "n": len(values),
            "mean": statistics.fmean(values) if values else float("nan"),
            "median": statistics.median(values) if values else float("nan"),
        }
        for key, values in grouped.items()
    }
