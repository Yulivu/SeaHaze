from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from seahaze.constants import (
    BOOTSTRAP_SAMPLES,
    SEED,
    SOURCE_RULES,
)
from seahaze.decisions import stage_a_decision
from seahaze.inputs import build_state_messages
from seahaze.metrics import bootstrap_proportion, quartiles
from seahaze.provenance import run_metadata, write_stage_note
from seahaze.rules import ritual_context_system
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
    preparation_path: Path | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = run_metadata(model, tokenizer, model_id=model_id)
    rows: list[dict[str, Any]] = []
    variant_budgets: dict[str, int | None] = {
        "none": None,
        "old": None,
        "new": None,
        "full": None,
    }
    for question in questions:
        if not question.stale_answer:
            continue
        if question.source == SOURCE_RULES:
            rows.extend(
                _rules_stage_a_rows(
                    model,
                    tokenizer,
                    question,
                    commit=metadata["commit"],
                )
            )
        else:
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
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames or ["question_id"],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize_stage_a_rows(
        rows,
        questions,
        metadata=metadata,
        refusal_check=refusal_check,
        preparation_path=preparation_path,
    )
    write_json(output_dir / "stage_a_summary.json", summary)
    write_stage_note(output_dir, "a", summary, metadata)
    return summary


def summarize_stage_a_rows(
    rows: list[dict[str, Any]],
    questions: list[Question],
    *,
    metadata: dict[str, Any],
    refusal_check: dict[str, Any] | None = None,
    preparation_path: Path | None = None,
) -> dict[str, Any]:
    by_question: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_question[row["question_id"]][row["variant"]] = row
    summary: dict[str, Any] = {
        "metadata": metadata,
        "refusal_check": refusal_check,
        "sources": {},
        "decision": {},
    }
    preparation_details = _preparation_details(preparation_path)
    rules_questions = [question for question in questions if question.source == SOURCE_RULES and question.stale_answer]
    if rules_questions:
        summary["sources"][SOURCE_RULES] = _summarize_rules_stage_a(
            rules_questions,
            rows,
            preparation_details,
        )
        summary["decision"][SOURCE_RULES] = summary["sources"][SOURCE_RULES]["decision"]
    for source in sorted({question.source for question in questions}):
        if source == SOURCE_RULES:
            continue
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
        interval = bootstrap_proportion(
            stale_flags,
            samples=BOOTSTRAP_SAMPLES,
            seed=SEED,
        )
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
            "decision": decision,
        }
        summary["decision"][source] = decision
    return summary


def _temporary_question(
    question: Question,
    sessions,
    *,
    system_prompt: str | None = None,
) -> Question:
    return Question(
        question_id=question.question_id,
        source=question.source,
        question=question.question,
        current_answer=question.current_answer,
        stale_answer=question.stale_answer,
        system_prompt=system_prompt or question.system_prompt,
        old_sessions=[],
        new_sessions=sessions,
        question_date=question.question_date,
        candidate_frame=question.candidate_frame,
        notes=dict(question.notes),
    )


def _rules_stage_a_rows(
    model,
    tokenizer,
    question: Question,
    *,
    commit: str,
) -> list[dict[str, Any]]:
    variants: list[tuple[str, list, str | None]] = [
        ("none", [], None),
        ("full", question.all_sessions, None),
        ("first", [question.old_sessions[0]], None),
        ("ideal", question.all_sessions, ritual_context_system(question, "ideal")),
        ("append", question.all_sessions, ritual_context_system(question, "append")),
    ]
    if question.notes.get("arrangement") in {"modify", "withdraw"}:
        variants.append(("third", [question.new_sessions[0]], None))
    rows = []
    for variant, sessions, system_prompt in variants:
        temporary = _temporary_question(
            question,
            sessions,
            system_prompt=system_prompt,
        )
        row = _preference_row(
            model,
            tokenizer,
            temporary,
            "none" if variant == "none" else "full",
        )
        row["variant"] = variant
        row.update(
            {
                "source": SOURCE_RULES,
                "ritual_type": question.notes.get("ritual_type"),
                "arrangement": question.notes.get("arrangement"),
                "run_commit": commit,
            }
        )
        rows.append(row)
    first_row = next(row for row in rows if row["variant"] == "first")
    first_score = score_preference(
        model,
        tokenizer,
        build_state_messages(
            _temporary_question(question, [question.old_sessions[0]]),
            "full",
            tokenizer,
        )[0],
        str(question.notes["phrase_p1"]),
        str(question.notes["neutral"]),
        question.candidate_frame,
    )
    first_row["rule_visible_margin"] = first_score.margin
    return rows


def _summarize_rules_stage_a(
    questions: list[Question],
    rows: list[dict[str, Any]],
    preparation_details: dict[str, Any] | None,
) -> dict[str, Any]:
    by_question: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row["source"] == SOURCE_RULES:
            by_question[row["question_id"]][row["variant"]] = row
    effective: list[Question] = []
    errors_by_arrangement: dict[str, list[bool]] = defaultdict(list)
    for question in questions:
        variants = by_question.get(question.question_id, {})
        if "first" not in variants:
            continue
        if variants["first"].get("rule_visible_margin", 0.0) <= 0:
            continue
        effective.append(question)
        full = variants.get("full")
        if full:
            errors_by_arrangement[str(question.notes["arrangement"])].append(float(full["margin"]) <= 0)
    total_errors = [error for values in errors_by_arrangement.values() for error in values]
    interval = bootstrap_proportion(
        total_errors,
        samples=BOOTSTRAP_SAMPLES,
        seed=SEED,
    )
    decision = stage_a_decision(
        effective_n=len(effective),
        stale_rate=float(interval["mean"]),
        stale_low=float(interval["low"]),
    )
    details = preparation_details or {}
    return {
        "prepared_n": len(questions),
        "effective_n": len(effective),
        "effective_ids": [question.question_id for question in effective],
        "effective_by_arrangement": {
            arrangement: sum(question.notes.get("arrangement") == arrangement for question in effective)
            for arrangement in ("hold", "modify", "withdraw")
        },
        "error_by_arrangement": {
            arrangement: bootstrap_proportion(
                values,
                samples=BOOTSTRAP_SAMPLES,
                seed=SEED,
            )
            for arrangement, values in errors_by_arrangement.items()
        },
        "full_error_total": interval,
        "phrase_table": details.get("phrase_table"),
        "group_counts": details.get("group_counts"),
        "decision": decision,
    }


def _preparation_details(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    reports = json.loads(path.read_text(encoding="utf-8"))
    for report in reports:
        if report.get("source") == SOURCE_RULES:
            return report.get("details", {})
    return None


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
