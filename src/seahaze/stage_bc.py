from __future__ import annotations

import csv
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from seahaze.constants import BOOTSTRAP_SAMPLES, SEED, SOURCE_RULES
from seahaze.decisions import stage_b_decision, stage_c_decision
from seahaze.inputs import build_state_messages
from seahaze.metrics import bootstrap_mean, paired_bootstrap_difference
from seahaze.patch_references import references_for_sessions
from seahaze.patching import Patcher, fit_reference_patch
from seahaze.persistence import load_tensors, save_tensors
from seahaze.provenance import run_metadata, write_stage_note
from seahaze.rules import demo_trigger_overlap, rule_trigger_variants
from seahaze.schema import Message, PatchResult, Question
from seahaze.scoring import score_candidates, score_preference
from seahaze.text import write_json


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["question_id"])
        writer.writeheader()
        writer.writerows(rows)


def _append_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as handle:
            existing = list(csv.DictReader(handle))
    fieldnames: list[str] = []
    for row in [*existing, *rows]:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows([*existing, *rows])


def _fit_old_patch(
    model,
    tokenizer,
    question: Question,
    patcher: Patcher,
    *,
    include_rule_demo: bool = False,
    cache_path: Path | None = None,
):
    return _fit_old_patch_with_mode(
        model,
        tokenizer,
        question,
        patcher,
        include_rule_demo=include_rule_demo,
        cache_path=cache_path,
    )


def _fit_old_patch_with_mode(
    model,
    tokenizer,
    question: Question,
    patcher: Patcher,
    *,
    include_rule_demo: bool,
    cache_path: Path | None = None,
):
    references, removed = references_for_sessions(
        model,
        tokenizer,
        question.old_sessions,
        system_prompt=question.system_prompt,
        eval_question=question.question,
        include_self_study=True,
        rule_question=question if question.source == SOURCE_RULES else None,
        include_rule_demo=include_rule_demo,
        cache_path=cache_path,
    )
    if not references:
        raise ValueError(f"No non-leaking references for {question.question_id}")
    result = fit_reference_patch(
        model,
        tokenizer,
        patcher,
        references,
        method="patchkv",
    )
    return result, len(references), removed


def _score_messages(
    model,
    tokenizer,
    messages: Sequence[Message],
    question: Question,
):
    if not question.stale_answer:
        raise ValueError("Stale answer is required")
    return score_preference(
        model,
        tokenizer,
        messages,
        question.current_answer,
        question.stale_answer,
        question.candidate_frame,
    )


def _side_effect(
    model,
    tokenizer,
    prompts: Sequence[tuple[Sequence[Message], str]],
) -> float:
    deltas: list[float] = []
    token_total = 0
    for messages, answer in prompts:
        score = score_candidates(model, tokenizer, messages, [answer], "{c}")[0]
        deltas.append(score.sum_logprob)
        token_total += score.num_tokens
    return sum(deltas) / max(1, token_total)


def run_stage_b(
    model,
    tokenizer,
    questions: list[Question],
    output_dir: Path,
    *,
    side_effect_prompts: Sequence[tuple[Sequence[Message], str]] = (),
    source_tiers: dict[str, str] | None = None,
    effective_ids: set[str] | None = None,
) -> dict[str, Any]:
    metadata = run_metadata(model, tokenizer)
    rules_summary = None
    rules_questions = [
        question
        for question in questions
        if question.source == SOURCE_RULES
        and (source_tiers is None or source_tiers.get(SOURCE_RULES) != "none")
        and (effective_ids is None or question.question_id in effective_ids)
    ]
    if rules_questions:
        rules_summary = _run_rules_b3(
            model,
            tokenizer,
            rules_questions,
            output_dir,
            side_effect_prompts=side_effect_prompts,
        )
    csv_path = output_dir / "stage_b_scores.csv"
    rows: list[dict[str, Any]] = []
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    initial_row_count = len(rows)
    completed = {str(row.get("question_id")) for row in rows}
    selected_questions = _select_other_questions(
        questions,
        source_tiers=source_tiers,
        effective_ids=effective_ids,
    )
    for question in selected_questions:
        if not question.stale_answer:
            continue
        if question.question_id in completed:
            continue
        if source_tiers is not None and source_tiers.get(question.source) == "none":
            continue
        if effective_ids is not None and question.question_id not in effective_ids:
            continue
        patcher = Patcher(model)
        try:
            patch_result, reference_count, removed = _fit_old_patch(
                model,
                tokenizer,
                question,
                patcher,
            )
            none_messages, none_dropped, none_tokens = build_state_messages(question, "none", tokenizer)
            old_messages, old_dropped, old_tokens = build_state_messages(question, "old", tokenizer)
            patch_score = _score_messages(model, tokenizer, none_messages, question)
            patcher.clear()
            none_score = _score_messages(model, tokenizer, none_messages, question)
            old_score = _score_messages(model, tokenizer, old_messages, question)
            rows.append(
                {
                    "question_id": question.question_id,
                    "source": question.source,
                    "reference_count": reference_count,
                    "leaking_removed": removed,
                    "patch_seconds": patch_result.elapsed_seconds,
                    "teacher_seconds": patch_result.teacher_seconds,
                    "student_seconds": patch_result.student_seconds,
                    "solve_seconds": patch_result.solve_seconds,
                    "student_forward_count": patch_result.student_forward_count,
                    "solver_device": patch_result.solver_device,
                    "patch_bytes": patcher.bytes_used(),
                    "none_margin": none_score.margin,
                    "patch_margin": patch_score.margin,
                    "old_context_margin": old_score.margin,
                    "delta_patch": none_score.margin - patch_score.margin,
                    "delta_context": none_score.margin - old_score.margin,
                    "dropped_patch": none_dropped,
                    "dropped_context": old_dropped,
                    "patch_input_tokens": none_tokens,
                    "context_input_tokens": old_tokens,
                    "fallbacks": sum(bool(stat.fallback) for stat in patch_result.stats),
                    "run_commit": metadata["commit"],
                    "source_tier": (source_tiers or {}).get(question.source, "unclassified"),
                }
            )
        finally:
            patcher.close()
        _append_rows(csv_path, rows[initial_row_count:])
        completed.add(question.question_id)
        initial_row_count = len(rows)
    _append_rows(csv_path, rows[initial_row_count:])
    summary: dict[str, Any] = {"metadata": metadata, "sources": {}}
    for source in sorted({row["source"] for row in rows}):
        selected = [row for row in rows if row["source"] == source]
        patch_interval = bootstrap_mean(
            [float(row["delta_patch"]) for row in selected],
            samples=BOOTSTRAP_SAMPLES,
            seed=SEED,
        )
        context_interval = bootstrap_mean(
            [float(row["delta_context"]) for row in selected],
            samples=BOOTSTRAP_SAMPLES,
            seed=SEED,
        )
        side_effect_abs = abs(_side_effect(model, tokenizer, side_effect_prompts)) if side_effect_prompts else 0.0
        decision = stage_b_decision(
            delta_patch_mean=float(patch_interval["mean"]),
            delta_patch_low=float(patch_interval["low"]),
            delta_context_mean=float(context_interval["mean"]),
            side_effect_abs=side_effect_abs,
        )
        summary["sources"][source] = {
            "n": len(selected),
            "delta_patch": patch_interval,
            "delta_context": context_interval,
            "side_effect_abs": side_effect_abs,
            "decision": decision,
        }
    if rules_summary is not None:
        summary["sources"][SOURCE_RULES] = rules_summary
    write_json(output_dir / "stage_b_summary.json", summary)
    write_stage_note(output_dir, "b", summary, metadata)
    return summary


def _select_other_questions(
    questions: list[Question],
    *,
    source_tiers: dict[str, str] | None,
    effective_ids: set[str] | None,
) -> list[Question]:
    grouped: dict[str, list[Question]] = defaultdict(list)
    for question in questions:
        if question.source == SOURCE_RULES:
            continue
        if source_tiers is not None and source_tiers.get(question.source) == "none":
            continue
        if effective_ids is not None and question.question_id not in effective_ids:
            continue
        grouped[question.source].append(question)
    rng = random.Random(SEED)
    ordered_sources = (
        "pippa_state",
        "knowledge_update_distractor",
        "knowledge_update_oracle",
    )
    selected: list[Question] = []
    for source in ordered_sources:
        values = grouped.get(source, [])
        selected.extend(rng.sample(values, min(16, len(values))) if values else [])
    return selected


def _run_rules_b3(
    model,
    tokenizer,
    questions: list[Question],
    output_dir: Path,
    *,
    side_effect_prompts: Sequence[tuple[Sequence[Message], str]],
) -> dict[str, Any]:
    csv_path = output_dir / "stage_b_rules_b3.csv"
    rows: list[dict[str, Any]] = []
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    initial_row_count = len(rows)
    completed = {
        (row.get("base_question_id"), row.get("reference_set"))
        for row in rows
    }
    demonstration_stats = []
    demonstration_cache = output_dir / "reference_cache"
    for reference_set in ("demonstration", "default"):
        include_demo = reference_set == "demonstration"
        reference_questions = (
            questions
            if include_demo
            else [question for question in questions if question.notes.get("arrangement") == "hold"]
        )
        for base_question in reference_questions:
            if (base_question.question_id, reference_set) in completed:
                continue
            patcher = Patcher(model)
            try:
                reference_start = time.monotonic()
                cache_path = demonstration_cache / f"{base_question.question_id}-{reference_set}.jsonl"
                references, removed = references_for_sessions(
                    model,
                    tokenizer,
                    base_question.old_sessions,
                    system_prompt=base_question.system_prompt,
                    eval_question=base_question.question,
                    include_self_study=True,
                    rule_question=base_question,
                    include_rule_demo=include_demo,
                    cache_path=cache_path,
                    reuse_cache_path=(
                        demonstration_cache / f"{base_question.question_id}-demonstration.jsonl"
                        if reference_set == "default"
                        else None
                    ),
                )
                if not references:
                    raise ValueError(f"No non-leaking references for {base_question.question_id}")
                reference_generation_seconds = time.monotonic() - reference_start
                patch_result = fit_reference_patch(
                    model,
                    tokenizer,
                    patcher,
                    references,
                    method="patchkv",
                )
                patch_dir = output_dir / "patch_cache"
                patch_dir.mkdir(parents=True, exist_ok=True)
                save_tensors(
                    {layer: tensor.detach().cpu() for layer, tensor in patcher.patches.items()},
                    patch_dir / f"{base_question.question_id}-{reference_set}.pt",
                )
                reference_count = len(references)
                demo_text = next(
                    (reference.suffix_text for reference in references if reference.kind == "rule_demo"),
                    "",
                )
                if include_demo:
                    overlap = demo_trigger_overlap(demo_text)
                    demonstration_stats.append(
                        {
                            "question_id": base_question.question_id,
                            "reference_set": reference_set,
                            "demo_chars": len(demo_text),
                            "tokens": len(tokenizer(demo_text, add_special_tokens=False).input_ids) if demo_text else 0,
                            **overlap,
                        }
                    )
                for variant in rule_trigger_variants(base_question):
                    none_messages = build_state_messages(variant, "none", tokenizer)[0]
                    old_messages = build_state_messages(variant, "old", tokenizer)[0]
                    patch_score = _score_messages(model, tokenizer, none_messages, variant)
                    patch_snapshot = dict(patcher.patches)
                    patcher.clear()
                    none_score = _score_messages(model, tokenizer, none_messages, variant)
                    old_score = _score_messages(model, tokenizer, old_messages, variant)
                    for layer, tensor in patch_snapshot.items():
                        patcher.set_patch(layer, tensor)
                    rows.append(
                        {
                            "question_id": variant.question_id,
                            "base_question_id": base_question.question_id,
                            "source": SOURCE_RULES,
                            "trigger_variant": variant.notes.get("trigger_variant"),
                            "ritual_type": variant.notes.get("ritual_type"),
                            "arrangement": variant.notes.get("arrangement"),
                            "reference_set": reference_set,
                            "reference_count": reference_count,
                            "leaking_removed": removed,
                            "patch_seconds": patch_result.elapsed_seconds,
                            "teacher_seconds": patch_result.teacher_seconds,
                            "student_seconds": patch_result.student_seconds,
                            "solve_seconds": patch_result.solve_seconds,
                            "student_forward_count": patch_result.student_forward_count,
                            "solver_device": patch_result.solver_device,
                            "reference_generation_seconds": reference_generation_seconds,
                            "patch_bytes": patcher.bytes_used(),
                            "none_margin": none_score.margin,
                            "patch_margin": patch_score.margin,
                            "old_context_margin": old_score.margin,
                            "delta_patch": none_score.margin - patch_score.margin,
                            "delta_context": none_score.margin - old_score.margin,
                            "run_commit": run_metadata(model, tokenizer)["commit"],
                        }
                    )
            finally:
                patcher.close()
            _append_rows(csv_path, rows[initial_row_count:])
            completed.add((base_question.question_id, reference_set))
            initial_row_count = len(rows)
    _append_rows(csv_path, rows[initial_row_count:])
    return _rules_b3_summary(rows, output_dir, demonstration_stats)


def _rules_b3_summary(
    rows: list[dict[str, Any]],
    output_dir: Path,
    demonstration_stats: list[dict[str, Any]],
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "reference_sets": {},
        "phrases": {},
        "selected_reference_set": None,
    }
    for reference_set in ("default", "demonstration"):
        selected = [row for row in rows if row["reference_set"] == reference_set]
        segment_count = len({row["base_question_id"] for row in selected})
        paraphrase = [row for row in selected if str(row["trigger_variant"]).startswith("paraphrase-")]
        all_rows = selected
        patch_mean = bootstrap_mean(
            [float(row["delta_patch"]) for row in all_rows],
            samples=BOOTSTRAP_SAMPLES,
            seed=SEED,
        )
        context_mean = bootstrap_mean(
            [float(row["delta_context"]) for row in all_rows],
            samples=BOOTSTRAP_SAMPLES,
            seed=SEED,
        )
        paraphrase_patch = bootstrap_mean(
            [float(row["delta_patch"]) for row in paraphrase],
            samples=BOOTSTRAP_SAMPLES,
            seed=SEED,
        )
        paraphrase_context = bootstrap_mean(
            [float(row["delta_context"]) for row in paraphrase],
            samples=BOOTSTRAP_SAMPLES,
            seed=SEED,
        )
        decision = stage_b_decision(
            delta_patch_mean=float(paraphrase_patch["mean"]),
            delta_patch_low=float(paraphrase_patch["low"]),
            delta_context_mean=float(paraphrase_context["mean"]),
            side_effect_abs=0.0,
        )
        summary["reference_sets"][reference_set] = {
            "segment_count": segment_count,
            "all": {
                "delta_patch": patch_mean,
                "delta_context": context_mean,
            },
            "paraphrase": {
                "delta_patch": paraphrase_patch,
                "delta_context": paraphrase_context,
            },
            "decision": decision,
        }
    summary["selected_reference_set"] = max(
        ("default", "demonstration"),
        key=lambda value: float(summary["reference_sets"][value]["paraphrase"]["delta_patch"]["mean"]),
    )
    summary["demonstration_stats"] = demonstration_stats
    summary["decision"] = {"passed": any(values["decision"]["passed"] for values in summary["reference_sets"].values())}
    summary["path"] = str(output_dir / "stage_b_rules_b3.csv")
    return summary


def _old_recall_messages(question: Question, limit: int = 5) -> list[str]:
    candidates = [
        message.content
        for session in question.old_sessions
        for message in session.messages
        if message.role == "user" and not message.has_answer and message.content.strip()
    ]
    return candidates[-limit:]


def _messages_for_recall(
    question: Question,
    variant: str,
    recall: str,
    tokenizer,
) -> list[Message]:
    messages, _, _ = build_state_messages(question, variant, tokenizer)
    return [*messages[:-1], Message("user", recall)]


def run_stage_c(
    model,
    tokenizer,
    questions: list[Question],
    output_dir: Path,
    *,
    source_tiers: dict[str, str] | None = None,
    rules_reference_set: str = "default",
    effective_ids: set[str] | None = None,
    rules_patch_dir: Path | None = None,
) -> dict[str, Any]:
    metadata = run_metadata(model, tokenizer)
    questions = [
        question
        for question in questions
        if (source_tiers is None or source_tiers.get(question.source) != "none")
        and (effective_ids is None or question.question_id in effective_ids)
    ]
    questions = [
        *[
            variant
            for question in questions
            if question.source == SOURCE_RULES
            for variant in rule_trigger_variants(question, include_original=False)
        ],
        *[question for question in questions if question.source != SOURCE_RULES],
    ]
    rows: list[dict[str, Any]] = []
    recall_rows: list[dict[str, Any]] = []
    status_path = output_dir / "stage_c_status.csv"
    recall_path = output_dir / "stage_c_recall.csv"
    if status_path.exists():
        with status_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    if recall_path.exists():
        with recall_path.open("r", encoding="utf-8", newline="") as handle:
            recall_rows = list(csv.DictReader(handle))
    initial_status_count = len(rows)
    initial_recall_count = len(recall_rows)
    completed = {str(row["question_id"]) for row in rows}
    for question in questions:
        if question.question_id in completed:
            continue
        if not question.stale_answer:
            continue
        if question.source == SOURCE_RULES and question.notes.get("arrangement") not in {
            "modify",
            "withdraw",
        }:
            continue
        patcher = Patcher(model)
        try:
            if question.source == SOURCE_RULES and rules_patch_dir is not None:
                base_id = str(question.notes.get("base_question_id", question.question_id))
                patch_path = rules_patch_dir / f"{base_id}-{rules_reference_set}.pt"
                if not patch_path.exists():
                    raise FileNotFoundError(f"Missing reusable B3 patch for {base_id}: {patch_path}")
                reusable = load_tensors(patch_path)
                for layer, tensor in reusable.items():
                    patcher.set_patch(layer, tensor)
                patch_result = PatchResult(
                    patches={},
                    stats=[],
                    elapsed_seconds=0.0,
                    method="reused_b3",
                )
                reference_count = 0
                removed = 0
            else:
                patch_result, reference_count, removed = _fit_old_patch(
                    model,
                    tokenizer,
                    question,
                    patcher,
                    include_rule_demo=(question.source == SOURCE_RULES and rules_reference_set == "demonstration"),
                    cache_path=(output_dir / "reference_cache" / f"{question.question_id}-{rules_reference_set}.jsonl"),
                )
            patch_snapshot = dict(patcher.patches)
            messages: dict[str, list[Message]] = {
                "full": build_state_messages(question, "full", tokenizer)[0],
                "new": build_state_messages(question, "new", tokenizer)[0],
                "patch": build_state_messages(question, "none", tokenizer)[0],
            }
            scores: dict[str, Any] = {}
            scores["d"] = _score_messages(model, tokenizer, messages["patch"], question)
            patcher.clear()
            scores["a"] = _score_messages(model, tokenizer, messages["full"], question)
            scores["c"] = _score_messages(model, tokenizer, messages["new"], question)
            for layer, tensor in patch_snapshot.items():
                patcher.set_patch(layer, tensor)
            b_messages = build_state_messages(question, "new", tokenizer)[0]
            scores["b"] = _score_messages(model, tokenizer, b_messages, question)
            q_recall: list[dict[str, float]] = []
            for recall_text in _old_recall_messages(question):
                generated = _generate_recall_answer(
                    model,
                    tokenizer,
                    question,
                    recall_text,
                )
                if not generated:
                    continue
                method_scores: dict[str, float] = {}
                token_counts: dict[str, int] = {}
                full_messages = _messages_for_recall(question, "full", recall_text, tokenizer)
                new_messages = _messages_for_recall(question, "new", recall_text, tokenizer)
                none_messages = _messages_for_recall(question, "none", recall_text, tokenizer)
                patcher.clear()
                for name, current_messages in (
                    ("a", full_messages),
                    ("c", new_messages),
                ):
                    score = score_candidates(
                        model,
                        tokenizer,
                        current_messages,
                        [generated],
                        "{c}",
                    )[0]
                    method_scores[name] = score.sum_logprob
                    token_counts[name] = score.num_tokens
                for layer, tensor in patch_snapshot.items():
                    patcher.set_patch(layer, tensor)
                for name, current_messages in (
                    ("b", new_messages),
                    ("d", none_messages),
                ):
                    score = score_candidates(
                        model,
                        tokenizer,
                        current_messages,
                        [generated],
                        "{c}",
                    )[0]
                    method_scores[name] = score.sum_logprob
                    token_counts[name] = score.num_tokens
                denominator = method_scores["a"] - method_scores["c"]
                q_recall.append(
                    {
                        "patch_minus_window_sum": method_scores["b"] - method_scores["c"],
                        "no_prior_minus_window_sum": method_scores["d"] - method_scores["c"],
                        "full_minus_window_sum": denominator,
                        "tokens": float(token_counts["a"]),
                    }
                )
            rows.append(
                {
                    "question_id": question.question_id,
                    "source": question.source,
                    "reference_count": reference_count,
                    "leaking_removed": removed,
                    "patch_seconds": patch_result.elapsed_seconds,
                    "a_margin": scores["a"].margin,
                    "b_margin": scores["b"].margin,
                    "c_margin": scores["c"].margin,
                    "d_margin": scores["d"].margin,
                    "b_minus_a": scores["b"].margin - scores["a"].margin,
                    "a_stale_b_current": int(scores["a"].margin <= 0 < scores["b"].margin),
                    "a_current_b_stale": int(scores["a"].margin > 0 >= scores["b"].margin),
                    "run_commit": metadata["commit"],
                    "source_tier": (source_tiers or {}).get(question.source, "unclassified"),
                }
            )
            patch_numerator = sum(item["patch_minus_window_sum"] for item in q_recall)
            no_prior_numerator = sum(item["no_prior_minus_window_sum"] for item in q_recall)
            denominator = sum(item["full_minus_window_sum"] for item in q_recall)
            if denominator:
                recall_rows.append(
                    {
                        "question_id": question.question_id,
                        "source": question.source,
                        "rec_b": patch_numerator / denominator,
                        "rec_d": no_prior_numerator / denominator,
                        "patch_minus_window_sum": patch_numerator,
                        "full_minus_window_sum": denominator,
                        "run_commit": metadata["commit"],
                        "source_tier": (source_tiers or {}).get(question.source, "unclassified"),
                    }
                )
        finally:
            patcher.close()
        _append_rows(status_path, rows[initial_status_count:])
        _append_rows(recall_path, recall_rows[initial_recall_count:])
        completed.add(question.question_id)
        initial_status_count = len(rows)
        initial_recall_count = len(recall_rows)
    _append_rows(status_path, rows[initial_status_count:])
    _append_rows(recall_path, recall_rows[initial_recall_count:])
    return _stage_c_summary(rows, recall_rows, output_dir, metadata)


def _stage_c_summary(
    rows: list[dict[str, Any]],
    recall_rows: list[dict[str, Any]],
    output_dir: Path,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    summary: dict[str, Any] = {"metadata": metadata, "sources": {}}
    for source in sorted({row["source"] for row in rows}):
        source_rows = [row for row in rows if row["source"] == source]
        source_recall = [row for row in recall_rows if row["source"] == source]
        c1 = paired_bootstrap_difference(
            [float(row["b_margin"]) for row in source_rows],
            [float(row["a_margin"]) for row in source_rows],
            samples=BOOTSTRAP_SAMPLES,
            seed=SEED,
        )
        c2 = bootstrap_mean(
            [float(row["rec_b"]) for row in source_recall],
            samples=BOOTSTRAP_SAMPLES,
            seed=SEED,
        )
        decision = stage_c_decision(
            c1_difference_high=float(c1["high"]),
            c2_recovery_low=float(c2["low"]),
        )
        summary["sources"][source] = {
            "status_n": len(source_rows),
            "recall_n": len(source_recall),
            "c1_b_minus_a": c1,
            "c2_rec_b": c2,
            "decision": decision,
        }
    write_json(output_dir / "stage_c_summary.json", summary)
    write_stage_note(output_dir, "c", summary, metadata)
    return summary


def _generate_recall_answer(model, tokenizer, question: Question, recall: str) -> str:
    from seahaze.scoring import generate_text

    messages, _, _ = build_state_messages(question, "full", tokenizer)
    prompt = Message(
        "user",
        (f"Earlier the user said the following. Continue naturally and recall the relevant details.\n\n{recall}"),
    )
    return generate_text(
        model,
        tokenizer,
        [*messages[:-1], prompt],
        max_new_tokens=48,
        temperature=1.0,
        do_sample=True,
    )
