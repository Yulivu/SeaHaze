from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from seahaze.constants import (
    BOOTSTRAP_SAMPLES,
    D_FIRST_CONTROLS,
    D_METHODS,
    SEED,
    SOURCE_PIPPA,
    SOURCE_RULES,
)
from seahaze.decisions import stage_d_decision
from seahaze.estimator import EstimatorMemory
from seahaze.fast_patching import fit_references_fast
from seahaze.inputs import build_state_messages, pippa_eval_window
from seahaze.metrics import bootstrap_mean, paired_bootstrap_difference
from seahaze.patch_references import references_for_sessions
from seahaze.patching import Patcher, fit_reference_patch, transformer_layers
from seahaze.provenance import run_metadata, write_stage_note
from seahaze.rules import ritual_context_system, rule_trigger_variants
from seahaze.schema import Message, Question, Session
from seahaze.scoring import generate_text, score_candidates, score_preference
from seahaze.text import normalize_answer, write_json

CONTROLS = D_FIRST_CONTROLS
RITUAL_CONTROLS = ("ritual_ideal", "ritual_append")


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["question_id"])
        writer.writeheader()
        writer.writerows(rows)


def _memory_for(model) -> EstimatorMemory:
    widths = {index: layer.mlp.down_proj.weight.shape[1] for index, layer in enumerate(transformer_layers(model))}
    return EstimatorMemory(widths, storage="cpu")


def _clone_patches(patches: dict[int, Any]) -> dict[int, Any]:
    return {layer: tensor.detach().cpu().clone() for layer, tensor in patches.items()}


def _clone_memory(memory: EstimatorMemory) -> EstimatorMemory:
    return EstimatorMemory(
        dimensions=dict(memory.dimensions),
        storage="cpu",
        values={layer: tensor.detach().cpu().clone() for layer, tensor in memory.values.items()},
    )


def _install_state(
    patcher: Patcher,
    memory: EstimatorMemory,
    patches: dict[int, Any],
    memory_state: EstimatorMemory,
) -> None:
    patcher.clear()
    for layer, tensor in patches.items():
        patcher.set_patch(layer, tensor.to(patcher.model.device))
    memory.values = {layer: tensor.detach().cpu().clone() for layer, tensor in memory_state.values.items()}


def _fit_session(
    model,
    tokenizer,
    patcher: Patcher,
    memory: EstimatorMemory,
    question: Question,
    session: Session,
    method: str,
    include_rule_demo: bool = False,
    cache_path: Path | None = None,
):
    references, removed = references_for_sessions(
        model,
        tokenizer,
        [session],
        system_prompt=question.system_prompt,
        eval_question=question.question,
        include_self_study=True,
        rule_question=question if question.source == SOURCE_RULES else None,
        include_rule_demo=include_rule_demo,
        cache_path=cache_path,
    )
    if not references:
        raise ValueError(f"No patch references after leakage filtering: {question.question_id}")
    result = (
        fit_references_fast(
            model,
            tokenizer,
            patcher,
            references,
            method=method,
            memory=memory,
        )
        if model.device.type == "cuda"
        else fit_reference_patch(
            model,
            tokenizer,
            patcher,
            references,
            method=method,
            memory=memory,
        )
    )
    return result, removed


def _evaluation_messages(question: Question, tokenizer) -> list[Message]:
    if question.source == SOURCE_PIPPA:
        return pippa_eval_window(question)
    return build_state_messages(question, "none", tokenizer)[0]


def _status_score(model, tokenizer, question: Question, messages: Sequence[Message]):
    if not question.stale_answer:
        raise ValueError("Stale answer required")
    return score_preference(
        model,
        tokenizer,
        messages,
        question.current_answer,
        question.stale_answer,
        question.candidate_frame,
    )


def _rules_generation_result(
    model,
    tokenizer,
    question: Question,
    messages: Sequence[Message],
) -> str | None:
    if question.source != SOURCE_RULES:
        return None
    generated = generate_text(
        model,
        tokenizer,
        messages,
        max_new_tokens=48,
        temperature=0.0,
    )
    normalized = normalize_answer(generated)
    correct = normalize_answer(question.current_answer)
    wrong = normalize_answer(question.stale_answer or "")
    if normalized.startswith(correct):
        return "correct"
    if normalized.startswith(wrong):
        return "wrong"
    return "neither"


def _summary_memory(model, tokenizer, question: Question) -> str:
    memory = ""
    for session in question.all_sessions:
        session_text = "\n".join(
            f"{'User' if message.role == 'user' else 'Assistant'}: {message.content}"
            for message in session.messages
            if message.role != "system"
        )
        prompt = f"""Here is the current memory about the user and the conversation so far:
{memory}

Here is a new conversation session:
{session_text}

Update the memory. Keep facts that are still true. When a fact has changed, replace the old value with the new one.
Keep important events and how the relationship developed. Write at most 700 words."""
        memory = generate_text(
            model,
            tokenizer,
            [Message("user", prompt)],
            max_new_tokens=1024,
            temperature=0.0,
        )
    return memory


def _bm25_memory(question: Question, tokenizer, *, budget: int = 1024) -> str:
    messages = [
        message for session in question.all_sessions for message in session.messages if message.role != "system"
    ]
    if not messages:
        return ""
    corpus = [message.content.casefold().split() for message in messages]
    query = (f"{question.question} {question.stale_answer or ''} {question.current_answer}").casefold().split()
    scores = BM25Okapi(corpus).get_scores(query)
    ranking = sorted(range(len(messages)), key=lambda index: scores[index], reverse=True)
    selected: list[int] = []
    used = 0
    for index in ranking:
        tokens = len(tokenizer(messages[index].content, add_special_tokens=False).input_ids)
        if selected and used + tokens > budget:
            continue
        selected.append(index)
        used += tokens
        if used >= budget:
            break
    return "\n".join(
        f"{'User' if messages[index].role == 'user' else 'Assistant'}: {messages[index].content}"
        for index in sorted(selected)
    )


def _control_messages(
    model,
    tokenizer,
    question: Question,
    control: str,
    *,
    summary: str | None = None,
    bm25: str | None = None,
) -> list[Message]:
    if control == "full_context":
        return build_state_messages(question, "full", tokenizer)[0]
    if control == "last_session":
        last = question.all_sessions[-1]
        temporary = Question(
            question_id=question.question_id,
            source=question.source,
            question=question.question,
            current_answer=question.current_answer,
            stale_answer=question.stale_answer,
            system_prompt=question.system_prompt,
            old_sessions=[],
            new_sessions=[last],
            question_date=question.question_date,
            candidate_frame=question.candidate_frame,
        )
        return build_state_messages(temporary, "full", tokenizer)[0]
    messages = _evaluation_messages(question, tokenizer)
    if control == "recursive_summary":
        system = messages[0]
        system = Message("system", f"{system.content}\n\n{summary or ''}")
        return [system, *messages[1:]]
    if control == "bm25_1024":
        system = messages[0]
        system = Message("system", f"{system.content}\n\nRelevant earlier messages:\n{bm25 or ''}")
        return [system, *messages[1:]]
    if control in RITUAL_CONTROLS:
        if question.source != SOURCE_RULES:
            raise ValueError("Ritual controls require a ritual question")
        control_name = "ideal" if control == "ritual_ideal" else "append"
        temporary = Question(
            question_id=question.question_id,
            source=question.source,
            question=question.question,
            current_answer=question.current_answer,
            stale_answer=question.stale_answer,
            system_prompt=ritual_context_system(question, control_name),
            old_sessions=[],
            new_sessions=question.all_sessions,
            candidate_frame=question.candidate_frame,
            notes=dict(question.notes),
        )
        return build_state_messages(temporary, "full", tokenizer)[0]
    if control == "patchkv_once":
        return messages
    raise ValueError(f"Unknown control: {control}")


def _recall_texts(question: Question, upto: int, limit: int = 5) -> list[str]:
    sessions = question.all_sessions[:upto]
    values = [
        message.content
        for session in sessions
        for message in session.messages
        if message.role == "user" and not message.has_answer and message.content.strip()
    ]
    return values[-limit:]


def _recall_prompt(text: str) -> Message:
    return Message(
        "user",
        f"Earlier the user mentioned:\n{text}\nContinue naturally and recall the relevant details.",
    )


def _run_method(
    model,
    tokenizer,
    question: Question,
    method: str,
    shared_first: tuple[dict[int, Any], EstimatorMemory] | None,
    recall_cases: Sequence[dict[str, Any]],
    include_rule_demo: bool = False,
    reference_cache_dir: Path | None = None,
) -> tuple[dict[str, Any], tuple[dict[int, Any], EstimatorMemory], dict[str, Any] | None]:
    patcher = Patcher(model)
    memory = _memory_for(model)
    write_seconds: list[float] = []
    removed_total = 0
    try:
        first_patches: dict[int, Any] = {}
        first_memory = _clone_memory(memory)
        if method == "independent_add":
            cumulative: dict[int, Any] = {}
            if shared_first is not None:
                cumulative, _ = shared_first
                cumulative = _clone_patches(cumulative)
                first_patches = _clone_patches(cumulative)
            for session_index, session in enumerate(question.all_sessions, start=1):
                if session_index == 1 and cumulative:
                    continue
                patcher.clear()
                local_memory = _memory_for(model)
                result, removed = _fit_session(
                    model,
                    tokenizer,
                    patcher,
                    local_memory,
                    question,
                    session,
                    "no_prior",
                    include_rule_demo=include_rule_demo,
                    cache_path=(
                        reference_cache_dir / f"{question.question_id}-s{session_index}-{method}.jsonl"
                        if reference_cache_dir is not None
                        else None
                    ),
                )
                write_seconds.append(result.elapsed_seconds)
                removed_total += removed
                for layer, tensor in patcher.patches.items():
                    cumulative[layer] = (
                        tensor.detach().cpu() if layer not in cumulative else cumulative[layer] + tensor.detach().cpu()
                    )
                if session_index == 1:
                    first_patches = _clone_patches(cumulative)
            _install_state(patcher, memory, cumulative, memory)
        else:
            for session_index, session in enumerate(question.all_sessions, start=1):
                if session_index == 1 and shared_first is not None:
                    patches, memory_state = shared_first
                    _install_state(patcher, memory, patches, memory_state)
                    first_patches = _clone_patches(patcher.patches)
                    first_memory = _clone_memory(memory)
                    continue
                result, removed = _fit_session(
                    model,
                    tokenizer,
                    patcher,
                    memory,
                    question,
                    session,
                    method if session_index > 1 else "patchkv",
                    include_rule_demo=include_rule_demo,
                    cache_path=(
                        reference_cache_dir / f"{question.question_id}-s{session_index}-{method}.jsonl"
                        if reference_cache_dir is not None
                        else None
                    ),
                )
                write_seconds.append(result.elapsed_seconds)
                removed_total += removed
                if session_index == 1:
                    first_patches = _clone_patches(patcher.patches)
                    first_memory = _clone_memory(memory)
        evaluation = _evaluation_messages(question, tokenizer)
        status = _status_score(model, tokenizer, question, evaluation)
        method_numerator = 0.0
        denominator = 0.0
        for case in recall_cases:
            recall_message = _recall_prompt(str(case["text"]))
            generated = str(case["generated"])
            method_score = score_candidates(
                model,
                tokenizer,
                [*evaluation[:-1], recall_message],
                [generated],
                "{c}",
            )[0]
            patches_snapshot = _clone_patches(patcher.patches)
            patcher.clear()
            window_score = score_candidates(
                model,
                tokenizer,
                [*evaluation[:-1], recall_message],
                [generated],
                "{c}",
            )[0]
            _install_state(patcher, memory, patches_snapshot, memory)
            method_numerator += method_score.sum_logprob - window_score.sum_logprob
            denominator += float(case["full_minus_window"])
        recovery = method_numerator / denominator if denominator else float("nan")
        status_row = {
            "question_id": question.question_id,
            "source": question.source,
            "method": method,
            "sessions": len(question.all_sessions),
            "margin": status.margin,
            "stale_biased": int(status.stale_biased),
            "write_seconds_mean": statistics.fmean(write_seconds) if write_seconds else 0.0,
            "patch_bytes": patcher.bytes_used(),
            "memory_bytes": memory.bytes_used(),
            "leaking_removed": removed_total,
            "ritual_type": question.notes.get("ritual_type"),
            "arrangement": question.notes.get("arrangement"),
            "generation_result": _rules_generation_result(
                model,
                tokenizer,
                question,
                evaluation,
            ),
        }
        recall_row = {
            "question_id": question.question_id,
            "source": question.source,
            "method": method,
            "recovery": recovery,
            "method_minus_window_sum": method_numerator,
            "full_minus_window_sum": denominator,
        }
        return status_row, (first_patches, first_memory), recall_row
    finally:
        patcher.close()


def _run_control(
    model,
    tokenizer,
    question: Question,
    control: str,
    recall_cases: Sequence[dict[str, Any]],
    *,
    include_rule_demo: bool = False,
    summary: str | None = None,
    bm25: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    patcher = Patcher(model)
    try:
        if control == "patchkv_once":
            references, removed = references_for_sessions(
                model,
                tokenizer,
                question.all_sessions,
                system_prompt=question.system_prompt,
                eval_question=question.question,
                include_self_study=True,
                rule_question=question if question.source == SOURCE_RULES else None,
                include_rule_demo=include_rule_demo,
            )
            result = fit_reference_patch(
                model,
                tokenizer,
                patcher,
                references,
                method="patchkv",
            )
        else:
            removed = 0
            result = None
        messages = _control_messages(
            model,
            tokenizer,
            question,
            control,
            summary=summary,
            bm25=bm25,
        )
        score = _status_score(model, tokenizer, question, messages)
        status_row = {
            "question_id": question.question_id,
            "source": question.source,
            "method": control,
            "sessions": len(question.all_sessions),
            "margin": score.margin,
            "stale_biased": int(score.stale_biased),
            "write_seconds_mean": result.elapsed_seconds if result else 0.0,
            "patch_bytes": patcher.bytes_used(),
            "memory_bytes": 0,
            "leaking_removed": removed,
            "ritual_type": question.notes.get("ritual_type"),
            "arrangement": question.notes.get("arrangement"),
            "generation_result": _rules_generation_result(
                model,
                tokenizer,
                question,
                messages,
            ),
        }
        method_numerator = 0.0
        denominator = 0.0
        patch_snapshot = _clone_patches(patcher.patches)
        for case in recall_cases:
            recall_message = _recall_prompt(str(case["text"]))
            generated = str(case["generated"])
            method_score = score_candidates(
                model,
                tokenizer,
                [*messages[:-1], recall_message],
                [generated],
                "{c}",
            )[0]
            patcher.clear()
            window_score = score_candidates(
                model,
                tokenizer,
                [
                    *_evaluation_messages(question, tokenizer)[:-1],
                    recall_message,
                ],
                [generated],
                "{c}",
            )[0]
            for layer, tensor in patch_snapshot.items():
                patcher.set_patch(layer, tensor)
            method_numerator += method_score.sum_logprob - window_score.sum_logprob
            denominator += float(case["full_minus_window"])
        recall_row = (
            {
                "question_id": question.question_id,
                "source": question.source,
                "method": control,
                "recovery": method_numerator / denominator,
                "method_minus_window_sum": method_numerator,
                "full_minus_window_sum": denominator,
            }
            if denominator
            else None
        )
        return status_row, recall_row
    finally:
        patcher.close()


def _prepare_recall_cases(
    model,
    tokenizer,
    question: Question,
) -> list[dict[str, Any]]:
    window_messages = _evaluation_messages(question, tokenizer)
    full_messages = build_state_messages(question, "full", tokenizer)[0]
    cases: list[dict[str, Any]] = []
    for text in _recall_texts(question, len(question.all_sessions)):
        recall_message = _recall_prompt(text)
        generated = generate_text(
            model,
            tokenizer,
            [*full_messages[:-1], recall_message],
            max_new_tokens=48,
            temperature=1.0,
            do_sample=True,
        )
        if not generated:
            continue
        full_score = score_candidates(
            model,
            tokenizer,
            [*full_messages[:-1], recall_message],
            [generated],
            "{c}",
        )[0]
        window_score = score_candidates(
            model,
            tokenizer,
            [*window_messages[:-1], recall_message],
            [generated],
            "{c}",
        )[0]
        cases.append(
            {
                "text": text,
                "generated": generated,
                "full_minus_window": full_score.sum_logprob - window_score.sum_logprob,
            }
        )
    return cases


def run_stage_d(
    model,
    tokenizer,
    questions: list[Question],
    output_dir: Path,
    *,
    source_tiers: dict[str, str] | None = None,
    rules_reference_set: str = "default",
    effective_ids: set[str] | None = None,
) -> dict[str, Any]:
    metadata = run_metadata(model, tokenizer)
    questions = _stage_d_subset(questions)
    if effective_ids is not None:
        questions = [question for question in questions if question.question_id in effective_ids]
    questions = [
        *[
            variant
            for question in questions
            if question.source == SOURCE_RULES
            for variant in rule_trigger_variants(question, include_original=False)
        ],
        *[question for question in questions if question.source != SOURCE_RULES],
    ]
    if source_tiers is not None and source_tiers.get(SOURCE_RULES) == "none":
        questions = []
    status_rows: list[dict[str, Any]] = []
    recall_rows: list[dict[str, Any]] = []
    for question in questions:
        if not question.stale_answer or not question.all_sessions:
            continue
        summary = _summary_memory(model, tokenizer, question)
        bm25 = _bm25_memory(question, tokenizer)
        recall_cases = _prepare_recall_cases(model, tokenizer, question)
        shared_first: tuple[dict[int, Any], EstimatorMemory] | None = None
        for method in D_METHODS:
            row, first_state, recall_row = _run_method(
                model,
                tokenizer,
                question,
                method,
                shared_first,
                recall_cases,
                include_rule_demo=(question.source == SOURCE_RULES and rules_reference_set == "demonstration"),
                reference_cache_dir=output_dir / "reference_cache",
            )
            if shared_first is None:
                shared_first = first_state
            status_rows.append(row)
            if recall_row is not None and math.isfinite(float(recall_row["recovery"])):
                recall_rows.append(recall_row)
        controls = CONTROLS + (RITUAL_CONTROLS if question.source == SOURCE_RULES else ())
        for control in controls:
            status_row, recall_row = _run_control(
                model,
                tokenizer,
                question,
                control,
                recall_cases,
                include_rule_demo=(question.source == SOURCE_RULES and rules_reference_set == "demonstration"),
                summary=summary,
                bm25=bm25,
            )
            status_rows.append(status_row)
            if recall_row is not None and math.isfinite(float(recall_row["recovery"])):
                recall_rows.append(recall_row)
    for row in status_rows:
        row["run_commit"] = metadata["commit"]
    for row in recall_rows:
        row["run_commit"] = metadata["commit"]
    _write_rows(output_dir / "stage_d_status.csv", status_rows)
    _write_rows(output_dir / "stage_d_recall.csv", recall_rows)
    summary: dict[str, Any] = {
        "metadata": metadata,
        "sources": {},
    }
    for source in sorted({row["source"] for row in status_rows}):
        pseudo = _stage_d_source_summary(
            source,
            [row for row in status_rows if row["source"] == source],
            [row for row in recall_rows if row["source"] == source],
        )
        summary["sources"][source] = pseudo
    write_json(output_dir / "stage_d_summary.json", summary)
    write_stage_note(output_dir, "d", summary, metadata)
    return summary


def _stage_d_subset(questions: list[Question]) -> list[Question]:
    rules: list[Question] = []
    for ritual_type in ("goodnight", "return"):
        for arrangement in ("hold", "modify", "withdraw"):
            cell = [
                question
                for question in questions
                if question.source == SOURCE_RULES
                and question.notes.get("ritual_type") == ritual_type
                and question.notes.get("arrangement") == arrangement
            ]
            rules.extend(cell[:3])
    return rules


def _stage_d_source_summary(
    source: str,
    status_rows: list[dict[str, Any]],
    recall_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    by_method: dict[str, dict[str, float]] = defaultdict(dict)
    for row in status_rows:
        by_method[str(row["method"])][str(row["question_id"])] = float(row["margin"])
    if source == SOURCE_RULES:
        no_prior = by_method.get("no_prior", {})
        full = by_method.get("full_context", {})
        common_ids = sorted(set(no_prior) & set(full))
        error_difference = paired_bootstrap_difference(
            [float(no_prior[question_id] <= 0) for question_id in common_ids],
            [float(full[question_id] <= 0) for question_id in common_ids],
            samples=BOOTSTRAP_SAMPLES,
            seed=SEED,
        )
        grouped_errors: dict[str, list[float]] = defaultdict(list)
        for row in status_rows:
            if row["method"] == "no_prior":
                grouped_errors[str(row.get("arrangement"))].append(float(float(row["margin"]) <= 0))
        generation = defaultdict(lambda: defaultdict(int))
        for row in status_rows:
            value = row.get("generation_result")
            if value:
                generation[str(row["method"])][str(value)] += 1
        comparison = {}
        for control in RITUAL_CONTROLS:
            values = by_method.get(control, {})
            ids = sorted(set(no_prior) & set(values))
            comparison[control] = paired_bootstrap_difference(
                [float(no_prior[question_id] <= 0) for question_id in ids],
                [float(values[question_id] <= 0) for question_id in ids],
                samples=BOOTSTRAP_SAMPLES,
                seed=SEED,
            )
        decision = stage_d_decision(
            stale_difference_high_vs_full=float("nan"),
            stale_difference_high_vs_accumulate=float("nan"),
            stale_difference_high_vs_nullspace=float("nan"),
            stale_difference_high_vs_independent_add=float("nan"),
            no_prior_recovery_mean=0.0,
            accumulate_recovery_mean=0.0,
            rules_error_difference_high_vs_full=float(error_difference["high"]),
        )
        return {
            "source": source,
            "d_r_error_difference_vs_full": error_difference,
            "error_by_arrangement": {
                arrangement: bootstrap_mean(values, samples=BOOTSTRAP_SAMPLES, seed=SEED)
                for arrangement, values in grouped_errors.items()
            },
            "generation_check": {method: dict(values) for method, values in generation.items()},
            "fixed_system_comparison_report_only": comparison,
            "decision": decision,
        }

    no_prior = by_method.get("no_prior", {})
    common_ids = sorted(
        set(no_prior)
        & set(by_method.get("full_context", {}))
        & set(by_method.get("accumulate", {}))
        & set(by_method.get("nullspace_hard", {}))
        & set(by_method.get("independent_add", {}))
    )
    differences = {
        baseline: paired_bootstrap_difference(
            [no_prior[question_id] for question_id in common_ids],
            [by_method[baseline][question_id] for question_id in common_ids],
            samples=BOOTSTRAP_SAMPLES,
            seed=SEED,
        )
        for baseline in (
            "full_context",
            "accumulate",
            "nullspace_hard",
            "independent_add",
        )
    }
    no_prior_recovery = bootstrap_mean(
        [float(row["recovery"]) for row in recall_rows if row["method"] == "no_prior"],
        samples=BOOTSTRAP_SAMPLES,
        seed=SEED,
    )
    accumulate_recovery = bootstrap_mean(
        [float(row["recovery"]) for row in recall_rows if row["method"] == "accumulate"],
        samples=BOOTSTRAP_SAMPLES,
        seed=SEED,
    )
    by_question_method: dict[str, dict[str, float]] = defaultdict(dict)
    for row in recall_rows:
        by_question_method[str(row["method"])][str(row["question_id"])] = float(row["recovery"])
    decision = stage_d_decision(
        stale_difference_high_vs_full=float(differences["full_context"]["high"]),
        stale_difference_high_vs_accumulate=float(differences["accumulate"]["high"]),
        stale_difference_high_vs_nullspace=float(differences["nullspace_hard"]["high"]),
        stale_difference_high_vs_independent_add=float(differences["independent_add"]["high"]),
        no_prior_recovery_mean=float(no_prior_recovery["mean"]),
        accumulate_recovery_mean=float(accumulate_recovery["mean"]),
        rules_error_difference_high_vs_full=float("nan"),
    )
    return {
        "source": source,
        "paired_differences": differences,
        "no_prior_recovery": no_prior_recovery,
        "accumulate_recovery": accumulate_recovery,
        "decision": decision,
    }
