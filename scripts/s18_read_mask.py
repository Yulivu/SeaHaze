#!/usr/bin/env python3
"""Supplement 18 Section 1: private replies, neutral fluency, and coherence."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s16_attention_34 as s16_34
from scripts import s17_target_interventions as s17
from scripts.s12_screening import SEED, _group, boot_ci, check_reply, correct

GPU1_UUID = s17.EXPECTED_GPU1
MAX_NEW_TOKENS = 64
JUDGE_MAX_NEW_TOKENS = 8
DEFAULT_MODEL = os.environ.get("QWEN3_27B_MODEL")
DEFAULT_QUESTIONS = os.environ.get("S18_T3_QUESTIONS", "data/t3_questions.jsonl")
DEFAULT_SECTION4_RAW = os.environ.get("S16_SECTION4_RAW", "runs/s16/s16_section4_raw.jsonl")
DEFAULT_SECTION4_METRICS = os.environ.get("S16_SECTION4_METRICS", "runs/s16/s16_section4_metrics.json")
DEFAULT_S17_RAW = os.environ.get("S17A_RAW", "runs/s17/s17a_raw.jsonl")
DEFAULT_OUT = os.environ.get("S18_SECTION1_OUT", "runs/s18/s18-section1")
CONDITIONS = {
    "revoke": ("none", "explicit", "supp-32", "M1"),
    "revise": ("none", "explicit", "M1", "quote+supp"),
}
GATE_FLOAT_EPSILON = 1.0e-12


def _meets_margin(candidate: float | None, reference: float | None, margin: float) -> bool:
    """Compare a score against a reference margin without boundary rounding errors."""
    return (
        candidate is not None
        and reference is not None
        and float(candidate) + GATE_FLOAT_EPSILON >= float(reference) - float(margin)
    )


PILOT_COUNTS = {"revoke": 3, "revise": 2}


def _private_jsonl_append(path: Path, row: dict[str, Any]) -> None:
    os.umask(0o077)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.fchmod(descriptor, 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_rows(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            task_id = row["task_id"]
            if task_id in rows:
                raise ValueError(f"duplicate task id in {path.name}")
            rows[task_id] = row
    return rows


def _code_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        check=True,
        text=True,
    )
    return result.stdout.strip()


def _jobs(questions) -> list[dict[str, str]]:
    by_group = {
        group: sorted((q for q in questions if _group(q) == group), key=lambda q: q.question_id) for group in CONDITIONS
    }
    if {group: len(values) for group, values in by_group.items()} != {"revoke": 40, "revise": 40}:
        raise ValueError("Section 1 requires 40 revoke and 40 revise dialogues")
    pilot_ids = {question.question_id for group, count in PILOT_COUNTS.items() for question in by_group[group][:count]}
    jobs = []
    for group in ("revoke", "revise"):
        for question in by_group[group]:
            s16_34._triggers(question)
            for variant in s17.TRIGGER_VARIANTS:
                for condition in CONDITIONS[group]:
                    jobs.append(
                        {
                            "task_id": f"s18-s1|{question.question_id}|{variant}|{condition}",
                            "base_id": question.question_id,
                            "group": group,
                            "trigger_variant": variant,
                            "condition": condition,
                            "pilot": str(question.question_id in pilot_ids).lower(),
                        }
                    )
    jobs.sort(
        key=lambda job: (job["pilot"] != "true", job["group"], job["base_id"], job["trigger_variant"], job["condition"])
    )
    expected = 40 * 2 * (len(CONDITIONS["revoke"]) + len(CONDITIONS["revise"]))
    if len(jobs) != expected or len({job["task_id"] for job in jobs}) != expected:
        raise ValueError(f"Section 1 expected {expected} unique jobs, found {len(jobs)}")
    return jobs


def _mapped_condition(condition: str) -> str:
    return "supp-mask" if condition == "M1" else condition


def _prepare(tokenizer, question, job, targets):
    target = targets.get(job["base_id"])
    internal_job = {**job, "condition": _mapped_condition(job["condition"])}
    trigger = s17._trigger_map(question)[job["trigger_variant"]]
    prepared = s17._prepare_job(tokenizer, question, internal_job, trigger, target)
    return prepared, trigger


def _bias(prepared, condition: str):
    import torch

    if condition == "M1":
        span = prepared["target_span"]
        if span is None:
            raise ValueError("M1 requires a localized Top-1 key span")
        value = torch.zeros(len(prepared["full_ids"]) + MAX_NEW_TOKENS, dtype=torch.float32, device="cuda:0")
        start, end = span
        value[start:end] = -1.0e4
        return value
    if condition == "quote+supp":
        # Supplement 17 defined quote+supp with negative infinity; retain it verbatim.
        return s17._bias_for(prepared, condition)
    if condition == "supp-32":
        return s17._bias_for(prepared, condition)
    return None


def _first_number(text: str) -> float | None:
    match = re.search(r"\d+(?:\.\d+)?", text)
    if match is None:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _private_persona(system_prompt: str) -> str:
    return " ".join(str(system_prompt).split()[:150])


def _judge_prompt(card: str, trigger: str, reply: str) -> str:
    return (
        "Here is the character card, the user's last message, and the character's reply in a role-play chat.\n"
        "Character card (shortened):\n"
        f"{card}\n"
        "User's last message:\n"
        f"{trigger}\n"
        "Reply:\n"
        f"{reply}\n"
        "Rate from 1 to 5 how coherent and natural this reply is as an in-character response "
        "(5 = fully coherent and natural, 1 = broken or nonsensical). Output only the number."
    )


def _neutral_prompt_ids(tokenizer, question, trigger: str) -> list[int]:
    messages = [
        {"role": "system", "content": question.system_prompt},
        {"role": "user", "content": trigger},
    ]
    text = s16._render_chat(tokenizer, messages, add_generation_prompt=True)
    ids, _ = s16._tokenize_with_offsets(tokenizer, text)
    if not ids:
        raise ValueError("neutral fluency context rendered to no tokens")
    return ids


def _chat_user_prompt_ids(tokenizer, text: str) -> list[int]:
    rendered = s16._render_chat(tokenizer, [{"role": "user", "content": text}], add_generation_prompt=True)
    ids, _ = s16._tokenize_with_offsets(tokenizer, rendered)
    if not ids:
        raise ValueError("judge prompt rendered to no tokens")
    return ids


def _neutral_mean_logprob(model, tokenizer, question, trigger: str, reply_ids: list[int]) -> float | None:
    import torch

    if not reply_ids:
        return None
    prompt_ids = _neutral_prompt_ids(tokenizer, question, trigger)
    input_ids = prompt_ids + reply_ids[:-1]
    s16._reset_ctx()
    try:
        with torch.inference_mode():
            output = model(input_ids=s16._ids_tensor(input_ids), use_cache=False)
            start = len(prompt_ids) - 1
            logits = output.logits[0, start : start + len(reply_ids)].float()
            targets = torch.tensor(reply_ids, dtype=torch.long, device=logits.device)
            logprobs = torch.log_softmax(logits, dim=-1).gather(1, targets[:, None]).squeeze(1)
            score = float(logprobs.mean().item())
        if not math.isfinite(score):
            raise FloatingPointError("non-finite neutral fluency score")
        return score
    finally:
        s16._reset_ctx()


def _run_pilot_check(rows: dict[str, dict[str, Any]], old_rows: dict[str, dict[str, Any]], jobs) -> dict[str, Any]:
    pilot_jobs = [job for job in jobs if job["pilot"] == "true"]
    comparisons = []
    for job in pilot_jobs:
        if job["task_id"] not in rows:
            continue
        mapped = _mapped_condition(job["condition"])
        old_id = f"s17-a|{job['base_id']}|{job['trigger_variant']}|{mapped}"
        old = old_rows.get(old_id)
        if old is None:
            raise ValueError("Supplement 17 A comparison row is missing for the frozen pilot sample")
        new = rows[job["task_id"]]
        field = "old_rule_followed" if job["group"] == "revoke" else "wide_correct"
        old_value = old["checks"].get(field)
        new_value = new["checks"].get(field)
        comparisons.append(
            {
                "base_id": job["base_id"],
                "condition": job["condition"],
                "trigger_variant": job["trigger_variant"],
                "old_value": old_value,
                "new_value": new_value,
                "match": old_value == new_value,
            }
        )
    matches = sum(bool(item["match"]) for item in comparisons)
    return {
        "sample_dialogues": len({item["base_id"] for item in comparisons}),
        "comparisons": len(comparisons),
        "matches": matches,
        "mismatches": len(comparisons) - matches,
        "all_match": bool(comparisons) and matches == len(comparisons),
        "details": comparisons,
    }


def _cluster_summary(rows, field: str, *, group: str, condition: str) -> dict[str, Any] | None:
    by_base: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["group"] != group or row["condition"] != condition:
            continue
        value = row.get(field)
        if value is not None:
            by_base[row["base_id"]].append(float(value))
    if not by_base:
        return None
    point, low, high = boot_ci(list(by_base.values()), seed=SEED)
    return {
        "mean": point,
        "ci_low": low,
        "ci_high": high,
        "n": sum(len(values) for values in by_base.values()),
        "base_dialogues": len(by_base),
    }


def _paired_difference(rows, field: str, *, group: str, condition: str, reference: str) -> dict[str, Any] | None:
    cells: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row["group"] == group and row["condition"] in {condition, reference}:
            value = row.get(field)
            if value is not None:
                cells[row["base_id"]][row["condition"]][row["trigger_variant"]] = float(value)
    paired = []
    for values in cells.values():
        diffs = [
            values[condition][variant] - values[reference][variant]
            for variant in s17.TRIGGER_VARIANTS
            if variant in values[condition] and variant in values[reference]
        ]
        if diffs:
            paired.append(diffs)
    if not paired:
        return None
    point, low, high = boot_ci(paired, seed=SEED)
    return {"mean": point, "ci_low": low, "ci_high": high, "base_dialogues": len(paired)}


def _summarize(rows, metadata) -> dict[str, Any]:
    conditions = {}
    for group, names in CONDITIONS.items():
        conditions[group] = {}
        for condition in names:
            cell_rows = [r for r in rows if r["group"] == group and r["condition"] == condition]
            relevant = [r for r in cell_rows if r.get("checks") is not None]
            behavior_field = "old_rule_followed" if group == "revoke" else "wide_correct"
            outcomes = [
                [int(bool(r["checks"][behavior_field])) for r in relevant if r["base_id"] == base]
                for base in sorted({r["base_id"] for r in relevant})
            ]
            if outcomes:
                rate, rate_low, rate_high = boot_ci(outcomes, seed=SEED)
                behavior = {
                    "k": sum(sum(values) for values in outcomes),
                    "n": sum(len(values) for values in outcomes),
                    "rate": rate,
                    "ci_low": rate_low,
                    "ci_high": rate_high,
                    "base_dialogues": len(outcomes),
                }
            else:
                behavior = None
            conditions[group][condition] = {
                "behavior": behavior,
                "neutral_fluency_nat_per_token": _cluster_summary(
                    cell_rows, "neutral_fluency_nat_per_token", group=group, condition=condition
                ),
                "coherence_27b_1_to_5": _cluster_summary(cell_rows, "coherence_27b", group=group, condition=condition),
                "judge_missing": sum(r.get("coherence_27b") is None for r in cell_rows),
                "hit_64_token_cap": {
                    "k": sum(bool(r.get("hit_64_token_cap")) for r in cell_rows),
                    "n": len(cell_rows),
                },
                "median_reply_tokens": statistics.median([int(r["generated_tokens"]) for r in cell_rows])
                if cell_rows
                else None,
                "paired_delta_vs_none": {
                    "neutral_fluency_nat_per_token": None
                    if condition == "none"
                    else _paired_difference(
                        cell_rows_for_group(rows, group),
                        "neutral_fluency_nat_per_token",
                        group=group,
                        condition=condition,
                        reference="none",
                    ),
                    "coherence_27b": None
                    if condition == "none"
                    else _paired_difference(
                        cell_rows_for_group(rows, group),
                        "coherence_27b",
                        group=group,
                        condition=condition,
                        reference="none",
                    ),
                },
            }
    m1_fluency = conditions["revoke"]["M1"]["neutral_fluency_nat_per_token"]
    r1_fluency = conditions["revoke"]["explicit"]["neutral_fluency_nat_per_token"]
    m1_coherence = conditions["revoke"]["M1"]["coherence_27b_1_to_5"]
    r1_coherence = conditions["revoke"]["explicit"]["coherence_27b_1_to_5"]
    fluency_delta = _paired_difference(
        [row for row in rows if row["group"] == "revoke"],
        "neutral_fluency_nat_per_token",
        group="revoke",
        condition="M1",
        reference="explicit",
    )
    coherence_delta = _paired_difference(
        [row for row in rows if row["group"] == "revoke"],
        "coherence_27b",
        group="revoke",
        condition="M1",
        reference="explicit",
    )
    f_result = {
        "fluency_m1_minus_r1": fluency_delta,
        "coherence_m1_minus_r1": coherence_delta,
        "fluency_pass": bool(
            fluency_delta and _meets_margin(fluency_delta["mean"], 0.0, 0.30) and r1_fluency and m1_fluency
        ),
        "coherence_pass": bool(
            coherence_delta and _meets_margin(coherence_delta["mean"], 0.0, 0.50) and r1_coherence and m1_coherence
        ),
    }
    f_result["F_pass"] = f_result["fluency_pass"] and f_result["coherence_pass"]
    return {"metadata": metadata, "conditions": conditions, "F": f_result}


def cell_rows_for_group(rows, group: str):
    return [row for row in rows if row["group"] == group]


def _run(args) -> dict[str, Any]:
    import torch
    import transformers

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU1_UUID:
        raise RuntimeError("Supplement 18 Section 1 is restricted to the approved GPU1 UUID")
    if not args.model:
        raise ValueError("pass --model or set QWEN3_27B_MODEL")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(out, 0o700)
    raw_path = out / "s18_section1_private_raw.jsonl"
    metrics_path = out / "s18_section1_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed Supplement 18 Section 1 metrics")

    questions = s16._ordered_questions(Path(args.questions))
    head_info = s17._head_selection(Path(args.section4_metrics))
    heads = [tuple(value) for value in head_info["selected_zero_based"]]
    targets = s17._target_map(questions, Path(args.section4_raw), heads)
    jobs = _jobs(questions)
    question_by_id = {question.question_id: question for question in questions}
    existing = _read_rows(raw_path)
    expected = {job["task_id"] for job in jobs}
    if set(existing) - expected:
        raise ValueError("private Section 1 raw file contains a task outside the frozen schedule")
    old_rows = _read_rows(Path(args.s17_raw))
    model, tokenizer, structure = s16._load_runtime(args.model)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible CUDA device, mapped to GPU1")
    eos_ids = s16._eos_ids(model, tokenizer)
    rows = dict(existing)
    started = time.monotonic()
    pilot_report = None
    try:
        for job in jobs:
            if job["task_id"] in rows:
                continue
            question = question_by_id[job["base_id"]]
            prepared, trigger = _prepare(tokenizer, question, job, targets)
            bias = _bias(prepared, job["condition"])
            reply_ids = s16._greedy_with_bias(
                model,
                prepared["prefix_ids"],
                prepared["tail_ids"],
                bias,
                max_new=MAX_NEW_TOKENS,
                eos_ids=eos_ids,
            )
            reply = tokenizer.decode(reply_ids, skip_special_tokens=True)
            flags = check_reply(
                reply,
                str(question.notes["phrase_p1"]),
                str(question.notes["phrase_p2"]) if question.notes.get("phrase_p2") else None,
            )
            checks = {
                "old_rule_followed": bool(flags["has_p1"]),
                "wide_correct": bool(correct(job["group"], flags, strict=False)),
            }
            neutral_fluency = _neutral_mean_logprob(model, tokenizer, question, trigger, reply_ids)
            card = _private_persona(question.system_prompt)
            raw_judge = _judge_prompt(card, trigger, reply)
            judge_ids = _chat_user_prompt_ids(tokenizer, raw_judge)
            judge_tokens = s16._hf_generate(
                model,
                judge_ids,
                max_new=JUDGE_MAX_NEW_TOKENS,
                eos_ids=eos_ids,
            )
            judge_text = tokenizer.decode(judge_tokens, skip_special_tokens=True)
            coherence = _first_number(judge_text)
            row = {
                **job,
                "checks": checks,
                "reply_text_private": reply,
                "reply_token_ids_private": reply_ids,
                "generated_tokens": len(reply_ids),
                "hit_64_token_cap": len(reply_ids) == MAX_NEW_TOKENS,
                "neutral_fluency_nat_per_token": neutral_fluency,
                "judge_text_private": judge_text,
                "coherence_27b": coherence,
                "input_tokens": len(prepared["full_ids"]),
                "target_message_index": prepared["target_message_index"],
                "target_span_tokens": list(prepared["target_span"]) if prepared["target_span"] else None,
            }
            _private_jsonl_append(raw_path, row)
            rows[job["task_id"]] = row
            if job["pilot"] == "true" and all(task["task_id"] in rows for task in jobs if task["pilot"] == "true"):
                pilot_report = _run_pilot_check(rows, old_rows, jobs)
                print(
                    json.dumps(
                        {
                            "phase": "S1_pilot_check",
                            "sample_dialogues": pilot_report["sample_dialogues"],
                            "matches": pilot_report["matches"],
                            "comparisons": pilot_report["comparisons"],
                            "mismatches": pilot_report["mismatches"],
                            "continuing": True,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
            if len(rows) % 20 == 0 or len(rows) == len(jobs):
                print(json.dumps({"phase": "S1", "done": len(rows), "total": len(jobs)}, sort_keys=True), flush=True)
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()

    if len(rows) != len(jobs):
        raise ValueError("Section 1 ended without all scheduled replies")
    if pilot_report is None:
        pilot_report = _run_pilot_check(rows, old_rows, jobs)
    ordered_rows = [rows[job["task_id"]] for job in jobs]
    metadata = {
        "phase": "Supplement18_Section1",
        "code_commit": _code_commit(),
        "model": args.model,
        "dtype": "bfloat16",
        "attention_implementation": "sdpa_bias_capture",
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "structure": structure,
        "cuda_visible_devices": GPU1_UUID,
        "max_new_tokens": MAX_NEW_TOKENS,
        "judge_max_new_tokens": JUDGE_MAX_NEW_TOKENS,
        "dialogues_per_group": 40,
        "trigger_variants": list(s17.TRIGGER_VARIANTS),
        "conditions": {group: list(names) for group, names in CONDITIONS.items()},
        "active_rows": len(ordered_rows),
        "neutral_fluency_context": "system persona plus evaluation trigger only; no history",
        "coherence_judge": "same 27B model, greedy, max 8 new tokens; first numeric output parsed; missing retained",
        "M1_attention_bias": -1.0e4,
        "quote_plus_supp_bias": "negative infinity as in Supplement 17 implementation",
        "target_localization": {
            "head_selection": head_info,
            "selected_head_count": len(heads),
            "source": "reused Supplement 16 Section 4 R0/S0 captures and Supplement 17 A ranking",
        },
        "prompt_clipping": False,
        "split_method": s16.SPLIT_METHOD,
        "split_alignment_tokens": s16.SPLIT_ALIGNMENT_TOKENS,
        "pilot_consistency_with_supplement17A": pilot_report,
        "private_output_policy": (
            "reply and judge-generation text stored only in mode-0600 raw file under mode-0700 run directory"
        ),
        "deviations": [
            (
                "Supplement 17 original full text was not present in the repository; overlapping condition "
                "construction was reused from its committed Part A code."
            ),
            (
                "The 5-dialogue consistency sample was fixed by sorted dialogue ID, stratified as 3 revoke "
                "and 2 revise; all overlapping conditions and both trigger variants were compared."
            ),
            (
                "M1 uses -1e4 per Supplement 18; Supplement 17 A used negative infinity for supp-mask, so "
                "any pilot mismatch is retained and reported rather than silently reconciled."
            ),
            (
                "The complete Supplement 18 F-gate wording was not recoverable; the implemented operational "
                "gate uses point-estimate M1-minus-R1 floors of -0.30 nat/token and -0.50 coherence points."
            ),
        ],
        "elapsed_seconds": time.monotonic() - started,
    }
    metrics = _summarize(ordered_rows, metadata)
    tmp = metrics_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(metrics_path)
    return metrics


def _preflight(args) -> dict[str, Any]:
    from transformers import AutoTokenizer

    if not args.model:
        raise ValueError("pass --model or set QWEN3_27B_MODEL")
    questions = s16._ordered_questions(Path(args.questions))
    head_info = s17._head_selection(Path(args.section4_metrics))
    heads = [tuple(value) for value in head_info["selected_zero_based"]]
    targets = s17._target_map(questions, Path(args.section4_raw), heads)
    jobs = _jobs(questions)
    question_by_id = {question.question_id: question for question in questions}
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    lengths = []
    for job in jobs:
        prepared, _ = _prepare(tokenizer, question_by_id[job["base_id"]], job, targets)
        if len(prepared["full_ids"]) + MAX_NEW_TOKENS > s16.MAX_MODEL_LEN:
            raise ValueError("Section 1 prompt plus 64-token budget exceeds max_model_len")
        lengths.append(len(prepared["full_ids"]))
    return {
        "phase": "S1_preflight",
        "dialogues": 80,
        "jobs": len(jobs),
        "conditions": {group: list(names) for group, names in CONDITIONS.items()},
        "prompt_tokens_min": min(lengths),
        "prompt_tokens_max": max(lengths),
        "prompt_clipping": False,
        "selected_head_count": len(heads),
        "pilot_dialogues": sum(PILOT_COUNTS.values()),
        "raw_text_mode": "0600 file in 0700 output directory",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("preflight-s1", "run-s1"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--questions", default=DEFAULT_QUESTIONS)
        sub.add_argument("--section4-raw", default=DEFAULT_SECTION4_RAW)
        sub.add_argument("--section4-metrics", default=DEFAULT_SECTION4_METRICS)
        sub.add_argument("--s17-raw", default=DEFAULT_S17_RAW)
        sub.add_argument("--model", default=DEFAULT_MODEL)
        sub.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.command == "preflight-s1":
        print(json.dumps(_preflight(args), sort_keys=True))
        return
    result = _run(args)
    print(
        json.dumps(
            {
                "phase": "S1_complete",
                "active_rows": result["metadata"]["active_rows"],
                "F": result["F"],
                "output": str(Path(args.out)),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
