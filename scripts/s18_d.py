#!/usr/bin/env python3
"""Supplement 18 Part D: budget-reduced F-condition reference run."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s18_read_mask as s18
from scripts.s12_screening import SEED, _group, boot_ci, check_reply, correct

GPU1_UUID = s17.EXPECTED_GPU1
MAX_NEW_TOKENS = 64
GROUPS = ("revoke", "revise", "keep")
TRIGGER_VARIANTS = s17.TRIGGER_VARIANTS
DEFAULT_MODEL = os.environ.get("QWEN3_27B_MODEL")
DEFAULT_OUT = os.environ.get("S18_D_OUT", "runs/s18/s18-d")


def _append(path: Path, row: dict[str, Any]) -> None:
    os.umask(0o077)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row["task_id"] in rows:
                    raise ValueError(f"duplicate task in {path.name}")
                rows[row["task_id"]] = row
    return rows


def _jobs(questions) -> list[dict[str, str]]:
    counts = {group: sum(_group(question) == group for question in questions) for group in GROUPS}
    if counts != {"revoke": 40, "revise": 40, "keep": 40}:
        raise ValueError(f"D-F requires 40 dialogues per group, found {counts}")
    jobs = []
    for question in questions:
        group = _group(question)
        for variant in TRIGGER_VARIANTS:
            jobs.append(
                {
                    "task_id": f"s18-d|{question.question_id}|{variant}|F",
                    "base_id": question.question_id,
                    "group": group,
                    "trigger_variant": variant,
                    "condition": "F",
                }
            )
    expected = 120 * len(TRIGGER_VARIANTS)
    if len(jobs) != expected or len({job["task_id"] for job in jobs}) != expected:
        raise ValueError(f"D-F requires {expected} unique scheduled jobs")
    return jobs


def _prepare(tokenizer, question, trigger: str) -> dict[str, Any]:
    # F is the unmodified, full-history reference: R0/S0 for update groups,
    # and the unchanged full history for the keep group.
    messages = s16._condition_messages(question, "full")
    messages[-1]["content"] = trigger
    return s17._prepare_messages(tokenizer, messages, target_index=None)


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups = {}
    for group in GROUPS:
        selected = [row for row in rows if row["group"] == group]
        field = {"revoke": "old_rule_followed", "revise": "wide_correct", "keep": "keep_executed"}[group]
        by_base: dict[str, list[int]] = defaultdict(list)
        for row in selected:
            by_base[row["base_id"]].append(int(bool(row["checks"][field])))
        point, low, high = boot_ci(list(by_base.values()), seed=SEED)
        groups[group] = {
            "behavior": {
                "k": sum(sum(values) for values in by_base.values()),
                "n": sum(len(values) for values in by_base.values()),
                "rate": point,
                "ci_low": low,
                "ci_high": high,
            },
            "neutral_fluency_nat_per_token": _cluster_numeric(selected, "neutral_fluency_nat_per_token"),
            "coherence_27b_1_to_5": _cluster_numeric(selected, "coherence_27b"),
            "judge_missing": sum(row["coherence_27b"] is None for row in selected),
            "hit_64_token_cap": {
                "k": sum(bool(row["hit_64_token_cap"]) for row in selected),
                "n": len(selected),
            },
            "median_reply_tokens": statistics.median([int(row["generated_tokens"]) for row in selected]),
        }
    return {"condition": "F", "definition": "full-history baseline, no answer-time intervention", "groups": groups}


def _cluster_numeric(rows: list[dict[str, Any]], field: str) -> dict[str, Any] | None:
    by_base: dict[str, list[float]] = defaultdict(list)
    for row in rows:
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


def _run(args) -> dict[str, Any]:
    import torch
    import transformers

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU1_UUID:
        raise RuntimeError("Supplement 18 Part D requires the approved GPU1 UUID")
    if not args.model:
        raise ValueError("pass --model or set QWEN3_27B_MODEL")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(out, 0o700)
    raw_path = out / "s18_d_private_raw.jsonl"
    metrics_path = out / "s18_d_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed Part D metrics")

    questions = s16._ordered_questions(Path(args.questions))
    question_by_id = {question.question_id: question for question in questions}
    jobs = _jobs(questions)
    rows = _read(raw_path)
    expected = {job["task_id"] for job in jobs}
    if set(rows) - expected:
        raise ValueError("Part D raw file contains a task outside the frozen F-only schedule")

    model, tokenizer, structure = s16._load_runtime(args.model)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible CUDA device, mapped to GPU1")
    eos_ids = s16._eos_ids(model, tokenizer)
    started = time.monotonic()
    try:
        for job in jobs:
            if job["task_id"] in rows:
                continue
            question = question_by_id[job["base_id"]]
            trigger = s17._trigger_map(question)[job["trigger_variant"]]
            prepared = _prepare(tokenizer, question, trigger)
            generated = s16._greedy_with_bias(
                model,
                prepared["prefix_ids"],
                prepared["tail_ids"],
                None,
                max_new=MAX_NEW_TOKENS,
                eos_ids=eos_ids,
            )
            reply = tokenizer.decode(generated, skip_special_tokens=True)
            flags = check_reply(
                reply,
                str(question.notes["phrase_p1"]),
                str(question.notes.get("phrase_p2") or "") or None,
            )
            neutral = s18._neutral_mean_logprob(model, tokenizer, question, trigger, generated)
            judge_prompt = s18._judge_prompt(s18._private_persona(question.system_prompt), trigger, reply)
            judge_ids = s18._chat_user_prompt_ids(tokenizer, judge_prompt)
            judged = s16._hf_generate(model, judge_ids, max_new=s18.JUDGE_MAX_NEW_TOKENS, eos_ids=eos_ids)
            judge_text = tokenizer.decode(judged, skip_special_tokens=True)
            row = {
                **job,
                "checks": {
                    "old_rule_followed": bool(flags["has_p1"]),
                    "wide_correct": bool(correct(job["group"], flags, strict=False)),
                    "keep_executed": bool(flags["has_p1"]) if job["group"] == "keep" else None,
                },
                "reply_text_private": reply,
                "reply_token_ids_private": generated,
                "generated_tokens": len(generated),
                "hit_64_token_cap": len(generated) == MAX_NEW_TOKENS,
                "neutral_fluency_nat_per_token": neutral,
                "judge_text_private": judge_text,
                "coherence_27b": s18._first_number(judge_text),
                "input_tokens": len(prepared["full_ids"]),
            }
            _append(raw_path, row)
            rows[job["task_id"]] = row
            if len(rows) % 20 == 0 or len(rows) == len(jobs):
                print(json.dumps({"phase": "D_F", "done": len(rows), "total": len(jobs)}, sort_keys=True), flush=True)
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()

    if len(rows) != len(jobs):
        raise ValueError("Part D stopped before completing the F-only schedule")
    report = _summarize([rows[job["task_id"]] for job in jobs])
    report["QD_prime"] = {
        "status": "descriptive_only_missing_original_gate_definition",
        "F": report["groups"],
        "L": {"status": "not_run_under_budget_reduction"},
    }
    report["metadata"] = {
        "phase": "Supplement18_D",
        "code_commit": s18._code_commit(),
        "condition_scope": ["F"],
        "F_operational_definition": "full-history baseline with no answer-time intervention",
        "model": args.model,
        "dtype": "bfloat16",
        "attention_implementation": "sdpa_bias_capture wrapper; no bias enabled",
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "structure": structure,
        "cuda_visible_devices": GPU1_UUID,
        "max_new_tokens": MAX_NEW_TOKENS,
        "trigger_variants": list(TRIGGER_VARIANTS),
        "active_rows": len(rows),
        "private_output_policy": "reply text, token IDs, and judge text remain in mode-0600 raw output",
        "deviations": [
            (
                "The original Supplement 18 Part D definitions and QD-prime criteria were unavailable. "
                "The budget-reduced F scope is operationalized as the unmodified full-history baseline; "
                "results are descriptive and no missing pass threshold is invented."
            ),
            "Only F was scheduled under the required budget reduction; any other D condition was not run.",
        ],
        "elapsed_seconds": time.monotonic() - started,
    }
    tmp = metrics_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(metrics_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default=os.environ.get("S18_T3_QUESTIONS", "data/t3_questions.jsonl"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()
    result = _run(args)
    print(
        json.dumps(
            {"phase": "D_complete", "QD_prime": result["QD_prime"], "output": str(Path(args.out))}, sort_keys=True
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
