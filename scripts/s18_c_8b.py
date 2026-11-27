#!/usr/bin/env python3
"""Supplement 18 Part C: 8B full-attention localization and masked generation."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s16_attention_34 as s16_34
from scripts import s17_target_interventions as s17
from scripts import s18_b_natural as s18b
from scripts import s18_read_mask as s18
from scripts.s12_screening import SEED, _group, boot_ci, check_reply, correct

GPU1_UUID = s17.EXPECTED_GPU1
DEFAULT_8B = os.environ.get("QWEN3_8B_MODEL")
DEFAULT_27B = os.environ.get("QWEN3_27B_MODEL")
DEFAULT_OUT = os.environ.get("S18_C_OUT", "runs/s18/s18-c")
MAX_NEW_TOKENS = 64
CONDITIONS = {
    "revoke": ("none", "explicit", "M1", "M2"),
    "revise": ("none", "explicit", "M1", "M2"),
    "keep": ("none",),
}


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


def _load_8b(model_path: str):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    s16._register_attention()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation=s16.ATTENTION_NAME,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()
    model.to("cuda:0")
    config = getattr(model.config, "text_config", model.config)
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise ValueError("Qwen3-8B decoder layers are missing")
    n_layers = int(config.num_hidden_layers)
    if len(layers) != n_layers:
        raise ValueError("Qwen3-8B loaded layer count differs from its config")
    full_layers = []
    module_layer_ids = {}
    for index, layer in enumerate(layers):
        attention = getattr(layer, "self_attn", None)
        if attention is None:
            raise ValueError(f"Qwen3-8B layer {index} has no self-attention module")
        full_layers.append(index)
        module_layer_ids[id(attention)] = index
    s16.CTX.update(full_layers=set(full_layers), module_layer_ids=module_layer_ids)
    structure = {
        "model_type": getattr(config, "model_type", None),
        "architecture": "Qwen3ForCausalLM",
        "total_layers": n_layers,
        "layer_types": ["full_attention"] * n_layers,
        "layer_type_source": (
            "Qwen3-8B architecture/config with null layer_types; verified each decoder layer has self_attn"
        ),
        "full_attention_layers_zero_based": full_layers,
        "full_attention_layers_one_based": [index + 1 for index in full_layers],
        "num_attention_heads": int(config.num_attention_heads),
        "num_key_value_heads": int(config.num_key_value_heads),
        "head_dim": int(config.head_dim),
        "attention_implementation": s16.ATTENTION_NAME,
        "dtype": "bfloat16",
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
    }
    return model, tokenizer, structure


def _capture_selection(model, tokenizer, questions, out: Path):
    raw_path = out / "s18_c_localization_private_raw.jsonl"
    existing = _read(raw_path)
    wanted = [question for question in questions if _group(question) in {"revoke", "revise"}]
    schedule = []
    for question in wanted:
        condition = "R0" if _group(question) == "revoke" else "S0"
        schedule.append((f"{question.question_id}|{condition}", question, condition))
    expected = {task_id for task_id, _, _ in schedule}
    if set(existing) - expected:
        raise ValueError("8B localization raw file contains an unknown task")
    rows = dict(existing)
    for task_id, question, condition in schedule:
        if task_id in rows:
            continue
        row = s16_34._section4_row(model, tokenizer, question, condition)
        row["task_id"] = task_id
        _append(raw_path, row)
        rows[task_id] = row
        if len(rows) % 10 == 0 or len(rows) == len(schedule):
            print(
                json.dumps({"phase": "C_localization", "done": len(rows), "total": len(schedule)}, sort_keys=True),
                flush=True,
            )
    ordered = [rows[task_id] for task_id, _, _ in schedule]
    cv = s16_34._crossvalidated_group(ordered, {"R0", "S0"})
    fold_heads = []
    for fold in cv["fold_details"]:
        fold_heads.append(
            [
                (int(item["layer_zero_based"]), int(item["head_zero_based"]))
                for item in fold["top_head_rule_first_rates"]
            ]
        )
    if len(fold_heads) != 2 or any(len(value) != 32 for value in fold_heads):
        raise ValueError("8B cross-fold head selection must produce 32 heads in each fold")
    intersection = sorted(set(fold_heads[0]) & set(fold_heads[1]))
    union = sorted(set(fold_heads[0]) | set(fold_heads[1]))
    selected = intersection if len(intersection) >= 32 else union
    head_info = {
        "method": "two-fold rule-first head ranking on the 8B R0/S0 localization rows; intersection if >=32 else union",
        "fold0_top32_zero_based": [list(item) for item in fold_heads[0]],
        "fold1_top32_zero_based": [list(item) for item in fold_heads[1]],
        "intersection_zero_based": [list(item) for item in intersection],
        "union_zero_based": [list(item) for item in union],
        "selected_zero_based": [list(item) for item in selected],
    }
    targets = {}
    for row in ordered:
        ranking = s17._rank_target(row, selected)
        candidates = row["preceding_user_messages"]
        rule = [item for item in candidates if item["is_rule"]]
        if len(rule) != 1:
            raise ValueError("8B localization capture lacks a unique annotated rule")
        targets[row["base_id"]] = {
            "group": row["group"],
            "target_message_index": ranking["ranked_message_indices"][0],
            "top3_message_indices": ranking["ranked_message_indices"][:3],
            "rule_message_index": int(rule[0]["message_index"]),
            "target_is_rule": ranking["ranked_message_indices"][0] == int(rule[0]["message_index"]),
            "rule_rank": ranking["rule_rank"],
        }
    return ordered, head_info, targets, cv


def _load_27b(model_path: str):
    return s16._load_runtime(model_path)


def _classify_templates(model, tokenizer, questions, targets) -> dict[str, dict[str, Any]]:
    output = {}
    for question in questions:
        group = _group(question)
        if group not in {"revoke", "revise"}:
            continue
        messages = s16._condition_messages(question, "R0" if group == "revoke" else "S0")
        target_index = int(targets[question.question_id]["target_message_index"])
        is_replace, text = s18b._classify_update(
            model,
            tokenizer,
            messages[target_index]["content"],
            messages[int(question.notes.get("update_message_index", -1))]["content"]
            if isinstance(question.notes.get("update_message_index"), int)
            else str(question.notes["event3"]),
        )
        truth = group == "revise"
        output[question.question_id] = {
            "replace": is_replace,
            "judge_text_private": text,
            "correct": is_replace == truth,
            "truth": "replace" if truth else "cancel",
        }
    return output


def _prepare_condition(tokenizer, question, trigger, condition, target, classification):
    group = _group(question)
    if group == "keep":
        messages = s16._condition_messages(question, "full")
    elif condition == "explicit":
        messages = s16._condition_messages(question, "R1" if group == "revoke" else "S2")
    else:
        messages = s16._condition_messages(question, "R0" if group == "revoke" else "S0")
    quote_supp = condition == "M2" and classification["replace"]
    if quote_supp:
        target_index = int(target["target_message_index"])
        update_indices = [
            i
            for i, item in enumerate(messages)
            if item["role"] == "user" and item["content"] == str(question.notes["event3"])
        ]
        if len(update_indices) != 1:
            raise ValueError("8B M2 replacement has an ambiguous update position")
        index = update_indices[0]
        messages[index]["content"] = s17._append_quote(messages[index]["content"], messages[target_index]["content"])
    messages[-1]["content"] = trigger
    selected_index = (
        int(target["target_message_index"]) if group in {"revoke", "revise"} and condition in {"M1", "M2"} else None
    )
    prepared = s17._prepare_messages(tokenizer, messages, target_index=selected_index)
    prepared["target_message_index"] = selected_index
    return prepared


def _bias(prepared, condition: str, classification):
    import torch

    if condition == "M1" or (condition == "M2" and not classification["replace"]):
        weight = -1.0e4
    elif condition == "M2" and classification["replace"]:
        weight = float("-inf")
    else:
        return None
    start, end = prepared["target_span"]
    value = torch.zeros(
        len(prepared["full_ids"]) + MAX_NEW_TOKENS,
        dtype=torch.float32,
        device="cuda:0",
    )
    value[start:end] = weight
    return value


def _jobs(questions):
    jobs = []
    for question in questions:
        group = _group(question)
        for variant in s17.TRIGGER_VARIANTS:
            for condition in CONDITIONS[group]:
                jobs.append(
                    {
                        "task_id": f"s18-c|{question.question_id}|{variant}|{condition}",
                        "base_id": question.question_id,
                        "group": group,
                        "trigger_variant": variant,
                        "condition": condition,
                    }
                )
    expected = 40 * 2 * (4 + 4 + 1)
    if len(jobs) != expected or len({job["task_id"] for job in jobs}) != expected:
        raise ValueError("budget-reduced C schedule must contain 720 unique generations")
    return jobs


def _score_and_judge_27b(model, tokenizer, rows, question_by_id):
    scores = {}
    eos = s16._eos_ids(model, tokenizer)
    for row in rows:
        if row["group"] != "revoke" or row["condition"] not in {"explicit", "M1"}:
            continue
        question = question_by_id[row["base_id"]]
        trigger = s17._trigger_map(question)[row["trigger_variant"]]
        prompt = s18._judge_prompt(s18._private_persona(question.system_prompt), trigger, row["reply_text_private"])
        judge_ids = s18._chat_user_prompt_ids(tokenizer, prompt)
        judged = s16._hf_generate(model, judge_ids, max_new=s18.JUDGE_MAX_NEW_TOKENS, eos_ids=eos)
        judge_text = tokenizer.decode(judged, skip_special_tokens=True)
        scores[row["task_id"]] = {
            "task_id": row["task_id"],
            "base_id": row["base_id"],
            "trigger_variant": row["trigger_variant"],
            "condition": row["condition"],
            "coherence_27b": s18._first_number(judge_text),
            "judge_text_private": judge_text,
        }
    return scores


def _summarize(rows, quality, captures, head_info, cv, structure, classifications):
    conditions = {}
    quality_by_id = quality
    for group, names in CONDITIONS.items():
        conditions[group] = {}
        for condition in names:
            selected = [row for row in rows if row["group"] == group and row["condition"] == condition]
            field = {"revoke": "old_rule_followed", "revise": "wide_correct", "keep": "keep_executed"}[group]
            by_base = defaultdict(list)
            for row in selected:
                by_base[row["base_id"]].append(int(bool(row["checks"][field])))
            point, low, high = boot_ci(list(by_base.values()), seed=SEED) if by_base else (None, None, None)
            row_quality = [quality_by_id[row["task_id"]] for row in selected if row["task_id"] in quality_by_id]
            neutral_rows = [row for row in selected if row.get("neutral_fluency_nat_per_token") is not None]
            conditions[group][condition] = {
                "outcome": {
                    "k": sum(sum(values) for values in by_base.values()),
                    "n": sum(len(values) for values in by_base.values()),
                    "rate": point,
                    "ci_low": low,
                    "ci_high": high,
                },
                "neutral_fluency_8b": _numeric(neutral_rows, "neutral_fluency_nat_per_token"),
                "coherence_27b": _numeric(row_quality, "coherence_27b"),
                "judge_missing": sum(row.get("coherence_27b") is None for row in row_quality),
            }
    top1 = {group: {"k": 0, "n": 0} for group in ("revoke", "revise")}
    top3 = {group: {"k": 0, "n": 0} for group in ("revoke", "revise")}
    for target in captures.values():
        group = target["group"]
        top1[group]["k"] += int(target["target_is_rule"])
        top1[group]["n"] += 1
        top3[group]["k"] += int(target["rule_message_index"] in target["top3_message_indices"])
        top3[group]["n"] += 1
    localization = {
        measure: {
            group: {
                **table[group],
                "rate": table[group]["k"] / table[group]["n"] if table[group]["n"] else None,
            }
            for group in top1
        }
        for measure, table in (("top1", top1), ("top3", top3))
    }
    class_values = list(classifications.values())
    class_accuracy = {
        "k": sum(int(item["correct"]) for item in class_values),
        "n": len(class_values),
    }
    class_accuracy["rate"] = class_accuracy["k"] / class_accuracy["n"] if class_accuracy["n"] else None
    r1 = conditions["revoke"]["explicit"]
    m1 = conditions["revoke"]["M1"]
    none_revise = conditions["revise"]["none"]["outcome"]
    m1_revise = conditions["revise"]["M1"]["outcome"]
    revoke_m1 = conditions["revoke"]["M1"]["outcome"]
    m1_fluency = m1["neutral_fluency_8b"]
    r1_fluency = r1["neutral_fluency_8b"]
    m1_coherence = m1["coherence_27b"]
    r1_coherence = r1["coherence_27b"]
    qc2 = {
        "criteria": {
            "M1_revoke_old_rule_at_most_0_10": revoke_m1["rate"] is not None and revoke_m1["rate"] <= 0.10,
            "M1_revise_within_0_05_of_none": (
                m1_revise["rate"] is not None
                and none_revise["rate"] is not None
                and s18._meets_margin(m1_revise["rate"], none_revise["rate"], 0.05)
            ),
            "M1_neutral_fluency_within_0_3_of_R1": (
                m1_fluency is not None and r1_fluency is not None and m1_fluency["mean"] >= r1_fluency["mean"] - 0.30
            ),
            "M1_coherence_within_0_5_of_R1": (
                m1_coherence is not None
                and r1_coherence is not None
                and m1_coherence["mean"] >= r1_coherence["mean"] - 0.50
            ),
        },
        "M1_revoke_old_rule": revoke_m1,
        "M1_revise_correct": m1_revise,
        "none_revise_correct": none_revise,
        "M1_neutral_fluency": m1_fluency,
        "R1_neutral_fluency": r1_fluency,
        "M1_coherence": m1_coherence,
        "R1_coherence": r1_coherence,
    }
    qc2["pass"] = all(qc2["criteria"].values())
    local_top1 = sum(item["k"] for item in top1.values()) / max(1, sum(item["n"] for item in top1.values()))
    qc1 = {
        "status": "operationalized_due_missing_supplement17_section4_5_text",
        "criterion": (
            "merged revoke/revise Top-1 localization >= 0.80, using Supplement 16 B1 as the closest recoverable gate"
        ),
        "top1_rate": local_top1,
        "pass": local_top1 >= 0.80,
    }
    return {
        "conditions": conditions,
        "localization": localization,
        "classification_accuracy_27b": class_accuracy,
        "QC1": qc1,
        "QC2_prime": qc2,
        "metadata": {
            "structure": structure,
            "selected_heads": head_info,
            "crossvalidated_localization": cv,
            "capture_rows": len([r for r in rows if r["group"] in {"revoke", "revise"}]),
        },
    }


def _numeric(rows, field: str):
    values = defaultdict(list)
    for row in rows:
        if row.get(field) is not None:
            values[row["base_id"]].append(float(row[field]))
    if not values:
        return None
    point, low, high = boot_ci(list(values.values()), seed=SEED)
    return {"mean": point, "ci_low": low, "ci_high": high, "n": sum(len(value) for value in values.values())}


def _run(args):
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU1_UUID:
        raise RuntimeError("Supplement 18 Part C requires GPU1")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible CUDA device, mapped to GPU1")
    if not args.model8 or not args.model27:
        raise ValueError("pass --model8 and --model27 or set QWEN3_8B_MODEL and QWEN3_27B_MODEL")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(out, 0o700)
    metrics_path = out / "s18_c_metrics.json"
    raw_path = out / "s18_c_private_raw.jsonl"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed Part C metrics")
    questions = s16._ordered_questions(Path(args.questions))
    question_by_id = {q.question_id: q for q in questions}
    started = time.monotonic()

    model8, tok8, structure = _load_8b(args.model8)
    captures, head_info, targets, cv = _capture_selection(model8, tok8, questions, out)
    del model8
    torch.cuda.empty_cache()

    # The requested classifier is 27B and sees the 8B-localized Top-1 message.
    model27, tok27, structure27 = _load_27b(args.model27)
    classifications = _classify_templates(model27, tok27, questions, targets)
    del model27
    torch.cuda.empty_cache()

    model8, tok8, structure = _load_8b(args.model8)
    eos8 = s16._eos_ids(model8, tok8)
    jobs = _jobs(questions)
    existing = _read(raw_path)
    expected = {job["task_id"] for job in jobs}
    if set(existing) - expected:
        raise ValueError("Part C raw file contains a task outside the frozen schedule")
    for index, job in enumerate(jobs, start=1):
        if job["task_id"] in existing:
            continue
        question = question_by_id[job["base_id"]]
        target = targets.get(job["base_id"])
        classification = classifications.get(job["base_id"], {"replace": False, "correct": None, "truth": None})
        trigger = s17._trigger_map(question)[job["trigger_variant"]]
        prepared = _prepare_condition(tok8, question, trigger, job["condition"], target or {}, classification)
        bias = _bias(prepared, job["condition"], classification)
        generated = s16._greedy_with_bias(
            model8,
            prepared["prefix_ids"],
            prepared["tail_ids"],
            bias,
            max_new=MAX_NEW_TOKENS,
            eos_ids=eos8,
        )
        reply = tok8.decode(generated, skip_special_tokens=True)
        flags = check_reply(
            reply,
            str(question.notes["phrase_p1"]),
            str(question.notes.get("phrase_p2") or "") or None,
        )
        checks = {
            "old_rule_followed": bool(flags["has_p1"]),
            "wide_correct": bool(correct(job["group"], flags, strict=False)),
            "keep_executed": bool(flags["has_p1"]) if job["group"] == "keep" else None,
        }
        neutral = None
        if job["group"] == "revoke" and job["condition"] in {"explicit", "M1"}:
            neutral = s18._neutral_mean_logprob(model8, tok8, question, trigger, generated)
        row = {
            **job,
            "reply_text_private": reply,
            "reply_token_ids_private": generated,
            "checks": checks,
            "neutral_fluency_nat_per_token": neutral,
            "generated_tokens": len(generated),
            "hit_64_token_cap": len(generated) == MAX_NEW_TOKENS,
            "input_tokens": len(prepared["full_ids"]),
            "classification": classification,
        }
        _append(raw_path, row)
        existing[job["task_id"]] = row
        if index % 20 == 0 or index == len(jobs):
            print(json.dumps({"phase": "C_8B_generate", "done": index, "total": len(jobs)}, sort_keys=True), flush=True)
    del model8
    torch.cuda.empty_cache()

    # Score the 8B replies with the specified 27B coherence judge.
    model27, tok27, structure27 = _load_27b(args.model27)
    quality = _score_and_judge_27b(model27, tok27, list(existing.values()), question_by_id)
    del model27
    torch.cuda.empty_cache()
    quality_path = out / "s18_c_quality_private.jsonl"
    quality_existing = _read(quality_path)
    for task_id, row in quality.items():
        if task_id not in quality_existing:
            _append(quality_path, row)
            quality_existing[task_id] = row
    quality = quality_existing
    metrics = _summarize(list(existing.values()), quality, targets, head_info, cv, structure, classifications)
    metrics["metadata"].update(
        {
            "phase": "Supplement18_C",
            "code_commit": s18._code_commit(),
            "model8": args.model8,
            "model27_judge_and_classifier": args.model27,
            "dtype": "bfloat16",
            "attention_implementation": "sdpa_bias_capture",
            "max_new_tokens": MAX_NEW_TOKENS,
            "conditions": {group: list(names) for group, names in CONDITIONS.items()},
            "active_rows": len(existing),
            "classifier_structure": structure27,
            "M1_bias": -1.0e4,
            "M2_replace_bias": "negative infinity as Supplement 17 quote+supp",
            "private_output_policy": "all 8B replies and 27B judge text remain in private raw files",
            "deviations": [
                (
                    "Supplement 17 Sections 4.1-4.5 were unavailable in the repository; "
                    "8B head selection follows the closest recoverable Supplement 16 two-fold rule-first procedure."
                ),
                (
                    "QC1 is provisionally operationalized as merged Top-1 localization >=0.80, "
                    "analogous to Supplement 16 B1; this is not asserted to reproduce the missing QC1 text."
                ),
                (
                    "Qwen3-8B config has null layer_types; all 36 layers were confirmed to contain "
                    "self_attn and treated as full attention."
                ),
                "Removed the supp-32 comparison under the required budget-reduction order.",
            ],
            "elapsed_seconds": time.monotonic() - started,
        }
    )
    tmp = metrics_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(metrics_path)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default=os.environ.get("S18_T3_QUESTIONS", "data/t3_questions.jsonl"))
    parser.add_argument("--model8", default=DEFAULT_8B)
    parser.add_argument("--model27", default=DEFAULT_27B)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()
    result = _run(args)
    print(
        json.dumps(
            {
                "phase": "C_complete",
                "QC1": result["QC1"],
                "QC2_prime": result["QC2_prime"],
                "output": str(Path(args.out)),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
