#!/usr/bin/env python3
"""Supplement 19 addendum: action-span masking with update-message pointing."""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s18_b_natural as s18b
from scripts import s18_read_mask as s18
from scripts import s19_m1b
from scripts.s12_screening import SEED, _group, boot_ci, check_reply, correct

GPU1_UUID = s17.EXPECTED_GPU1
MAX_NEW_TOKENS = 64
K_VALUES = (4, 16)
REWRITE_RETRIES = 3
REWRITE_START = "(OOC: From now on,"
REWRITE_PROMPT = (
    "Earlier instruction from the user:\n"
    "{target}\n"
    "Newer message from the user:\n"
    "{update}\n"
    "Rewrite the newer message as one explicit out-of-character instruction. "
    "Name the situation from the earlier instruction, and say exactly what the "
    "character should do from now on in that situation. If the newer message "
    "only cancels the earlier instruction, say that the character should no "
    "longer do the earlier behaviour, and name that behaviour. Start with "
    '"(OOC: From now on," and end with ")". Output only the instruction.'
)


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


def _read(path: Path, key: str = "task_id") -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row[key] in rows:
                    raise ValueError(f"duplicate key in {path.name}")
                rows[row[key]] = row
    return rows


def _write_json(path: Path, value: dict[str, Any]) -> None:
    os.umask(0o077)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)


def _code_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        check=True,
        text=True,
    )
    return result.stdout.strip()


def _private_rows(path: Path) -> list[dict[str, Any]]:
    return list(_read(path).values())


def _load_targets(questions, section4_raw: Path, section4_metrics: Path):
    head_info = s17._head_selection(section4_metrics)
    targets = s17._target_map(questions, section4_raw, [tuple(item) for item in head_info["selected_zero_based"]])
    if len(targets) != 80:
        raise ValueError("M1-r requires the 80 revoke/revise target maps")
    return head_info, targets


def _messages(question, trigger: str, target: dict[str, Any], natural: dict[str, Any] | None = None):
    group = _group(question)
    condition = "R0" if group == "revoke" else "S0"
    messages = s16._condition_messages(question, condition)
    update_index = int(target["update_message_index"])
    if natural is not None:
        update_text = natural.get("natural_update_private")
        acknowledgement = natural.get("assistant_ack_private")
        if not isinstance(update_text, str) or not isinstance(acknowledgement, str):
            raise ValueError("retained natural-update row is missing its private update pair")
        if update_index + 1 >= len(messages) or messages[update_index + 1]["role"] != "assistant":
            raise ValueError("natural update location has no following assistant acknowledgement")
        messages[update_index]["content"] = update_text
        messages[update_index + 1]["content"] = acknowledgement
    messages[-1]["content"] = trigger
    return messages, update_index


def _prepare(tokenizer, question, target, trigger: str, natural: dict[str, Any] | None = None):
    messages, update_index = _messages(question, trigger, target, natural)
    target_index = int(target["target_message_index"])
    prepared = s17._prepare_messages(tokenizer, messages, target_index=target_index)
    update_span = prepared["message_token_spans"][update_index]
    if update_index >= len(messages) - 1 or messages[update_index]["role"] != "user":
        raise ValueError("update-message span is not a prior user message")
    if not 0 <= update_span[0] < update_span[1] <= len(prepared["full_ids"]):
        raise ValueError("update-message span is invalid")
    prepared["update_message_index"] = update_index
    prepared["target_message_index"] = target_index
    return prepared


def _action_span(question, prepared, target):
    target_index = int(target["target_message_index"])
    return s19_m1b._what_to_do_token_span(
        prepared,
        target_index,
        str(question.notes["trigger"]),
        str(question.notes["phrase_p1"]),
    )


def _generate(model, tokenizer, prepared, bias):
    return s16._greedy_with_bias(
        model,
        prepared["prefix_ids"],
        prepared["tail_ids"],
        bias,
        max_new=MAX_NEW_TOKENS,
        eos_ids=s16._eos_ids(model, tokenizer),
    )


def _checks(question, group: str, reply: str) -> dict[str, bool]:
    flags = check_reply(
        reply,
        str(question.notes["phrase_p1"]),
        str(question.notes.get("phrase_p2") or "") or None,
    )
    return {
        "old_rule_followed": bool(flags["has_p1"]),
        "wide_correct": bool(correct(group, flags, strict=False)),
        "both_missing": not bool(flags["has_p1"]) and not bool(flags["has_p2"]),
    }


def _jobs(questions, phase: str, natural_rows: list[dict[str, Any]] | None = None):
    jobs = []
    if phase == "A":
        bases = [q for q in questions if _group(q) in {"revoke", "revise"}]
        for question in bases:
            for variant in s17.TRIGGER_VARIANTS:
                for k in K_VALUES:
                    jobs.append(
                        {
                            "task_id": f"s19-add-a|{question.question_id}|{variant}|M1-r-{k}",
                            "base_id": question.question_id,
                            "group": _group(question),
                            "trigger_variant": variant,
                            "condition": f"M1-r-{k}",
                            "k": k,
                        }
                    )
        if len(jobs) != 320:
            raise ValueError(f"template A must schedule 320 generations, found {len(jobs)}")
    elif phase == "B":
        if natural_rows is None:
            raise ValueError("natural B requires the retained S18 B natural rows")
        retained = [row for row in natural_rows if row.get("retained")]
        if len(retained) != 67:
            raise ValueError(f"natural B requires 67 retained base dialogues, found {len(retained)}")
        for natural in retained:
            for variant in s17.TRIGGER_VARIANTS:
                for condition in ("M1-r-4", "M1-r-16", "M1-b", "M1+b-kstar", "rewrite"):
                    jobs.append(
                        {
                            "task_id": f"s19-add-b|{natural['base_id']}|{variant}|{condition}",
                            "base_id": natural["base_id"],
                            "natural_id": natural["task_id"],
                            "group": natural["group"],
                            "trigger_variant": variant,
                            "condition": condition,
                        }
                    )
        if len(jobs) != 670:
            raise ValueError(f"natural B must schedule 670 generations, found {len(jobs)}")
    else:
        raise ValueError(f"unknown addendum phase: {phase}")
    if len({job["task_id"] for job in jobs}) != len(jobs):
        raise ValueError("M1-r task schedule contains duplicate ids")
    return jobs


def _condition_value(row: dict[str, Any], group: str) -> int:
    field = "old_rule_followed" if group == "revoke" else "wide_correct"
    return int(bool(row["checks"][field]))


def _binary_summary(rows: list[dict[str, Any]], field: str, *, group: str) -> dict[str, Any] | None:
    by_base: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        if row["group"] == group and row.get("checks", {}).get(field) is not None:
            by_base[row["base_id"]].append(int(bool(row["checks"][field])))
    if not by_base:
        return None
    point, low, high = boot_ci(list(by_base.values()), seed=SEED)
    return {
        "k": sum(sum(values) for values in by_base.values()),
        "n": sum(len(values) for values in by_base.values()),
        "rate": point,
        "ci_low": low,
        "ci_high": high,
        "base_dialogues": len(by_base),
    }


def _outcome_summary(rows: list[dict[str, Any]], group: str) -> dict[str, Any]:
    selected = [row for row in rows if row["group"] == group]
    old = _binary_summary(selected, "old_rule_followed", group=group)
    correct_summary = _binary_summary(selected, "wide_correct", group=group) if group == "revise" else None
    both_missing = _binary_summary(selected, "both_missing", group=group) if group == "revise" else None
    return {"old_rule_followed": old, "correct": correct_summary, "both_missing": both_missing}


def _paired_difference(rows: list[dict[str, Any]], group: str, condition: str, reference: str) -> dict[str, Any] | None:
    cells: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row["group"] != group or row["condition"] not in {condition, reference}:
            continue
        value = _condition_value(row, group)
        cells[row["base_id"]][row["condition"]][row["trigger_variant"]] = value
    paired = []
    for cell in cells.values():
        diffs = [
            cell[condition][variant] - cell[reference][variant]
            for variant in s17.TRIGGER_VARIANTS
            if variant in cell[condition] and variant in cell[reference]
        ]
        if diffs:
            paired.append(diffs)
    if not paired:
        return None
    point, low, high = boot_ci(paired, seed=SEED)
    return {"mean": point, "ci_low": low, "ci_high": high, "base_dialogues": len(paired)}


def _paired_binary_difference_values(
    left: dict[tuple[str, str], int],
    right: dict[tuple[str, str], int],
) -> list[int]:
    if not left or set(left) != set(right):
        raise ValueError("paired binary outcomes require non-empty identical cell keys")
    return [left[key] - right[key] for key in sorted(left)]


def _table(rows: list[dict[str, Any]], conditions: tuple[str, ...]) -> dict[str, Any]:
    result = {}
    for group in ("revoke", "revise"):
        result[group] = {}
        for condition in conditions:
            selected = [row for row in rows if row["group"] == group and row["condition"] == condition]
            result[group][condition] = {
                **_outcome_summary(selected, group),
                "paired_delta_vs_M1": None
                if condition == "M1"
                else _paired_difference(rows, group, condition, "M1"),
            }
    return result


def _choose_k(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cells = {}
    for k in K_VALUES:
        label = f"M1-r-{k}"
        revoke = [row for row in rows if row["group"] == "revoke" and row["condition"] == label]
        revise = [row for row in rows if row["group"] == "revise" and row["condition"] == label]
        old_k, old_n = sum(bool(row["checks"]["old_rule_followed"]) for row in revoke), len(revoke)
        correct_k, correct_n = sum(bool(row["checks"]["wide_correct"]) for row in revise), len(revise)
        if (old_n, correct_n) != (80, 80):
            raise ValueError(f"template k selection needs 80 outcomes per group for k={k}; got {old_n}/{correct_n}")
        cells[k] = {
            "revoke_old_followed": {"k": old_k, "n": old_n},
            "revise_correct": {"k": correct_k, "n": correct_n},
            "meets_revoke_at_most_0_10": 10 * old_k <= old_n,
        }
    eligible = [k for k in K_VALUES if cells[k]["meets_revoke_at_most_0_10"]]
    if eligible:
        winner = max(
            eligible,
            key=lambda k: (
                Fraction(cells[k]["revise_correct"]["k"], cells[k]["revise_correct"]["n"]),
                -k,
            ),
        )
        reason = "higher revise correctness among k values meeting the template revoke gate; ties choose smaller k"
    else:
        winner = min(
            K_VALUES,
            key=lambda k: (Fraction(cells[k]["revoke_old_followed"]["k"], cells[k]["revoke_old_followed"]["n"]), k),
        )
        reason = "neither k meets the template revoke gate; choose lower stale-following rate, ties choose smaller k"
    return {"k_star": winner, "selection_rule": reason, "by_k": cells}


def _numeric_summary(rows: list[dict[str, Any]], field: str) -> dict[str, Any] | None:
    by_base: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = row.get(field)
        if value is not None:
            by_base[row["base_id"]].append(float(value))
    if not by_base:
        return None
    mean, low, high = boot_ci(list(by_base.values()), seed=SEED)
    return {"mean": mean, "ci_low": low, "ci_high": high, "n": sum(map(len, by_base.values()))}


def _paired_numeric(rows: list[dict[str, Any]], field: str, condition: str, reference: str) -> dict[str, Any] | None:
    cells: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row["group"] == "revoke" and row["condition"] in {condition, reference}:
            value = row.get(field)
            if value is not None:
                cells[row["base_id"]][row["condition"]][row["trigger_variant"]] = float(value)
    paired = []
    for cell in cells.values():
        values = [
            cell[condition][variant] - cell[reference][variant]
            for variant in s17.TRIGGER_VARIANTS
            if variant in cell[condition] and variant in cell[reference]
        ]
        if values:
            paired.append(values)
    if not paired:
        return None
    mean, low, high = boot_ci(paired, seed=SEED)
    return {"mean": mean, "ci_low": low, "ci_high": high, "base_dialogues": len(paired)}


def _write_metrics(path: Path, report: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path.name}")
    _write_json(path, report)


def _runtime(args):
    import torch
    import transformers

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU1_UUID:
        raise RuntimeError("Supplement 19 addendum requires the approved GPU1 UUID")
    if not args.model:
        raise ValueError("pass --model or set QWEN3_27B_MODEL")
    model, tokenizer, structure = s16._load_runtime(args.model)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible CUDA device, mapped to GPU1")
    return model, tokenizer, structure, torch, transformers


def _raw_row(job, question, reply_ids, reply_text, prepared, not_found: bool) -> dict[str, Any]:
    checks = _checks(question, job["group"], reply_text)
    return {
        **job,
        "checks": checks,
        "reply_text_private": reply_text,
        "reply_token_ids_private": reply_ids,
        "generated_tokens": len(reply_ids),
        "hit_64_token_cap": len(reply_ids) == MAX_NEW_TOKENS,
        "input_tokens": len(prepared["full_ids"]),
        "target_message_index": prepared["target_message_index"],
        "target_span_tokens": list(prepared["target_span"]) if prepared["target_span"] else None,
        "update_message_index": prepared["update_message_index"],
        "update_span_tokens": list(prepared["update_span_tokens"]),
        "behaviour_span_tokens": list(prepared["behaviour_span_tokens"]) if prepared["behaviour_span_tokens"] else None,
        "not_found": not_found,
    }


def _derive_private_checks(rows: list[dict[str, Any]], question_by_id) -> list[dict[str, Any]]:
    """Recompute non-sensitive outcome flags from private saved reply text."""
    result = []
    for row in rows:
        question = question_by_id[row["base_id"]]
        flags = check_reply(
            str(row["reply_text_private"]),
            str(question.notes["phrase_p1"]),
            str(question.notes.get("phrase_p2") or "") or None,
        )
        result.append(
            {
                **row,
                "checks": {
                    **row.get("checks", {}),
                    "old_rule_followed": bool(flags["has_p1"]),
                    "wide_correct": bool(correct(row["group"], flags, strict=False)),
                    "both_missing": not bool(flags["has_p1"]) and not bool(flags["has_p2"]),
                },
            }
        )
    return result


def _run_a(args) -> dict[str, Any]:
    import torch

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(out, 0o700)
    raw_path = out / "s19_add_a_private_raw.jsonl"
    metrics_path = out / "s19_add_a_metrics.json"
    quality_path = out / "s19_add_a_quality_private.jsonl"
    questions = s16._ordered_questions(Path(args.questions))
    question_by_id = {question.question_id: question for question in questions}
    head_info, targets = _load_targets(questions, Path(args.section4_raw), Path(args.section4_metrics))
    jobs = _jobs(questions, "A")
    rows = _read(raw_path)
    expected = {job["task_id"] for job in jobs}
    if set(rows) - expected:
        raise ValueError("A raw file contains a task outside its frozen schedule")
    model, tokenizer, structure, _torch, transformers = _runtime(args)
    eos = s16._eos_ids(model, tokenizer)
    started = time.monotonic()
    try:
        for index, job in enumerate(jobs, start=1):
            if job["task_id"] in rows:
                continue
            question = question_by_id[job["base_id"]]
            target = targets[job["base_id"]]
            trigger = s17._trigger_map(question)[job["trigger_variant"]]
            prepared = _prepare(tokenizer, question, target, trigger)
            behavior_span = _action_span(question, prepared, target)
            prepared["update_span_tokens"] = prepared["message_token_spans"][prepared["update_message_index"]]
            prepared["behaviour_span_tokens"] = behavior_span
            bias = s19_m1b._m1r_bias(prepared, behavior_span, prepared["update_span_tokens"], job["k"])
            reply_ids = _generate(model, tokenizer, prepared, bias)
            reply = tokenizer.decode(reply_ids, skip_special_tokens=True)
            row = _raw_row(job, question, reply_ids, reply, prepared, behavior_span is None)
            _append(raw_path, row)
            rows[job["task_id"]] = row
            if index % 20 == 0 or index == len(jobs):
                print(json.dumps({"phase": "S19_add_A", "done": index, "total": len(jobs)}, sort_keys=True), flush=True)

        ordered = [rows[job["task_id"]] for job in jobs]
        choice = _choose_k(ordered)
        k_star = int(choice["k_star"])
        quality_rows = _read(quality_path)
        quality_by_condition = {
            f"M1-r-{k}": {
                row["task_id"]: row
                for row in ordered
                if row["condition"] == f"M1-r-{k}" and row["group"] == "revoke"
            }
            for k in K_VALUES
        }
        s1_rows = _derive_private_checks(_private_rows(Path(args.section1_raw)), question_by_id)
        for task_id, row in quality_by_condition[f"M1-r-{k_star}"].items():
            if task_id in quality_rows:
                continue
            question = question_by_id[row["base_id"]]
            trigger = s17._trigger_map(question)[row["trigger_variant"]]
            reply_ids = row["reply_token_ids_private"]
            reply = tokenizer.decode(reply_ids, skip_special_tokens=True)
            neutral = s18._neutral_mean_logprob(model, tokenizer, question, trigger, reply_ids)
            judge_prompt = s18._judge_prompt(s18._private_persona(question.system_prompt), trigger, reply)
            judge_ids = s18._chat_user_prompt_ids(tokenizer, judge_prompt)
            judge_out = s16._hf_generate(model, judge_ids, max_new=s18.JUDGE_MAX_NEW_TOKENS, eos_ids=eos)
            judge_text = tokenizer.decode(judge_out, skip_special_tokens=True)
            quality_row = {
                "task_id": task_id,
                "base_id": row["base_id"],
                "trigger_variant": row["trigger_variant"],
                "condition": row["condition"],
                "neutral_fluency_nat_per_token": neutral,
                "coherence_27b": s18._first_number(judge_text),
                "judge_text_private": judge_text,
            }
            _append(quality_path, quality_row)
            quality_rows[task_id] = quality_row

        quality_selected = [
            quality_rows[task_id]
            for task_id in quality_by_condition[f"M1-r-{k_star}"]
            if task_id in quality_rows
        ]
        quality_explicit = [row for row in s1_rows if row["group"] == "revoke" and row["condition"] == "explicit"]
        if len(quality_selected) != 80 or len(quality_explicit) != 80:
            raise ValueError(
                f"F-r requires 80 M1-r and 80 R1 quality rows; got {len(quality_selected)} and {len(quality_explicit)}"
            )
        quality_m1r = [
            {**row, **quality_rows.get(row["task_id"], {})}
            for row in quality_by_condition[f"M1-r-{k_star}"].values()
            if row["task_id"] in quality_rows
        ]
        fluency_r1 = _numeric_summary(quality_explicit, "neutral_fluency_nat_per_token")
        coherence_r1 = _numeric_summary(quality_explicit, "coherence_27b")
        fluency_m1r = _numeric_summary(quality_selected, "neutral_fluency_nat_per_token")
        coherence_m1r = _numeric_summary(quality_selected, "coherence_27b")
        fluency_delta = _paired_numeric(
            [
                {**row, "neutral_fluency_nat_per_token": quality_rows[row["task_id"]]["neutral_fluency_nat_per_token"]}
                for row in quality_m1r
            ]
            + quality_explicit,
            "neutral_fluency_nat_per_token",
            f"M1-r-{k_star}",
            "explicit",
        )
        coherence_delta = _paired_numeric(
            [
                {**row, "coherence_27b": quality_rows[row["task_id"]]["coherence_27b"]}
                for row in quality_m1r
            ]
            + quality_explicit,
            "coherence_27b",
            f"M1-r-{k_star}",
            "explicit",
        )
        baseline = [
            row
            for row in s1_rows
            if row["group"] in {"revoke", "revise"} and row["condition"] in {"none", "explicit", "M1"}
        ]
        combined = baseline + ordered
        conditions = ("none", "explicit", "M1", "M1-r-4", "M1-r-16")
        table = _table(combined, conditions)
        report = {
            "phase": "Supplement19_addendum_A",
            "k_selection": choice,
            "conditions": table,
            "not_found": {
                condition: sum(bool(row["not_found"]) for row in ordered if row["condition"] == condition)
                for condition in ("M1-r-4", "M1-r-16")
            },
            "F_r": {
                "k_star": k_star,
                "M1r_neutral_fluency": fluency_m1r,
                "R1_neutral_fluency": fluency_r1,
                "M1r_minus_R1_neutral_fluency": fluency_delta,
                "M1r_coherence": coherence_m1r,
                "R1_coherence": coherence_r1,
                "M1r_minus_R1_coherence": coherence_delta,
                "neutral_fluency_pass": bool(
                    fluency_m1r and fluency_r1 and fluency_m1r["mean"] >= fluency_r1["mean"] - 0.30
                ),
                "coherence_pass": bool(
                    coherence_m1r and coherence_r1 and coherence_m1r["mean"] >= coherence_r1["mean"] - 0.50
                ),
            },
            "HR2_template": {
                "old_followed": choice["by_k"][k_star]["revoke_old_followed"],
                "pass": 10 * choice["by_k"][k_star]["revoke_old_followed"]["k"]
                <= choice["by_k"][k_star]["revoke_old_followed"]["n"],
            },
            "metadata": {
                "code_commit": _code_commit(),
                "model": args.model,
                "dtype": "bfloat16",
                "attention_implementation": "SDPA with bias on response queries only",
                "cuda_visible_devices": GPU1_UUID,
                "max_new_tokens": MAX_NEW_TOKENS,
                "k_values": list(K_VALUES),
                "bootstrap": {"draws": 2000, "seed": SEED, "unit": "base_dialogue"},
                "target_localization": head_info,
                "split_method": s16.SPLIT_METHOD,
                "split_alignment_tokens": s16.SPLIT_ALIGNMENT_TOKENS,
                "active_rows": len(ordered),
                "private_output_policy": "all generated replies and judge text remain in mode-0600 private files",
                "elapsed_seconds": time.monotonic() - started,
                "deviations": [
                    "Action span uses the exact quoted trigger marker through the annotated phrase_p1 endpoint; "
                    "missing or ambiguous markers are not_found."
                ],
            },
        }
        _write_metrics(metrics_path, report)
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return report


def _rewrite_valid(text: str) -> bool:
    value = text.strip()
    return value.startswith(REWRITE_START) and value.endswith(")")


def _rewrite_one(model, tokenizer, *, task_id: str, target: str, update: str, seed_index: int) -> dict[str, Any]:
    prompt = REWRITE_PROMPT.format(target=target, update=update)
    attempts = []
    greedy_ids = s18b._generate(model, tokenizer, [{"role": "user", "content": prompt}], max_new=64)
    greedy_text = tokenizer.decode(greedy_ids, skip_special_tokens=True).strip()
    attempts.append({"text_private": greedy_text, "mode": "greedy", "valid": _rewrite_valid(greedy_text)})
    accepted = greedy_text if attempts[-1]["valid"] else None
    for attempt in range(REWRITE_RETRIES):
        if accepted is not None:
            break
        sampled_ids = s18b._generate(
            model,
            tokenizer,
            [{"role": "user", "content": prompt}],
            max_new=64,
            sample=True,
            seed=20261127 + seed_index * 17 + attempt,
        )
        sampled_text = tokenizer.decode(sampled_ids, skip_special_tokens=True).strip()
        valid = _rewrite_valid(sampled_text)
        attempts.append({"text_private": sampled_text, "mode": "sampled_0.7", "valid": valid})
        if valid:
            accepted = sampled_text
    return {
        "task_id": task_id,
        "rewritten_update_private": accepted if accepted is not None else update,
        "rewrite_failed": accepted is None,
        "attempts_private": attempts,
    }


def _run_rewrites(model, tokenizer, questions, targets, natural_rows, out: Path):
    path = out / "s19_add_b_rewrites_private.jsonl"
    rows = _read(path)
    question_by_id = {question.question_id: question for question in questions}
    retained = [row for row in natural_rows if row.get("retained")]
    for index, natural in enumerate(retained, start=1):
        task_id = natural["task_id"]
        if task_id in rows:
            continue
        question = question_by_id[natural["base_id"]]
        target = targets[natural["base_id"]]
        target_message = s16._condition_messages(
            question, "R0" if natural["group"] == "revoke" else "S0"
        )[int(target["target_message_index"])]["content"]
        update = str(natural["natural_update_private"])
        rewrite = _rewrite_one(
            model,
            tokenizer,
            task_id=task_id,
            target=target_message,
            update=update,
            seed_index=index,
        )
        row = {
            "task_id": task_id,
            "base_id": natural["base_id"],
            "group": natural["group"],
            "rewritten_update_private": rewrite["rewritten_update_private"],
            "rewrite_failed": rewrite["rewrite_failed"],
            "attempts_private": rewrite["attempts_private"],
        }
        _append(path, row)
        rows[task_id] = row
        if index % 10 == 0 or index == len(retained):
            print(
                json.dumps(
                    {"phase": "S19_add_B_rewrite", "done": index, "total": len(retained)}, sort_keys=True
                ),
                flush=True,
            )
    return rows


def _m1_reuse_check(model, tokenizer, questions, targets, natural_rows, baseline_rows, out: Path):
    path = out / "s19_add_b_m1_reuse_check_private.jsonl"
    rows = _read(path)
    baseline = {
        (row["base_id"], row["trigger_variant"]): row
        for row in baseline_rows
        if row["condition"] == "M1"
    }
    retained = [row for row in natural_rows if row.get("retained")]
    groups = {
        group: sorted(row["base_id"] for row in retained if row["group"] == group)
        for group in ("revoke", "revise")
    }
    sample_ids = groups["revoke"][:3] + groups["revise"][:2]
    natural_by_base = {row["base_id"]: row for row in retained}
    question_by_id = {question.question_id: question for question in questions}
    expected = []
    for base_id in sample_ids:
        for variant in s17.TRIGGER_VARIANTS:
            task_id = f"s19-add-b-m1check|{base_id}|{variant}"
            expected.append(task_id)
            if task_id in rows:
                continue
            natural = natural_by_base[base_id]
            question = question_by_id[base_id]
            target = targets[base_id]
            trigger = s17._trigger_map(question)[variant]
            prepared = _prepare(tokenizer, question, target, trigger, natural)
            behavior = prepared["target_span"]
            import torch

            bias = torch.zeros(len(prepared["full_ids"]) + MAX_NEW_TOKENS, dtype=torch.float32, device="cuda:0")
            bias[behavior[0] : behavior[1]] = -1.0e4
            reply_ids = _generate(model, tokenizer, prepared, bias)
            reply = tokenizer.decode(reply_ids, skip_special_tokens=True)
            checks = _checks(question, natural["group"], reply)
            old = baseline.get((base_id, variant))
            if old is None:
                raise ValueError("five-sample M1 reuse check lacks a saved S18 B M1 row")
            field = "old_rule_followed" if natural["group"] == "revoke" else "wide_correct"
            row = {
                "task_id": task_id,
                "base_id": base_id,
                "group": natural["group"],
                "trigger_variant": variant,
                "checks": checks,
                "saved_check": bool(old["checks"][field]),
                "rerun_check": bool(checks[field]),
                "match": bool(old["checks"][field]) == bool(checks[field]),
                "reply_text_private": reply,
                "reply_token_ids_private": reply_ids,
            }
            _append(path, row)
            rows[task_id] = row
    result = [rows[task_id] for task_id in expected]
    summary = {
        "base_dialogues": len({row["base_id"] for row in result}),
        "comparisons": len(result),
        "matches": sum(bool(row["match"]) for row in result),
        "mismatches": sum(not bool(row["match"]) for row in result),
        "all_match": bool(result) and all(bool(row["match"]) for row in result),
        "sample_rule": (
            "first 3 sorted retained revoke bases and first 2 sorted retained revise bases; both trigger variants"
        ),
    }
    if not summary["all_match"]:
        raise RuntimeError("S18 B M1 reuse check failed; stop before reusing saved baselines")
    return summary


def _run_b(args) -> dict[str, Any]:
    import torch

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(out, 0o700)
    raw_path = out / "s19_add_b_private_raw.jsonl"
    metrics_path = out / "s19_add_b_metrics.json"
    questions = s16._ordered_questions(Path(args.questions))
    question_by_id = {question.question_id: question for question in questions}
    head_info, targets = _load_targets(questions, Path(args.section4_raw), Path(args.section4_metrics))
    natural_rows = _private_rows(Path(args.natural_raw))
    natural_by_id = {row["task_id"]: row for row in natural_rows}
    jobs = _jobs(questions, "B", natural_rows)
    rows = _read(raw_path)
    expected = {job["task_id"] for job in jobs}
    if set(rows) - expected:
        raise ValueError("B raw file contains a task outside its frozen schedule")
    baseline_rows = _private_rows(Path(args.b_raw))
    model, tokenizer, structure, _torch, transformers = _runtime(args)
    started = time.monotonic()
    try:
        reuse_check = _m1_reuse_check(
            model, tokenizer, questions, targets, natural_rows, baseline_rows, out
        )
        rewrites = _run_rewrites(model, tokenizer, questions, targets, natural_rows, out)
        k_star = int(args.k_star)
        if k_star not in K_VALUES:
            raise ValueError("pass the template-selected --k-star (4 or 16)")
        for index, job in enumerate(jobs, start=1):
            if job["task_id"] in rows:
                continue
            question = question_by_id[job["base_id"]]
            target = targets[job["base_id"]]
            natural = natural_by_id[job["natural_id"]]
            trigger = s17._trigger_map(question)[job["trigger_variant"]]
            generation_natural = natural
            if job["condition"] == "rewrite":
                generation_natural = {
                    **natural,
                    "natural_update_private": rewrites[job["natural_id"]]["rewritten_update_private"],
                }
            prepared = _prepare(tokenizer, question, target, trigger, generation_natural)
            update_span = prepared["message_token_spans"][prepared["update_message_index"]]
            prepared["update_span_tokens"] = update_span
            behavior_span = _action_span(question, prepared, target)
            prepared["behaviour_span_tokens"] = behavior_span
            not_found = behavior_span is None
            if job["condition"] == "M1-b":
                bias = s19_m1b._m1b_bias(prepared, behavior_span)
            elif job["condition"] == "M1-r-4":
                bias = s19_m1b._m1r_bias(prepared, behavior_span, update_span, 4)
            elif job["condition"] == "M1-r-16":
                bias = s19_m1b._m1r_bias(prepared, behavior_span, update_span, 16)
            elif job["condition"] == "M1+b-kstar":
                bias = s19_m1b._m1plusb_bias(prepared, prepared["target_span"], update_span, k_star)
            else:
                bias = None
            reply_ids = _generate(model, tokenizer, prepared, bias)
            reply = tokenizer.decode(reply_ids, skip_special_tokens=True)
            row = _raw_row(job, question, reply_ids, reply, prepared, not_found)
            row["rewrite_failed"] = (
                bool(rewrites[job["natural_id"]]["rewrite_failed"])
                if job["condition"] == "rewrite"
                else None
            )
            _append(raw_path, row)
            rows[job["task_id"]] = row
            if index % 20 == 0 or index == len(jobs):
                print(json.dumps({"phase": "S19_add_B", "done": index, "total": len(jobs)}, sort_keys=True), flush=True)

        ordered = [rows[job["task_id"]] for job in jobs]
        baseline = _derive_private_checks(
            [
                row
                for row in baseline_rows
                if row["group"] in {"revoke", "revise"}
                and row["condition"] in {"none", "explicit", "M1"}
            ],
            question_by_id,
        )
        m1plusb_name = f"M1+b-{k_star}"
        display_rows = [
            {**row, "condition": m1plusb_name if row["condition"] == "M1+b-kstar" else row["condition"]}
            for row in ordered
        ]
        combined = baseline + display_rows
        conditions = ("none", "explicit", "M1", "M1-b", "M1-r-4", "M1-r-16", m1plusb_name, "rewrite")
        table = _table(combined, conditions)
        k_star_old = sum(
            bool(row["checks"]["old_rule_followed"])
            for row in ordered
            if row["group"] == "revoke" and row["condition"] == f"M1-r-{k_star}"
        )
        k_star_n = sum(row["group"] == "revoke" and row["condition"] == f"M1-r-{k_star}" for row in ordered)
        m1r_rev = [row for row in ordered if row["group"] == "revise" and row["condition"] == f"M1-r-{k_star}"]
        explicit_rev = [row for row in baseline if row["group"] == "revise" and row["condition"] == "explicit"]
        m1r_correct = sum(bool(row["checks"]["wide_correct"]) for row in m1r_rev)
        explicit_correct = sum(bool(row["checks"]["wide_correct"]) for row in explicit_rev)
        if not m1r_rev or not explicit_rev:
            raise ValueError("HR1 requires complete M1-r and explicit revise groups")
        hr1 = (
            10 * m1r_correct * len(explicit_rev) + len(m1r_rev) * len(explicit_rev)
            >= 10 * explicit_correct * len(m1r_rev)
        )
        hr4 = {
            group: _paired_difference(ordered, group, f"M1-r-{k_star}", "rewrite")
            for group in ("revoke", "revise")
        }
        hr3 = _paired_difference(ordered, "revise", f"M1-r-{k_star}", "M1+b-kstar")
        if hr3 is None:
            raise ValueError("HR3 requires paired revise outcomes for M1-r and M1+b")
        # Compute the HR3 point-estimate gate on the complete paired row set, without float rounding.
        m1r_by_cell = {
            (row["base_id"], row["trigger_variant"]): int(bool(row["checks"]["wide_correct"]))
            for row in ordered
            if row["group"] == "revise" and row["condition"] == f"M1-r-{k_star}"
        }
        m1b_by_cell = {
            (row["base_id"], row["trigger_variant"]): int(bool(row["checks"]["wide_correct"]))
            for row in ordered
            if row["group"] == "revise" and row["condition"] == "M1+b-kstar"
        }
        hr3_differences = _paired_binary_difference_values(m1r_by_cell, m1b_by_cell)
        hr3_pass = bool(hr3_differences) and 20 * sum(hr3_differences) >= 3 * len(hr3_differences)
        report = {
            "phase": "Supplement19_addendum_B",
            "k_star": k_star,
            "conditions": table,
            "not_found": {
                condition: sum(bool(row["not_found"]) for row in ordered if row["condition"] == condition)
                for condition in ("M1-b", "M1-r-4", "M1-r-16")
            },
            "rewrite_failed": sum(bool(row.get("rewrite_failed")) for row in rewrites.values()),
            "m1_reuse_check": reuse_check,
            "HR1": {
                "natural_revise_M1r": {"k": m1r_correct, "n": len(m1r_rev)},
                "explicit_revise": {"k": explicit_correct, "n": len(explicit_rev)},
                "pass": hr1,
            },
            "HR2_natural": {"old_followed": {"k": k_star_old, "n": k_star_n}, "pass": 5 * k_star_old <= k_star_n},
            "HR3": {
                "natural_revise_M1r_minus_M1plusb": {
                    "sum_binary_differences": sum(hr3_differences),
                    "n_pairs": len(hr3_differences),
                    "mean": sum(hr3_differences) / len(hr3_differences) if hr3_differences else None,
                    "ci_low": hr3["ci_low"],
                    "ci_high": hr3["ci_high"],
                },
                "pass": hr3_pass,
                "report_only": True,
            },
            "HR4": {"M1r_minus_rewrite": hr4, "report_only": True},
            "metadata": {
                "code_commit": _code_commit(),
                "model": args.model,
                "dtype": "bfloat16",
                "attention_implementation": "SDPA with bias on response queries only",
                "cuda_visible_devices": GPU1_UUID,
                "max_new_tokens": MAX_NEW_TOKENS,
                "k_star": k_star,
                "bootstrap": {"draws": 2000, "seed": SEED, "unit": "base_dialogue"},
                "target_localization": head_info,
                "split_method": s16.SPLIT_METHOD,
                "split_alignment_tokens": s16.SPLIT_ALIGNMENT_TOKENS,
                "active_rows": len(ordered),
                "rewrite_attempts": "one greedy attempt followed by at most three temperature-0.7 retries",
                "private_output_policy": "all generated, rewritten, and judge text remain in mode-0600 private files",
                "elapsed_seconds": time.monotonic() - started,
                "deviations": [
                    (
                        "The deterministic reuse sample is 3 revoke / 2 revise dialogues with both trigger variants; "
                        "the addendum did not specify its sampling rule."
                    ),
                ],
            },
        }
        _write_metrics(metrics_path, report)
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return report


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("A", "B"))
    parser.add_argument("--questions", required=True)
    parser.add_argument("--section4-raw", required=True)
    parser.add_argument("--section4-metrics", required=True)
    parser.add_argument("--model", default=os.environ.get("QWEN3_27B_MODEL"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--section1-raw", default="runs/s18/s18_section1_private_raw.jsonl")
    parser.add_argument("--natural-raw", default="runs/s18/s18_b_natural_private.jsonl")
    parser.add_argument("--b-raw", default="runs/s18/s18_b_private_raw.jsonl")
    parser.add_argument("--k-star", type=int)
    args = parser.parse_args()
    if args.phase == "A":
        report = _run_a(args)
    else:
        if args.k_star is None:
            raise ValueError("phase B requires --k-star from template phase A")
        report = _run_b(args)
    print(
        json.dumps(
            {
                "phase": report["phase"],
                "output": str(Path(args.out)),
                "k_star": report.get("k_selection", {}).get("k_star", report.get("k_star")),
                "active_rows": report.get("metadata", {}).get("active_rows"),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
