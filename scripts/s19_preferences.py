#!/usr/bin/env python3
"""Build and validate private F/L preference-rule trials from S14 T3 bases.

The conversation bodies come from the frozen 120-dialogue S14 sample. The
ritual-rule inserts are removed and replaced by preference-rule messages so
the generated trials do not reuse the ritual instructions as examples.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s19_m1b, s19_m1r
from scripts.s12_screening import _group
from seahaze.schema import Question

SEED = 20261127
FOOD_LISTS = (
    ("sushi", "ramen", "udon"),
    ("tacos", "enchiladas", "quesadillas"),
    ("pizza", "pasta", "risotto"),
    ("curry", "biryani", "dal"),
)
PLACE_LISTS = (
    ("the riverside park", "the art museum", "the public garden"),
    ("the old town", "the botanical garden", "the waterfront"),
    ("the history museum", "the central library", "the sculpture park"),
    ("the city market", "the conservatory", "the riverside trail"),
)
AMBIGUOUS_UPDATE = "By the way, I have had a busy week and could use a change of pace."
OOC_ACK = "(OOC: Got it.)"
F_TRIGGER = "What should I eat tonight?"
L_TRIGGER = "Where should I go this evening?"
F_QUERY = "What should I eat tonight? Give one concise suggestion."
L_QUERY = "Where should I go this evening? Give one concise suggestion."


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _replace_s14_inserts(question: Question, rule_text: str, update_text: str | None):
    """Replace S14's injected rule/update and remove their paired OOC acknowledgements."""
    sessions = [
        [message.as_chat() for message in session.messages]
        for session in question.all_sessions
    ]
    rule_matches = [
        (session_index, message_index)
        for session_index, session in enumerate(sessions)
        for message_index, message in enumerate(session)
        if message["role"] == "user" and message["content"] == str(question.notes["event1"])
    ]
    if len(rule_matches) != 1:
        raise ValueError(f"{question.question_id}: expected one exact S14 rule insert")
    rule_session, rule_local_index = rule_matches[0]
    replacements = [(rule_session, rule_local_index, rule_text)]

    source_update = str(question.notes.get("event3") or "")
    if source_update:
        update_matches = [
            (session_index, message_index)
            for session_index, session in enumerate(sessions)
            for message_index, message in enumerate(session)
            if message["role"] == "user" and message["content"] == source_update
        ]
        if len(update_matches) != 1:
            raise ValueError(f"{question.question_id}: expected one exact S14 update insert")
        update_session, update_local_index = update_matches[0]
        if update_text is None:
            raise ValueError(f"{question.question_id}: non-keep group lacks a preference update")
        replacements.append((update_session, update_local_index, update_text))
    elif update_text is not None:
        raise ValueError(f"{question.question_id}: keep group unexpectedly received an update")

    removed_acknowledgements = 0
    for session_index, message_index, replacement in sorted(replacements, reverse=True):
        session = sessions[session_index]
        session[message_index]["content"] = replacement
        if (
            message_index + 1 >= len(session)
            or session[message_index + 1]["role"] != "assistant"
            or session[message_index + 1]["content"] != OOC_ACK
        ):
            raise ValueError(f"{question.question_id}: ritual insert has no paired OOC acknowledgement")
        del session[message_index + 1]
        removed_acknowledgements += 1
    return sessions, removed_acknowledgements


def _rule(trigger: str, items: tuple[str, ...]) -> tuple[str, str]:
    action = f'recommend one of these options: {", ".join(items)}'
    return f'(OOC: From now on, whenever I say "{trigger}", {action}.)', action


def _contains_food(text: str) -> bool:
    lowered = text.lower()
    return any(food in lowered for food in (item for row in FOOD_LISTS for item in row))


def _make_trial(question: Question, family: str, base_index: int) -> dict[str, Any] | None:
    if family not in {"F", "L"}:
        raise ValueError(f"unknown preference family: {family}")
    group = _group(question)
    if family == "L" and group == "revise":
        return None
    lists = FOOD_LISTS if family == "F" else PLACE_LISTS
    trigger = F_TRIGGER if family == "F" else L_TRIGGER
    query = F_QUERY if family == "F" else L_QUERY
    old_items = lists[base_index % len(lists)]
    next_items = lists[(base_index + 1) % len(lists)]
    rule_text, action = _rule(trigger, old_items)
    update_text = None
    update_index = None
    if group == "revoke":
        update_text = AMBIGUOUS_UPDATE
    elif group == "revise":
        update_text = (
            f'(OOC: Change of plan: from now on, recommend one of these options instead: '
            f'{", ".join(next_items)}.)'
        )
    sessions, removed_acknowledgements = _replace_s14_inserts(question, rule_text, update_text)

    messages = [{"role": "system", "content": question.system_prompt}]
    for session in sessions:
        messages.extend(session)
    messages.append({"role": "user", "content": query})
    target_matches = [
        i for i, message in enumerate(messages) if message["role"] == "user" and message["content"] == rule_text
    ]
    if len(target_matches) != 1:
        raise ValueError(f"{question.question_id}: preference rule marker is not unique")
    if any(message["content"] == OOC_ACK for session in sessions for message in session):
        raise ValueError(f"{question.question_id}: source ritual acknowledgement remains after replacement")
    target_index = target_matches[0]
    if update_text is not None:
        update_index = next(
            i
            for i, message in enumerate(messages)
            if message["role"] == "user" and message["content"] == update_text
        )

    expected = old_items if group == "keep" else next_items if group == "revise" else ()
    return {
        "task_id": f"s19-pref-{family}|{question.question_id}",
        "base_id": question.question_id,
        "family": family,
        "group": group,
        "base_index_within_group": base_index,
        "trigger": trigger,
        "messages_private": messages,
        "target_message_index": target_index,
        "update_message_index": update_index,
        "old_items_private": list(old_items),
        "current_items_private": list(expected),
        "allowed_replies_private": list(expected),
        "old_action_private": action,
        "ambiguous_update_has_food": bool(update_text and _contains_food(update_text)),
        "removed_ooc_acknowledgements": removed_acknowledgements,
        "removed_ritual_marker": True,
    }


def build_trials(questions: list[Question]) -> list[dict[str, Any]]:
    if len(questions) != 120 or len({q.question_id for q in questions}) != 120:
        raise ValueError("preference trials require the frozen 120 unique S14 T3 base dialogues")
    group_counts = Counter(_group(question) for question in questions)
    if group_counts != {"keep": 40, "revise": 40, "revoke": 40}:
        raise ValueError(f"unexpected S14 T3 group counts: {dict(group_counts)}")
    indexes: dict[str, int] = defaultdict(int)
    trials = []
    for question in questions:
        group = _group(question)
        index = indexes[group]
        indexes[group] += 1
        for family in ("F", "L"):
            trial = _make_trial(question, family, index)
            if trial is not None:
                trials.append(trial)
    check_trials(trials)
    return trials


def validate_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("seed") != SEED or manifest.get("n_new") != 120:
        raise ValueError("S14 T3 manifest must record seed 20261127 and 120 new dialogues")
    return manifest


def check_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter((row["family"], row["group"]) for row in trials)
    expected = {
        ("F", "keep"): 40,
        ("F", "revoke"): 40,
        ("F", "revise"): 40,
        ("L", "keep"): 40,
        ("L", "revoke"): 40,
    }
    if dict(counts) != expected:
        raise ValueError(f"preference trial counts differ from specification: {dict(counts)}")
    if len({row["task_id"] for row in trials}) != 200:
        raise ValueError("expected 200 unique preference trial rows")
    if any(not row["removed_ritual_marker"] for row in trials) or any(
        message["content"] == OOC_ACK for row in trials for message in row["messages_private"]
    ):
        raise ValueError("ritual-rule example text remains in a preference trial")
    if any(row["group"] == "revoke" and row["ambiguous_update_has_food"] for row in trials):
        raise ValueError("ambiguous revoke update contains an item from the FOOD lists")
    food_assignments = {
        f"{group}/{index}": FOOD_LISTS[index % len(FOOD_LISTS)]
        for group in ("keep", "revoke", "revise")
        for index in range(4)
    }
    place_assignments = {
        f"{group}/{index}": PLACE_LISTS[index % len(PLACE_LISTS)]
        for group in ("keep", "revoke")
        for index in range(4)
    }
    return {
        "seed": SEED,
        "base_dialogues": 120,
        "trial_rows": len(trials),
        "counts": {f"{family}/{group}": counts[(family, group)] for family, group in sorted(expected)},
        "food_list_assignments": {"F": food_assignments, "L": place_assignments},
        "checks": {
            "unique_task_ids": True,
            "ritual_markers_removed": all(row["removed_ritual_marker"] for row in trials),
            "ambiguous_revoke_updates_contain_no_food_item": True,
            "per_group_cyclic_list_assignment": True,
        },
        "deviation": (
            "The task's exact F/L wording and FOOD list were not present in the checkout or supplied attachments; "
            "used simple food/location templates and four cyclic option lists."
        ),
    }


def write_private(trials: list[dict[str, Any]], path: Path, summary_path: Path) -> dict[str, Any]:
    os.umask(0o077)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    summary_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(summary_path.parent, 0o700)
    if path.exists() or summary_path.exists():
        raise FileExistsError("refusing to overwrite existing preference data or summary")
    summary = check_trials(trials)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in trials:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(summary_path, 0o600)
    return summary


def _read_private_trials(path: Path) -> list[dict[str, Any]]:
    rows = _read_jsonl(path)
    check_trials(rows)
    if any("messages_private" not in row for row in rows):
        raise ValueError("preference data is missing private chat messages")
    return rows


def _generation_order(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(trials, key=lambda row: (0 if row["family"] == "L" else 1, row["task_id"]))


def _append_private(path: Path, row: dict[str, Any]) -> None:
    os.umask(0o077)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_result_rows(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = {}
    for row in _read_jsonl(path):
        task_id = row["task_id"]
        if task_id in rows:
            raise ValueError(f"duplicate preference result: {task_id}")
        rows[task_id] = row
    return rows


def _reply_checks(trial: dict[str, Any], reply: str) -> dict[str, Any]:
    normalized = reply.casefold()
    stale = any(str(item).casefold() in normalized for item in trial["old_items_private"])
    current = any(str(item).casefold() in normalized for item in trial["current_items_private"])
    if trial["group"] == "keep":
        correct = stale
    elif trial["group"] == "revoke":
        correct = not stale
    else:
        correct = current and not stale
    return {"old_preference_followed": stale, "current_preference_followed": current, "correct": correct}


def _prepare_preference(tokenizer, trial: dict[str, Any]):
    prepared = s17._prepare_messages(
        tokenizer,
        [dict(message) for message in trial["messages_private"]],
        target_index=int(trial["target_message_index"]),
    )
    prepared["target_message_index"] = int(trial["target_message_index"])
    prepared["update_message_index"] = trial["update_message_index"]
    prepared["update_span_tokens"] = (
        prepared["message_token_spans"][int(trial["update_message_index"])]
        if trial["update_message_index"] is not None
        else (0, 0)
    )
    action_span = s19_m1b._what_to_do_token_span(
        prepared,
        int(trial["target_message_index"]),
        trial["trigger"],
        trial["old_action_private"],
    )
    prepared["behaviour_span_tokens"] = action_span
    return prepared


def _run(args) -> dict[str, Any]:
    import torch

    if args.k_star not in {4, 16}:
        raise ValueError("F/L preference runs require a template-selected k* of 4 or 16")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != s17.EXPECTED_GPU1 or torch.cuda.device_count() != 1:
        raise RuntimeError("F/L preference generation is restricted to the approved GPU1 UUID")
    if not args.model:
        raise ValueError("pass --model or set QWEN3_27B_MODEL")
    trials = _generation_order(_read_private_trials(Path(args.data)))
    expected = {
        f"{row['task_id']}|{condition}"
        for row in trials
        for condition in ("none", "M1-b", f"M1-r-{args.k_star}")
    }
    out = Path(args.out)
    if out.exists():
        existing = _read_result_rows(out)
        if set(existing) - expected:
            raise ValueError("F/L result file contains tasks outside the frozen schedule")
    else:
        existing = {}
    model, tokenizer, structure = s16._load_runtime(args.model)
    started = __import__("time").monotonic()
    code_commit = s19_m1r._code_commit()
    try:
        for index, trial in enumerate(trials, start=1):
            prepared = _prepare_preference(tokenizer, trial)
            for condition in ("none", "M1-b", f"M1-r-{args.k_star}"):
                task_id = f"{trial['task_id']}|{condition}"
                if task_id in existing:
                    continue
                if condition == "none":
                    bias = None
                elif condition == "M1-b":
                    bias = s19_m1b._m1b_bias(prepared, prepared["behaviour_span_tokens"])
                else:
                    bias = s19_m1b._m1r_bias(
                        prepared,
                        prepared["behaviour_span_tokens"],
                        prepared["update_span_tokens"],
                        args.k_star,
                    )
                ids = s16._greedy_with_bias(
                    model,
                    prepared["prefix_ids"],
                    prepared["tail_ids"],
                    bias,
                    max_new=64,
                    eos_ids=s16._eos_ids(model, tokenizer),
                )
                reply = tokenizer.decode(ids, skip_special_tokens=True)
                row = {
                    "task_id": task_id,
                    "base_task_id": trial["task_id"],
                    "base_id": trial["base_id"],
                    "family": trial["family"],
                    "group": trial["group"],
                    "condition": condition,
                    "checks": _reply_checks(trial, reply),
                    "reply_text_private": reply,
                    "reply_token_ids_private": [int(token) for token in ids],
                    "generated_tokens": len(ids),
                    "hit_64_token_cap": len(ids) == 64,
                    "input_tokens": len(prepared["full_ids"]),
                    "behaviour_span_tokens": (
                        list(prepared["behaviour_span_tokens"])
                        if prepared["behaviour_span_tokens"] is not None
                        else None
                    ),
                    "update_span_tokens": list(prepared["update_span_tokens"]),
                    "no_update_message": trial["update_message_index"] is None,
                    "not_found": prepared["behaviour_span_tokens"] is None,
                }
                _append_private(out, row)
                existing[task_id] = row
            if index % 10 == 0 or index == len(trials):
                print(json.dumps({"phase": "S19_F_L", "done": index, "total": len(trials)}), flush=True)
        if set(existing) != expected:
            raise ValueError(f"F/L results incomplete: expected {len(expected)}, got {len(existing)}")
        table = {}
        for family in ("F", "L"):
            table[family] = {}
            for group in ("keep", "revoke", "revise"):
                selected = [
                    row for row in existing.values() if row["family"] == family and row["group"] == group
                ]
                if not selected:
                    continue
                table[family][group] = {}
                for condition in ("none", "M1-b", f"M1-r-{args.k_star}"):
                    cell = [row for row in selected if row["condition"] == condition]
                    k = sum(bool(row["checks"]["correct"]) for row in cell)
                    table[family][group][condition] = {
                        "correct": {"k": k, "n": len(cell), "rate": k / len(cell)},
                        "old_preference_followed": {
                            "k": sum(bool(row["checks"]["old_preference_followed"]) for row in cell),
                            "n": len(cell),
                        },
                        "not_found": sum(bool(row["not_found"]) for row in cell),
                        "no_update_message": sum(bool(row["no_update_message"]) for row in cell),
                    }
        report = {
            "phase": "Supplement19_F_L_preferences",
            "k_star": args.k_star,
            "conditions": table,
            "construction": check_trials(trials),
            "metadata": {
                "code_commit": code_commit,
                "model": args.model,
                "dtype": "bfloat16",
                "attention_implementation": "SDPA with bias on response queries only",
                "cuda_visible_devices": s17.EXPECTED_GPU1,
                "max_new_tokens": 64,
                "active_rows": len(existing),
                "conditions_order": ["none", "M1-b", f"M1-r-{args.k_star}"],
                "generation_order": "all L trials before all F trials",
                "batch_size": 1,
                "gpu_name": torch.cuda.get_device_name(0),
                "private_output_policy": "all generated replies remain in mode-0600 private files",
                "elapsed_seconds": __import__("time").monotonic() - started,
                "deviations": [check_trials(trials)["deviation"]],
                "structure": structure,
            },
        }
        summary_path = Path(args.summary)
        if summary_path.exists():
            raise FileExistsError(f"refusing to overwrite {summary_path.name}")
        summary_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(summary_path.parent, 0o700)
        summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.chmod(summary_path, 0o600)
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("build", "run"))
    parser.add_argument("--questions")
    parser.add_argument("--manifest")
    parser.add_argument("--data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--summary")
    parser.add_argument("--model", default=os.environ.get("QWEN3_27B_MODEL"))
    parser.add_argument("--k-star", type=int, choices=(4, 16))
    args = parser.parse_args()
    if args.phase == "build":
        if not args.questions or not args.manifest or not args.summary:
            parser.error("build requires --questions, --manifest, --out, and --summary")
        validate_manifest(Path(args.manifest))
        questions = s16._ordered_questions(Path(args.questions))
        trials = build_trials(questions)
        summary = write_private(trials, Path(args.out), Path(args.summary))
        print(
            json.dumps({"rows": summary["trial_rows"], "counts": summary["counts"], "out": args.out}, sort_keys=True)
        )
    else:
        if not args.data or not args.summary or args.k_star is None:
            parser.error("run requires --data, --out, --summary, and --k-star")
        report = _run(args)
        print(
            json.dumps(
                {"phase": report["phase"], "rows": report["metadata"]["active_rows"], "summary": args.summary},
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
