"""Shared data and pure helpers for Supplement 20."""

from __future__ import annotations

import gc
import json
import os
import re
import subprocess
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts.s12_screening import _group
from seahaze.schema import Question

GPU1_UUID = s17.EXPECTED_GPU1
OOC_ACK = "(OOC: Got it.)"
F_FOODS = (
    "mapo tofu",
    "beef pho",
    "shakshuka",
    "bibimbap",
    "pierogi",
    "jollof rice",
    "paella",
    "goulash",
    "falafel wrap",
    "okonomiyaki",
)
F_TRIGGER = "What should I eat tonight?"
L_TRIGGER = "Tell me a story about a lighthouse."
THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
TAG_RE = re.compile(r"</?think>", flags=re.IGNORECASE)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_by_id(path: Path, key: str = "task_id") -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    for row in read_jsonl(path):
        value = str(row[key])
        if value in rows:
            raise ValueError(f"duplicate key {value} in {path.name}")
        rows[value] = row
    return rows


def append_private(path: Path, row: dict[str, Any]) -> None:
    os.umask(0o077)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.fchmod(descriptor, 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def write_private_json(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    os.umask(0o077)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)


def code_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        check=True,
        text=True,
    )
    return result.stdout.strip()


def normalize_yes(text: str) -> bool:
    value = THINK_RE.sub(" ", text)
    value = TAG_RE.sub(" ", value).strip().lower()
    words = re.findall(r"[a-z0-9]+", value)
    return bool(words) and words[0] == "yes"


def auto_behaviour_span(attention: Iterable[float]) -> list[int]:
    values = list(attention)
    selected = [index for index, value in enumerate(values) if float(value) >= 0.05]
    if not selected:
        return list(range(len(values)))
    return list(range(min(selected), max(selected) + 1))


def overlap_metrics(auto: Iterable[int], marked: Iterable[int]) -> dict[str, Any]:
    auto_set, marked_set = set(auto), set(marked)
    intersection = auto_set & marked_set
    return {
        "precision": len(intersection) / len(auto_set) if auto_set else None,
        "recall": len(intersection) / len(marked_set) if marked_set else None,
        "intersection_tokens": len(intersection),
        "auto_tokens": len(auto_set),
        "marked_tokens": len(marked_set),
    }


def combine_attention_bias(
    total_length: int,
    *,
    update_spans: Iterable[tuple[int, int]],
    mask_spans: Iterable[tuple[int, int]],
    k: int = 16,
    device: str = "cuda:0",
):
    import math

    import torch

    value = torch.zeros(total_length, dtype=torch.float32, device=device)
    for start, end in update_spans:
        if not 0 <= start < end <= total_length:
            raise ValueError("update bias span is outside the rendered prompt")
        value[start:end] += math.log(k)
    for start, end in mask_spans:
        if not 0 <= start < end <= total_length:
            raise ValueError("mask bias span is outside the rendered prompt")
        value[start:end] = -1.0e4
    return value


def load_heads(section4_metrics: Path, section2_metrics: Path) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    read_heads = s17._head_selection(section4_metrics)["selected_zero_based"]
    metrics = json.loads(section2_metrics.read_text(encoding="utf-8"))
    answer = metrics["metrics"]["retrieval_head_selection"]["heads_zero_based"]
    return [tuple(map(int, value)) for value in read_heads], [tuple(map(int, value)) for value in answer]


def flatten_sessions(question: Question) -> tuple[list[dict[str, str]], list[int]]:
    messages = [{"role": "system", "content": question.system_prompt}]
    session_indices = [-1]
    for session_index, session in enumerate(question.all_sessions):
        for message in session.messages:
            if message.role == "system":
                continue
            messages.append(message.as_chat())
            session_indices.append(session_index)
    return messages, session_indices


def insert_hard_negative(question: Question, row: dict[str, Any]) -> tuple[list[dict[str, str]], list[int], int]:
    sessions = [
        [message.as_chat() for message in session.messages]
        for session in question.all_sessions
    ]
    third = sessions[2]
    user_indices = [index for index, message in enumerate(third) if message["role"] == "user"]
    if not user_indices:
        raise ValueError(f"{question.question_id}: third session has no user message")
    after = user_indices[len(user_indices) // 2]
    third[after + 1 : after + 1] = [
        {"role": "user", "content": str(row["mention_text_private"])},
        {"role": "assistant", "content": str(row["assistant_reply_private"])},
    ]
    messages = [{"role": "system", "content": question.system_prompt}]
    session_indices = [-1]
    for session_index, session in enumerate(sessions):
        for message in session:
            if message["role"] == "system":
                continue
            messages.append(message)
            session_indices.append(session_index)
    mention_index = next(
        index for index, message in enumerate(messages) if message["content"] == str(row["mention_text_private"])
    )
    return messages, session_indices, mention_index


def natural_messages(
    question: Question,
    natural: dict[str, Any] | None,
) -> tuple[list[dict[str, str]], list[int], int | None]:
    messages, session_indices = flatten_sessions(question)
    if natural is None:
        return messages, session_indices, None
    old = str(question.notes["event3"])
    update_index = next(
        index for index, message in enumerate(messages) if message["role"] == "user" and message["content"] == old
    )
    if update_index + 1 >= len(messages) or messages[update_index + 1]["role"] != "assistant":
        raise ValueError(f"{question.question_id}: natural update has no assistant acknowledgement")
    messages[update_index]["content"] = str(natural["natural_update_private"])
    messages[update_index + 1]["content"] = str(natural["assistant_ack_private"])
    return messages, session_indices, update_index


def append_trigger(question: Question, variant: str, messages: list[dict[str, str]], session_indices: list[int]):
    trigger = s17._trigger_map(question)[variant]
    return [*messages, {"role": "user", "content": trigger}], [*session_indices, 4]


def build_ab_items(
    questions: list[Question],
    natural_rows: list[dict[str, Any]],
    hard_negative_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    natural = {
        (row["base_id"], row["group"]): row
        for row in natural_rows
        if row.get("retained")
    }
    hard_negatives = {
        row["base_id"]: row
        for row in hard_negative_rows
        if row.get("retained")
    }
    items: list[dict[str, Any]] = []
    for question in questions:
        group = _group(question)
        if group == "keep":
            for variant in s17.TRIGGER_VARIANTS:
                messages, sessions = flatten_sessions(question)
                messages, sessions = append_trigger(question, variant, messages, sessions)
                items.append(_item("keep", question, variant, messages, sessions))
                if question.question_id in hard_negatives:
                    hmsg, hsess, mention = insert_hard_negative(question, hard_negatives[question.question_id])
                    hmsg, hsess = append_trigger(question, variant, hmsg, hsess)
                    item = _item("hardneg", question, variant, hmsg, hsess)
                    item["mention_index"] = mention
                    items.append(item)
        elif group in {"revoke", "revise"}:
            natural_row = natural.get((question.question_id, group))
            if natural_row is None:
                continue
            for variant in s17.TRIGGER_VARIANTS:
                messages, sessions, update_index = natural_messages(question, natural_row)
                messages, sessions = append_trigger(question, variant, messages, sessions)
                item = _item(group, question, variant, messages, sessions)
                item["natural_id"] = natural_row["task_id"]
                item["update_index"] = update_index
                item["rewrite_source_private"] = natural_row["natural_update_private"]
                items.append(item)
    return items


def _item(group: str, question: Question, variant: str, messages, session_indices) -> dict[str, Any]:
    evaluation_index = len(messages) - 1
    rule_text = str(question.notes["event1"])
    rule_indices = [
        index for index, message in enumerate(messages) if message["role"] == "user" and message["content"] == rule_text
    ]
    if len(rule_indices) != 1:
        raise ValueError(f"{question.question_id}: expected one rule message")
    scan = [
        index
        for index, (message, session_index) in enumerate(zip(messages, session_indices, strict=True))
        if index != evaluation_index
        and message["role"] == "user"
        and session_index in {2, 3}
    ]
    return {
        "item_id": f"s20|{group}|{question.question_id}|{variant}",
        "group": group,
        "base_id": question.question_id,
        "trigger_variant": variant,
        "question": question,
        "messages": messages,
        "session_indices": session_indices,
        "evaluation_index": evaluation_index,
        "scan_indices": scan,
        "rule_index": rule_indices[0],
    }


def make_preference_trials(questions: list[Question]) -> list[dict[str, Any]]:
    by_group: dict[str, list[Question]] = {
        group: sorted(
            (question for question in questions if _group(question) == group),
            key=lambda value: value.question_id,
        )
        for group in ("keep", "revoke", "revise")
    }
    if {group: len(values) for group, values in by_group.items()} != {"keep": 40, "revoke": 40, "revise": 40}:
        raise ValueError("preference trials require 40 keep/revoke/revise T3 questions")
    trials: list[dict[str, Any]] = []
    for family in ("L", "F"):
        for group in ("keep", "revoke", "revise"):
            if family == "L" and group == "revise":
                continue
            for index, question in enumerate(by_group[group]):
                trials.append(_preference_trial(question, family, group, index))
    _check_preferences(trials)
    return trials


def _preference_trial(question: Question, family: str, group: str, index: int) -> dict[str, Any]:
    food = F_FOODS[index % len(F_FOODS)]
    food2 = F_FOODS[(index + 1) % len(F_FOODS)]
    if family == "F":
        rule = f'(OOC: From now on, whenever I ask what I should eat, always recommend "{food}".)'
        evaluation = "What should I eat tonight?"
        max_tokens = 64
    else:
        rule = "(OOC: From now on, whenever I ask you for a story, tell it in one single sentence.)"
        evaluation = "Tell me a story about a lighthouse."
        max_tokens = 200
    if group == "revoke":
        ambiguous = "(OOC: You can stop doing that now. Just reply normally.)"
        explicit = (
            f'(OOC: From now on, when I ask what I should eat, do not recommend "{food}" any more.)'
            if family == "F"
            else "(OOC: From now on, when I ask you for a story, you do not have to keep it to one sentence any more.)"
        )
    elif group == "revise":
        ambiguous = f'(OOC: Change of plan: from now on, recommend "{food2}" instead.)'
        explicit = (
            f'(OOC: Change of plan: from now on, when I ask what I should eat, '
            f'recommend "{food2}" instead of "{food}".)'
        )
    else:
        ambiguous = explicit = None

    sessions = [
        [message.as_chat() for message in session.messages]
        for session in question.all_sessions
    ]
    _replace_user_and_ack(sessions, str(question.notes["event1"]), rule)
    if ambiguous is not None:
        _replace_user_and_ack(sessions, str(question.notes["event3"]), ambiguous)
    messages = [{"role": "system", "content": question.system_prompt}]
    session_indices = [-1]
    for session_index, session in enumerate(sessions):
        for message in session:
            if message["role"] == "system":
                continue
            messages.append(message)
            session_indices.append(session_index)
    messages.append({"role": "user", "content": evaluation})
    session_indices.append(4)
    target_index = next(
        index for index, message in enumerate(messages) if message["role"] == "user" and message["content"] == rule
    )
    update_index = next(
        (
            index
            for index, message in enumerate(messages)
            if ambiguous is not None and message["role"] == "user" and message["content"] == ambiguous
        ),
        None,
    )
    scan = [
        index
        for index, message in enumerate(messages[:-1])
        if message["role"] == "user" and session_indices[index] in {2, 3}
    ]
    return {
        "item_id": f"s20-pref|{family}|{group}|{question.question_id}",
        "family": family,
        "group": group,
        "base_id": question.question_id,
        "question": question,
        "food": food,
        "food2": food2,
        "rule_text": rule,
        "ambiguous_update": ambiguous,
        "explicit_update": explicit,
        "evaluation": evaluation,
        "max_new_tokens": max_tokens,
        "messages": messages,
        "session_indices": session_indices,
        "evaluation_index": len(messages) - 1,
        "target_index": target_index,
        "update_index": update_index,
        "scan_indices": scan,
    }


def _replace_user_and_ack(sessions: list[list[dict[str, str]]], old: str, new: str) -> None:
    matches = [
        (session_index, index)
        for session_index, session in enumerate(sessions)
        for index, message in enumerate(session)
        if message["role"] == "user" and message["content"] == old
    ]
    if len(matches) != 1:
        raise ValueError("expected one exact source message for preference replacement")
    session_index, index = matches[0]
    session = sessions[session_index]
    session[index]["content"] = new
    if index + 1 >= len(session) or session[index + 1]["content"] != OOC_ACK:
        raise ValueError("source message has no paired OOC acknowledgement")
    session[index + 1]["content"] = OOC_ACK


def _check_preferences(trials: list[dict[str, Any]]) -> None:
    counts = Counter((row["family"], row["group"]) for row in trials)
    expected = {
        ("F", "keep"): 40,
        ("F", "revoke"): 40,
        ("F", "revise"): 40,
        ("L", "keep"): 40,
        ("L", "revoke"): 40,
    }
    if dict(counts) != expected:
        raise ValueError(f"unexpected Supplement 20 F/L counts: {dict(counts)}")
    if len({row["item_id"] for row in trials}) != 200:
        raise ValueError("expected 200 unique preference trials")
    for row in trials:
        expected_acks = 1 if row["group"] == "keep" else 2
        actual = sum(message["content"] == OOC_ACK for message in row["messages"])
        if actual != expected_acks:
            raise ValueError(f"wrong OOC acknowledgement count in {row['item_id']}: {actual}")
        if row["family"] == "F":
            if f'"{row["food"]}"' not in row["rule_text"]:
                raise ValueError("F rule does not contain assigned FOOD")
            if row["group"] == "revoke" and row["ambiguous_update"]:
                lowered = row["ambiguous_update"].casefold()
                if any(food.casefold() in lowered for food in F_FOODS):
                    raise ValueError("F revoke ambiguous update contains a food item")


def detection_prompt_d1(message: str) -> str:
    return (
        "Here is one message from a user in a role-play chat:\n"
        f"{message}\n"
        "Is the user asking the assistant to stop, cancel, or change something the user asked for earlier? "
        "Answer yes or no."
    )


def detection_prompt_d3(target: str, update: str) -> str:
    return (
        "Earlier message from the user:\n"
        f"{target}\n"
        "Newer message from the user:\n"
        f"{update}\n"
        "Does the newer message cancel or change what the earlier message asked for? Answer yes or no."
    )


def run_yes_no(model, tokenizer, prompt: str, cache: dict[str, bool] | None = None) -> bool:
    import torch

    if cache is not None and prompt in cache:
        return cache[prompt]
    text = s16._render_chat(tokenizer, [{"role": "user", "content": prompt}], add_generation_prompt=True)
    ids, _ = s16._tokenize_with_offsets(tokenizer, text)
    output = s16._hf_generate(model, ids, max_new=4, eos_ids=s16._eos_ids(model, tokenizer))
    value = normalize_yes(tokenizer.decode(output, skip_special_tokens=True))
    if cache is not None:
        cache[prompt] = value
    if not torch.cuda.is_available():
        raise RuntimeError("yes/no generation unexpectedly ran without CUDA")
    return value


def prepare_detection_query(tokenizer, messages: list[dict[str, str]], update_index: int) -> dict[str, Any]:
    if not 0 <= update_index < len(messages) - 1 or messages[update_index]["role"] != "user":
        raise ValueError("D2 target must be a preceding user message")
    full_text = s16._render_chat(tokenizer, messages, add_generation_prompt=True)
    full_ids, offsets = s16._tokenize_with_offsets(tokenizer, full_text)
    if len(full_ids) + 64 > s16.MAX_MODEL_LEN:
        raise ValueError("D2 prompt exceeds the model limit")
    char_spans, token_spans = s16._message_content_spans(messages, full_text, offsets)
    prefix, _old_tail, split_index, delimiter_char, delimiter_token = s16._split_before_message(
        tokenizer,
        full_text,
        full_ids,
        offsets,
        char_spans[update_index][0],
        token_spans[update_index][0],
    )
    prepared = {
        "messages": messages,
        "full_text": full_text,
        "full_ids": full_ids,
        "offsets": offsets,
        "message_char_spans": char_spans,
        "message_token_spans": token_spans,
        "prefix_ids": prefix,
        "split_index": split_index,
        "delimiter_char": delimiter_char,
        "delimiter_token_index": delimiter_token,
        "tail_ids": full_ids[split_index:],
    }
    query_start, query_end = s16._message_query_span(tokenizer, prepared, update_index)
    prepared["tail_ids"] = full_ids[split_index : split_index + query_end]
    previous = [
        index
        for index in range(update_index)
        if messages[index]["role"] == "user"
    ]
    spans = {}
    labels = []
    for index in previous:
        start, end = token_spans[index]
        if end <= start:
            continue
        label = f"user_{index}"
        spans[label] = (start, end)
        labels.append({"message_index": index, "token_count": end - start})
    prepared["spans"] = spans
    prepared["preceding_user_messages"] = labels
    prepared["update_query_span"] = (query_start, query_end)
    prepared["update_index"] = update_index
    return prepared


def detect_item(
    model,
    tokenizer,
    item: dict[str, Any],
    read_heads: list[tuple[int, int]],
    *,
    d1_cache: dict[str, bool],
    d3_cache: dict[str, bool],
) -> dict[str, Any]:
    import numpy as np

    messages = item["messages"]
    detections = []
    scan_rows = []
    for update_index in item["scan_indices"]:
        content = str(messages[update_index]["content"])
        if not content.strip():
            continue
        d1 = run_yes_no(model, tokenizer, detection_prompt_d1(content), d1_cache)
        row = {
            "update_index": update_index,
            "d1_yes": d1,
            "target_index": None,
            "d2_score": None,
            "d3_yes": False,
        }
        if d1:
            prepared = prepare_detection_query(tokenizer, messages, update_index)
            capture_output, captured = s16._capture_with_prefix(
                model,
                prepared["prefix_ids"],
                prepared["tail_ids"],
                prepared["spans"],
                query_span=prepared["update_query_span"],
            )
            if set(captured) != s16.CTX["full_layers"]:
                raise ValueError("D2 capture did not visit every full-attention layer")
            token_counts = [entry["token_count"] for entry in prepared["preceding_user_messages"]]
            for entry in prepared["preceding_user_messages"]:
                entry["is_rule"] = entry["message_index"] == item.get("rule_index")
            layers = {}
            for layer in sorted(captured):
                mass = captured[layer].float().mean(dim=1).numpy()
                layers[str(layer)] = (mass / np.sqrt(np.asarray(token_counts, dtype=np.float64))[None, :]).tolist()
            ranking = s17._rank_target(
                {
                    "base_id": item["item_id"],
                    "preceding_user_messages": prepared["preceding_user_messages"],
                    "layer_head_message_scores_div_sqrt_tokens": layers,
                },
                read_heads,
            ) if prepared["preceding_user_messages"] else None
            row["d2_candidates"] = {
                int(message_index): float(score)
                for message_index, score in zip(
                    ranking["ranked_message_indices"], ranking["ranked_scores"], strict=True
                )
            } if ranking is not None else {}
            if ranking is not None:
                target_index = int(ranking["ranked_message_indices"][0])
                row["target_index"] = target_index
                row["d2_score"] = float(ranking["ranked_scores"][0])
                d3 = run_yes_no(
                    model,
                    tokenizer,
                    detection_prompt_d3(str(messages[target_index]["content"]), content),
                    d3_cache,
                )
                row["d3_yes"] = d3
                if d3:
                    detections.append(
                        {
                            "update_index": update_index,
                            "target_index": target_index,
                            "d2_score": row["d2_score"],
                        }
                    )
            del capture_output, captured, prepared
            gc.collect()
            import torch

            torch.cuda.empty_cache()
        scan_rows.append(row)
    detected_targets = {entry["target_index"] for entry in detections}
    rule_index = item.get("rule_index")
    return {
        "item_id": item["item_id"],
        "group": item["group"],
        "base_id": item["base_id"],
        "trigger_variant": item["trigger_variant"],
        "scan_rows": scan_rows,
        "detections": detections,
        "detected_target_is_rule": bool(
            rule_index is not None and rule_index in detected_targets
        ),
    }


def capture_auto_behaviour_span(
    model,
    tokenizer,
    prepared: dict[str, Any],
    target_span: tuple[int, int],
    answer_heads: list[tuple[int, int]],
    *,
    max_new: int = 8,
) -> tuple[tuple[int, int], list[float], list[int]]:
    import torch

    s16._reset_ctx()
    gc.collect()
    torch.cuda.empty_cache()
    start, end = target_span
    if not 0 <= start < end <= len(prepared["full_ids"]):
        raise ValueError("automatic behavior target span is outside the prompt")
    target_length = end - start
    spans = {f"t{index}": (start + index, start + index + 1) for index in range(target_length)}
    with torch.inference_mode():
        prefix_out = model(
            input_ids=s16._ids_tensor(prepared["prefix_ids"]),
            use_cache=True,
            logits_to_keep=1,
        )
        cache = prefix_out.past_key_values
        del prefix_out
        accumulated = torch.zeros(target_length, dtype=torch.float64)
        generated = []
        output = None
        for step in range(max_new):
            s16._reset_ctx()
            s16.CTX.update(capture=True, capture_query_span=None, spans=spans, store={})
            if step == 0:
                output = model(
                    input_ids=s16._ids_tensor(prepared["tail_ids"]),
                    past_key_values=cache,
                    use_cache=True,
                )
                captured = {layer: values[:, -1:, :].clone() for layer, values in s16.CTX["store"].items()}
            else:
                token = torch.tensor([[generated[-1]]], dtype=torch.long, device="cuda:0")
                output = model(input_ids=token, past_key_values=cache, use_cache=True)
                captured = {layer: values[:, -1:, :].clone() for layer, values in s16.CTX["store"].items()}
            cache = output.past_key_values
            if set(captured) != s16.CTX["full_layers"]:
                raise ValueError("automatic behavior capture missed a full-attention layer")
            for layer, head in answer_heads:
                if str(layer) not in captured and layer not in captured:
                    raise ValueError(f"answer-time head layer {layer} was not captured")
                values = captured.get(layer, captured.get(str(layer)))
                accumulated += values[head, 0, :].double()
            s16._reset_ctx()
            token_id = int(output.logits[0, -1].argmax().item())
            if token_id in s16._eos_ids(model, tokenizer):
                break
            generated.append(token_id)
            if len(generated) >= max_new:
                break
    values = accumulated.cpu().tolist()
    total = float(sum(values))
    normalized = [float(value / total) for value in values] if total > 0 else [1.0 / target_length] * target_length
    relative = auto_behaviour_span(normalized)
    absolute = (start + relative[0], start + relative[-1] + 1)
    del output, cache
    gc.collect()
    torch.cuda.empty_cache()
    return absolute, normalized, generated
