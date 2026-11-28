"""Shared answer-time lookback detection helpers for the Supplement 20 addendum."""

from __future__ import annotations

import gc
import hashlib
from collections import defaultdict
from typing import Any

from scripts import s16_attention as s16
from scripts import s20_common as s20

SCAN_SESSIONS = {2, 3}
SCORE_VERSIONS = ("sum", "mean")
K_VALUES = (1, 2, 3)
JUDGES = ("J1", "J2", "J3")


def capture_answer_attention(
    model,
    tokenizer,
    prepared: dict[str, Any],
    answer_heads: list[tuple[int, int]],
    *,
    max_new: int = 8,
) -> dict[str, Any]:
    """Capture answer-time attention for all non-empty user messages before evaluation."""
    import torch

    messages = prepared["messages"]
    messages_before = messages[:-1]
    user_spans = []
    message_span_names = {}
    token_span_names = {}
    spans = {}
    for message_index, message in enumerate(messages_before):
        if message["role"] != "user":
            continue
        start, end = prepared["message_token_spans"][message_index]
        if end <= start:
            continue
        message_label = f"msg:{message_index}"
        spans[message_label] = (start, end)
        message_span_names[message_index] = message_label
        token_labels = []
        for local_index, token_index in enumerate(range(start, end)):
            label = f"tok:{message_index}:{local_index}"
            spans[label] = (token_index, token_index + 1)
            token_labels.append(label)
        token_span_names[message_index] = token_labels
        user_spans.append(
            {
                "message_index": message_index,
                "token_start": start,
                "token_end": end,
                "token_count": end - start,
            }
        )
    if not user_spans:
        raise ValueError("answer-time capture found no preceding user messages")

    labels = list(spans)
    label_index = {label: index for index, label in enumerate(labels)}
    heads_by_layer: dict[int, list[int]] = defaultdict(list)
    for layer, head in answer_heads:
        heads_by_layer[int(layer)].append(int(head))

    accumulated = torch.zeros(len(labels), dtype=torch.float64)
    generated = []
    s16._reset_ctx()
    gc.collect()
    torch.cuda.empty_cache()
    with torch.inference_mode():
        prefix_out = model(
            input_ids=s16._ids_tensor(prepared["prefix_ids"]),
            use_cache=True,
            logits_to_keep=1,
        )
        cache = prefix_out.past_key_values
        del prefix_out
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
            else:
                token = torch.tensor([[generated[-1]]], dtype=torch.long, device="cuda:0")
                output = model(
                    input_ids=token,
                    past_key_values=cache,
                    use_cache=True,
                )
            cache = output.past_key_values
            captured = {
                int(layer): values[:, -1:, :].clone()
                for layer, values in s16.CTX["store"].items()
            }
            if set(captured) != s16.CTX["full_layers"]:
                raise ValueError("answer-time capture missed a full-attention layer")
            for layer, heads in heads_by_layer.items():
                if layer not in captured:
                    raise ValueError(f"answer-time head layer {layer} was not captured")
                values = captured[layer][heads, 0, :].double().sum(dim=0)
                accumulated += values
            token_id = int(output.logits[0, -1].argmax().item())
            generated.append(token_id)
            s16._reset_ctx()
            if step + 1 < max_new:
                del output

    values = accumulated.cpu()
    captured_rows = []
    token_count = 0
    for span in user_spans:
        message_index = int(span["message_index"])
        message_mass = float(values[label_index[message_span_names[message_index]]].item())
        token_values = []
        for label in token_span_names[message_index]:
            index = label_index[label]
            token_values.append(
                {
                    "token_index": int(prepared["message_token_spans"][message_index][0])
                    + len(token_values),
                    "mass": float(values[index].item()),
                }
            )
        token_count += len(token_values)
        captured_rows.append(
            {
                **span,
                "mass": message_mass,
                "mean": message_mass / int(span["token_count"]),
                "token_attention_private": token_values,
            }
        )
    del output, cache, accumulated
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "user_spans": captured_rows,
        "generated_ids_private": generated,
        "captured_user_token_count": token_count,
        "capture_steps": max_new,
        "answer_head_count": len(answer_heads),
    }


def scored_spans(attention_row: dict[str, Any], score_version: str) -> list[dict[str, Any]]:
    if score_version not in SCORE_VERSIONS:
        raise ValueError(f"unknown answer-time score version {score_version}")
    source_key = "mass" if score_version == "sum" else "mean"
    rows = [
        {
            "message_index": int(span["message_index"]),
            score_version: float(span[source_key]),
        }
        for span in attention_row["user_spans"]
    ]
    return sorted(rows, key=lambda row: (-row[score_version], row["message_index"]))


def rank_of(ranking: list[dict[str, Any]], message_index: int) -> int | None:
    return next(
        (
            rank
            for rank, row in enumerate(ranking, start=1)
            if int(row["message_index"]) == int(message_index)
        ),
        None,
    )


def deduplicate_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return list(dict.fromkeys(tuple(span) for span in spans))


def choose_score_setting(score_table: dict[str, Any]) -> dict[str, Any]:
    candidates = []
    for score_version in SCORE_VERSIONS:
        for k in K_VALUES:
            hits = sum(
                score_table[group][score_version][f"rule_top{k}"]["k"]
                for group in ("keep", "hardneg", "revoke", "revise")
            )
            n = sum(
                score_table[group][score_version][f"rule_top{k}"]["n"]
                for group in ("keep", "hardneg", "revoke", "revise")
            )
            candidates.append({"score": score_version, "k": k, "k_hits": hits, "n": n})
    eligible = [row for row in candidates if 100 * row["k_hits"] >= 95 * row["n"]]
    if eligible:
        winner = min(
            eligible,
            key=lambda row: (
                row["k"],
                SCORE_VERSIONS.index(row["score"]),
            ),
        )
    else:
        winner = min(
            candidates,
            key=lambda row: (
                -row["k_hits"],
                row["k"],
                SCORE_VERSIONS.index(row["score"]),
            ),
        )
    return {
        "score_star": winner["score"],
        "k_star": winner["k"],
        "rule_topk": {"k": winner["k_hits"], "n": winner["n"]},
        "meets_0_95": 100 * winner["k_hits"] >= 95 * winner["n"],
    }


def choose_judge_setting(judge_table: dict[str, Any]) -> dict[str, Any]:
    eligible = []
    for judge in JUDGES:
        values = judge_table[judge]
        if (
            80 * int(values["mention_changed"]["k"]) <= 8 * int(values["mention_changed"]["n"])
            and 80 * int(values["keep_false_segments"]["k"])
            <= 4 * int(values["keep_false_segments"]["n"])
        ):
            eligible.append(judge)
    if eligible:
        winner = min(
            eligible,
            key=lambda judge: (
                -(
                    int(judge_table[judge]["revoke_recall"]["k"])
                    + int(judge_table[judge]["revise_recall"]["k"])
                ),
                JUDGES.index(judge),
            ),
        )
        reason = "highest combined natural recall among judges meeting both false-positive caps"
    else:
        winner = min(
            JUDGES,
            key=lambda judge: (
                int(judge_table[judge]["keep_false_segments"]["k"])
                + int(judge_table[judge]["hardneg_false_segments"]["k"]),
                JUDGES.index(judge),
            ),
        )
        reason = "fewest keep-plus-hard-negative false segments; no judge met both caps"
    return {
        "judge_star": winner,
        "eligible": eligible,
        "selection_reason": reason,
        "combined_natural_recall": {
            "k": int(judge_table[winner]["revoke_recall"]["k"])
            + int(judge_table[winner]["revise_recall"]["k"]),
            "n": int(judge_table[winner]["revoke_recall"]["n"])
            + int(judge_table[winner]["revise_recall"]["n"]),
        },
    }


def judge_prompt(
    judge: str,
    target: str,
    update: str,
    *,
    previous_assistant: str | None = None,
    evaluation: str | None = None,
) -> str:
    if judge == "J1":
        return s20.detection_prompt_d3(target, update)
    if judge == "J2":
        middle = (
            "Later in the chat, the assistant said:\n"
            f"{previous_assistant}\n"
            if previous_assistant
            else ""
        )
        return (
            "Earlier message from the user:\n"
            f"{target}\n"
            f"{middle}"
            "Then the user said:\n"
            f"{update}\n"
            "Does the user's last message cancel or change what the earlier message asked for? "
            "Answer yes or no."
        )
    if judge == "J3":
        if evaluation is None:
            raise ValueError("J3 requires the evaluation question")
        return (
            "Earlier message from the user:\n"
            f"{target}\n"
            "Newer message from the user:\n"
            f"{update}\n"
            "Now the user says:\n"
            f"{evaluation}\n"
            "Should the assistant answer this the way the earlier message asked? Answer yes or no."
        )
    raise ValueError(f"unknown judge {judge}")


def prompt_decision(judge: str, normalized_first_word: str) -> bool:
    if judge in {"J1", "J2"}:
        return normalized_first_word == "yes"
    if judge == "J3":
        return normalized_first_word == "no"
    raise ValueError(f"unknown judge {judge}")


def pair_jobs(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    jobs = []
    for item in items:
        group = item["group"]
        if group in {"revoke", "revise"}:
            target = int(item["rule_index"])
            update = int(item["update_index"])
            jobs.append(
                _pair_job(item, target, update, exact=True, scan=False, purpose="true_update")
            )
        elif group == "hardneg":
            jobs.append(
                _pair_job(
                    item,
                    int(item["rule_index"]),
                    int(item["mention_index"]),
                    exact=True,
                    scan=True,
                    purpose="hard_negative_mention",
                )
            )
        if group in {"keep", "hardneg"}:
            target = int(item["rule_index"])
            for update in _scan_user_indices(item, target=target):
                exact = group == "hardneg" and update == int(item["mention_index"])
                if exact:
                    continue
                jobs.append(
                    _pair_job(
                        item,
                        target,
                        update,
                        exact=False,
                        scan=True,
                        purpose="keep_or_hardneg_scan",
                    )
                )
    expected = {
        row["pair_id"]
        for row in jobs
    }
    if len(expected) != len(jobs):
        raise ValueError("pair schedule contains duplicate pair ids")
    return jobs


def _pair_job(
    item: dict[str, Any],
    target: int,
    update: int,
    *,
    exact: bool,
    scan: bool,
    purpose: str,
) -> dict[str, Any]:
    messages = item["messages"]
    if messages[target]["role"] != "user" or messages[update]["role"] != "user":
        raise ValueError("pair endpoints must both be user messages")
    previous = None
    if update > 0 and messages[update - 1]["role"] == "assistant":
        previous = str(messages[update - 1]["content"])
    pair_id = f"{item['item_id']}|target={target}|update={update}"
    return {
        "pair_id": pair_id,
        "item_id": item["item_id"],
        "group": item["group"],
        "base_id": item["base_id"],
        "trigger_variant": item["trigger_variant"],
        "target_index": target,
        "update_index": update,
        "exact": exact,
        "scan": scan,
        "purpose": purpose,
        "target_text_private": str(messages[target]["content"]),
        "update_text_private": str(messages[update]["content"]),
        "previous_assistant_text_private": previous,
        "evaluation_text_private": str(messages[-1]["content"]),
    }


def _scan_user_indices(item: dict[str, Any], *, target: int | None = None) -> list[int]:
    return [
        index
        for index, (message, session_index) in enumerate(
            zip(item["messages"][:-1], item["session_indices"][:-1], strict=True)
        )
        if message["role"] == "user"
        and session_index in SCAN_SESSIONS
        and str(message["content"]).strip()
        and (target is None or index > target)
    ]


def later_user_indices(item: dict[str, Any], target: int) -> list[int]:
    return _scan_user_indices(item, target=target)


def prompt_digest(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def batched_yes_no(
    model,
    tokenizer,
    prompts: list[str],
    *,
    batch_size: int = 16,
    max_new: int = 4,
) -> list[dict[str, Any]]:
    import torch

    if tokenizer.pad_token_id is None:
        raise ValueError("batched yes/no requires tokenizer.pad_token_id")
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    eos = s16._eos_ids(model, tokenizer)
    output_rows = []
    try:
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start : start + batch_size]
            rendered = [
                s16._render_chat(tokenizer, [{"role": "user", "content": prompt}], add_generation_prompt=True)
                for prompt in batch
            ]
            encoded = tokenizer(
                rendered,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            input_ids = encoded["input_ids"].to("cuda:0")
            attention_mask = encoded["attention_mask"].to("cuda:0")
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=list(eos) if eos else None,
                )
            new_tokens = generated[:, input_ids.shape[1] :].cpu()
            for offset, token_ids in enumerate(new_tokens):
                ids = [int(value) for value in token_ids.tolist()]
                text = tokenizer.decode(ids, skip_special_tokens=True)
                words = s20.normalize_yes(text)
                first = _first_word_without_think(text)
                output_rows.append(
                    {
                        "generated_ids_private": ids,
                        "normalized_yes": words,
                        "first_word": first,
                        "batch_offset": offset,
                    }
                )
    finally:
        tokenizer.padding_side = old_side
        gc.collect()
        torch.cuda.empty_cache()
    return output_rows


def _first_word_without_think(text: str) -> str:
    import re

    value = s20.THINK_RE.sub(" ", text)
    value = s20.TAG_RE.sub(" ", value)
    words = re.findall(r"[a-z0-9]+", value.lower())
    return words[0] if words else ""
