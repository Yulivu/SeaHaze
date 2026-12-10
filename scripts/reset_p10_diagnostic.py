#!/usr/bin/env python3
"""Capture P10 message-to-message attention and lambda scores on ReSet-dev v2."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import torch

from scripts import s16_attention as s16
from scripts import s27_recheck
from seahaze.reset.p9_data import build_history_records, read_jsonl


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("a", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _history_message_starts(
    tokenizer,
    full_text: str,
    full_ids: list[int],
    offsets: list[tuple[int, int]],
    message_char_spans: list[tuple[int, int]],
) -> list[int]:
    starts = []
    marker_length = len(s16._as_ids(tokenizer(s16.IM_START, add_special_tokens=False)))
    for char_start, _char_end in message_char_spans:
        delimiter_char = full_text.rfind(s16.IM_START, 0, char_start)
        if delimiter_char < 0:
            raise ValueError("message start marker was not found")
        starts.append(
            s16._marker_token_start(
                tokenizer,
                full_text,
                full_ids,
                offsets,
                s16.IM_START,
                delimiter_char,
                end=len(full_ids),
            )
        )
    if marker_length <= 0 or any(start >= len(full_ids) for start in starts):
        raise ValueError("invalid rendered message start tokens")
    return starts


def _choice_scores(logits: torch.Tensor, positive_ids: set[int], negative_ids: set[int]) -> float:
    last = logits[0, -1].float()
    positive = torch.logsumexp(last[list(sorted(positive_ids))], dim=0)
    negative = torch.logsumexp(last[list(sorted(negative_ids))], dim=0)
    return float((positive - negative).item())


def _snapshot_linear_cache(cache) -> dict[int, dict[str, object]]:
    snapshot = {}
    for index, layer in enumerate(cache.layers):
        if hasattr(layer, "keys") and hasattr(layer, "values"):
            continue
        state = {}
        for name in (
            "conv_states",
            "recurrent_states",
            "has_previous_state",
            "is_conv_states_initialized",
            "is_recurrent_states_initialized",
            "number_of_states",
        ):
            if not hasattr(layer, name):
                continue
            value = getattr(layer, name)
            state[name] = value.clone() if torch.is_tensor(value) else value
        snapshot[index] = state
    return snapshot


def _restore_cache_after_suffix(
    cache,
    snapshot: dict[int, dict[str, object]],
    suffix_length: int,
) -> None:
    for index, layer in enumerate(cache.layers):
        if hasattr(layer, "keys") and hasattr(layer, "values"):
            layer.crop(-suffix_length)
            continue
        if index not in snapshot:
            raise ValueError(f"linear cache layer {index} has no rollback snapshot")
        for name, value in snapshot[index].items():
            setattr(layer, name, value)


@torch.inference_mode()
def _capture_history(model, tokenizer, history, *, yes_ids, no_ids, suffix_ids):
    messages = [dict(message) for message in history.messages]
    full_text = s16._render_chat(
        tokenizer,
        messages,
        add_generation_prompt=False,
        preserve_thinking=False,
    )
    full_ids, offsets = s16._tokenize_with_offsets(tokenizer, full_text)
    char_spans, token_spans = s16._message_content_spans(
        messages,
        full_text,
        offsets,
        tokenizer=tokenizer,
    )
    message_starts = _history_message_starts(
        tokenizer,
        full_text,
        full_ids,
        offsets,
        char_spans,
    )
    chunks = []
    if message_starts[0] > 0:
        chunks.append((0, message_starts[0], None))
    for index, start in enumerate(message_starts):
        end = message_starts[index + 1] if index + 1 < len(message_starts) else len(full_ids)
        chunks.append((start, end, index))

    user_indices = [index for index, message in enumerate(messages) if message.get("role") == "user"]
    user_position = {index: position for position, index in enumerate(user_indices)}
    spans = {
        f"u{index}": token_spans[index]
        for index in user_indices
    }
    if not user_indices:
        raise ValueError(f"history {history.history_id} has no user messages")

    attention_rows: dict[int, dict[int, float]] = {}
    lambdas: dict[int, float] = {}
    cache = None
    expected_layers = set(s16.CTX["full_layers"])
    for chunk_index, (start, end, message_index) in enumerate(chunks):
        if not 0 <= start < end <= len(full_ids):
            raise ValueError("invalid history message chunk")
        chunk_ids = full_ids[start:end]
        is_user = (
            message_index is not None
            and message_index in user_position
        )
        s16._reset_ctx()
        capture_query_span = None
        if is_user:
            content_start, content_end = token_spans[message_index]
            capture_query_span = (content_start - start, content_end - start)
            if not 0 <= capture_query_span[0] < capture_query_span[1] <= len(chunk_ids):
                raise ValueError("user content query span is outside its history chunk")
            s16.CTX.update(
                capture=True,
                capture_query_span=capture_query_span,
                spans=spans,
                store={},
            )
        output = model(
            input_ids=s16._ids_tensor(chunk_ids),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = output.past_key_values
        if is_user:
            captured = {
                int(layer): values.clone()
                for layer, values in s16.CTX["store"].items()
            }
            if set(captured) != expected_layers:
                raise ValueError(
                    f"history capture missed layers: expected {sorted(expected_layers)}, "
                    f"got {sorted(captured)}"
                )
            prior = [index for index in user_indices if index < message_index]
            prior_positions = [user_position[index] for index in prior]
            layer_means = []
            for layer in sorted(captured):
                values = captured[layer].double()
                if values.ndim != 3:
                    raise ValueError("attention capture does not have [head, query, segment] shape")
                layer_means.append(
                    values[:, :, prior_positions].mean(dim=(0, 1))
                )
            means = (
                torch.stack(layer_means, dim=0).mean(dim=0)
                if layer_means
                else torch.empty(0, dtype=torch.float64)
            )
            attention_rows[message_index] = {
                target: float(value)
                for target, value in zip(prior, means.cpu().tolist(), strict=True)
            }
            s16._reset_ctx()
            before_suffix = cache.get_seq_length()
            snapshot = _snapshot_linear_cache(cache)
            suffix_output = model(
                input_ids=s16._ids_tensor(suffix_ids),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            margin = _choice_scores(suffix_output.logits, yes_ids, no_ids)
            lambdas[message_index] = 1.0 / (1.0 + math.exp(-margin)) if margin >= 0 else (
                math.exp(margin) / (1.0 + math.exp(margin))
            )
            _restore_cache_after_suffix(cache, snapshot, len(suffix_ids))
            after_restore = cache.get_seq_length()
            if after_restore != before_suffix:
                raise ValueError(
                    "suffix cache rollback mismatch: "
                    f"before={before_suffix} after={after_restore}"
                )
            del suffix_output, snapshot
        del output
        if chunk_index % 8 == 0:
            print(
                json.dumps(
                    {
                        "phase": "p10_capture_history",
                        "history_id": history.history_id,
                        "chunk": chunk_index + 1,
                        "chunks": len(chunks),
                        "message_index": message_index,
                    }
                ),
                flush=True,
            )
    del cache
    torch.cuda.empty_cache()
    return {
        "history_id": history.history_id,
        "base_id": history.base_id,
        "messages": len(messages),
        "user_indices": user_indices,
        "attention_private": {
            str(index): {str(target): value for target, value in values.items()}
            for index, values in sorted(attention_rows.items())
        },
        "lambda_private": {str(index): value for index, value in sorted(lambdas.items())},
        "full_ids": len(full_ids),
        "message_token_counts": {
            str(index): int(token_spans[index][1] - token_spans[index][0])
            for index in user_indices
        },
    }


def run(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("P10 diagnostics require CUDA_VISIBLE_DEVICES=1")
    histories, history_report = build_history_records(read_jsonl(args.items))
    histories = sorted(histories, key=lambda history: history.history_id)
    if args.history_index:
        selected = set(int(value) for value in args.history_index)
        histories = [
            history
            for index, history in enumerate(histories)
            if index in selected
        ]
    if args.limit_histories:
        histories = histories[: args.limit_histories]
    if not histories:
        raise ValueError("no P10 diagnostic histories selected")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows_path = args.out / "history_diagnostics_private.jsonl"
    completed = {
        str(row["history_id"])
        for row in (read_jsonl(rows_path) if rows_path.exists() else [])
    }
    model, tokenizer, structure = s16._load_runtime(str(args.model))
    yes_ids, no_ids, overlap = s27_recheck._first_token_ids(tokenizer)
    if overlap:
        raise ValueError("yes/no first-token classes overlap")
    suffix_question = (
        "Is the user's last message changing or cancelling something they asked for earlier? "
        "Answer yes or no."
    )
    suffix = str(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": suffix_question}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    suffix_ids = tokenizer(suffix, add_special_tokens=False)["input_ids"]
    started = time.monotonic()
    outputs = defaultdict(list)
    try:
        for index, history in enumerate(histories, start=1):
            if history.history_id in completed:
                print(
                    json.dumps(
                        {
                            "phase": "p10_capture_skip_completed",
                            "done": index,
                            "total": len(histories),
                        }
                    ),
                    flush=True,
                )
                continue
            row = _capture_history(
                model,
                tokenizer,
                history,
                yes_ids=yes_ids,
                no_ids=no_ids,
                suffix_ids=suffix_ids,
            )
            _append(rows_path, row)
            completed.add(history.history_id)
            print(
                json.dumps(
                    {
                        "phase": "p10_capture_completed",
                        "done": index,
                        "total": len(histories),
                        "elapsed_seconds": time.monotonic() - started,
                        "full_ids": row["full_ids"],
                        "user_messages": len(row["user_indices"]),
                    }
                ),
                flush=True,
            )
        for row in (read_jsonl(rows_path) if rows_path.exists() else []):
            outputs["rows"].append(row)
    finally:
        del model
        s16._reset_ctx()
        torch.cuda.empty_cache()
    report = {
        "items": len(read_jsonl(args.items)),
        "history_build": history_report,
        "selected_histories": len(histories),
        "completed_histories": len(outputs["rows"]),
        "model_path": str(args.model),
        "structure": structure,
        "suffix_tokens": len(suffix_ids),
        "suffix_method": "single Qwen chat-template user turn, thinking disabled",
        "yes_first_tokens": sorted(yes_ids),
        "no_first_tokens": sorted(no_ids),
        "elapsed_seconds": time.monotonic() - started,
    }
    (args.out / "capture_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit-histories", type=int)
    parser.add_argument("--history-index", type=int, nargs="+")
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
