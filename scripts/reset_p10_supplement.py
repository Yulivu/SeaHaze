#!/usr/bin/env python3
"""One-off P10 head selection and repeated lambda diagnostics."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from scripts import s16_attention as s16
from scripts import s27_recheck
from scripts.reset_p10_diagnostic import (
    _append,
    _history_message_starts,
    _restore_cache_after_suffix,
    _snapshot_linear_cache,
)
from scripts.reset_p10_diagnostic_report import _history_metadata
from seahaze.reset.metrics import binary_auc
from seahaze.reset.p9_data import build_history_records, read_jsonl
from seahaze.reset.p10_supplement import choice_probabilities, excess_scores, ranked_targets
from seahaze.reset.version_flow import quantiles

SUFFIX_QUESTION = (
    "Is the user's last message changing or cancelling something they asked for earlier? "
    "Answer yes or no."
)


def changed_events(history):
    return [
        event for event in history.events
        if event.operation in {"revoke", "revise"} and event.update_index is not None
    ]


def graph_users(history):
    return [
        index for index in history.user_indices
        if str(history.messages[index].get("content", "")).strip()
    ]


def message_content_spans(messages, full_text, offsets):
    """Locate content only inside its rendered turn, never inside a header."""
    if offsets is None:
        raise ValueError("message span capture requires token offsets")
    pattern = re.compile(re.escape(s16.IM_START) + r"(system|user|assistant)\n")
    markers = list(pattern.finditer(full_text))
    if len(markers) != len(messages) or any(
        marker.group(1) != message["role"]
        for marker, message in zip(markers, messages, strict=False)
    ):
        raise ValueError("rendered message markers do not match history")
    char_spans = []
    token_spans = []
    for index, (marker, message) in enumerate(zip(markers, messages, strict=True)):
        content = str(message.get("content", "")).strip()
        end = markers[index + 1].start() if index + 1 < len(markers) else len(full_text)
        start = full_text.find(content, marker.end(), end)
        if start < 0:
            raise ValueError("message content not found within rendered turn")
        stop = start + len(content)
        char_spans.append((start, stop))
        token_spans.append(s16._token_span_for_char_range(offsets, start, stop))
    return char_spans, token_spans


def datasets(args):
    core, _ = build_history_records(read_jsonl(args.core_items))
    dev, _ = build_history_records(read_jsonl(args.dev_items))
    dev_bases = {history.base_id for history in dev}
    core = [history for history in core if history.base_id not in dev_bases and changed_events(history)]
    core.sort(key=lambda history: history.history_id)
    dev.sort(key=lambda history: history.history_id)
    if args.limit_histories:
        core, dev = core[:args.limit_histories], dev[:args.limit_histories]
    if not core or not dev:
        raise ValueError("empty eligible core or dev histories")
    return core, dev


def existing_rows(path: Path):
    if not path.exists():
        return {}
    rows = read_jsonl(path)
    indexed = {row["history_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("duplicate completed history rows")
    return indexed


def write_once(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("x", encoding="utf-8") as handle:
        os.chmod(path, 0o600)
        json.dump(value, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def check_suffix_template(tokenizer, messages, message_index, prefix_ids, suffix_ids):
    rendered = tokenizer.apply_chat_template(
        [*messages[: message_index + 1], {"role": "user", "content": SUFFIX_QUESTION}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
        preserve_thinking=False,
    )
    direct_ids = tokenizer(str(rendered), add_special_tokens=False)["input_ids"]
    if direct_ids != [*prefix_ids, *suffix_ids]:
        raise ValueError("cached suffix differs from the full chat template")


@torch.inference_mode()
def capture_history(model, tokenizer, history, *, selected_heads=None, choices=None, suffix_ids=None):
    messages = [dict(message) for message in history.messages]
    full_text = s16._render_chat(
        tokenizer, messages, add_generation_prompt=False, preserve_thinking=False
    )
    full_ids, offsets = s16._tokenize_with_offsets(tokenizer, full_text)
    char_spans, token_spans = message_content_spans(messages, full_text, offsets)
    starts = _history_message_starts(tokenizer, full_text, full_ids, offsets, char_spans)
    chunks = []
    if starts[0] > 0:
        chunks.append((0, starts[0], None))
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(full_ids)
        chunks.append((start, end, index))
    users = graph_users(history)
    history_users = set(history.user_indices)
    positions = {index: pos for pos, index in enumerate(users)}
    spans = {f"u{index}": token_spans[index] for index in users}
    expected_layers = set(s16.CTX["full_layers"])
    matrix = None
    heads = None
    probabilities = {}
    cache = None
    for start, end, message_index in chunks:
        if not 0 <= start < end <= len(full_ids):
            raise ValueError("invalid history chunk")
        is_user = message_index in positions
        needs_suffix = choices is not None and message_index in history_users
        s16._reset_ctx()
        if is_user:
            content_start, content_end = token_spans[message_index]
            query_span = (content_start - start, content_end - start)
            if not 0 <= query_span[0] < query_span[1] <= end - start:
                raise ValueError("invalid user content span")
            s16.CTX.update(capture=True, capture_query_span=query_span, spans=spans, store={})
        output = model(
            input_ids=s16._ids_tensor(full_ids[start:end]),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = output.past_key_values
        if is_user:
            captured = s16.CTX["store"]
            if set(captured) != expected_layers:
                raise ValueError("attention layer coverage mismatch")
            layer_values = []
            current_heads = []
            for layer in sorted(captured):
                values = captured[layer]
                if values.ndim != 3 or values.shape[2] != len(users):
                    raise ValueError("unexpected head attention shape")
                layer_values.append(values.double().mean(dim=1))
                current_heads.extend((layer, head) for head in range(values.shape[0]))
            values = torch.cat(layer_values, dim=0)
            if heads is None:
                if selected_heads is not None:
                    index = {head: i for i, head in enumerate(current_heads)}
                    if len(selected_heads) != 8 or len(set(selected_heads)) != 8:
                        raise ValueError("expected eight distinct frozen heads")
                    selection = [index[head] for head in selected_heads]
                    heads = list(selected_heads)
                else:
                    selection = list(range(len(current_heads)))
                    heads = current_heads
                matrix = torch.zeros((len(heads), len(users), len(users)), dtype=torch.float64)
            pos = positions[message_index]
            matrix[:, pos, :pos] = values[selection, :pos]
            s16._reset_ctx()
        if needs_suffix:
            if message_index in {
                history.user_indices[0], history.user_indices[len(history.user_indices) // 2],
                history.user_indices[-1],
            }:
                check_suffix_template(
                    tokenizer, messages, message_index, full_ids[:end], suffix_ids
                )
            before = cache.get_seq_length()
            snapshot = _snapshot_linear_cache(cache)
            suffix_output = model(
                input_ids=s16._ids_tensor(suffix_ids),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            lam, mass = choice_probabilities(suffix_output.logits[0, -1], *choices)
            probabilities[message_index] = {"lambda": lam, "yes_no_mass": mass}
            _restore_cache_after_suffix(cache, snapshot, len(suffix_ids))
            if cache.get_seq_length() != before:
                raise ValueError("suffix cache rollback mismatch")
            del suffix_output, snapshot
        del output
    del cache
    torch.cuda.empty_cache()
    if matrix is None or heads is None:
        raise ValueError("history has no user messages")
    return matrix, heads, probabilities


def capture_core(history, matrix, heads):
    positions = {index: pos for pos, index in enumerate(graph_users(history))}
    matches = torch.zeros(len(heads), dtype=torch.long)
    events = changed_events(history)
    for event in events:
        ranked = ranked_targets(excess_scores(matrix, positions[int(event.update_index)]), 1)
        matches += (ranked[:, 0] == positions[event.setting_index]).long()
    return {
        "history_id": history.history_id,
        "events": len(events),
        "heads": heads,
        "matched_by_head": matches.tolist(),
    }


def capture_dev(history, matrix, probabilities, meta):
    positions = {index: pos for pos, index in enumerate(graph_users(history))}
    mean_matrix = matrix.mean(dim=0, keepdim=True)
    events = []
    for event in changed_events(history):
        ranked = ranked_targets(excess_scores(mean_matrix, positions[int(event.update_index)]))[0]
        target = positions[event.setting_index]
        events.append({
            "ambiguity": event.ambiguity,
            "reset_type": event.reset_type,
            "r_count": meta["r_count"],
            "history_bucket": meta["history_bucket"],
            "top1": bool(ranked[0].item() == target),
            "top3": bool(target in ranked.tolist()),
            "lambda": probabilities[int(event.update_index)]["lambda"],
        })
    updates = {int(e.update_index) for e in changed_events(history)}
    mentions = {
        int(e.update_index) for e in history.events
        if e.operation == "mention" and e.update_index is not None
    }
    scores = []
    for index in history.user_indices:
        category = (
            "update" if index in updates else "mention" if index in mentions
            else "setting" if index in history.setting_indices else "ordinary"
        )
        scores.append({"message_index": index, "category": category, **probabilities[index]})
    return {"history_id": history.history_id, "events": events, "scores": scores}


def check_coverage(histories, rows):
    expected = {history.history_id for history in histories}
    if set(rows) != expected:
        raise ValueError(
            f"coverage mismatch: missing={len(expected - set(rows))} "
            f"extra={len(set(rows) - expected)}"
        )


def run_capture(args, histories, *, dev):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1" or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("P10 requires GPU1 and local-model permission")
    path = args.out / ("dev_rows_private.jsonl" if dev else "core_rows_private.jsonl")
    completed = existing_rows(path)
    expected = {h.history_id for h in histories}
    if set(completed) - expected:
        raise ValueError("output contains unexpected histories")
    selected = None
    meta = None
    if dev:
        frozen = json.loads((args.out / "selected_heads.json").read_text())
        selected = [tuple(head) for head in frozen["selected_heads"]]
        meta = _history_metadata(read_jsonl(args.dev_items))
    if len(completed) == len(histories):
        print(json.dumps({"stage": "dev" if dev else "core", "completed": len(completed)}))
        return
    model, tokenizer, _structure = s16._load_runtime(str(args.model))
    choices = suffix_ids = None
    if dev:
        yes, no, overlap = s27_recheck._first_token_ids(tokenizer)
        if overlap:
            raise ValueError("overlapping yes/no token classes")
        choices = (yes, no)
        suffix = tokenizer.apply_chat_template(
            [{"role": "user", "content": SUFFIX_QUESTION}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        suffix_ids = tokenizer(str(suffix), add_special_tokens=False)["input_ids"]
    started = time.monotonic()
    try:
        for history in histories:
            if history.history_id in completed:
                continue
            matrix, heads, probabilities = capture_history(
                model, tokenizer, history, selected_heads=selected,
                choices=choices, suffix_ids=suffix_ids,
            )
            row = (
                capture_dev(history, matrix, probabilities, meta[history.history_id])
                if dev else capture_core(history, matrix, heads)
            )
            _append(path, row)
            completed[history.history_id] = row
            if len(completed) % 10 == 0 or len(completed) == len(histories):
                print(json.dumps({
                    "stage": "dev" if dev else "core", "completed": len(completed),
                    "total": len(histories), "elapsed_seconds": time.monotonic() - started,
                }), flush=True)
    finally:
        del model
        s16._reset_ctx()
        torch.cuda.empty_cache()
    check_coverage(histories, completed)


def freeze_heads(args, core):
    rows = existing_rows(args.out / "core_rows_private.jsonl")
    check_coverage(core, rows)
    ordered = list(rows.values())
    heads = ordered[0]["heads"]
    matches = [0] * len(heads)
    total = 0
    for row in ordered:
        if row["heads"] != heads or len(row["matched_by_head"]) != len(heads):
            raise ValueError("inconsistent head layouts")
        total += row["events"]
        matches = [a + b for a, b in zip(matches, row["matched_by_head"], strict=True)]
    expected_events = sum(len(changed_events(history)) for history in core)
    if total != expected_events or len(heads) < 8:
        raise ValueError("incomplete selection events or insufficient heads")
    order = sorted(range(len(heads)), key=lambda i: (-matches[i], tuple(heads[i])))
    selection = {
        "core_histories": len(core), "core_dialogues": len({h.base_id for h in core}),
        "core_changed_events": total, "candidate_heads": len(heads),
        "empty_core_user_messages_excluded": sum(
            len(h.user_indices) - len(graph_users(h)) for h in core
        ),
        "selected_heads": [heads[i] for i in order[:8]],
        "selected_matched_events": [matches[i] for i in order[:8]],
        "tie_break": "layer then head index",
    }
    path = args.out / "selected_heads.json"
    if path.exists():
        if json.loads(path.read_text()) != selection:
            raise ValueError("existing frozen heads disagree with core selection")
    else:
        write_once(path, selection)
    print(json.dumps({"stage": "heads_frozen", "core_histories": len(core), "events": total}))


def rates(rows):
    count = len(rows)
    return {
        "n": count,
        "top1_matched": sum(row["top1"] for row in rows),
        "top1_recall": sum(row["top1"] for row in rows) / count if count else None,
        "top3_matched": sum(row["top3"] for row in rows),
        "top3_recall": sum(row["top3"] for row in rows) / count if count else None,
    }


def write_report(args, dev):
    rows = existing_rows(args.out / "dev_rows_private.jsonl")
    check_coverage(dev, rows)
    old_rows = read_jsonl(args.prior_lambda)
    old = {(r["history_id"], r["message_index"]): r["lambda"] for r in old_rows}
    events = [event for row in rows.values() for event in row["events"]]
    scores = [score for row in rows.values() for score in row["scores"]]
    expected_events = sum(len(changed_events(history)) for history in dev)
    expected_messages = sum(len(history.user_indices) for history in dev)
    if len(events) != expected_events or len(scores) != expected_messages:
        raise ValueError("incomplete dev event or message coverage")
    deltas = [
        abs(score["lambda"] - old[(row["history_id"], score["message_index"])])
        for row in rows.values() for score in row["scores"]
    ]
    g1 = {"all": rates(events)}
    for dimension in ("r_count", "ambiguity", "reset_type", "history_bucket"):
        groups = defaultdict(list)
        for event in events:
            groups[str(event[dimension])].append(event)
        g1[f"by_{dimension}"] = {key: rates(value) for key, value in sorted(groups.items())}
    positive = [r["lambda"] for r in scores if r["category"] == "update"]
    negative = [r["lambda"] for r in scores if r["category"] in {"mention", "ordinary"}]
    auc = binary_auc([1] * len(positive) + [0] * len(negative), positive + negative)
    categories = sorted({r["category"] for r in scores})
    mass = [r["yes_no_mass"] for r in scores]
    by_ambiguity = defaultdict(list)
    for event in events:
        by_ambiguity[event["ambiguity"]].append(event["lambda"])
    report = {
        "dev_histories": len(dev), "dev_changed_events": len(events),
        "dev_user_messages": len(scores),
        "frozen_heads": json.loads((args.out / "selected_heads.json").read_text()),
        "suffix": {"new_user_turn": True, "generation_prompt": True, "thinking": False},
        "yes_no_definition": "sum of full-vocabulary probabilities for existing yes/no first-token variants",
        "G1": g1,
        "G2": {
            "auc_update_vs_mention_ordinary": auc,
            "lambda_by_ambiguity": {k: quantiles(v) for k, v in sorted(by_ambiguity.items())},
            "lambda_by_category": {
                c: quantiles(r["lambda"] for r in scores if r["category"] == c)
                for c in categories
            },
            "yes_no_mass": quantiles(mass),
            "yes_no_mass_below_0_5": sum(value < 0.5 for value in mass),
            "yes_no_mass_by_category": {
                c: quantiles(r["yes_no_mass"] for r in scores if r["category"] == c)
                for c in categories
            },
            "prior_lambda_absolute_difference": quantiles(deltas),
            "category_counts": dict(sorted(Counter(r["category"] for r in scores).items())),
        },
        "gates": {
            "G1_passed": g1["all"]["top1_recall"] >= 0.8,
            "G2_passed": auc >= 0.9,
        },
    }
    write_once(args.out / "metrics.json", report)
    print(json.dumps({"stage": "report_completed", "gates": report["gates"]}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("core", "freeze", "dev", "report"), required=True)
    parser.add_argument("--core-items", type=Path, required=True)
    parser.add_argument("--dev-items", type=Path, required=True)
    parser.add_argument("--prior-lambda", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit-histories", type=int)
    args = parser.parse_args()
    core, dev = datasets(args)
    if args.stage == "core":
        run_capture(args, core, dev=False)
    elif args.stage == "freeze":
        freeze_heads(args, core)
    elif args.stage == "dev":
        run_capture(args, dev, dev=True)
    else:
        write_report(args, dev)


if __name__ == "__main__":
    main()
