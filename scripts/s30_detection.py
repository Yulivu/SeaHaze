#!/usr/bin/env python3
"""Supplement 30 Section 2 detection on the sealed 450-question set."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s20_common as s20
from scripts import s20_lookback_common as lookback
from scripts import s22_f_run as f
from scripts import s26_detect38, s27_recheck
from scripts.s22_chain_filter import chain_filter
from seahaze.persistence import question_from_dict

GROUPS = ("keep", "hardneg", "revoke", "revise")
THRESHOLD = -2.25


def _save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _load_items(path: Path, expected: int | None = 450) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        item["question"] = question_from_dict(item["question"])
        if item["group"] in {"revoke", "revise"}:
            item["annotated_update_index"] = int(item["update_index"])
        items.append(item)
    if expected is not None and len(items) != expected:
        raise ValueError(f"expected {expected} sealed items, got {len(items)}")
    counts = Counter(item["group"] for item in items)
    if set(counts) != {"keep", "hardneg", "revoke", "revise"}:
        raise ValueError(f"unexpected sealed group counts: {dict(counts)}")
    return items


def _load_existing_rows(path: Path) -> dict[tuple, dict]:
    if not path.exists():
        return {}
    output = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["item_id"], int(row["target_index"]), int(row["update_index"]))
        output[key] = row
    return output


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("a", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _profiles(model, tokenizer, items, all_heads, out: Path):
    profile_dir = out / "profiles"
    profile_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    profiles = {}
    calls = {}
    tokens = {}
    for index, item in enumerate(items, start=1):
        path = profile_dir / f"{item['item_id'].replace('|', '_')}.json"
        if path.exists():
            profile = json.loads(path.read_text(encoding="utf-8"))
        else:
            prepared = s29_prepare(tokenizer, item)
            profile = s26_detect38._dual_capture(
                model,
                tokenizer,
                prepared,
                [],
                all_heads,
                max_new=8,
            )
            _save(path, {"item_id": item["item_id"], **profile})
        profiles[item["item_id"]] = profile
        calls[item["item_id"]] = int(profile.get("capture_steps", 8))
        tokens[item["item_id"]] = int(profile.get("capture_steps", 8))
        if index % 25 == 0 or index == len(items):
            print(
                json.dumps(
                    {"phase": "S30_detection_profile", "done": index, "total": len(items)}
                ),
                flush=True,
            )
    return profiles, calls, tokens


def s29_prepare(tokenizer, item):
    from scripts import s17_target_interventions as s17

    return s17._prepare_messages(
        tokenizer,
        item["messages"],
        target_index=None,
        preserve_thinking=False,
    )


def _pair_jobs(items, profiles):
    jobs = []
    for item in items:
        for update in item["scan_indices"]:
            ranking = s26_detect38._rank(
                profiles[item["item_id"]],
                "all",
                int(update),
            )[:2]
            for rank, row in enumerate(ranking, start=1):
                target = int(row["message_index"])
                jobs.append(
                    {
                        "item_id": item["item_id"],
                        "group": item["group"],
                        "base_id": item["base_id"],
                        "target_index": target,
                        "update_index": int(update),
                        "target_rank": rank,
                    }
                )
    if len({(row["item_id"], row["target_index"], row["update_index"]) for row in jobs}) != len(jobs):
        raise ValueError("duplicate S30 J1 pair job")
    return jobs


def _score_jobs(model, tokenizer, jobs, items, path: Path, out: Path):
    import torch

    existing = _load_existing_rows(path)
    yes_ids, no_ids, overlap = s27_recheck._first_token_ids(tokenizer)
    if overlap:
        raise RuntimeError("J1 yes/no first tokens overlap")
    item_by_id = {item["item_id"]: item for item in items}
    started = time.monotonic()
    for index, job in enumerate(jobs, start=1):
        key = (job["item_id"], job["target_index"], job["update_index"])
        if key in existing:
            continue
        item = item_by_id[job["item_id"]]
        prompt = lookback.judge_prompt(
            "J1",
            str(item["messages"][job["target_index"]]["content"]),
            str(item["messages"][job["update_index"]]["content"]),
        )
        rendered = s16._render_chat(
            tokenizer,
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            preserve_thinking=False,
        )
        ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        with torch.inference_mode():
            output = model(
                input_ids=s16._ids_tensor(ids),
                use_cache=False,
                logits_to_keep=1,
            )
        logits = output.logits[0, -1].float()
        yes_score = max(float(logits[token].item()) for token in yes_ids)
        no_score = max(float(logits[token].item()) for token in no_ids)
        row = {
            "item_id": job["item_id"],
            "group": job["group"],
            "base_id": job["base_id"],
            "target_index": job["target_index"],
            "update_index": job["update_index"],
            "target_rank": job["target_rank"],
            "s": yes_score - no_score,
        }
        _append(path, row)
        existing[key] = row
        del output, logits
        if index % 100 == 0 or index == len(jobs):
            _save(
                out / "j1_score_progress.json",
                {
                    "phase": "S30_detection_j1",
                    "done": len(existing),
                    "total": len(jobs),
                    "elapsed_seconds": time.monotonic() - started,
                },
            )
            print(
                json.dumps(
                    {
                        "phase": "S30_detection_j1",
                        "done": len(existing),
                        "total": len(jobs),
                    }
                ),
                flush=True,
            )
    if len(existing) != len(jobs):
        raise ValueError("S30 J1 score output is incomplete")
    return existing


def _filtered_detections(items, rows, threshold=THRESHOLD):
    candidates = defaultdict(set)
    row_by_key = {}
    for key, row in rows.items():
        row_by_key[key] = row
        if float(row["s"]) > threshold:
            candidates[row["item_id"]].add(
                (int(row["target_index"]), int(row["update_index"]))
            )
    output = {}
    for item in items:
        kept = chain_filter(candidates.get(item["item_id"], set()))
        output[item["item_id"]] = sorted(kept)
    return output, row_by_key


def _auto_spans(
    model,
    tokenizer,
    items,
    pairs,
    rows,
    answer_heads,
    path: Path,
    out: Path,
):
    payload = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else {"spans": {}}
    )
    calls = {}
    tokens = {}
    for index, item in enumerate(items, start=1):
        targets = sorted({target for target, _update in pairs[item["item_id"]]})
        item_spans = payload["spans"].setdefault(item["item_id"], {})
        prepared = None
        calls[item["item_id"]] = 0
        tokens[item["item_id"]] = 0
        for target in targets:
            if str(target) in item_spans:
                continue
            if prepared is None:
                prepared = s29_prepare(tokenizer, item)
            absolute, _attention, generated = s26_detect38._capture_auto_full(
                model,
                tokenizer,
                prepared,
                tuple(prepared["message_token_spans"][target]),
                answer_heads,
                max_new=8,
            )
            item_spans[str(target)] = {
                "span": list(absolute),
                "generated_tokens": len(generated),
            }
            _save(path, payload)
        for target in targets:
            calls[item["item_id"]] += 8
            tokens[item["item_id"]] += int(
                item_spans[str(target)].get("generated_tokens", 0)
            )
        if index % 25 == 0 or index == len(items):
            print(
                json.dumps(
                    {"phase": "S30_detection_auto_span", "done": index, "total": len(items)}
                ),
                flush=True,
            )
    return payload, calls, tokens


def _detection_metrics(items, pairs):
    groups = {}
    for group in GROUPS:
        selected = [item for item in items if item["group"] == group]
        groups[group] = {
            "n": len(selected),
            "items_with_detection": sum(bool(pairs[item["item_id"]]) for item in selected),
            "detections": sum(len(pairs[item["item_id"]]) for item in selected),
        }
    true_items = [
        item
        for item in items
        if item["group"] in {"revoke", "revise"}
    ]
    true_hits = sum(
        (
            int(item["rule_index"]),
            int(item["annotated_update_index"]),
        )
        in set(pairs[item["item_id"]])
        for item in true_items
    )
    keep_rule = sum(
        any(target == int(item["rule_index"]) for target, _update in pairs[item["item_id"]])
        for item in items
        if item["group"] == "keep"
    )
    hard_rule = sum(
        any(target == int(item["rule_index"]) for target, _update in pairs[item["item_id"]])
        for item in items
        if item["group"] == "hardneg"
    )
    return {
        "groups": groups,
        "AU1R": {"k": true_hits, "n": len(true_items), "rate": true_hits / len(true_items)},
        "AU2R": {
            "keep": keep_rule,
            "keep_n": groups["keep"]["n"],
            "hardneg": hard_rule,
            "hardneg_n": groups["hardneg"]["n"],
        },
    }


def _summary(values):
    return {
        "median": statistics.median(values) if values else 0,
        "total": sum(values),
    }


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S30 detection requires CUDA_VISIBLE_DEVICES=1")
    items = _load_items(args.items, args.expected_items)
    model, tokenizer, structure = f._load_runtime(args.model)
    full_layers = sorted(int(value) for value in s16.CTX["full_layers"])
    num_heads = int(structure["num_attention_heads"])
    all_heads = [(layer, head) for layer in full_layers for head in range(num_heads)]
    _answer_heads, answer_heads = s20.load_heads(
        args.section4_metrics, args.section2_metrics
    )
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    try:
        profiles, profile_calls, profile_tokens = _profiles(
            model, tokenizer, items, all_heads, args.out
        )
        jobs = _pair_jobs(items, profiles)
        rows = _score_jobs(
            model,
            tokenizer,
            jobs,
            items,
            args.out / "j1_scores_private.jsonl",
            args.out,
        )
        pairs, row_by_key = _filtered_detections(items, rows, args.threshold)
        spans_payload, span_calls, span_tokens = _auto_spans(
            model,
            tokenizer,
            items,
            pairs,
            row_by_key,
            answer_heads,
            args.out / "auto_spans.json",
            args.out,
        )
        detection_path = args.out / "detections_private.jsonl"
        with detection_path.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for item in items:
                entries = []
                for target, update in pairs[item["item_id"]]:
                    row = row_by_key[(item["item_id"], target, update)]
                    entries.append(
                        {
                            "target_index": target,
                            "update_index": update,
                            "target_rank": int(row["target_rank"]),
                            "s": float(row["s"]),
                            "auto_span": spans_payload["spans"][item["item_id"]][
                                str(target)
                            ]["span"],
                        }
                    )
                handle.write(
                    json.dumps(
                        {
                            "item_id": item["item_id"],
                            "group": item["group"],
                            "base_id": item["base_id"],
                            "detections_private": entries,
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
        pair_counts = Counter()
        for job in jobs:
            pair_counts[job["item_id"]] += 1
        detection = _detection_metrics(items, pairs)
        report = {
            "phase": "S30_detection",
            "detection": detection,
            "threshold": args.threshold,
            "headset": "all",
            "pairs_judged": len(jobs),
            "detections_after_chain": sum(len(values) for values in pairs.values()),
            "cost": {
                "trial_calls": _summary([profile_calls[item["item_id"]] for item in items]),
                "trial_generated_tokens": _summary(
                    [profile_tokens[item["item_id"]] for item in items]
                ),
                "j1_calls": _summary([pair_counts[item["item_id"]] for item in items]),
                "auto_span_calls": _summary(
                    [span_calls[item["item_id"]] for item in items]
                ),
                "auto_span_generated_tokens": _summary(
                    [span_tokens[item["item_id"]] for item in items]
                ),
            },
            "metadata": {
                "code_commit": s20.code_commit(),
                "items": len(items),
                "elapsed_seconds": time.monotonic() - started,
                "structure": structure,
                "processes": 1,
            },
        }
        _save(args.out / "s30_detection_metrics.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return 0
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--expected-items", type=int, default=450)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
