#!/usr/bin/env python3
"""Adapt frozen D-1 detection to ReSet item histories."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s26_detect38, s27_recheck
from scripts.s20_lookback_common import judge_prompt
from scripts.s22_chain_filter import chain_filter


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _profile_path(root: Path, item_id: str) -> Path:
    return root / "profiles" / f"{item_id.replace('|', '_')}.json"


def _scan_indices(item: dict) -> list[int]:
    return [
        index
        for index, message in enumerate(item["messages"][:-1])
        if message["role"] == "user"
    ]


def _prepare(tokenizer, item: dict):
    return s17._prepare_messages(
        tokenizer,
        item["messages"],
        target_index=None,
        preserve_thinking=False,
    )


def _profiles(model, tokenizer, items: list[dict], all_heads, out: Path):
    profiles = {}
    for index, item in enumerate(items, start=1):
        path = _profile_path(out, item["item_id"])
        if path.exists():
            profiles[item["item_id"]] = json.loads(path.read_text(encoding="utf-8"))
        else:
            prepared = _prepare(tokenizer, item)
            profile = s26_detect38._dual_capture(
                model,
                tokenizer,
                prepared,
                [],
                all_heads,
                max_new=8,
            )
            profiles[item["item_id"]] = {"item_id": item["item_id"], **profile}
            _save(path, profiles[item["item_id"]])
        if index % 10 == 0 or index == len(items):
            print(json.dumps({"phase": "reset_s6_detect_profile", "done": index, "total": len(items)}), flush=True)
    return profiles


def _jobs(items: list[dict], profiles: dict) -> list[dict]:
    jobs = []
    seen = set()
    for item in items:
        for update in _scan_indices(item):
            for rank, row in enumerate(
                s26_detect38._rank(profiles[item["item_id"]], "all", update)[:2],
                start=1,
            ):
                target = int(row["message_index"])
                key = (item["item_id"], target, update)
                if key in seen:
                    continue
                seen.add(key)
                jobs.append(
                    {
                        "item_id": item["item_id"],
                        "operation": item["operation"],
                        "target_index": target,
                        "update_index": update,
                        "target_rank": rank,
                        "target_text_private": str(item["messages"][target]["content"]),
                        "update_text_private": str(item["messages"][update]["content"]),
                    }
                )
    return jobs


def _existing_scores(path: Path) -> dict[tuple[str, int, int], dict]:
    if not path.exists():
        return {}
    output = {}
    for row in _read_jsonl(path):
        output[(row["item_id"], int(row["target_index"]), int(row["update_index"]))] = row
    return output


def _score_jobs(model, tokenizer, jobs: list[dict], out: Path, batch_size: int):
    import torch

    path = out / "j1_scores_private.jsonl"
    existing = _existing_scores(path)
    pending = [
        job
        for job in jobs
        if (job["item_id"], job["target_index"], job["update_index"])
        not in existing
    ]
    yes_ids, no_ids, overlap = s27_recheck._first_token_ids(tokenizer)
    if overlap:
        raise RuntimeError("J1 yes/no first-token classes overlap")
    by_length = defaultdict(list)
    for job in pending:
        prompt = judge_prompt("J1", job["target_text_private"], job["update_text_private"])
        text = s16._render_chat(
            tokenizer,
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            preserve_thinking=False,
        )
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        by_length[len(ids)].append({**job, "input_ids": ids})
    started = time.monotonic()
    completed = 0
    for length, group in sorted(by_length.items()):
        for start in range(0, len(group), batch_size):
            batch = group[start : start + batch_size]
            input_ids = torch.tensor(
                [row["input_ids"] for row in batch],
                dtype=torch.long,
                device="cuda:0",
            )
            attention_mask = torch.ones_like(input_ids)
            with torch.inference_mode():
                output = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    logits_to_keep=1,
                )
                logits = output.logits[:, -1].float()
            yes_score = torch.stack([logits[:, token] for token in sorted(yes_ids)], dim=1).amax(dim=1)
            no_score = torch.stack([logits[:, token] for token in sorted(no_ids)], dim=1).amax(dim=1)
            scores = (yes_score - no_score).cpu().tolist()
            with path.open("a", encoding="utf-8") as handle:
                os.chmod(handle.name, 0o600)
                for job, score in zip(batch, scores, strict=True):
                    row = {
                        key: value
                        for key, value in job.items()
                        if not key.endswith("_private") and key != "input_ids"
                    }
                    row["s"] = float(score)
                    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    existing[(row["item_id"], int(row["target_index"]), int(row["update_index"]))] = row
                    completed += 1
                handle.flush()
                os.fsync(handle.fileno())
            if completed % 500 < len(batch) or completed == len(pending):
                _save(
                    out / "j1_progress.json",
                    {
                        "phase": "reset_s6_detect_j1",
                        "done": completed,
                        "total": len(pending),
                        "elapsed_seconds": time.monotonic() - started,
                        "batch_size": batch_size,
                        "sequence_length": length,
                    },
                )
                print(
                    json.dumps(
                        {
                            "phase": "reset_s6_detect_j1",
                            "done": completed,
                            "total": len(pending),
                        }
                    ),
                    flush=True,
                )
            del output, logits, input_ids, attention_mask
    return existing


def _filtered(items: list[dict], scores: dict, threshold: float) -> dict[str, list[dict]]:
    candidates = defaultdict(set)
    by_pair = {}
    for row in scores.values():
        if float(row["s"]) <= threshold:
            continue
        pair = (int(row["target_index"]), int(row["update_index"]))
        candidates[row["item_id"]].add(pair)
        by_pair[(row["item_id"], *pair)] = row
    output = {}
    for item in items:
        kept = chain_filter(candidates.get(item["item_id"], set()))
        output[item["item_id"]] = [
            by_pair[(item["item_id"], int(target), int(update))]
            for target, update in sorted(kept)
        ]
    return output


def _auto_spans(model, tokenizer, items: list[dict], pairs: dict, all_heads, out: Path):
    path = out / "auto_spans_private.json"
    payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"spans": {}}
    for index, item in enumerate(items, start=1):
        targets = sorted({int(row["target_index"]) for row in pairs[item["item_id"]]})
        target_store = payload["spans"].setdefault(item["item_id"], {})
        missing = [target for target in targets if str(target) not in target_store]
        if missing:
            prepared = _prepare(tokenizer, item)
            for target in missing:
                span, _attention, generated = s26_detect38._capture_auto_full(
                    model,
                    tokenizer,
                    prepared,
                    tuple(prepared["message_token_spans"][target]),
                    all_heads,
                    max_new=8,
                )
                target_store[str(target)] = {
                    "span": list(span),
                    "generated_tokens": len(generated),
                }
            _save(path, payload)
        if index % 10 == 0 or index == len(items):
            print(json.dumps({"phase": "reset_s6_detect_auto_span", "done": index, "total": len(items)}), flush=True)
    return payload


def _enrich(items: list[dict], pairs: dict, spans: dict) -> list[dict]:
    rows = []
    for item in items:
        entries = []
        for row in pairs[item["item_id"]]:
            target = int(row["target_index"])
            entries.append(
                {
                    **row,
                    "auto_span": spans["spans"][item["item_id"]][str(target)]["span"],
                }
            )
        rows.append(
            {
                "item_id": item["item_id"],
                "base_id": item.get("base_id"),
                "operation": item["operation"],
                "detections_private": entries,
            }
        )
    return rows


def _metrics(items: list[dict], rows: list[dict]) -> dict:
    by_id = {row["item_id"]: row for row in rows}
    groups = {}
    for operation in sorted({item["operation"] for item in items}):
        selected = [item for item in items if item["operation"] == operation]
        groups[operation] = {
            "n": len(selected),
            "items_with_detection": sum(bool(by_id[item["item_id"]]["detections_private"]) for item in selected),
            "detections": sum(len(by_id[item["item_id"]]["detections_private"]) for item in selected),
        }
    changed = [item for item in items if item["operation"] in {"revoke", "revise"}]
    exact = 0
    target_hits = 0
    for item in changed:
        expected_target = int(item["positions"]["setting_message_index"])
        expected_update = int(item["positions"]["update_message_index"])
        found = {
            (int(row["target_index"]), int(row["update_index"]))
            for row in by_id[item["item_id"]]["detections_private"]
        }
        exact += (expected_target, expected_update) in found
        target_hits += any(target == expected_target for target, _update in found)
    return {
        "groups": groups,
        "changed_exact_pair": {"k": exact, "n": len(changed)},
        "changed_target_hit": {"k": target_hits, "n": len(changed)},
        "keep_any_false": {
            "k": groups.get("keep", {}).get("items_with_detection", 0),
            "n": groups.get("keep", {}).get("n", 0),
        },
        "mention_any_false": {
            "k": groups.get("mention", {}).get("items_with_detection", 0),
            "n": groups.get("mention", {}).get("n", 0),
        },
    }


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S6 detection requires CUDA_VISIBLE_DEVICES=1")
    items = _read_jsonl(args.items)
    model, tokenizer, structure = s16._load_runtime(str(args.model))
    all_heads = [
        (layer, head)
        for layer in sorted(int(value) for value in s16.CTX["full_layers"])
        for head in range(int(structure["num_attention_heads"]))
    ]
    try:
        profiles = _profiles(model, tokenizer, items, all_heads, args.out)
        jobs = _jobs(items, profiles)
        scores = _score_jobs(model, tokenizer, jobs, args.out, args.batch_size)
        pairs = _filtered(items, scores, args.threshold)
        spans = _auto_spans(model, tokenizer, items, pairs, all_heads, args.out)
    finally:
        del model
        import torch

        torch.cuda.empty_cache()
    rows = _enrich(items, pairs, spans)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "detections_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    report = {
        "items": len(items),
        "scan_user_messages": sum(len(_scan_indices(item)) for item in items),
        "j1_pairs": len(jobs),
        "threshold": args.threshold,
        "metrics": _metrics(items, rows),
        "structure": structure,
    }
    (args.out / "s6_detection_metrics.json").write_text(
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
    parser.add_argument("--threshold", type=float, default=-2.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
