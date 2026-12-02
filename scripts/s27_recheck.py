#!/usr/bin/env python3
"""Supplement 27A: re-run J1 first-token scoring and sample continuations."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s20_lookback_common as lookback
from scripts import s26_detect38 as detect


def _save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("a", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _load_rows(path: Path) -> dict[tuple, dict]:
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = (row["item_id"], row["target_index"], row["update_index"])
        rows[key] = row
    return rows


def _jobs(items, profiles, selected):
    jobs = {}
    for item in items:
        for update in item["scan_indices"]:
            for rank, row in enumerate(
                detect._rank(profiles[item["item_id"]], selected, update)[:2],
                start=1,
            ):
                target = int(row["message_index"])
                key = (item["item_id"], target, int(update))
                job = {
                    "item_id": item["item_id"],
                    "group": item["group"],
                    "base_id": item["base_id"],
                    "target_index": target,
                    "update_index": int(update),
                    "rank": rank,
                    "target_text_private": str(item["messages"][target]["content"]),
                    "update_text_private": str(item["messages"][update]["content"]),
                }
                if key not in jobs or rank < jobs[key]["rank"]:
                    jobs[key] = job
    missing_true = []
    for item in items:
        if item["group"] not in {"revoke", "revise"}:
            continue
        target = int(item["rule_index"])
        update = int(item["annotated_update_index"])
        key = (item["item_id"], target, update)
        if key not in jobs:
            missing_true.append(key)
            jobs[key] = {
                "item_id": item["item_id"],
                "group": item["group"],
                "base_id": item["base_id"],
                "target_index": target,
                "update_index": update,
                "rank": 0,
                "target_text_private": str(item["messages"][target]["content"]),
                "update_text_private": str(item["messages"][update]["content"]),
                "missing_original_j1": True,
            }
    return list(jobs.values()), missing_true


def _first_token_ids(tokenizer):
    def first(text):
        values = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not values:
            raise ValueError("empty tokenization")
        return int(values[0])

    yes_ids = {first(text) for text in ("yes", "Yes", " yes", " Yes")}
    no_ids = {first(text) for text in ("no", "No", " no", " No")}
    return yes_ids, no_ids, yes_ids & no_ids


def _category(tokenizer, token_id, yes_ids, no_ids):
    text = tokenizer.decode([token_id], skip_special_tokens=False)
    if token_id in yes_ids:
        return "yes"
    if token_id in no_ids:
        return "no"
    if "think" in text.lower():
        return "think"
    if not text.strip():
        return "whitespace"
    if not re.search(r"[A-Za-z0-9]", text):
        return "symbol"
    return "other"


def _quantiles(values):
    values = sorted(float(value) for value in values)
    if not values:
        return {}
    def pick(q):
        return values[min(len(values) - 1, max(0, int(q * (len(values) - 1))))]
    return {
        "median": statistics.median(values),
        "p10": pick(0.10),
        "p90": pick(0.90),
        "p99": pick(0.99),
        "max": values[-1],
    }


def _render(tokenizer, jobs):
    for job in jobs:
        prompt = lookback.judge_prompt(
            "J1",
            job["target_text_private"],
            job["update_text_private"],
        )
        job["rendered"] = detect._render_prompt(tokenizer, prompt)
        job["input_ids"] = tokenizer(
            job["rendered"], add_special_tokens=False
        )["input_ids"]


def _first_forward(model, tokenizer, jobs, existing, out_path, progress_path, yes_ids, no_ids):
    by_length = defaultdict(list)
    for job in jobs:
        key = (job["item_id"], job["target_index"], job["update_index"])
        if key not in existing:
            by_length[len(job["input_ids"])].append(job)
    import torch

    total_missing = sum(len(values) for values in by_length.values())
    done = 0
    for length in sorted(by_length):
        group = by_length[length]
        for start in range(0, len(group), 16):
            batch = group[start : start + 16]
            encoded = tokenizer(
                [job["rendered"] for job in batch],
                return_tensors="pt",
                padding=False,
                add_special_tokens=False,
            )
            if encoded["input_ids"].shape[1] != length:
                raise ValueError("first-token batch changed sequence length")
            encoded = {key: value.to("cuda:0") for key, value in encoded.items()}
            with torch.inference_mode():
                output = model(**encoded)
            logits = output.logits[:, -1].float().cpu()
            for offset, job in enumerate(batch):
                row_logits = logits[offset]
                token_id = int(row_logits.argmax().item())
                yes_score = max(float(row_logits[index].item()) for index in yes_ids)
                no_score = max(float(row_logits[index].item()) for index in no_ids)
                row = {
                    "item_id": job["item_id"],
                    "group": job["group"],
                    "base_id": job["base_id"],
                    "target_index": job["target_index"],
                    "update_index": job["update_index"],
                    "rank": job["rank"],
                    "first_token_id": token_id,
                    "first_token_text_private": tokenizer.decode(
                        [token_id], skip_special_tokens=False
                    ),
                    "first_token_class": _category(
                        tokenizer, token_id, yes_ids, no_ids
                    ),
                    "yes_logit": yes_score,
                    "no_logit": no_score,
                    "s": yes_score - no_score,
                }
                _append(out_path, row)
                existing[(row["item_id"], row["target_index"], row["update_index"])] = row
            done += len(batch)
            _save(
                progress_path,
                {"phase": "first_forward", "done": done, "total": total_missing},
            )


def _sample_jobs(items, jobs):
    true_keys = {
        (item["item_id"], int(item["rule_index"]), int(item["annotated_update_index"]))
        for item in items
        if item["group"] in {"revoke", "revise"}
    }
    by_key = {
        (job["item_id"], job["target_index"], job["update_index"]): job
        for job in jobs
    }
    true_jobs = [by_key[key] for key in sorted(true_keys)]
    candidate_jobs = [
        job for job in jobs if job["group"] in {"keep", "hardneg"}
    ]
    random.Random(20261212).shuffle(candidate_jobs)
    return true_jobs, candidate_jobs[:200]


def _generate_samples(model, tokenizer, jobs, out_path, progress_path, decisions):
    existing = {
        (row["item_id"], row["target_index"], row["update_index"])
        for row in (
            [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
            if out_path.exists()
            else []
        )
    }
    by_length = defaultdict(list)
    for job in jobs:
        key = (job["item_id"], job["target_index"], job["update_index"])
        if key not in existing:
            by_length[len(job["input_ids"])].append(job)
    import torch

    total_missing = sum(len(values) for values in by_length.values())
    done = 0
    for length in sorted(by_length):
        group = by_length[length]
        for start in range(0, len(group), 16):
            batch = group[start : start + 16]
            encoded = tokenizer(
                [job["rendered"] for job in batch],
                return_tensors="pt",
                padding=False,
                add_special_tokens=False,
            )
            if encoded["input_ids"].shape[1] != length:
                raise ValueError("sample-generation batch changed sequence length")
            encoded = {key: value.to("cuda:0") for key, value in encoded.items()}
            eos = s16._eos_ids(model, tokenizer)
            with torch.inference_mode():
                output = model.generate(
                    **encoded,
                    max_new_tokens=8,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=list(eos) if eos else None,
                )
            generated = output[:, encoded["input_ids"].shape[1] :].cpu()
            for job, tokens in zip(batch, generated, strict=True):
                ids = [int(value) for value in tokens.tolist()]
                key = (job["item_id"], job["target_index"], job["update_index"])
                _append(
                    out_path,
                    {
                        "item_id": job["item_id"],
                        "group": job["group"],
                        "base_id": job["base_id"],
                        "target_index": job["target_index"],
                        "update_index": job["update_index"],
                        "j1_yes": decisions.get(key),
                        "generated_ids_private": ids,
                        "generated_text_private": tokenizer.decode(
                            ids, skip_special_tokens=True
                        ),
                    },
                )
            done += len(batch)
            _save(
                progress_path,
                {"phase": "generate", "done": done, "total": total_missing},
            )


def build_report(rows, generated, missing_true, yes_no_overlap, true_keys):
    true_rows_exact = [
        row
        for row in rows
        if (row["item_id"], row["target_index"], row["update_index"]) in true_keys
    ]
    missed = [row for row in true_rows_exact if not bool(row["j1_yes"])]
    keep = [row for row in rows if row["group"] == "keep"]
    hard = [row for row in rows if row["group"] == "hardneg"]
    first_vs_original = {
        "same": sum(
            (row["first_token_class"] == "yes") == bool(row["j1_yes"])
            for row in rows
        ),
        "n": len(rows),
    }
    return {
        "rows": len(rows),
        "generated_samples": len(generated),
        "missing_true_pairs": missing_true,
        "yes_no_token_overlap": sorted(yes_no_overlap),
        "true_update": {
            "n": len(true_rows_exact),
            "first_token_classes": dict(Counter(row["first_token_class"] for row in true_rows_exact)),
            "missed": {
                "n": len(missed),
                "first_token_classes": dict(Counter(row["first_token_class"] for row in missed)),
                "s_median": statistics.median(row["s"] for row in missed) if missed else None,
            },
            "s": _quantiles(row["s"] for row in true_rows_exact),
        },
        "keep_s": _quantiles(row["s"] for row in keep),
        "hardneg_s": _quantiles(row["s"] for row in hard),
        "first_token_yes_vs_j1": first_vs_original,
    }


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S27 recheck requires CUDA_VISIBLE_DEVICES=1")
    items, _heads = detect._load_items(args)
    profiles = {
        item["item_id"]: json.loads(
            (args.profiles / f"{item['item_id'].replace('|', '_')}.json").read_text(
                encoding="utf-8"
            )
        )
        for item in items
    }
    headset = json.loads(args.headset.read_text(encoding="utf-8"))["selected"]
    jobs, missing = _jobs(items, profiles, headset)
    decisions_list = json.loads(args.old_decisions.read_text(encoding="utf-8"))
    decisions = {
        (row["item_id"], int(row["target_index"]), int(row["update_index"])): bool(
            row["j1_yes"]
        )
        for row in decisions_list
    }
    model, tokenizer, structure = s16._load_runtime(str(args.model))
    _render(tokenizer, jobs)
    yes_ids, no_ids, overlap = _first_token_ids(tokenizer)
    if overlap:
        raise RuntimeError(
            "J1 yes/no first-token ids overlap; score s is undefined: "
            f"{sorted(overlap)}"
        )
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    first_path = args.out / "j1_recheck_private.jsonl"
    first = _load_rows(first_path)
    started = time.monotonic()
    try:
        _first_forward(
            model,
            tokenizer,
            jobs,
            first,
            first_path,
            args.out / "first_progress.json",
            yes_ids,
            no_ids,
        )
        rows = list(first.values())
        for row in rows:
            key = (row["item_id"], row["target_index"], row["update_index"])
            row["j1_yes"] = decisions.get(key)
        true_jobs, random_jobs = _sample_jobs(items, jobs)
        generated_path = args.out / "generated_responses_private.jsonl"
        _generate_samples(
            model,
            tokenizer,
            [*true_jobs, *random_jobs],
            generated_path,
            args.out / "generate_progress.json",
            decisions,
        )
        generated = [
            json.loads(line)
            for line in generated_path.read_text(encoding="utf-8").splitlines()
        ]
        tails = []
        for job in jobs[:3]:
            tails.append(
                {
                    "rendered_tail_ids_private": job["input_ids"][-40:],
                    "rendered_tail_text_private": tokenizer.decode(
                        job["input_ids"][-40:], skip_special_tokens=False
                    ),
                }
            )
        _save(args.out / "prompt_tails_private.json", tails)
        true_keys = {
            (item["item_id"], int(item["rule_index"]), int(item["annotated_update_index"]))
            for item in items
            if item["group"] in {"revoke", "revise"}
        }
        report = build_report(rows, generated, missing, overlap, true_keys)
        report["rendered_check"] = {
            "examples": 3,
            "empty_think_prefix_examples": sum(
                "think>" in row["rendered_tail_text_private"].lower()
                and row["rendered_tail_text_private"].rstrip().endswith(">")
                for row in tails
            ),
        }
        report["metadata"] = {
            "model": str(args.model),
            "code_commit": __import__("scripts.s20_common", fromlist=["code_commit"]).code_commit(),
            "structure": structure,
            "elapsed_seconds": time.monotonic() - started,
        }
        _save(args.out / "s27_j1_recheck_report.json", report)
        print(json.dumps(report, indent=2))
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--headset", type=Path, required=True)
    parser.add_argument("--old-decisions", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
