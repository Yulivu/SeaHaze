#!/usr/bin/env python3
"""Merge the two private judge streams without declaring the pilot complete."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from scripts.reset_fresh_generate_stage import private_write
from scripts.reset_fresh_judge_stream import read_ready_batch


def merge(generation, qwen_dir, gemma_dir):
    gen_summary = json.loads((generation / "summary_private.json").read_bytes())
    summaries = [json.loads((path / "summary_private.json").read_bytes()) for path in (qwen_dir, gemma_dir)]
    if (gen_summary.get("stage") != "updates_only" or any(summary.get("complete") is not True
            or summary.get("family") != family for summary, family in zip(summaries, ("qwen", "gemma"), strict=True))):
        raise ValueError("fresh generation or judge phase incomplete")
    batches = summaries[0].get("batches")
    if type(batches) is not int or batches < 1 or summaries[1].get("batches") != batches:
        raise ValueError("fresh judge batch counts differ")
    counts, entries, item_ids, model_paths = Counter(), [], set(), set()
    for index in range(batches):
        ready = read_ready_batch(generation, index)
        if ready is None:
            raise ValueError("fresh generation batch missing")
        jobs, _, intent_hash, result_hash = ready
        intent_path = generation / f"batch_{index:03d}_intent_private.json"
        result_path = generation / f"batch_{index:03d}_results_private.json"
        if hashlib.sha256(intent_path.read_bytes()).hexdigest() != intent_hash:
            raise ValueError("fresh generation intent changed")
        candidates = json.loads(intent_path.read_bytes())["candidates"]
        results = json.loads(result_path.read_bytes())["event_results"]
        bundles = []
        for family, directory in (("qwen", qwen_dir), ("gemma", gemma_dir)):
            bundle = json.loads((directory / f"batch_{index:03d}_votes_private.json").read_bytes())
            if (bundle.get("family") != family or bundle.get("thinking_disabled") is not True
                    or bundle.get("intent_digest_private") != intent_hash
                    or bundle.get("results_digest_private") != result_hash
                    or not isinstance(bundle.get("model_path_private"), str)
                    or family not in bundle["model_path_private"].casefold()
                    or set(bundle.get("votes_private", {})) != {job["item_id"] for job in jobs}):
                raise ValueError("fresh judge provenance or vote coverage invalid")
            model_paths.add(bundle["model_path_private"])
            bundles.append(bundle["votes_private"])
        for candidate in candidates:
            assignment, events = candidate["assignment"], candidate["events"]
            item = assignment["pilot_index"]
            if item in item_ids:
                raise ValueError("duplicate fresh pilot assignment")
            item_ids.add(item)
            changed = [event for event in events if event["operation"] in {"revoke", "revise", "mention"}]
            if any(results[event["setting_id"]].get("success") is not True for event in changed):
                category = "generation_rejected"
            else:
                categories = []
                for event in changed:
                    left, right = (bundle[event["setting_id"]] for bundle in bundles)
                    wanted = event["operation"] != "mention"
                    if type(left) is not bool or type(right) is not bool:
                        categories.append("judge_invalid")
                    elif left != right:
                        categories.append("judge_disagreed")
                    elif left != wanted:
                        categories.append("judge_both_wrong")
                category = categories[0] if categories else "semantic_pass_only"
            counts[category] += 1
            entries.append({"assignment": assignment, "batch_index": index, "category": category})
    if (len(item_ids) != gen_summary.get("items_attempted") or len(model_paths) != 2
            or summaries[0].get("jobs") != summaries[1].get("jobs")):
        raise ValueError("fresh pilot merged coverage invalid")
    return {"stage": "semantic_merge_only", "items": len(entries), "categories": dict(counts),
            "judge_events_per_model": summaries[0]["jobs"], "entries_private": entries}


def main():
    parser = argparse.ArgumentParser()
    for name in ("generation", "qwen-dir", "gemma-dir", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = merge(args.generation, args.qwen_dir, args.gemma_dir)
    private_write(args.out, result)
    print(json.dumps({key: result[key] for key in ("stage", "items", "categories", "judge_events_per_model")}))


if __name__ == "__main__":
    main()
