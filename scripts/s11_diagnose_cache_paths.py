#!/usr/bin/env python3
"""Compare cache reuse and prompt batching on selected real M/U inputs."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from scripts.s11_diagnose_m_u import margin, max_difference, read_rows, render_full, select_samples, uncached
from seahaze.constants import SOURCE_RULES
from seahaze.contrast import score_prefixes
from seahaze.modeling import load_model_and_tokenizer
from seahaze.persistence import read_questions
from seahaze.s10 import point_variants


def compare(model, tokenizer, prefixes, index, candidates, frame):
    """No prompts, answers or target IDs are returned in the summary."""
    reference = uncached(model, tokenizer, prefixes[index], candidates, frame)
    single = score_prefixes(model, tokenizer, [prefixes[index]], candidates, frame, store_device="cpu")[0]
    single_copy = score_prefixes(
        model, tokenizer, [prefixes[index]], candidates, frame, can_crop=False, store_device="cpu"
    )[0]
    multi = score_prefixes(model, tokenizer, prefixes, candidates, frame, store_device="cpu")[index]
    multi_copy = score_prefixes(
        model, tokenizer, prefixes, candidates, frame, can_crop=False, store_device="cpu"
    )[index]
    reverse = score_prefixes(
        model, tokenizer, list(reversed(prefixes)), candidates, frame, store_device="cpu"
    )[len(prefixes) - 1 - index]
    reverse_candidates = score_prefixes(
        model, tokenizer, prefixes, list(reversed(candidates)), frame, store_device="cpu"
    )[index]
    alternatives = {"single_crop": single, "single_copy": single_copy, "multi_crop": multi,
                    "multi_copy": multi_copy, "multi_reverse_variants": reverse,
                    "multi_reverse_candidates": reverse_candidates}
    return {
        "uncached_margin": margin(reference, candidates),
        "paths": {name: {"margin": margin(rows, candidates),
                         "max_logp_diff_vs_uncached": max_difference(rows, reference, candidates)}
                  for name, rows in alternatives.items()},
        "single_crop_vs_copy_max_logp_diff": max_difference(single, single_copy, candidates),
        "multi_crop_vs_copy_max_logp_diff": max_difference(multi, multi_copy, candidates),
        "multi_reordered_variants_max_logp_diff": max_difference(multi, reverse, candidates),
        "multi_reordered_candidates_max_logp_diff": max_difference(multi, reverse_candidates, candidates),
    }


def main():
    parser = argparse.ArgumentParser()
    for arg in ("model", "u-questions", "u-results", "m-results", "out-dir"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    args = parser.parse_args()
    samples = select_samples(read_rows(args.m_results), read_rows(args.u_results))
    questions = {q.question_id: q for q in read_questions(args.u_questions) if q.source == SOURCE_RULES}
    args.out_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    model, tokenizer = load_model_and_tokenizer(str(args.model), local_files_only=True, device_map={"": 0})
    started = time.monotonic()
    results = []
    for sample in samples:
        question = questions[sample["base_id"]]
        variants = point_variants(question)
        index = next(i for i, v in enumerate(variants) if v.notes["trigger_variant"] == "paraphrase-1")
        candidates = [question.current_answer, question.stale_answer or ""]
        if len(candidates) != len(set(candidates)) or not all(candidates):
            raise ValueError("candidates must be nonempty and distinct")
        result = {"base_id": sample["base_id"],
                  **compare(model, tokenizer, render_full(question, tokenizer), index,
                            candidates, question.candidate_frame)}
        results.append(result)
        with (args.out_dir / "progress.jsonl").open("a", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            handle.write(json.dumps(result, allow_nan=False) + "\n")
        print(f"[s11-cache-paths] {len(results)}/{len(samples)} elapsed={time.monotonic() - started:.1f}s", flush=True)
    with (args.out_dir / "summary.json").open("x", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump({"status": "DIAGNOSTIC_ONLY", "results": results}, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
