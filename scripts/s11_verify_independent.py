#!/usr/bin/env python3
"""Check independent scoring on actual U/M pairs and saved diagnostic rows."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from scripts.s11_diagnose_m_u import max_difference, read_rows, render_full, select_samples
from seahaze.constants import SOURCE_RULES
from seahaze.contrast import Rows, score_prefixes_independent
from seahaze.modeling import load_model_and_tokenizer
from seahaze.persistence import read_questions
from seahaze.s10 import point_variants


def main():
    parser = argparse.ArgumentParser()
    for name in ("model", "u-questions", "m-questions", "u-results", "m-results", "prior-diagnostic", "out-dir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    samples = select_samples(read_rows(args.m_results), read_rows(args.u_results))
    u = {q.question_id: q for q in read_questions(args.u_questions) if q.source == SOURCE_RULES}
    m = {q.question_id: q for q in read_questions(args.m_questions) if q.source == SOURCE_RULES}
    args.out_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    model, tokenizer = load_model_and_tokenizer(str(args.model), local_files_only=True, device_map={"": 0})
    results = []
    start = time.monotonic()
    for index, sample in enumerate(samples):
        uq, mq = u[sample["base_id"]], m[sample["m_id"]]
        variants = point_variants(uq)
        vi = next(i for i, v in enumerate(variants) if v.notes["trigger_variant"] == "paraphrase-1")
        up, mp = render_full(uq, tokenizer), render_full(mq, tokenizer)
        candidates = [uq.current_answer, uq.stale_answer or ""]
        if len(up) != 4 or len(mp) != 1 or up[vi] != mp[0] or uq.candidate_frame != mq.candidate_frame:
            raise ValueError("M/U diagnostic prompts differ")
        if candidates != [mq.current_answer, mq.stale_answer or ""]:
            raise ValueError("M/U diagnostic candidates differ")
        multi = score_prefixes_independent(
            model, tokenizer, up, candidates, uq.candidate_frame, store_device="cpu"
        )[vi]
        single = score_prefixes_independent(
            model, tokenizer, mp, candidates, mq.candidate_frame, store_device="cpu"
        )[0]
        with (args.prior_diagnostic / f"point-{index + 1:02d}.pt").open("rb") as handle:
            saved = torch.load(handle, map_location="cpu", weights_only=True)
        prior = Rows({c: saved[f"candidate_{i}"]["log_softmax"] for i, c in enumerate(candidates)},
                     {c: saved[f"candidate_{i}"]["targets"] for i, c in enumerate(candidates)})
        a, b = max_difference(multi, single, candidates), max_difference(single, prior, candidates)
        result = {"base_id": sample["base_id"], "multi_vs_single_max": a,
                  "single_vs_prior_saved_uncached_max": b, "pass": a < 1e-2 and b < 1e-2}
        results.append(result)
        with (args.out_dir / "progress.jsonl").open("a", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            handle.write(json.dumps(result, allow_nan=False) + "\n")
        print(f"[s11-independent] {len(results)}/5 pass={result['pass']} "
              f"elapsed={time.monotonic() - start:.1f}s", flush=True)
        if not result["pass"]:
            raise RuntimeError("independent scoring equivalence failed")
    with (args.out_dir / "summary.json").open("x", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump({"status": "DIAGNOSTIC_ONLY", "all_pass": all(r["pass"] for r in results),
                   "results": results}, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
