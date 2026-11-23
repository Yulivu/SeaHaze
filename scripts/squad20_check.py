#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from patchkv_equivalence import squad_references

from seahaze.constants import PATCHKV_LAMBDA0
from seahaze.modeling import load_model_and_tokenizer, model_device, seed_everything
from seahaze.patching import Patcher, fit_reference_patch
from seahaze.scoring import score_candidates
from seahaze.text import write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--squad-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    seed_everything(20261122)
    model, tokenizer = load_model_and_tokenizer(args.model)
    references = squad_references(
        args.limit,
        tokenizer,
        squad_path=args.squad_path,
    )
    rows = []
    with Patcher(model) as patcher:
        for index, reference in enumerate(references):
            base = score_candidates(
                model,
                tokenizer,
                reference.student_messages,
                [reference.suffix_text],
                "{c}",
            )[0]
            patch_result = fit_reference_patch(
                model,
                tokenizer,
                patcher,
                [reference],
                method="no_prior",
                lambda0=PATCHKV_LAMBDA0,
            )
            patched = score_candidates(
                model,
                tokenizer,
                reference.student_messages,
                [reference.suffix_text],
                "{c}",
            )[0]
            rows.append(
                {
                    "index": index,
                    "base_logprob": base.sum_logprob,
                    "patched_logprob": patched.sum_logprob,
                    "delta": patched.sum_logprob - base.sum_logprob,
                    "patch_seconds": patch_result.elapsed_seconds,
                    "patch_bytes": patcher.bytes_used(),
                    "gpu_device": str(model_device(model)),
                }
            )
            patcher.clear()
    write_json(
        args.output,
        {
            "limit": args.limit,
            "model": args.model,
            "rows": rows,
            "mean_delta": sum(row["delta"] for row in rows) / max(1, len(rows)),
        },
    )
    print(json.dumps({"n": len(rows), "mean_delta": sum(row["delta"] for row in rows) / max(1, len(rows))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
