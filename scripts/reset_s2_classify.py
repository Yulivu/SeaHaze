#!/usr/bin/env python3
"""Classify mined ReSet candidates with one local vLLM model."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from seahaze.reset.mining import aggregate_classifications, parse_classification, recommend_type_weights
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider
from seahaze.reset.types import Ambiguity, ClassificationRecord


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    jobs = _read_jsonl(args.candidates)
    provider = VLLMTextProvider(
        LocalRuntimeConfig(
            model_path=str(args.model),
            tokenizer_path=str(args.tokenizer) if args.tokenizer else None,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            chat_template_kwargs={"enable_thinking": False},
        )
    )
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    chunks_dir = args.out / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    records = []
    failures = []
    chunks = [jobs[index : index + args.chunk_size] for index in range(0, len(jobs), args.chunk_size)]
    for chunk_index, chunk in enumerate(chunks):
        chunk_path = chunks_dir / f"chunk-{chunk_index:04d}.jsonl"
        if chunk_path.exists():
            for line in chunk_path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row["error_type"] is not None:
                    failures.append(row)
                else:
                    values = row["record"]
                    records.append(
                        ClassificationRecord(
                            item_id=values["item_id"],
                            base_id=values["base_id"],
                            category=values["category"],
                            subtype=values.get("subtype"),
                            change_kind=values.get("change_kind"),
                            ambiguity=Ambiguity(values["ambiguity"]) if values.get("ambiguity") else None,
                            summary_synthetic=values.get("summary_synthetic"),
                            previous_setting_position=values.get("previous_setting_position"),
                            current_message_position=values.get("current_message_position"),
                        )
                    )
            continue
        results = provider.generate(chunk, max_new_tokens=args.max_new_tokens, seed=args.seed + chunk_index)
        chunk_rows = []
        for job, result in zip(chunk, results, strict=True):
            try:
                record = parse_classification(
                    result.text,
                    item_id=str(job["item_id"]),
                    base_id=str(job["base_id"]),
                    current_message_position=int(job["message_index"]),
                )
                row = {
                    "record": {
                        **record.__dict__,
                        "ambiguity": record.ambiguity.value if record.ambiguity else None,
                    },
                    "error_type": None,
                    "raw_output_private": result.text,
                }
                records.append(record)
            except Exception as error:
                row = {
                    "record": None,
                    "item_id": job["item_id"],
                    "error_type": type(error).__name__,
                    "raw_output_private": result.text,
                }
                failures.append(row)
            chunk_rows.append(row)
        with chunk_path.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in chunk_rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        progress = {
            "phase": "s2_classify",
            "chunk": chunk_index + 1,
            "chunks": len(chunks),
            "records": len(records),
            "failures": len(failures),
        }
        print(json.dumps(progress), flush=True)
    classified_path = args.out / "s2_classified_private.jsonl"
    with classified_path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for record in records:
            row = {
                **record.__dict__,
                "ambiguity": record.ambiguity.value if record.ambiguity else None,
            }
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    aggregate = aggregate_classifications(records)
    aggregate["failures"] = len(failures)
    aggregate["type_weights"] = recommend_type_weights(aggregate["a_subtypes"])
    (args.out / "s2_classification_metrics.json").write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: aggregate[key] for key in ("candidates", "category_counts", "failures")}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
