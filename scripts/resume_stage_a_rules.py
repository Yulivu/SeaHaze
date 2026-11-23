#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from seahaze.modeling import load_model_and_tokenizer, seed_everything
from seahaze.persistence import read_questions
from seahaze.provenance import run_metadata, write_stage_note
from seahaze.stages import _rules_stage_a_rows, summarize_stage_a_rows
from seahaze.text import write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--refusal-check", type=Path, required=True)
    args = parser.parse_args()
    seed_everything(20261122)
    questions = read_questions(args.prepared)
    rows = list(csv.DictReader((args.run_dir / "stage_a_scores.csv").open(encoding="utf-8", newline="")))
    for row in rows:
        for key in ("current_sum", "stale_sum", "margin"):
            row[key] = float(row[key])
        row["stale_biased"] = row["stale_biased"] == "True"
        row["dropped_sessions"] = int(row["dropped_sessions"])
        row["input_tokens"] = int(row["input_tokens"])
        row["current_tokens"] = int(row["current_tokens"])
        row["stale_tokens"] = int(row["stale_tokens"])
    model, tokenizer = load_model_and_tokenizer(args.model)
    metadata = run_metadata(model, tokenizer, model_id=args.model)
    for question in questions:
        if question.source == "ritual_rules":
            rows.extend(
                _rules_stage_a_rows(
                    model,
                    tokenizer,
                    question,
                    commit=metadata["commit"],
                )
            )
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with (args.run_dir / "stage_a_scores.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    refusal = json.loads(args.refusal_check.read_text(encoding="utf-8"))
    summary = summarize_stage_a_rows(
        rows,
        questions,
        metadata=metadata,
        refusal_check=refusal,
        preparation_path=args.prepared.with_suffix(".preparation.json"),
    )
    summary["resume_note"] = {
        "nonrule_rows_from_commit": "70491fd8d70d44d5e9ee1fdc52b435ac18d8e4d2",
        "rules_rows_from_commit": metadata["commit"],
        "reason": "CSV schema failure after all non-rule scores completed",
    }
    write_json(args.run_dir / "stage_a_summary.json", summary)
    write_stage_note(args.run_dir, "a", summary, metadata)
    print(json.dumps(summary["decision"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
