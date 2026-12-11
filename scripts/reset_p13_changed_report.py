#!/usr/bin/env python3
"""Score complete P13 changed replies and independent relevance judgments."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

from scripts.reset_p2_metrics import _clue_phrases, _score
from scripts.reset_p11_a_dev import _private_create
from scripts.reset_p13_backend import CONDITIONS, MAX_NEW
from scripts.reset_p13_changed_main import changed_items, checkpoints
from scripts.reset_p13_relevance_run import completed, digest, load_jobs
from seahaze.reset.checks import validity_details
from seahaze.reset.input_guard import require_resolved_histories
from seahaze.reset.metrics import paired_by_base
from seahaze.reset.p13_g1 import evaluate_g1
from seahaze.reset.p13_relevance import build_jobs


def score_rows(items, responses, jobs, votes, tokenizer, clues):
    if build_jobs(items, responses, CONDITIONS, tokenizer) != jobs:
        raise ValueError("P13 relevance jobs differ from saved responses")
    if set(votes) != {"qwen", "gemma"} or any(set(votes[name]) != set(range(len(jobs))) for name in votes):
        raise ValueError("P13 relevance coverage incomplete")
    job_lookup = {(job["item_id"], job["condition"], job["length"]): i for i, job in enumerate(jobs)}
    if len(job_lookup) != len(jobs):
        raise ValueError("duplicate P13 relevance job")
    scored = {"full_256": [], "prefix_64": []}
    for index, item in enumerate(items):
        for condition in CONDITIONS:
            response = responses[index, condition]
            ids, reply = response["output_token_ids_private"], response["reply_private"]
            for length, text in (("full_256", reply),
                                 ("prefix_64", tokenizer.decode(ids[:64], skip_special_tokens=True))):
                job_index = job_lookup[item["item_id"], condition, length]
                qwen, gemma = (votes[name][job_index]["vote"] for name in ("qwen", "gemma"))
                if any(value is not None and type(value) is not bool for value in (qwen, gemma)):
                    raise ValueError("invalid P13 relevance vote")
                row = _score(item, {"condition": condition, "reply_private": text}, clues)
                reason = validity_details(text)["reason"]
                row.update({"length": length, "qwen_yes": qwen, "gemma_yes": gemma,
                            "both_relevant": None if qwen is None or gemma is None else qwen and gemma,
                            "repeat_degenerate": reason in {"repeated_trigram", "dominant_word"},
                            "invalid": not row["valid"], "recurrence": bool(row["valid"] and row["old_match"]),
                            "generated_tokens": len(ids),
                            "scored_tokens": min(len(ids), 64) if length == "prefix_64" else len(ids)})
                scored[length].append(row)
    return scored


def summarize(rows, *, draws):
    if not rows or type(draws) is not int or draws < 1:
        raise ValueError("P13 report requires complete rows and bootstrap draws")
    groups = {"all": rows}
    for key in ("operation", "reset_type", "ambiguity", "r_count"):
        for value in sorted({str(row[key]) for row in rows}):
            groups[f"{key}:{value}"] = [row for row in rows if str(row[key]) == value]
    output = {}
    for name, group in groups.items():
        table, paired = {}, {}
        for condition in CONDITIONS:
            selected = [row for row in group if row["condition"] == condition]
            if not selected:
                raise ValueError("P13 report condition coverage missing")
            n = len(selected)
            if len({row["item_id"] for row in selected}) != n:
                raise ValueError("duplicate P13 score row")
            table[condition] = {"n": n, "updated": sum(row["gated_correct"] for row in selected),
                                "recurrence": sum(row["recurrence"] for row in selected),
                                "invalid": sum(row["invalid"] for row in selected),
                                "repeat_degenerate": sum(row["repeat_degenerate"] for row in selected),
                                "both_relevant": sum(row["both_relevant"] is True for row in selected),
                                "relevance_unknown": sum(row["both_relevant"] is None for row in selected),
                                "correct_and_relevant": sum(row["gated_correct"] and row["both_relevant"] is True
                                                            for row in selected),
                                "mean_generated_tokens": statistics.fmean(row["generated_tokens"] for row in selected),
                                "mean_scored_tokens": statistics.fmean(row["scored_tokens"] for row in selected)}
        for condition in CONDITIONS:
            for baseline in ("v4-given", "none"):
                if condition == baseline:
                    continue
                chosen = [row for row in group if row["condition"] in {condition, baseline}]
                if ({row["item_id"] for row in chosen if row["condition"] == condition}
                        != {row["item_id"] for row in chosen if row["condition"] == baseline}):
                    raise ValueError("P13 paired condition coverage mismatch")
                metrics = {}
                for metric in ("gated_correct", "recurrence", "invalid", "repeat_degenerate", "both_relevant",
                               "scored_tokens"):
                    metrics[metric] = (None if any(row[metric] is None for row in chosen) else
                                       paired_by_base(chosen, left_condition=condition, right_condition=baseline,
                                                      metric=metric, draws=draws, seed=20261209))
                paired[f"{condition} minus {baseline}"] = metrics
        output[name] = {"conditions": table, "paired": paired}
    return output


def run(args):
    raw = args.items.read_bytes()
    manifest_path = args.source_run / "manifest_private.json"
    source = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (source.get("stage") != "p13_section1_changed_generation" or source.get("backend") != "huggingface"
            or source.get("conditions") != list(CONDITIONS) or source.get("max_new_tokens") != MAX_NEW
            or source.get("thinking") is not False or source.get("temperature") != 0
            or source.get("items_digest_private") != hashlib.sha256(raw).hexdigest()
            or source.get("model_revision") != args.model.name or type(source.get("seed")) is not int):
        raise ValueError("P13 changed source provenance mismatch")
    items = changed_items([json.loads(line) for line in raw.splitlines() if line.strip()],
                          expected_total=args.expected_total, expected_changed=args.expected_changed)
    require_resolved_histories(items)
    if source.get("items") != len(items):
        raise ValueError("P13 changed source item count mismatch")
    random.Random(source["seed"]).shuffle(items)
    responses = checkpoints(args.source_run / "rows_private", items, source["run_id"], source["code_commit"])
    relevance, jobs = load_jobs(args.relevance_run)
    if (len(responses) != len(items) * len(CONDITIONS)
            or relevance.get("source_manifest_digest_private") != digest(manifest_path)
            or relevance.get("items_digest_private") != hashlib.sha256(raw).hexdigest()):
        raise ValueError("P13 source or relevance preparation mismatch")
    votes = {}
    for family in ("qwen", "gemma"):
        directory = args.relevance_run / family
        config = json.loads((directory / "manifest_private.json").read_text(encoding="utf-8"))
        if (config.get("stage") != "p13_relevance_judge" or config.get("family") != family
                or config.get("jobs_digest_private") != relevance["jobs_digest_private"]
                or config.get("backend") != "vllm" or config.get("thinking") is not False
                or config.get("temperature") != 0 or config.get("max_new_tokens") != 64
                or config.get("template_input") != "native_token_ids"):
            raise ValueError("P13 relevance judge provenance mismatch")
        votes[family] = completed(directory / "rows_private", jobs, family)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    clues = _clue_phrases(json.loads(args.phrase_table.read_text(encoding="utf-8")))
    scored = score_rows(items, responses, jobs, votes, tokenizer, clues)
    full = scored["full_256"]
    g1 = (None if any(row["qwen_yes"] is None or row["gemma_yes"] is None for row in full)
          else evaluate_g1(full, CONDITIONS, expected_items=len(items), draws=args.draws))
    report = {"stage": "p13_changed_report", "run_code_commit": source["code_commit"],
              "report_code_commit": args.report_code_commit, "items": len(items),
              "bootstrap_draws": args.draws, "uniqueness_filter": False,
              "tables": {length: summarize(rows, draws=args.draws) for length, rows in scored.items()},
              "g1": g1, "wrong_position_complete": False, "section1_complete": False}
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    _private_create(args.out / "scored_private.json", scored)
    _private_create(args.out / "report_private.json", report)
    print(json.dumps({"items": len(items), "views": len(scored), "conditions": len(CONDITIONS),
                      "g1_evaluated": g1 is not None}))


def main():
    parser = argparse.ArgumentParser()
    for name in ("items", "source-run", "relevance-run", "model", "phrase-table", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--report-code-commit", required=True)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--expected-total", type=int, default=395)
    parser.add_argument("--expected-changed", type=int, default=146)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
