"""Aggregate the paired dev3 eight-condition comparison and dual relevance."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from scripts import reset_dev3_given_backend as given
from scripts import reset_p13_changed_main as changed
from scripts import reset_p13_changed_report as report
from scripts import reset_p13_relevance_run as relevance
from scripts.reset_p2_metrics import _clue_phrases


def aggregate(scored):
    output = {}
    for length, rows in scored.items():
        table = {}
        for condition in given.CONDITIONS:
            counts = Counter()
            for row in rows:
                if row["condition"] != condition:
                    continue
                counts["items"] += 1
                counts["correct"] += bool(row["gated_correct"])
                counts["invalid"] += bool(row["invalid"])
                counts["both_relevant"] += row["both_relevant"] is True
                counts["relevance_unknown"] += row["both_relevant"] is None
                counts["correct_and_relevant"] += bool(row["gated_correct"] and row["both_relevant"] is True)
            table[condition] = dict(counts)
        output[length] = table
    return output


def collect(*, given_root, relevance_root, model, phrase_table):
    from transformers import AutoTokenizer

    changed.CONDITIONS = given.CONDITIONS
    report.CONDITIONS = given.CONDITIONS
    source = json.loads((given_root / "run" / "manifest_private.json").read_bytes())
    items = [json.loads(line) for line in (given_root / "eligible_items_private.jsonl").read_bytes().splitlines()]
    random.Random(source["seed"]).shuffle(items)
    rows = changed.checkpoints(given_root / "run" / "rows_private", items, source["run_id"], source["code_commit"])
    manifest, jobs = relevance.load_jobs(relevance_root)
    if (source.get("conditions") != list(given.CONDITIONS) or source.get("items") != len(items)
            or len(rows) != len(items) * len(given.CONDITIONS)):
        raise ValueError("given-position output incomplete")
    votes = {}
    for family in ("qwen", "gemma"):
        config = json.loads((relevance_root / family / "manifest_private.json").read_bytes())
        if config.get("family") != family or config.get("jobs_digest_private") != manifest["jobs_digest_private"]:
            raise ValueError("relevance provenance mismatch")
        votes[family] = relevance.completed(relevance_root / family / "rows_private", jobs, family)
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    clues = _clue_phrases(json.loads(Path(phrase_table).read_bytes()))
    scored = report.score_rows(items, rows, jobs, votes, tokenizer, clues)
    return {"stage": "dev3_given_relevance_report", "items": len(items),
            "distinct_sources": len({item["base_id"] for item in items}), "conditions": aggregate(scored),
            "head_calibration": "three_fixed_synthetic_dialogues_not_dev_or_sealed",
            "quota_complete": False, "uniqueness": "unknown", "sample_review_required_for_conclusions": True}
