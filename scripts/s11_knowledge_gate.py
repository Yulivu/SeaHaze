#!/usr/bin/env python3
"""Validate independent knowledge-update archives before U2 analysis."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import torch

from scripts.s10_run import stage_a_effective_questions
from scripts.s11_rules_gate import finite, load_archive, restricted
from seahaze.contrast import config_names
from seahaze.persistence import read_questions
from seahaze.s10 import SOURCE_ALIASES

CONTEXTS = {"full", "none", "old", "new", "noupd_ideal", "noold_ideal", "noupd_det", "noold_det",
            "hint", "mark_ideal", "mark_det", "recall"}
HISTORIES = {"lme_oracle": "oracle", "lme_distractor": "s_with_short_distractors"}


def validate(run: Path, source: str, expected: list[str], fresh_count: int = 5) -> dict:
    raw = (run / f"{source}.jsonl").read_bytes()
    if not raw or not raw.endswith(b"\n"):
        raise ValueError("knowledge output missing or incomplete")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = [row["info"]["base_id"] for row in rows]
    if ids != expected or len(ids) != len(set(ids)) or len(ids) < fresh_count:
        raise ValueError("knowledge IDs do not match expected complete output")
    count = 0
    maximum_difference = 0.0
    for index, row in enumerate(rows):
        info, points = row["info"], row["points"]
        if (not finite(row) or info.get("source") != SOURCE_ALIASES[source]
                or info.get("score_mode") != "independent" or info.get("score_profile") != "all"
                or info.get("selfchecks_1_2") != "PASS" or info.get("has_recall") is not True
                or len(points) != 1):
            raise ValueError("invalid independent knowledge scoring metadata")
        point = points[0]
        if (point.get("base_id") != ids[index] or point.get("source") != SOURCE_ALIASES[source]
                or point.get("variant") != "original" or point.get("history") != HISTORIES[source]):
            raise ValueError("knowledge point metadata mismatch")
        scores = point["scores"]
        if not set(config_names()) <= scores.keys():
            raise ValueError("knowledge scoring configurations incomplete")
        for pair in scores.values():
            if len(pair) != 2 or any(not math.isfinite(float(value)) for value in pair):
                raise ValueError("invalid knowledge scores")
        archive = info["row_archive"]
        if index < fresh_count:
            delta = archive["selfcheck3_max_abs"]
            if archive["selfcheck3"] != "PASS" or delta is None or not 0 <= float(delta) < 1e-2:
                raise ValueError("knowledge fresh-forward self-check missing or failed")
            maximum_difference = max(maximum_difference, float(delta))
        elif archive["selfcheck3"] != "NOT_SELECTED":
            raise ValueError("unexpected fresh-forward selection")
        names, aliases = archive["contexts"], info["aliases"]
        if (len(set(names)) != len(names) or set(names) & set(aliases)
                or set(names) | set(aliases) != CONTEXTS or any(v != "full" for v in aliases.values())):
            raise ValueError("knowledge contexts or aliases incomplete")
        folder = archive["directory"]
        if not re.fullmatch(r"[0-9a-f]{64}", folder):
            raise ValueError("invalid private archive directory")
        directory = run / "full_vocab_rows" / folder
        restricted(directory)
        if {item.stem for item in directory.glob("*.pt")} != set(names):
            raise ValueError("knowledge archive files differ from metadata")
        targets_full = None
        for name in sorted(names, key=lambda item: (item != "full", item)):
            saved = load_archive(directory / f"{name}.pt")
            if saved["context"] != name or len(saved["variants"]) != 1 or len(saved["variants"][0]) != 2:
                raise ValueError("knowledge archive shape mismatch")
            values, targets_pair = [], []
            for candidate in saved["variants"][0]:
                tensor, targets = candidate["log_softmax"], candidate["targets"]
                if (tensor.dtype != torch.float32 or tensor.ndim != 2 or tensor.shape[0] != len(targets)
                        or not targets or not torch.isfinite(tensor).all()
                        or any(not isinstance(t, int) or not 0 <= t < tensor.shape[1] for t in targets)):
                    raise ValueError("invalid knowledge saved tensor or targets")
                values.append(float(tensor.gather(1, torch.tensor(targets)[:, None]).sum()))
                targets_pair.append(targets)
            if name == "full":
                targets_full = targets_pair
            elif targets_pair != targets_full:
                raise ValueError("knowledge candidate IDs differ across contexts")
            key = "full" if name == "full" else f"ctx|{name}"
            if key not in scores or any(abs(a - b) >= 1e-3 for a, b in zip(values, scores[key], strict=True)):
                raise ValueError("knowledge direct score differs from saved rows")
            count += 1
        if any(scores.get(f"ctx|{name}") != scores["full"] for name in aliases):
            raise ValueError("knowledge alias score differs from full")
    return {"status": "PASS", "source": source, "bases": len(rows), "archive_contexts": count,
            "fresh_checked_bases": fresh_count, "fresh_max_abs": maximum_difference,
            "rule_sign_check": "NOT_APPLICABLE", "controls": "hint_mark_recall"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source", choices=sorted(HISTORIES), required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--stage-a-summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="allow a one-base smoke test")
    args = parser.parse_args()
    source = SOURCE_ALIASES[args.source]
    questions = [q for q in read_questions(args.questions) if q.source == source]
    summary = json.loads(args.stage_a_summary.read_text(encoding="utf-8"))
    expected = [q.question_id for q in stage_a_effective_questions(questions, source, summary)]
    if args.limit is not None:
        if args.limit != 1:
            raise ValueError("only a one-base smoke may limit the gate")
        expected = expected[:1]
    result = validate(args.run, args.source, expected, fresh_count=min(5, len(expected)))
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, allow_nan=False, indent=2)
        handle.write("\n")
    print("[s11-knowledge-gate] PASS " + json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
