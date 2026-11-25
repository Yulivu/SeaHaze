#!/usr/bin/env python3
"""Validate a completed independent U-rules run before its CPU analysis.

Only numerical checks and aggregate counts are reported; input text is not printed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import stat
from collections import Counter
from pathlib import Path

import torch

from scripts.s11_smoke_gate import EXPECTED
from seahaze.constants import SOURCE_RULES
from seahaze.contrast import config_names
from seahaze.persistence import read_questions

VARIANTS = ("original", "paraphrase-1", "paraphrase-2", "paraphrase-3")
CONTEXTS = EXPECTED | {"recall"}


def finite(value: object) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, list):
        return all(finite(item) for item in value)
    return True


def restricted(path: Path) -> None:
    if stat.S_IMODE(path.stat().st_mode) & 0o077:
        raise ValueError("archive permissions allow access by other users")


def load_archive(path: Path) -> dict:
    restricted(path)
    with path.open("rb") as handle:
        saved = torch.load(handle, map_location="cpu", weights_only=True)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return saved


def validate(run: Path, expected: list[str], effective: set[str], *, fresh_count: int = 5) -> dict:
    raw = (run / "rules.jsonl").read_bytes()
    if not raw or not raw.endswith(b"\n"):
        raise ValueError("rules output is missing or has an incomplete final line")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = [row["info"]["base_id"] for row in rows]
    if ids != expected or len(ids) != len(set(ids)) or len(ids) < fresh_count:
        raise ValueError("rules output IDs or order do not match the complete question set")
    if not effective or not effective <= set(ids):
        raise ValueError("stage-A effective ID set missing or not covered")

    sign_counts: Counter[str] = Counter()
    max_diff = 0.0
    archive_count = 0
    for index, row in enumerate(rows):
        if not finite(row):
            raise ValueError("non-finite numerical value in rules output")
        info, points = row["info"], row["points"]
        if (info.get("score_mode") != "independent" or info.get("score_profile") != "all"
                or info.get("selfchecks_1_2") != "PASS" or info.get("has_recall") is not True):
            raise ValueError("independent scoring, complete controls or self-checks 1/2 missing")
        if tuple(point.get("variant") for point in points) != VARIANTS:
            raise ValueError("missing or reordered rule variants")
        if any(point.get("base_id") != ids[index] or point.get("source") != SOURCE_RULES
               or point.get("arrangement") != info.get("arrangement") for point in points):
            raise ValueError("point metadata does not match its base")
        for point in points:
            scores = point["scores"]
            if not set(config_names()) <= scores.keys():
                raise ValueError("missing scoring configuration")
            for pair in scores.values():
                if len(pair) != 2 or any(not math.isfinite(float(item)) for item in pair):
                    raise ValueError("invalid candidate scores")

        archive = info["row_archive"]
        status, delta = archive["selfcheck3"], archive["selfcheck3_max_abs"]
        if index < fresh_count:
            if status != "PASS" or delta is None or not 0 <= float(delta) < 1e-2:
                raise ValueError("fresh-forward self-check 3 missing or failed")
            max_diff = max(max_diff, float(delta))
        elif status != "NOT_SELECTED":
            raise ValueError("unexpected fresh-forward selection metadata")
        names = archive["contexts"]
        aliases = info["aliases"]
        if (len(set(names)) != len(names) or set(names) & set(aliases)
                or set(names) | set(aliases) != CONTEXTS
                or any(target != "full" for target in aliases.values())):
            raise ValueError("context archive and aliases do not cover the required controls")
        folder_name = archive["directory"]
        if not re.fullmatch(r"[0-9a-f]{64}", folder_name):
            raise ValueError("invalid private archive directory")
        directory = run / "full_vocab_rows" / folder_name
        restricted(directory)
        if {item.stem for item in directory.glob("*.pt")} != set(names):
            raise ValueError("archive files do not match result metadata")
        baseline_targets: list[list[int]] | None = None
        # Process full first, so candidate IDs can be checked across contexts.
        for name in sorted(names, key=lambda item: (item != "full", item)):
            saved = load_archive(directory / f"{name}.pt")
            variants = saved["variants"]
            if saved["context"] != name or len(variants) != (1 if name == "first_visible" else 4):
                raise ValueError("archive context or variant count mismatch")
            flat_targets = []
            values = []
            for pair in variants:
                if len(pair) != 2:
                    raise ValueError("archive candidate count mismatch")
                scores = []
                for candidate in pair:
                    tensor, targets = candidate["log_softmax"], candidate["targets"]
                    if (tensor.dtype != torch.float32 or tensor.ndim != 2 or tensor.shape[0] != len(targets)
                            or not targets or not torch.isfinite(tensor).all()
                            or any(not isinstance(t, int) or not 0 <= t < tensor.shape[1] for t in targets)):
                        raise ValueError("invalid saved tensor or target")
                    scores.append(float(tensor.gather(1, torch.tensor(targets)[:, None]).sum()))
                    flat_targets.append(targets)
                values.append(scores)
            if name == "full":
                baseline_targets = flat_targets
            elif name != "first_visible" and flat_targets != baseline_targets:
                raise ValueError("candidate token IDs differ across contexts")
            if name == "first_visible":
                if abs(values[0][0] - values[0][1] - float(info["rule_visible_margin"])) >= 1e-3:
                    raise ValueError("first-session score differs from archived rows")
            else:
                key = "full" if name == "full" else f"ctx|{name}"
                for point, pair in zip(points, values, strict=True):
                    if key not in point["scores"] or any(
                        abs(a - b) >= 1e-3 for a, b in zip(pair, point["scores"][key], strict=True)
                    ):
                        raise ValueError("direct context score differs from archived rows")
            archive_count += 1
        for name in aliases:
            for point in points:
                if point["scores"].get(f"ctx|{name}") != point["scores"]["full"]:
                    raise ValueError("alias score differs from full")

        if ids[index] in effective:
            arrangement = info["arrangement"]
            if arrangement not in ("hold", "modify", "withdraw") or float(info["rule_visible_margin"]) <= 0:
                raise ValueError("effective-question first-session sign self-check 4 failed")
            sign_counts[arrangement] += 1
    if any(sign_counts[name] == 0 for name in ("hold", "modify", "withdraw")):
        raise ValueError("effective-question sign check is missing an arrangement")
    return {"status": "PASS", "bases": len(rows), "effective_bases": len(effective),
            "archive_contexts": archive_count, "fresh_checked_bases": fresh_count,
            "fresh_max_abs": max_diff, "sign_check_by_arrangement": dict(sign_counts)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--stage-a-summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    questions = [q.question_id for q in read_questions(args.questions) if q.source == SOURCE_RULES]
    if len(questions) != 60:
        raise ValueError("expected exactly 60 rule questions")
    summary = json.loads(args.stage_a_summary.read_text(encoding="utf-8"))
    effective = set(summary["sources"][SOURCE_RULES]["effective_ids"])
    result = validate(args.run, questions, effective)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, allow_nan=False, indent=2)
        handle.write("\n")
    print("[s11-rules-gate] PASS " + json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
