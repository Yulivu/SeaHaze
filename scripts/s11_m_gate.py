#!/usr/bin/env python3
"""Gate independent, reduced-scope M archives and the full matched M/U self-check."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import torch

from scripts.s10_analyze_m import PATTERN, validate_questions
from scripts.s11_rules_gate import finite, load_archive, restricted
from seahaze.constants import SOURCE_RULES
from seahaze.contrast import config_names

CONTEXTS = {"full", "none", "old", "new", "noupd_ideal", "noold_ideal", "noupd_det", "noold_det",
            "first", "first_visible"}


def rows(path: Path) -> list[dict]:
    raw = path.read_bytes()
    if not raw or not raw.endswith(b"\n"):
        raise ValueError("missing or incomplete JSONL")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def directory(root: Path, base: str, metadata: dict) -> Path:
    name = hashlib.sha256(base.encode("utf-8")).hexdigest()
    if metadata["directory"] != name:
        raise ValueError("archive directory does not match base ID")
    path = root / "full_vocab_rows" / name
    restricted(path)
    return path


def read_pair(saved: dict, name: str, variants: int, variant: int = 0) -> tuple[list[float], list]:
    items = saved["variants"]
    if saved["context"] != name or len(items) != variants or len(items[variant]) != 2:
        raise ValueError("M archive context or shape mismatch")
    values = []
    for candidate in items[variant]:
        tensor, targets = candidate["log_softmax"], candidate["targets"]
        if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32 or tensor.ndim != 2
                or tensor.shape[0] != len(targets) or not targets or not torch.isfinite(tensor).all()
                or any(not isinstance(t, int) or not 0 <= t < tensor.shape[1] for t in targets)):
            raise ValueError("invalid M archived tensor or targets")
        values.append(float(tensor.gather(1, torch.tensor(targets)[:, None]).sum()))
    return values, items[variant]


def reduced_design(all_questions: list[dict]) -> list[dict]:
    validate_questions(all_questions)
    questions = [q for q in all_questions if q["notes"]["m_k"] in (0, 6)]
    cells: dict[str, set[tuple[int, int]]] = defaultdict(set)
    arrangements = {}
    counts = Counter()
    for question in questions:
        match = PATTERN.fullmatch(question["question_id"])
        base, k, position = match.group(1), int(match.group(2)), int(match.group(3))
        arrangement = question["notes"]["arrangement"]
        if (question.get("source") != SOURCE_RULES or arrangement not in ("modify", "withdraw")
                or base in arrangements and arrangements[base] != arrangement):
            raise ValueError("invalid reduced M base metadata")
        arrangements[base] = arrangement
        cells[base].add((k, position))
        counts[(arrangement, k, position)] += 1
    required = {(k, position) for k in (0, 6) for position in (1, 2, 3)}
    if (len(questions) != 240 or len(cells) != 40 or any(cell != required for cell in cells.values())
            or len(counts) != 12 or any(count != 20 for count in counts.values())):
        raise ValueError("incomplete reduced M design")
    return questions


def validate(run: Path, u_run: Path, expected: list[str], effective: set[str], *, fresh_count: int = 5) -> dict:
    m_rows, u_rows = rows(run / "rules.jsonl"), rows(u_run / "rules.jsonl")
    identifiers = [row["info"]["base_id"] for row in m_rows]
    if identifiers != expected or len(set(identifiers)) != len(expected) or len(expected) < fresh_count:
        raise ValueError("M output is incomplete, reordered or duplicated")
    u = {row["info"]["base_id"]: row for row in u_rows}
    if len(u) != len(u_rows):
        raise ValueError("duplicate U bases")
    archives = 0
    matches = 0
    sign_checks = 0
    maximum_fresh = 0.0
    maximum_m_u_row = 0.0
    maximum_m_u_margin = 0.0
    labels_flipped = 0
    for index, row in enumerate(m_rows):
        identifier = identifiers[index]
        match = PATTERN.fullmatch(identifier)
        if not match or not finite(row):
            raise ValueError("invalid or non-finite M record")
        base, k, position = match.group(1), int(match.group(2)), int(match.group(3))
        info, points = row["info"], row["points"]
        if (info.get("source") != SOURCE_RULES or info.get("score_mode") != "independent"
                or info.get("score_profile") != "all" or info.get("selfchecks_1_2") != "PASS"
                or info.get("has_recall") is not False or len(points) != 1
                or len(info.get("ideal_upd", [])) != 1 or info["ideal_upd"][0][0] != position):
            raise ValueError("M metadata or self-checks are incomplete")
        point = points[0]
        if (point.get("base_id") != identifier or point.get("source") != SOURCE_RULES
                or point.get("variant") != "paraphrase-1" or point.get("arrangement") != info.get("arrangement")):
            raise ValueError("M point metadata mismatch")
        scores = point["scores"]
        if not set(config_names()) <= scores.keys():
            raise ValueError("M scoring configurations incomplete")
        if any(len(pair) != 2 or any(not math.isfinite(float(v)) for v in pair) for pair in scores.values()):
            raise ValueError("invalid M score pair")
        archive = info["row_archive"]
        if index < fresh_count:
            delta = archive["selfcheck3_max_abs"]
            if archive["selfcheck3"] != "PASS" or delta is None or not 0 <= float(delta) < 1e-2:
                raise ValueError("M fresh-forward self-check failed")
            maximum_fresh = max(maximum_fresh, float(delta))
        elif archive["selfcheck3"] != "NOT_SELECTED":
            raise ValueError("unexpected M fresh-forward selection")
        names, aliases = archive["contexts"], info["aliases"]
        if ("full" not in names or len(names) != len(set(names)) or set(names) & set(aliases)
                or set(names) | set(aliases) != CONTEXTS or any(value != "full" for value in aliases.values())):
            raise ValueError("M context archive incomplete")
        folder = directory(run, identifier, archive)
        if {file.stem for file in folder.glob("*.pt")} != set(names):
            raise ValueError("M archive files mismatch")
        full_pair = None
        for name in sorted(names, key=lambda item: (item != "full", item)):
            values, pair = read_pair(load_archive(folder / f"{name}.pt"), name, 1)
            if name == "first_visible":
                if abs(values[0] - values[1] - float(info["rule_visible_margin"])) >= 1e-3:
                    raise ValueError("M first-visible score mismatch")
            else:
                if name == "full":
                    full_pair = pair
                elif [c["targets"] for c in pair] != [c["targets"] for c in full_pair]:
                    raise ValueError("M candidate targets differ across contexts")
                key = "full" if name == "full" else f"ctx|{name}"
                if key not in scores or any(abs(a - b) >= 1e-3 for a, b in zip(values, scores[key], strict=True)):
                    raise ValueError("M scalar differs from archived rows")
            archives += 1
        if any(scores.get(f"ctx|{name}") != scores["full"] for name in aliases):
            raise ValueError("M alias differs from full")
        if base in effective:
            if float(info["rule_visible_margin"]) <= 0:
                raise ValueError("M effective-base first-session sign failed")
            sign_checks += 1
        if k == 0 and position == 2:
            if base not in u:
                raise ValueError("missing M/U comparison base")
            ur = u[base]
            variants = ur["points"]
            indices = [i for i, p in enumerate(variants) if p.get("variant") == "paraphrase-1"]
            if len(indices) != 1 or len(variants) != 4:
                raise ValueError("missing or duplicate U paraphrase")
            index_u = indices[0]
            u_dir = directory(u_run, base, ur["info"]["row_archive"])
            u_values, u_pair = read_pair(load_archive(u_dir / "full.pt"), "full", 4, index_u)
            u_scores = variants[index_u]["scores"]["full"]
            if any(abs(a - b) >= 1e-3 for a, b in zip(u_values, u_scores, strict=True)):
                raise ValueError("U scalar differs from archived rows")
            for left, right in zip(full_pair, u_pair, strict=True):
                if left["targets"] != right["targets"] or left["log_softmax"].shape != right["log_softmax"].shape:
                    raise ValueError("M/U candidate shape or token mismatch")
                maximum_m_u_row = max(maximum_m_u_row, float((left["log_softmax"] - right["log_softmax"]).abs().max()))
            m_margin = float(scores["full"][0]) - float(scores["full"][1])
            u_margin = float(u_scores[0]) - float(u_scores[1])
            maximum_m_u_margin = max(maximum_m_u_margin, abs(m_margin - u_margin))
            labels_flipped += (m_margin <= 0) != (u_margin <= 0)
            matches += 1
    if not matches or maximum_m_u_row >= 1e-2 or maximum_m_u_margin >= 1e-2 or labels_flipped:
        raise ValueError("M/U self-check 5 failed")
    return {"status": "PASS", "bases": len(identifiers), "archive_contexts": archives,
            "fresh_checked_bases": fresh_count, "fresh_max_abs": maximum_fresh,
            "sign_checks": sign_checks, "m_u_matches": matches, "m_u_max_row_abs": maximum_m_u_row,
            "m_u_max_margin_abs": maximum_m_u_margin, "m_u_error_label_flips": labels_flipped}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("run", "u-run", "u-gate", "questions", "stage-a-summary", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    u_gate = json.loads(args.u_gate.read_text(encoding="utf-8"))
    if (u_gate.get("status") != "PASS" or u_gate.get("bases") != 60
            or u_gate.get("effective_bases") != 55 or u_gate.get("fresh_checked_bases") != 5
            or not 0 <= u_gate.get("fresh_max_abs", float("inf")) < 1e-2):
        raise ValueError("full independent U rules gate missing")
    questions = reduced_design(rows(args.questions))
    ids = [q["question_id"] for q in questions]
    summary = json.loads(args.stage_a_summary.read_text(encoding="utf-8"))
    effective = set(summary["sources"][SOURCE_RULES]["effective_ids"])
    if len(effective) != 55:
        raise ValueError("invalid effective rule base set")
    result = validate(args.run, args.u_run, ids, effective)
    if result["m_u_matches"] != 40:
        raise ValueError("M/U comparison did not cover all 40 bases")
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, allow_nan=False, indent=2)
        handle.write("\n")
    print("[s11-m-gate] PASS " + json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
