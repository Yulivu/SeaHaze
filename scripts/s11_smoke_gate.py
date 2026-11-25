#!/usr/bin/env python3
"""Validate S11 smoke artifacts before starting an independent formal run."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

EXPECTED = {"full", "none", "old", "new", "noupd_ideal", "noold_ideal", "noupd_det", "noold_det",
            "first", "hint", "mark_ideal", "mark_det", "fixed_ideal", "fixed_append", "first_visible"}


def validate(smoke: Path, verify: Path) -> dict:
    summary = json.loads((verify / "summary.json").read_text(encoding="utf-8"))
    checks = summary["results"]
    if summary.get("all_pass") is not True or len(checks) != 5:
        raise ValueError("independent scoring diagnostic incomplete")
    for item in checks:
        if item.get("pass") is not True:
            raise ValueError("independent scoring diagnostic failed")
        for key in ("multi_vs_single_max", "single_vs_prior_saved_uncached_max"):
            value = float(item[key])
            if not math.isfinite(value) or not 0 <= value < 1e-2:
                raise ValueError("independent scoring diagnostic exceeds tolerance")

    raw = (smoke / "rules.jsonl").read_bytes()
    if not raw.endswith(b"\n"):
        raise ValueError("incomplete smoke JSONL")
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(records) != 1:
        raise ValueError("expected one smoke base")
    row = records[0]
    info, points = row["info"], row["points"]
    if info.get("score_mode") != "independent" or info.get("selfchecks_1_2") != "PASS":
        raise ValueError("scoring mode or invariants not validated")
    if {p.get("variant") for p in points} != {"original", "paraphrase-1", "paraphrase-2", "paraphrase-3"}:
        raise ValueError("smoke variants incomplete")
    for point in points:
        for pair in point["scores"].values():
            if len(pair) != 2 or any(not math.isfinite(float(x)) for x in pair):
                raise ValueError("invalid smoke score")
    archive = info["row_archive"]
    delta = float(archive["selfcheck3_max_abs"])
    if archive["selfcheck3"] != "PASS" or not math.isfinite(delta) or not 0 <= delta < 1e-2:
        raise ValueError("saved/fresh smoke self-check failed")
    contexts = set(archive["contexts"])
    if len(contexts) != len(archive["contexts"]) or not EXPECTED <= contexts | set(info["aliases"]):
        raise ValueError("smoke contexts missing or duplicated")
    directory = smoke / "full_vocab_rows" / archive["directory"]
    if {p.stem for p in directory.glob("*.pt")} != contexts:
        raise ValueError("row archive files differ from metadata")
    for name in contexts:
        with (directory / f"{name}.pt").open("rb") as handle:
            saved = torch.load(handle, map_location="cpu", weights_only=True)
        variants = saved["variants"]
        if saved["context"] != name or len(variants) != (1 if name == "first_visible" else 4):
            raise ValueError("archive variant count or context mismatch")
        for pair in variants:
            if len(pair) != 2:
                raise ValueError("archive candidate count mismatch")
            for candidate in pair:
                tensor, targets = candidate["log_softmax"], candidate["targets"]
                if (tensor.dtype != torch.float32 or tensor.ndim != 2 or tensor.shape[0] != len(targets)
                        or not targets or not torch.isfinite(tensor).all()
                        or any(not 0 <= target < tensor.shape[1] for target in targets)):
                    raise ValueError("invalid saved full-vocabulary rows")
    return {"diagnostic_points": len(checks), "smoke_bases": len(records), "smoke_variants": len(points),
            "contexts_archived": len(contexts), "saved_fresh_max_abs": delta}


def main():
    parser = argparse.Argument.ArgumentParser()
    parser.add_argument("--smoke-dir", type=Path, required=True)
    parser.add_argument("--verify-dir", type=Path, required=True)
    args = parser.parse_args()
    print("[s11-smoke-gate] PASS " + json.dumps(validate(args.smoke_dir, args.verify_dir), allow_nan=False))


if __name__ == "__main__":
    main()
