#!/usr/bin/env python3
"""Build P9 dialogue split and stage-1 setting-classification data."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from seahaze.reset.p9_data import (
    build_history_records,
    build_pair_examples,
    build_setting_examples,
    dataset_composition,
    history_to_dict,
    overlap_counts,
    read_jsonl,
    select_split_base_ids,
    split_base_ids,
)


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def _example_composition(rows: list[dict]) -> dict:
    return {
        "examples": len(rows),
        "positive_examples": sum(int(row["label"]) for row in rows),
        "negative_examples": sum(1 - int(row["label"]) for row in rows),
        "by_type_positive": dict(
            sorted(
                Counter(
                    str(row["reset_type"])
                    for row in rows
                    if int(row["label"]) and row.get("reset_type") is not None
                ).items()
            )
        ),
        "by_type_all": dict(
            sorted(
                Counter(
                    str(row["reset_type"])
                    for row in rows
                    if row.get("reset_type") is not None
                ).items()
            )
        ),
    }


def run(args: argparse.Namespace) -> int:
    core_items = read_jsonl(args.core_items)
    dev_items = read_jsonl(args.dev_items)
    reserved_rows = read_jsonl(args.reserved)
    dev_bases = {str(row["base_id"]) for row in dev_items if row.get("base_id") is not None}
    reserved_bases = {
        str(row["base_id"])
        for row in reserved_rows
        if row.get("base_id") is not None
    }
    if len(dev_bases) != len(dev_items):
        dev_bases = {
            str(row.get("source_base_id") or row.get("base_id") or row["item_id"])
            for row in dev_items
        }
    if not reserved_bases:
        raise ValueError("reserved dialogue manifest has no base_id values")

    histories, history_report = build_history_records(
        core_items,
        excluded_base_ids=dev_bases | reserved_bases,
    )
    split_manifest, split_histories = select_split_base_ids(histories)
    # Guard against an accidental change in dialogue_bucket defaults.
    canonical_split = split_base_ids({history.base_id for history in histories})
    if canonical_split != split_manifest:
        raise ValueError("dialogue split changed between equivalent implementations")
    split_sets = {key: set(values) for key, values in split_manifest.items()}
    train = [history for history in histories if history.base_id in split_sets["train"]]
    validation = [history for history in histories if history.base_id in split_sets["validation"]]
    overlaps = overlap_counts(
        split_manifest,
        external={"dev": dev_bases, "reserved300": reserved_bases},
    )
    failed_overlaps = {key: value for key, value in overlaps.items() if value}
    if failed_overlaps:
        raise RuntimeError(f"P9 split overlap check failed: {failed_overlaps}")

    train_settings = build_setting_examples(train)
    validation_settings = build_setting_examples(validation)
    # Initial pair rows contain positives and three hard-negative classes. The
    # trainer rebuilds them after stage-1 scores supply classifier false positives.
    train_pairs, train_pair_report = build_pair_examples(train, seed=args.seed)
    validation_pairs, validation_pair_report = build_pair_examples(validation, seed=args.seed)

    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    _write_jsonl(
        args.out / "histories_private.jsonl",
        [history_to_dict(history) for history in histories],
    )
    _write_json(
        args.out / "split_manifest.json",
        {
            **split_manifest,
            "method": "blake2s(base_id, digest_size=8) % 10 == 0 -> validation",
            "overlaps": overlaps,
            "split_histories": split_histories,
        },
    )
    _write_jsonl(args.out / "setting_train_private.jsonl", train_settings)
    _write_jsonl(args.out / "setting_validation_private.jsonl", validation_settings)
    _write_jsonl(args.out / "pair_initial_train_private.jsonl", train_pairs)
    _write_jsonl(args.out / "pair_initial_validation_private.jsonl", validation_pairs)
    report = {
        "history_build": history_report,
        "split": {
            "train_base_dialogues": len(split_manifest["train"]),
            "validation_base_dialogues": len(split_manifest["validation"]),
            "train_histories": len(train),
            "validation_histories": len(validation),
        },
        "train": dataset_composition(train, train_settings),
        "validation": dataset_composition(validation, validation_settings),
        "setting_examples": {
            "train": _example_composition(train_settings),
            "validation": _example_composition(validation_settings),
        },
        "initial_pair_examples": {
            "train": train_pair_report,
            "validation": validation_pair_report,
        },
        "overlaps": overlaps,
        "checks": {
            "all_dialogue_overlaps_zero": not failed_overlaps,
            "train_validation_base_overlap": overlaps["train__validation"],
            "train_dev_base_overlap": overlaps["train__dev"],
            "train_reserved300_base_overlap": overlaps["train__reserved300"],
            "validation_dev_base_overlap": overlaps["validation__dev"],
            "validation_reserved300_base_overlap": overlaps["validation__reserved300"],
        },
    }
    _write_json(args.out / "dataset_report.json", report)
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-items", type=Path, required=True)
    parser.add_argument("--dev-items", type=Path, required=True)
    parser.add_argument("--reserved", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261210)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
