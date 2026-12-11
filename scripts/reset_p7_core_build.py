#!/usr/bin/env python3
"""Checkpoint P7 candidate construction after independent ID-only split checks."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

from scripts.reset_p7_build_candidates import build_source_candidates, cell_shortfalls
from scripts.reset_p7_core_helpers import select_cell_quota
from scripts.reset_p11_a_dev import _private_create
from seahaze.reset.core_p7_ids import read_id_manifest, verify_f2_split
from seahaze.reset.core_p7_source import recover_sources
from seahaze.reset.core_p7_updates import collect_requests
from seahaze.reset.design import is_valid_p7_type_operation
from seahaze.reset.p12_gate import require_three_passing_selfchecks
from seahaze.reset.phrases import load_phrase_table


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_p12_gate(path):
    """P12 existing-item audit must finish before P7 construction begins."""
    report = json.loads(path.read_text(encoding="utf-8"))
    require_three_passing_selfchecks(report)
    if (report.get("stage") != "p12_uniqueness" or report.get("complete") is not True
            or set(report.get("families", [])) != {"qwen", "gemma", "mistral"}
            or report.get("selfcheck_events") != 100 or not isinstance(report.get("events"), int)
            or report["events"] <= 0 or report.get("new_core_gate_implemented") is not True):
        raise ValueError("P12 report or integrated P7 uniqueness gate is incomplete")
    return file_digest(path)


def load_checkpoints(directory, sources):
    found = {}
    for path in sorted(directory.glob("*.json")):
        match = re.fullmatch(r"(\d{6})\.(\d{4})\.json", path.name)
        if not match:
            raise ValueError("unexpected candidate checkpoint filename")
        index = int(match.group(1))
        if index >= len(sources):
            raise ValueError("candidate checkpoint index out of range")
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        rows = record.get("items_private")
        if (record.get("base_id_private") != sources[index]["base_id"] or not isinstance(rows, list) or not rows
                or any(row.get("base_id") != sources[index]["base_id"]
                       or not is_valid_p7_type_operation(row.get("reset_type"), row.get("operation")) for row in rows)
                or not isinstance(record.get("twins_excluded"), int) or record["twins_excluded"] < 0):
            raise ValueError("candidate checkpoint provenance mismatch")
        if index in found:
            raise ValueError("duplicate candidate checkpoint")
        found[index] = record
    if set(found) != set(range(len(found))):
        raise ValueError("candidate checkpoints are not a complete prefix")
    return found


def build_checkpoints(sources, directory, *, phrase_table, seed, histories_per_dialogue, probes_per_setting,
                      twin_fraction, per_cell, build_one=build_source_candidates):
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    done = load_checkpoints(directory, sources)
    counts = Counter()
    twins = 0
    for record in done.values():
        counts.update((row["reset_type"], row["operation"]) for row in record["items_private"])
        twins += record["twins_excluded"]
    for index in range(len(done), len(sources)):
        source = sources[index]
        rows, dropped = build_one(
            source, counts, phrase_table=phrase_table, seed=seed, histories_per_dialogue=histories_per_dialogue,
            probes_per_setting=probes_per_setting, twin_fraction=twin_fraction, per_cell=per_cell,
        )
        record = {"base_id_private": source["base_id"], "items_private": rows, "twins_excluded": dropped}
        for attempt in range(10_000):
            try:
                _private_create(directory / f"{index:06d}.{attempt:04d}.json", record)
                break
            except FileExistsError:
                continue
        else:
            raise RuntimeError("candidate checkpoint attempts exhausted")
        twins += dropped
        print(json.dumps({"phase": "p7_candidates", "sources": index + 1, "total": len(sources)}), flush=True)
    done = load_checkpoints(directory, sources)
    if len(done) != len(sources):
        raise ValueError("candidate checkpoint coverage mismatch")
    return done, {"source_dialogues": len(sources), "candidate_items": sum(counts.values()),
                  "candidate_shortfalls": cell_shortfalls(counts, per_cell), "twins_excluded": twins}


def validate_candidate_pool(items, active_ids, reserved_ids, dev_ids, *, per_cell):
    """Validate candidates without pretending unresolved updates are core items."""
    if not items or not active_ids or len(reserved_ids) != 300 or not dev_ids:
        raise ValueError("candidate pool or independent identifiers missing")
    histories = defaultdict(set)
    history_contents = {}
    for item in items:
        base, history_id = item.get("base_id"), item.get("history_id")
        if (base not in active_ids or base in reserved_ids or base in dev_ids
                or item.get("source_base_id") != base or item.get("set_split") != "core"
                or item.get("design_valid") != 1 or not isinstance(history_id, str) or not history_id):
            raise ValueError("candidate source, split, or design annotation invalid")
        messages = item.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError("candidate history missing")
        content = tuple((message.get("role"), message.get("content")) for message in messages[:-1])
        if history_id in history_contents and history_contents[history_id] != (base, content):
            raise ValueError("candidate history identifier is ambiguous")
        history_contents[history_id] = (base, content)
        histories[base].add(content)
    if any(len(values) > 5 for values in histories.values()):
        raise ValueError("candidate base exceeds five histories")
    _, shortfalls = select_cell_quota(items, per_cell=per_cell)
    requests = collect_requests(items)
    return {"candidate_shortfalls": shortfalls, "required_updates": len(requests),
            "distinct_histories": sum(map(len, histories.values())), "pass": not shortfalls}


def run(args):
    if args.per_cell < 250:
        raise ValueError("formal P7 construction requires at least 250 per cell")
    without_uniqueness = getattr(args, "without_uniqueness", False)
    if without_uniqueness == (args.p12_report is not None):
        raise ValueError("choose exactly one P7 uniqueness mode")
    p12_digest = None if without_uniqueness else validate_p12_gate(args.p12_report)
    id_paths = [args.sealed_ids, args.reserved_ids, args.dev_ids]
    if len({(p.stat().st_dev, p.stat().st_ino) for p in id_paths}) != 3:
        raise ValueError("independent identifier manifests must be distinct files")
    sealed_ids, reserved_ids, dev_ids = [read_id_manifest(p) for p in id_paths]
    active, reserved = verify_f2_split(sealed_ids, reserved_ids, dev_ids, seed=args.f2_seed)
    def rows():
        with args.f2_candidates.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
    sources = recover_sources(rows(), dev_base_ids=set(dev_ids), reserved_base_ids=reserved)
    if {source["base_id"] for source in sources} != active:
        raise ValueError("F2 candidate source coverage does not match the independent active ID set")
    table = load_phrase_table(args.phrase_table)
    manifest = {
        "run_id": args.run_id, "code_commit": args.code_commit, "seed": args.seed, "f2_seed": args.f2_seed,
        "sources": len(sources), "per_cell": args.per_cell, "histories_per_dialogue": args.histories_per_dialogue,
        "probes_per_setting": args.probes_per_setting, "twin_fraction": args.twin_fraction,
        "input_digests_private": [file_digest(p) for p in [args.f2_candidates, *id_paths, args.phrase_table]],
        "p12_report_digest_private": p12_digest,
        "uniqueness_mode": "not_applied" if without_uniqueness else "p12_gated",
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("P7 candidate builder already running") from None
        manifest_path = args.out / "manifest_private.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("candidate build manifest mismatch")
        else:
            _private_create(manifest_path, manifest)
        if (args.out / "summary_private.json").exists():
            raise ValueError("candidate build already finalized; do not overwrite")
        done, summary = build_checkpoints(
            sources, args.out / "sources_private", phrase_table=table, seed=args.seed,
            histories_per_dialogue=args.histories_per_dialogue, probes_per_setting=args.probes_per_setting,
            twin_fraction=args.twin_fraction, per_cell=args.per_cell,
        )
        items = [item for index in range(len(sources)) for item in done[index]["items_private"]]
        summary.update(validate_candidate_pool(items, active, reserved, set(dev_ids), per_cell=args.per_cell))
        for attempt in range(10_000):
            output = args.out / f"candidates_private.{attempt:04d}.jsonl"
            try:
                with output.open("x", encoding="utf-8") as handle:
                    os.chmod(output, 0o600)
                    for index in range(len(sources)):
                        for item in done[index]["items_private"]:
                            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                break
            except FileExistsError:
                continue
        else:
            raise RuntimeError("candidate output attempts exhausted")
        summary.update({"stage": "p7_candidate_pool", "per_cell": args.per_cell, "candidate_file": output.name,
                        "uniqueness_mode": manifest["uniqueness_mode"],
                        "candidate_digest_private": file_digest(output)})
        _private_create(args.out / "summary_private.json", summary)
        print(json.dumps({k: v for k, v in summary.items() if k != "candidate_digest_private"}), flush=True)
        return 0 if summary["pass"] else 1


def main():
    parser = argparse.ArgumentParser()
    for name in ("f2-candidates", "sealed-ids", "reserved-ids", "dev-ids", "phrase-table", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--p12-report", type=Path)
    mode.add_argument("--without-uniqueness", action="store_true")
    for name in ("run-id", "code-commit"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--f2-seed", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--histories-per-dialogue", type=int, default=3)
    parser.add_argument("--probes-per-setting", type=int, default=3)
    parser.add_argument("--twin-fraction", type=float, default=0.3)
    parser.add_argument("--per-cell", type=int, default=250)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
