"""Segment-atomic multi-process scheduling for Supplement 21."""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def try_claim(claim_dir: Path, seg_id: str) -> bool:
    path = claim_dir / f"{seg_id}.claim"
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    return True


def release_dead_claims(claim_dir: Path, done_segments: set[str]) -> int:
    released = 0
    if not claim_dir.exists():
        return released
    for path in claim_dir.glob("*.claim"):
        segment = path.name[: -len(".claim")]
        if segment in done_segments or time.time() - path.stat().st_mtime < 60:
            continue
        text = path.read_text(encoding="utf-8").strip()
        if text and Path(f"/proc/{text}").exists():
            continue
        path.unlink()
        released += 1
    return released


def done_map(path: Path) -> dict[str, str]:
    result = {}
    for row in read_jsonl(path):
        if row.get("kind") != "segment_done":
            continue
        segment = str(row["segment"])
        attempt = str(row["attempt_id"])
        if segment in result and result[segment] != attempt:
            raise ValueError(f"segment {segment} has multiple completed attempts")
        result[segment] = attempt
    return result


def completed_segments(out_dir: Path) -> set[str]:
    completed: dict[str, str] = {}
    for path in sorted(out_dir.glob("worker-*.done.jsonl")):
        for segment, attempt in done_map(path).items():
            if segment in completed and completed[segment] != attempt:
                raise ValueError(f"segment {segment} has multiple completed attempts")
            completed[segment] = attempt
    return set(completed)


def run_worker(
    *,
    worker_id: int,
    segments: Iterable[str],
    out_dir: Path,
    worker_func: Callable[[str, str], list[dict[str, Any]]],
    key_fields: tuple[str, ...],
) -> int:
    claim_dir = out_dir / "claims"
    claim_dir.mkdir(parents=True, exist_ok=True)
    done_path = out_dir / f"worker-{worker_id}.done.jsonl"
    rows_path = out_dir / f"worker-{worker_id}.jsonl"
    stop_path = out_dir / "STOP"
    completed = 0
    fallback_attempt = f"pid-{os.getpid()}-{uuid.uuid4()}"
    for segment in segments:
        if stop_path.exists():
            break
        if segment in completed_segments(out_dir):
            continue
        if not try_claim(claim_dir, segment):
            continue
        claim_path = claim_dir / f"{segment}.claim"
        try:
            if segment in completed_segments(out_dir):
                continue
            rows = worker_func(segment, fallback_attempt)
            keys = set()
            for row in rows:
                if row.get("attempt_id") != fallback_attempt:
                    raise ValueError("worker returned a row with the wrong attempt_id")
                key = tuple(row[field] for field in key_fields)
                if key in keys:
                    raise ValueError(f"duplicate row key in segment {segment}: {key}")
                keys.add(key)
            for row in rows:
                append_jsonl(rows_path, row)
            append_jsonl(
                done_path,
                {
                    "kind": "segment_done",
                    "segment": segment,
                    "attempt_id": fallback_attempt,
                },
            )
            completed += 1
        finally:
            claim_path.unlink(missing_ok=True)
    return completed


def merge_worker_outputs(
    *,
    out_dir: Path,
    segments: Iterable[str],
    expected_keys: Callable[[str], Iterable[tuple[Any, ...]]],
    key_fields: tuple[str, ...],
    destination: Path,
) -> dict[str, Any]:
    segments = list(segments)
    selected: dict[str, str] = {}
    for path in sorted(out_dir.glob("worker-*.done.jsonl")):
        for segment, attempt in done_map(path).items():
            if segment in selected and selected[segment] != attempt:
                raise ValueError(f"segment {segment} has multiple completed attempts")
            selected[segment] = attempt
    missing_segments = sorted(set(segments) - set(selected))
    if missing_segments:
        return {
            "complete": False,
            "missing_segments": len(missing_segments),
            "duplicate_rows": 0,
        }
    merged = []
    seen = set()
    duplicates = 0
    for path in sorted(out_dir.glob("worker-*.jsonl")):
        if path.name.endswith(".done.jsonl"):
            continue
        for row in read_jsonl(path):
            segment = str(row["segment"])
            if selected.get(segment) != row.get("attempt_id"):
                continue
            key = tuple(row[field] for field in key_fields)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            merged.append(row)
    missing_keys = 0
    for segment in segments:
        for key in expected_keys(segment):
            if tuple(key) not in seen:
                missing_keys += 1
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for row in merged:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    attempts_by_segment = {}
    for row in merged:
        attempts_by_segment.setdefault(str(row["segment"]), set()).add(str(row["attempt_id"]))
    multi_attempt = sum(len(values) != 1 for values in attempts_by_segment.values())
    return {
        "complete": duplicates == 0 and missing_keys == 0 and multi_attempt == 0,
        "rows": len(merged),
        "duplicate_rows": duplicates,
        "missing_rows": missing_keys,
        "segments_with_multiple_attempts": multi_attempt,
        "missing_segments": 0,
    }
