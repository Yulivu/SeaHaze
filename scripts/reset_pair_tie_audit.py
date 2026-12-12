#!/usr/bin/env python3
"""Audit deterministic tie-order sensitivity without changing the scored pool."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from scripts.reset_active_rejudge import private_create
from scripts.reset_pair_pool import pool_from_rows


def reverse_ties(rows, limit=8):
    if len({row["index"] for row in rows}) != len(rows):
        raise ValueError("duplicate detector index")
    updates = sorted(rows, key=lambda row: (-(1 - row["p_x"]), -row["index"]))[:limit]
    pairs = []
    for update in updates:
        earlier = sorted((row for row in rows if row["index"] < update["index"]),
                         key=lambda row: (-row["p_y"], -row["index"]))[:limit]
        pairs.extend((row["index"], update["index"]) for row in earlier)
    return pairs


def audit(items, jobs, positions, mapping):
    job_by_id = {job["item_id"]: job for job in jobs}
    if len(job_by_id) != len(jobs) or {item["item_id"] for item in items} != set(job_by_id):
        raise ValueError("candidate audit identities differ")
    counts = Counter()
    for item in items:
        job = job_by_id[item["item_id"]]
        data = positions[mapping[item["item_id"]]]
        actual = [(pair["old_index"], pair["update_index"]) for pair in job["pairs"]]
        forward = pool_from_rows(data)
        if actual != forward:
            raise ValueError("scored pool differs from reconstructed pool")
        if item["operation"] not in {"revoke", "revise"}:
            continue
        focus = (item["positions"]["setting_message_index"], item["positions"]["update_message_index"])
        old, alternative = focus in forward, focus in reverse_ties(data)
        counts["changed"] += 1
        counts["ascending"] += old
        counts["descending"] += alternative
        counts["gained"] += alternative and not old
        counts["lost"] += old and not alternative
        if old != alternative:
            counts[f'changed_R{item["r_count"]}'] += 1
    return dict(counts)


def run(args):
    from scripts.reset_p13_detector_engine import load_checkpoints, prepare_histories

    raw = (args.source / "retry/items_private.jsonl").read_bytes()
    manifest = json.loads((args.pool / "manifest_private.json").read_bytes())
    pool_raw = (args.pool / "jobs_private.json").read_bytes()
    if (hashlib.sha256(raw).hexdigest() != manifest["source_digest"]
            or hashlib.sha256(pool_raw).hexdigest() != manifest["jobs_digest"]):
        raise ValueError("source or scored pool digest mismatch")
    source = [json.loads(line) for line in raw.splitlines() if line]
    decisions = json.loads(args.screen.read_bytes())["decisions_private"]
    if set(decisions) != {item["item_id"] for item in source}:
        raise ValueError("screen identities differ")
    items = [item for item in source if not decisions[item["item_id"]]["exclude"]
             and item["operation"] in {"revoke", "revise", "mention"}]
    jobs = json.loads(pool_raw)["items"]
    histories, mapping = prepare_histories(source)
    positions = {}
    for gpu in (0, 1):
        directory = args.source / f"detector_gpu{gpu}"
        info = json.loads((directory / "manifest_private.json").read_bytes())
        if info["items_digest_private"] != hashlib.sha256(raw).hexdigest():
            raise ValueError("detector source digest mismatch")
        shard = histories[gpu::2]
        _, lengths = load_checkpoints(directory / "rows_private", shard, "dev3-detector",
                                      info["code_commit"], info["model_revision"])
        if any(length != len(history["user_indices"]) for length, history in zip(lengths, shard, strict=True)):
            raise ValueError("detector coverage incomplete")
        for path in (directory / "rows_private").glob("*.json"):
            try:
                row = json.loads(path.read_bytes())
            except json.JSONDecodeError:
                continue
            key = shard[row["history_index"]]["history_id"]
            positions.setdefault(key, []).append({"index": row["message_index"],
                                                   "p_x": row["probabilities"]["X"],
                                                   "p_y": row["probabilities"]["Y"]})
    counts = audit(items, jobs, positions, mapping)
    if counts["changed"] != 173 or counts["ascending"] != manifest["pool_oracle"]["oracle"]:
        raise ValueError("candidate audit coverage mismatch")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    private_create(args.out / "counts.json", counts)
    lines = ["# 候选池上限并列排序核对", "",
             f'同一筛后 173 道改口题、同一已保存检测概率：当前候选池按位置升序打破同分并列，覆盖 '
             f'{counts["ascending"]}/173；仅改成位置降序打破同分并列，覆盖 {counts["descending"]}/173。',
             f'降序相对升序新增 {counts["gained"]} 题、失去 {counts["lost"]} 题。',
             "两种方式只改变并列时的选择，不修改检测分数；已运行和发布的 8×8 四选一仍使用升序池，"
             "不能用降序上限替换已运行结果。", "",
             "161/173 可由此复现，但原任务引用是否使用该并列规则尚未找到独立证据，不能断言差异原因。", ""]
    (args.out / "TIE_AUDIT.md").write_text("\n".join(lines), encoding="utf8")


def main():
    parser = argparse.ArgumentParser()
    for name in ("source", "screen", "pool", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
