#!/usr/bin/env python3
"""Build agreement-aware judging jobs once both behavior shards are complete."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

from scripts.reset_active_rejudge import make_job, private_create
from scripts.reset_active_rejudge_report import load_votes
from scripts.reset_behavior_v4 import CONDITIONS, load_completed
from scripts.reset_reclaim_worker import register


def make_jobs(items, rows, tokenizer, *, conditions=CONDITIONS):
    jobs = []
    for index, item in enumerate(items):
        for condition in conditions:
            row = rows[index, condition]
            ids, reply = row["output_token_ids_private"], row["reply_private"]
            if tokenizer.decode(ids, skip_special_tokens=True) != reply:
                raise ValueError("behavior reply token mismatch")
            for view, text in (("full_256", reply),
                               ("prefix_64", tokenizer.decode(ids[:64], skip_special_tokens=True))):
                job = make_job(item, condition, view, text)
                job["job_id"] = f"behavior-rejudge-{len(jobs):06d}"
                jobs.append(job)
    return jobs


def prepare(behavior, judge, model, *, conditions=CONDITIONS, expected_items=441):
    from transformers import AutoTokenizer

    data = (behavior / "items_private.json").read_bytes()
    manifest = json.loads((behavior / "manifest_private.json").read_bytes())
    if hashlib.sha256(data).hexdigest() != manifest["items_digest"]:
        raise ValueError("behavior input digest mismatch")
    items = json.loads(data)["items"]
    rows = {}
    for gpu in (0, 1):
        rows.update(load_completed(behavior / f"gpu{gpu}", items, manifest, model.name, gpu, conditions=conditions))
    if len(rows) != len(items) * len(conditions) or len(items) != expected_items:
        raise ValueError("behavior generation coverage incomplete")
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    jobs = make_jobs(items, rows, tokenizer, conditions=conditions)
    judge.mkdir(mode=0o700, parents=True, exist_ok=False)
    private_create(judge / "jobs_private.json", {"jobs": jobs})
    private_create(judge / "manifest_private.json", {"stage": "behavior_active_rejudge",
                   "commit": manifest["commit"], "jobs": len(jobs), "items": len(items),
                   "job_digest": hashlib.sha256((judge / "jobs_private.json").read_bytes()).hexdigest(),
                   "behavior_items_digest": manifest["items_digest"], "views": ["full_256", "prefix_64"],
                   "scope": manifest["scope"]})
    private_create(judge / "ready.json", {"jobs": len(jobs)})


def report(behavior, judge, model, output, *, conditions=CONDITIONS, selected=False):
    from transformers import AutoTokenizer
    from seahaze.reset.evaluation import scored_response

    data = (behavior / "items_private.json").read_bytes()
    manifest = json.loads((behavior / "manifest_private.json").read_bytes())
    if hashlib.sha256(data).hexdigest() != manifest["items_digest"]:
        raise ValueError("behavior input digest mismatch")
    items = json.loads(data)["items"]
    rows = {}
    for gpu in (0, 1):
        rows.update(load_completed(behavior / f"gpu{gpu}", items, manifest, model.name, gpu, conditions=conditions))
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    jobs = json.loads((judge / "jobs_private.json").read_bytes())["jobs"]
    if jobs != make_jobs(items, rows, tokenizer, conditions=conditions):
        raise ValueError("judge jobs do not match behavior checkpoints")
    votes = {family: load_votes(judge, jobs, family) for family in ("qwen", "gemma")}
    by_item = {item["item_id"]: item for item in items}
    indexes = {(item["item_id"], condition): rows[index, condition]
               for index, item in enumerate(items) for condition in conditions}
    scored = []
    for index, job in enumerate(jobs):
        item = by_item[job["item_id"]]
        checkpoint = indexes[job["item_id"], job["condition"]]
        ids = checkpoint["output_token_ids_private"]
        text = checkpoint["reply_private"] if job["view"] == "full_256" else tokenizer.decode(
            ids[:64], skip_special_tokens=True)
        row = scored_response(item, {"condition": job["condition"], "response_text_private": text})
        qwen, gemma = votes["qwen"][index], votes["gemma"][index]
        relevant = None if qwen is None or gemma is None else qwen and gemma
        scored.append({**row, "view": job["view"], "relevant": relevant,
                       "selected_pair": item.get("selected_pair_private") is not None,
                       "joint": row["gated_correct"] and relevant is True,
                       "disagree": qwen is not None and gemma is not None and qwen != gemma})
    lines = (["# 位置未知选中对：v4 与 CICM 约定感知重判", "",
              "筛后改口和提及 293 题；位置采用对侧折阈值后的预测对，旧行为范围由该消息的自动注意力定位，"
              "不使用金标位置或操作。未选中时两条件各独立无链接生成。", ""] if selected else
             ["# 441 题同后端 v4 与 none：约定感知重判", "",
             "筛后 441 题；none 与 v4 独立生成，同一 Hugging Face 后端、模型和长度。"
             "仅改口的焦点位置施加干预，其他历史事件不施加；非改口为空链接并独立生成。", ""])
    lines.extend(["两判均为 yes 才算切题；无效票单列，联合通过要求程序正确且两判均 yes。"
                  "两种长度分别重判，结果不与旧 vLLM 基线混用。", ""])
    summary = {}
    for view in ("prefix_64", "full_256"):
        view_rows = [row for row in scored if row["view"] == view]
        lines.extend([f"## {view}", "", "| 分组 | 条件 | 程序通过 | 双判切题 | 联合通过 | 无效票 | 判官分歧 |",
                      "|---|---|---:|---:|---:|---:|---:|"])
        groups = {"全部": view_rows}
        for dimension in ("operation", "reset_type"):
            for value in sorted({row[dimension] for row in view_rows}):
                groups[f"{dimension}:{value}"] = [row for row in view_rows if row[dimension] == value]
        if selected:
            for value in (False, True):
                group = [row for row in view_rows if row["selected_pair"] is value]
                if group:
                    groups[f"selected:{value}"] = group
        summary[view] = {}
        for name, group in groups.items():
            summary[view][name] = {}
            for condition in conditions:
                selected_rows = [row for row in group if row["condition"] == condition]
                n = len(selected_rows)
                if not n or len({row["item_id"] for row in selected_rows}) != n:
                    raise ValueError("report condition coverage mismatch")
                values = {"n": n, "program": sum(row["gated_correct"] for row in selected_rows),
                          "relevant": sum(row["relevant"] is True for row in selected_rows),
                          "joint": sum(row["joint"] for row in selected_rows),
                          "unknown": sum(row["relevant"] is None for row in selected_rows),
                          "disagreement": sum(row["disagree"] for row in selected_rows)}
                summary[view][name][condition] = values
                lines.append(f'| {name} | {condition} | {values["program"]}/{n} | {values["relevant"]}/{n} | '
                             f'{values["joint"]}/{n} | {values["unknown"]} | {values["disagreement"]} |')
        lines.append("")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    private_create(output / "summary.json", summary)
    (output / ("RESULT_SELECTED.md" if selected else "RESULT_BEHAVIOR.md")).write_text("\n".join(lines), encoding="utf8")


def run(args):
    deadline = dt.datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None or os.getpid() != os.getpgrp():
        raise RuntimeError("deadline and isolated coordinator session required")
    with (args.root / "behavior_coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        register(args.root / "registered_processes.jsonl", os.getpid(), "scripts.reset_behavior_coordinator")
        while dt.datetime.now(dt.timezone.utc) < deadline:
            generated = all((args.root / f"behavior_worker_gpu{gpu}/generation_complete.json").exists()
                            for gpu in (0, 1))
            if generated and not (args.judge / "ready.json").exists():
                prepare(args.behavior, args.judge, args.model)
            judged = all((args.root / f"behavior_worker_gpu{gpu}/judge_complete.json").exists()
                         for gpu in (0, 1))
            if generated and judged:
                output = args.root / "behavior_result"
                report(args.behavior, args.judge, args.model, output)
                private_create(args.root / "publish_request_behavior_report.json", {"paths": [str(output)]})
                return
            time.sleep(10)


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "behavior", "judge", "model"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--deadline", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
