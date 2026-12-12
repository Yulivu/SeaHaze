#!/usr/bin/env python3
"""Report the agreement-aware dev3 judgments without changing old results."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts.reset_active_rejudge import CONDITIONS, parse_vote, private_create
from scripts.reset_p11_a_dev import completed_pairs
from seahaze.reset.evaluation import scored_response
from seahaze.reset.metrics import bootstrap_mean_ci, paired_by_base
from seahaze.reset.revision_values import revision_value_status


def load_votes(root, jobs, family):
    output = {}
    for path in (root / family).glob("*.json"):
        row = json.loads(path.read_bytes())
        index = int(path.name[:6])
        if (index in output or index >= len(jobs) or row["job_id"] != jobs[index]["job_id"]
                or row["family"] != family or row["vote"] != parse_vote(row["response_private"])):
            raise ValueError("judge checkpoint mismatch")
        output[index] = row["vote"]
    if len(output) != len(jobs):
        raise ValueError("judge checkpoint coverage incomplete")
    return output


def fmt(value):
    if value is None:
        return "—"
    return f'{100*value["mean"]:+.2f} [{100*value["ci_low"]:+.2f}, {100*value["ci_high"]:+.2f}]'


def summarize(rows):
    output = {}
    for condition in CONDITIONS:
        selected = [row for row in rows if row["condition"] == condition]
        n = len(selected)
        if n == 0 or len({row["item_id"] for row in selected}) != n:
            raise ValueError("bad paired coverage")
        old, new = [], []
        differences = defaultdict(list)
        for row in selected:
            if row["old_relevant"] is not None and row["new_relevant"] is not None:
                differences[row["base_id"]].append(float(row["new_joint"]) - float(row["old_joint"]))
            old.append(row["old_relevant"] is True)
            new.append(row["new_relevant"] is True)
        row = {"n": n, "program": sum(x["gated_correct"] for x in selected),
               "old_relevant": sum(old), "old_joint": sum(x["old_joint"] for x in selected),
               "new_relevant": sum(new), "new_joint": sum(x["new_joint"] for x in selected),
               "new_unknown": sum(x["new_relevant"] is None for x in selected),
               "judge_disagreements": sum(x["qwen"] is not None and x["gemma"] is not None
                                           and x["qwen"] != x["gemma"] for x in selected),
               "new_joint_minus_old": bootstrap_mean_ci(differences.values(), draws=2000, seed=20261209)
                                        if differences else None}
        for base in ("none", "v4-given"):
            row["minus_" + base] = None if condition == base or any(
                x["new_relevant"] is None for x in rows if x["condition"] in {condition, base}) else paired_by_base(
                    rows, left_condition=condition, right_condition=base, metric="new_joint", draws=2000, seed=20261209)
        output[condition] = row
    return output


def render(rows_by_view, behavior, equal_values):
    lines = ["# dev3 约定感知切题重判", "",
             "筛后 173 改口题；八条件各独立回复。两家均答 yes 才算切题；无效投票另计，分歧不计为两家均 yes。",
             "只提供未撤回约定；修改事件提供原始修改消息，不提供旧设定消息；该消息可能自身提及旧值。",
             "配对区间：按底子对话重抽样 2000 次，种子 20261209。未作唯一性过滤。", ""]
    tables = {}
    for view, rows in rows_by_view.items():
        groups = {"全部": rows}
        for dimension in ("reset_type", "operation"):
            for value in sorted({row[dimension] for row in rows}):
                groups[f"{dimension}:{value}"] = [row for row in rows if row[dimension] == value]
        tables[view] = {}
        lines.extend([f"## {view}", ""])
        for group, selected in groups.items():
            table = summarize(selected)
            tables[view][group] = table
            lines.extend([f"### {group}", "", "| 条件 | 程序通过 | 旧切题 | 旧联合 | 新切题 | 新联合 | 无效票 | 判官分歧 | 新联合减 v4 [95%CI] | 新联合减 none [95%CI] | 新减旧联合 [95%CI] |",
                          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
            for condition, x in table.items():
                n = x["n"]
                lines.append(f'| {condition} | {x["program"]}/{n} | {x["old_relevant"]}/{n} | {x["old_joint"]}/{n} | '
                             f'{x["new_relevant"]}/{n} | {x["new_joint"]}/{n} | {x["new_unknown"]} | '
                             f'{x["judge_disagreements"]} | {fmt(x["minus_v4-given"])} | {fmt(x["minus_none"])} | '
                             f'{fmt(x["new_joint_minus_old"])} |')
            lines.append("")
    lines.extend(["## 全部 441 题的独立 64-token none", "",
                  "该批来自独立 vLLM none/latest，不与上方 HF 八条件的 none 混为同一次生成；旧切题未生成。",
                  "| 分组 | 程序通过 | 新切题 | 新联合 | 无效票 |", "|---|---:|---:|---:|---:|"])
    for group, x in behavior.items():
        n = x["n"]
        lines.append(f'| {group} | {x["program"]}/{n} | {x["relevant"]}/{n} | {x["joint"]}/{n} | {x["unknown"]} |')
    lines.extend(["", "全部 441 题的 v4 回复尚未生成，不以 none 替代，故无法重判。", "",
                  "## 补充 4", "", f'- 修改题新旧值判为相同：{equal_values.get("same", 0)}/{sum(equal_values.values())}；'
                  f'各状态：`{equal_values}`。',
                  "- 历史旧规则执行次数分层、改口后回忆探针：尚未运行。", ""])
    return "\n".join(lines), tables


def run(args):
    root = args.work
    jobs = json.loads((root / "jobs_private.json").read_bytes())["jobs"]
    votes = {family: load_votes(root, jobs, family) for family in ("qwen", "gemma")}
    old = json.loads(args.scored.read_bytes())
    lookup = {(view, row["item_id"], row["condition"]): row for view, rows in old.items() for row in rows}
    rows_by_view = {"full_256": [], "prefix_64": []}
    behavior_votes = {}
    for index, job in enumerate(jobs):
        qwen, gemma = votes["qwen"][index], votes["gemma"][index]
        relevant = None if qwen is None or gemma is None else qwen and gemma
        if job["view"] == "behavior_64":
            behavior_votes[job["item_id"]] = (relevant, qwen, gemma)
            continue
        src = lookup[job["view"], job["item_id"], job["condition"]]
        old_relevant = src["both_relevant"]
        correct = bool(src["gated_correct"])
        rows_by_view[job["view"]].append({**src, "old_relevant": old_relevant,
            "old_joint": correct and old_relevant is True, "new_relevant": relevant,
            "new_joint": correct and relevant is True, "qwen": qwen, "gemma": gemma})
    if any(len(rows) != 173 * 8 for rows in rows_by_view.values()) or len(behavior_votes) != 441:
        raise ValueError("rejudgment coverage mismatch")
    raw_items = [json.loads(line) for line in (args.source / "retry/items_private.jsonl").read_bytes().splitlines()]
    screen = json.loads(args.screen.read_bytes())["decisions_private"]
    items = {x["item_id"]: x for x in raw_items if not screen[x["item_id"]]["exclude"]}
    behavior_rows = []
    for gpu in (0, 1):
        shard = [json.loads(line) for line in (args.source / f"behavior_shards/gpu{gpu}_items_private.jsonl").read_bytes().splitlines()]
        pairs = completed_pairs(args.source / f"run_gpu{gpu}/pairs_private", shard)
        for index, item in enumerate(shard):
            if item["item_id"] not in items:
                continue
            score = scored_response(item, pairs[index]["rows"][0])
            relevant = behavior_votes[item["item_id"]][0]
            behavior_rows.append({**score, "relevant": relevant, "joint": score["gated_correct"] and relevant is True})
    if len(behavior_rows) != 441:
        raise ValueError("behavior score coverage mismatch")
    behavior = {}
    groups = {"全部": behavior_rows}
    for dimension in ("reset_type", "operation"):
        for value in sorted({x[dimension] for x in behavior_rows}):
            groups[f"{dimension}:{value}"] = [x for x in behavior_rows if x[dimension] == value]
    for name, rows in groups.items():
        behavior[name] = {"n": len(rows), "program": sum(x["gated_correct"] for x in rows),
                          "relevant": sum(x["relevant"] is True for x in rows),
                          "joint": sum(x["joint"] for x in rows), "unknown": sum(x["relevant"] is None for x in rows)}
    equal_values = dict(Counter(revision_value_status(x) for x in items.values() if x["operation"] == "revise"))
    text, tables = render(rows_by_view, behavior, equal_values)
    args.out.mkdir(mode=0o700, exist_ok=False)
    (args.out / "RESULT_1.md").write_text(text, encoding="utf8")
    private_create(args.out / "tables.json", {"tables": tables, "behavior": behavior, "revision_values": equal_values})
    print(json.dumps({"status": "complete_partial_scope", "file": str(args.out / "RESULT_1.md")}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ("work", "scored", "source", "screen", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
