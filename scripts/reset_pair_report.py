#!/usr/bin/env python3
"""Evaluate a complete pair pool with base-disjoint cross-fitted thresholds."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

from scripts.reset_active_rejudge import private_create


def best_pair(pairs):
    return max(pairs, key=lambda row: row["change_probability"], default=None)


def split_bases(rows, seed=20261212):
    bases = sorted({row["base_id"] for row in rows})
    if len(bases) < 2:
        raise ValueError("two-fold evaluation needs distinct base conversations")
    random.Random(seed).shuffle(bases)
    return {base: int(i >= len(bases) // 2) for i, base in enumerate(bases)}


def threshold_for(rows):
    changed = [r for r in rows if r["operation"] in {"revoke", "revise"}]
    mentions = [r for r in rows if r["operation"] == "mention"]
    if not changed or not mentions:
        raise ValueError("each training fold must contain changed and mention items")
    candidates = sorted({0.0, math.nextafter(1.0, math.inf)} |
                        {r["best"]["change_probability"] for r in rows if r["best"] is not None})

    def objective(t):
        hit = sum(r["best"] is not None and r["best"]["change_probability"] >= t for r in changed) / len(changed)
        reject = sum(r["best"] is None or r["best"]["change_probability"] < t for r in mentions) / len(mentions)
        return (hit + reject) / 2

    # Conservative deterministic tie-break: pick the largest threshold.
    return max(candidates, key=lambda t: (objective(t), t))


def summarize(rows):
    counts = Counter()
    groups = {}
    for row in rows:
        best = row["best"]
        changed = row["operation"] in {"revoke", "revise"}
        if changed:
            key = f'R={row["r_count"]}'
            correct = bool(best is not None and [best["old_index"], best["update_index"]] == row["focus_pair"])
            for group in (counts, groups.setdefault(key, Counter())):
                group["changed"] += 1
                group["top1"] += correct
                group["accepted_correct"] += correct and row["accepted"]
                group["accepted"] += row["accepted"]
        else:
            counts["mention"] += 1
            counts["mention_false"] += row["accepted"]
    return {"all": dict(counts), "r_groups": {key: dict(value) for key, value in sorted(groups.items())}}


def crossfit(rows):
    folds = split_bases(rows)
    for row in rows:
        row["fold"] = folds[row["base_id"]]
    thresholds = {}
    for evaluation in (0, 1):
        train = [row for row in rows if row["fold"] != evaluation]
        thresholds[evaluation] = threshold_for(train)
        for row in rows:
            if row["fold"] == evaluation:
                row["threshold"] = thresholds[evaluation]
                row["accepted"] = bool(row["best"] is not None and
                                       row["best"]["change_probability"] >= row["threshold"])
    return {"thresholds": thresholds, "folds": {fold: summarize([r for r in rows if r["fold"] == fold])
                                                for fold in (0, 1)}, "all": summarize(rows)}


def load_rows(directory):
    raw = (directory / "jobs_private.json").read_bytes()
    manifest = json.loads((directory / "manifest_private.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != manifest["jobs_digest"]:
        raise ValueError("candidate jobs digest mismatch")
    jobs = json.loads(raw)["items"]
    if len(jobs) != manifest["items"] or len({j["item_id"] for j in jobs}) != len(jobs):
        raise ValueError("candidate jobs coverage mismatch")
    scored = {}
    revisions = set()
    for gpu in (0, 1):
        for path in (directory / f"gpu{gpu}").glob("*.json"):
            match = re.fullmatch(r"(\d{6})\.(\d{4})\.json", path.name)
            if not match:
                raise ValueError("unexpected pair checkpoint filename")
            try:
                row = json.loads(path.read_bytes())
            except json.JSONDecodeError:
                continue
            index = int(match.group(1))
            if (index in scored or index >= len(jobs) or index % 2 != gpu
                    or row["item_id"] != jobs[index]["item_id"] or row.get("jobs_digest") != manifest["jobs_digest"]
                    or len(row["pairs"]) != len(jobs[index]["pairs"])):
                raise ValueError("pair checkpoint identity mismatch")
            revisions.add(row["model_revision"])
            for actual, expected in zip(row["pairs"], jobs[index]["pairs"], strict=True):
                p = actual["probabilities"]
                if (actual["old_index"] != expected["old_index"] or actual["update_index"] != expected["update_index"]
                        or len(p) != 4 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in p)
                        or abs(sum(p) - 1) > 1e-6 or abs(actual["change_probability"] - p[0] - p[1]) > 1e-6):
                    raise ValueError("invalid candidate scores")
            scored[index] = row
    if set(scored) != set(range(len(jobs))) or len(revisions) != 1:
        raise ValueError("candidate scoring incomplete or model mismatch")
    rows = [{**{key: job[key] for key in ("item_id", "base_id", "operation", "reset_type", "r_count", "focus_pair")},
             "best": best_pair(scored[index]["pairs"])} for index, job in enumerate(jobs)]
    if sum(row["operation"] in {"revoke", "revise"} for row in rows) != 173 or sum(
            row["operation"] == "mention" for row in rows) != 120:
        raise ValueError("unexpected filtered data coverage")
    return jobs, rows, manifest


def example_messages(job, row):
    best = row["best"]
    if best is None:
        return None
    pair = next(p for p in job["pairs"] if p["old_index"] == best["old_index"]
                and p["update_index"] == best["update_index"])
    text = pair["messages"][0]["content"]
    def message(prefix):
        return json.loads(next(line[len(prefix):] for line in text.splitlines() if line.startswith(prefix)))
    return {"old": message("Earlier user message: "), "update": message("Later user message: "),
            "choice": ("撤回", "修改", "提及", "无关")[max(range(4), key=best["probabilities"].__getitem__)]}


def run(args):
    jobs, rows, manifest = load_rows(args.pool)
    result = crossfit(rows)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    private_create(args.out / "pair_selection_private.json", {"rows": rows, "result": result})
    lines = ["# 位置未知第一版", "", "以底子对话随机分成两折；阈值在另一折最大化改口检出率与提及拒绝率的均值，"
             "平分时取较高阈值。阈值一律用于所有题，避免利用操作真值；首选命中另报不施阈值结果。", "",
             f'候选池复算上限：{manifest["pool_oracle"]["oracle"]}/173；任务书引用 161/173，口径差异待核对。'
             "词面基线引用 77/173。", ""]
    for fold, data in list(result["folds"].items()) + [("合计", result["all"])]:
        c = data["all"]
        lines.extend([f"## 测试折 {fold}", "",
                      (f'阈值：{result["thresholds"][fold]:.8g}。' if fold != "合计" else "阈值来自各题的对侧训练折。"),
                      f'改口首选命中 {c.get("top1", 0)}/{c.get("changed", 0)}；阈值后正确连接 '
                      f'{c.get("accepted_correct", 0)}/{c.get("changed", 0)}；提及误选 '
                      f'{c.get("mention_false", 0)}/{c.get("mention", 0)}。', "",
                      "| R | 首选命中 | 阈值后正确连接 |", "|---|---:|---:|"])
        for key, value in data["r_groups"].items():
            lines.append(f'| {key} | {value.get("top1",0)}/{value["changed"]} | '
                         f'{value.get("accepted_correct",0)}/{value["changed"]} |')
        lines.append("")
    lines.extend(["## 五个首选错例", ""])
    errors = [(job, row) for job, row in zip(jobs, rows, strict=True)
              if row["operation"] in {"revoke", "revise"} and row["best"] is not None
              and [row["best"]["old_index"], row["best"]["update_index"]] != row["focus_pair"]]
    for number, (job, row) in enumerate(errors[:5], 1):
        example = example_messages(job, row)
        lines.extend([f'### {number}（模型判：{example["choice"]}）', "",
                      f'旧消息：{json.dumps(example["old"], ensure_ascii=False)}', "",
                      f'后消息：{json.dumps(example["update"], ensure_ascii=False)}', ""])
    lines.extend(["## 未完成", "", "选中位置替代给定位置的 v4 / CICM 生成和新双判：NOT_RUN。", ""])
    (args.out / "RESULT_2.md").write_text("\n".join(lines), encoding="utf8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
