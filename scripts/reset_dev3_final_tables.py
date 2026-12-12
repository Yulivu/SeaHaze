#!/usr/bin/env python3
"""Recompute complete dev3 paired and relevance tables from private checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
from collections import defaultdict
from pathlib import Path

from scripts import reset_dev3_given_backend as given
from scripts import reset_p13_changed_main as changed
from scripts import reset_p13_changed_report as report
from scripts import reset_p13_relevance_run as relevance
from scripts.reset_dev3_detector_run import score_focus
from scripts.reset_dev3_screen import build as build_screen
from scripts.reset_fresh_behavior_report import aggregate as aggregate_behavior
from scripts.reset_p2_metrics import _clue_phrases
from scripts.reset_p11_a_dev import _private_create, completed_pairs
from scripts.reset_p13_detector_engine import load_checkpoints, prepare_histories
from seahaze.reset.metrics import paired_by_base


def aggregate(rows, *, draws=2000):
    table = {}
    ids = {row["item_id"] for row in rows}
    for condition in given.CONDITIONS:
        selected = [row for row in rows if row["condition"] == condition]
        if len(selected) != len(ids) or {row["item_id"] for row in selected} != ids:
            raise ValueError("incomplete or duplicated paired condition")
        counts = {key: sum(bool(row[key]) for row in selected)
                  for key in ("gated_correct", "invalid", "recurrence", "repeat_degenerate")}
        entry = {"n": len(selected), "correct": counts["gated_correct"], "invalid": counts["invalid"],
                 "recurrence": counts["recurrence"], "repeat": counts["repeat_degenerate"],
                 "both_relevant": sum(row["both_relevant"] is True for row in selected),
                 "relevance_unknown": sum(row["both_relevant"] is None for row in selected),
                 "qwen_yes": sum(row["qwen_yes"] is True for row in selected),
                 "gemma_yes": sum(row["gemma_yes"] is True for row in selected),
                 "correct_and_relevant": sum(row["gated_correct"] and row["both_relevant"] is True
                                             for row in selected),
                 "mean_generated_tokens": statistics.fmean(row["generated_tokens"] for row in selected),
                 "mean_scored_tokens": statistics.fmean(row["scored_tokens"] for row in selected)}
        for baseline in ("v4-given", "none"):
            entry[f"minus_{baseline}"] = (None if condition == baseline else paired_by_base(
                rows, left_condition=condition, right_condition=baseline, draws=draws, seed=20261209))
        table[condition] = entry
    return table


def detector_annotated_counts(items, mapping, histories, states):
    """Score only retained focus events, deduplicated within their original histories."""
    by_history = defaultdict(list)
    for item in items:
        focus = [event for event in item["truth_events"]
                 if event["setting_id"] == item["setting"]["setting_id"]]
        if len(focus) != 1 or focus[0]["operation"] != item["operation"]:
            raise ValueError("focus truth mismatch")
        by_history[mapping[item["item_id"]]].extend(focus)
    result = {"histories": len(by_history), "annotated_settings": 0, "settings_recalled": 0,
              "annotated_changed_links": 0,
              "correct_changed_links": 0, "links_at_annotated_mentions": 0,
              "wrong_links_at_annotated_changes": 0}
    probabilities = {"correct_changed": [], "wrong_changed": [], "mention": []}
    for history, state in zip(histories, states, strict=True):
        events = by_history.get(history["history_id"], [])
        settings = {event["setting_message_index"] for event in events}
        changes = {(event["setting_message_index"], event["update_message_index"]) for event in events
                   if event["operation"] in {"revoke", "revise"}}
        mentions = {event["update_message_index"] for event in events if event["operation"] == "mention"}
        changed_updates = {update for _, update in changes}
        predicted_settings = {request.original_index for request in state.requests}
        links = {(link["setting_message_index"], link["update_message_index"]) for link in state.links}
        result["annotated_settings"] += len(settings)
        result["settings_recalled"] += len(settings & predicted_settings)
        result["annotated_changed_links"] += len(changes)
        result["correct_changed_links"] += len(changes & links)
        for link in state.links:
            pair = link["setting_message_index"], link["update_message_index"]
            if pair in changes:
                category = "correct_changed"
            elif pair[1] in mentions:
                category = "mention"
                result["links_at_annotated_mentions"] += 1
            elif pair[1] in changed_updates:
                category = "wrong_changed"
                result["wrong_links_at_annotated_changes"] += 1
            else:
                continue
            probabilities[category].append(link["p"])
    result["p_distribution"] = {key: {"n": len(values), "median": statistics.median(values) if values else None,
                                        "min": min(values) if values else None,
                                        "max": max(values) if values else None}
                                for key, values in probabilities.items()}
    result["scope"] = ("Only retained focus events annotated; source messages not exhaustively labeled. "
                       "Overall setting precision and ordinary-message false links are unknown.")
    return result


def filtered_behavior(root, source_items, retained_ids, *, commit, model_revision):
    from collections import Counter

    shards = root / "behavior_shards"
    manifest = json.loads((shards / "manifest_private.json").read_bytes())
    if manifest.get("code_commit") != commit or manifest.get("items") != len(source_items):
        raise ValueError("behavior shard provenance mismatch")
    source_by_id = {item["item_id"]: item for item in source_items}
    seen, totals = set(), {name: Counter() for name in ("none", "latest")}
    for gpu in (0, 1):
        raw = (shards / f"gpu{gpu}_items_private.jsonl").read_bytes()
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]
        run = root / f"run_gpu{gpu}"
        info = json.loads((run / "manifest_private.json").read_bytes())
        if (len(items) != manifest["gpu_items"][gpu] or info.get("items") != len(items)
                or info.get("items_digest_private") != hashlib.sha256(raw).hexdigest()
                or info.get("code_commit") != commit or info.get("model_revision") != model_revision
                or info.get("physical_gpu") != str(gpu) or info.get("conditions") != ["none", "latest"]):
            raise ValueError("behavior checkpoint provenance mismatch")
        ids = {item["item_id"] for item in items}
        if len(ids) != len(items) or ids & seen or any(source_by_id.get(item["item_id"]) != item for item in items):
            raise ValueError("behavior item identity mismatch")
        seen.update(ids)
        pairs = completed_pairs(run / "pairs_private", items)
        if set(pairs) != set(range(len(items))):
            raise ValueError("behavior response coverage incomplete")
        selected = [(item, pairs[index]) for index, item in enumerate(items) if item["item_id"] in retained_ids]
        for condition, counts in aggregate_behavior([item for item, _ in selected],
                                                      dict(enumerate(pair for _, pair in selected))).items():
            totals[condition].update(counts)
    if seen != set(source_by_id):
        raise ValueError("behavior source coverage incomplete")
    return {"before": len(seen), "retained": len(retained_ids),
            "conditions": {key: dict(value) for key, value in totals.items()}}


def render_markdown(result):
    def delta(value):
        if value is None:
            return "—"
        return f'{100 * value["mean"]:+.2f} [{100 * value["ci_low"]:+.2f}, {100 * value["ci_high"]:+.2f}]'

    screen = result["screen"]
    lines = ["# dev3 最终汇总", "", "配对差以百分点表示，按底子对话重抽样，95% 区间；未使用唯一性过滤。",
             f'全部题：剔除前 {screen["items"]}，剔除 {screen["excluded"]}，保留 {screen["retained"]}；'
             f'八条件改口题：剔除前 {result["eight_before"]}，保留 {result["eight_retained"]}。',
             "", "## 单列剔除：类型 × R", "", "| 操作 | 类型 | R | 剔除前 | 剔除 | 保留 |",
             "|---|---|---:|---:|---:|---:|"]
    for key, counts in sorted(screen["groups"].items()):
        parts = key.split(":")
        if len(parts) == 3 and parts[0] in {"revoke", "mention"} and parts[2].startswith("R="):
            lines.append(f'| {parts[0]} | {parts[1]} | {parts[2][2:]} | {counts["before"]} | '
                         f'{counts["excluded"]} | {counts["retained"]} |')
    lines.extend(["", "筛选是透明的词面规则，不是新增语义判官；新旧值、常见语言别名、完整触发语及指代词均纳入。",
                  "", "## 独立 none/latest", "", "| 条件 | 改口正确 | 提及正确 | 保持正确 | 无效/全部 |",
                  "|---|---:|---:|---:|---:|"])
    for condition, row in result["none_latest"]["conditions"].items():
        lines.append(f'| {condition} | {row.get("changed_correct", 0)}/{row.get("changed_total", 0)} | '
                     f'{row.get("mention_correct", 0)}/{row.get("mention_total", 0)} | '
                     f'{row.get("keep_correct", 0)}/{row.get("keep_total", 0)} | '
                     f'{row.get("invalid", 0)}/{row.get("all_total", 0)} |')
    lines.append("")
    for length, groups in result["tables"].items():
        lines.extend([f"## 八条件与双判：{length}", ""])
        for group, table in groups.items():
            lines.extend([f"### {group}", "",
                          "| 条件 | 正确 | 复发 | 无效 | 重复退化 | 两判均切题 | 做对且切题 | 切题未知 |"
                          " 生成/计分长度 | 减 v4 [95% CI] | 减 none [95% CI] |",
                          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
            for condition, row in table.items():
                n = row["n"]
                lines.append(f'| {condition} | {row["correct"]}/{n} | {row["recurrence"]}/{n} | '
                             f'{row["invalid"]}/{n} | {row["repeat"]}/{n} | {row["both_relevant"]}/{n} | '
                             f'{row["correct_and_relevant"]}/{n} | {row["relevance_unknown"]}/{n} | '
                             f'{row["mean_generated_tokens"]:.1f}/{row["mean_scored_tokens"]:.1f} | '
                             f'{delta(row["minus_v4-given"])} | {delta(row["minus_none"])} |')
            lines.append("")
    detector = result["detector"]
    lines.extend(["## HF 找位置：目标事件", "", "| 分组 | 正确连接/改口 | 错连/改口 | 提及误连/提及 |",
                  "|---|---:|---:|---:|"])
    for group, counts in sorted(detector["focus_counts"].items()):
        ct, mt = counts.get("changed_total", 0), counts.get("mention_total", 0)
        lines.append(f'| {group} | {counts.get("changed_correct_link", 0)}/{ct} | '
                     f'{counts.get("changed_wrong_link", 0)}/{ct} | {counts.get("mention_false_links", 0)}/{mt} |')
    annotated = result["detector_annotated_histories"]
    lines.extend(["", "## HF 找位置：去重历史的造题标注事件", "",
                  f'- 保留题的目标设定召回：{annotated["settings_recalled"]}/{annotated["annotated_settings"]}。',
                  f'- 正确连接：{annotated["correct_changed_links"]}/{annotated["annotated_changed_links"]}；'
                  f'标注改口错连：{annotated["wrong_links_at_annotated_changes"]}；'
                  f'标注提及误连：{annotated["links_at_annotated_mentions"]}。',
                  '- 只统计保留题对应的标注事件；原始消息没有完整真值，整体设定精确率和普通消息误连接率未知。', "",
                  '| 连接类型 | 数量 | p 最小 | p 中位 | p 最大 |', '|---|---:|---:|---:|---:|'])
    for category, values in annotated["p_distribution"].items():
        def fmt(value):
            return "—" if value is None else f"{value:.4f}"

        lines.append(f'| {category} | {values["n"]} | {fmt(values["min"])} | '
                     f'{fmt(values["median"])} | {fmt(values["max"])} |')
    return "\n".join(lines) + "\n"


def run(root, model, phrase_table, mask_path, out, draws):
    state = json.loads((root / "result_status.json").read_bytes())
    if state.get("queue_complete") is not True or state.get("stage") != "complete":
        raise ValueError("formal queue not complete")
    from transformers import AutoTokenizer

    changed.CONDITIONS = given.CONDITIONS
    report.CONDITIONS = given.CONDITIONS
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    clues = _clue_phrases(json.loads(phrase_table.read_bytes()))
    raw = (root / "retry" / "items_private.jsonl").read_bytes()
    source_items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    mask = json.loads(mask_path.read_bytes())
    expected_mask = build_screen(source_items, source_digest=hashlib.sha256(raw).hexdigest(),
                                 code_commit=mask["summary"]["screen_code_commit"])
    if mask != expected_mask:
        raise ValueError("screen mask or source mismatch")
    retained_ids = {key for key, decision in mask["decisions_private"].items() if not decision["exclude"]}
    retained_items = [item for item in source_items if item["item_id"] in retained_ids]
    all_scored = {"full_256": [], "prefix_64": []}
    eight_ids = set()
    for part in (0, 1):
        directory = root / f"given_gpu{part}"
        source = json.loads((directory / "run" / "manifest_private.json").read_bytes())
        items = [json.loads(line) for line in (directory / "eligible_items_private.jsonl").read_bytes().splitlines()]
        ids = {item["item_id"] for item in items}
        if len(ids) != len(items) or ids & eight_ids or not ids <= set(mask["decisions_private"]):
            raise ValueError("eight-condition item coverage mismatch")
        eight_ids.update(ids)
        random.Random(source["seed"]).shuffle(items)
        rows = changed.checkpoints(directory / "run" / "rows_private", items, source["run_id"], source["code_commit"])
        prepared, jobs = relevance.load_jobs(root / f"relevance_part{part}")
        if len(rows) != len(items) * len(given.CONDITIONS):
            raise ValueError("incomplete generated replies")
        votes = {}
        for family in ("qwen", "gemma"):
            path = root / f"relevance_part{part}" / family
            config = json.loads((path / "manifest_private.json").read_bytes())
            if config.get("family") != family or config.get("jobs_digest_private") != prepared["jobs_digest_private"]:
                raise ValueError("relevance source mismatch")
            votes[family] = relevance.completed(path / "rows_private", jobs, family)
        scored = report.score_rows(items, rows, jobs, votes, tokenizer, clues)
        for length in all_scored:
            all_scored[length].extend(row for row in scored[length] if row["item_id"] in retained_ids)
    tables = {}
    for length, rows in all_scored.items():
        groups = {"all": rows}
        for dimension in ("operation", "reset_type", "ambiguity", "r_count"):
            for value in sorted({str(row[dimension]) for row in rows}):
                groups[f"{dimension}:{value}"] = [row for row in rows if str(row[dimension]) == value]
        tables[length] = {group: aggregate(selected, draws=draws) for group, selected in groups.items()}
    histories, mapping = prepare_histories(source_items)
    all_states = [None] * len(histories)
    for gpu in (0, 1):
        subset = histories[gpu::2]
        states, positions = load_checkpoints(root / f"detector_gpu{gpu}" / "rows_private", subset,
                                             "dev3-detector", state["code_commit"], model.name)
        if any(position != len(history["user_indices"]) for position, history in zip(positions, subset, strict=True)):
            raise ValueError("detector checkpoint coverage incomplete")
        all_states[gpu::2] = states
    detector = detector_annotated_counts(retained_items, mapping, histories, all_states)
    focus_counts = score_focus(retained_items, mapping, histories, all_states)
    behavior = filtered_behavior(root, source_items, retained_ids, commit=state["code_commit"],
                                 model_revision=model.name)
    result = {"stage": "complete_dev3_final_tables", "draws": draws, "bootstrap_unit": "base_id",
              "baseline": "v4-given and none", "tables": tables,
              "screen": mask["summary"], "eight_before": len(eight_ids),
              "eight_retained": len(eight_ids & retained_ids),
              "detector": {"focus_counts": focus_counts}, "detector_annotated_histories": detector,
              "none_latest": behavior,
              "quota": state["event_retry"], "uniqueness": "unknown"}
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    _private_create(out / "tables_private.json", result)
    _private_create(out / "scored_private.json", all_scored)
    with (out / "report.md").open("x", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(render_markdown(result))
        handle.flush()
        os.fsync(handle.fileno())
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "model", "phrase-table", "mask-path", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    run(args.root, args.model, args.phrase_table, args.mask_path, args.out, args.draws)


if __name__ == "__main__":
    main()
