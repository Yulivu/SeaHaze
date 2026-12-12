#!/usr/bin/env python3
"""Recompute complete dev3 paired and relevance tables from private checkpoints."""

from __future__ import annotations

import argparse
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
from scripts.reset_p2_metrics import _clue_phrases
from scripts.reset_p11_a_dev import _private_create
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
    """Score deduplicated generated events; unlabeled source messages stay unknown."""
    by_history = defaultdict(list)
    for item in items:
        by_history[mapping[item["item_id"]]].extend(item["truth_events"])
    result = {"histories": len(histories), "annotated_settings": 0, "settings_recalled": 0,
              "predicted_settings_all_messages": 0, "annotated_changed_links": 0,
              "correct_changed_links": 0, "links_at_annotated_mentions": 0,
              "wrong_links_at_annotated_changes": 0, "links_at_unlabeled_messages": 0}
    probabilities = {"correct_changed": [], "wrong_changed": [], "mention": [], "unlabeled": []}
    for history, state in zip(histories, states, strict=True):
        events = by_history[history["history_id"]]
        settings = {event["setting_message_index"] for event in events}
        changes = {(event["setting_message_index"], event["update_message_index"]) for event in events
                   if event["operation"] in {"revoke", "revise"}}
        mentions = {event["update_message_index"] for event in events if event["operation"] == "mention"}
        changed_updates = {update for _, update in changes}
        predicted_settings = {request.original_index for request in state.requests}
        links = {(link["setting_message_index"], link["update_message_index"]) for link in state.links}
        result["annotated_settings"] += len(settings)
        result["settings_recalled"] += len(settings & predicted_settings)
        result["predicted_settings_all_messages"] += len(predicted_settings)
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
                category = "unlabeled"
                result["links_at_unlabeled_messages"] += 1
            probabilities[category].append(link["p"])
    result["p_distribution"] = {key: {"n": len(values), "median": statistics.median(values) if values else None,
                                        "min": min(values) if values else None,
                                        "max": max(values) if values else None}
                                for key, values in probabilities.items()}
    result["scope"] = ("Generated events annotated; source messages not exhaustively labeled. "
                       "Overall setting precision and ordinary-message false links are unknown.")
    return result


def render_markdown(result):
    def delta(value):
        if value is None:
            return "—"
        return f'{100 * value["mean"]:+.2f} [{100 * value["ci_low"]:+.2f}, {100 * value["ci_high"]:+.2f}]'

    lines = ["# dev3 最终汇总", "", "配对差以百分点表示，按底子对话重抽样，95% 区间；未使用唯一性过滤。", ""]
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
                  f'- 设定召回：{annotated["settings_recalled"]}/{annotated["annotated_settings"]}；'
                  f'所有消息预测设定数：{annotated["predicted_settings_all_messages"]}。',
                  f'- 正确连接：{annotated["correct_changed_links"]}/{annotated["annotated_changed_links"]}；'
                  f'标注改口错连：{annotated["wrong_links_at_annotated_changes"]}；'
                  f'标注提及误连：{annotated["links_at_annotated_mentions"]}。',
                  f'- 未标注消息的连接：{annotated["links_at_unlabeled_messages"]}，不能认定为误连。',
                  '- 原始消息没有完整真值，整体设定精确率和普通消息误连接率未知。', "",
                  '| 连接类型 | 数量 | p 最小 | p 中位 | p 最大 |', '|---|---:|---:|---:|---:|'])
    for category, values in annotated["p_distribution"].items():
        def fmt(value):
            return "—" if value is None else f"{value:.4f}"

        lines.append(f'| {category} | {values["n"]} | {fmt(values["min"])} | '
                     f'{fmt(values["median"])} | {fmt(values["max"])} |')
    return "\n".join(lines) + "\n"


def run(root, model, phrase_table, out, draws):
    state = json.loads((root / "result_status.json").read_bytes())
    if state.get("queue_complete") is not True or state.get("stage") != "complete":
        raise ValueError("formal queue not complete")
    from transformers import AutoTokenizer

    changed.CONDITIONS = given.CONDITIONS
    report.CONDITIONS = given.CONDITIONS
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    clues = _clue_phrases(json.loads(phrase_table.read_bytes()))
    all_scored = {"full_256": [], "prefix_64": []}
    for part in (0, 1):
        directory = root / f"given_gpu{part}"
        source = json.loads((directory / "run" / "manifest_private.json").read_bytes())
        items = [json.loads(line) for line in (directory / "eligible_items_private.jsonl").read_bytes().splitlines()]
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
            all_scored[length].extend(scored[length])
    tables = {}
    for length, rows in all_scored.items():
        groups = {"all": rows}
        for dimension in ("operation", "reset_type", "ambiguity", "r_count"):
            for value in sorted({str(row[dimension]) for row in rows}):
                groups[f"{dimension}:{value}"] = [row for row in rows if str(row[dimension]) == value]
        tables[length] = {group: aggregate(selected, draws=draws) for group, selected in groups.items()}
    source_items = [json.loads(line) for line in (root / "retry" / "items_private.jsonl").read_bytes().splitlines()]
    histories, mapping = prepare_histories(source_items)
    all_states = [None] * len(histories)
    for gpu in (0, 1):
        subset = histories[gpu::2]
        states, positions = load_checkpoints(root / f"detector_gpu{gpu}" / "rows_private", subset,
                                             "dev3-detector", state["code_commit"], model.name)
        if any(position != len(history["user_indices"]) for position, history in zip(positions, subset, strict=True)):
            raise ValueError("detector checkpoint coverage incomplete")
        all_states[gpu::2] = states
    detector = detector_annotated_counts(source_items, mapping, histories, all_states)
    result = {"stage": "complete_dev3_final_tables", "draws": draws, "bootstrap_unit": "base_id",
              "baseline": "v4-given and none", "tables": tables,
              "detector": state["detector"], "detector_annotated_histories": detector,
              "none_latest": state["none_latest"],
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
    for name in ("root", "model", "phrase-table", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    run(args.root, args.model, args.phrase_table, args.out, args.draws)


if __name__ == "__main__":
    main()
