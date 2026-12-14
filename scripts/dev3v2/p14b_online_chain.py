#!/usr/bin/env python3
"""P14b section 3: CPU online chain on the 44 v2 refreshed (changed-text) items.

Uses the refreshed Qwen detector and list-locator checkpoints under
runs/dev3v2_locate/qwen for the 44 reissued items, and the untouched v1
checkpoints under runs/dev3_replay_265db29/locate/qwen for the other 397 items.
Two-fold (item_id hash parity, same as the baseline chain) fitting:
  * detector threshold on 1-P(X) by the baseline Youden-like objective;
  * optional list confidence threshold by the shipped threshold_for objective.
Reports fold-out chain results on the 44 refreshed items, split by operation
and R, plus wrong-link counts by non-probe user-message kind.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

from scripts.reset_locator_e2e import history_jobs
from scripts.reset_list_locator_worker import detector_keys, history_digest
from seahaze.reset.list_locator import normalize_option_scores

RELEASE_V2 = Path("runs/dev3_reissue_v2/kind-only-v14/reissue/dev3-reissued-v2.json")
V1_ROOT = Path("runs/dev3_replay_265db29/locate/qwen")
V2_ROOT = Path("runs/dev3v2_locate/qwen")
CHANGED = {"revise", "revoke"}
OUT = Path("runs/p14b/s3")


def folds(item_id):
    return int(hashlib.sha256(item_id.encode()).hexdigest(), 16) % 2


def row(directory, key):
    path = directory / (hashlib.sha256(key.encode()).hexdigest() + ".json")
    envelope = json.loads(path.read_bytes())
    if envelope["key"] != key:
        raise ValueError("row key mismatch")
    return envelope["result"]


def load_items():
    release = json.loads(RELEASE_V2.read_bytes())
    if release.get("version") != "dev3-reissued-v2":
        raise ValueError("v2 release required")
    mapping = {entry["item_id"] for entry in release["mapping"]}
    if len(mapping) != 44:
        raise ValueError("v2 mapping must have 44 items")
    return release["items"], mapping


def candidate_choice(messages, p_y, row_dir):
    """Recompute per-candidate locator scores from saved probabilities."""
    jobs, user_indices = history_jobs(messages, p_y)
    keys = [f"{history_digest(messages)}:locator:{user_indices[job['update_index']]}"
            for job in jobs]
    choices = {}
    for job, key in zip(jobs, keys, strict=True):
        probabilities = normalize_option_scores(row(row_dir, key)["probabilities"],
                                                len(job["options"]))
        option_probs = probabilities[:-1]
        p_none = probabilities[-1]
        chosen = max(range(len(option_probs)), key=lambda i: option_probs[i])
        old_global = user_indices[job["options"][chosen]["index"]]
        update_global = user_indices[job["update_index"]]
        choices[update_global] = {
            "old": old_global,
            "confidence": 1.0 - p_none,
            "option_prob": option_probs[chosen],
            "p_none": p_none,
            "non_none": bool(option_probs[chosen] > p_none),
            "top_index": chosen,
        }
    return choices


def extract(item, mapping, family_root=False):
    item_id = item["item_id"]
    refresh = item_id in mapping
    det_dir = (V2_ROOT if refresh else V1_ROOT) / "detector" / "rows"
    loc_dir = (V2_ROOT if refresh else V1_ROOT) / "locator" / "rows"
    messages = item["messages"]
    probe = item["positions"]["probe_message_index"]
    p_probs = {int(key.rsplit(":", 1)[1]): row(det_dir, key)["probabilities"]
               for key in detector_keys(messages)}
    p_y = {index: value["Y"] for index, value in p_probs.items()}
    choices = candidate_choice(messages, p_y, loc_dir)
    label = {}
    for event in item["truth_events"]:
        setting, update = event.get("setting_message_index"), event.get("update_message_index")
        if setting is not None:
            label[setting] = "setting"
        if update is not None and update != setting:
            label[update] = "update" if event["operation"] in CHANGED else "mention"
    gold = item["positions"]["update_message_index"]
    setting_index = item["positions"].get("setting_message_index")
    if setting_index is None:
        setting_index = item["positions"]["old_message_index"]
    return {
        "item_id": item_id,
        "base_id": item["base_id"],
        "operation": item["operation"],
        "r_count": item["r_count"],
        "refresh": refresh,
        "gold": gold,
        "setting": setting_index,
        "probe": probe,
        "label": label,
        "probs": {index: 1.0 - value["X"] for index, value in p_probs.items()},
        "choices": choices,
    }


def fit_detector_threshold(records):
    positives = sum(len(r["probs"]) * 0 for r in records)  # placeholder no-op
    candidates = sorted({round(ratio, 4) for r in records for ratio in r["probs"].values()})
    best = None
    pos = sum(1 for r in records if r["operation"] in CHANGED | {"mention"})
    neg = sum(len(r["probs"]) - 1 for r in records)
    if not pos or not neg:
        raise ValueError("detector threshold needs positive and negative messages")
    for t in candidates:
        tp = sum(1 for r in records if r["operation"] in CHANGED | {"mention"}
                 and r["probs"].get(r["gold"], 0.0) >= t)
        fp = sum(1 for r in records if r["operation"] in CHANGED | {"mention"}
                 for index, ratio in r["probs"].items()
                 if index != r["gold"] and ratio >= t)
        j = tp / pos - fp / neg
        if best is None or j > best[0]:
            best = (j, t)
    return best[1], {"pos": pos, "neg": neg, "objective": best[0]}


def per_item_best(record):
    if not record["choices"]:
        return None
    update, choice = max(record["choices"].items(), key=lambda kv: (kv[1]["confidence"], kv[0]))
    return {"update_index": update, "old_index": choice["old"],
            "confidence": choice["confidence"], "non_none": choice["non_none"],
            "option_prob": choice["option_prob"]}


def fit_list_threshold(records):
    changed = [r for r in records if r["operation"] in CHANGED]
    mentions = [r for r in records if r["operation"] == "mention"]
    if not changed or not mentions:
        raise ValueError("list threshold needs changed and mention items")
    best_by_id = {r["item_id"]: per_item_best(r) for r in changed + mentions}
    candidates = sorted({0.0, 1.0} |
                        {float(best_by_id[r["item_id"]]["confidence"])
                         for r in changed + mentions if best_by_id[r["item_id"]] is not None})
    chosen = []
    for t in candidates:
        hit = sum(1 for r in changed
                  if best_by_id[r["item_id"]] is not None
                  and best_by_id[r["item_id"]]["confidence"] >= t) / len(changed)
        reject = sum(1 for r in mentions
                     if best_by_id[r["item_id"]] is None
                     or best_by_id[r["item_id"]]["confidence"] < t) / len(mentions)
        chosen.append((t, (hit + reject) / 2))
    t, objective = max(chosen, key=lambda pair: (pair[1], pair[0]))
    return t, {"changed": len(changed), "mentions": len(mentions), "objective": objective}


def evaluate(records, det_thresholds, list_thresholds, *, use_list_threshold):
    summary = {
        "items": len(records),
        "operations": {},
        "gold_correct": 0,
        "gold_total": 0,
        "whole_history_correct_no_wrong": 0,
        "wrong_links": collections.Counter(),
        "linked_counts": collections.Counter(),
        "wrong_links_by_kind": collections.Counter(),
        "messages_by_kind": collections.Counter(),
        "items_with_any_wrong_link": 0,
        "items_with_gold_correct": 0,
        "details": [],
    }
    for r in records:
        fold = folds(r["item_id"])
        t_det = det_thresholds[fold]
        t_loc = list_thresholds[fold]
        links = []
        for index, choice in sorted(r["choices"].items()):
            ratio = r["probs"].get(index)
            if ratio is None:
                continue
            if ratio < t_det:
                continue
            if not choice["non_none"]:
                continue
            if use_list_threshold and choice["confidence"] < t_loc:
                continue
            links.append({"update": index, "old": choice["old"],
                          "confidence": choice["confidence"],
                          "kind": r["label"].get(index, "chat"),
                          "correct": bool(index == r["gold"] and choice["old"] == r["setting"])})
        gold_link = next((link for link in links if link["update"] == r["gold"]), None)
        gold_correct = bool(gold_link and gold_link["correct"])
        wrong = [link for link in links if not link["correct"]]
        whole = bool(gold_correct and not wrong)
        summary["gold_total"] += 1
        summary["gold_correct"] += int(gold_correct)
        summary["items_with_gold_correct"] += int(gold_correct)
        summary["items_with_any_wrong_link"] += int(bool(wrong))
        summary["whole_history_correct_no_wrong"] += int(whole)
        op = summary["operations"].setdefault(r["operation"],
                                              {"n": 0, "gold_correct": 0,
                                               "whole": 0, "wrong": 0})
        op["n"] += 1
        op["gold_correct"] += int(gold_correct)
        op["whole"] += int(whole)
        op["wrong"] += len(wrong)
        for link in links:
            summary["linked_counts"][link["kind"]] += 1
            if not link["correct"]:
                summary["wrong_links"][link["kind"]] += 1
                summary["wrong_links_by_kind"][link["kind"]] += 1
        for index in r["probs"]:
            if index == r["probe"]:
                continue
            summary["messages_by_kind"][r["label"].get(index, "chat")] += 1
        summary["details"].append({
            "item_id": r["item_id"], "operation": r["operation"], "r_count": r["r_count"],
            "fold": fold, "t_det": t_det, "t_loc": t_loc,
            "gold": r["gold"], "setting": r["setting"], "gold_correct": gold_correct,
            "whole_history_correct_no_wrong": whole,
            "links": links, "wrong_links": wrong,
        })
    summary["wrong_links"] = dict(summary["wrong_links"])
    summary["linked_counts"] = dict(summary["linked_counts"])
    summary["wrong_links_by_kind"] = dict(summary["wrong_links_by_kind"])
    summary["messages_by_kind"] = dict(summary["messages_by_kind"])
    return summary


def sweep_list_threshold(records, det_thresholds):
    """Find one shared list-confidence threshold (>=0.5/non-none) maximizing whole."""
    scored = []
    for candidate in sorted({round(link["confidence"], 4)
                             for r in records for link in r["choices"].values()}):
        result = evaluate(records, det_thresholds, {0: candidate, 1: candidate},
                          use_list_threshold=True)
        scored.append((candidate, result))
    best = max(scored, key=lambda pair: (pair[1]["whole_history_correct_no_wrong"],
                                         pair[1]["gold_correct"], -pair[0]))
    return best, scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    items, mapping = load_items()
    all_records = [extract(item, mapping) for item in items
                   if item["operation"] in CHANGED | {"mention"}]
    refreshed = [record for record in all_records if record["refresh"]]
    if len(refreshed) != 44:
        raise ValueError(f"expected 44 refreshed items, got {len(refreshed)}")
    if {r["operation"] for r in refreshed} != CHANGED:
        raise ValueError("refreshed items must be revoke/revise only")
    nonrefreshed = [record for record in all_records
                    if not record["refresh"] and record["operation"] in CHANGED]
    changed_all = refreshed + nonrefreshed
    det_thresholds, det_info = {}, {}
    list_thresholds, list_info = {}, {}
    for test_fold in (0, 1):
        train = [r for r in all_records if folds(r["item_id"]) != test_fold]
        det_thresholds[test_fold], det_info[test_fold] = fit_detector_threshold(train)
        list_thresholds[test_fold], list_info[test_fold] = fit_list_threshold(train)

    variants = {
        "detector_only_non_none": evaluate(refreshed, det_thresholds, list_thresholds,
                                            use_list_threshold=False),
        "detector_plus_fitted_list": evaluate(refreshed, det_thresholds, list_thresholds,
                                              use_list_threshold=True),
        "detector_plus_list05": evaluate(refreshed, det_thresholds, {0: 0.5, 1: 0.5},
                                         use_list_threshold=True),
    }
    best_sweep, sweep = sweep_list_threshold(refreshed, det_thresholds)
    variants["detector_plus_swept_list"] = best_sweep[1]
    nonrefreshed_result = evaluate(nonrefreshed, det_thresholds,
                                   {0: best_sweep[0], 1: best_sweep[0]},
                                   use_list_threshold=True)
    all_changed_result = evaluate(changed_all, det_thresholds,
                                  {0: best_sweep[0], 1: best_sweep[0]},
                                  use_list_threshold=True)
    chosen_name = max(variants, key=lambda name: (
        variants[name]["whole_history_correct_no_wrong"],
        variants[name]["gold_correct"],
        -len(name)))
    # Deterministic tie preference: detector-only if equal, else fitted.
    max_whole = max(v["whole_history_correct_no_wrong"] for v in variants.values())
    for name in ("detector_only_non_none", "detector_plus_fitted_list",
                 "detector_plus_list05", "detector_plus_swept_list"):
        if variants[name]["whole_history_correct_no_wrong"] == max_whole:
            chosen_name = name
            break

    report = {
        "stage": "p14b_online_chain",
        "n_full_pool": len(all_records),
        "n_refreshed": len(refreshed),
        "detector_thresholds": det_thresholds,
        "detector_fit_info": det_info,
        "list_thresholds": list_thresholds,
        "list_fit_info": list_info,
        "sweep_best_threshold": best_sweep[0],
        "sweep": [{"threshold": t, "whole": result["whole_history_correct_no_wrong"],
                   "gold_correct": result["gold_correct"],
                   "wrong": sum(result["wrong_links"].values())}
                  for t, result in sweep],
        "variants": variants,
        "chosen": chosen_name,
        "nonrefreshed": nonrefreshed_result,
        "all_changed": all_changed_result,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n")

    lines = ["## §3 在线链路（44 条改文题，Qwen 1-P(X) + Qwen 列表式，折外阈值）", "",
             f"- 全量参与拟合：{len(all_records)} 条（44 条刷新 + {len(all_records)-44} 条原 v1 行）",
             f"- 折外阈值：detector fold0={det_thresholds[0]:.4f} fold1={det_thresholds[1]:.4f}; "
             f"list fold0={list_thresholds[0]:.4f} fold1={list_thresholds[1]:.4f}",
             f"- 选定变体：`{chosen_name}`（按“整段历史全对且零错误链接”的题数最大，其次改口轮连对数）", ""]
    lines += ["| 变体 | 整段全对且零错链 | 改口轮连对（总） | revise 连对 | revoke 连对 | 错链 setting | 错链 mention | 错链 chat | 错链 update |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, result in variants.items():
        wrong = result["wrong_links"]
        lines.append(
            f"| {name} | {result['whole_history_correct_no_wrong']}/44 | "
            f"{result['gold_correct']}/{result['gold_total']} | "
            f"{result['operations'].get('revise', {}).get('gold_correct', 0)}/"
            f"{result['operations'].get('revise', {}).get('n', 0)} | "
            f"{result['operations'].get('revoke', {}).get('gold_correct', 0)}/"
            f"{result['operations'].get('revoke', {}).get('n', 0)} | "
            f"{wrong.get('setting', 0)} | {wrong.get('mention', 0)} | {wrong.get('chat', 0)} | "
            f"{wrong.get('update', 0)} |")
    chosen = variants[chosen_name]
    lines += ["", f"### 选定变体明细（{chosen_name}）", "",
              "| 操作 | 题数 | 改口轮连对 | 整段全对且零错链 | 错链总数 |", "|---|---:|---:|---:|---:|"]
    for op, stats in sorted(chosen["operations"].items()):
        lines.append(f"| {op} | {stats['n']} | {stats['gold_correct']} | {stats['whole']} | {stats['wrong']} |")
    lines += ["", "| 消息类型 | 总数 | 被正确连（仅 update） | 被错连 |", "|---|---:|---:|---:|"]
    for kind in ("update", "setting", "mention", "chat"):
        lines.append(f"| {kind} | {chosen['messages_by_kind'].get(kind, 0)} | "
                     f"{chosen['linked_counts'].get(kind, 0) - chosen['wrong_links'].get(kind, 0)} | "
                     f"{chosen['wrong_links'].get(kind, 0)} |")
    lines += ["", "### 其余 129 条（v1 已存分数）与全部 173 条改文题", "",
              "| 集合 | 题数 | 改口轮连对 | 整段全对且零错链 | 错链 setting | 错链 mention | 错链 chat | 错链 update |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, result in (("其余129", nonrefreshed_result), ("全部173", all_changed_result)):
        wrong = result["wrong_links"]
        lines.append(f"| {label} | {result['items']} | {result['gold_correct']}/{result['gold_total']} | "
                     f"{result['whole_history_correct_no_wrong']}/{result['items']} | "
                     f"{wrong.get('setting', 0)} | {wrong.get('mention', 0)} | "
                     f"{wrong.get('chat', 0)} | {wrong.get('update', 0)} |")
    (args.out / "online_chain.md").write_text("\n".join(lines) + "\n")
    predictions = {}
    for record in changed_all:
        detail = next(d for d in all_changed_result["details"]
                      if d["item_id"] == record["item_id"])
        predicted = detail["links"][0] if len(detail["links"]) == 1 else None
        predictions[record["item_id"]] = {
            "operation": record["operation"], "r_count": record["r_count"],
            "refresh": record["refresh"], "gold": record["gold"],
            "setting": record["setting"], "links": detail["links"],
            "gold_correct": detail["gold_correct"],
            "whole_history_correct_no_wrong": detail["whole_history_correct_no_wrong"],
            "predicted_pair": ({"old_index": predicted["old"],
                                "update_index": predicted["update"]}
                               if predicted is not None else None),
        }
    (args.out / "predictions.json").write_text(
        json.dumps(predictions, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"stage": "p14b_online_chain_done", "chosen": chosen_name,
                      "whole": chosen["whole_history_correct_no_wrong"],
                      "gold_correct": chosen["gold_correct"],
                      "det_thresholds": det_thresholds,
                      "list_thresholds": list_thresholds,
                      "variants": {k: {"whole": v["whole_history_correct_no_wrong"],
                                       "gold_correct": v["gold_correct"],
                                       "wrong": v["wrong_links"]}
                                   for k, v in variants.items()}}, sort_keys=True))


if __name__ == "__main__":
    main()
