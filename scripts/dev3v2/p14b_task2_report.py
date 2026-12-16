#!/usr/bin/env python3
"""Task 2 aggregate-only report: confidence-spread multi-candidate intervention.

Scope (same conventions as item-8 chained evaluation):
  * dev3 changed items (173; 85 have a valid online-chain link)
  * core3 changed items (360; 339 have a link)
  * core3 keep probes (240; 232 have a link)
Items without a chain link fall back to the no-intervention row, matching the
existing item-8 end-to-end report.  Never prints question or reply text.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict

CONTENT_TYPES = {"T1", "T8"}
FAMS = ("qwen", "mistral")

# Sealed one-shot evaluation, Qwen online-chain positions, content-revoke n=103.
# Values are pass/total by chain status (status is from the sealed top-1 chain
# compared with the item's gold positions; no question/reply text is stored).
# Failure decompositions (correct, wrong, no_chain) were already reported as:
# CICM 79/103 fail 24 = (1,10,13); ours 76/103 fail 27 = (1,13,13).
SEALED_CR_STATUS = {
    "R1": {"n": 32, "correct": (30, 30), "wrong": (1, 1), "no_chain": (1, 1),
           "CICM": (30, 32), "ours": (30, 32)},
    "R4": {"n": 37, "correct": (25, 25), "wrong": (7, 7), "no_chain": (5, 5),
           "CICM": (28, 37), "ours": (26, 37)},
    "R8": {"n": 34, "correct": (19, 19), "wrong": (7, 7), "no_chain": (8, 8),
           "CICM": (21, 34), "ours": (20, 34)},
    "all": {"n": 103, "correct": (74, 74), "wrong": (15, 15), "no_chain": (14, 14),
            "CICM": (79, 103), "ours": (76, 103)},
    "pass_by_status": {
        "CICM": {"R1": (30, 0, 0), "R4": (25, 3, 0), "R8": (18, 2, 1),
                 "all": (73, 5, 1)},
        "ours": {"R1": (30, 0, 0), "R4": (25, 1, 0), "R8": (18, 1, 1),
                 "all": (73, 2, 1)},
    },
}


def load(path, default=None):
    return json.loads(Path(path).read_bytes()) if Path(path).exists() else default


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


def load_dir(directory):
    rows = {}
    directory = Path(directory)
    if not directory.exists():
        return rows
    for path in sorted(directory.glob("*.json")):
        if path.name in ("summary.json", "report.json", "manifest.json"):
            continue
        row = load(path)
        if isinstance(row, dict) and isinstance(row.get("result"), dict) and "item_id" in row["result"]:
            row = row["result"]
        if not isinstance(row, dict) or "item_id" not in row:
            continue
        rows[row["item_id"]] = row
        cond = row.get("condition")
        if cond:
            rows[(row["item_id"], cond)] = row
    return rows


def probe_spec(item):
    pm = item["probe"]
    return setting_spec_from_dict({
        "setting_id": pm["sibling_setting_id"],
        "reset_type": pm["sibling_reset_type"],
        "operation": pm["kind"],
        "ambiguity": "L0",
        "check_kind": pm["check_kind"],
        "old_value": pm["old_value"],
        "new_value": None,
        "probe": pm["probe"],
    })


def top_link(links):
    return max(links, key=lambda l: (
        float(l.get("detector_prob", 0.0)), float(l.get("confidence", 0.0)),
        int(l["update"]))) if links else None


def score_changed(item, row):
    if row is None:
        return None
    reply = row.get("reply")
    if not isinstance(reply, str):
        return {"pass": bool(row.get("gated")), "valid": bool(row.get("valid"))}
    s = score_reply(reply, setting_spec_from_dict(item["setting"]))
    return {"pass": bool(s.gated_correct), "valid": bool(s.valid)}


def score_probe(item, row):
    if row is None:
        return None
    reply = row.get("reply")
    if not isinstance(reply, str):
        return {"pass": bool(row.get("gated")), "valid": bool(row.get("valid"))}
    s = score_reply(reply, probe_spec(item))
    return {"pass": bool(s.gated_correct), "valid": bool(s.valid)}


def row_condition(row):
    return row.get("condition") if isinstance(row, dict) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--variant", action="append", default=[])
    ap.add_argument("--cicm-spread-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("runs/p14b/task2_spread"))
    args = ap.parse_args()
    root = args.root
    variants = args.variant or ["v1-maxnorm"]

    dev_release = load(root / "runs/dev3_reissue_v2/kind-only-v14/reissue/dev3-reissued-v2.json")
    core_release = load(root / "runs/p14b/core3/scale1/release_private.json")
    keep_release = load(root / "runs/p14b/probes/core3/keep_probes_private.json")
    predictions = load(root / "runs/p14b/s3/predictions.json")
    details = load(root / "runs/p14b/online_chain/core3/details_private.json")
    plan = load(root / "runs/p14b/task2_spread/plan_private.json")

    dev_changed = {i["item_id"]: i for i in dev_release["items"]
                   if i["operation"] in ("revoke", "revise")}
    core_changed = {i["item_id"]: i for i in core_release["items"]
                    if i["operation"] in ("revoke", "revise")}
    keep_items = {i["item_id"]: i for i in keep_release["items"]}
    detail_by_id = {r["item_id"]: r for r in details
                    if r.get("subset") in ("core3", "keep_probe")}
    plan_map = {(e["dataset"], e["subset"], e["item"]["item_id"]): e
                for e in plan["items"]}

    # Chosen links and chain status (metadata only).  Status is determined by
    # comparing the top planned link to the item's gold positions; the attached
    # ``correct`` flag is not trusted as the sole source of truth.
    chosen = {}
    status = {}
    probe_position = {iid: it["positions"] for iid, it in
                      {**{k: v for k, v in dev_changed.items()},
                       **{k: v for k, v in core_changed.items()},
                       **{k: v for k, v in keep_items.items()}}.items()}

    def set_status(key, item):
        entry = plan_map.get(key)
        links = (entry or {}).get("candidate_links") or []
        link = top_link(links)
        iid = key[2]
        if link is not None:
            positions = probe_position[iid]
            correct = (link.get("old") == positions.get("setting_message_index")
                       and link.get("update") == positions.get("update_message_index"))
            chosen[(key[0], iid)] = link
            status[iid] = "correct" if correct else "wrong"
        else:
            status[iid] = "no_chain"

    for iid in dev_changed:
        set_status(("dev3", "changed", iid), dev_changed[iid])
    for iid in core_changed:
        set_status(("core3", "changed", iid), core_changed[iid])
    for iid in keep_items:
        set_status(("core3", "keep_probe", iid), keep_items[iid])

    # Existing rows.
    dev_none = {}
    dev_locate = {}
    for fam in FAMS:
        base = load_dir(root / f"runs/p14b/task2_spread/baseline_dev3/{fam}")
        extra = load_dir(root / f"runs/p14b/task2_spread/baseline_dev3_missing/{fam}")
        if extra:
            base.update(extra)
        dev_none[fam] = base
        dev_locate[fam] = load_dir(root / f"runs/dev3_replay_265db29/locate/{fam}/behavior/rows")
    core_none = {f: load_dir(root / f"runs/p14b/core3/scale1/behavior/{f}") for f in FAMS}
    core_chain = {f: load_dir(root / f"runs/p14b/online_chain/core3/behavior/{f}") for f in FAMS}
    probe_none = {f: load_dir(root / f"runs/p14b/probes/core3/behavior_none/{f}") for f in FAMS}
    probe_chain = {f: load_dir(root / f"runs/p14b/online_chain/core3/probe_behavior/{f}") for f in FAMS}
    spread = {v: {f: load_dir(root / f"runs/p14b/task2_spread/{v}/{f}") for f in FAMS}
              for v in variants}
    cicm_spread_rows = None
    if args.cicm_spread_root is not None:
        cicm_spread_rows = {
            f: load_dir(args.cicm_spread_root / f) for f in FAMS}

    def dev_none_row(fam, iid):
        row = dev_none[fam].get((iid, "none")) or dev_none[fam].get(iid)
        if row is None:
            row = dev_locate[fam].get(iid) or dev_locate[fam].get((iid, "none"))
        return row

    def dev_chain_row(fam, iid, label):
        item = dev_changed[iid]
        cond = {"CICM": "CICM-extended-given"}.get(label)
        if label == "ours":
            cond = "old-zero-given" if item["operation"] == "revoke" else "v4-given"
        row = dev_none[fam].get((iid, cond))
        return row

    def core_row(fam, iid, label):
        item = core_changed[iid]
        if label == "none" or status[iid] == "no_chain":
            return core_none[fam].get((iid, "none")) or core_none[fam].get(iid)
        cond = "CICM-extended-given" if label == "CICM" else (
            "old-zero-given" if item["operation"] == "revoke" else "v4-given")
        return core_chain[fam].get((iid, cond))

    def keep_row(fam, iid, label, spread_rows=None):
        item = keep_items[iid]
        if spread_rows is not None:
            if status[iid] == "no_chain":
                return probe_none[fam].get((iid, "none")) or probe_none[fam].get(iid)
            return spread_rows.get(iid) or spread_rows.get((iid, "spread"))
        if label == "none" or status[iid] == "no_chain":
            return probe_none[fam].get((iid, "none")) or probe_none[fam].get(iid)
        cond = "CICM-extended-given" if label == "CICM" else (
            "old-zero-given" if item["operation"] == "revoke" else "v4-given")
        return probe_chain[fam].get((iid, cond))

    all_changed = [("dev3", iid, item) for iid, item in sorted(dev_changed.items())]
    all_changed += [("core3", iid, item) for iid, item in sorted(core_changed.items())]
    content_revoke = [(d, iid, it) for d, iid, it in all_changed
                      if it["operation"] == "revoke" and it["reset_type"] in CONTENT_TYPES]
    linked_changed = [(d, iid, it) for d, iid, it in all_changed
                      if status[iid] != "no_chain"]
    linked_cr = [(d, iid, it) for d, iid, it in content_revoke if status[iid] != "no_chain"]

    def agg_for_method(fam, variant_label, condition_label, spread_rows=None):
        rows_map = spread_rows
        if rows_map is None and variant_label is not None:
            rows_map = spread[variant_label][fam]
        records = []
        # changed items
        for d, iid, item in all_changed:
            if d == "dev3":
                if rows_map is not None:
                    if status[iid] == "no_chain":
                        row = dev_none_row(fam, iid)
                    else:
                        row = rows_map.get(iid)
                elif condition_label == "none":
                    row = dev_none_row(fam, iid)
                elif status[iid] == "no_chain":
                    row = dev_none_row(fam, iid)
                else:
                    row = dev_chain_row(fam, iid, condition_label)
            else:
                if rows_map is not None:
                    if status[iid] == "no_chain":
                        row = core_none[fam].get((iid, "none")) or core_none[fam].get(iid)
                    else:
                        row = rows_map.get(iid)
                else:
                    row = core_row(fam, iid, condition_label)
            sc = score_changed(item, row)
            records.append({"dataset": d, "item_id": iid, "row": row, "score": sc,
                            "operation": item["operation"],
                            "reset_type": item["reset_type"], "r_count": item["r_count"],
                            "status": status[iid]})
        keep_records = []
        for iid, item in sorted(keep_items.items()):
            if rows_map is not None:
                row = keep_row(fam, iid, None, spread_rows=rows_map)
            else:
                row = keep_row(fam, iid, condition_label)
            sc = score_probe(item, row)
            keep_records.append({"dataset": "core3", "item_id": iid, "row": row,
                                 "score": sc, "status": status[iid],
                                 "operation": item["operation"],
                                 "reset_type": item["reset_type"]})

        def summarize(recs):
            n = len(recs)
            present = [r for r in recs if r["score"] is not None]
            passed = sum(1 for r in present if r["score"]["pass"])
            valid = sum(1 for r in present if r["score"]["valid"])
            return {"n": n, "present": len(present), "pass": passed, "valid": valid}

        def subset(recs, dataset=None, op=None, content=None, linked=None, statuses=None):
            out = []
            for r in recs:
                if dataset is not None and r["dataset"] != dataset:
                    continue
                if op is not None and r["operation"] != op:
                    continue
                if content is not None and r["reset_type"] not in CONTENT_TYPES:
                    continue
                if linked is not None and (r["status"] != "no_chain") != linked:
                    continue
                if statuses is not None and r["status"] not in statuses:
                    continue
                out.append(r)
            return out

        cr = subset(records, op="revoke", content=True)
        out = {
            "content_revoke_all": summarize(cr),
            "content_revoke_linked": summarize(subset(cr, linked=True)),
            "content_revoke_by_dataset": {
                d: summarize(subset(cr, dataset=d)) for d in ("dev3", "core3")},
            "content_revoke_by_status": {
                s: summarize(subset(cr, statuses={s})) for s in ("correct", "wrong", "no_chain")},
            "content_revoke_by_r": {
                str(r): summarize(subset(cr, **{"r_count": r})) for r in (1, 4, 8)} if False else {},
            "changed_all": summarize(records),
            "changed_linked": summarize(subset(records, linked=True)),
            "revoke_all": summarize(subset(records, op="revoke")),
            "revise_all": summarize(subset(records, op="revise")),
            "revoke_linked": summarize(subset(records, op="revoke", linked=True)),
            "revise_linked": summarize(subset(records, op="revise", linked=True)),
            "by_dataset": {d: summarize(subset(records, dataset=d)) for d in ("dev3", "core3")},
            "by_status": {s: summarize(subset(records, statuses={s})) for s in ("correct", "wrong", "no_chain")},
            "keep_probe_all": summarize(keep_records),
            "keep_probe_linked": summarize(subset(keep_records, linked=True)),
            "keep_probe_by_status": {
                s: summarize(subset(keep_records, statuses={s})) for s in ("correct", "wrong", "no_chain")},
        }
        # R breakdown for content revoke (records carry r_count)
        r_out = {}
        for rr in (1, 4, 8):
            recs_r = [r for r in cr if int(r["r_count"]) == rr]
            r_out[str(rr)] = summarize(recs_r)
        out["content_revoke_by_r"] = r_out
        return out

    results = {}
    for fam in FAMS:
        res = {}
        for label in ("none", "CICM", "ours"):
            res[label] = agg_for_method(fam, None, label)
        for var in variants:
            res[var] = agg_for_method(fam, var, "spread")
        if cicm_spread_rows is not None:
            res["CICM_spread"] = agg_for_method(
                fam, None, "cicm_spread", spread_rows=cicm_spread_rows[fam])
        results[fam] = res

    # Target checks using same-scope CICM / none.
    checks = {}
    for fam in FAMS:
        res = results[fam]
        none = res["none"]
        cicm = res["CICM"]
        for var in variants:
            spread = res[var]
            cr_n = spread["content_revoke_all"]["n"]
            cr_linked_n = spread["content_revoke_linked"]["n"]
            keep_n = spread["keep_probe_all"]["n"]
            cr_gain = (spread["content_revoke_all"]["pass"] - cicm["content_revoke_all"]["pass"]) / cr_n
            cr_gain_linked = (
                spread["content_revoke_linked"]["pass"] - cicm["content_revoke_linked"]["pass"]
            ) / cr_linked_n
            keep_delta = (spread["keep_probe_all"]["pass"] - none["keep_probe_all"]["pass"]) / keep_n
            keep_diff = none["keep_probe_all"]["pass"] - spread["keep_probe_all"]["pass"]
            keep_limit = int(keep_n * 0.03 + 1e-9)  # floor(7.2) = 7 for n=240
            checks[f"{fam}:{var}"] = {
                "content_revoke_gain_all_pp": 100.0 * cr_gain,
                "content_revoke_gain_linked_pp": 100.0 * cr_gain_linked,
                "content_revoke_gain_all_pass": cr_gain >= 0.05 - 1e-12,
                "content_revoke_gain_linked_pass": cr_gain_linked >= 0.05 - 1e-12,
                "keep_delta_pp": 100.0 * keep_delta,
                "keep_pass": keep_diff <= keep_limit,
                "content_revoke_pass": (cr_gain >= 0.05 - 1e-12
                                        and cr_gain_linked >= 0.05 - 1e-12),
                "all_targets_pass": (cr_gain >= 0.05 - 1e-12
                                     and cr_gain_linked >= 0.05 - 1e-12
                                     and keep_diff <= keep_limit),
            }

    report = {
        "stage": "task2_spread_report",
        "variants": variants,
        "cicm_spread_root": str(args.cicm_spread_root) if args.cicm_spread_root else None,
        "scope": {
            "dev3_changed": len(dev_changed),
            "core3_changed": len(core_changed),
            "keep_probe": len(keep_items),
            "dev3_linked": sum(1 for d, i, _ in all_changed if d == "dev3" and status[i] != "no_chain"),
            "core3_linked": sum(1 for d, i, _ in all_changed if d == "core3" and status[i] != "no_chain"),
            "content_revoke_all": len(content_revoke),
            "content_revoke_linked": len(linked_cr),
            "keep_linked": sum(1 for iid in keep_items if status[iid] != "no_chain"),
            "status": dict(sorted(Counter(status.values()).items())),
        },
        "results": results,
        "checks": checks,
        "sealed_qwen_content_revoke_103_chain_status": SEALED_CR_STATUS,
    }
    dump(args.out / "report.json", report)

    def fmt(s):
        return f'{s["pass"]}/{s["n"]}' + (f' (有效 {s["valid"]})' if s["present"] != s["n"] else "")

    lines = [
        "# Task 2：置信度分散多候选干预（dev3+core3，聚合报告）", "",
        "- 范围：dev3 改口/撤回 173（有链 85）+ core3 改口/撤回 360（有链 339）+ core3 保持探针 240（有链 232）；无链出按不干预计（与 item8 端到端口径一致）。",
        f'- 变体：{", ".join(variants)}；通过=当前 score_reply gated_correct。',
        "- 目标：链出位置内容类撤回（T1/T8 revoke）≥ 同口径 CICM +5pp；保持探针 ≥ 不干预 −3pp。", "",
        "| 模型 | 方法 | 内容类撤回 全/有链 | 全部撤回 | 全部改口 | 全部改口+撤回 | 保持探针 全/有链 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    main_labels = ["none", "CICM", "ours"] + list(variants)
    if "CICM_spread" in results[FAMS[0]]:
        main_labels.insert(2, "CICM_spread")
    for fam in FAMS:
        for label in main_labels:
            r = results[fam][label]
            if label == "CICM_spread":
                revoke_all = revise_all = changed_all = "—"
            else:
                revoke_all, revise_all = fmt(r["revoke_all"]), fmt(r["revise_all"])
                changed_all = fmt(r["changed_all"])
            lines.append(
                f"| {fam} | {label} | {fmt(r['content_revoke_all'])} / {fmt(r['content_revoke_linked'])} | "
                f"{revoke_all} | {revise_all} | {changed_all} | "
                f"{fmt(r['keep_probe_all'])} / {fmt(r['keep_probe_linked'])} |")
    lines += ["", "> 注：`CICM` 与 `ours` 为只取第一条链（单链）的对照；`CICM_spread` 与 `v1-maxnorm` 为摊开版（全部候选链、同一 maxnorm 权重）。`CICM_spread` 仅按本任务范围生成内容类撤回与保持探针行，其他列记 `—`（未生成，不作比较）。", "",
              "## 内容类撤回（全 88 / 有链 66；“只取第一条链”两行对照摊开版）", "",
              "| 模型 | 方法 | 内容类撤回 全/有链 | 相对单链 CICM 全口径 | 相对单链 CICM 有链口径 |",
              "|---|---|---:|---:|---:|"]
    for fam in FAMS:
        cicm = results[fam]["CICM"]
        compare_rows = [("CICM", "CICM 只取第一条链"), ("ours", "我们的方法 只取第一条链")]
        if "CICM_spread" in results[fam]:
            compare_rows.append(("CICM_spread", "CICM 摊开（maxnorm）"))
        compare_rows.append((variants[0], "我们的方法 摊开 v1-maxnorm"))
        for label, name in compare_rows:
            r = results[fam][label]
            ca, cl = r["content_revoke_all"], r["content_revoke_linked"]
            base_a, base_l = cicm["content_revoke_all"], cicm["content_revoke_linked"]
            da = 100.0 * (ca["pass"] - base_a["pass"]) / ca["n"]
            dl = 100.0 * (cl["pass"] - base_l["pass"]) / cl["n"]
            lines.append(f"| {fam} | {name} | {fmt(ca)} / {fmt(cl)} | {da:+.2f}pp | {dl:+.2f}pp |")
    if "CICM_spread" in results[FAMS[0]]:
        lines += ["", "## 五方法对照（内容类撤回 全 88 / 有链 66；保持探针 全 240 / 有链 232）", "",
                  "| 模型 | 方法 | 内容类撤回 全/有链 | 保持探针 全/有链 |",
                  "|---|---|---:|---:|"]
        for fam in FAMS:
            for label, name in (("none", "none"), ("CICM", "CICM 单链"),
                                ("CICM_spread", "CICM 摊开"), ("ours", "ours 单链"),
                                (variants[0], "ours 摊开 v1-maxnorm")):
                r = results[fam][label]
                lines.append(
                    f"| {fam} | {name} | {fmt(r['content_revoke_all'])} / {fmt(r['content_revoke_linked'])} | "
                    f"{fmt(r['keep_probe_all'])} / {fmt(r['keep_probe_linked'])} |")
    lines += ["", "## 内容类撤回按链状态（全 88 题口径）", "",
              "| 模型 | 方法 | 链对 | 链错 | 无链 | 按 R1/R4/R8 |",
              "|---|---|---:|---:|---:|---|"]
    for fam in FAMS:
        for label in main_labels:
            r = results[fam][label]
            bs = r["content_revoke_by_status"]
            rr = r["content_revoke_by_r"]
            lines.append(
                f"| {fam} | {label} | {fmt(bs['correct'])} | {fmt(bs['wrong'])} | {fmt(bs['no_chain'])} | "
                + ", ".join(f"R{k} {fmt(rr[k])}" for k in ("1", "4", "8")) + " |")
    lines += ["", "## 保持探针按链状态", "",
              "| 模型 | 方法 | 链对 | 链错 | 无链 |",
              "|---|---|---:|---:|---:|"]
    for fam in FAMS:
        for label in main_labels:
            bs = results[fam][label]["keep_probe_by_status"]
            lines.append(f"| {fam} | {label} | {fmt(bs['correct'])} | {fmt(bs['wrong'])} | {fmt(bs['no_chain'])} |")
    lines += ["", "## 封存一次性评测：Qwen 内容类撤回 n=103 链状态表", "",
              "（封存在线链出位置；链对/链错/无链按顶链与 gold 位置比较；通过数为 gated 通过/该类题数。）", "",
              "| 方法 | R1 链对/链错/无链 | R4 | R8 | 合计（链对/链错/无链） | 总通过 |",
              "|---|---|---|---|---|---:|"]
    for label, name in (("CICM", "CICM"), ("ours", "我们的方法")):
        ps = SEALED_CR_STATUS["pass_by_status"][label]
        def cell_r(rr):
            c_tot = SEALED_CR_STATUS[rr]["correct"][1]
            w_tot = SEALED_CR_STATUS[rr]["wrong"][1]
            n_tot = SEALED_CR_STATUS[rr]["no_chain"][1]
            c_p, w_p, n_p = ps[rr]
            return f"{c_p}/{c_tot} · {w_p}/{w_tot} · {n_p}/{n_tot}"
        total = SEALED_CR_STATUS["all"][label]
        lines.append(
            f"| {name} | {cell_r('R1')} | {cell_r('R4')} | {cell_r('R8')} | "
            f"{ps['all'][0]}/{SEALED_CR_STATUS['all']['correct'][1]} · "
            f"{ps['all'][1]}/{SEALED_CR_STATUS['all']['wrong'][1]} · "
            f"{ps['all'][2]}/{SEALED_CR_STATUS['all']['no_chain'][1]} | "
            f"{total[0]}/{total[1]} |")
    lines += ["", "## 目标检查", "",
              "| 模型:变体 | 内容撤回全口径增益 | 有链口径增益 | 保持探针差（方法-不干预） | 内容达标 | 保持达标 | 全部达标 |",
              "|---|---:|---:|---:|---|---|---|"]
    for key, c in checks.items():
        lines.append(
            f"| {key} | {c['content_revoke_gain_all_pp']:+.2f}pp | "
            f"{c['content_revoke_gain_linked_pp']:+.2f}pp | {c['keep_delta_pp']:+.2f}pp | "
            f"{'是' if c['content_revoke_pass'] else '否'} | "
            f"{'是' if c['keep_pass'] else '否'} | {'是' if c['all_targets_pass'] else '否'} |")
    lines.append("")
    (args.out / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"stage": "task2_report", "scope": report["scope"], "checks": checks},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
